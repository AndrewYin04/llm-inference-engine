// Adapted from tiny-vllm (Apache-2.0); changed loader, ownership, request API, and inference flow.
#include "engine.h"
#include "kernels.cuh"
#include "json.hpp"

#include <cublas_v2.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <thread>

namespace inference {
namespace {

using json = nlohmann::json;
using Bf16 = __nv_bfloat16;
namespace k = kernels;
constexpr std::size_t cache_bytes = k::cache_elements * sizeof(Bf16);
// cuBLAS may not allocate during graph capture, so it gets a fixed workspace.
constexpr std::size_t blas_workspace_bytes = 32 * 1024 * 1024;

void check_cuda(cudaError_t status, const char* operation)
{
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

void check_blas(cublasStatus_t status, const char* operation)
{
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(operation) + " failed with cuBLAS status " + std::to_string(status));
}

template <class T>
struct DeviceBuffer
{
    T* data = nullptr;
    DeviceBuffer() = default;
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    ~DeviceBuffer()
    {
        if (data)
            cudaFree(data);
    }

    void allocate(std::size_t count)
    {
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&data), count * sizeof(T)), "cudaMalloc");
    }

    void upload(const T* source, std::size_t count)
    {
        check_cuda(cudaMemcpy(data, source, count * sizeof(T), cudaMemcpyHostToDevice), "copy to GPU");
    }
};

json read_json(const std::filesystem::path& path)
{
    std::ifstream file(path);
    if (!file)
        throw std::runtime_error("cannot open " + path.string());
    return json::parse(file);
}

void require(bool condition, const std::string& message)
{
    if (!condition)
        throw std::invalid_argument(message);
}

std::uint64_t unsigned_integer(const json& value, const std::string& name)
{
    require(value.is_number_unsigned() || (value.is_number_integer() && value.get<std::int64_t>() >= 0),
            name + " must be a nonnegative integer");
    return value.get<std::uint64_t>();
}

struct ModelFile
{
    std::filesystem::path path;
    std::uint64_t data_start;
    std::uint64_t data_bytes;
    std::map<std::string, std::uint64_t> offsets;
    float epsilon;
    float rope_factor;
    std::vector<int> eos;

    explicit ModelFile(const std::filesystem::path& directory)
    {
        auto config = read_json(directory / "config.json");
        require(config.at("model_type") == "llama", "expected a Llama model");

        const std::pair<const char*, int> dimensions[] = {
            {"num_hidden_layers", k::layers},
            {"hidden_size", k::hidden},
            {"intermediate_size", k::intermediate},
            {"num_attention_heads", k::query_heads},
            {"num_key_value_heads", k::kv_heads},
            {"vocab_size", vocabulary_size}
        };
        for (const auto& [name, expected] : dimensions)
            require(unsigned_integer(config.at(name), name) == static_cast<std::uint64_t>(expected),
                    std::string("unsupported ") + name);

        require(config.value("head_dim", k::head_dim) == k::head_dim, "unsupported head_dim");
        require(config.at("hidden_act") == "silu", "expected SiLU activation");
        require(config.at("tie_word_embeddings").get<bool>(), "only tied output embeddings are supported");
        require(!config.value("attention_bias", false) && !config.value("mlp_bias", false),
                "bias terms are unsupported");
        require(!config.contains("quantization_config"), "quantized checkpoints are unsupported");
        require(config.at("max_position_embeddings").get<int>() >= max_sequence_tokens, "model context is too short");
        require(config.at("rope_theta").get<double>() == 500000.0, "unsupported RoPE theta");
        const auto& rope = config.at("rope_scaling");
        require(rope.value("rope_type", rope.value("type", std::string())) == "llama3",
                "expected Llama 3 RoPE scaling");
        rope_factor = rope.at("factor").get<float>();
        require(std::isfinite(rope_factor) && rope_factor >= 1.0f, "invalid RoPE scaling factor");
        require(rope.at("low_freq_factor").get<double>() == 1.0 &&
                    rope.at("high_freq_factor").get<double>() == 4.0 &&
                    rope.at("original_max_position_embeddings").get<int>() == 8192,
                "unsupported RoPE scaling parameters");
        epsilon = config.at("rms_norm_eps").get<float>();
        require(std::isfinite(epsilon) && epsilon > 0.0f, "invalid RMSNorm epsilon");
        auto eos_value = config.at("eos_token_id");
        auto generation_path = directory / "generation_config.json";
        if (std::filesystem::exists(generation_path)) {
            auto generation = read_json(generation_path);
            if (generation.contains("eos_token_id"))
                eos_value = generation.at("eos_token_id");
        }
        if (!eos_value.is_array())
            eos_value = json::array({eos_value});
        for (const auto& value : eos_value) {
            auto token = unsigned_integer(value, "EOS token");
            require(token < vocabulary_size, "EOS token is outside the vocabulary");
            eos.push_back(static_cast<int>(token));
        }
        require(!eos.empty(), "no EOS tokens configured");
        path = directory / "model.safetensors";
        if (!std::filesystem::exists(path))
            throw std::runtime_error("expected model.safetensors; sharded checkpoints are not supported");
        std::ifstream file(path, std::ios::binary);
        if (!file)
            throw std::runtime_error("cannot open model.safetensors");
        auto file_bytes = std::filesystem::file_size(path);
        require(file_bytes >= 8, "truncated Safetensors header length");
        unsigned char bytes[8];
        file.read(reinterpret_cast<char*>(bytes), 8);
        std::uint64_t header_bytes = 0;
        for (int i = 0; i < 8; ++i)
            header_bytes |= static_cast<std::uint64_t>(bytes[i]) << (8 * i);
        require(header_bytes > 0 && header_bytes <= 16 * 1024 * 1024 && header_bytes <= file_bytes - 8,
                "invalid or truncated Safetensors header");
        std::string header(static_cast<std::size_t>(header_bytes), '\0');
        file.read(header.data(), static_cast<std::streamsize>(header_bytes));
        require(static_cast<bool>(file), "truncated Safetensors header");
        auto tensors = json::parse(header);
        require(tensors.is_object(), "Safetensors header must be an object");
        data_start = 8 + header_bytes;
        data_bytes = file_bytes - data_start;
        std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
        for (const auto& [name, tensor] : tensors.items()) {
            if (name == "__metadata__")
                continue;
            require(tensor.at("dtype") == "BF16", name + " must use BF16");
            const auto& shape = tensor.at("shape");
            require(shape.is_array() && !shape.empty(), name + " has an invalid shape");
            std::uint64_t elements = 1;
            for (const auto& dimension : shape) {
                auto size = unsigned_integer(dimension, name + " shape");
                require(size > 0 && size <= std::numeric_limits<std::uint64_t>::max() / elements,
                        name + " shape overflows");
                elements *= size;
            }
            require(elements <= std::numeric_limits<std::uint64_t>::max() / sizeof(Bf16),
                    name + " byte size overflows");
            const auto& offsets_json = tensor.at("data_offsets");
            require(offsets_json.is_array() && offsets_json.size() == 2, name + " has invalid offsets");
            auto begin = unsigned_integer(offsets_json.at(0), name + " offset");
            auto end = unsigned_integer(offsets_json.at(1), name + " offset");
            require(begin <= end && end <= data_bytes && begin % sizeof(Bf16) == 0 &&
                        end - begin == elements * sizeof(Bf16),
                    name + " has invalid or truncated tensor data");
            offsets.emplace(name, begin);
            ranges.emplace_back(begin, end);
        }
        std::sort(ranges.begin(), ranges.end());
        std::uint64_t end = 0;
        for (const auto& range : ranges) {
            require(range.first == end, "Safetensors data overlaps or contains gaps");
            end = range.second;
        }
        require(end == data_bytes, "unexpected trailing Safetensors data");
        auto check_shape = [&](const std::string& name, const std::vector<int>& shape) {
            require(tensors.contains(name), "missing tensor " + name);
            require(tensors.at(name).at("shape") == json(shape), "wrong tensor shape for " + name);
        };
        check_shape("model.embed_tokens.weight", {vocabulary_size, k::hidden});
        check_shape("model.norm.weight", {k::hidden});
        for (int layer = 0; layer < k::layers; ++layer) {
            auto prefix = "model.layers." + std::to_string(layer) + ".";
            check_shape(prefix + "input_layernorm.weight", {k::hidden});
            check_shape(prefix + "post_attention_layernorm.weight", {k::hidden});
            check_shape(prefix + "self_attn.q_proj.weight", {k::hidden, k::hidden});
            check_shape(prefix + "self_attn.k_proj.weight", {k::kv_width, k::hidden});
            check_shape(prefix + "self_attn.v_proj.weight", {k::kv_width, k::hidden});
            check_shape(prefix + "self_attn.o_proj.weight", {k::hidden, k::hidden});
            check_shape(prefix + "mlp.gate_proj.weight", {k::intermediate, k::hidden});
            check_shape(prefix + "mlp.up_proj.weight", {k::intermediate, k::hidden});
            check_shape(prefix + "mlp.down_proj.weight", {k::hidden, k::intermediate});
        }
        require(!tensors.contains("lm_head.weight"), "expected a checkpoint with shared, omitted lm_head weights");
    }
};

struct LayerWeights
{
    const Bf16 *input_norm, *post_norm, *query, *key, *value, *output, *gate, *up, *down;
};

void validate_tokens(const std::vector<int>& tokens)
{
    for (int token : tokens)
        require(token >= 0 && token < vocabulary_size, "token ID is outside the vocabulary");
}

}

struct Engine::State
{
    std::thread::id owner = std::this_thread::get_id();
    bool failed = false;
    std::string device;
    float epsilon;
    float rope_factor;
    std::vector<int> eos;
    cublasHandle_t blas = nullptr;
    DeviceBuffer<unsigned char> weight_data;
    DeviceBuffer<Bf16> cache, hidden_state, normalized, query, key, value, attention_output, projected, gate, up,
        logits;
    // tokens, slots, and positions packed back to back, rows entries each.
    DeviceBuffer<int> gpu_indices, gpu_selected;
    int* host_indices = nullptr;
    int* host_selected = nullptr;
    DeviceBuffer<unsigned char> blas_workspace;
    bool return_logits = true;
    bool use_graphs = false;
    cudaStream_t stream = nullptr;
    // graphs[rows] replays one decode step of that batch size.
    std::array<cudaGraphExec_t, max_requests + 1> graphs{};
    const Bf16* embedding_weight = nullptr;
    const Bf16* final_norm = nullptr;
    std::array<LayerWeights, k::layers> weights{};
    std::array<RequestId, max_requests> ids;
    std::array<int, max_requests> lengths{};

    State()
    {
        ids.fill(-1);
    }

    ~State()
    {
        cudaDeviceSynchronize();
        for (auto graph : graphs)
            if (graph)
                cudaGraphExecDestroy(graph);
        if (blas)
            cublasDestroy(blas);
        if (stream)
            cudaStreamDestroy(stream);
        if (host_indices)
            cudaFreeHost(host_indices);
        if (host_selected)
            cudaFreeHost(host_selected);
    }

    void check_owner() const
    {
        if (std::this_thread::get_id() != owner)
            throw std::logic_error("Engine must be called by its creating thread");
        if (failed)
            throw std::runtime_error("Engine cannot continue after a GPU failure");
    }

    void load(const std::filesystem::path& directory)
    {
        ModelFile model(directory);
        epsilon = model.epsilon;
        rope_factor = model.rope_factor;
        eos = model.eos;
        int device_id = 0;
        check_cuda(cudaGetDevice(&device_id), "get CUDA device");
        cudaDeviceProp properties{};
        check_cuda(cudaGetDeviceProperties(&properties, device_id), "get CUDA device properties");
        device = properties.name;
        check_blas(cublasCreate(&blas), "create cuBLAS handle");
        check_blas(cublasSetMathMode(blas, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION),
                   "set FP32 projection accumulation");
        check_cuda(cudaStreamCreate(&stream), "create CUDA stream");
        check_blas(cublasSetStream(blas, stream), "set cuBLAS stream");
        std::size_t free_bytes = 0, total_bytes = 0;
        check_cuda(cudaMemGetInfo(&free_bytes, &total_bytes), "get GPU memory budget");
        constexpr std::size_t rows = max_prompt_tokens;
        constexpr std::size_t workspace_bytes =
            sizeof(Bf16) *
                (rows * (5 * k::hidden + 2 * k::kv_width + 2 * k::intermediate) + max_requests * vocabulary_size) +
            sizeof(int) * (3 * rows + max_requests) + blas_workspace_bytes;
        constexpr std::size_t reserve_bytes = 64 * 1024 * 1024;
        require(model.data_bytes <= free_bytes && cache_bytes <= free_bytes - model.data_bytes &&
                    workspace_bytes + reserve_bytes <= free_bytes - model.data_bytes - cache_bytes,
                "not enough free GPU memory for weights, KV cache, and workspace");
        weight_data.allocate(static_cast<std::size_t>(model.data_bytes));
        std::ifstream file(model.path, std::ios::binary);
        if (!file)
            throw std::runtime_error("cannot reopen model.safetensors");
        file.seekg(static_cast<std::streamoff>(model.data_start));
        std::vector<unsigned char> chunk(16 * 1024 * 1024);
        for (std::uint64_t offset = 0; offset < model.data_bytes;) {
            auto count = std::min<std::uint64_t>(chunk.size(), model.data_bytes - offset);
            file.read(reinterpret_cast<char*>(chunk.data()), static_cast<std::streamsize>(count));
            if (!file)
                throw std::runtime_error("truncated model data while loading");
            check_cuda(cudaMemcpy(weight_data.data + offset, chunk.data(), static_cast<std::size_t>(count),
                                  cudaMemcpyHostToDevice),
                       "load model weights");
            offset += count;
        }
        auto tensor = [&](const std::string& name) {
            return reinterpret_cast<const Bf16*>(weight_data.data + model.offsets.at(name));
        };
        embedding_weight = tensor("model.embed_tokens.weight");
        final_norm = tensor("model.norm.weight");
        for (int layer = 0; layer < k::layers; ++layer) {
            auto prefix = "model.layers." + std::to_string(layer) + ".";
            weights[layer] = {
                tensor(prefix + "input_layernorm.weight"),  tensor(prefix + "post_attention_layernorm.weight"),
                tensor(prefix + "self_attn.q_proj.weight"), tensor(prefix + "self_attn.k_proj.weight"),
                tensor(prefix + "self_attn.v_proj.weight"), tensor(prefix + "self_attn.o_proj.weight"),
                tensor(prefix + "mlp.gate_proj.weight"),    tensor(prefix + "mlp.up_proj.weight"),
                tensor(prefix + "mlp.down_proj.weight")};
        }
        cache.allocate(k::cache_elements);
        hidden_state.allocate(rows * k::hidden);
        normalized.allocate(rows * k::hidden);
        query.allocate(rows * k::hidden);
        key.allocate(rows * k::kv_width);
        value.allocate(rows * k::kv_width);
        attention_output.allocate(rows * k::hidden);
        projected.allocate(rows * k::hidden);
        gate.allocate(rows * k::intermediate);
        up.allocate(rows * k::intermediate);
        logits.allocate(max_requests * vocabulary_size);
        blas_workspace.allocate(blas_workspace_bytes);
        check_blas(cublasSetWorkspace(blas, blas_workspace.data, blas_workspace_bytes), "set cuBLAS workspace");
        gpu_indices.allocate(3 * rows);
        gpu_selected.allocate(max_requests);
        check_cuda(cudaMallocHost(reinterpret_cast<void**>(&host_indices), 3 * rows * sizeof(int)),
                   "allocate pinned batch indices");
        check_cuda(cudaMallocHost(reinterpret_cast<void**>(&host_selected), max_requests * sizeof(int)),
                   "allocate pinned selected tokens");
    }

    int slot_for(RequestId id) const
    {
        require(id >= 0, "request ID must be nonnegative");
        auto found = std::find(ids.begin(), ids.end(), id);
        require(found != ids.end(), "unknown request ID");
        return static_cast<int>(found - ids.begin());
    }

    void project(const Bf16* input, const Bf16* weight, Bf16* output, int rows, int input_width, int output_width)
    {
        float alpha = 1.0f, beta = 0.0f;
        check_blas(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, output_width, rows, input_width, &alpha, weight,
                                CUDA_R_16BF, input_width, input, CUDA_R_16BF, input_width, &beta, output, CUDA_R_16BF,
                                output_width, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                   "BF16 projection");
    }

    // Enqueues one transformer pass over `rows` packed tokens on `stream`.
    // Prefill projects only the final row to logits.
    void enqueue_layers(int rows, bool prefill)
    {
        const int* gpu_tokens = gpu_indices.data;
        const int* gpu_slots = gpu_indices.data + rows;
        const int* gpu_positions = gpu_indices.data + 2 * rows;
        k::embedding(gpu_tokens, embedding_weight, hidden_state.data, rows, stream);
        for (int layer = 0; layer < k::layers; ++layer) {
            const auto& w = weights[layer];
            k::rms_norm(hidden_state.data, w.input_norm, normalized.data, rows, k::hidden, epsilon, stream);
            project(normalized.data, w.query, query.data, rows, k::hidden, k::hidden);
            project(normalized.data, w.key, key.data, rows, k::hidden, k::kv_width);
            project(normalized.data, w.value, value.data, rows, k::hidden, k::kv_width);
            k::rope(query.data, gpu_positions, rows, k::query_heads, rope_factor, stream);
            k::rope(key.data, gpu_positions, rows, k::kv_heads, rope_factor, stream);
            k::store_kv(key.data, value.data, cache.data, gpu_slots, gpu_positions, rows, layer, stream);
            k::attention(query.data, cache.data, gpu_slots, gpu_positions, attention_output.data, rows, layer,
                         stream);
            project(attention_output.data, w.output, projected.data, rows, k::hidden, k::hidden);
            k::residual(hidden_state.data, projected.data, rows, stream);
            k::rms_norm(hidden_state.data, w.post_norm, normalized.data, rows, k::hidden, epsilon, stream);
            project(normalized.data, w.gate, gate.data, rows, k::hidden, k::intermediate);
            project(normalized.data, w.up, up.data, rows, k::hidden, k::intermediate);
            k::silu_product(gate.data, up.data, rows, stream);
            project(gate.data, w.down, projected.data, rows, k::intermediate, k::hidden);
            k::residual(hidden_state.data, projected.data, rows, stream);
        }
        int output_rows = prefill ? 1 : rows;
        const Bf16* last_hidden = hidden_state.data + (prefill ? (rows - 1) * k::hidden : 0);
        k::rms_norm(last_hidden, final_norm, normalized.data, output_rows, k::hidden, epsilon, stream);
        project(normalized.data, embedding_weight, logits.data, output_rows, k::hidden, vocabulary_size);
    }

    void upload_indices(int rows)
    {
        check_cuda(cudaMemcpyAsync(gpu_indices.data, host_indices, 3 * rows * sizeof(int), cudaMemcpyHostToDevice,
                                   stream),
                   "copy batch indices to GPU");
    }

    void enqueue_selection(int output_rows)
    {
        k::argmax(logits.data, gpu_selected.data, output_rows, vocabulary_size, stream);
        check_cuda(cudaMemcpyAsync(host_selected, gpu_selected.data, output_rows * sizeof(int),
                                   cudaMemcpyDeviceToHost, stream),
                   "read selected tokens");
    }

    // Captures the whole decode step, including both host copies, once per
    // batch size. Replays read the indices from the same pinned buffer.
    cudaGraphExec_t decode_graph(int rows)
    {
        if (graphs[rows])
            return graphs[rows];
        cudaGraph_t graph = nullptr;
        check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin decode capture");
        try {
            upload_indices(rows);
            enqueue_layers(rows, false);
            enqueue_selection(rows);
        } catch (...) {
            cudaStreamEndCapture(stream, &graph);
            if (graph)
                cudaGraphDestroy(graph);
            throw;
        }
        check_cuda(cudaStreamEndCapture(stream, &graph), "end decode capture");
        cudaGraphExec_t exec = nullptr;
        auto status = cudaGraphInstantiate(&exec, graph, 0);
        cudaGraphDestroy(graph);
        check_cuda(status, "instantiate decode graph");
        graphs[rows] = exec;
        return exec;
    }

    std::vector<TokenOutput> forward(const std::vector<int>& tokens, const std::vector<int>& slots,
                                     const std::vector<int>& positions, bool prefill)
    {
        int rows = static_cast<int>(tokens.size());
        // The previous step ended with a stream synchronization, so its copy
        // from host_indices has finished and the buffer can be rewritten.
        std::copy(tokens.begin(), tokens.end(), host_indices);
        std::copy(slots.begin(), slots.end(), host_indices + rows);
        std::copy(positions.begin(), positions.end(), host_indices + 2 * rows);
        int output_rows = prefill ? 1 : rows;
        if (!prefill && use_graphs && !return_logits) {
            check_cuda(cudaGraphLaunch(decode_graph(rows), stream), "launch decode graph");
            return read_selected(output_rows);
        }
        upload_indices(rows);
        enqueue_layers(rows, prefill);
        if (!return_logits) {
            enqueue_selection(output_rows);
            return read_selected(output_rows);
        }
        std::vector<Bf16> host_logits(static_cast<std::size_t>(output_rows) * vocabulary_size);
        check_cuda(cudaMemcpyAsync(host_logits.data(), logits.data, host_logits.size() * sizeof(Bf16),
                                   cudaMemcpyDeviceToHost, stream),
                   "read output logits");
        check_cuda(cudaStreamSynchronize(stream), "complete inference step");
        std::vector<TokenOutput> outputs;
        outputs.reserve(output_rows);
        for (int row = 0; row < output_rows; ++row) {
            TokenOutput output{0, std::vector<float>(vocabulary_size)};
            for (int token = 0; token < vocabulary_size; ++token) {
                float logit = __bfloat162float(host_logits[static_cast<std::size_t>(row) * vocabulary_size + token]);
                if (!std::isfinite(logit))
                    throw std::runtime_error("inference produced a nonfinite logit");
                output.logits[token] = logit;
            }
            output.token =
                static_cast<int>(std::max_element(output.logits.begin(), output.logits.end()) - output.logits.begin());
            outputs.push_back(std::move(output));
        }
        return outputs;
    }

    // Greedy selection without copying logits to the CPU. The kernel matches
    // std::max_element on the BF16 values: ties choose the lowest token ID.
    std::vector<TokenOutput> read_selected(int output_rows)
    {
        check_cuda(cudaStreamSynchronize(stream), "complete inference step");
        std::vector<TokenOutput> outputs;
        outputs.reserve(output_rows);
        for (int row = 0; row < output_rows; ++row) {
            if (host_selected[row] < 0)
                throw std::runtime_error("inference produced a nonfinite logit");
            outputs.push_back({host_selected[row], {}});
        }
        return outputs;
    }
};

Engine::Engine(const std::filesystem::path& model_dir, EngineOptions options) : state(std::make_unique<State>())
{
    state->return_logits = options.return_logits;
    state->use_graphs = options.cuda_graphs;
    state->load(model_dir);
}

Engine::~Engine() = default;

TokenOutput Engine::prefill(RequestId id, const std::vector<int>& prompt)
{
    state->check_owner();
    require(id >= 0, "request ID must be nonnegative");
    require(std::find(state->ids.begin(), state->ids.end(), id) == state->ids.end(), "request ID is already active");
    require(!prompt.empty() && prompt.size() <= max_prompt_tokens, "prompt length must be between 1 and 512");
    validate_tokens(prompt);
    auto free_slot = std::find(state->ids.begin(), state->ids.end(), -1);
    require(free_slot != state->ids.end(), "all 16 request slots are in use");
    int slot = static_cast<int>(free_slot - state->ids.begin());
    int length = static_cast<int>(prompt.size());
    std::vector<int> slots(prompt.size(), slot), positions(prompt.size());
    for (int i = 0; i < length; ++i)
        positions[i] = i;
    try {
        state->ids[slot] = id;
        auto output = state->forward(prompt, slots, positions, true);
        state->lengths[slot] = length;
        return std::move(output.front());
    } catch (...) {
        state->failed = true;
        throw;
    }
}

std::vector<TokenOutput> Engine::decode_step(const std::vector<RequestId>& ids, const std::vector<int>& last_tokens)
{
    state->check_owner();
    require(!ids.empty() && ids.size() <= max_requests && ids.size() == last_tokens.size(),
            "decode IDs and tokens must have matching lengths from 1 to 16");
    validate_tokens(last_tokens);
    std::set<RequestId> unique_ids;
    std::vector<int> slots, positions;
    for (auto id : ids) {
        require(unique_ids.insert(id).second, "duplicate request ID in decode batch");
        int slot = state->slot_for(id);
        int position = state->lengths[slot];
        require(position < max_sequence_tokens - 1, "request has reached the 2048-token total limit");
        slots.push_back(slot);
        positions.push_back(position);
    }
    try {
        auto output = state->forward(last_tokens, slots, positions, false);
        for (int slot : slots)
            ++state->lengths[slot];
        return output;
    } catch (...) {
        state->failed = true;
        throw;
    }
}

void Engine::release(RequestId id)
{
    state->check_owner();
    int slot = state->slot_for(id);
    try {
        check_cuda(cudaDeviceSynchronize(), "complete request before release");
    } catch (...) {
        state->failed = true;
        throw;
    }
    state->ids[slot] = -1;
    state->lengths[slot] = 0;
}

const std::vector<int>& Engine::eos_tokens() const
{
    return state->eos;
}

const std::string& Engine::device_name() const
{
    return state->device;
}

void Engine::set_return_logits(bool enabled)
{
    state->check_owner();
    state->return_logits = enabled;
}

void Engine::set_cuda_graphs(bool enabled)
{
    state->check_owner();
    state->use_graphs = enabled;
}

}
