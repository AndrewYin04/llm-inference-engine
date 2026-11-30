// Adapted from tiny-vllm (Apache-2.0); changed loader, ownership, request API, and inference flow.
#include "engine.h"
#include "gemm.h"
#include "kernels.cuh"
#include "json.hpp"

#include <cublasLt.h>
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

#if __has_include(<nvtx3/nvToolsExt.h>)
#include <nvtx3/nvToolsExt.h>
#define INFERENCE_NVTX 1
#endif

namespace inference {
namespace {

// Names a CPU time range in Nsight Systems traces; free without NVTX.
struct Range
{
#ifdef INFERENCE_NVTX
    explicit Range(const std::string& name)
    {
        nvtxRangePushA(name.c_str());
    }
    ~Range()
    {
        nvtxRangePop();
    }
#else
    explicit Range(const std::string&) {}
#endif
    Range(const Range&) = delete;
    Range& operator=(const Range&) = delete;
};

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
    std::map<std::string, std::uint64_t> sizes;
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
            sizes.emplace(name, end - begin);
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
    const Bf16 *input_norm, *post_norm, *qkv, *output, *gate_up, *down;
};

void validate_tokens(const std::vector<int>& tokens)
{
    for (int token : tokens)
        require(token >= 0 && token < vocabulary_size, "token ID is outside the vocabulary");
}

// Operation classes for --op-timing.
enum Op
{
    op_upload,
    op_embedding,
    op_norm,
    op_projection,
    op_rope,
    op_kv_store,
    op_attention,
    op_residual,
    op_activation,
    op_output,
    op_count
};
constexpr const char* op_names[op_count] = {"upload",   "embedding", "norm",     "projection", "rope",
                                            "kv_store", "attention", "residual", "activation", "output"};

}

const char* to_string(AttentionKernel value)
{
    return value == AttentionKernel::naive ? "naive" : "fast";
}
const char* to_string(GemmMode value)
{
    return value == GemmMode::separate ? "separate"
           : value == GemmMode::fused  ? "fused"
           : value == GemmMode::lt     ? "lt"
                                       : "custom";
}
EngineOptions optimized_options()
{
    int device = 0, major = 0;
    check_cuda(cudaGetDevice(&device), "get CUDA device");
    check_cuda(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device),
               "get compute capability");
    EngineOptions options;
    options.attention = AttentionKernel::fast;
    options.fused_norm = true;
    options.gemm = major >= 8 ? GemmMode::lt : GemmMode::custom;
    options.output = OutputMode::gpu;
    options.cuda_graphs = true;
    return options;
}

const char* to_string(OutputMode value)
{
    return value == OutputMode::cpu ? "cpu" : value == OutputMode::gpu ? "gpu" : "fused";
}

struct Engine::State
{
    std::thread::id owner = std::this_thread::get_id();
    bool failed = false;
    std::string device;
    float epsilon;
    float rope_factor;
    std::vector<int> eos;
    EngineOptions options;
    cudaStream_t stream = nullptr;
    std::unique_ptr<Projector> projector;
    DeviceBuffer<unsigned char> weight_data, blas_workspace;
    DeviceBuffer<Bf16> cache, hidden_state, normalized, qkv, attention_output, projected, gate_up, logits, gathered,
        gathered_norm;
    // tokens, slots, positions, and gather rows packed back to back.
    DeviceBuffer<int> gpu_indices, gpu_selected, block_tokens;
    DeviceBuffer<float> block_values;
    int* host_indices = nullptr;
    int* host_selected = nullptr;
    int logits_blocks = 0;
    const Bf16* embedding_weight = nullptr;
    const Bf16* final_norm = nullptr;
    std::array<LayerWeights, k::layers> weights{};
    std::array<RequestId, max_requests> ids;
    std::array<int, max_requests> lengths{};
    // graphs[rows] replays a decode step of that batch size; captured lazily.
    std::array<cudaGraphExec_t, max_requests + 1> graphs{};
    EngineOptions graph_options;  // options the captured graphs were built with
    bool capturing = false;
    // Timing: one event pair per forward always, per operation with op_timing.
    cudaEvent_t forward_begin = nullptr, forward_end = nullptr;
    std::vector<cudaEvent_t> event_pool;
    std::vector<std::pair<Op, std::size_t>> pending;  // (op, index of its begin event)
    std::size_t events_used = 0;
    EngineTimes times;

    State()
    {
        ids.fill(-1);
    }

    ~State()
    {
        cudaDeviceSynchronize();
        destroy_graphs();
        for (auto event : event_pool)
            cudaEventDestroy(event);
        if (forward_begin)
            cudaEventDestroy(forward_begin);
        if (forward_end)
            cudaEventDestroy(forward_end);
        projector.reset();
        if (stream)
            cudaStreamDestroy(stream);
        if (host_indices)
            cudaFreeHost(host_indices);
        if (host_selected)
            cudaFreeHost(host_selected);
    }

    void destroy_graphs()
    {
        for (auto& graph : graphs)
            if (graph) {
                cudaGraphExecDestroy(graph);
                graph = nullptr;
            }
    }

    void check_owner() const
    {
        if (std::this_thread::get_id() != owner)
            throw std::logic_error("Engine must be called by its creating thread");
        if (failed)
            throw std::runtime_error("Engine cannot continue after a GPU failure");
    }

    void set_options(const EngineOptions& next)
    {
        require(!(next.cuda_graphs && next.output == OutputMode::cpu),
                "CUDA graphs need GPU token selection (--output gpu or fused)");
        if (next.attention != graph_options.attention || next.fused_norm != graph_options.fused_norm ||
            next.gemm != graph_options.gemm || next.output != graph_options.output ||
            next.fused_rope_cache != graph_options.fused_rope_cache)
            destroy_graphs();
        options = next;
    }

    // Lays the weights out so each layer's query/key/value and gate/up matrices
    // are adjacent: one buffer then serves both separate and fused projections.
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
        check_cuda(cudaStreamCreate(&stream), "create CUDA stream");
        check_cuda(cudaEventCreate(&forward_begin), "create timing event");
        check_cuda(cudaEventCreate(&forward_end), "create timing event");

        std::vector<std::string> order = {"model.embed_tokens.weight", "model.norm.weight"};
        for (int layer = 0; layer < k::layers; ++layer) {
            auto prefix = "model.layers." + std::to_string(layer) + ".";
            for (const char* name : {"input_layernorm", "post_attention_layernorm", "self_attn.q_proj",
                                     "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj",
                                     "mlp.up_proj", "mlp.down_proj"})
                order.push_back(prefix + name + ".weight");
        }
        std::map<std::string, std::uint64_t> placed;
        std::uint64_t total = 0;
        for (const auto& name : order) {
            // Adjacent pairs stay contiguous; matrix sizes are multiples of 256 bytes.
            total = (total + 255) / 256 * 256;
            placed[name] = total;
            total += model.sizes.at(name);
        }
        const bool contiguous = [&] {
            for (int layer = 0; layer < k::layers; ++layer) {
                auto prefix = "model.layers." + std::to_string(layer) + ".";
                auto at = [&](const char* name) { return placed.at(prefix + name + ".weight"); };
                auto size = [&](const char* name) { return model.sizes.at(prefix + name + ".weight"); };
                if (at("self_attn.k_proj") != at("self_attn.q_proj") + size("self_attn.q_proj") ||
                    at("self_attn.v_proj") != at("self_attn.k_proj") + size("self_attn.k_proj") ||
                    at("mlp.up_proj") != at("mlp.gate_proj") + size("mlp.gate_proj"))
                    return false;
            }
            return true;
        }();
        require(contiguous, "fused weight layout is not contiguous");

        std::size_t free_bytes = 0, total_bytes = 0;
        check_cuda(cudaMemGetInfo(&free_bytes, &total_bytes), "get GPU memory budget");
        constexpr std::size_t rows = max_prompt_tokens;
        logits_blocks = k::logits_argmax_blocks();
        const std::size_t workspace_bytes =
            sizeof(Bf16) * (rows * (3 * k::hidden + k::qkv_width + k::gate_up_width) +
                            max_requests * (vocabulary_size + 2 * k::hidden)) +
            sizeof(int) * (4 * rows + max_requests * (1 + logits_blocks)) +
            sizeof(float) * max_requests * logits_blocks + blas_workspace_bytes;
        constexpr std::size_t reserve_bytes = 64 * 1024 * 1024;
        require(total <= free_bytes && cache_bytes <= free_bytes - total &&
                    workspace_bytes + reserve_bytes <= free_bytes - total - cache_bytes,
                "not enough free GPU memory for weights, KV cache, and workspace");
        weight_data.allocate(static_cast<std::size_t>(total));
        std::ifstream file(model.path, std::ios::binary);
        if (!file)
            throw std::runtime_error("cannot reopen model.safetensors");
        std::vector<char> staging;
        for (const auto& name : order) {
            auto bytes = model.sizes.at(name);
            staging.resize(static_cast<std::size_t>(bytes));
            file.seekg(static_cast<std::streamoff>(model.data_start + model.offsets.at(name)));
            file.read(staging.data(), static_cast<std::streamsize>(bytes));
            if (!file)
                throw std::runtime_error("truncated model data while loading " + name);
            check_cuda(cudaMemcpy(weight_data.data + placed.at(name), staging.data(), static_cast<std::size_t>(bytes),
                                  cudaMemcpyHostToDevice),
                       "load model weights");
        }
        auto tensor = [&](const std::string& name) {
            return reinterpret_cast<const Bf16*>(weight_data.data + placed.at(name));
        };
        embedding_weight = tensor("model.embed_tokens.weight");
        final_norm = tensor("model.norm.weight");
        for (int layer = 0; layer < k::layers; ++layer) {
            auto prefix = "model.layers." + std::to_string(layer) + ".";
            weights[layer] = {tensor(prefix + "input_layernorm.weight"),
                              tensor(prefix + "post_attention_layernorm.weight"),
                              tensor(prefix + "self_attn.q_proj.weight"),
                              tensor(prefix + "self_attn.o_proj.weight"),
                              tensor(prefix + "mlp.gate_proj.weight"),
                              tensor(prefix + "mlp.down_proj.weight")};
        }
        cache.allocate(k::cache_elements);
        hidden_state.allocate(rows * k::hidden);
        normalized.allocate(rows * k::hidden);
        qkv.allocate(rows * k::qkv_width);
        attention_output.allocate(rows * k::hidden);
        projected.allocate(rows * k::hidden);
        gate_up.allocate(rows * k::gate_up_width);
        logits.allocate(max_requests * vocabulary_size);
        gathered.allocate(max_requests * k::hidden);
        gathered_norm.allocate(max_requests * k::hidden);
        blas_workspace.allocate(blas_workspace_bytes);
        projector = std::make_unique<Projector>(stream, blas_workspace.data, blas_workspace_bytes);
        gpu_indices.allocate(4 * rows);
        gpu_selected.allocate(max_requests);
        block_tokens.allocate(max_requests * logits_blocks);
        block_values.allocate(max_requests * logits_blocks);
        check_cuda(cudaMallocHost(reinterpret_cast<void**>(&host_indices), 4 * rows * sizeof(int)),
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

    // ------------------------------------------------------------ timing

    template <class Work>
    void timed(Op op, Work&& work)
    {
        if (!options.op_timing || capturing) {
            work();
            return;
        }
        if (events_used + 2 > event_pool.size())
            for (int i = 0; i < 64; ++i) {
                cudaEvent_t event;
                check_cuda(cudaEventCreate(&event), "create timing event");
                event_pool.push_back(event);
            }
        check_cuda(cudaEventRecord(event_pool[events_used], stream), "record timing event");
        work();
        check_cuda(cudaEventRecord(event_pool[events_used + 1], stream), "record timing event");
        pending.emplace_back(op, events_used);
        events_used += 2;
    }

    // Called after the stream synchronized.
    void collect_times(bool prefill, int rows)
    {
        float elapsed = 0;
        check_cuda(cudaEventElapsedTime(&elapsed, forward_begin, forward_end), "read forward time");
        auto& phase = prefill ? times.prefill : times.decode;
        phase.gpu_ms += elapsed;
        phase.calls += 1;
        phase.rows += rows;
        for (auto [op, index] : pending) {
            float ms = 0;
            check_cuda(cudaEventElapsedTime(&ms, event_pool[index], event_pool[index + 1]), "read op time");
            phase.op_ms[op_names[op]] += ms;
        }
        pending.clear();
        events_used = 0;
    }

    // ------------------------------------------------------------ projections

    // output[rows, n] (row stride ldc) = input[rows, k] (row stride lda) * weight[n, k]^T
    void project(const Bf16* input, int lda, const Bf16* weight, Bf16* output, int ldc, int rows, int k, int n)
    {
        projector->capturing = capturing;
        const auto backend = options.gemm == GemmMode::lt       ? Projector::Backend::lt
                             : options.gemm == GemmMode::custom ? Projector::Backend::custom
                                                                : Projector::Backend::gemm_ex;
        projector->project(backend, input, lda, weight, output, ldc, rows, k, n);
    }

    // ------------------------------------------------------------ forward pass

    const int* gpu_tokens() const { return gpu_indices.data; }

    // Enqueues the transformer layers over `rows` packed tokens. Afterwards the
    // last residual stream is in hidden_state; with fused norms, `normalized`
    // also holds the final RMSNorm of every row.
    void enqueue_layers(int rows, int max_length)
    {
        const int* slots = gpu_indices.data + rows;
        const int* positions = gpu_indices.data + 2 * rows;
        const bool fast_attention = options.attention == AttentionKernel::fast;
        const bool fused = options.fused_norm;
        Bf16* query = qkv.data;
        Bf16* key = qkv.data + k::hidden;
        Bf16* value = key + k::kv_width;
        timed(op_embedding, [&] { k::embedding(gpu_tokens(), embedding_weight, hidden_state.data, rows, stream); });
        if (fused)
            timed(op_norm, [&] {
                k::rms_norm_fast(hidden_state.data, weights[0].input_norm, normalized.data, rows, epsilon, stream);
            });
        for (int layer = 0; layer < k::layers; ++layer) {
            const auto& w = weights[layer];
            if (!fused)
                timed(op_norm, [&] {
                    k::rms_norm(hidden_state.data, w.input_norm, normalized.data, rows, k::hidden, epsilon, stream);
                });
            timed(op_projection, [&] {
                if (options.gemm == GemmMode::separate) {
                    project(normalized.data, k::hidden, w.qkv, query, k::qkv_width, rows, k::hidden, k::hidden);
                    project(normalized.data, k::hidden, w.qkv + k::hidden * k::hidden, key, k::qkv_width, rows,
                            k::hidden, k::kv_width);
                    project(normalized.data, k::hidden, w.qkv + (k::hidden + k::kv_width) * k::hidden, value,
                            k::qkv_width, rows, k::hidden, k::kv_width);
                } else {
                    project(normalized.data, k::hidden, w.qkv, qkv.data, k::qkv_width, rows, k::hidden, k::qkv_width);
                }
            });
            timed(op_rope, [&] {
                if (options.fused_rope_cache) {
                    k::rope_store_kv(qkv.data, k::qkv_width, cache.data, slots, positions, rows, layer,
                                     rope_factor, stream);
                } else if (fused) {
                    k::rope_qk(qkv.data, k::qkv_width, positions, rows, rope_factor, stream);
                } else {
                    k::rope(query, k::qkv_width, positions, rows, k::query_heads, rope_factor, stream);
                    k::rope(key, k::qkv_width, positions, rows, k::kv_heads, rope_factor, stream);
                }
            });
            if (!options.fused_rope_cache) {
                timed(op_kv_store, [&] {
                    if (fast_attention)
                        k::store_kv_fast(key, value, k::qkv_width, cache.data, slots, positions, rows, layer, stream);
                    else
                        k::store_kv(key, value, k::qkv_width, cache.data, slots, positions, rows, layer, stream);
                });
            }
            timed(op_attention, [&] {
                if (fast_attention)
                    k::attention_fast(query, k::qkv_width, cache.data, slots, positions, attention_output.data, rows,
                                      layer, max_length, stream);
                else
                    k::attention(query, k::qkv_width, cache.data, slots, positions, attention_output.data, rows,
                                 layer, stream);
            });
            timed(op_projection, [&] {
                project(attention_output.data, k::hidden, w.output, projected.data, k::hidden, rows, k::hidden,
                        k::hidden);
            });
            if (fused) {
                timed(op_residual, [&] {
                    k::add_rms_norm(hidden_state.data, projected.data, w.post_norm, normalized.data, rows, epsilon,
                                    stream);
                });
            } else {
                timed(op_residual, [&] { k::residual(hidden_state.data, projected.data, rows, stream); });
                timed(op_norm, [&] {
                    k::rms_norm(hidden_state.data, w.post_norm, normalized.data, rows, k::hidden, epsilon, stream);
                });
            }
            timed(op_projection, [&] {
                if (options.gemm == GemmMode::separate) {
                    project(normalized.data, k::hidden, w.gate_up, gate_up.data, k::gate_up_width, rows, k::hidden,
                            k::intermediate);
                    project(normalized.data, k::hidden, w.gate_up + static_cast<std::size_t>(k::intermediate) * k::hidden,
                            gate_up.data + k::intermediate, k::gate_up_width, rows, k::hidden, k::intermediate);
                } else {
                    project(normalized.data, k::hidden, w.gate_up, gate_up.data, k::gate_up_width, rows, k::hidden,
                            k::gate_up_width);
                }
            });
            timed(op_activation, [&] {
                if (fused)
                    k::silu_product_fast(gate_up.data, k::gate_up_width, rows, stream);
                else
                    k::silu_product(gate_up.data, gate_up.data + k::intermediate, k::gate_up_width, rows, stream);
            });
            timed(op_projection, [&] {
                project(gate_up.data, k::gate_up_width, w.down, projected.data, k::hidden, rows, k::intermediate,
                        k::hidden);
            });
            if (fused) {
                // The next layer's input norm, or the final norm after the last layer.
                const Bf16* next = layer + 1 < k::layers ? weights[layer + 1].input_norm : final_norm;
                timed(op_residual, [&] {
                    k::add_rms_norm(hidden_state.data, projected.data, next, normalized.data, rows, epsilon, stream);
                });
            } else {
                timed(op_residual, [&] { k::residual(hidden_state.data, projected.data, rows, stream); });
            }
        }
    }

    // Final norm, logits, and token selection for `outputs` rows. `last_rows`
    // (on the GPU after the indices) selects them when they are not all rows.
    // Returns the BF16 activations fed to the output projection.
    void enqueue_output(int rows, int outputs, const int* last_rows, bool single_last_row)
    {
        timed(op_output, [&] {
            const Bf16* x = nullptr;
            if (options.fused_norm) {
                if (single_last_row) {
                    x = normalized.data + static_cast<std::size_t>(rows - 1) * k::hidden;
                } else if (last_rows) {
                    k::gather_rows(normalized.data, last_rows, gathered.data, outputs, k::hidden, stream);
                    x = gathered.data;
                } else {
                    x = normalized.data;
                }
            } else {
                const Bf16* source = hidden_state.data;
                if (single_last_row) {
                    source = hidden_state.data + static_cast<std::size_t>(rows - 1) * k::hidden;
                } else if (last_rows) {
                    k::gather_rows(hidden_state.data, last_rows, gathered.data, outputs, k::hidden, stream);
                    source = gathered.data;
                }
                k::rms_norm(source, final_norm, gathered_norm.data, outputs, k::hidden, epsilon, stream);
                x = gathered_norm.data;
            }
            if (options.output == OutputMode::fused) {
                k::logits_argmax(x, embedding_weight, outputs, vocabulary_size, block_values.data, block_tokens.data,
                                 logits_blocks, gpu_selected.data, stream);
            } else {
                project(x, k::hidden, embedding_weight, logits.data, vocabulary_size, outputs, k::hidden,
                        vocabulary_size);
                if (options.output == OutputMode::gpu)
                    k::argmax(logits.data, gpu_selected.data, outputs, vocabulary_size, stream);
            }
            if (options.output != OutputMode::cpu)
                check_cuda(cudaMemcpyAsync(host_selected, gpu_selected.data, outputs * sizeof(int),
                                           cudaMemcpyDeviceToHost, stream),
                           "read selected tokens");
        });
    }

    void upload_indices(int count)
    {
        timed(op_upload, [&] {
            check_cuda(cudaMemcpyAsync(gpu_indices.data, host_indices, count * sizeof(int), cudaMemcpyHostToDevice,
                                       stream),
                       "copy batch indices to GPU");
        });
    }

    // Captures a decode step of `rows` requests, both host copies included.
    void capture_decode(int rows)
    {
        cudaGraph_t graph = nullptr;
        check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin decode capture");
        capturing = true;
        try {
            upload_indices(3 * rows);
            enqueue_layers(rows, max_sequence_tokens);
            enqueue_output(rows, rows, nullptr, false);
        } catch (...) {
            capturing = false;
            cudaStreamEndCapture(stream, &graph);
            if (graph)
                cudaGraphDestroy(graph);
            throw;
        }
        capturing = false;
        check_cuda(cudaStreamEndCapture(stream, &graph), "end decode capture");
        cudaGraphExec_t exec = nullptr;
        auto status = cudaGraphInstantiate(&exec, graph, 0);
        cudaGraphDestroy(graph);
        check_cuda(status, "instantiate decode graph");
        graphs[rows] = exec;
        graph_options = options;
    }

    // Runs one forward pass. `prompt_ends` lists, for a prefill, the index of
    // each prompt's last row; decode returns every row.
    std::vector<TokenOutput> forward(const std::vector<int>& tokens, const std::vector<int>& slots,
                                     const std::vector<int>& positions, const std::vector<int>& prompt_ends)
    {
        const bool prefill = !prompt_ends.empty();
        const int rows = static_cast<int>(tokens.size());
        const int outputs = prefill ? static_cast<int>(prompt_ends.size()) : rows;
        // The previous step synchronized the stream, so host_indices is free.
        std::copy(tokens.begin(), tokens.end(), host_indices);
        std::copy(slots.begin(), slots.end(), host_indices + rows);
        std::copy(positions.begin(), positions.end(), host_indices + 2 * rows);
        std::copy(prompt_ends.begin(), prompt_ends.end(), host_indices + 3 * rows);
        const bool use_graph = !prefill && options.cuda_graphs && !options.op_timing;
        Range range(std::string(prefill ? "prefill" : "decode") + " rows=" + std::to_string(rows) +
                    (prefill ? " prompts=" + std::to_string(outputs) : "") +
                    (use_graph && graphs[rows] ? " graph" : ""));
        check_cuda(cudaEventRecord(forward_begin, stream), "record timing event");
        if (use_graph && graphs[rows]) {
            check_cuda(cudaGraphLaunch(graphs[rows], stream), "launch decode graph");
        } else {
            const bool single = prefill && outputs == 1;
            upload_indices(single || !prefill ? 3 * rows : 3 * rows + outputs);
            int max_length = *std::max_element(positions.begin(), positions.end()) + 1;
            enqueue_layers(rows, max_length);
            enqueue_output(rows, outputs, prefill && !single ? gpu_indices.data + 3 * rows : nullptr, single);
        }
        check_cuda(cudaEventRecord(forward_end, stream), "record timing event");
        std::vector<TokenOutput> results;
        results.reserve(outputs);
        if (options.output == OutputMode::cpu) {
            std::vector<Bf16> host_logits(static_cast<std::size_t>(outputs) * vocabulary_size);
            check_cuda(cudaMemcpyAsync(host_logits.data(), logits.data, host_logits.size() * sizeof(Bf16),
                                       cudaMemcpyDeviceToHost, stream),
                       "read output logits");
            check_cuda(cudaStreamSynchronize(stream), "complete inference step");
            for (int row = 0; row < outputs; ++row) {
                TokenOutput output{0, std::vector<float>(vocabulary_size)};
                for (int token = 0; token < vocabulary_size; ++token) {
                    float logit = __bfloat162float(host_logits[static_cast<std::size_t>(row) * vocabulary_size + token]);
                    if (!std::isfinite(logit))
                        throw std::runtime_error("inference produced a nonfinite logit");
                    output.logits[token] = logit;
                }
                output.token = static_cast<int>(std::max_element(output.logits.begin(), output.logits.end()) -
                                                output.logits.begin());
                results.push_back(std::move(output));
            }
        } else {
            check_cuda(cudaStreamSynchronize(stream), "complete inference step");
            for (int row = 0; row < outputs; ++row) {
                if (host_selected[row] < 0)
                    throw std::runtime_error("inference produced a nonfinite logit");
                results.push_back({host_selected[row], {}});
            }
        }
        collect_times(prefill, rows);
        // Capture after a direct run, so the first step at each size has
        // already loaded modules and tuned cuBLASLt outside the capture.
        if (use_graph && !graphs[rows])
            capture_decode(rows);
        return results;
    }

    std::vector<TokenOutput> prefill(const std::vector<RequestId>& request_ids,
                                     const std::vector<std::vector<int>>& prompts)
    {
        require(!request_ids.empty() && request_ids.size() == prompts.size(), "prefill needs one prompt per ID");
        std::set<RequestId> unique;
        std::size_t total = 0;
        for (std::size_t i = 0; i < prompts.size(); ++i) {
            require(request_ids[i] >= 0, "request ID must be nonnegative");
            require(unique.insert(request_ids[i]).second, "duplicate request ID in prefill batch");
            require(std::find(ids.begin(), ids.end(), request_ids[i]) == ids.end(), "request ID is already active");
            require(!prompts[i].empty() && prompts[i].size() <= max_prompt_tokens,
                    "prompt length must be between 1 and 512");
            validate_tokens(prompts[i]);
            total += prompts[i].size();
        }
        require(total <= max_prompt_tokens, "a prefill batch holds at most 512 prompt tokens");
        require(static_cast<std::size_t>(std::count(ids.begin(), ids.end(), -1)) >= prompts.size(),
                "all 16 request slots are in use");
        std::vector<int> tokens, slots, positions, ends, assigned;
        for (std::size_t i = 0; i < prompts.size(); ++i) {
            int slot = static_cast<int>(std::find(ids.begin(), ids.end(), -1) - ids.begin());
            ids[slot] = request_ids[i];
            assigned.push_back(slot);
            for (std::size_t p = 0; p < prompts[i].size(); ++p) {
                tokens.push_back(prompts[i][p]);
                slots.push_back(slot);
                positions.push_back(static_cast<int>(p));
            }
            ends.push_back(static_cast<int>(tokens.size()) - 1);
        }
        try {
            auto outputs = forward(tokens, slots, positions, ends);
            for (std::size_t i = 0; i < prompts.size(); ++i)
                lengths[assigned[i]] = static_cast<int>(prompts[i].size());
            return outputs;
        } catch (...) {
            failed = true;
            throw;
        }
    }
};

Engine::Engine(const std::filesystem::path& model_dir, EngineOptions options) : state(std::make_unique<State>())
{
    state->set_options(options);
    state->load(model_dir);
}

Engine::~Engine() = default;

TokenOutput Engine::prefill(RequestId id, const std::vector<int>& prompt)
{
    state->check_owner();
    return std::move(state->prefill({id}, {prompt}).front());
}

std::vector<TokenOutput> Engine::prefill_batch(const std::vector<RequestId>& ids,
                                               const std::vector<std::vector<int>>& prompts)
{
    state->check_owner();
    return state->prefill(ids, prompts);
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
        auto output = state->forward(last_tokens, slots, positions, {});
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
        check_cuda(cudaStreamSynchronize(state->stream), "complete request before release");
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

void Engine::set_options(const EngineOptions& options)
{
    state->check_owner();
    state->set_options(options);
}

const EngineOptions& Engine::options() const
{
    return state->options;
}

const EngineTimes& Engine::times() const
{
    return state->times;
}

void Engine::reset_times()
{
    state->times = {};
}

}
