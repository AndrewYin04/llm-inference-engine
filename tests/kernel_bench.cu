// Kernel microbenchmarks and PyTorch-reference execution; no model weights needed.
//
//   kernel_bench --output bench.json [--quick]
//       Times each original kernel against its optimized replacement on random
//       BF16 data, checks that both agree, and records the results.
//   kernel_bench --profile-once
//       Runs every kernel variant once on a decode shape (16 rows, context
//       1024) and a prefill shape (512 rows), for Nsight Compute.
//   kernel_bench --verify DIR
//       Runs both versions on the cases in DIR/cases.json (written by
//       python/kernel_reference.py) and writes their outputs for comparison
//       with PyTorch.
#include "gemm.h"
#include "kernels.cuh"
#include "json.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

using json = nlohmann::json;
using Bf16 = __nv_bfloat16;
using namespace inference;
namespace k = inference::kernels;

namespace {

void check(cudaError_t status, const char* what)
{
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}

template <class T>
struct Buffer
{
    T* data = nullptr;
    std::size_t count = 0;
    explicit Buffer(std::size_t n) : count(n)
    {
        check(cudaMalloc(reinterpret_cast<void**>(&data), n * sizeof(T)), "cudaMalloc");
    }
    ~Buffer()
    {
        cudaFree(data);
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    void upload(const std::vector<T>& values)
    {
        check(cudaMemcpy(data, values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    }
    std::vector<T> download(std::size_t n) const
    {
        std::vector<T> values(n);
        check(cudaMemcpy(values.data(), data, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
        return values;
    }
};

__global__ void fill_kernel(Bf16* data, std::size_t count, unsigned seed, float scale, float offset)
{
    for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < count;
         i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        unsigned x = static_cast<unsigned>(i) * 2654435761u ^ seed * 2246822519u ^ static_cast<unsigned>(i >> 32);
        x ^= x >> 15;
        x *= 2246822519u;
        x ^= x >> 13;
        float uniform = (x & 0xffffff) / 16777216.0f * 2.0f - 1.0f;
        data[i] = __float2bfloat16(offset + scale * uniform);
    }
}

__global__ void empty_kernel() {}

void fill(Bf16* data, std::size_t count, unsigned seed, float scale = 1.0f, float offset = 0.0f)
{
    fill_kernel<<<1024, 256>>>(data, count, seed, scale, offset);
    check(cudaGetLastError(), "fill");
}

std::vector<float> to_float(const std::vector<Bf16>& values)
{
    std::vector<float> out(values.size());
    for (std::size_t i = 0; i < values.size(); ++i)
        out[i] = __bfloat162float(values[i]);
    return out;
}

// Agreement between two BF16 results: largest difference and the count
// outside atol + rtol * |expected|.
json agreement(const std::vector<float>& actual, const std::vector<float>& expected, float atol = 0.02f,
               float rtol = 0.02f)
{
    double worst = 0;
    std::size_t outside = 0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        double error = std::abs(actual[i] - expected[i]);
        worst = std::max(worst, error);
        if (!(error <= atol + rtol * std::abs(expected[i])))
            ++outside;
    }
    return {{"max_abs_diff", worst}, {"outside_tolerance", outside}, {"values", actual.size()}, {"agrees", outside == 0}};
}

class Timer
{
public:
    explicit Timer(cudaStream_t stream) : stream(stream)
    {
        check(cudaEventCreate(&begin), "event");
        check(cudaEventCreate(&end), "event");
    }
    ~Timer()
    {
        cudaEventDestroy(begin);
        cudaEventDestroy(end);
    }
    // Mean microseconds per call after warm-up calls.
    double us(const std::function<void()>& work, int iterations, int warmup = 2)
    {
        for (int i = 0; i < warmup; ++i)
            work();
        check(cudaStreamSynchronize(stream), "warm-up");
        check(cudaEventRecord(begin, stream), "record");
        for (int i = 0; i < iterations; ++i)
            work();
        check(cudaEventRecord(end, stream), "record");
        check(cudaEventSynchronize(end), "sync");
        float ms = 0;
        check(cudaEventElapsedTime(&ms, begin, end), "elapsed");
        return ms * 1000.0 / iterations;
    }

private:
    cudaStream_t stream;
    cudaEvent_t begin, end;
};

struct Bench
{
    cudaStream_t stream = nullptr;
    bool quick = false;
    Timer* timer = nullptr;
    int iterations(int normal) const
    {
        return quick ? std::max(1, normal / 10) : normal;
    }
};

// ---------------------------------------------------------------- attention

json bench_attention(Bench& b, Bf16* cache)
{
    json rows_out = json::array();
    Buffer<Bf16> qkv(max_prompt_tokens * k::qkv_width), out_naive(max_prompt_tokens * k::hidden),
        out_fast(max_prompt_tokens * k::hidden);
    Buffer<int> slots(max_prompt_tokens), positions(max_prompt_tokens);
    fill(qkv.data, qkv.count, 11);
    struct Case
    {
        const char* phase;
        int rows, context;
    };
    std::vector<Case> cases;
    for (int rows : {1, 4, 16})
        for (int context : {128, 512, 1024, 2047})
            cases.push_back({"decode", rows, context});
    cases.push_back({"prefill", 128, 128});
    cases.push_back({"prefill", 512, 512});
    for (const auto& c : cases) {
        std::vector<int> s(c.rows), p(c.rows);
        for (int r = 0; r < c.rows; ++r) {
            s[r] = c.phase == std::string("decode") ? r : 0;
            p[r] = c.phase == std::string("decode") ? c.context - 1 : r;
        }
        slots.upload(s);
        positions.upload(p);
        const Bf16* query = qkv.data;
        auto naive = [&] {
            k::attention(query, k::qkv_width, cache, slots.data, positions.data, out_naive.data, c.rows, 0, b.stream);
        };
        auto fast = [&] {
            k::attention_fast(query, k::qkv_width, cache, slots.data, positions.data, out_fast.data, c.rows, 0,
                              c.context, b.stream);
        };
        int iterations = b.iterations(c.rows * c.context > 8192 ? 5 : 50);
        double naive_us = b.timer->us(naive, iterations);
        double fast_us = b.timer->us(fast, iterations);
        auto check_values = agreement(to_float(out_fast.download(c.rows * k::hidden)),
                                      to_float(out_naive.download(c.rows * k::hidden)));
        // Key and value bytes one layer reads: each row reads its own context.
        double tokens_read = 0;
        for (int r = 0; r < c.rows; ++r)
            tokens_read += p[r] + 1;
        double kv_bytes = tokens_read * 2 * k::kv_width * sizeof(Bf16);
        rows_out.push_back({{"phase", c.phase},
                            {"rows", c.rows},
                            {"context", c.context},
                            {"naive_us", naive_us},
                            {"fast_us", fast_us},
                            {"speedup", naive_us / fast_us},
                            {"fast_kv_gbps", kv_bytes / fast_us / 1e3},
                            {"fast_vs_naive", check_values}});
        std::printf("attention %-7s rows %3d context %4d: naive %10.1f us, fast %8.1f us (%.1fx)\n", c.phase, c.rows,
                    c.context, naive_us, fast_us, naive_us / fast_us);
    }
    return rows_out;
}

json bench_kv_store(Bench& b, Bf16* cache)
{
    json rows_out = json::array();
    Buffer<Bf16> qkv(max_prompt_tokens * k::qkv_width);
    Buffer<int> slots(max_prompt_tokens), positions(max_prompt_tokens);
    fill(qkv.data, qkv.count, 12);
    for (int rows : {16, 512}) {
        std::vector<int> s(rows), p(rows);
        for (int r = 0; r < rows; ++r) {
            s[r] = rows == 16 ? r : 1;
            p[r] = rows == 16 ? 100 : r;
        }
        slots.upload(s);
        positions.upload(p);
        const Bf16* key = qkv.data + k::hidden;
        const Bf16* value = key + k::kv_width;
        double naive_us = b.timer->us(
            [&] { k::store_kv(key, value, k::qkv_width, cache, slots.data, positions.data, rows, 3, b.stream); },
            b.iterations(200));
        double fast_us = b.timer->us(
            [&] { k::store_kv_fast(key, value, k::qkv_width, cache, slots.data, positions.data, rows, 3, b.stream); },
            b.iterations(200));
        rows_out.push_back({{"rows", rows}, {"naive_us", naive_us}, {"fast_us", fast_us}, {"speedup", naive_us / fast_us}});
        std::printf("kv_store rows %3d: naive %.2f us, fast %.2f us\n", rows, naive_us, fast_us);
    }
    return rows_out;
}

// ------------------------------------------------- norms, RoPE, activation

json bench_elementwise(Bench& b)
{
    json rows_out = json::array();
    const int max_rows = max_prompt_tokens;
    Buffer<Bf16> hidden_a(max_rows * k::hidden), hidden_b(max_rows * k::hidden), addend(max_rows * k::hidden),
        weight(k::hidden), out_a(max_rows * k::hidden), out_b(max_rows * k::hidden), qkv_a(max_rows * k::qkv_width),
        qkv_b(max_rows * k::qkv_width), gate_a(max_rows * k::gate_up_width), gate_b(max_rows * k::gate_up_width);
    Buffer<int> positions(max_rows);
    std::vector<int> p(max_rows);
    for (int i = 0; i < max_rows; ++i)
        p[i] = (i * 37) % 2048;
    positions.upload(p);
    fill(weight.data, weight.count, 3, 0.1f, 1.0f);
    const float epsilon = 1e-5f;
    for (int rows : {1, 16, 512}) {
        auto record = [&](const char* op, double naive_us, double fast_us, const json& agrees) {
            rows_out.push_back({{"op", op},
                                {"rows", rows},
                                {"naive_us", naive_us},
                                {"fast_us", fast_us},
                                {"speedup", naive_us / fast_us},
                                {"fast_vs_naive", agrees}});
            std::printf("%-14s rows %3d: naive %8.2f us, fast %8.2f us (%.1fx)%s\n", op, rows, naive_us, fast_us,
                        naive_us / fast_us, agrees.at("agrees").get<bool>() ? "" : "  MISMATCH");
        };
        const std::size_t n = static_cast<std::size_t>(rows) * k::hidden;
        int it = b.iterations(500);

        fill(hidden_a.data, n, 5, 4.0f);
        double naive = b.timer->us(
            [&] { k::rms_norm(hidden_a.data, weight.data, out_a.data, rows, k::hidden, epsilon, b.stream); }, it);
        double fast = b.timer->us(
            [&] { k::rms_norm_fast(hidden_a.data, weight.data, out_b.data, rows, epsilon, b.stream); }, it);
        record("rms_norm", naive, fast, agreement(to_float(out_b.download(n)), to_float(out_a.download(n))));

        // Residual + norm: time on scratch copies, then check one application.
        fill(addend.data, n, 6, 1.0f);
        naive = b.timer->us(
            [&] {
                k::residual(hidden_a.data, addend.data, rows, b.stream);
                k::rms_norm(hidden_a.data, weight.data, out_a.data, rows, k::hidden, epsilon, b.stream);
            },
            it);
        fast = b.timer->us(
            [&] { k::add_rms_norm(hidden_b.data, addend.data, weight.data, out_b.data, rows, epsilon, b.stream); }, it);
        fill(hidden_a.data, n, 7, 4.0f);
        check(cudaMemcpy(hidden_b.data, hidden_a.data, n * sizeof(Bf16), cudaMemcpyDeviceToDevice), "copy");
        k::residual(hidden_a.data, addend.data, rows, b.stream);
        k::rms_norm(hidden_a.data, weight.data, out_a.data, rows, k::hidden, epsilon, b.stream);
        k::add_rms_norm(hidden_b.data, addend.data, weight.data, out_b.data, rows, epsilon, b.stream);
        record("residual+norm", naive, fast, agreement(to_float(out_b.download(n)), to_float(out_a.download(n))));

        const std::size_t q = static_cast<std::size_t>(rows) * k::qkv_width;
        fill(qkv_a.data, q, 8, 2.0f);
        check(cudaMemcpy(qkv_b.data, qkv_a.data, q * sizeof(Bf16), cudaMemcpyDeviceToDevice), "copy");
        k::rope(qkv_a.data, k::qkv_width, positions.data, rows, k::query_heads, 8.0f, b.stream);
        k::rope(qkv_a.data + k::hidden, k::qkv_width, positions.data, rows, k::kv_heads, 8.0f, b.stream);
        k::rope_qk(qkv_b.data, k::qkv_width, positions.data, rows, 8.0f, b.stream);
        auto rope_agrees = agreement(to_float(qkv_b.download(q)), to_float(qkv_a.download(q)));
        naive = b.timer->us(
            [&] {
                k::rope(qkv_a.data, k::qkv_width, positions.data, rows, k::query_heads, 8.0f, b.stream);
                k::rope(qkv_a.data + k::hidden, k::qkv_width, positions.data, rows, k::kv_heads, 8.0f, b.stream);
            },
            it);
        fast = b.timer->us([&] { k::rope_qk(qkv_b.data, k::qkv_width, positions.data, rows, 8.0f, b.stream); }, it);
        record("rope_q+k", naive, fast, rope_agrees);

        const std::size_t g = static_cast<std::size_t>(rows) * k::gate_up_width;
        fill(gate_a.data, g, 9, 3.0f);
        check(cudaMemcpy(gate_b.data, gate_a.data, g * sizeof(Bf16), cudaMemcpyDeviceToDevice), "copy");
        k::silu_product(gate_a.data, gate_a.data + k::intermediate, k::gate_up_width, rows, b.stream);
        k::silu_product_fast(gate_b.data, k::gate_up_width, rows, b.stream);
        auto silu_agrees = agreement(to_float(gate_b.download(g)), to_float(gate_a.download(g)));
        naive = b.timer->us(
            [&] { k::silu_product(gate_a.data, gate_a.data + k::intermediate, k::gate_up_width, rows, b.stream); }, it);
        fast = b.timer->us([&] { k::silu_product_fast(gate_b.data, k::gate_up_width, rows, b.stream); }, it);
        record("silu*up", naive, fast, silu_agrees);
    }
    return rows_out;
}

// ------------------------------------------------------------- projections

json bench_projections(Bench& b, Projector& projector)
{
    json rows_out = json::array();
    const int max_rows = max_prompt_tokens;
    Buffer<Bf16> w_qkv(static_cast<std::size_t>(k::qkv_width) * k::hidden), w_o(static_cast<std::size_t>(k::hidden) * k::hidden),
        w_gate_up(static_cast<std::size_t>(k::gate_up_width) * k::hidden),
        w_down(static_cast<std::size_t>(k::hidden) * k::intermediate), x(max_rows * k::hidden),
        qkv(max_rows * k::qkv_width), attn(max_rows * k::hidden), out(max_rows * k::hidden),
        gate_up(max_rows * k::gate_up_width);
    for (auto* buffer : {&w_qkv, &w_o, &w_gate_up, &w_down})
        fill(buffer->data, buffer->count, 21, 0.02f);
    fill(x.data, x.count, 22);
    fill(attn.data, attn.count, 23);
    fill(gate_up.data, gate_up.count, 24);
    using B = Projector::Backend;
    const double layer_weight_bytes =
        2.0 * (double(k::qkv_width) * k::hidden + double(k::hidden) * k::hidden + double(k::gate_up_width) * k::hidden +
               double(k::hidden) * k::intermediate);
    for (int rows : {1, 2, 4, 8, 16, 32, 64, 128, 512}) {
        auto p = [&](B backend, const Bf16* in, int lda, const Bf16* w, Bf16* o, int ldc, int kk, int n) {
            projector.project(backend, in, lda, w, o, ldc, rows, kk, n);
        };
        auto separate = [&] {
            p(B::gemm_ex, x.data, k::hidden, w_qkv.data, qkv.data, k::qkv_width, k::hidden, k::hidden);
            p(B::gemm_ex, x.data, k::hidden, w_qkv.data + k::hidden * k::hidden, qkv.data + k::hidden, k::qkv_width,
              k::hidden, k::kv_width);
            p(B::gemm_ex, x.data, k::hidden, w_qkv.data + (k::hidden + k::kv_width) * k::hidden,
              qkv.data + k::hidden + k::kv_width, k::qkv_width, k::hidden, k::kv_width);
            p(B::gemm_ex, attn.data, k::hidden, w_o.data, out.data, k::hidden, k::hidden, k::hidden);
            p(B::gemm_ex, x.data, k::hidden, w_gate_up.data, gate_up.data, k::gate_up_width, k::hidden,
              k::intermediate);
            p(B::gemm_ex, x.data, k::hidden, w_gate_up.data + static_cast<std::size_t>(k::intermediate) * k::hidden,
              gate_up.data + k::intermediate, k::gate_up_width, k::hidden, k::intermediate);
            p(B::gemm_ex, gate_up.data, k::gate_up_width, w_down.data, out.data, k::hidden, k::intermediate, k::hidden);
        };
        auto fused = [&](B backend) {
            p(backend, x.data, k::hidden, w_qkv.data, qkv.data, k::qkv_width, k::hidden, k::qkv_width);
            p(backend, attn.data, k::hidden, w_o.data, out.data, k::hidden, k::hidden, k::hidden);
            p(backend, x.data, k::hidden, w_gate_up.data, gate_up.data, k::gate_up_width, k::hidden, k::gate_up_width);
            p(backend, gate_up.data, k::gate_up_width, w_down.data, out.data, k::hidden, k::intermediate, k::hidden);
        };
        int it = b.iterations(rows >= 128 ? 10 : 30);
        double separate_us = b.timer->us(separate, it);
        double fused_us = b.timer->us([&] { fused(B::gemm_ex); }, it);
        fused(B::lt);  // tune every shape before timing
        double lt_us = b.timer->us([&] { fused(B::lt); }, it);
        double custom_us = b.timer->us([&] { fused(B::custom); }, it);
        // Agreement of the fused cuBLASLt results with the separate cublasGemmEx ones.
        separate();
        auto expected = to_float(gate_up.download(static_cast<std::size_t>(rows) * k::gate_up_width));
        fused(B::lt);
        auto lt_agrees = agreement(to_float(gate_up.download(expected.size())), expected);
        fused(B::custom);
        auto custom_agrees = agreement(to_float(gate_up.download(expected.size())), expected);
        const double best = std::min({separate_us, fused_us, lt_us, custom_us});
        double flops = 2.0 * rows * layer_weight_bytes / 2.0;
        rows_out.push_back({{"rows", rows},
                            {"separate_us", separate_us},
                            {"fused_us", fused_us},
                            {"lt_us", lt_us},
                            {"custom_us", custom_us},
                            {"best_tflops", flops / best / 1e6},
                            {"best_weight_gbps", layer_weight_bytes / best / 1e3},
                            {"lt_vs_separate", lt_agrees},
                            {"custom_vs_separate", custom_agrees}});
        std::printf("layer projections rows %3d: separate %8.1f us, fused %8.1f us, cuBLASLt %8.1f us, "
                    "custom %8.1f us%s\n",
                    rows, separate_us, fused_us, lt_us, custom_us,
                    lt_agrees.at("agrees").get<bool>() && custom_agrees.at("agrees").get<bool>() ? "" : "  MISMATCH");
    }
    return rows_out;
}

// ------------------------------------------------------------- output path

json bench_output(Bench& b, Projector& projector)
{
    json rows_out = json::array();
    Buffer<Bf16> embedding(static_cast<std::size_t>(vocabulary_size) * k::hidden), x(max_requests * k::hidden),
        logits(static_cast<std::size_t>(max_requests) * vocabulary_size);
    const int blocks = k::logits_argmax_blocks();
    Buffer<float> block_values(max_requests * blocks);
    Buffer<int> block_tokens(max_requests * blocks), tokens(max_requests);
    fill(embedding.data, embedding.count, 31, 0.05f);
    fill(x.data, x.count, 32);
    std::vector<Bf16> host_logits(static_cast<std::size_t>(max_requests) * vocabulary_size);
    for (int rows : {1, 4, 8, 16}) {
        std::vector<int> cpu_tokens(rows);
        auto cpu = [&] {
            projector.project(Projector::Backend::gemm_ex, x.data, k::hidden, embedding.data, logits.data,
                              vocabulary_size, rows, k::hidden, vocabulary_size);
            check(cudaMemcpyAsync(host_logits.data(), logits.data, rows * vocabulary_size * sizeof(Bf16),
                                  cudaMemcpyDeviceToHost, b.stream),
                  "copy logits");
            check(cudaStreamSynchronize(b.stream), "sync");
            for (int r = 0; r < rows; ++r) {
                int best = 0;
                float value = -INFINITY;
                for (int t = 0; t < vocabulary_size; ++t) {
                    float v = __bfloat162float(host_logits[static_cast<std::size_t>(r) * vocabulary_size + t]);
                    if (v > value) {
                        value = v;
                        best = t;
                    }
                }
                cpu_tokens[r] = best;
            }
        };
        auto gpu = [&] {
            projector.project(Projector::Backend::gemm_ex, x.data, k::hidden, embedding.data, logits.data,
                              vocabulary_size, rows, k::hidden, vocabulary_size);
            k::argmax(logits.data, tokens.data, rows, vocabulary_size, b.stream);
        };
        auto fused = [&] {
            k::logits_argmax(x.data, embedding.data, rows, vocabulary_size, block_values.data, block_tokens.data, blocks,
                             tokens.data, b.stream);
        };
        int it = b.iterations(20);
        double cpu_us = b.timer->us(cpu, it, 1);
        double gpu_us = b.timer->us(gpu, it);
        auto gpu_tokens = tokens.download(rows);
        double fused_us = b.timer->us(fused, it);
        auto fused_tokens = tokens.download(rows);
        cpu();
        rows_out.push_back({{"rows", rows},
                            {"cpu_us", cpu_us},
                            {"gpu_us", gpu_us},
                            {"fused_us", fused_us},
                            {"gpu_matches_cpu", gpu_tokens == cpu_tokens},
                            {"fused_matches_cpu", fused_tokens == cpu_tokens}});
        std::printf("output rows %2d: cpu select %8.1f us, gpu argmax %8.1f us, fused %8.1f us%s\n", rows, cpu_us,
                    gpu_us, fused_us, gpu_tokens == cpu_tokens && fused_tokens == cpu_tokens ? "" : "  TOKEN MISMATCH");
    }
    return rows_out;
}

json bench_launch(Bench& b)
{
    const int count = 1000;
    double direct = b.timer->us(
        [&] {
            for (int i = 0; i < count; ++i)
                empty_kernel<<<1, 32, 0, b.stream>>>();
        },
        b.iterations(20));
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    check(cudaStreamBeginCapture(b.stream, cudaStreamCaptureModeThreadLocal), "capture");
    for (int i = 0; i < count; ++i)
        empty_kernel<<<1, 32, 0, b.stream>>>();
    check(cudaStreamEndCapture(b.stream, &graph), "capture");
    check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
    double replay = b.timer->us([&] { check(cudaGraphLaunch(exec, b.stream), "launch"); }, b.iterations(20));
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    std::printf("empty kernel: %.2f us per direct launch, %.2f us per graph node\n", direct / count, replay / count);
    return {{"direct_us_per_kernel", direct / count}, {"graph_us_per_kernel", replay / count}};
}

// ------------------------------------------------------- profile-once mode

void profile_once(Bf16* cache, Projector& projector, cudaStream_t stream)
{
    const int rows_max = max_prompt_tokens;
    Buffer<Bf16> qkv(rows_max * k::qkv_width), hidden_a(rows_max * k::hidden), addend(rows_max * k::hidden),
        out(rows_max * k::hidden), weight(k::hidden), gate_up(rows_max * k::gate_up_width),
        w_qkv(static_cast<std::size_t>(k::qkv_width) * k::hidden), w_gate_up(static_cast<std::size_t>(k::gate_up_width) * k::hidden),
        w_down(static_cast<std::size_t>(k::hidden) * k::intermediate),
        embedding(static_cast<std::size_t>(vocabulary_size) * k::hidden), logits(max_requests * static_cast<std::size_t>(vocabulary_size));
    for (auto* buffer : {&qkv, &hidden_a, &addend, &weight, &gate_up, &w_qkv, &w_gate_up, &w_down, &embedding})
        fill(buffer->data, buffer->count, 41, 0.1f);
    Buffer<int> slots(rows_max), positions(rows_max), tokens(max_requests);
    const int blocks = k::logits_argmax_blocks();
    Buffer<float> block_values(max_requests * blocks);
    Buffer<int> block_tokens(max_requests * blocks);
    using B = Projector::Backend;
    for (int rows : {16, 512}) {
        std::vector<int> s(rows), p(rows);
        for (int r = 0; r < rows; ++r) {
            s[r] = rows == 16 ? r : 0;
            p[r] = rows == 16 ? 1023 : r;
        }
        slots.upload(s);
        positions.upload(p);
        const int context = rows == 16 ? 1024 : 512;
        const Bf16* key = qkv.data + k::hidden;
        k::attention(qkv.data, k::qkv_width, cache, slots.data, positions.data, out.data, rows, 0, stream);
        k::attention_fast(qkv.data, k::qkv_width, cache, slots.data, positions.data, out.data, rows, 0, context, stream);
        k::store_kv(key, key + k::kv_width, k::qkv_width, cache, slots.data, positions.data, rows, 1, stream);
        k::store_kv_fast(key, key + k::kv_width, k::qkv_width, cache, slots.data, positions.data, rows, 1, stream);
        k::rms_norm(hidden_a.data, weight.data, out.data, rows, k::hidden, 1e-5f, stream);
        k::rms_norm_fast(hidden_a.data, weight.data, out.data, rows, 1e-5f, stream);
        k::residual(hidden_a.data, addend.data, rows, stream);
        k::add_rms_norm(hidden_a.data, addend.data, weight.data, out.data, rows, 1e-5f, stream);
        k::rope(qkv.data, k::qkv_width, positions.data, rows, k::query_heads, 32.0f, stream);
        k::rope_qk(qkv.data, k::qkv_width, positions.data, rows, 32.0f, stream);
        k::silu_product(gate_up.data, gate_up.data + k::intermediate, k::gate_up_width, rows, stream);
        k::silu_product_fast(gate_up.data, k::gate_up_width, rows, stream);
        for (auto backend : {B::gemm_ex, B::lt, B::custom}) {
            projector.project(backend, hidden_a.data, k::hidden, w_gate_up.data, gate_up.data, k::gate_up_width, rows,
                              k::hidden, k::gate_up_width);
            projector.project(backend, gate_up.data, k::gate_up_width, w_down.data, out.data, k::hidden, rows,
                              k::intermediate, k::hidden);
        }
        if (rows <= max_requests) {
            projector.project(B::gemm_ex, out.data, k::hidden, embedding.data, logits.data, vocabulary_size, rows,
                              k::hidden, vocabulary_size);
            k::argmax(logits.data, tokens.data, rows, vocabulary_size, stream);
            k::logits_argmax(out.data, embedding.data, rows, vocabulary_size, block_values.data, block_tokens.data,
                             blocks, tokens.data, stream);
        }
    }
    check(cudaStreamSynchronize(stream), "profile");
}

// ---------------------------------------------------------- verify mode

std::vector<float> read_floats(const std::filesystem::path& path, std::size_t count)
{
    std::ifstream file(path, std::ios::binary);
    std::vector<float> values(count);
    file.read(reinterpret_cast<char*>(values.data()), static_cast<std::streamsize>(count * sizeof(float)));
    if (!file)
        throw std::runtime_error("cannot read " + path.string());
    return values;
}

std::vector<Bf16> to_bf16(const std::vector<float>& values)
{
    std::vector<Bf16> out(values.size());
    for (std::size_t i = 0; i < values.size(); ++i)
        out[i] = __float2bfloat16(values[i]);
    return out;
}

void write_floats(const std::filesystem::path& path, const std::vector<float>& values)
{
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(values.data()), static_cast<std::streamsize>(values.size() * sizeof(float)));
    if (!file)
        throw std::runtime_error("cannot write " + path.string());
}

void verify(const std::filesystem::path& directory, Bf16* cache, Projector& projector, cudaStream_t stream)
{
    std::ifstream manifest(directory / "cases.json");
    if (!manifest)
        throw std::runtime_error("missing cases.json");
    const auto cases = json::parse(manifest);
    json produced = json::array();
    for (const auto& c : cases) {
        const std::string id = c.at("id"), op = c.at("op");
        const int rows = c.at("rows");
        auto input = [&](const char* name, std::size_t count) {
            return to_bf16(read_floats(directory / (id + "." + name + ".f32"), count));
        };
        std::map<std::string, std::vector<float>> outputs;
        if (op == "rms_norm" || op == "add_rms_norm") {
            const float epsilon = c.at("epsilon");
            const std::size_t n = static_cast<std::size_t>(rows) * k::hidden;
            Buffer<Bf16> x(n), x2(n), weight(k::hidden), out(n), out2(n), addend(n);
            x.upload(input("input", n));
            x2.upload(input("input", n));
            weight.upload(input("weight", k::hidden));
            if (op == "rms_norm") {
                k::rms_norm(x.data, weight.data, out.data, rows, k::hidden, epsilon, stream);
                k::rms_norm_fast(x.data, weight.data, out2.data, rows, epsilon, stream);
            } else {
                addend.upload(input("addend", n));
                k::residual(x.data, addend.data, rows, stream);
                k::rms_norm(x.data, weight.data, out.data, rows, k::hidden, epsilon, stream);
                k::add_rms_norm(x2.data, addend.data, weight.data, out2.data, rows, epsilon, stream);
            }
            outputs["naive"] = to_float(out.download(n));
            outputs["fast"] = to_float(out2.download(n));
        } else if (op == "rope") {
            const float factor = c.at("factor");
            const std::size_t n = static_cast<std::size_t>(rows) * k::qkv_width;
            Buffer<Bf16> a(n), b(n);
            Buffer<int> positions(rows);
            positions.upload(c.at("positions").get<std::vector<int>>());
            a.upload(input("qkv", n));
            b.upload(input("qkv", n));
            k::rope(a.data, k::qkv_width, positions.data, rows, k::query_heads, factor, stream);
            k::rope(a.data + k::hidden, k::qkv_width, positions.data, rows, k::kv_heads, factor, stream);
            k::rope_qk(b.data, k::qkv_width, positions.data, rows, factor, stream);
            outputs["naive"] = to_float(a.download(n));
            outputs["fast"] = to_float(b.download(n));
        } else if (op == "silu") {
            const std::size_t n = static_cast<std::size_t>(rows) * k::gate_up_width;
            Buffer<Bf16> a(n), b(n);
            a.upload(input("gate_up", n));
            b.upload(input("gate_up", n));
            k::silu_product(a.data, a.data + k::intermediate, k::gate_up_width, rows, stream);
            k::silu_product_fast(b.data, k::gate_up_width, rows, stream);
            auto take = [&](const std::vector<Bf16>& all) {
                std::vector<float> gate;
                for (int r = 0; r < rows; ++r)
                    for (int col = 0; col < k::intermediate; ++col)
                        gate.push_back(__bfloat162float(all[static_cast<std::size_t>(r) * k::gate_up_width + col]));
                return gate;
            };
            outputs["naive"] = take(a.download(n));
            outputs["fast"] = take(b.download(n));
        } else if (op == "attention") {
            // Keys and values for one slot; every row attends to its own position.
            const int length = c.at("length");
            auto keys = input("key", static_cast<std::size_t>(length) * k::kv_width);
            auto values = input("value", static_cast<std::size_t>(length) * k::kv_width);
            const int slot = 2, layer = 5;
            std::size_t base = (static_cast<std::size_t>(slot) * k::layers + layer) * 2 * k::kv_elements;
            check(cudaMemcpy(cache + base, keys.data(), keys.size() * sizeof(Bf16), cudaMemcpyHostToDevice), "keys");
            check(cudaMemcpy(cache + base + k::kv_elements, values.data(), values.size() * sizeof(Bf16),
                             cudaMemcpyHostToDevice),
                  "values");
            const std::size_t n = static_cast<std::size_t>(rows) * k::qkv_width;
            auto query_rows = input("query", static_cast<std::size_t>(rows) * k::hidden);
            std::vector<Bf16> qkv(n, __float2bfloat16(0.0f));
            for (int r = 0; r < rows; ++r)
                std::copy_n(query_rows.begin() + static_cast<std::ptrdiff_t>(r) * k::hidden, k::hidden,
                            qkv.begin() + static_cast<std::ptrdiff_t>(r) * k::qkv_width);
            Buffer<Bf16> q(n), out(static_cast<std::size_t>(rows) * k::hidden), out2(static_cast<std::size_t>(rows) * k::hidden);
            q.upload(qkv);
            Buffer<int> slots(rows), positions(rows);
            slots.upload(std::vector<int>(rows, slot));
            positions.upload(c.at("positions").get<std::vector<int>>());
            k::attention(q.data, k::qkv_width, cache, slots.data, positions.data, out.data, rows, layer, stream);
            k::attention_fast(q.data, k::qkv_width, cache, slots.data, positions.data, out2.data, rows, layer, length,
                              stream);
            outputs["naive"] = to_float(out.download(static_cast<std::size_t>(rows) * k::hidden));
            outputs["fast"] = to_float(out2.download(static_cast<std::size_t>(rows) * k::hidden));
        } else if (op == "logits_argmax") {
            const int vocabulary = c.at("vocabulary");
            auto x = input("x", static_cast<std::size_t>(rows) * k::hidden);
            auto weight = input("weight", static_cast<std::size_t>(vocabulary) * k::hidden);
            Buffer<Bf16> gx(x.size()), gw(weight.size()), logits(static_cast<std::size_t>(rows) * vocabulary);
            gx.upload(x);
            gw.upload(weight);
            const int blocks = k::logits_argmax_blocks();
            Buffer<float> block_values(max_requests * blocks);
            Buffer<int> block_tokens(max_requests * blocks), tokens(max_requests);
            projector.project(Projector::Backend::gemm_ex, gx.data, k::hidden, gw.data, logits.data, vocabulary, rows,
                              k::hidden, vocabulary);
            k::argmax(logits.data, tokens.data, rows, vocabulary, stream);
            auto a = tokens.download(rows);
            k::logits_argmax(gx.data, gw.data, rows, vocabulary, block_values.data, block_tokens.data, blocks,
                             tokens.data, stream);
            auto b = tokens.download(rows);
            outputs["naive"] = std::vector<float>(a.begin(), a.end());
            outputs["fast"] = std::vector<float>(b.begin(), b.end());
        } else {
            throw std::runtime_error("unknown op " + op);
        }
        check(cudaDeviceSynchronize(), op.c_str());
        json files;
        for (const auto& [variant, values] : outputs) {
            auto name = id + "." + variant + ".out.f32";
            write_floats(directory / name, values);
            files[variant] = name;
        }
        produced.push_back({{"id", id}, {"outputs", files}});
    }
    std::ofstream(directory / "outputs.json") << produced.dump(2) << '\n';
}

}

int main(int argc, char** argv)
{
    try {
        std::string output, verify_dir;
        bool quick = false, once = false;
        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--quick")
                quick = true;
            else if (arg == "--output" && i + 1 < argc)
                output = argv[++i];
            else if (arg == "--profile-once")
                once = true;
            else if (arg == "--verify" && i + 1 < argc)
                verify_dir = argv[++i];
            else
                throw std::runtime_error(
                    "usage: kernel_bench --output bench.json [--quick] | --verify DIR | --profile-once");
        }
        if (int(!output.empty()) + int(!verify_dir.empty()) + int(once) != 1)
            throw std::runtime_error("choose exactly one of --output, --verify, and --profile-once");
        cudaStream_t stream;
        check(cudaStreamCreate(&stream), "stream");
        const std::size_t workspace_bytes = 32 << 20;
        Buffer<unsigned char> workspace(workspace_bytes);
        Projector projector(stream, workspace.data, workspace_bytes);
        Buffer<Bf16> cache(k::cache_elements);
        fill(cache.data, cache.count, 1, 1.0f);
        if (once) {
            profile_once(cache.data, projector, stream);
            std::cout << "ran every kernel variant once\n";
            return 0;
        }
        if (!verify_dir.empty()) {
            verify(verify_dir, cache.data, projector, stream);
            std::cout << "wrote " << verify_dir << "/outputs.json\n";
            return 0;
        }
        if (std::filesystem::exists(output))
            throw std::runtime_error("output exists; choose a new path");
        Timer timer(stream);
        Bench bench{stream, quick, &timer};
        int device = 0;
        cudaDeviceProp properties{};
        check(cudaGetDevice(&device), "device");
        check(cudaGetDeviceProperties(&properties, device), "properties");
        json report = {{"device", properties.name},
                       {"compute_capability", std::to_string(properties.major) + "." + std::to_string(properties.minor)},
                       {"multiprocessors", properties.multiProcessorCount},
                       {"quick", quick},
                       {"timing", "CUDA events around repeated launches on one stream, after warm-up; microseconds per call"}};
        report["launch"] = bench_launch(bench);
        report["attention"] = bench_attention(bench, cache.data);
        report["kv_store"] = bench_kv_store(bench, cache.data);
        report["elementwise"] = bench_elementwise(bench);
        report["projections"] = bench_projections(bench, projector);
        report["output"] = bench_output(bench, projector);
        bool agrees = true;
        for (const auto& section : {"attention", "elementwise"})
            for (const auto& row : report[section])
                agrees = agrees && row.at("fast_vs_naive").at("agrees").get<bool>();
        for (const auto& row : report["projections"])
            agrees = agrees && row.at("lt_vs_separate").at("agrees").get<bool>() &&
                     row.at("custom_vs_separate").at("agrees").get<bool>();
        for (const auto& row : report["output"])
            agrees = agrees && row.at("gpu_matches_cpu").get<bool>() && row.at("fused_matches_cpu").get<bool>();
        report["all_variants_agree"] = agrees;
        std::ofstream(output) << report.dump(2) << '\n';
        std::cout << "wrote " << output << (agrees ? "" : " (some variants disagree)") << '\n';
        cudaStreamDestroy(stream);
        return agrees ? 0 : 2;
    } catch (const std::exception& error) {
        std::cerr << "kernel_bench: " << error.what() << '\n';
        return 1;
    }
}
