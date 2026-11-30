// Model-free correctness and paired timings for experimental RoPE + KV append.
#include "attention_fixture.h"
#include "kernels.cuh"
#include "json.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <vector>

using Bf16 = __nv_bfloat16;
using json = nlohmann::json;
namespace k = inference::kernels;

void checked(cudaError_t status)
{
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

template<class T> struct Buffer {
    T* data = nullptr;
    std::size_t size;
    explicit Buffer(std::size_t size) : size(size) {
        checked(cudaMalloc(reinterpret_cast<void**>(&data), size * sizeof(T)));
    }
    ~Buffer() { cudaFree(data); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    void upload(const std::vector<T>& values) {
        if (values.size() != size) throw std::runtime_error("upload size mismatch");
        checked(cudaMemcpy(data, values.data(), size * sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> download() const {
        std::vector<T> result(size);
        checked(cudaMemcpy(result.data(), data, size * sizeof(T), cudaMemcpyDeviceToHost));
        return result;
    }
};

struct Event {
    cudaEvent_t value{};
    Event() { checked(cudaEventCreate(&value)); }
    ~Event() { cudaEventDestroy(value); }
};

// Each sample starts from the SAME unrotated input. The D2D reset precedes the
// start event on the same stream and is excluded from measured intervals.
// AB/BA order alternates per sample to reduce drift; no speedup threshold.
json run_case(int rows, int layer, bool prefill, int iterations, float factor)
{
    std::vector<int> slots(rows), positions(rows);
    for (int row = 0; row < rows; ++row) {
        slots[row] = prefill ? (row < rows / 2 ? 3 : 8) : (row * 5 + 3) % 16;
        positions[row] = prefill ? row % (rows / 2) : std::vector<int>{0, 16, 511, 2047}[row % 4];
    }
    // Extra columns exercise a nontrivial row stride and must remain unchanged.
    const int stride = k::qkv_width + 16;
    std::vector<Bf16> input(static_cast<std::size_t>(rows) * stride);
    for (std::size_t i = 0; i < input.size(); ++i)
        input[i] = __float2bfloat16(attention_fixture::sample(i, 37));
    Buffer<Bf16> source(input.size()), separate(input.size()), fused(input.size());
    Buffer<Bf16> cache_a(k::cache_elements), cache_b(k::cache_elements);
    Buffer<int> gpu_slots(rows), gpu_positions(rows);
    source.upload(input);
    gpu_slots.upload(slots);
    gpu_positions.upload(positions);
    checked(cudaMemset(cache_a.data, 0, cache_a.size * sizeof(Bf16)));
    checked(cudaMemset(cache_b.data, 0, cache_b.size * sizeof(Bf16)));
    auto reset = [&](Bf16* qkv) {
        checked(cudaMemcpyAsync(qkv, source.data, input.size() * sizeof(Bf16), cudaMemcpyDeviceToDevice));
    };
    auto original = [&] {
        k::rope_qk(separate.data, stride, gpu_positions.data, rows, factor);
        k::store_kv_fast(separate.data + k::hidden, separate.data + k::hidden + k::kv_width,
                         stride, cache_a.data, gpu_slots.data, gpu_positions.data, rows, layer);
    };
    auto candidate = [&] {
        k::rope_store_kv(fused.data, stride, cache_b.data, gpu_slots.data, gpu_positions.data, rows, layer, factor);
    };
    reset(separate.data); original();
    reset(fused.data); candidate();
    checked(cudaDeviceSynchronize());
    auto a = separate.download(), b = fused.download();
    std::size_t qkv_mismatches = 0, cache_mismatches = 0;
    for (std::size_t i = 0; i < a.size(); ++i)
        qkv_mismatches += std::memcmp(&a[i], &b[i], sizeof(Bf16)) != 0;
    // Check every cache element, including unused layers, slots and tails.
    const std::size_t chunk = 1 << 20;
    std::vector<Bf16> ca(chunk), cb(chunk);
    for (std::size_t start = 0; start < k::cache_elements; start += chunk) {
        auto n = std::min(chunk, k::cache_elements - start);
        checked(cudaMemcpy(ca.data(), cache_a.data + start, n * sizeof(Bf16), cudaMemcpyDeviceToHost));
        checked(cudaMemcpy(cb.data(), cache_b.data + start, n * sizeof(Bf16), cudaMemcpyDeviceToHost));
        for (std::size_t i = 0; i < n; ++i)
            cache_mismatches += std::memcmp(&ca[i], &cb[i], sizeof(Bf16)) != 0;
    }
    // Also compare the resulting attention, including causal packed prefill.
    Buffer<Bf16> out_a(static_cast<std::size_t>(rows) * k::hidden), out_b(out_a.size);
    int max_length = *std::max_element(positions.begin(), positions.end()) + 1;
    k::attention_fast(separate.data, stride, cache_a.data, gpu_slots.data, gpu_positions.data,
                      out_a.data, rows, layer, max_length);
    k::attention_fast(fused.data, stride, cache_b.data, gpu_slots.data, gpu_positions.data,
                      out_b.data, rows, layer, max_length);
    auto oa = out_a.download(), ob = out_b.download();
    std::size_t attention_mismatches = 0;
    for (std::size_t i = 0; i < oa.size(); ++i)
        attention_mismatches += std::memcmp(&oa[i], &ob[i], sizeof(Bf16)) != 0;
    if (qkv_mismatches || cache_mismatches || attention_mismatches)
        throw std::runtime_error("fusion mismatch: QKV=" + std::to_string(qkv_mismatches) +
                                 " cache=" + std::to_string(cache_mismatches) +
                                 " attention=" + std::to_string(attention_mismatches));
    for (int i = 0; i < 3; ++i) {
        reset(separate.data); original(); reset(fused.data); candidate();
    }
    checked(cudaDeviceSynchronize());
    Event begin, end;
    auto timed = [&](bool fusion) {
        reset(fusion ? fused.data : separate.data);
        checked(cudaEventRecord(begin.value));
        if (fusion) candidate(); else original();
        checked(cudaEventRecord(end.value));
        checked(cudaEventSynchronize(end.value));
        float ms = 0;
        checked(cudaEventElapsedTime(&ms, begin.value, end.value));
        return static_cast<double>(ms) * 1000;
    };
    std::vector<double> separate_us, fused_us;
    for (int i = 0; i < iterations; ++i) {
        double a_us, b_us;
        if (i % 2 == 0) { a_us = timed(false); b_us = timed(true); }
        else { b_us = timed(true); a_us = timed(false); }
        separate_us.push_back(a_us); fused_us.push_back(b_us);
    }
    auto median = [](std::vector<double> values) {
        std::sort(values.begin(), values.end());
        std::size_t n = values.size();
        return (values[(n - 1) / 2] + values[n / 2]) / 2;
    };
    double a_us = median(separate_us), b_us = median(fused_us);
    return {{"rows", rows}, {"layer", layer}, {"phase", prefill ? "packed-prefill" : "decode"},
            {"rope_factor", factor}, {"stride", stride}, {"positions", positions}, {"slots", slots},
            {"cache_elements_checked", k::cache_elements}, {"qkv_mismatches", qkv_mismatches},
            {"cache_mismatches", cache_mismatches}, {"attention_mismatches", attention_mismatches},
            {"separate_median_us", a_us}, {"fused_median_us", b_us}, {"speedup", a_us / b_us},
            {"separate_samples_us", separate_us}, {"fused_samples_us", fused_us}, {"status", "passed"}};
}

int main(int argc, char** argv)
{
    try {
        std::string output;
        int iterations = 31;
        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--output" && i + 1 < argc) output = argv[++i];
            else if (arg == "--iterations" && i + 1 < argc) iterations = std::stoi(argv[++i]);
            else throw std::runtime_error("usage: cache_fusion --output NEW.json [--iterations N]");
        }
        if (output.empty() || iterations < 1 || iterations > 10000 || std::filesystem::exists(output))
            throw std::runtime_error("supply a new output path and 1..10000 iterations");
        int device = 0;
        cudaDeviceProp prop{};
        checked(cudaGetDevice(&device)); checked(cudaGetDeviceProperties(&prop, device));
        json cases = json::array();
        for (int rows : {1, 4, 16}) cases.push_back(run_case(rows, rows == 1 ? 0 : 15, false, iterations, 8));
        cases.push_back(run_case(16, 7, false, iterations, 32));
        cases.push_back(run_case(128, 7, true, iterations, 8));
        cases.push_back(run_case(512, 15, true, iterations, 8));
        json report = {{"status", "passed"}, {"device", prop.name}, {"iterations", iterations},
            {"timing", "CUDA-event samples, alternating AB/BA, three warmups, input D2D reset excluded; median us"},
            {"reference", "rope_qk + store_kv_fast; byte-identical QKV (including row padding), full cache and attention"},
            {"scope", "model-free fusion correctness and latency; not a whole-model speedup"}, {"cases", cases}};
        std::ofstream file(output);
        file << report.dump(2) << '\n';
        if (!file) throw std::runtime_error("failed writing report");
        std::cout << report.dump(2) << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "cache_fusion: " << error.what() << '\n';
        return 1;
    }
}
