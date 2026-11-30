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

// Model-free simulation of slot reuse: the dirty cache has finite stale data
// in every location, while the clean reference starts at zero. Only valid new
// prefixes are overwritten. Equal attention outputs prove independence from
// stale tails/other slots/layers for these cases; this does NOT call release().
json run_reuse(bool fusion, bool fast)
{
    const int layer = 15, stride = k::qkv_width + 16;
    Buffer<Bf16> clean(k::cache_elements), dirty(k::cache_elements);
    checked(cudaMemset(clean.data, 0, clean.size * sizeof(Bf16)));
    // BF16 0x3f3f is finite, nonzero, and different from the clean history.
    checked(cudaMemset(dirty.data, 0x3f, dirty.size * sizeof(Bf16)));
    const std::vector<int> initial_slots = {8, 3, 13};
    std::vector<int> lengths = {4, 17, 33};
    std::size_t compared = 0, history_values_checked = 0;
    auto append = [&](const std::vector<int>& slots, const std::vector<int>& positions, bool attend) {
        int rows = static_cast<int>(slots.size());
        std::vector<Bf16> input(static_cast<std::size_t>(rows) * stride);
        for (int row = 0; row < rows; ++row)
            for (int col = 0; col < stride; ++col) {
                std::size_t index = (static_cast<std::size_t>(slots[row]) * 2048 + positions[row]) * stride + col;
                input[static_cast<std::size_t>(row) * stride + col] =
                    __float2bfloat16(attention_fixture::sample(index, 911));
            }
        Buffer<Bf16> a(input.size()), b(input.size());
        Buffer<int> s(rows), p(rows);
        a.upload(input); b.upload(input); s.upload(slots); p.upload(positions);
        k::rope_qk(a.data, stride, p.data, rows, 8);
        k::store_kv_fast(a.data + k::hidden, a.data + k::hidden + k::kv_width,
                         stride, clean.data, s.data, p.data, rows, layer);
        if (fusion) {
            k::rope_store_kv(b.data, stride, dirty.data, s.data, p.data, rows, layer, 8);
        } else {
            k::rope_qk(b.data, stride, p.data, rows, 8);
            k::store_kv_fast(b.data + k::hidden, b.data + k::hidden + k::kv_width,
                             stride, dirty.data, s.data, p.data, rows, layer);
        }
        auto qa = a.download(), qb = b.download();
        if (std::memcmp(qa.data(), qb.data(), qa.size() * sizeof(Bf16)))
            throw std::runtime_error("stale-tail test QKV mismatch");
        // Independently address each just-written K/V row from host metadata.
        // Compare dirty cache bytes to the rotated QKV outputs, not to a second
        // cache using the same address helper in the device implementation.
        std::vector<Bf16> stored(k::kv_width);
        for (int row = 0; row < rows; ++row) {
            std::size_t base = (static_cast<std::size_t>(slots[row]) * k::layers + layer) *
                               2 * k::kv_elements + static_cast<std::size_t>(positions[row]) * k::kv_width;
            for (int part = 0; part < 2; ++part) {
                checked(cudaMemcpy(stored.data(), dirty.data + base + part * k::kv_elements,
                                   stored.size() * sizeof(Bf16), cudaMemcpyDeviceToHost));
                const Bf16* expected = qa.data() + static_cast<std::size_t>(row) * stride +
                                       k::hidden + part * k::kv_width;
                if (std::memcmp(stored.data(), expected, stored.size() * sizeof(Bf16)))
                    throw std::runtime_error("stale-tail test incorrect append address/content");
                history_values_checked += stored.size();
            }
        }
        if (!attend) return;
        Buffer<Bf16> out_a(static_cast<std::size_t>(rows) * k::hidden), out_b(out_a.size);
        int max_length = *std::max_element(positions.begin(), positions.end()) + 1;
        if (fast) {
            k::attention_fast(a.data, stride, clean.data, s.data, p.data, out_a.data, rows, layer, max_length);
            k::attention_fast(b.data, stride, dirty.data, s.data, p.data, out_b.data, rows, layer, max_length);
        } else {
            k::attention(a.data, stride, clean.data, s.data, p.data, out_a.data, rows, layer);
            k::attention(b.data, stride, dirty.data, s.data, p.data, out_b.data, rows, layer);
        }
        auto oa = out_a.download(), ob = out_b.download();
        for (std::size_t i = 0; i < oa.size(); ++i) {
            if (!std::isfinite(__bfloat162float(oa[i])) || !std::isfinite(__bfloat162float(ob[i])) ||
                std::memcmp(&oa[i], &ob[i], sizeof(Bf16)))
                throw std::runtime_error("attention depends on stale cache contents");
        }
        compared += oa.size();
    };
    std::vector<int> slots, positions;
    for (int row = 0; row < 3; ++row)
        for (int token = 0; token < lengths[row]; ++token) {
            slots.push_back(initial_slots[row]); positions.push_back(token);
        }
    // Packed causal prefill also must ignore the stale future in each slot.
    append(slots, positions, true);
    for (int step = 0; step < 3; ++step) {
        slots.clear(); positions.clear();
        // Permute rows on each append; slot IDs never equal batch-row IDs.
        for (int i = 0; i < 3; ++i) {
            int row = (i + step + 1) % 3;
            slots.push_back(initial_slots[row]); positions.push_back(lengths[row]);
        }
        append(slots, positions, true);
        for (auto& length : lengths) ++length;
    }
    // Untouched cache coordinates remain different. This makes the negative
    // control explicit: equality cannot result from clearing the dirty cache.
    Bf16 clean_tail, dirty_tail;
    std::size_t tail = (static_cast<std::size_t>(8) * k::layers + layer) * 2 * k::kv_elements +
                       static_cast<std::size_t>(2047) * k::kv_width;
    checked(cudaMemcpy(&clean_tail, clean.data + tail, sizeof(Bf16), cudaMemcpyDeviceToHost));
    checked(cudaMemcpy(&dirty_tail, dirty.data + tail, sizeof(Bf16), cudaMemcpyDeviceToHost));
    if (!std::memcmp(&clean_tail, &dirty_tail, sizeof(Bf16)))
        throw std::runtime_error("stale-tail negative control unexpectedly equal");
    return {{"case", "stale-tail-isolation"}, {"fused_rope_cache", fusion},
            {"attention", fast ? "fast" : "naive"}, {"layer", layer}, {"slots", initial_slots},
            {"initial_lengths", {4, 17, 33}}, {"decode_steps", 3},
            {"attention_values_compared", compared}, {"append_values_checked", history_values_checked},
            {"attention_mismatches", 0}, {"stale_tail_remains_distinct", true}, {"status", "passed"}};
}

int main(int argc, char** argv)
{
    try {
        std::string output;
        int iterations = 31;
        bool reuse_only = false;
        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--output" && i + 1 < argc) output = argv[++i];
            else if (arg == "--iterations" && i + 1 < argc) iterations = std::stoi(argv[++i]);
            else if (arg == "--reuse-only") reuse_only = true;
            else throw std::runtime_error("usage: cache_fusion --output NEW.json [--iterations N] [--reuse-only]");
        }
        if (output.empty() || iterations < 1 || iterations > 10000 || std::filesystem::exists(output))
            throw std::runtime_error("supply a new output path and 1..10000 iterations");
        int device = 0;
        cudaDeviceProp prop{};
        checked(cudaGetDevice(&device)); checked(cudaGetDeviceProperties(&prop, device));
        json cases = json::array();
        if (reuse_only) {
            for (bool fusion : {false, true})
                for (bool fast : {false, true}) cases.push_back(run_reuse(fusion, fast));
        } else {
            for (int rows : {1, 4, 16}) cases.push_back(run_case(rows, rows == 1 ? 0 : 15, false, iterations, 8));
            cases.push_back(run_case(16, 7, false, iterations, 32));
            cases.push_back(run_case(128, 7, true, iterations, 8));
            cases.push_back(run_case(512, 15, true, iterations, 8));
        }
        json report = {{"status", "passed"}, {"device", prop.name}, {"iterations", iterations},
            {"timing", "CUDA-event samples, alternating AB/BA, three warmups, input D2D reset excluded; median us"},
            {"reference", "rope_qk + store_kv_fast; byte-identical QKV (including row padding), full cache and attention"},
            {"scope", reuse_only ? "model-free stale-tail isolation; simulates reuse, does not call Engine::release; no timings"
                                  : "model-free fusion correctness and latency; not a whole-model speedup"}, {"cases", cases}};
        if (reuse_only) {
            report["reference"] = "clean cache versus finite stale cache; identical initialized prefixes and bounded attention";
            report.erase("iterations"); report.erase("timing");
        }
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
