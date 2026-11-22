#include "attention_fixture.h"
#include "kernels.cuh"
#include "json.hpp"
#include <algorithm>
#include <cuda_runtime.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

using json = nlohmann::json;
namespace f = attention_fixture;
namespace k = inference::kernels;
static_assert(f::layers == k::layers && f::max_slots == inference::max_requests && f::hidden == k::hidden &&
              f::kv_width == k::kv_width && f::query_heads == k::query_heads && f::kv_heads == k::kv_heads &&
              f::head_dim == k::head_dim && f::max_sequence_tokens == inference::max_sequence_tokens &&
              f::kv_elements == k::kv_elements && f::cache_elements == k::cache_elements);

void checked(cudaError_t status)
{
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

template <class T>
struct DeviceArray
{
    T* data = nullptr;
    std::size_t count;
    explicit DeviceArray(std::size_t size) : count(size)
    {
        checked(cudaMalloc(reinterpret_cast<void**>(&data), count * sizeof(T)));
    }
    explicit DeviceArray(const std::vector<T>& source) : count(source.size())
    {
        checked(cudaMalloc(reinterpret_cast<void**>(&data), count * sizeof(T)));
        auto status = cudaMemcpy(data, source.data(), count * sizeof(T), cudaMemcpyHostToDevice);
        if (status != cudaSuccess) {
            cudaFree(data);
            data = nullptr;
            checked(status);
        }
    }
    ~DeviceArray() { cudaFree(data); }
    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;
    std::vector<T> download() const
    {
        std::vector<T> result(count);
        checked(cudaMemcpy(result.data(), data, count * sizeof(T), cudaMemcpyDeviceToHost));
        return result;
    }
};

std::vector<__nv_bfloat16> pack(const std::vector<float>& values)
{
    std::vector<__nv_bfloat16> result;
    result.reserve(values.size());
    for (float value : values)
        result.push_back(__float2bfloat16(value));
    return result;
}

struct Event
{
    cudaEvent_t value = nullptr;
    Event() { checked(cudaEventCreate(&value)); }
    ~Event() { cudaEventDestroy(value); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
};

template <class Operation>
double measure_us(Operation operation, int iterations)
{
    for (int warmup = 0; warmup < 3; ++warmup)
        operation();
    checked(cudaDeviceSynchronize());
    Event start, stop;
    checked(cudaEventRecord(start.value));
    for (int iteration = 0; iteration < iterations; ++iteration)
        operation();
    checked(cudaEventRecord(stop.value));
    checked(cudaEventSynchronize(stop.value));
    float milliseconds = 0;
    checked(cudaEventElapsedTime(&milliseconds, start.value, stop.value));
    return milliseconds * 1000.0 / iterations;
}

json run_case(const std::string& name, const std::vector<int>& lengths, int layer, int iterations, bool fast)
{
    f::Fixture fixture(lengths, layer);
    int rows = static_cast<int>(lengths.size());
    // Store prior tokens first, then append the current token for each request.
    // This verifies append writes rather than merely
    // overwriting a cache that already contains the expected current token.
    std::vector<float> prior_key, prior_value;
    std::vector<int> prior_slots, prior_positions;
    for (int row = 0; row < rows; ++row) {
        for (int token = 0; token + 1 < lengths[row]; ++token) {
            auto offset = (fixture.starts[row] + token) * f::kv_width;
            prior_key.insert(prior_key.end(), fixture.key.begin() + offset, fixture.key.begin() + offset + f::kv_width);
            prior_value.insert(prior_value.end(), fixture.value.begin() + offset, fixture.value.begin() + offset + f::kv_width);
            prior_slots.push_back(fixture.slots[row]);
            prior_positions.push_back(token);
        }
    }
    DeviceArray<__nv_bfloat16> cache(f::cache_elements);
    checked(cudaMemset(cache.data, 0, cache.count * sizeof(__nv_bfloat16)));
    DeviceArray<int> slots(fixture.slots), positions(fixture.positions);
    if (!prior_slots.empty()) {
        DeviceArray<__nv_bfloat16> key(pack(prior_key)), value(pack(prior_value));
        DeviceArray<int> history_slots(prior_slots), history_positions(prior_positions);
        k::store_kv(key.data, value.data, f::kv_width, cache.data, history_slots.data, history_positions.data,
                    static_cast<int>(prior_slots.size()), layer);
        checked(cudaDeviceSynchronize());
    }
    DeviceArray<__nv_bfloat16> key(pack(fixture.append_key)), value(pack(fixture.append_value));
    DeviceArray<__nv_bfloat16> query(pack(fixture.query));
    DeviceArray<__nv_bfloat16> output(pack(std::vector<float>(fixture.query.size(), f::sentinel)));
    const int max_length = *std::max_element(lengths.begin(), lengths.end());
    auto store = [&] {
        if (fast)
            k::store_kv_fast(key.data, value.data, f::kv_width, cache.data, slots.data, positions.data, rows, layer);
        else
            k::store_kv(key.data, value.data, f::kv_width, cache.data, slots.data, positions.data, rows, layer);
    };
    auto attention = [&] {
        if (fast)
            k::attention_fast(query.data, f::hidden, cache.data, slots.data, positions.data, output.data, rows,
                              layer, max_length);
        else
            k::attention(query.data, f::hidden, cache.data, slots.data, positions.data, output.data, rows, layer);
    };
    store();
    checked(cudaDeviceSynchronize());
    std::size_t cache_failures = 0;
    // Check all 1 GiB of slot/layer storage in small host chunks, without
    // allocating another full-sized host cache. This work is outside timing.
    std::vector<__nv_bfloat16> cache_chunk(1024 * 1024);
    for (std::size_t begin = 0; begin < cache.count; begin += cache_chunk.size()) {
        auto count = std::min(cache_chunk.size(), cache.count - begin);
        checked(cudaMemcpy(cache_chunk.data(), cache.data + begin, count * sizeof(__nv_bfloat16),
                           cudaMemcpyDeviceToHost));
        for (std::size_t i = 0; i < count; ++i)
            cache_failures += __bfloat162float(cache_chunk[i]) != fixture.expected_cache_value(begin + i);
    }
    // Do not run attention with corrupt addressing or missing K/V.
    if (cache_failures)
        return {{"case", name}, {"status", "failed"}, {"cache_mismatches", cache_failures}};

    attention();
    checked(cudaDeviceSynchronize());
    auto actual = output.download();
    auto expected = fixture.reference();
    double max_error = 0, sum_error = 0;
    std::size_t outside = 0;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        float value = __bfloat162float(actual[i]);
        double error = std::abs(static_cast<double>(value) - expected[i]);
        bool finite = std::isfinite(value);
        outside += !finite || error > 0.02 + 0.02 * std::abs(expected[i]);
        if (finite) {
            max_error = std::max(max_error, error);
            sum_error += error;
        }
    }
    json result = {{"case", name}, {"kernel", fast ? "fast" : "naive"}, {"status", outside ? "failed" : "passed"}, {"batch_size", rows},
                   {"context_lengths", lengths}, {"layer", layer}, {"slots", fixture.slots},
                   {"cache_layout", "fixed per-slot/layer K and V regions; all unused elements checked"},
                   {"cache_elements_checked", cache.count},
                   {"cache_mismatches", cache_failures}, {"outside_tolerance", outside},
                   {"output_values", expected.size()}, {"max_absolute_error", max_error},
                   {"mean_absolute_error", sum_error / expected.size()}, {"rtol", 0.02}, {"atol", 0.02}};
    if (!outside) {
        result["kv_append_us"] = measure_us(store, iterations);
        result["attention_us"] = measure_us(attention, iterations);
    }
    return result;
}

int main(int argc, char** argv)
{
    json report = {{"status", "failed"}, {"scope", "model-free KV append and decode attention"},
                   {"reference", "independent CPU contiguous history, stable softmax, BF16 rounding"},
                   {"fixture_version", 1}, {"model_weights_required", false}, {"cases", json::array()},
                   {"timing", "CUDA-event mean over repeated resident-data operations; excludes transfers and CPU reference"}};
    std::filesystem::path output_path;
    int exit_code = 1;
    try {
        int iterations = 20;
        bool fast = false;
        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            if ((arg != "--output" && arg != "--iterations" && arg != "--kernel") || i + 1 == argc)
                throw std::invalid_argument(
                    "usage: attention_demo --output NEW_REPORT.json [--iterations 20] [--kernel naive|fast]");
            std::string value = argv[++i];
            if (arg == "--kernel") {
                if (value != "naive" && value != "fast")
                    throw std::invalid_argument("--kernel must be naive or fast");
                fast = value == "fast";
            } else if (arg == "--output") {
                if (!output_path.empty())
                    throw std::invalid_argument("duplicate output option");
                output_path = value;
            } else {
                std::size_t consumed = 0;
                iterations = std::stoi(value, &consumed);
                if (consumed != value.size() || iterations < 1 || iterations > 1000)
                    throw std::invalid_argument("iterations must be 1..1000");
            }
        }
        if (output_path.empty())
            throw std::invalid_argument("--output is required");
        if (std::filesystem::exists(output_path))
            throw std::invalid_argument("output exists; choose a new report path");
        if (!output_path.parent_path().empty() && !std::filesystem::is_directory(output_path.parent_path()))
            throw std::invalid_argument("create the output directory first");
        int devices = 0;
        checked(cudaGetDeviceCount(&devices));
        if (!devices) {
            report["status"] = "skipped";
            report["reason"] = "no CUDA device";
            exit_code = 77;
        } else {
            int device_id = 0, runtime = 0, driver = 0;
            checked(cudaGetDevice(&device_id));
            cudaDeviceProp device{};
            checked(cudaGetDeviceProperties(&device, device_id));
            checked(cudaRuntimeGetVersion(&runtime));
            checked(cudaDriverGetVersion(&driver));
            report["device"] = device.name;
            report["compute_capability"] = std::to_string(device.major) + "." + std::to_string(device.minor);
            report["cuda_runtime"] = runtime;
            report["cuda_driver"] = driver;
            report["iterations"] = iterations;
            report["warmup_iterations"] = 3;
            report["kernel"] = fast ? "fast" : "naive";
            bool passed = true;
            auto run = [&](const std::string& name, const std::vector<int>& lengths, int layer) {
                auto result = run_case(name, lengths, layer, iterations, fast);
                passed = passed && result.at("status") == "passed";
                std::cerr << name << ": " << result.at("status") << '\n';
                report["cases"].push_back(std::move(result));
            };
            for (int length : {16, 128, 512, 2047})
                run("single-" + std::to_string(length), {length}, 0);
            run("ragged-4", {1, 17, 129, 2047}, 7);
            run("ragged-16", {1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 512, 2047}, 15);
            report["status"] = passed ? "passed" : "failed";
            exit_code = passed ? 0 : 1;
        }
    } catch (const std::exception& error) {
        report["reason"] = error.what();
    }
    std::cout << report.dump(2) << '\n';
    // Preserve any pre-existing report, including after option/validation errors.
    if (!output_path.empty() && !std::filesystem::exists(output_path)) {
        std::ofstream file(output_path);
        file << report.dump(2) << '\n';
        if (!file) {
            std::cerr << "could not write report: " << output_path << '\n';
            return 1;
        }
    }
    return exit_code;
}
