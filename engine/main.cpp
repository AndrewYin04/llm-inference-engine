#include "engine.h"
#include "runtime.h"
#include "json.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <thread>

using nlohmann::json;
using namespace inference;

namespace {

constexpr const char* usage =
    "inference --model DIR --input requests.json --output results.jsonl [--summary summary.json]\n"
    "          [--stream tokens.jsonl]\n"
    "  scheduling: [--policy fixed|continuous] [--batch-size 1-16] [--batch-timeout-ms MS]\n"
    "              [--prefill serial|batched] [--ignore-eos] [--warmup]\n"
    "  engine:     [--attention naive|fast] [--fused-norm] [--gemm separate|fused|lt|custom]\n"
    "              [--output cpu|gpu|fused] [--cuda-graphs] [--op-timing]\n"
    "              [--preset baseline|optimized]  (explicit flags override the preset)\n"
    "Defaults are the original engine: fixed batching, serial prefill, naive kernels.\n";

json phase_json(const PhaseTimes& phase)
{
    return {{"calls", phase.calls}, {"rows", phase.rows}, {"gpu_ms", phase.gpu_ms}, {"op_ms", phase.op_ms}};
}

std::int64_t integer(const json& value, std::int64_t low, std::int64_t high)
{
    if (!value.is_number_integer() ||
        (value.is_number_unsigned() && value.get<std::uint64_t>() > static_cast<std::uint64_t>(high)))
        throw std::invalid_argument("expected an integer in the supported range");
    const auto number = value.get<std::int64_t>();
    if (number < low || number > high)
        throw std::invalid_argument("integer is outside the supported range");
    return number;
}

double number(const json& value, double low, double high)
{
    if (!value.is_number())
        throw std::invalid_argument("expected a number");
    const double result = value.get<double>();
    if (!(result >= low && result <= high))
        throw std::invalid_argument("number is outside the supported range");
    return result;
}

double milliseconds_since(Clock::time_point begin)
{
    return std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
}

json distribution(std::vector<double> values)
{
    std::sort(values.begin(), values.end());
    auto rank = [&](double fraction) {
        auto index = static_cast<std::size_t>(std::ceil(fraction * values.size()));
        return values.at(std::max<std::size_t>(index, 1) - 1);
    };
    return {{"mean", std::accumulate(values.begin(), values.end(), 0.0) / values.size()},
            {"p50", rank(0.50)},
            {"p95", rank(0.95)},
            {"p99", rank(0.99)},
            {"max", values.back()}};
}

// Runs every prefill length class and decode batch size once so that first-use
// CUDA and cuBLAS setup is not charged to measured requests.
void warm_up(Engine& engine, int max_active)
{
    const int lengths[] = {4, 64, 256, max_prompt_tokens};
    std::vector<RequestId> ids;
    std::vector<int> tokens;
    for (int i = 0; i < max_active; ++i) {
        std::vector<int> prompt(lengths[i % 4], 791);
        prompt[0] = 128000;
        tokens.push_back(engine.prefill(i, prompt).token);
        ids.push_back(i);
    }
    for (int size = 1; size <= max_active; ++size) {
        std::vector<RequestId> batch(ids.begin(), ids.begin() + size);
        std::vector<int> last(tokens.begin(), tokens.begin() + size);
        auto outputs = engine.decode_step(batch, last);
        for (int i = 0; i < size; ++i)
            tokens[i] = outputs[i].token;
    }
    for (auto id : ids)
        engine.release(id);
}

}

int main(int argc, char** argv)
{
    try {
        const std::set<std::string> valued = {"--model",     "--input",  "--output", "--batch-size", "--summary",
                                              "--policy",    "--batch-timeout-ms",  "--prefill",   "--attention",
                                              "--gemm",      "--output-mode",       "--preset", "--stream"};
        const std::set<std::string> flags = {"--ignore-eos", "--warmup", "--cuda-graphs", "--fused-norm", "--op-timing"};
        std::map<std::string, std::string> args;
        for (int i = 1; i < argc; ++i) {
            const std::string key = argv[i];
            if (key == "--help") {
                std::cout << usage;
                return 0;
            }
            if (args.contains(key))
                throw std::invalid_argument("duplicate option: " + key);
            if (flags.contains(key))
                args[key] = "";
            else if (valued.contains(key) && i + 1 < argc)
                args[key] = argv[++i];
            else
                throw std::invalid_argument("unknown or incomplete option: " + key);
        }
        for (const auto* key : {"--model", "--input", "--output"})
            if (!args.contains(key))
                throw std::invalid_argument(std::string("missing option ") + key);

        SchedulerOptions options;
        const std::string policy = args.contains("--policy") ? args.at("--policy") : "fixed";
        if (policy == "fixed")
            options.policy = Policy::fixed;
        else if (policy == "continuous")
            options.policy = Policy::continuous;
        else
            throw std::invalid_argument("--policy must be fixed or continuous");
        options.max_active = args.contains("--batch-size")
                                 ? static_cast<int>(integer(json::parse(args.at("--batch-size")), 1, max_requests))
                                 : max_requests;
        if (args.contains("--batch-timeout-ms")) {
            if (options.policy != Policy::fixed)
                throw std::invalid_argument("--batch-timeout-ms applies only to --policy fixed");
            options.batch_timeout_ms = number(json::parse(args.at("--batch-timeout-ms")), 0, 3.6e6);
        }
        options.ignore_eos = args.contains("--ignore-eos");

        EngineOptions engine_options;
        const std::string preset = args.contains("--preset") ? args.at("--preset") : "baseline";
        if (preset == "optimized") {
            engine_options = optimized_options();
            options.batched_prefill = true;
        } else if (preset != "baseline") {
            throw std::invalid_argument("--preset must be baseline or optimized");
        }
        auto choose = [&](const char* key, auto& field, auto... choices) {
            if (!args.contains(key))
                return;
            for (auto choice : {choices...})
                if (args.at(key) == to_string(choice)) {
                    field = choice;
                    return;
                }
            throw std::invalid_argument(std::string("unsupported value for ") + key);
        };
        choose("--attention", engine_options.attention, AttentionKernel::naive, AttentionKernel::fast);
        choose("--gemm", engine_options.gemm, GemmMode::separate, GemmMode::fused, GemmMode::lt, GemmMode::custom);
        choose("--output-mode", engine_options.output, OutputMode::cpu, OutputMode::gpu, OutputMode::fused);
        if (args.contains("--fused-norm"))
            engine_options.fused_norm = true;
        if (args.contains("--cuda-graphs"))
            engine_options.cuda_graphs = true;
        if (args.contains("--op-timing")) {
            engine_options.op_timing = true;
            engine_options.cuda_graphs = false;
        }
        if (args.contains("--prefill")) {
            const auto& prefill = args.at("--prefill");
            if (prefill != "serial" && prefill != "batched")
                throw std::invalid_argument("--prefill must be serial or batched");
            options.batched_prefill = prefill == "batched";
        }

        const auto output_path = std::filesystem::absolute(args.at("--output")).lexically_normal();
        const auto summary_path =
            std::filesystem::absolute(args.contains("--summary") ? args.at("--summary")
                                                                 : args.at("--output") + ".summary.json")
                .lexically_normal();
        const auto input_path = std::filesystem::absolute(args.at("--input")).lexically_normal();
        if (output_path == input_path || summary_path == input_path || output_path == summary_path)
            throw std::invalid_argument("input, output, and summary must be different files");
        if (std::filesystem::exists(output_path) || std::filesystem::exists(summary_path))
            throw std::invalid_argument("output already exists; choose new output and summary paths");
        std::filesystem::path stream_path;
        if (args.contains("--stream")) {
            stream_path = std::filesystem::absolute(args.at("--stream")).lexically_normal();
            if (stream_path == input_path || stream_path == output_path || stream_path == summary_path)
                throw std::invalid_argument("stream must use a separate output path");
            if (std::filesystem::exists(stream_path))
                throw std::invalid_argument("stream output already exists; choose a new path");
        }

        const auto load_start = Clock::now();
        Engine engine(args.at("--model"), engine_options);
        const double load_ms = milliseconds_since(load_start);
        double warmup_ms = 0;
        if (args.contains("--warmup")) {
            const auto warmup_start = Clock::now();
            warm_up(engine, options.max_active);
            warmup_ms = milliseconds_since(warmup_start);
        }
        engine.reset_times();
        std::ofstream output(output_path);
        std::ofstream summary_file(summary_path);
        if (!output || !summary_file)
            throw std::runtime_error("cannot open output or summary file");
        std::ofstream token_stream;
        if (!stream_path.empty()) {
            token_stream.open(stream_path);
            if (!token_stream)
                throw std::runtime_error("cannot open token stream");
        }

        std::vector<double> totals, ttfts, queues;
        BoundedQueue<Request> requests(max_requests);
        std::exception_ptr input_error;
        const auto run_start = Clock::now();
        options.start = run_start;
        std::function<void(RequestId, int)> on_token;
        std::function<void(RequestId)> on_admit;
        if (token_stream.is_open()) {
            on_token = [&](RequestId id, int token) {
                const json event = {{"id", id}, {"token", token}, {"at_ms", milliseconds_since(run_start)}};
                token_stream << event.dump() << '\n';
                token_stream.flush();
                if (!token_stream)
                    throw std::runtime_error("cannot write token stream");
            };
            on_admit = [&](RequestId id) {
                const json event = {{"id", id}, {"event", "admitted"}, {"at_ms", milliseconds_since(run_start)}};
                token_stream << event.dump() << '\n';
                token_stream.flush();
                if (!token_stream)
                    throw std::runtime_error("cannot write token stream");
            };
        }
        // Client thread: converts records and submits each one at its arrival time.
        std::jthread reader([&] {
            try {
                std::ifstream input(input_path);
                if (!input)
                    throw std::runtime_error("cannot open request file");
                const auto rows = json::parse(input);
                if (!rows.is_array() || rows.empty())
                    throw std::invalid_argument("requests must be a nonempty JSON array");

                double previous_arrival = 0;
                for (const auto& row : rows) {
                    Request request;
                    request.id = integer(row.at("id"), 0, std::numeric_limits<RequestId>::max());
                    request.max_new_tokens = static_cast<int>(integer(row.at("max_new_tokens"), 1, max_sequence_tokens));
                    if (!row.at("prompt_tokens").is_array())
                        throw std::invalid_argument("prompt_tokens must be an array");
                    for (const auto& token : row.at("prompt_tokens"))
                        request.prompt_tokens.push_back(static_cast<int>(integer(token, 0, vocabulary_size - 1)));
                    request.arrival_ms = row.contains("arrival_ms") ? number(row.at("arrival_ms"), 0, 8.64e7) : 0;
                    if (request.arrival_ms < previous_arrival)
                        throw std::invalid_argument("requests must be sorted by arrival_ms");
                    previous_arrival = request.arrival_ms;
                    std::this_thread::sleep_until(
                        run_start + std::chrono::duration_cast<Clock::duration>(
                                        std::chrono::duration<double, std::milli>(request.arrival_ms)));
                    if (!requests.push(std::move(request)))
                        break;
                }
            } catch (...) {
                input_error = std::current_exception();
            }
            requests.close();
        });

        SchedulerStats stats;
        try {
            stats = run_scheduler(engine, requests, options, [&](const Result& result) {
                const json record = {{"id", result.id},
                                     {"output_tokens", result.output_tokens},
                                     {"finish_reason", result.finish_reason},
                                     {"arrival_ms", result.arrival_at_ms},
                                     {"admitted_at_ms", result.admitted_at_ms},
                                     {"finished_at_ms", result.finished_at_ms},
                                     {"queue_ms", result.queue_ms},
                                     {"prefill_ms", result.prefill_ms},
                                     {"decode_ms", result.decode_ms},
                                     {"ttft_ms", result.ttft_ms},
                                     {"total_ms", result.total_ms}};
                output << record.dump() << '\n';
                output.flush();
                if (!output)
                    throw std::runtime_error("cannot write result");
                totals.push_back(result.total_ms);
                ttfts.push_back(result.ttft_ms);
                queues.push_back(result.queue_ms);
            }, on_token, on_admit);
        } catch (...) {
            requests.close();
            reader.join();
            throw;
        }
        reader.join();
        if (input_error)
            std::rethrow_exception(input_error);

        const double elapsed_ms = stats.elapsed_ms;
        const double busy_ms = stats.prefill_ms + stats.decode_ms;
        const json summary = {
            {"status", "completed"},
            {"model_dir", args.at("--model")},
            {"device", engine.device_name()},
            {"scheduler", policy_name(options.policy)},
            {"batch_size", options.max_active},
            {"batch_timeout_ms", options.batch_timeout_ms ? json(*options.batch_timeout_ms) : json(nullptr)},
            {"ignore_eos", options.ignore_eos},
            {"prefill", options.batched_prefill ? "batched" : "serial"},
            {"engine",
             {{"attention", to_string(engine_options.attention)},
              {"fused_norm", engine_options.fused_norm},
              {"gemm", to_string(engine_options.gemm)},
              {"output", to_string(engine_options.output)},
              {"cuda_graphs", engine_options.cuda_graphs},
              {"op_timing", engine_options.op_timing}}},
            {"requests", stats.requests},
            {"output_tokens", stats.output_tokens},
            {"load_ms", load_ms},
            {"warmup_ms", warmup_ms},
            {"elapsed_ms", elapsed_ms},
            {"tokens_per_second", elapsed_ms > 0 ? stats.output_tokens * 1000.0 / elapsed_ms : 0},
            {"p95_total_ms", distribution(totals).at("p95")},
            {"total_ms", distribution(totals)},
            {"ttft_ms", distribution(ttfts)},
            {"queue_ms", distribution(queues)},
            {"prefill_calls", stats.prefill_calls},
            {"prefill_ms", stats.prefill_ms},
            {"decode_steps", stats.decode_steps},
            {"decode_ms", stats.decode_ms},
            {"mean_decode_batch", stats.decode_steps ? double(stats.decode_rows) / stats.decode_steps : 0},
            {"slot_occupancy",
             stats.decode_steps ? double(stats.decode_rows) / (double(stats.decode_steps) * options.max_active) : 0},
            {"executor_busy_fraction", elapsed_ms > 0 ? busy_ms / elapsed_ms : 0},
            {"executor_idle_ms", elapsed_ms - busy_ms},
            // GPU time is measured with CUDA events around each executor call;
            // host_overhead_ms is executor wall time not covered by it.
            {"gpu_prefill", phase_json(engine.times().prefill)},
            {"gpu_decode", phase_json(engine.times().decode)},
            {"gpu_busy_ms", engine.times().prefill.gpu_ms + engine.times().decode.gpu_ms},
            {"host_overhead_ms", busy_ms - engine.times().prefill.gpu_ms - engine.times().decode.gpu_ms}};
        summary_file << summary.dump(2) << '\n';
        if (!summary_file)
            throw std::runtime_error("cannot write summary");
        std::cout << summary.dump(2) << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "inference: " << error.what() << '\n';
        return 1;
    }
}
