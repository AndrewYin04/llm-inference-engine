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
#include <stdexcept>
#include <thread>

using nlohmann::json;
using namespace inference;
using Clock = std::chrono::steady_clock;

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

int main(int argc, char** argv)
{
    try {
        std::map<std::string, std::string> args;
        for (int i = 1; i < argc; ++i) {
            const std::string key = argv[i];
            if (key == "--help") {
                std::cout << "inference --model DIR --input requests.json --output results.jsonl "
                             "[--batch-size 16] [--summary summary.json]\n";
                return 0;
            }
            if ((key != "--model" && key != "--input" && key != "--output" && key != "--batch-size" &&
                 key != "--summary") ||
                i + 1 == argc || args.contains(key))
                throw std::invalid_argument("unknown, duplicate, or incomplete option: " + key);
            args[key] = argv[++i];
        }
        for (const auto* key : {"--model", "--input", "--output"})
            if (!args.contains(key))
                throw std::invalid_argument(std::string("missing option ") + key);
        const int batch_size = args.contains("--batch-size")
                                   ? static_cast<int>(integer(json::parse(args.at("--batch-size")), 1, max_requests))
                                   : max_requests;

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

        const auto load_start = Clock::now();
        Engine engine(args.at("--model"));
        const double load_ms = std::chrono::duration<double, std::milli>(Clock::now() - load_start).count();
        std::ofstream output(output_path);
        std::ofstream summary_file(summary_path);
        if (!output || !summary_file)
            throw std::runtime_error("cannot open output or summary file");

        std::size_t total_tokens = 0;
        std::vector<double> latencies;
        BoundedQueue<Request> requests(max_requests);
        std::exception_ptr input_error;
        const auto run_start = Clock::now();
        std::jthread reader([&] {
            try {
                std::ifstream input(input_path);
                if (!input)
                    throw std::runtime_error("cannot open request file");
                const auto rows = json::parse(input);
                if (!rows.is_array() || rows.empty())
                    throw std::invalid_argument("requests must be a nonempty JSON array");

                for (const auto& row : rows) {
                    Request request;
                    request.id = integer(row.at("id"), 0, std::numeric_limits<RequestId>::max());
                    request.max_new_tokens = static_cast<int>(integer(row.at("max_new_tokens"), 1, max_sequence_tokens));
                    if (!row.at("prompt_tokens").is_array())
                        throw std::invalid_argument("prompt_tokens must be an array");
                    for (const auto& token : row.at("prompt_tokens"))
                        request.prompt_tokens.push_back(static_cast<int>(integer(token, 0, vocabulary_size - 1)));
                    if (!requests.push(std::move(request)))
                        break;
                }
            } catch (...) {
                input_error = std::current_exception();
            }
            requests.close();
        });

        try {
            run_fixed_batches(engine, requests, batch_size, [&](const Result& result) {
                const json record = {{"id", result.id},
                                     {"output_tokens", result.output_tokens},
                                     {"finish_reason", result.finish_reason},
                                     {"queue_ms", result.queue_ms},
                                     {"prefill_ms", result.prefill_ms},
                                     {"decode_ms", result.decode_ms},
                                     {"ttft_ms", result.ttft_ms},
                                     {"total_ms", result.total_ms}};
                output << record.dump() << '\n';
                output.flush();
                if (!output)
                    throw std::runtime_error("cannot write result");
                total_tokens += result.output_tokens.size();
                latencies.push_back(result.total_ms);
            });
        } catch (...) {
            requests.close();
            reader.join();
            throw;
        }
        reader.join();
        if (input_error)
            std::rethrow_exception(input_error);

        const double elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - run_start).count();
        std::sort(latencies.begin(), latencies.end());
        const auto p95_index = static_cast<std::size_t>(std::ceil(0.95 * latencies.size())) - 1;
        const json summary = {{"status", "completed"},
                              {"model_dir", args.at("--model")},
                              {"device", engine.device_name()},
                              {"batch_size", batch_size},
                              {"scheduler", "fixed_batch"},
                              {"prefill", "serial"},
                              {"requests", latencies.size()},
                              {"output_tokens", total_tokens},
                              {"load_ms", load_ms},
                              {"elapsed_ms", elapsed_ms},
                              {"tokens_per_second", elapsed_ms > 0 ? total_tokens * 1000.0 / elapsed_ms : 0},
                              {"p95_total_ms", latencies.at(p95_index)}};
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
