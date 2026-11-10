#include "runtime.h"
#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <unordered_set>

namespace inference {
namespace {
using Clock = std::chrono::steady_clock;

double milliseconds(Clock::time_point begin, Clock::time_point end)
{
    return std::chrono::duration<double, std::milli>(end - begin).count();
}
}

void validate_request(const Request& request)
{
    if (request.id < 0)
        throw std::invalid_argument("request id must be nonnegative");
    if (request.prompt_tokens.empty() || request.prompt_tokens.size() > max_prompt_tokens)
        throw std::invalid_argument("prompt must contain 1 to 512 tokens");
    if (request.max_new_tokens < 1 || request.max_new_tokens > max_sequence_tokens ||
        request.prompt_tokens.size() + static_cast<std::size_t>(request.max_new_tokens) > max_sequence_tokens)
        throw std::invalid_argument("prompt plus requested output must fit 2048 tokens");
    for (int token : request.prompt_tokens)
        if (token < 0 || token >= vocabulary_size)
            throw std::invalid_argument("token id is outside the model vocabulary");
}

void run_fixed_batches(Executor& executor, BoundedQueue<Request>& requests, int batch_size,
                       const std::function<void(const Result&)>& on_result)
{
    std::vector<RequestId> active_ids;
    try {
        if (batch_size < 1 || batch_size > max_requests)
            throw std::invalid_argument("batch size must be between 1 and 16");
        if (!on_result)
            throw std::invalid_argument("result callback is required");

        std::unordered_set<RequestId> unique_ids;
        active_ids.reserve(batch_size);
        const auto start = Clock::now();
        while (true) {
            std::vector<Request> batch;
            while (batch.size() < static_cast<std::size_t>(batch_size)) {
                auto request = requests.pop();
                if (!request)
                    break;
                validate_request(*request);
                if (!unique_ids.insert(request->id).second)
                    throw std::invalid_argument("duplicate request id");
                batch.push_back(std::move(*request));
            }
            if (batch.empty())
                break;

            std::vector<Result> results;
            std::vector<std::size_t> active_rows;
            std::vector<int> last_tokens;
            results.reserve(batch.size());

            auto finish = [&](std::size_t row, int token) {
                auto& result = results[row];
                const auto& request = batch[row];
                if (token < 0 || token >= vocabulary_size)
                    throw std::runtime_error("executor returned an invalid token");

                result.output_tokens.push_back(token);
                const auto& eos = executor.eos_tokens();
                const bool is_eos = std::find(eos.begin(), eos.end(), token) != eos.end();
                if (!is_eos && result.output_tokens.size() < static_cast<std::size_t>(request.max_new_tokens))
                    return false;

                result.finish_reason = is_eos ? "eos" : "length";
                executor.release(result.id);
                std::erase(active_ids, result.id);
                result.total_ms = milliseconds(start, Clock::now());
                on_result(result);
                return true;
            };

            for (std::size_t row = 0; row < batch.size(); ++row) {
                const auto& request = batch[row];
                Result result{request.id, {}, ""};
                const auto before = Clock::now();
                result.queue_ms = milliseconds(start, before);
                auto output = executor.prefill(request.id, request.prompt_tokens);
                active_ids.push_back(request.id);
                const auto after = Clock::now();
                result.prefill_ms = milliseconds(before, after);
                result.ttft_ms = milliseconds(start, after);
                results.push_back(std::move(result));
                if (!finish(row, output.token)) {
                    active_rows.push_back(row);
                    last_tokens.push_back(output.token);
                }
            }

            while (!active_rows.empty()) {
                std::vector<RequestId> ids;
                for (auto row : active_rows)
                    ids.push_back(results[row].id);

                const auto before = Clock::now();
                auto outputs = executor.decode_step(ids, last_tokens);
                const double elapsed = milliseconds(before, Clock::now());
                if (outputs.size() != ids.size())
                    throw std::runtime_error("executor returned the wrong batch size");

                std::vector<std::size_t> remaining;
                last_tokens.clear();
                for (std::size_t i = 0; i < outputs.size(); ++i) {
                    const auto row = active_rows[i];
                    results[row].decode_ms += elapsed;
                    if (!finish(row, outputs[i].token)) {
                        remaining.push_back(row);
                        last_tokens.push_back(outputs[i].token);
                    }
                }
                active_rows = std::move(remaining);
            }
        }
    } catch (...) {
        requests.close();
        for (auto id : active_ids) {
            try {
                executor.release(id);
            } catch (...) {
            }
        }
        throw;
    }
}

}
