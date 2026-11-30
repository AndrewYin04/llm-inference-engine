#include "runtime.h"
#include <algorithm>
#include <stdexcept>
#include <unordered_set>

namespace inference {
namespace {

double milliseconds(Clock::time_point begin, Clock::time_point end)
{
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

Clock::time_point after(Clock::time_point begin, double ms)
{
    return begin + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double, std::milli>(ms));
}

struct Active
{
    Request request;
    Result result;
    int last_token = 0;
    bool released = false;
};

class Scheduler
{
public:
    Scheduler(Executor& executor, BoundedQueue<Request>& requests, const SchedulerOptions& options,
              const std::function<void(const Result&)>& on_result,
              const std::function<void(RequestId, int)>& on_token,
              const std::function<void(RequestId)>& on_admit)
        : executor(executor), requests(requests), options(options), on_result(on_result), on_token(on_token),
          on_admit(on_admit), start(options.start.value_or(Clock::now()))
    {
        if (options.max_active < 1 || options.max_active > max_requests)
            throw std::invalid_argument("batch size must be between 1 and 16");
        if (options.batch_timeout_ms && !(*options.batch_timeout_ms >= 0))
            throw std::invalid_argument("batch timeout must be nonnegative");
        if (!on_result)
            throw std::invalid_argument("result callback is required");
        active.reserve(options.max_active);
    }

    SchedulerStats run()
    {
        try {
            while (true) {
                if (options.policy == Policy::fixed ? active.empty() && !admit_group() : !admit_continuous())
                    break;
                if (!active.empty())
                    decode();
            }
        } catch (...) {
            requests.close();
            for (const auto& entry : active) {
                if (entry.released)
                    continue;
                try {
                    executor.release(entry.request.id);
                } catch (...) {
                }
            }
            throw;
        }
        stats.elapsed_ms = milliseconds(start, Clock::now());
        return stats;
    }

private:
    Executor& executor;
    BoundedQueue<Request>& requests;
    const SchedulerOptions& options;
    const std::function<void(const Result&)>& on_result;
    const std::function<void(RequestId, int)>& on_token;
    const std::function<void(RequestId)>& on_admit;
    const Clock::time_point start;
    std::vector<Active> active;
    std::unordered_set<RequestId> seen;
    SchedulerStats stats;

    // Fixed policy: block for one request, then fill the group. Returns false
    // when the input is exhausted.
    bool admit_group()
    {
        auto first = requests.pop();
        if (!first)
            return false;
        std::vector<Request> group;
        group.push_back(std::move(*first));
        const auto deadline =
            options.batch_timeout_ms ? std::optional(after(Clock::now(), *options.batch_timeout_ms)) : std::nullopt;
        while (group.size() < static_cast<std::size_t>(options.max_active)) {
            auto next = deadline ? requests.pop_until(*deadline) : requests.pop();
            if (!next)
                break;
            group.push_back(std::move(*next));
        }
        admit(std::move(group));
        return true;
    }

    // Continuous policy: take every waiting request that fits. Blocks only when
    // nothing is active. Returns false once nothing is active and input ended.
    bool admit_continuous()
    {
        std::vector<Request> admitted;
        while (active.size() + admitted.size() < static_cast<std::size_t>(options.max_active)) {
            auto request = active.empty() && admitted.empty() ? requests.pop() : requests.try_pop();
            if (!request)
                break;
            admitted.push_back(std::move(*request));
        }
        admit(std::move(admitted));
        return !active.empty() || !requests.drained();
    }

    // Prefills the requests, one call each or, with batched_prefill, in packed
    // calls of at most max_prompt_tokens prompt tokens.
    void admit(std::vector<Request> group)
    {
        std::size_t next = 0;
        while (next < group.size()) {
            std::size_t end = next + 1;
            if (options.batched_prefill) {
                std::size_t tokens = group[next].prompt_tokens.size();
                while (end < group.size() && tokens + group[end].prompt_tokens.size() <= max_prompt_tokens)
                    tokens += group[end++].prompt_tokens.size();
            }
            prefill(group, next, end);
            next = end;
        }
    }

    void prefill(std::vector<Request>& group, std::size_t begin, std::size_t end)
    {
        std::vector<RequestId> ids;
        std::vector<std::vector<int>> prompts;
        for (std::size_t i = begin; i < end; ++i) {
            validate_request(group[i]);
            if (!seen.insert(group[i].id).second)
                throw std::invalid_argument("duplicate request id");
            ids.push_back(group[i].id);
            prompts.push_back(group[i].prompt_tokens);
        }
        if (on_admit)
            for (auto id : ids)
                on_admit(id);
        const auto before = Clock::now();
        auto outputs = end - begin == 1 ? std::vector<TokenOutput>{executor.prefill(ids[0], prompts[0])}
                                        : executor.prefill_batch(ids, prompts);
        const auto after_prefill = Clock::now();
        if (outputs.size() != ids.size())
            throw std::runtime_error("executor returned the wrong prefill count");
        ++stats.prefill_calls;
        const double elapsed = milliseconds(before, after_prefill);
        stats.prefill_ms += elapsed;
        for (std::size_t i = begin; i < end; ++i) {
            Active entry{std::move(group[i]), {}, 0, false};
            auto& result = entry.result;
            result.id = entry.request.id;
            result.arrival_at_ms = entry.request.arrival_ms;
            const auto arrival = after(start, entry.request.arrival_ms);
            result.admitted_at_ms = milliseconds(start, before);
            result.queue_ms = milliseconds(arrival, before);
            result.prefill_ms = elapsed;
            result.ttft_ms = milliseconds(arrival, after_prefill);
            active.push_back(std::move(entry));
        }
        // Report first tokens only after every request of the call is active,
        // so a failure releases all of them.
        std::vector<Active> kept;
        const std::size_t first_new = active.size() - outputs.size();
        for (std::size_t i = 0; i < active.size(); ++i) {
            if (i >= first_new && finish(active[i], outputs[i - first_new].token))
                continue;
            kept.push_back(std::move(active[i]));
        }
        active = std::move(kept);
    }

    void decode()
    {
        std::vector<RequestId> ids;
        std::vector<int> last_tokens;
        for (const auto& entry : active) {
            ids.push_back(entry.request.id);
            last_tokens.push_back(entry.last_token);
        }
        const auto before = Clock::now();
        auto outputs = executor.decode_step(ids, last_tokens);
        const double elapsed = milliseconds(before, Clock::now());
        if (outputs.size() != ids.size())
            throw std::runtime_error("executor returned the wrong batch size");
        ++stats.decode_steps;
        stats.decode_rows += ids.size();
        stats.decode_ms += elapsed;

        std::vector<Active> remaining;
        remaining.reserve(active.size());
        for (std::size_t i = 0; i < outputs.size(); ++i) {
            active[i].result.decode_ms += elapsed;
            if (!finish(active[i], outputs[i].token))
                remaining.push_back(std::move(active[i]));
        }
        active = std::move(remaining);
    }

    // Records a generated token. Returns true, after releasing the request's
    // slot and reporting it, when the request is complete.
    bool finish(Active& entry, int token)
    {
        if (token < 0 || token >= vocabulary_size)
            throw std::runtime_error("executor returned an invalid token");
        auto& result = entry.result;
        result.output_tokens.push_back(token);
        entry.last_token = token;
        if (on_token)
            on_token(result.id, token);
        const auto& eos = executor.eos_tokens();
        const bool is_eos = !options.ignore_eos && std::find(eos.begin(), eos.end(), token) != eos.end();
        if (!is_eos && result.output_tokens.size() < static_cast<std::size_t>(entry.request.max_new_tokens))
            return false;

        result.finish_reason = is_eos ? "eos" : "length";
        executor.release(result.id);
        entry.released = true;
        const auto now = Clock::now();
        result.finished_at_ms = milliseconds(start, now);
        result.total_ms = milliseconds(after(start, entry.request.arrival_ms), now);
        ++stats.requests;
        stats.output_tokens += result.output_tokens.size();
        on_result(result);
        return true;
    }
};

}

const char* policy_name(Policy policy)
{
    return policy == Policy::fixed ? "fixed_batch" : "continuous_batch";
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
    if (!(request.arrival_ms >= 0) || request.arrival_ms > 24.0 * 3600 * 1000)
        throw std::invalid_argument("arrival_ms must be between 0 and one day");
    for (int token : request.prompt_tokens)
        if (token < 0 || token >= vocabulary_size)
            throw std::invalid_argument("token id is outside the model vocabulary");
}

SchedulerStats run_scheduler(Executor& executor, BoundedQueue<Request>& requests, const SchedulerOptions& options,
                             const std::function<void(const Result&)>& on_result,
                             const std::function<void(RequestId, int)>& on_token,
                             const std::function<void(RequestId)>& on_admit)
{
    try {
        return Scheduler(executor, requests, options, on_result, on_token, on_admit).run();
    } catch (...) {
        requests.close();
        throw;
    }
}

void run_fixed_batches(Executor& executor, BoundedQueue<Request>& requests, int batch_size,
                       const std::function<void(const Result&)>& on_result)
{
    SchedulerOptions options;
    options.max_active = batch_size;
    run_scheduler(executor, requests, options, on_result);
}

}
