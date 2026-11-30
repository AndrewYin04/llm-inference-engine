#include "runtime.h"
#include <algorithm>
#include <chrono>
#include <iostream>
#include <map>
#include <stdexcept>
#include <thread>

using namespace inference;

void require(bool condition, const char* message)
{
    if (!condition)
        throw std::runtime_error(message);
}

class FakeExecutor final : public Executor
{
public:
    std::map<RequestId, std::vector<int>> scripts;
    std::map<RequestId, std::size_t> active;
    std::map<RequestId, std::size_t> active_at_admission;
    std::map<RequestId, std::size_t> release_calls;
    std::vector<std::size_t> decode_sizes;
    std::size_t max_active_seen = 0;
    std::vector<std::size_t> prefill_batches;  // prompts per prefill_batch call
    bool fail_decode = false;

    TokenOutput prefill(RequestId id, const std::vector<int>&) override
    {
        active_at_admission[id] = active.size();
        require(!active.contains(id), "request admitted twice");
        active[id] = 0;
        max_active_seen = std::max(max_active_seen, active.size());
        return {scripts.at(id).at(0), {}};
    }

    std::vector<TokenOutput> decode_step(const std::vector<RequestId>& ids,
                                       const std::vector<int>& last_tokens) override
    {
        if (fail_decode)
            throw std::runtime_error("decode failed");
        require(ids.size() == last_tokens.size(), "decode input sizes differ");
        require(ids.size() == active.size(), "decode must include every active request");
        decode_sizes.push_back(ids.size());
        std::vector<TokenOutput> outputs;
        for (std::size_t i = 0; i < ids.size(); ++i) {
            auto& position = active.at(ids[i]);
            require(last_tokens[i] == scripts.at(ids[i]).at(position), "wrong previous token");
            outputs.push_back({scripts.at(ids[i]).at(++position), {}});
        }
        return outputs;
    }

    std::vector<TokenOutput> prefill_batch(const std::vector<RequestId>& ids,
                                           const std::vector<std::vector<int>>& prompts) override
    {
        prefill_batches.push_back(ids.size());
        return Executor::prefill_batch(ids, prompts);
    }

    void release(RequestId id) override
    {
        ++release_calls[id];
        require(active.erase(id) == 1, "request must be released exactly once");
    }

    const std::vector<int>& eos_tokens() const override
    {
        static const std::vector<int> eos{128001, 128009};
        return eos;
    }
};

void batching()
{
    FakeExecutor executor;
    executor.scripts = {{10, {101, 102}}, {11, {201, 202, 128009}}, {12, {301}}};
    BoundedQueue<Request> requests(1);
    std::jthread producer([&] {
        for (const auto& request : std::vector<Request>{{10, {8}, 2}, {11, {9, 10}, 5}, {12, {11}, 1}})
            if (!requests.push(request))
                break;
        requests.close();
    });
    std::vector<Result> results;
    run_fixed_batches(executor, requests, 2, [&](const Result& result) {
        results.push_back(result);
    });
    require(results.size() == 3, "every request must complete");
    require(results[0].id == 10 && results[0].output_tokens == std::vector<int>{101, 102},
            "shorter requests must finish first and count the prefill token");
    require(results[1].id == 11 && results[1].output_tokens == std::vector<int>{201, 202, 128009},
            "EOS must stop only its own request");
    require(results[1].finish_reason == "eos" && results[0].finish_reason == "length", "wrong stop reason");
    require(results[2].id == 12 && results[2].output_tokens == std::vector<int>{301}, "one-token limit failed");
    require(executor.active_at_admission.at(12) == 0, "fixed batching admitted the next group too early");
    require(executor.active.empty(), "finished requests leaked resources");
}

void invalid_requests()
{
    const std::vector<Request> invalid = {
        {-1, {1}, 1}, {0, {}, 1}, {0, {-1}, 1}, {0, {vocabulary_size}, 1},
        {0, {1}, 0}, {0, {1}, max_sequence_tokens},
        {0, std::vector<int>(max_prompt_tokens + 1, 1), 1}, {0, {1}, 1, -1},
    };
    for (const auto& request : invalid) {
        bool rejected = false;
        try {
            validate_request(request);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        require(rejected, "invalid request accepted");
    }
}

void failure_cleanup()
{
    FakeExecutor executor;
    executor.scripts = {{1, {11, 12}}, {2, {21, 22}}};
    executor.fail_decode = true;
    BoundedQueue<Request> requests(1);
    std::jthread producer([&] {
        for (int id = 1; id <= max_requests; ++id)
            if (!requests.push({id, {4}, 2}))
                break;
        requests.close();
    });
    bool failed = false;
    try {
        run_fixed_batches(executor, requests, 2, [](const Result&) {});
    } catch (const std::runtime_error&) {
        failed = true;
    }
    producer.join();
    require(failed && executor.active.empty(), "decode error must propagate and release requests");
}

std::vector<Result> run(FakeExecutor& executor, const std::vector<Request>& input, const SchedulerOptions& options)
{
    BoundedQueue<Request> requests(input.size());
    for (const auto& request : input)
        require(requests.push(request), "queue rejected a request");
    requests.close();
    std::vector<Result> results;
    run_scheduler(executor, requests, options, [&](const Result& result) {
        results.push_back(result);
    });
    return results;
}

// Request 1 needs four decode steps, requests 2 and 3 one each.
std::vector<Request> uneven_workload(FakeExecutor& executor)
{
    executor.scripts = {{1, {11, 12, 13, 14, 15}}, {2, {21, 22}}, {3, {31, 32}}};
    return {{1, {7}, 5}, {2, {7}, 2}, {3, {7}, 2}};
}

void continuous_refills_freed_slots()
{
    FakeExecutor executor;
    auto input = uneven_workload(executor);
    SchedulerOptions options;
    options.policy = Policy::continuous;
    options.max_active = 2;
    auto results = run(executor, input, options);
    require(results.size() == 3, "every request must complete");
    require(results[0].id == 2 && results[1].id == 3 && results[2].id == 1, "short requests must finish first");
    require(executor.active_at_admission.at(3) == 1, "continuous batching must admit into a freed slot");
    require(executor.max_active_seen == 2, "continuous batching exceeded its slot limit");
    require(executor.decode_sizes == std::vector<std::size_t>({2, 2, 1, 1}), "wrong continuous decode batches");
    require(results[2].output_tokens == std::vector<int>({11, 12, 13, 14, 15}), "long request tokens changed");
    require(executor.active.empty(), "finished requests leaked resources");
}

void fixed_waits_for_whole_group()
{
    FakeExecutor executor;
    auto input = uneven_workload(executor);
    SchedulerOptions options;
    options.max_active = 2;
    auto results = run(executor, input, options);
    require(results.size() == 3, "every request must complete");
    require(executor.active_at_admission.at(3) == 0, "fixed batching admitted into a running group");
    require(executor.decode_sizes == std::vector<std::size_t>({2, 1, 1, 1, 1}), "wrong fixed decode batches");
}

void decode_steps_compare()
{
    // Each decode step costs one pass over the weights. For these lengths and
    // 4 slots, fixed batching needs 7 + 7 = 14 steps and continuous batching 8
    // for the same 26 output tokens.
    std::vector<Request> input;
    std::map<RequestId, std::vector<int>> scripts;
    const int lengths[] = {8, 2, 2, 2, 8, 2, 2};
    for (int id = 0; id < 7; ++id) {
        input.push_back({id, {5}, lengths[id]});
        scripts[id] = std::vector<int>(lengths[id], 1000 + id);
    }
    std::size_t steps[2] = {};
    for (auto policy : {Policy::fixed, Policy::continuous}) {
        FakeExecutor executor;
        executor.scripts = scripts;
        SchedulerOptions options;
        options.policy = policy;
        options.max_active = 4;
        auto results = run(executor, input, options);
        require(results.size() == input.size(), "every request must complete");
        steps[policy == Policy::continuous] = executor.decode_sizes.size();
    }
    require(steps[0] == 14 && steps[1] == 8, "unexpected decode step counts");
}

void ignore_eos_runs_to_length()
{
    FakeExecutor executor;
    executor.scripts = {{4, {128009, 128001, 5}}};
    SchedulerOptions options;
    options.policy = Policy::continuous;
    options.ignore_eos = true;
    auto results = run(executor, {{4, {7}, 3}}, options);
    require(results.size() == 1 && results[0].output_tokens == std::vector<int>({128009, 128001, 5}) &&
                results[0].finish_reason == "length",
            "ignore_eos must stop only at the length limit");
}

void continuous_failure_cleanup()
{
    FakeExecutor executor;
    auto input = uneven_workload(executor);
    executor.fail_decode = true;
    SchedulerOptions options;
    options.policy = Policy::continuous;
    bool failed = false;
    try {
        run(executor, input, options);
    } catch (const std::runtime_error&) {
        failed = true;
    }
    require(failed && executor.active.empty(), "decode error must propagate and release requests");
}

void result_callback_failure_cleanup()
{
    struct CallbackFailure {};

    for (auto policy : {Policy::fixed, Policy::continuous}) {
        FakeExecutor executor;
        executor.scripts = {{1, {11, 12}}, {2, {21, 22, 23}}};
        BoundedQueue<Request> requests(2);
        require(requests.push({1, {7}, 2}), "queue rejected the first request");
        require(requests.push({2, {7}, 3}), "queue rejected the second request");
        SchedulerOptions options;
        options.policy = policy;
        options.max_active = 2;

        bool failed = false;
        try {
            run_scheduler(executor, requests, options, [&](const Result& result) {
                require(result.id == 1, "the shorter request must complete first");
                require(executor.active.size() == 1 && executor.active.contains(2),
                        "the completed request must be released before reporting its result");
                throw CallbackFailure{};
            });
        } catch (const CallbackFailure&) {
            failed = true;
        }
        require(failed, "the scheduler must propagate a result callback failure");
        require(executor.active.empty(), "callback failure must release the remaining request");
        require(requests.drained(), "callback failure must close the input queue");
    }
}

void streamed_tokens_match_results()
{
    for (auto policy : {Policy::fixed, Policy::continuous}) {
        FakeExecutor executor;
        executor.scripts = {{1, {11, 12}}, {2, {21, 128009}}, {3, {128001}}, {4, {41, 42}}};
        const std::vector<Request> input = {{1, {7}, 2}, {2, {7}, 5}, {3, {7}, 5}, {4, {7}, 2}};
        BoundedQueue<Request> requests(input.size());
        for (const auto& request : input)
            require(requests.push(request), "queue rejected a request");
        requests.close();
        SchedulerOptions options;
        options.policy = policy;
        options.max_active = 2;
        options.batched_prefill = true;
        std::map<RequestId, std::vector<int>> streamed;
        std::map<RequestId, Result> completed;
        std::map<RequestId, int> admissions;
        bool received_partial = false;
        run_scheduler(executor, requests, options, [&](const Result& result) {
            require(streamed.at(result.id) == result.output_tokens, "all tokens must arrive before completion");
            require(!completed.contains(result.id), "request completed more than once");
            completed[result.id] = result;
        }, [&](RequestId id, int token) {
            require(admissions.at(id) == 1, "admission must precede tokens exactly once");
            require(!completed.contains(id), "token arrived after completion");
            streamed[id].push_back(token);
            if (id == 1 && streamed[id].size() == 1)
                received_partial = true;
        }, [&](RequestId id) {
            require(!executor.active_at_admission.contains(id), "admission must precede prefill");
            require(++admissions[id] == 1, "request admitted more than once");
        });
        require(received_partial, "a request must stream before reaching its token limit");
        require(streamed == executor.scripts && completed.size() == input.size(),
                "stream must include prefill, decode, and EOS tokens in order");
        require(completed.at(1).finish_reason == "length" && completed.at(2).finish_reason == "eos" &&
                    completed.at(3).finish_reason == "eos", "streaming changed stop conditions");
        FakeExecutor baseline;
        baseline.scripts = executor.scripts;
        for (const auto& result : run(baseline, input, options))
            require(result.output_tokens == completed.at(result.id).output_tokens &&
                        result.finish_reason == completed.at(result.id).finish_reason,
                    "streaming changed completed outputs");
    }
}

void token_callback_failure_cleanup()
{
    struct CallbackFailure {};
    for (auto policy : {Policy::fixed, Policy::continuous}) {
        for (int failed_token : {11, 12}) {
            FakeExecutor executor;
            executor.scripts = {{1, {11, 12, 13}}, {2, {21, 22, 23}}};
            BoundedQueue<Request> requests(2);
            requests.push({1, {7}, 3});
            requests.push({2, {7}, 3});
            SchedulerOptions options;
            options.policy = policy;
            options.max_active = 2;
            options.batched_prefill = true;
            bool failed = false;
            try {
                run_scheduler(executor, requests, options, [](const Result&) {
                    require(false, "a failed token callback must stop before completion");
                }, [&](RequestId, int token) {
                    if (token == failed_token)
                        throw CallbackFailure{};
                });
            } catch (const CallbackFailure&) {
                failed = true;
            }
            require(failed && requests.drained(), "token callback failure must propagate and close input");
            require(executor.active.empty() && executor.release_calls == std::map<RequestId, std::size_t>{{1, 1}, {2, 1}},
                    "token callback failure must release every admitted request exactly once");
        }
    }
}

void admission_callback_failure_cleanup()
{
    struct CallbackFailure {};
    for (auto policy : {Policy::fixed, Policy::continuous}) {
        FakeExecutor executor;
        executor.scripts = {{1, {11, 12}}, {2, {21, 22}}};
        BoundedQueue<Request> requests(2);
        requests.push({1, {7}, 2});
        requests.push({2, {7}, 2});
        SchedulerOptions options;
        options.policy = policy;
        options.max_active = 2;
        bool failed = false;
        try {
            run_scheduler(executor, requests, options, [](const Result&) {}, {}, [&](RequestId id) {
                if (id == 2)
                    throw CallbackFailure{};
            });
        } catch (const CallbackFailure&) {
            failed = true;
        }
        require(failed && requests.drained(), "admission callback failure must propagate and close input");
        require(!executor.active_at_admission.contains(2), "failed admission must not start prefill");
        require(executor.active.empty() && executor.release_calls == std::map<RequestId, std::size_t>{{1, 1}},
                "admission callback failure must release the already active request");
    }
}

void continuous_waits_for_late_requests()
{
    // Request 9 arrives after the scheduler has emptied the queue once.
    FakeExecutor executor;
    executor.scripts = {{8, {81, 82}}, {9, {91, 92}}};
    BoundedQueue<Request> requests(2);
    std::jthread producer([&] {
        requests.push({8, {7}, 2});
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        requests.push({9, {7}, 2, 20});
        requests.close();
    });
    SchedulerOptions options;
    options.policy = Policy::continuous;
    std::vector<Result> results;
    run_scheduler(executor, requests, options, [&](const Result& result) {
        results.push_back(result);
    });
    require(results.size() == 2 && results[1].id == 9, "a late request must still be served");
    require(results[1].arrival_at_ms == 20 && results[1].queue_ms > -5,
            "latency must be measured from the request's arrival");
}

void fixed_timeout_starts_partial_group()
{
    // Without a timeout the group would wait 50 ms for request 2 and admit both.
    FakeExecutor executor;
    executor.scripts = {{1, {11}}, {2, {21}}};
    BoundedQueue<Request> requests(2);
    requests.push({1, {7}, 1});
    SchedulerOptions options;
    options.max_active = 2;
    options.batch_timeout_ms = 0;
    std::vector<Result> results;
    std::jthread producer([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        requests.push({2, {7}, 1});
        requests.close();
    });
    run_scheduler(executor, requests, options, [&](const Result& result) {
        results.push_back(result);
    });
    require(results.size() == 2 && results[0].id == 1 && results[0].finished_at_ms < 40,
            "a zero timeout must start the group without waiting");
}

void batched_prefill_packs_prompts()
{
    // 200 + 200 tokens fit the 512-token budget; the third prompt starts a new call.
    FakeExecutor executor;
    executor.scripts = {{1, {11, 12}}, {2, {21, 22}}, {3, {31, 32}}, {4, {41}}};
    std::vector<Request> input = {{1, std::vector<int>(200, 5), 2}, {2, std::vector<int>(200, 5), 2},
                                  {3, std::vector<int>(200, 5), 2}, {4, {5}, 1}};
    for (auto policy : {Policy::fixed, Policy::continuous}) {
        executor.prefill_batches.clear();
        executor.active_at_admission.clear();
        SchedulerOptions options;
        options.policy = policy;
        options.batched_prefill = true;
        auto results = run(executor, input, options);
        require(results.size() == 4 && executor.active.empty(), "batched prefill lost a request");
        require(executor.prefill_batches == std::vector<std::size_t>({2, 2}),
                "prompts must be packed up to 512 tokens per call");
        require(results[0].id == 4 && results[0].output_tokens == std::vector<int>({41}),
                "a one-token request must finish at its batched prefill");
    }
}

void queue_operations()
{
    BoundedQueue<int> queue(2);
    require(!queue.try_pop(), "try_pop on an empty queue must return nothing");
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(5);
    require(!queue.pop_until(deadline), "pop_until must time out on an empty queue");
    require(queue.push(1) && queue.push(2), "push failed");
    require(queue.try_pop() == 1, "try_pop must return the oldest value");
    queue.close();
    require(!queue.drained(), "a closed queue that still holds values is not drained");
    require(queue.pop() == 2 && queue.drained() && !queue.push(3), "close must drain and reject pushes");
}

int main()
{
    try {
        batching();
        invalid_requests();
        failure_cleanup();
        continuous_refills_freed_slots();
        fixed_waits_for_whole_group();
        decode_steps_compare();
        ignore_eos_runs_to_length();
        continuous_failure_cleanup();
        result_callback_failure_cleanup();
        streamed_tokens_match_results();
        token_callback_failure_cleanup();
        admission_callback_failure_cleanup();
        continuous_waits_for_late_requests();
        fixed_timeout_starts_partial_group();
        queue_operations();
        batched_prefill_packs_prompts();
        std::cout << "runtime tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
