#include "runtime.h"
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
    bool fail_decode = false;

    TokenOutput prefill(RequestId id, const std::vector<int>&) override
    {
        active_at_admission[id] = active.size();
        require(!active.contains(id), "request admitted twice");
        active[id] = 0;
        return {scripts.at(id).at(0), {}};
    }

    std::vector<TokenOutput> decode_step(const std::vector<RequestId>& ids,
                                       const std::vector<int>& last_tokens) override
    {
        if (fail_decode)
            throw std::runtime_error("decode failed");
        require(ids.size() == last_tokens.size(), "decode input sizes differ");
        std::vector<TokenOutput> outputs;
        for (std::size_t i = 0; i < ids.size(); ++i) {
            auto& position = active.at(ids[i]);
            require(last_tokens[i] == scripts.at(ids[i]).at(position), "wrong previous token");
            outputs.push_back({scripts.at(ids[i]).at(++position), {}});
        }
        return outputs;
    }

    void release(RequestId id) override
    {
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
        {0, std::vector<int>(max_prompt_tokens + 1, 1), 1},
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

int main()
{
    try {
        batching();
        invalid_requests();
        failure_cleanup();
        std::cout << "runtime tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
