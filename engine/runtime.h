#pragma once

#include "executor.h"
#include "bounded_queue.h"
#include <chrono>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace inference {

using Clock = std::chrono::steady_clock;

struct Request
{
    RequestId id;
    std::vector<int> prompt_tokens;
    int max_new_tokens;
    // Offset from the run start at which the client submits the request.
    double arrival_ms = 0;
};

// Times are milliseconds. *_at_ms fields are offsets from the run start;
// queue/ttft/total are measured from the request's arrival.
struct Result
{
    RequestId id;
    std::vector<int> output_tokens;
    std::string finish_reason;
    double queue_ms = 0;
    double prefill_ms = 0;
    double decode_ms = 0;
    double ttft_ms = 0;
    double total_ms = 0;
    double arrival_at_ms = 0;
    double admitted_at_ms = 0;
    double finished_at_ms = 0;
};

enum class Policy
{
    // Admit a group, then admit nothing until every member finishes.
    fixed,
    // Refill a slot as soon as its request finishes.
    continuous,
};

struct SchedulerOptions
{
    Policy policy = Policy::fixed;
    // Fixed: group size. Continuous: maximum simultaneously active requests.
    int max_active = max_requests;
    // Fixed only: after the first request of a group, wait at most this long for
    // the rest. Unset waits until the group is full or the input ends.
    std::optional<double> batch_timeout_ms;
    // Stop only at max_new_tokens, so both policies generate the same counts.
    bool ignore_eos = false;
    // Prefill admitted requests together (Executor::prefill_batch) instead of
    // one call per request.
    bool batched_prefill = false;
    // Epoch for Request::arrival_ms. Defaults to the scheduler's start.
    std::optional<Clock::time_point> start;
};

struct SchedulerStats
{
    std::size_t requests = 0;
    std::size_t output_tokens = 0;
    std::size_t prefill_calls = 0;  // executor calls; a batched call counts once
    std::size_t decode_steps = 0;
    // Sum of decode batch sizes; decode_rows / decode_steps is the mean batch.
    std::size_t decode_rows = 0;
    double prefill_ms = 0;
    double decode_ms = 0;
    double elapsed_ms = 0;
};

const char* policy_name(Policy policy);
void validate_request(const Request& request);
SchedulerStats run_scheduler(Executor& executor, BoundedQueue<Request>& requests, const SchedulerOptions& options,
                             const std::function<void(const Result&)>& on_result,
                             const std::function<void(RequestId, int)>& on_token = {},
                             const std::function<void(RequestId)>& on_admit = {});
void run_fixed_batches(Executor& executor, BoundedQueue<Request>& requests, int batch_size,
                       const std::function<void(const Result&)>& on_result);

}
