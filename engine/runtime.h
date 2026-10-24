#pragma once

#include "executor.h"
#include "bounded_queue.h"
#include <functional>
#include <string>
#include <vector>

namespace inference {

struct Request
{
    RequestId id;
    std::vector<int> prompt_tokens;
    int max_new_tokens;
};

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
};

void validate_request(const Request& request);
void run_fixed_batches(Executor& executor, BoundedQueue<Request>& requests, int batch_size,
                       const std::function<void(const Result&)>& on_result);

}
