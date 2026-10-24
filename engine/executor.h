#pragma once

#include <cstdint>
#include <vector>

namespace inference {

using RequestId = std::int64_t;
inline constexpr int max_requests = 16;
inline constexpr int max_prompt_tokens = 512;
inline constexpr int max_sequence_tokens = 2048;
inline constexpr int vocabulary_size = 128256;

struct TokenOutput
{
    int token;
    std::vector<float> logits;
};

class Executor
{
public:
    virtual ~Executor() = default;
    virtual TokenOutput prefill(RequestId id, const std::vector<int>& prompt) = 0;
    virtual std::vector<TokenOutput> decode_step(const std::vector<RequestId>& ids,
                                                 const std::vector<int>& last_tokens) = 0;
    virtual void release(RequestId id) = 0;
    virtual const std::vector<int>& eos_tokens() const = 0;
};

}
