#pragma once

#include "executor.h"
#include <filesystem>
#include <memory>
#include <string>

namespace inference {

struct EngineOptions
{
    // False selects tokens on the GPU and leaves TokenOutput::logits empty.
    bool return_logits = true;
    // Replay decode steps from captured CUDA graphs. Applies only when
    // return_logits is false.
    bool cuda_graphs = false;
};

class Engine final : public Executor
{
public:
    explicit Engine(const std::filesystem::path& model_dir, EngineOptions options = {});
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;
    TokenOutput prefill(RequestId id, const std::vector<int>& prompt) override;
    std::vector<TokenOutput> decode_step(const std::vector<RequestId>& ids,
                                         const std::vector<int>& last_tokens) override;
    void release(RequestId id) override;
    const std::vector<int>& eos_tokens() const override;
    const std::string& device_name() const;
    void set_return_logits(bool enabled);
    void set_cuda_graphs(bool enabled);

private:
    struct State;
    std::unique_ptr<State> state;
};

}
