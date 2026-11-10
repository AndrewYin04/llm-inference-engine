#pragma once

#include "executor.h"
#include <filesystem>
#include <memory>
#include <string>

namespace inference {

class Engine final : public Executor
{
public:
    explicit Engine(const std::filesystem::path& model_dir);
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;
    TokenOutput prefill(RequestId id, const std::vector<int>& prompt) override;
    std::vector<TokenOutput> decode_step(const std::vector<RequestId>& ids,
                                         const std::vector<int>& last_tokens) override;
    void release(RequestId id) override;
    const std::vector<int>& eos_tokens() const override;
    const std::string& device_name() const;

private:
    struct State;
    std::unique_ptr<State> state;
};

}
