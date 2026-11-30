#pragma once

#include "executor.h"
#include <cstddef>
#include <filesystem>
#include <map>
#include <memory>
#include <string>

namespace inference {

// Every optimization can be switched at runtime, so benchmarks compare the
// original kernels with the optimized ones inside one process. The defaults are
// the original engine.
enum class AttentionKernel
{
    naive,  // one block per (row, query head), serial over tokens
    fast,   // one block per (row, key/value head), parallel over tokens
};
enum class GemmMode
{
    separate,  // 7 cublasGemmEx calls per layer
    fused,     // 4 cublasGemmEx calls: [q|k|v] and [gate|up] concatenated
    lt,        // the fused shapes through cuBLASLt with per-shape algorithm tuning
    custom,    // the fused shapes through a weight-streaming kernel for <= 16 rows, cuBLASLt above
};
enum class OutputMode
{
    cpu,    // copy all logits to the CPU and select there; returns logits
    gpu,    // logits GEMM, then an argmax kernel; copies one token per row
    fused,  // one kernel computes logits and the argmax without storing logits
};

struct EngineOptions
{
    AttentionKernel attention = AttentionKernel::naive;
    // Residual + RMSNorm in one kernel, RoPE on queries and keys in one launch,
    // and 16-byte loads in the norm and activation kernels.
    bool fused_norm = false;
    GemmMode gemm = GemmMode::separate;
    OutputMode output = OutputMode::cpu;
    // Replay decode steps from captured CUDA graphs. Needs output != cpu.
    bool cuda_graphs = false;
    // Record CUDA events around every operation. Disables graph replay.
    bool op_timing = false;
    // Experimental; not enabled by the optimized preset until GPU evaluation.
    bool fused_rope_cache = false;
};

const char* to_string(AttentionKernel value);
const char* to_string(GemmMode value);
const char* to_string(OutputMode value);

// Every optimization, with the projection and output kernels that measured
// fastest on the current device's generation. GPUs before compute capability
// 8.0 have no BF16 tensor cores, so cuBLAS runs batched BF16 projections far
// below memory bandwidth there and the weight-streaming GEMM wins (GTX 1650
// Ti); from 8.0 on, cuBLASLt wins (GH200). The fused logits/argmax kernel lost
// to GEMM plus a separate argmax on both, so neither preset uses it.
EngineOptions optimized_options();

struct PhaseTimes
{
    double gpu_ms = 0;  // event time from the first to the last GPU operation of each call
    std::size_t calls = 0;
    std::size_t rows = 0;
    std::map<std::string, double> op_ms;  // filled only with op_timing
};

struct EngineTimes
{
    PhaseTimes prefill;
    PhaseTimes decode;
};

class Engine final : public Executor
{
public:
    explicit Engine(const std::filesystem::path& model_dir, EngineOptions options = {});
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;
    TokenOutput prefill(RequestId id, const std::vector<int>& prompt) override;
    // Several prompts in one forward pass, at most 512 tokens in total.
    std::vector<TokenOutput> prefill_batch(const std::vector<RequestId>& ids,
                                           const std::vector<std::vector<int>>& prompts) override;
    std::vector<TokenOutput> decode_step(const std::vector<RequestId>& ids,
                                         const std::vector<int>& last_tokens) override;
    void release(RequestId id) override;
    const std::vector<int>& eos_tokens() const override;
    const std::string& device_name() const;
    void set_options(const EngineOptions& options);
    const EngineOptions& options() const;
    const EngineTimes& times() const;
    void reset_times();

private:
    struct State;
    std::unique_ptr<State> state;
};

}
