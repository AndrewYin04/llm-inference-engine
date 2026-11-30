#pragma once

#include "executor.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstddef>

namespace inference::kernels {

inline constexpr int layers = 16;
inline constexpr int hidden = 2048;
inline constexpr int intermediate = 8192;
inline constexpr int query_heads = 32;
inline constexpr int kv_heads = 8;
inline constexpr int head_dim = 64;
inline constexpr int kv_width = kv_heads * head_dim;
inline constexpr int qkv_width = hidden + 2 * kv_width;     // one row of [query | key | value]
inline constexpr int gate_up_width = 2 * intermediate;      // one row of [gate | up]
inline constexpr std::size_t kv_elements = static_cast<std::size_t>(max_sequence_tokens) * kv_width;
inline constexpr std::size_t cache_elements = max_requests * layers * 2 * kv_elements;

// `stride` arguments are the distance in elements between consecutive rows, so
// the same kernels read separate buffers or column ranges of a fused one.

// Original kernels (the "naive" baseline in benchmarks).
void embedding(const int* tokens, const __nv_bfloat16* weight, __nv_bfloat16* output, int rows, cudaStream_t stream = 0);
void rms_norm(const __nv_bfloat16* input, const __nv_bfloat16* weight, __nv_bfloat16* output, int rows, int width,
              float epsilon, cudaStream_t stream = 0);
// Llama 3 RoPE; factor is config.json rope_scaling.factor.
void rope(__nv_bfloat16* input, int stride, const int* positions, int rows, int heads, float factor,
          cudaStream_t stream = 0);
void residual(__nv_bfloat16* hidden_state, const __nv_bfloat16* addend, int rows, cudaStream_t stream = 0);
void silu_product(__nv_bfloat16* gate, const __nv_bfloat16* up, int stride, int rows, cudaStream_t stream = 0);
void store_kv(const __nv_bfloat16* key, const __nv_bfloat16* value, int stride, __nv_bfloat16* cache,
              const int* slots, const int* positions, int rows, int layer, cudaStream_t stream = 0);
void attention(const __nv_bfloat16* query, int stride, const __nv_bfloat16* cache, const int* slots,
               const int* positions, __nv_bfloat16* output, int rows, int layer, cudaStream_t stream = 0);
// Writes each row's first maximum index, or -1 if the row has a NaN or infinity.
void argmax(const __nv_bfloat16* logits, int* tokens, int rows, int width, cudaStream_t stream = 0);

// Optimized kernels. Each computes the same BF16-rounded result as its
// original up to floating-point summation order.

// RMSNorm over rows of width `hidden`, 8 values per thread with 16-byte access.
void rms_norm_fast(const __nv_bfloat16* input, const __nv_bfloat16* weight, __nv_bfloat16* output, int rows,
                   float epsilon, cudaStream_t stream = 0);
// hidden_state += addend, then output = RMSNorm(hidden_state): residual and norm in one pass.
void add_rms_norm(__nv_bfloat16* hidden_state, const __nv_bfloat16* addend, const __nv_bfloat16* weight,
                  __nv_bfloat16* output, int rows, float epsilon, cudaStream_t stream = 0);
// RoPE on the query and key heads of a fused [query | key | value] buffer in one launch.
void rope_qk(__nv_bfloat16* qkv, int stride, const int* positions, int rows, float factor, cudaStream_t stream = 0);
// Experimental single-launch RoPE + KV append; preserves rotated Q/K in qkv.
// Accepts fused [query | key | value] rows, with unique (slot, position) pairs.
void rope_store_kv(__nv_bfloat16* qkv, int stride, __nv_bfloat16* cache, const int* slots, const int* positions,
                   int rows, int layer, float factor, cudaStream_t stream = 0);
// gate = silu(gate) * up on a fused [gate | up] buffer.
void silu_product_fast(__nv_bfloat16* gate_up, int stride, int rows, cudaStream_t stream = 0);
void store_kv_fast(const __nv_bfloat16* key, const __nv_bfloat16* value, int stride, __nv_bfloat16* cache,
                   const int* slots, const int* positions, int rows, int layer, cudaStream_t stream = 0);
// Grouped-query attention: one block per (row, key/value head); max_length
// bounds positions[row] + 1 and sizes shared memory.
void attention_fast(const __nv_bfloat16* query, int stride, const __nv_bfloat16* cache, const int* slots,
                    const int* positions, __nv_bfloat16* output, int rows, int layer, int max_length,
                    cudaStream_t stream = 0);
// output[rows, n] (row stride ldc) = input[rows, k] (row stride lda) * weight[n, k]^T
// for 1..16 rows: a weight-streaming kernel for decode-sized batches.
void skinny_gemm(const __nv_bfloat16* input, int lda, const __nv_bfloat16* weight, __nv_bfloat16* output, int ldc,
                 int rows, int k, int n, cudaStream_t stream = 0);
// destination[i] = source[rows[i]] for rows of `width` elements.
void gather_rows(const __nv_bfloat16* source, const int* rows, __nv_bfloat16* destination, int count, int width,
                 cudaStream_t stream = 0);
// Fused logits projection and greedy selection for 1..16 rows; tokens[r] is -1
// for a nonfinite row. block_values/block_tokens need blocks * max_requests entries.
int logits_argmax_blocks();
void logits_argmax(const __nv_bfloat16* activations, const __nv_bfloat16* embedding, int rows, int vocabulary,
                   float* block_values, int* block_tokens, int blocks, int* tokens, cudaStream_t stream = 0);

}
