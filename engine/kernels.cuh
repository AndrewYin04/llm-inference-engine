#pragma once

#include "executor.h"
#include <cuda_bf16.h>
#include <cstddef>

namespace inference::kernels {

inline constexpr int layers = 16;
inline constexpr int hidden = 2048;
inline constexpr int intermediate = 8192;
inline constexpr int query_heads = 32;
inline constexpr int kv_heads = 8;
inline constexpr int head_dim = 64;
inline constexpr int kv_width = kv_heads * head_dim;
inline constexpr std::size_t kv_elements = static_cast<std::size_t>(max_sequence_tokens) * kv_width;
inline constexpr std::size_t cache_elements = max_requests * layers * 2 * kv_elements;

void embedding(const int* tokens, const __nv_bfloat16* weight, __nv_bfloat16* output, int rows);
void rms_norm(const __nv_bfloat16* input, const __nv_bfloat16* weight, __nv_bfloat16* output, int rows, int width,
              float epsilon);
void rope(__nv_bfloat16* input, const int* positions, int rows, int heads);
void residual(__nv_bfloat16* hidden_state, const __nv_bfloat16* addend, int rows);
void silu_product(__nv_bfloat16* gate, const __nv_bfloat16* up, int rows);
void store_kv(const __nv_bfloat16* key, const __nv_bfloat16* value, __nv_bfloat16* cache, const int* slots,
              const int* positions, int rows, int layer);
void attention(const __nv_bfloat16* query, const __nv_bfloat16* cache, const int* slots, const int* positions,
               __nv_bfloat16* output, int rows, int layer);

}
