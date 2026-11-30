// Adapted from tiny-vllm (Apache-2.0); changed for shared prefill/decode and BF16 reference checks.
// Each operation keeps its original ("naive") kernel next to the optimized one so
// that benchmarks can compare them inside one engine.
#include "kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace inference::kernels {
namespace {

using Bf16 = __nv_bfloat16;

void check_launch()
{
    auto error = cudaGetLastError();
    if (error != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(error));
}

__device__ __forceinline__ float round_bf16(float value)
{
    return __bfloat162float(__float2bfloat16(value));
}

// Eight BF16 values from one 16-byte load.
__device__ __forceinline__ void unpack8(const Bf16* source, float* out)
{
    uint4 bits = *reinterpret_cast<const uint4*>(source);
    const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(&bits);
    for (int i = 0; i < 4; ++i) {
        float2 pair = __bfloat1622float2(pairs[i]);
        out[2 * i] = pair.x;
        out[2 * i + 1] = pair.y;
    }
}

__device__ __forceinline__ void pack8(Bf16* destination, const float* values)
{
    uint4 bits;
    auto* pairs = reinterpret_cast<__nv_bfloat162*>(&bits);
    for (int i = 0; i < 4; ++i)
        pairs[i] = __floats2bfloat162_rn(values[2 * i], values[2 * i + 1]);
    *reinterpret_cast<uint4*>(destination) = bits;
}

__device__ __forceinline__ float warp_sum(float value)
{
    for (int distance = 16; distance > 0; distance /= 2)
        value += __shfl_xor_sync(0xffffffff, value, distance);
    return value;
}

__device__ __forceinline__ float warp_max(float value)
{
    for (int distance = 16; distance > 0; distance /= 2)
        value = fmaxf(value, __shfl_xor_sync(0xffffffff, value, distance));
    return value;
}

// Llama 3 frequency for one rotary pair; shared by both RoPE kernels.
__device__ __forceinline__ float rope_frequency(int pair, float factor)
{
    float frequency = powf(500000.0f, -2.0f * pair / head_dim);
    float wavelength = 6.283185307179586f / frequency;
    if (wavelength > 8192.0f) {
        frequency /= factor;
    } else if (wavelength >= 2048.0f) {
        float smooth = (8192.0f / wavelength - 1.0f) / 3.0f;
        frequency = (1.0f - smooth) * frequency / factor + smooth * frequency;
    }
    return frequency;
}

// Rotates one pair with Hugging Face's BF16 rounding of each product.
__device__ __forceinline__ void rotate_pair(Bf16* head, int pair, int position, float factor,
                                            Bf16* cached_head = nullptr)
{
    float angle = position * rope_frequency(pair, factor);
    float cosine = round_bf16(cosf(angle));
    float sine = round_bf16(sinf(angle));
    float a = __bfloat162float(head[pair]);
    float b = __bfloat162float(head[pair + head_dim / 2]);
    Bf16 first = __float2bfloat16(round_bf16(a * cosine) - round_bf16(b * sine));
    Bf16 second = __float2bfloat16(round_bf16(b * cosine) + round_bf16(a * sine));
    head[pair] = first;
    head[pair + head_dim / 2] = second;
    if (cached_head) {
        cached_head[pair] = first;
        cached_head[pair + head_dim / 2] = second;
    }
}

__device__ __forceinline__ std::size_t cache_base(int slot, int layer)
{
    return (static_cast<std::size_t>(slot) * layers + layer) * 2 * kv_elements;
}

// ---------------------------------------------------------------- naive kernels

__global__ void embedding_kernel(const int* tokens, const Bf16* weight, Bf16* output)
{
    int row = blockIdx.x;
    for (int col = threadIdx.x; col < hidden; col += blockDim.x)
        output[row * hidden + col] = weight[static_cast<std::size_t>(tokens[row]) * hidden + col];
}

__global__ void rms_kernel(const Bf16* input, const Bf16* weight, Bf16* output, int width, float epsilon)
{
    __shared__ float sums[256];
    int row = blockIdx.x;
    float sum = 0.0f;

    for (int col = threadIdx.x; col < width; col += blockDim.x) {
        float value = __bfloat162float(input[row * width + col]);
        sum += value * value;
    }

    sums[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride)
            sums[threadIdx.x] += sums[threadIdx.x + stride];
        __syncthreads();
    }

    float scale = rsqrtf(sums[0] / width + epsilon);
    for (int col = threadIdx.x; col < width; col += blockDim.x) {
        auto normalized = __float2bfloat16(__bfloat162float(input[row * width + col]) * scale);
        output[row * width + col] = __float2bfloat16(__bfloat162float(normalized) * __bfloat162float(weight[col]));
    }
}

__global__ void rope_kernel(Bf16* input, int stride, const int* positions, int heads, float factor)
{
    int row = blockIdx.x;
    int head = blockIdx.y;
    rotate_pair(input + static_cast<std::size_t>(row) * stride + head * head_dim, threadIdx.x, positions[row], factor);
}

__global__ void residual_kernel(Bf16* hidden_state, const Bf16* addend, int count)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        hidden_state[i] = __float2bfloat16(__bfloat162float(hidden_state[i]) + __bfloat162float(addend[i]));
}

__global__ void silu_kernel(Bf16* gate, const Bf16* up, int stride, int count)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        std::size_t index = static_cast<std::size_t>(i / intermediate) * stride + i % intermediate;
        float a = __bfloat162float(gate[index]);
        auto activation = __float2bfloat16(a / (1.0f + expf(-a)));
        gate[index] = __float2bfloat16(__bfloat162float(activation) * __bfloat162float(up[index]));
    }
}

__global__ void store_kernel(const Bf16* key, const Bf16* value, int stride, Bf16* cache, const int* slots,
                             const int* positions, int layer)
{
    int row = blockIdx.x;
    std::size_t offset = cache_base(slots[row], layer) + static_cast<std::size_t>(positions[row]) * kv_width;
    for (int col = threadIdx.x; col < kv_width; col += blockDim.x) {
        cache[offset + col] = key[static_cast<std::size_t>(row) * stride + col];
        cache[offset + kv_elements + col] = value[static_cast<std::size_t>(row) * stride + col];
    }
}

__device__ float attention_score(float query, const Bf16* key, float* partials)
{
    float dot = query * __bfloat162float(*key);
    for (int distance = 16; distance > 0; distance /= 2)
        dot += __shfl_down_sync(0xffffffff, dot, distance);
    if (threadIdx.x % 32 == 0)
        partials[threadIdx.x / 32] = dot;
    __syncthreads();
    float score = round_bf16(partials[0] + partials[1]);
    score = round_bf16(score / 8.0f);
    __syncthreads();
    return score;
}

// One block per (row, query head), one thread per head dimension, two serial
// passes over the context with two block barriers per token.
__global__ void attention_kernel(const Bf16* query, int stride, const Bf16* cache, const int* slots,
                                 const int* positions, Bf16* output, int layer)
{
    __shared__ float dot_products[2];
    int row = blockIdx.x;
    int head = blockIdx.y;
    int dim = threadIdx.x;
    int kv_head = head / (query_heads / kv_heads);
    float q = __bfloat162float(query[static_cast<std::size_t>(row) * stride + head * head_dim + dim]);
    std::size_t base = cache_base(slots[row], layer) + kv_head * head_dim + dim;
    float maximum = -INFINITY;
    float denominator = 0.0f;
    for (int token = 0; token <= positions[row]; ++token) {
        std::size_t offset = base + static_cast<std::size_t>(token) * kv_width;
        float score = attention_score(q, cache + offset, dot_products);
        float next_maximum = fmaxf(maximum, score);
        float correction = expf(maximum - next_maximum);
        float probability = expf(score - next_maximum);
        denominator = denominator * correction + probability;
        maximum = next_maximum;
    }
    float accumulator = 0.0f;
    for (int token = 0; token <= positions[row]; ++token) {
        std::size_t offset = base + static_cast<std::size_t>(token) * kv_width;
        float score = attention_score(q, cache + offset, dot_products);
        float probability = round_bf16(expf(score - maximum) / denominator);
        accumulator += probability * __bfloat162float(cache[offset + kv_elements]);
    }
    output[row * hidden + head * head_dim + dim] = __float2bfloat16(accumulator);
}

constexpr int argmax_threads = 1024;

__global__ void argmax_kernel(const Bf16* logits, int* tokens, int width)
{
    __shared__ float best_values[argmax_threads];
    __shared__ int best_indices[argmax_threads];
    const Bf16* row = logits + static_cast<std::size_t>(blockIdx.x) * width;
    int nonfinite = 0;
    float best = -INFINITY;
    int index = width;
    for (int col = threadIdx.x; col < width; col += blockDim.x) {
        float value = __bfloat162float(row[col]);
        if (!isfinite(value))
            nonfinite = 1;
        else if (value > best || index == width) {
            best = value;
            index = col;
        }
    }
    best_values[threadIdx.x] = best;
    best_indices[threadIdx.x] = index;
    nonfinite = __syncthreads_or(nonfinite);
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            float other = best_values[threadIdx.x + stride];
            int other_index = best_indices[threadIdx.x + stride];
            if (other > best_values[threadIdx.x] ||
                (other == best_values[threadIdx.x] && other_index < best_indices[threadIdx.x])) {
                best_values[threadIdx.x] = other;
                best_indices[threadIdx.x] = other_index;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0)
        tokens[blockIdx.x] = nonfinite ? -1 : best_indices[0];
}

// ------------------------------------------------------------- optimized kernels

constexpr int norm_threads = hidden / 8;  // each thread owns 8 contiguous values

// Shared tail of both fast norms: `values` are this thread's 8 BF16-rounded inputs.
__device__ __forceinline__ void normalize_row(const float* values, const Bf16* weight, Bf16* output, float epsilon)
{
    __shared__ float warp_sums[norm_threads / 32];
    float sum = 0.0f;
    for (int i = 0; i < 8; ++i)
        sum += values[i] * values[i];
    sum = warp_sum(sum);
    if (threadIdx.x % 32 == 0)
        warp_sums[threadIdx.x / 32] = sum;
    __syncthreads();
    float total = 0.0f;
    for (int i = 0; i < norm_threads / 32; ++i)
        total += warp_sums[i];
    float scale = rsqrtf(total / hidden + epsilon);
    float w[8], out[8];
    unpack8(weight + threadIdx.x * 8, w);
    for (int i = 0; i < 8; ++i)
        out[i] = round_bf16(values[i] * scale) * w[i];
    pack8(output + threadIdx.x * 8, out);
}

__global__ void rms_fast_kernel(const Bf16* input, const Bf16* weight, Bf16* output, float epsilon)
{
    std::size_t row = static_cast<std::size_t>(blockIdx.x) * hidden;
    float values[8];
    unpack8(input + row + threadIdx.x * 8, values);
    normalize_row(values, weight, output + row, epsilon);
}

// hidden_state += addend (rounded to BF16, as the separate residual kernel does),
// then output = RMSNorm(hidden_state) * weight. One read of each operand.
__global__ void add_rms_kernel(Bf16* hidden_state, const Bf16* addend, const Bf16* weight, Bf16* output,
                               float epsilon)
{
    std::size_t offset = static_cast<std::size_t>(blockIdx.x) * hidden + threadIdx.x * 8;
    float values[8], extra[8];
    unpack8(hidden_state + offset, values);
    unpack8(addend + offset, extra);
    for (int i = 0; i < 8; ++i)
        values[i] = round_bf16(values[i] + extra[i]);
    pack8(hidden_state + offset, values);
    normalize_row(values, weight, output + static_cast<std::size_t>(blockIdx.x) * hidden, epsilon);
}

// Query and key heads of a row in one launch: blockIdx.y < 32 is a query head.
__global__ void rope_qk_kernel(Bf16* qkv, int stride, const int* positions, float factor)
{
    int row = blockIdx.x;
    int head = blockIdx.y;
    Bf16* base = qkv + static_cast<std::size_t>(row) * stride +
                 (head < query_heads ? head * head_dim : hidden + (head - query_heads) * head_dim);
    rotate_pair(base, threadIdx.x, positions[row], factor);
}

// Same Q/K rounding and in-place output as rope_qk. KV-head blocks also
// append rotated K directly from registers and copy unrotated V to the cache.
// Distinct rows must target distinct (slot, position) pairs, as in store_kv.
__global__ void rope_store_kernel(Bf16* qkv, int stride, Bf16* cache, const int* slots,
                                  const int* positions, int layer, float factor)
{
    int row = blockIdx.x, head = blockIdx.y, pair = threadIdx.x;
    Bf16* source = qkv + static_cast<std::size_t>(row) * stride;
    if (head < query_heads) {
        rotate_pair(source + head * head_dim, pair, positions[row], factor);
    } else {
        int kv_head = head - query_heads;
        std::size_t offset = cache_base(slots[row], layer) +
                             static_cast<std::size_t>(positions[row]) * kv_width + kv_head * head_dim;
        rotate_pair(source + hidden + kv_head * head_dim, pair, positions[row], factor, cache + offset);
        const Bf16* value = source + hidden + kv_width + kv_head * head_dim;
        cache[offset + kv_elements + pair] = value[pair];
        cache[offset + kv_elements + pair + head_dim / 2] = value[pair + head_dim / 2];
    }
}

// Two values per thread with 4-byte access; gate and up share a row of the fused buffer.
__global__ void silu_fast_kernel(Bf16* gate_up, int stride, int rows)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * (intermediate / 2))
        return;
    int row = i / (intermediate / 2);
    int col = (i % (intermediate / 2)) * 2;
    auto* gate = reinterpret_cast<__nv_bfloat162*>(gate_up + static_cast<std::size_t>(row) * stride + col);
    float2 a = __bfloat1622float2(gate[0]);
    float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(
        gate_up + static_cast<std::size_t>(row) * stride + intermediate + col));
    gate[0] = __floats2bfloat162_rn(round_bf16(a.x / (1.0f + expf(-a.x))) * b.x,
                                    round_bf16(a.y / (1.0f + expf(-a.y))) * b.y);
}

// 16-byte copies: 64 threads move a row's key, 64 more its value.
__global__ void store_fast_kernel(const Bf16* key, const Bf16* value, int stride, Bf16* cache, const int* slots,
                                  const int* positions, int layer)
{
    int row = blockIdx.x;
    int part = threadIdx.x / (kv_width / 8);
    int col = (threadIdx.x % (kv_width / 8)) * 8;
    std::size_t offset = cache_base(slots[row], layer) + part * kv_elements +
                         static_cast<std::size_t>(positions[row]) * kv_width + col;
    const Bf16* source = (part ? value : key) + static_cast<std::size_t>(row) * stride + col;
    *reinterpret_cast<uint4*>(cache + offset) = *reinterpret_cast<const uint4*>(source);
}

constexpr int group = query_heads / kv_heads;  // query heads per key/value head
constexpr int attention_threads = 256;

// One block per (row, key/value head) serves its 4 query heads, so each cached
// key and value is read once instead of four times. Phase 1 scores every token
// in parallel (one token per thread), phase 2 forms the softmax with block
// reductions, phase 3 accumulates probabilities times values with coalesced
// reads. Scores and probabilities keep the naive kernel's BF16 rounding.
__global__ void attention_fast_kernel(const Bf16* query, int stride, const Bf16* cache, const int* slots,
                                      const int* positions, Bf16* output, int layer, int score_stride)
{
    extern __shared__ float scores[];  // [group][score_stride]
    __shared__ float q[group][head_dim];
    __shared__ float reduce[group][attention_threads / 32];
    __shared__ float partial[2][group][head_dim];
    const int row = blockIdx.x;
    const int kv_head = blockIdx.y;
    const int length = positions[row] + 1;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int i = threadIdx.x; i < group * head_dim; i += blockDim.x)
        q[i / head_dim][i % head_dim] = __bfloat162float(
            query[static_cast<std::size_t>(row) * stride + (kv_head * group) * head_dim + i]);
    __syncthreads();

    const Bf16* keys = cache + cache_base(slots[row], layer) + kv_head * head_dim;
    float maximum[group];
    for (int h = 0; h < group; ++h)
        maximum[h] = -INFINITY;
    for (int token = threadIdx.x; token < length; token += blockDim.x) {
        float dot[group] = {};
        const Bf16* key = keys + static_cast<std::size_t>(token) * kv_width;
        for (int chunk = 0; chunk < head_dim / 8; ++chunk) {
            float k[8];
            unpack8(key + chunk * 8, k);
            for (int j = 0; j < 8; ++j)
                for (int h = 0; h < group; ++h)
                    dot[h] += q[h][chunk * 8 + j] * k[j];
        }
        for (int h = 0; h < group; ++h) {
            float score = round_bf16(round_bf16(dot[h]) / 8.0f);
            scores[h * score_stride + token] = score;
            maximum[h] = fmaxf(maximum[h], score);
        }
    }
    for (int h = 0; h < group; ++h) {
        float value = warp_max(maximum[h]);
        if (lane == 0)
            reduce[h][warp] = value;
    }
    __syncthreads();
    for (int h = 0; h < group; ++h) {
        float value = -INFINITY;
        for (int w = 0; w < attention_threads / 32; ++w)
            value = fmaxf(value, reduce[h][w]);
        maximum[h] = value;
    }
    __syncthreads();
    float sum[group] = {};
    for (int token = threadIdx.x; token < length; token += blockDim.x)
        for (int h = 0; h < group; ++h) {
            float e = expf(scores[h * score_stride + token] - maximum[h]);
            scores[h * score_stride + token] = e;
            sum[h] += e;
        }
    for (int h = 0; h < group; ++h) {
        float value = warp_sum(sum[h]);
        if (lane == 0)
            reduce[h][warp] = value;
    }
    __syncthreads();
    for (int h = 0; h < group; ++h) {
        float denominator = 0.0f;
        for (int w = 0; w < attention_threads / 32; ++w)
            denominator += reduce[h][w];
        for (int token = threadIdx.x; token < length; token += blockDim.x)
            scores[h * score_stride + token] = round_bf16(scores[h * score_stride + token] / denominator);
    }
    __syncthreads();

    // Thread (stream, head, dim pair): stream 0 takes even tokens, stream 1 odd.
    const int stream = threadIdx.x / 128;
    const int head = (threadIdx.x % 128) / 32;
    const int dim = lane * 2;
    const Bf16* values = keys + kv_elements + dim;
    float a = 0.0f, b = 0.0f;
    for (int token = stream; token < length; token += 2) {
        float p = scores[head * score_stride + token];
        float2 v = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162*>(values + static_cast<std::size_t>(token) * kv_width));
        a += p * v.x;
        b += p * v.y;
    }
    partial[stream][head][dim] = a;
    partial[stream][head][dim + 1] = b;
    __syncthreads();
    if (stream == 0) {
        Bf16* out = output + static_cast<std::size_t>(row) * hidden + (kv_head * group + head) * head_dim + dim;
        out[0] = __float2bfloat16(partial[0][head][dim] + partial[1][head][dim]);
        out[1] = __float2bfloat16(partial[0][head][dim + 1] + partial[1][head][dim + 1]);
    }
}

// Copies selected rows into a contiguous buffer: packs each prompt's last row
// of a batched prefill for the output projection.
__global__ void gather_kernel(const Bf16* source, const int* rows, Bf16* destination, int width)
{
    const Bf16* from = source + static_cast<std::size_t>(rows[blockIdx.x]) * width;
    Bf16* to = destination + static_cast<std::size_t>(blockIdx.x) * width;
    for (int col = threadIdx.x * 8; col < width; col += blockDim.x * 8)
        *reinterpret_cast<uint4*>(to + col) = *reinterpret_cast<const uint4*>(from + col);
}

constexpr int skinny_warps = 8;

// output[r, n] = sum_k input[r, k] * weight[n, k] for ROWS <= 16 decode rows.
// One warp per output column streams that weight row once with 16-byte loads;
// the few input rows come from L1/L2. FP32 accumulation, one BF16 rounding,
// as in cublasGemmEx with CUBLAS_COMPUTE_32F.
template <int ROWS>
__global__ void skinny_gemm_kernel(const Bf16* __restrict__ input, int lda, const Bf16* __restrict__ weight,
                                   Bf16* __restrict__ output, int ldc, int k, int n)
{
    const int lane = threadIdx.x % 32;
    const int column = blockIdx.x * skinny_warps + threadIdx.x / 32;
    if (column >= n)
        return;
    const Bf16* w = weight + static_cast<std::size_t>(column) * k;
    float acc[ROWS] = {};
    for (int offset = lane * 8; offset < k; offset += 256) {
        float wv[8];
        unpack8(w + offset, wv);
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            float xv[8];
            unpack8(input + static_cast<std::size_t>(r) * lda + offset, xv);
#pragma unroll
            for (int j = 0; j < 8; ++j)
                acc[r] += xv[j] * wv[j];
        }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        float total = warp_sum(acc[r]);
        if (lane == r)
            output[static_cast<std::size_t>(r) * ldc + column] = __float2bfloat16(total);
    }
}

constexpr int logits_threads = 256;
constexpr int logits_warps = logits_threads / 32;

// Fused output projection and greedy selection for up to 16 rows. Each warp
// takes whole vocabulary rows, reads them once with 16-byte loads, and dots
// them with every activation row held in shared memory. Logits are rounded to
// BF16 like the GEMM output, never written to memory, and reduced to one
// (value, token) per row and block; ties keep the lowest token.
__global__ void logits_argmax_kernel(const Bf16* activations, const Bf16* embedding, int rows, int vocabulary,
                                     float* block_values, int* block_tokens)
{
    extern __shared__ __align__(16) unsigned char raw[];
    Bf16* x = reinterpret_cast<Bf16*>(raw);  // [rows][hidden]
    // Reuses the activation buffer after the main loop; 16 rows already need
    // all 64 KiB that Turing allows per block.
    auto* warp_values = reinterpret_cast<float(*)[max_requests]>(raw);
    auto* warp_tokens = reinterpret_cast<int(*)[max_requests]>(raw + logits_warps * max_requests * sizeof(float));
    for (int i = threadIdx.x * 8; i < rows * hidden; i += logits_threads * 8)
        *reinterpret_cast<uint4*>(x + i) = *reinterpret_cast<const uint4*>(activations + i);
    __syncthreads();
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    float best = -INFINITY;
    int best_token = vocabulary;  // lane r tracks row r
    for (int token = blockIdx.x * logits_warps + warp; token < vocabulary; token += gridDim.x * logits_warps) {
        const Bf16* weight = embedding + static_cast<std::size_t>(token) * hidden;
        float w[hidden / 32];
        for (int chunk = 0; chunk < hidden / 256; ++chunk)
            unpack8(weight + chunk * 256 + lane * 8, w + chunk * 8);
        for (int r = 0; r < rows; ++r) {
            const Bf16* row = x + r * hidden;
            float dot = 0.0f;
            for (int chunk = 0; chunk < hidden / 256; ++chunk) {
                float a[8];
                unpack8(row + chunk * 256 + lane * 8, a);
                for (int j = 0; j < 8; ++j)
                    dot += a[j] * w[chunk * 8 + j];
            }
            dot = warp_sum(dot);
            float logit = round_bf16(dot);
            if (lane == r) {
                if (!isfinite(logit))
                    best_token = -1;
                else if (best_token >= 0 && (logit > best || best_token == vocabulary)) {
                    best = logit;
                    best_token = token;
                }
            }
        }
    }
    __syncthreads();
    if (lane < rows) {
        warp_values[warp][lane] = best;
        warp_tokens[warp][lane] = best_token;
    }
    __syncthreads();
    if (threadIdx.x < rows) {
        int r = threadIdx.x;
        float value = -INFINITY;
        int chosen = vocabulary;
        for (int w = 0; w < logits_warps; ++w) {
            int candidate = warp_tokens[w][r];
            float candidate_value = warp_values[w][r];
            if (candidate < 0 || chosen < 0) {
                chosen = -1;
            } else if (candidate < vocabulary &&
                       (chosen == vocabulary || candidate_value > value ||
                        (candidate_value == value && candidate < chosen))) {
                value = candidate_value;
                chosen = candidate;
            }
        }
        block_values[blockIdx.x * max_requests + r] = value;
        block_tokens[blockIdx.x * max_requests + r] = chosen;
    }
}

__global__ void logits_argmax_reduce_kernel(const float* block_values, const int* block_tokens, int blocks,
                                            int vocabulary, int* tokens)
{
    int r = threadIdx.x;
    float value = -INFINITY;
    int chosen = vocabulary;
    for (int b = 0; b < blocks; ++b) {
        int candidate = block_tokens[b * max_requests + r];
        float candidate_value = block_values[b * max_requests + r];
        if (candidate < 0 || chosen < 0)
            chosen = -1;
        else if (candidate < vocabulary &&
                 (chosen == vocabulary || candidate_value > value || (candidate_value == value && candidate < chosen))) {
            value = candidate_value;
            chosen = candidate;
        }
    }
    tokens[r] = chosen == vocabulary ? -1 : chosen;
}

}

// ------------------------------------------------------------------ launchers

void embedding(const int* tokens, const Bf16* weight, Bf16* output, int rows, cudaStream_t stream)
{
    embedding_kernel<<<rows, 256, 0, stream>>>(tokens, weight, output);
    check_launch();
}

void rms_norm(const Bf16* input, const Bf16* weight, Bf16* output, int rows, int width, float epsilon,
              cudaStream_t stream)
{
    if (rows <= 0 || width <= 0 || !std::isfinite(epsilon) || epsilon <= 0.0f)
        throw std::invalid_argument("invalid RMSNorm dimensions or epsilon");
    rms_kernel<<<rows, 256, 0, stream>>>(input, weight, output, width, epsilon);
    check_launch();
}

void rope(Bf16* input, int stride, const int* positions, int rows, int heads, float factor, cudaStream_t stream)
{
    if (rows <= 0 || heads <= 0 || !(factor >= 1.0f))
        throw std::invalid_argument("invalid RoPE dimensions");
    rope_kernel<<<dim3(rows, heads), head_dim / 2, 0, stream>>>(input, stride, positions, heads, factor);
    check_launch();
}

void residual(Bf16* hidden_state, const Bf16* addend, int rows, cudaStream_t stream)
{
    residual_kernel<<<(rows * hidden + 255) / 256, 256, 0, stream>>>(hidden_state, addend, rows * hidden);
    check_launch();
}

void silu_product(Bf16* gate, const Bf16* up, int stride, int rows, cudaStream_t stream)
{
    silu_kernel<<<(rows * intermediate + 255) / 256, 256, 0, stream>>>(gate, up, stride, rows * intermediate);
    check_launch();
}

void store_kv(const Bf16* key, const Bf16* value, int stride, Bf16* cache, const int* slots, const int* positions,
              int rows, int layer, cudaStream_t stream)
{
    store_kernel<<<rows, 256, 0, stream>>>(key, value, stride, cache, slots, positions, layer);
    check_launch();
}

void attention(const Bf16* query, int stride, const Bf16* cache, const int* slots, const int* positions,
               Bf16* output, int rows, int layer, cudaStream_t stream)
{
    attention_kernel<<<dim3(rows, query_heads), head_dim, 0, stream>>>(query, stride, cache, slots, positions, output,
                                                                       layer);
    check_launch();
}

void argmax(const Bf16* logits, int* tokens, int rows, int width, cudaStream_t stream)
{
    if (rows <= 0 || width <= 0)
        throw std::invalid_argument("invalid argmax dimensions");
    argmax_kernel<<<rows, argmax_threads, 0, stream>>>(logits, tokens, width);
    check_launch();
}

void rms_norm_fast(const Bf16* input, const Bf16* weight, Bf16* output, int rows, float epsilon, cudaStream_t stream)
{
    rms_fast_kernel<<<rows, norm_threads, 0, stream>>>(input, weight, output, epsilon);
    check_launch();
}

void add_rms_norm(Bf16* hidden_state, const Bf16* addend, const Bf16* weight, Bf16* output, int rows, float epsilon,
                  cudaStream_t stream)
{
    add_rms_kernel<<<rows, norm_threads, 0, stream>>>(hidden_state, addend, weight, output, epsilon);
    check_launch();
}

void rope_qk(Bf16* qkv, int stride, const int* positions, int rows, float factor, cudaStream_t stream)
{
    rope_qk_kernel<<<dim3(rows, query_heads + kv_heads), head_dim / 2, 0, stream>>>(qkv, stride, positions, factor);
    check_launch();
}

void rope_store_kv(Bf16* qkv, int stride, Bf16* cache, const int* slots, const int* positions,
                   int rows, int layer, float factor, cudaStream_t stream)
{
    rope_store_kernel<<<dim3(rows, query_heads + kv_heads), head_dim / 2, 0, stream>>>(
        qkv, stride, cache, slots, positions, layer, factor);
    check_launch();
}

void silu_product_fast(Bf16* gate_up, int stride, int rows, cudaStream_t stream)
{
    int count = rows * (intermediate / 2);
    silu_fast_kernel<<<(count + 255) / 256, 256, 0, stream>>>(gate_up, stride, rows);
    check_launch();
}

void store_kv_fast(const Bf16* key, const Bf16* value, int stride, Bf16* cache, const int* slots,
                   const int* positions, int rows, int layer, cudaStream_t stream)
{
    store_fast_kernel<<<rows, 2 * kv_width / 8, 0, stream>>>(key, value, stride, cache, slots, positions, layer);
    check_launch();
}

void attention_fast(const Bf16* query, int stride, const Bf16* cache, const int* slots, const int* positions,
                    Bf16* output, int rows, int layer, int max_length, cudaStream_t stream)
{
    if (max_length < 1 || max_length > max_sequence_tokens)
        throw std::invalid_argument("invalid attention length bound");
    std::size_t scores = static_cast<std::size_t>(group) * max_length * sizeof(float);
    attention_fast_kernel<<<dim3(rows, kv_heads), attention_threads, scores, stream>>>(
        query, stride, cache, slots, positions, output, layer, max_length);
    check_launch();
}

void gather_rows(const Bf16* source, const int* rows, Bf16* destination, int count, int width, cudaStream_t stream)
{
    if (count <= 0 || width % 8)
        throw std::invalid_argument("invalid gather dimensions");
    gather_kernel<<<count, 128, 0, stream>>>(source, rows, destination, width);
    check_launch();
}

void skinny_gemm(const Bf16* input, int lda, const Bf16* weight, Bf16* output, int ldc, int rows, int k, int n,
                 cudaStream_t stream)
{
    if (rows < 1 || rows > max_requests || k % 256 || lda % 8)
        throw std::invalid_argument("skinny GEMM needs 1 to 16 rows and k, lda multiples of 256 and 8");
    dim3 grid((n + skinny_warps - 1) / skinny_warps), block(skinny_warps * 32);
    switch (rows) {
#define SKINNY(R)                                                                                   \
    case R:                                                                                         \
        skinny_gemm_kernel<R><<<grid, block, 0, stream>>>(input, lda, weight, output, ldc, k, n); \
        break;
        SKINNY(1) SKINNY(2) SKINNY(3) SKINNY(4) SKINNY(5) SKINNY(6) SKINNY(7) SKINNY(8)
        SKINNY(9) SKINNY(10) SKINNY(11) SKINNY(12) SKINNY(13) SKINNY(14) SKINNY(15) SKINNY(16)
#undef SKINNY
    }
    check_launch();
}

int logits_argmax_blocks()
{
    int device = 0, processors = 0;
    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&processors, cudaDevAttrMultiProcessorCount, device);
    return processors * 4;
}

void logits_argmax(const Bf16* activations, const Bf16* embedding, int rows, int vocabulary, float* block_values,
                   int* block_tokens, int blocks, int* tokens, cudaStream_t stream)
{
    if (rows < 1 || rows > max_requests || blocks < 1)
        throw std::invalid_argument("fused output supports 1 to 16 rows");
    std::size_t shared = std::max<std::size_t>(static_cast<std::size_t>(rows) * hidden * sizeof(Bf16),
                                               logits_warps * max_requests * (sizeof(float) + sizeof(int)));
    static bool configured = false;
    if (!configured) {
        // 16 rows need 64 KiB, above the 48 KiB default.
        auto status = cudaFuncSetAttribute(logits_argmax_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                           max_requests * hidden * sizeof(Bf16));
        if (status != cudaSuccess)
            throw std::runtime_error(cudaGetErrorString(status));
        configured = true;
    }
    logits_argmax_kernel<<<blocks, logits_threads, shared, stream>>>(activations, embedding, rows, vocabulary,
                                                                     block_values, block_tokens);
    check_launch();
    logits_argmax_reduce_kernel<<<1, rows, 0, stream>>>(block_values, block_tokens, blocks, vocabulary, tokens);
    check_launch();
}

}
