// Adapted from tiny-vllm (Apache-2.0); changed for shared prefill/decode and BF16 reference checks.
#include "kernels.cuh"

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace inference::kernels {
namespace {

void check_launch()
{
    auto error = cudaGetLastError();
    if (error != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(error));
}

__global__ void embedding_kernel(const int* tokens, const __nv_bfloat16* weight, __nv_bfloat16* output)
{
    int row = blockIdx.x;
    for (int col = threadIdx.x; col < hidden; col += blockDim.x)
        output[row * hidden + col] = weight[static_cast<std::size_t>(tokens[row]) * hidden + col];
}

__global__ void rms_kernel(const __nv_bfloat16* input, const __nv_bfloat16* weight, __nv_bfloat16* output, int width,
                           float epsilon)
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

__global__ void rope_kernel(__nv_bfloat16* input, const int* positions, int heads, float factor)
{
    int row = blockIdx.x;
    int head = blockIdx.y;
    int pair = threadIdx.x;
    float frequency = powf(500000.0f, -2.0f * pair / head_dim);
    float wavelength = 6.283185307179586f / frequency;
    if (wavelength > 8192.0f) {
        frequency /= factor;
    } else if (wavelength >= 2048.0f) {
        float smooth = (8192.0f / wavelength - 1.0f) / 3.0f;
        frequency = (1.0f - smooth) * frequency / factor + smooth * frequency;
    }

    float angle = positions[row] * frequency;
    float cosine = __bfloat162float(__float2bfloat16(cosf(angle)));
    float sine = __bfloat162float(__float2bfloat16(sinf(angle)));
    int first = (row * heads + head) * head_dim + pair;
    int second = first + head_dim / 2;
    float a = __bfloat162float(input[first]);
    float b = __bfloat162float(input[second]);

    float ac = __bfloat162float(__float2bfloat16(a * cosine));
    float bs = __bfloat162float(__float2bfloat16(b * sine));
    float bc = __bfloat162float(__float2bfloat16(b * cosine));
    float as = __bfloat162float(__float2bfloat16(a * sine));
    input[first] = __float2bfloat16(ac - bs);
    input[second] = __float2bfloat16(bc + as);
}

__global__ void residual_kernel(__nv_bfloat16* hidden_state, const __nv_bfloat16* addend, int count)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        hidden_state[i] = __float2bfloat16(__bfloat162float(hidden_state[i]) + __bfloat162float(addend[i]));
}

__global__ void silu_kernel(__nv_bfloat16* gate, const __nv_bfloat16* up, int count)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        float a = __bfloat162float(gate[i]);
        auto activation = __float2bfloat16(a / (1.0f + expf(-a)));
        gate[i] = __float2bfloat16(__bfloat162float(activation) * __bfloat162float(up[i]));
    }
}

__global__ void store_kernel(const __nv_bfloat16* key, const __nv_bfloat16* value, __nv_bfloat16* cache,
                             const int* slots, const int* positions, int layer)
{
    int row = blockIdx.x;
    int position = positions[row];
    std::size_t offset = (static_cast<std::size_t>(slots[row]) * layers + layer) * 2 * kv_elements +
                         static_cast<std::size_t>(position) * kv_width;
    for (int col = threadIdx.x; col < kv_width; col += blockDim.x) {
        cache[offset + col] = key[row * kv_width + col];
        cache[offset + kv_elements + col] = value[row * kv_width + col];
    }
}

__device__ float attention_score(float query, const __nv_bfloat16* key, float* partials)
{
    float dot = query * __bfloat162float(*key);
    for (int distance = 16; distance > 0; distance /= 2)
        dot += __shfl_down_sync(0xffffffff, dot, distance);
    if (threadIdx.x % 32 == 0)
        partials[threadIdx.x / 32] = dot;
    __syncthreads();
    float score = __bfloat162float(__float2bfloat16(partials[0] + partials[1]));
    score = __bfloat162float(__float2bfloat16(score / 8.0f));
    __syncthreads();
    return score;
}

__global__ void attention_kernel(const __nv_bfloat16* query, const __nv_bfloat16* cache, const int* slots,
                                 const int* positions, __nv_bfloat16* output, int layer)
{
    __shared__ float dot_products[2];
    int row = blockIdx.x;
    int head = blockIdx.y;
    int dim = threadIdx.x;
    int kv_head = head / (query_heads / kv_heads);
    float q = __bfloat162float(query[row * hidden + head * head_dim + dim]);
    std::size_t base = (static_cast<std::size_t>(slots[row]) * layers + layer) * 2 * kv_elements +
                       kv_head * head_dim + dim;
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
        float probability = __bfloat162float(__float2bfloat16(expf(score - maximum) / denominator));
        accumulator += probability * __bfloat162float(cache[offset + kv_elements]);
    }
    output[row * hidden + head * head_dim + dim] = __float2bfloat16(accumulator);
}

constexpr int argmax_threads = 1024;

__global__ void argmax_kernel(const __nv_bfloat16* logits, int* tokens, int width)
{
    __shared__ float best_values[argmax_threads];
    __shared__ int best_indices[argmax_threads];
    const __nv_bfloat16* row = logits + static_cast<std::size_t>(blockIdx.x) * width;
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

}

void embedding(const int* tokens, const __nv_bfloat16* weight, __nv_bfloat16* output, int rows, cudaStream_t stream)
{
    embedding_kernel<<<rows, 256, 0, stream>>>(tokens, weight, output);
    check_launch();
}

void rms_norm(const __nv_bfloat16* input, const __nv_bfloat16* weight, __nv_bfloat16* output, int rows, int width,
              float epsilon, cudaStream_t stream)
{
    if (rows <= 0 || width <= 0 || !std::isfinite(epsilon) || epsilon <= 0.0f)
        throw std::invalid_argument("invalid RMSNorm dimensions or epsilon");
    rms_kernel<<<rows, 256, 0, stream>>>(input, weight, output, width, epsilon);
    check_launch();
}

void rope(__nv_bfloat16* input, const int* positions, int rows, int heads, float factor, cudaStream_t stream)
{
    if (rows <= 0 || heads <= 0 || !(factor >= 1.0f))
        throw std::invalid_argument("invalid RoPE dimensions");
    rope_kernel<<<dim3(rows, heads), head_dim / 2, 0, stream>>>(input, positions, heads, factor);
    check_launch();
}

void residual(__nv_bfloat16* hidden_state, const __nv_bfloat16* addend, int rows, cudaStream_t stream)
{
    residual_kernel<<<(rows * hidden + 255) / 256, 256, 0, stream>>>(hidden_state, addend, rows * hidden);
    check_launch();
}

void silu_product(__nv_bfloat16* gate, const __nv_bfloat16* up, int rows, cudaStream_t stream)
{
    silu_kernel<<<(rows * intermediate + 255) / 256, 256, 0, stream>>>(gate, up, rows * intermediate);
    check_launch();
}

void store_kv(const __nv_bfloat16* key, const __nv_bfloat16* value, __nv_bfloat16* cache, const int* slots,
              const int* positions, int rows, int layer, cudaStream_t stream)
{
    store_kernel<<<rows, 256, 0, stream>>>(key, value, cache, slots, positions, layer);
    check_launch();
}

void attention(const __nv_bfloat16* query, const __nv_bfloat16* cache, const int* slots, const int* positions,
               __nv_bfloat16* output, int rows, int layer, cudaStream_t stream)
{
    attention_kernel<<<dim3(rows, query_heads), head_dim, 0, stream>>>(query, cache, slots, positions, output, layer);
    check_launch();
}

void argmax(const __nv_bfloat16* logits, int* tokens, int rows, int width, cudaStream_t stream)
{
    if (rows <= 0 || width <= 0)
        throw std::invalid_argument("invalid argmax dimensions");
    argmax_kernel<<<rows, argmax_threads, 0, stream>>>(logits, tokens, width);
    check_launch();
}

}
