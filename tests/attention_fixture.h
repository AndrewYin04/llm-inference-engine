#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

// CUDA-independent fixtures and scalar reference for the supported attention shape.
namespace attention_fixture {
inline constexpr int layers = 16, max_slots = 16, query_heads = 32, kv_heads = 8;
inline constexpr int head_dim = 64, hidden = query_heads * head_dim, kv_width = kv_heads * head_dim;
inline constexpr int max_sequence_tokens = 2048;
inline constexpr std::size_t kv_elements = static_cast<std::size_t>(max_sequence_tokens) * kv_width;
inline constexpr std::size_t cache_elements = max_slots * layers * 2 * kv_elements;
inline constexpr float sentinel = 0.0f;

inline float bf16(float value)
{
    auto bits = std::bit_cast<std::uint32_t>(value);
    bits += 0x7fffU + ((bits >> 16) & 1U);
    return std::bit_cast<float>(bits & 0xffff0000U);
}

inline float sample(std::size_t index, std::uint32_t salt)
{
    auto bits = static_cast<std::uint32_t>(index) + salt;
    bits ^= bits >> 16;
    bits *= 0x7feb352dU;
    bits ^= bits >> 15;
    return (static_cast<int>((bits >> 16) % 33U) - 16) / 16.0f;
}

struct Fixture
{
    int layer;
    std::array<int, max_slots> slot_rows;
    std::vector<int> lengths, slots, positions;
    std::vector<std::size_t> starts;
    std::vector<float> query, key, value, append_key, append_value;

    explicit Fixture(std::vector<int> context_lengths, int selected_layer)
        : layer(selected_layer), lengths(std::move(context_lengths))
    {
        if (lengths.empty() || lengths.size() > max_slots || layer < 0 || layer >= layers)
            throw std::invalid_argument("invalid fixture batch or layer");
        slot_rows.fill(-1);
        for (int length : lengths) {
            if (length < 1 || length > max_sequence_tokens)
                throw std::invalid_argument("invalid fixture context length");
        }
        for (std::size_t row = 0; row < lengths.size(); ++row) {
            int slot = (static_cast<int>(row) * 5 + 3) % max_slots;
            slot_rows[slot] = static_cast<int>(row);
            slots.push_back(slot);
            positions.push_back(lengths[row] - 1);
            starts.push_back(key.size() / kv_width);
            for (int token = 0; token < lengths[row]; ++token) {
                for (int col = 0; col < kv_width; ++col) {
                    std::size_t index = (static_cast<std::size_t>(slot) * 2048 + token) * kv_width + col;
                    float k = sample(index, 37), v = sample(index, 911);
                    key.push_back(k);
                    value.push_back(v);
                    if (token == lengths[row] - 1) {
                        append_key.push_back(k);
                        append_value.push_back(v);
                    }
                }
            }
            for (int col = 0; col < hidden; ++col)
                query.push_back(sample(static_cast<std::size_t>(slot) * hidden + col, 1597));
        }
    }

    std::size_t cache_offset(int slot, int token, int col) const
    {
        if (slot < 0 || slot >= max_slots || token < 0 || token >= max_sequence_tokens || col < 0 || col >= kv_width)
            throw std::out_of_range("invalid cache coordinate");
        return (static_cast<std::size_t>(slot) * layers + layer) * 2 * kv_elements +
               static_cast<std::size_t>(token) * kv_width + col;
    }

    float expected_cache_value(std::size_t index) const
    {
        int col = static_cast<int>(index % kv_width);
        int token = static_cast<int>((index / kv_width) % max_sequence_tokens);
        int region = static_cast<int>((index / kv_elements) % 2);
        int selected_layer = static_cast<int>((index / (2 * kv_elements)) % layers);
        auto slot = index / (layers * 2 * kv_elements);
        if (slot >= max_slots)
            throw std::out_of_range("cache index outside fixture storage");
        int row = slot_rows[slot];
        if (selected_layer != layer || row < 0 || token >= lengths[row])
            return sentinel;
        auto source = (starts[row] + token) * kv_width + col;
        return region ? value[source] : key[source];
    }

    std::vector<float> reference() const
    {
        // Independent contiguous history, stable softmax, scalar dot products.
        // Match the public baseline's explicit BF16 score/probability rounding.
        std::vector<float> result(lengths.size() * hidden);
        for (std::size_t row = 0; row < lengths.size(); ++row) {
            for (int head = 0; head < query_heads; ++head) {
                int kv_head = head / (query_heads / kv_heads);
                std::vector<float> scores(lengths[row]);
                for (int token = 0; token < lengths[row]; ++token) {
                    float dot = 0;
                    for (int dim = 0; dim < head_dim; ++dim)
                        dot += query[row * hidden + head * head_dim + dim] *
                               key[(starts[row] + token) * kv_width + kv_head * head_dim + dim];
                    scores[token] = bf16(bf16(dot) / 8.0f);
                }
                float maximum = *std::max_element(scores.begin(), scores.end());
                double denominator = 0;
                for (float score : scores)
                    denominator += std::exp(static_cast<double>(score) - maximum);
                std::vector<float> probabilities(scores.size());
                for (std::size_t token = 0; token < scores.size(); ++token)
                    probabilities[token] = bf16(static_cast<float>(
                        std::exp(static_cast<double>(scores[token]) - maximum) / denominator));
                for (int dim = 0; dim < head_dim; ++dim) {
                    double sum = 0;
                    for (int token = 0; token < lengths[row]; ++token)
                        sum += static_cast<double>(probabilities[token]) *
                               value[(starts[row] + token) * kv_width + kv_head * head_dim + dim];
                    result[row * hidden + head * head_dim + dim] = bf16(static_cast<float>(sum));
                }
            }
        }
        return result;
    }
};
}
