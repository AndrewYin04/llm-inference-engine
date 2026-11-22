#include "attention_fixture.h"
#include <iostream>
#include <set>

namespace f = attention_fixture;

void require(bool value, const char* message)
{
    if (!value)
        throw std::runtime_error(message);
}

int main()
{
    try {
        require(f::bf16(1.0f + 1.0f / 256) == 1.0f, "BF16 ties must round to even");
        require(f::bf16(1.0f + 3.0f / 256) == 1.0f + 1.0f / 64, "odd BF16 tie must round up");
        f::Fixture fixture({1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 512, 2047}, 15);
        require(std::set<int>(fixture.slots.begin(), fixture.slots.end()).size() == 16,
                "slot permutation must cover 16 distinct requests");
        for (std::size_t row = 0; row < fixture.lengths.size(); ++row) {
            for (int token = 0; token < fixture.lengths[row]; ++token) {
                for (int col : {0, 255, 511}) {
                    auto offset = fixture.cache_offset(fixture.slots[row], token, col);
                    auto source = (fixture.starts[row] + token) * f::kv_width + col;
                    require(fixture.expected_cache_value(offset) == fixture.key[source], "incorrect expected K address");
                    require(fixture.expected_cache_value(offset + f::kv_elements) == fixture.value[source],
                            "incorrect expected V address");
                }
            }
        }
        require(fixture.expected_cache_value(0) == f::sentinel, "unselected layer must remain untouched");
        auto unused_tail = fixture.cache_offset(fixture.slots[0], 1, 0);
        require(fixture.expected_cache_value(unused_tail) == f::sentinel, "unwritten future position must stay zero");
        f::Fixture single({1}, 0);
        auto result = single.reference();
        for (int head = 0; head < f::query_heads; ++head)
            for (int dim = 0; dim < f::head_dim; ++dim)
                require(result[head * f::head_dim + dim] == single.value[(head / 4) * f::head_dim + dim],
                        "one-token attention must return V with grouped-head mapping");
        f::Fixture mean({2}, 0);
        std::fill(mean.query.begin(), mean.query.end(), 0.0f);
        result = mean.reference();
        for (int head = 0; head < f::query_heads; ++head)
            for (int dim = 0; dim < f::head_dim; ++dim) {
                int column = (head / 4) * f::head_dim + dim;
                require(result[head * f::head_dim + dim] ==
                            f::bf16((mean.value[column] + mean.value[f::kv_width + column]) / 2),
                        "equal scores must average the two values");
            }
        std::cout << "attention fixture/reference tests passed (CPU only; CUDA not exercised)\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
