#pragma once

#include <variant>

#include "llm/core/tensor.hpp"

namespace llm {

inline constexpr int64_t kInt4ValuesPerWord = 8;
inline constexpr int64_t kInt4SupportedGroupSize = 128;

static_assert(kInt4ValuesPerWord > 0);
static_assert(kInt4SupportedGroupSize % kInt4ValuesPerWord == 0);

struct Int4Weight {
    Tensor packed;  // [..., N, C/kInt4ValuesPerWord], INT32. Signed INT4.
    Tensor scales;  // [..., N, C/group_size], FP16/BF16

    int64_t group_size = kInt4SupportedGroupSize;
};

using LinearWeight = std::variant<Tensor, Int4Weight>;

}  // namespace llm
