#pragma once

#include "llm/core/tensor.hpp"

namespace llm {
namespace detail {

// Benchmark and tuning controls. The public decode_attention() entry point uses Auto.
// chunk_size is the Split-KV partition size and is used only when mode is SplitKV.
enum class DecodeAttentionMode { Auto, SingleCTA, SplitKV };

struct DecodeAttentionOptions {
    DecodeAttentionMode mode = DecodeAttentionMode::Auto;
    int chunk_size = 256;
};

Tensor decode_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                        const Tensor* position_ids, DecodeAttentionOptions options);

}  // namespace detail
}  // namespace llm
