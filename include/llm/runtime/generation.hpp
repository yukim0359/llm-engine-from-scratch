#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

#include "llm/model/model.hpp"

namespace llm {

struct GenerationConfig {
    size_t max_new_tokens = 64;
    std::optional<int32_t> eos_token_id;
    bool use_kv_cache = true;
};

using TokenCallback = std::function<void(int32_t)>;
using TokenSequence = std::vector<int32_t>;
using TokenBatch = std::vector<TokenSequence>;
using BatchTokenCallback = std::function<void(size_t batch_idx, int32_t token)>;

// Static batch: every prompt has the same length. Finished requests keep receiving
// EOS so the KV cache stays aligned, and those tokens are not appended to the output.
TokenBatch generate_greedy_batch(const Model& model, TokenBatch prompts,
                                 const GenerationConfig& config = {},
                                 const BatchTokenCallback& on_token = {});

std::vector<int32_t> generate_greedy(const Model& model, std::vector<int32_t> tokens,
                                     const GenerationConfig& config = {},
                                     const TokenCallback& on_token = {});

}  // namespace llm
