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

int32_t greedy_next_token(const Tensor& logits);

std::vector<int32_t> generate_greedy(const Model& model, std::vector<int32_t> tokens,
                                     const GenerationConfig& config = {},
                                     const TokenCallback& on_token = {});

}  // namespace llm
