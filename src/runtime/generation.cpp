#include "llm/runtime/generation.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <vector>

#include "llm/core/profiler.hpp"
#include "llm/model/kv_cache.hpp"

namespace llm {

int32_t greedy_next_token(const Tensor& logits) {
    LLM_PROFILE_FUNCTION();

    if (logits.shape().size() != 3 || logits.size(0) != 1 || logits.size(1) <= 0 ||
        logits.size(2) <= 0) {
        throw std::invalid_argument("expected logits[1,S,V] with S,V > 0");
    }

    const int64_t V = logits.size(2);

    if (V > std::numeric_limits<int32_t>::max()) {
        throw std::invalid_argument("vocab size too large");
    }

    auto host = logits.to(Device::Cpu, DType::FP32).contiguous();

    const float* begin = host.data<float>() + host.numel() - static_cast<size_t>(V);
    const float* end = begin + V;

    if (!std::all_of(begin, end, [](float x) { return std::isfinite(x); })) {
        throw std::runtime_error("non-finite logits");
    }

    return static_cast<int32_t>(std::max_element(begin, end) - begin);
}

std::vector<int32_t> generate_greedy(const Model& model, std::vector<int32_t> tokens,
                                     const GenerationConfig& config,
                                     const TokenCallback& on_token) {
    LLM_PROFILE_FUNCTION();

    if (tokens.empty()) {
        throw std::invalid_argument("empty prompt");
    }

    const size_t max_seq_len = static_cast<size_t>(model.config().max_position_embeddings);

    if (tokens.size() > max_seq_len) {
        throw std::invalid_argument("invalid sequence length");
    }

    const size_t num_steps = std::min(config.max_new_tokens, max_seq_len - tokens.size());
    if (num_steps == 0) {
        return tokens;
    }

    const int32_t eos_id = config.eos_token_id.value_or(model.config().eos_token_id);

    std::optional<KVCache> cache;
    if (config.use_kv_cache) {
        cache.emplace(model.make_kv_cache(static_cast<int64_t>(tokens.size() + num_steps)));
    }

    for (size_t step = 0; step < num_steps; ++step) {
        LLM_PROFILE_SCOPE(step == 0 ? "prefill" : "decode_step");

        Tensor ids;
        Tensor pos;
        {
            LLM_PROFILE_SCOPE("input_transfer");

            if (cache) {
                const int64_t past_len = cache->length();
                std::vector<int32_t> input(tokens.begin() + static_cast<std::ptrdiff_t>(past_len),
                                           tokens.end());
                const int64_t S = static_cast<int64_t>(input.size());

                std::vector<int32_t> positions(input.size());
                std::iota(positions.begin(), positions.end(), static_cast<int32_t>(past_len));

                ids = Tensor::from_host({1, S}, input, Device::Cuda);
                pos = Tensor::from_host({1, S}, positions, Device::Cuda);
            } else {
                const int64_t S = static_cast<int64_t>(tokens.size());
                std::vector<int32_t> positions(tokens.size());
                std::iota(positions.begin(), positions.end(), int32_t{0});

                ids = Tensor::from_host({1, S}, tokens, Device::Cuda);
                pos = Tensor::from_host({1, S}, positions, Device::Cuda);
            }
        }

        auto logits = model.forward(ids, pos, cache ? &*cache : nullptr, /*last_token_only=*/true);

        const int32_t next = greedy_next_token(logits);

        tokens.push_back(next);

        if (on_token) {
            on_token(next);
        }

        if (next == eos_id) {
            break;
        }
    }

    return tokens;
}

}  // namespace llm
