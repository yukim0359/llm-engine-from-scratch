#include "llm/runtime/generation.hpp"

#include <algorithm>
#include <optional>
#include <stdexcept>
#include <vector>

#include "llm/core/cuda_context.hpp"
#include "llm/core/cuda_graph.hpp"
#include "llm/core/profiler.hpp"
#include "llm/model/kv_cache.hpp"
#include "llm/ops/ops.hpp"

namespace llm {

namespace {

TokenBatch generate_greedy_decode_graph(const Model& model, TokenSequence prompt,
                                        const BatchTokenCallback& on_token, size_t num_steps,
                                        const std::vector<int32_t>& eos_ids) {
    KVCache cache = model.make_kv_cache(static_cast<int64_t>(prompt.size() + num_steps), 1);
    TokenBatch output;
    output.push_back(std::move(prompt));

    Tensor sampled;
    {
        LLM_PROFILE_SCOPE("prefill");

        const TokenSequence& tokens = output[0];
        std::vector<int32_t> pos_host(tokens.size());
        for (size_t i = 0; i < tokens.size(); ++i) {
            pos_host[i] = static_cast<int32_t>(i);
        }

        Tensor ids;
        Tensor pos;
        {
            LLM_PROFILE_SCOPE("input_transfer");
            ids = Tensor::from_host({1, static_cast<int64_t>(tokens.size())}, tokens, Device::Cuda);
            pos =
                Tensor::from_host({1, static_cast<int64_t>(tokens.size())}, pos_host, Device::Cuda);
        }

        sampled = argmax_last_dim(model.forward(ids, pos, &cache, /*last_token_only=*/true));
        const int32_t first = sampled.to_host<int32_t>().at(0);
        if (first < 0) {
            throw std::runtime_error("non-finite logits");
        }
        output[0].push_back(first);
        if (on_token) {
            on_token(0, first);
        }
        if (std::find(eos_ids.begin(), eos_ids.end(), first) != eos_ids.end() || num_steps == 1) {
            return output;
        }
    }

    const auto prompt_len = static_cast<int32_t>(cache.length());
    Tensor decode_pos = Tensor::from_host({1, 1}, std::vector<int32_t>{prompt_len}, Device::Cuda);

    CudaGraph graph;
    const cudaStream_t stream = get_cuda_context().stream();
    // Prefill has already warmed cuBLAS. Capture records the decode step; it does not run it.
    {
        LLM_PROFILE_SCOPE("decode_graph_capture");
        graph.capture(stream, [&] {
            Tensor logits = model.decode(sampled, decode_pos, cache);
            argmax_last_dim_out(logits, sampled);
            increment_position_ids_(decode_pos);
        });
    }

    for (size_t step = 1; step < num_steps; ++step) {
        LLM_PROFILE_SCOPE("decode_step");
        graph.launch(stream);
        const int32_t token = sampled.to_host<int32_t>().at(0);
        if (token < 0) {
            throw std::runtime_error("non-finite logits");
        }
        cache.advance(1);
        output[0].push_back(token);
        if (on_token) {
            on_token(0, token);
        }
        if (std::find(eos_ids.begin(), eos_ids.end(), token) != eos_ids.end()) {
            break;
        }
    }

    return output;
}

}  // namespace

TokenBatch generate_greedy_batch(const Model& model, TokenBatch prompts,
                                 const GenerationConfig& config,
                                 const BatchTokenCallback& on_token) {
    LLM_PROFILE_FUNCTION();

    if (prompts.empty()) {
        throw std::invalid_argument("empty batch");
    }

    const size_t batch = prompts.size();
    const size_t prompt_len = prompts[0].size();
    if (prompt_len == 0) {
        throw std::invalid_argument("empty prompt");
    }
    for (const TokenSequence& prompt : prompts) {
        if (prompt.size() != prompt_len) {
            throw std::invalid_argument("static batch requires equal prompt lengths");
        }
    }

    const size_t max_seq_len = static_cast<size_t>(model.config().max_position_embeddings);
    if (prompt_len > max_seq_len) {
        throw std::invalid_argument("invalid sequence length");
    }

    const size_t num_steps = std::min(config.max_new_tokens, max_seq_len - prompt_len);
    if (num_steps == 0) {
        return prompts;
    }

    if (config.use_cuda_graph && !config.use_kv_cache) {
        throw std::invalid_argument("use_cuda_graph requires use_kv_cache");
    }
    if (config.use_cuda_graph && batch != 1) {
        throw std::invalid_argument("use_cuda_graph requires batch size 1");
    }

    const std::vector<int32_t> eos_ids =
        config.eos_token_ids.value_or(model.config().eos_token_ids);
    if (config.use_cuda_graph) {
        return generate_greedy_decode_graph(model, std::move(prompts[0]), on_token, num_steps,
                                            eos_ids);
    }

    TokenBatch outputs = prompts;
    TokenBatch sequences = std::move(prompts);
    std::vector<uint8_t> finished(batch, 0);
    size_t num_finished = 0;

    std::optional<KVCache> cache;
    if (config.use_kv_cache) {
        cache.emplace(model.make_kv_cache(static_cast<int64_t>(prompt_len + num_steps),
                                          static_cast<int64_t>(batch)));
    }

    std::optional<Tensor> pending_ids;

    for (size_t step = 0; step < num_steps; ++step) {
        LLM_PROFILE_SCOPE(step == 0 ? "prefill" : "decode_step");

        const int64_t past_len = cache ? cache->length() : 0;
        const int64_t S = static_cast<int64_t>(sequences[0].size()) - past_len;
        if (S <= 0) {
            throw std::runtime_error("generation step has no new tokens");
        }

        Tensor ids;
        Tensor pos;
        if (pending_ids) {
            if (S != 1) {
                throw std::runtime_error("pending decode ids do not match the step");
            }
            ids = std::move(*pending_ids);
            pending_ids.reset();
            const std::vector<int32_t> pos_host(batch, static_cast<int32_t>(past_len));
            {
                LLM_PROFILE_SCOPE("input_transfer");
                pos = Tensor::from_host({static_cast<int64_t>(batch), 1}, pos_host, Device::Cuda);
            }
        } else {
            std::vector<int32_t> ids_host(batch * static_cast<size_t>(S));
            std::vector<int32_t> pos_host(batch * static_cast<size_t>(S));
            for (size_t b = 0; b < batch; ++b) {
                for (int64_t s = 0; s < S; ++s) {
                    const size_t src = static_cast<size_t>(past_len + s);
                    const size_t dst = b * static_cast<size_t>(S) + static_cast<size_t>(s);
                    ids_host[dst] = sequences[b][src];
                    pos_host[dst] = static_cast<int32_t>(past_len + s);
                }
            }

            {
                LLM_PROFILE_SCOPE("input_transfer");
                ids = Tensor::from_host({static_cast<int64_t>(batch), S}, ids_host, Device::Cuda);
                pos = Tensor::from_host({static_cast<int64_t>(batch), S}, pos_host, Device::Cuda);
            }
        }

        auto logits = model.forward(ids, pos, cache ? &*cache : nullptr, /*last_token_only=*/true);
        Tensor sampled = argmax_last_dim(logits);
        const std::vector<int32_t> next = sampled.to_host<int32_t>();
        if (next.size() != batch) {
            throw std::runtime_error("argmax batch size mismatch");
        }
        if (std::find(next.begin(), next.end(), -1) != next.end()) {
            throw std::runtime_error("non-finite logits");
        }

        for (size_t b = 0; b < batch; ++b) {
            if (finished[b] != 0) {
                sequences[b].push_back(sequences[b].back());
                continue;
            }

            const int32_t token = next[b];
            outputs[b].push_back(token);
            sequences[b].push_back(token);
            if (on_token) {
                on_token(b, token);
            }
            if (std::find(eos_ids.begin(), eos_ids.end(), token) != eos_ids.end()) {
                finished[b] = 1;
                ++num_finished;
            }
        }

        if (num_finished == batch) {
            break;
        }
        const bool reuse_ids =
            cache && num_finished == 0 && step + 1 < num_steps && sampled.shape().size() == 2 &&
            sampled.size(0) == static_cast<int64_t>(batch) && sampled.size(1) == 1;
        if (reuse_ids) {
            pending_ids = std::move(sampled);
        }
    }

    return outputs;
}

std::vector<int32_t> generate_greedy(const Model& model, std::vector<int32_t> tokens,
                                     const GenerationConfig& config,
                                     const TokenCallback& on_token) {
    LLM_PROFILE_FUNCTION();

    BatchTokenCallback callback;
    if (on_token) {
        callback = [&](size_t, int32_t token) { on_token(token); };
    }

    TokenBatch prompts;
    prompts.push_back(std::move(tokens));
    TokenBatch outputs = generate_greedy_batch(model, std::move(prompts), config, callback);
    return std::move(outputs[0]);
}

}  // namespace llm
