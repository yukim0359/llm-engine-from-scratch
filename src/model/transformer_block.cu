#include <stdexcept>

#include "llm/core/profiler.hpp"
#include "llm/model/model.hpp"
#include "llm/ops/op_checks.hpp"
#include "llm/ops/ops.hpp"

namespace llm {

namespace {

Tensor self_attention(const Tensor& x, const Tensor& position_ids, const AttentionWeights& w,
                      const ModelConfig& config, LayerKVCache* cache, int64_t past_len,
                      bool gpu_kv_length) {
    LLM_PROFILE_FUNCTION();

    const int64_t B = x.size(0);
    const int64_t S = x.size(1);
    const int64_t Hq = config.num_attention_heads;
    const int64_t Hkv = config.num_key_value_heads;
    const int64_t D = config.head_dim;
    const int64_t Q = Hq * D;
    const int64_t KV = Hkv * D;

    auto qkv = linear(x, w.qkv_proj);
    auto q = qkv.narrow(2, 0, Q).contiguous().view({B, S, Hq, D});
    auto k = qkv.narrow(2, Q, KV).contiguous().view({B, S, Hkv, D});
    auto v = qkv.narrow(2, Q + KV, KV).contiguous().view({B, S, Hkv, D});

    if (w.qk_norm) {
        q = rmsnorm(q, w.qk_norm->q, config.rms_norm_eps);
        k = rmsnorm(k, w.qk_norm->k, config.rms_norm_eps);
    }

    q = rope(q, position_ids, config.rope_theta);
    k = rope(k, position_ids, config.rope_theta);

    if (gpu_kv_length) {
        append_decode_kv_cache(*cache, k, v, position_ids);
        auto a = decode_attention(q, cache->key, cache->value, &position_ids);
        a = a.view({B, S, Q});
        return linear(a, w.o_proj);
    }

    if (cache != nullptr) {
        append_kv_cache(*cache, k, v, past_len);

        // First prefill attends the contiguous K/V just written. Later steps read
        // the cache, whose sequence stride is the capacity. Chunked prefill (S>1)
        // materializes that view; decode passes the strided cache into attention.
        if (past_len > 0) {
            k = cache->key.narrow(1, 0, past_len + S);
            v = cache->value.narrow(1, 0, past_len + S);
            if (S > 1) {
                k = k.contiguous();
                v = v.contiguous();
            }
        }
    }

    auto a = attention(q, k, v, /*causal=*/true);
    a = a.view({B, S, Q});
    return linear(a, w.o_proj);
}

Tensor dense_mlp(const Tensor& x, const MLPWeights& w) {
    LLM_PROFILE_FUNCTION();

    auto gate_up = linear(x, w.gate_up_proj);
    auto h = swiglu(gate_up);
    return linear(h, w.down_proj);
}

}  // namespace

Tensor transformer_block(const Tensor& x, const Tensor& position_ids,
                         const TransformerBlockWeights& w, const ModelConfig& config,
                         LayerKVCache* cache, int64_t past_len, bool gpu_kv_length) {
    LLM_PROFILE_FUNCTION();

    require_cuda_contiguous_floating(x, "x");
    require_cuda_contiguous(position_ids, "position_ids");

    if (position_ids.dtype() != DType::INT32) {
        throw std::invalid_argument("position_ids must be INT32");
    }
    if (x.shape().size() != 3) {
        throw std::invalid_argument("transformer_block expects x[B,S,C]");
    }
    if (position_ids.shape().size() != 2) {
        throw std::invalid_argument("transformer_block expects position_ids[B,S]");
    }

    const int64_t B = x.size(0);
    const int64_t S = x.size(1);
    const int64_t C = x.size(2);

    if (C != config.hidden_size) {
        throw std::invalid_argument("x hidden size does not match config");
    }
    if (position_ids.size(0) != B || position_ids.size(1) != S) {
        throw std::invalid_argument("position_ids shape must match x batch and sequence");
    }
    if (gpu_kv_length && (cache == nullptr || S != 1)) {
        throw std::invalid_argument("gpu KV length requires a cache and query length 1");
    }

    const DType dtype = x.dtype();

    // Empty sequence: attention rejects Sk==0; nothing to compute.
    if (S == 0) {
        return Tensor(x.shape(), dtype, Device::Cuda);
    }

    auto h = rmsnorm(x, w.input_layernorm, config.rms_norm_eps);
    auto attn =
        self_attention(h, position_ids, w.attention, config, cache, past_len, gpu_kv_length);
    auto [r, h_mlp] = add_rmsnorm(x, attn, w.post_attention_layernorm, config.rms_norm_eps);

    if (const auto* dense = std::get_if<MLPWeights>(&w.mlp)) {
        return add(r, dense_mlp(h_mlp, *dense));
    }
    if (!config.moe) {
        throw std::invalid_argument("moe config is required");
    }
    return add(r, moe(h_mlp, std::get<MoEWeights>(w.mlp), *config.moe));
}

}  // namespace llm
