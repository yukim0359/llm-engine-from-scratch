#pragma once

#include <cstdint>
#include <optional>
#include <variant>
#include <vector>

#include "llm/core/quantized_weight.hpp"
#include "llm/core/tensor.hpp"
#include "llm/model/kv_cache.hpp"

namespace llm {

struct MoEConfig {
    int64_t num_experts = 0;
    int64_t num_experts_per_tok = 0;
    int64_t intermediate_size = 0;
    bool norm_topk_prob = false;
};

struct ModelConfig {
    int64_t vocab_size = 0;
    int64_t hidden_size = 0;
    int64_t intermediate_size = 0;
    int64_t num_hidden_layers = 0;
    int64_t num_attention_heads = 0;
    int64_t num_key_value_heads = 0;
    int64_t head_dim = 0;

    float rms_norm_eps = 1e-5f;
    float rope_theta = 10000.f;

    int32_t bos_token_id = -1;
    // Token ids that end generation. Empty means generation does not stop on EOS.
    std::vector<int32_t> eos_token_ids;
    int64_t max_position_embeddings = 0;

    // Qwen3 normalizes each Q and K head before RoPE.
    bool qk_norm = false;

    // Set for an all-MoE model. Dense models leave this empty.
    std::optional<MoEConfig> moe;
};

struct QKNormWeights {
    Tensor q;  // [head_dim]
    Tensor k;  // [head_dim]
};

struct AttentionWeights {
    LinearWeight qkv_proj;  // logical [Hq*D + 2*Hkv*D, C]
    LinearWeight o_proj;    // logical [C, Hq*D]
    std::optional<QKNormWeights> qk_norm;
};

struct MLPWeights {
    LinearWeight gate_up_proj;  // logical [2I, C]
    LinearWeight down_proj;     // logical [C, I]
};

struct MoEWeights {
    Tensor router;        // [E, C]
    Tensor gate_up_proj;  // [E, 2I, C]
    Tensor down_proj;     // [E, C, I]
};

struct TransformerBlockWeights {
    Tensor input_layernorm;
    AttentionWeights attention;

    Tensor post_attention_layernorm;
    std::variant<MLPWeights, MoEWeights> mlp;
};

// x[B,S,C] -> [B,S,C]. Router, expert SwiGLU, and the weighted sum stay on device.
Tensor moe(const Tensor& x, const MoEWeights& w, const MoEConfig& config);

// Pre-Norm Llama-style block: Attention + residual, then SwiGLU MLP or MoE + residual.
// x[B,S,C], position_ids[B,S] -> [B,S,C].
// Optional LayerKVCache writes RoPE'd K/V at past_len.
// The first prefill (past_len==0) attends the contiguous projection.
// Later steps read cache[:, 0, past_len+S). S>1 materializes that view.
// gpu_kv_length writes one new key at position_ids and attends position_ids+1 keys
// in the full-capacity cache. past_len is ignored on that path.
// Requires pre-validated model config and block weights.
Tensor transformer_block(const Tensor& x, const Tensor& position_ids,
                         const TransformerBlockWeights& w, const ModelConfig& config,
                         LayerKVCache* cache = nullptr, int64_t past_len = 0,
                         bool gpu_kv_length = false);

class Model {
public:
    Model(ModelConfig config, Tensor embed_tokens, std::vector<TransformerBlockWeights> layers,
          Tensor norm, LinearWeight lm_head);

    const ModelConfig& config() const noexcept { return config_; }

    KVCache make_kv_cache(int64_t capacity, int64_t batch_size = 1) const;

    // input_ids[B,S] INT32, position_ids[B,S] INT32 -> logits[B,S,vocab]
    // last_token_only: final RMSNorm/LM Head on the last position only -> [B,1,vocab]
    Tensor forward(const Tensor& input_ids, const Tensor& position_ids, KVCache* cache = nullptr,
                   bool last_token_only = false) const;

    // Single-token decode with device-side KV positions.
    // Suitable for CUDA Graph capture.
    // Requires valid position IDs and initialized KV prefixes.
    // Does not update position_ids or cache.length().
    Tensor decode(const Tensor& input_ids, const Tensor& position_ids, KVCache& cache) const;

private:
    void validate_kv_cache(const KVCache& cache) const;
    Tensor compute_logits(const Tensor& x) const;

    ModelConfig config_;
    Tensor embed_tokens_;
    std::vector<TransformerBlockWeights> layers_;
    Tensor norm_;
    LinearWeight lm_head_;
};

}  // namespace llm
