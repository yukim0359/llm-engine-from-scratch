#include <stdexcept>

#include "model.hpp"
#include "model_checks.hpp"
#include "op_checks.hpp"
#include "ops.hpp"

Tensor transformer_block(const Tensor& x, const Tensor& position_ids,
                         const TransformerBlockWeights& w, const ModelConfig& config) {
    validate_config(config);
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
    const int64_t Hq = config.num_attention_heads;
    const int64_t Hkv = config.num_key_value_heads;
    const int64_t D = config.head_dim;

    if (C != config.hidden_size) {
        throw std::invalid_argument("x hidden size does not match config");
    }
    if (position_ids.size(0) != B || position_ids.size(1) != S) {
        throw std::invalid_argument("position_ids shape must match x batch and sequence");
    }

    const DType dtype = x.dtype();
    validate_block_weights(w, config, dtype);

    // Empty sequence: attention rejects Sk==0; nothing to compute.
    if (S == 0) {
        return Tensor(x.shape(), dtype, Device::Cuda);
    }

    // Attention block (Pre-Norm).
    auto h = rmsnorm(x, w.input_layernorm, config.rms_norm_eps);

    auto q = linear(h, w.q_proj).view({B, S, Hq, D});
    auto k = linear(h, w.k_proj).view({B, S, Hkv, D});
    auto v = linear(h, w.v_proj).view({B, S, Hkv, D});

    q = rope(q, position_ids, config.rope_theta);
    k = rope(k, position_ids, config.rope_theta);

    auto a = attention(q, k, v, /*causal=*/true);
    a = a.view({B, S, C});
    a = linear(a, w.o_proj);

    auto residual = add(x, a);

    // SwiGLU MLP (Pre-Norm).
    h = rmsnorm(residual, w.post_attention_layernorm, config.rms_norm_eps);
    auto gate = silu(linear(h, w.gate_proj));
    auto up = linear(h, w.up_proj);
    auto mlp = linear(mul(gate, up), w.down_proj);

    return add(residual, mlp);
}
