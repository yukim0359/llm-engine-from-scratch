#pragma once

#include <utility>

#include "llm/core/tensor.hpp"

namespace llm {

// TODO: drop this cap and decide from the real limits.
// FlashDecoding: split count, grid dimensions, and merge shared memory.
// Generic decode: shared memory for the full score row.
inline constexpr int64_t kDecodeAttentionMaxSeqLen = 65536;

// y = x @ W^T (+ b). weight is [N, K] (PyTorch nn.Linear). nullptr bias skips the add.
// FP32 / FP16 / BF16; cuBLASLt matmul with FP32 accumulate; bias fused via EPILOGUE_BIAS.
Tensor linear(const Tensor& x, const Tensor& weight, const Tensor* bias = nullptr);

// y_i = x_i / sqrt(mean(x^2) + eps) * weight_i over the last dim. FP32 accumulate.
Tensor rmsnorm(const Tensor& x, const Tensor& weight, float eps = 1e-6f);

// residual = x + y; normalized = rmsnorm(residual, weight, eps). Same shape as x/y.
std::pair<Tensor, Tensor> add_rmsnorm(const Tensor& x, const Tensor& y, const Tensor& weight,
                                      float eps = 1e-6f);

// Elementwise ops; same shape/dtype/device; FP32 accumulate.
Tensor add(const Tensor& x, const Tensor& y);
Tensor mul(const Tensor& x, const Tensor& y);
Tensor silu(const Tensor& x);

// y[..., i] = silu(x[..., i]) * x[..., I+i] with I = last_dim/2. Input [..., 2I] -> [..., I].
Tensor swiglu(const Tensor& x);

// Gather weight rows by token ids. ids: INT32 [...], weight: [V, D] -> [..., D].
Tensor embedding(const Tensor& ids, const Tensor& weight);

// Split-half RoPE on x[B,S,H,D] with position_ids[B,S]. D must be positive even.
Tensor rope(const Tensor& x, const Tensor& position_ids, float theta = 10000.f);

// Softmax over the last dim. Numerically stable (subtract max). FP32 accumulate.
Tensor softmax(const Tensor& x);

// Batched matmul on trailing 2 dims. Optional logical transpose and alpha scale.
// FP32 accumulate via cublasGemmStridedBatchedEx; batch dims must match (no broadcast).
Tensor matmul(const Tensor& a, const Tensor& b, bool transpose_a = false, bool transpose_b = false,
              float alpha = 1.f);

// In-place causal mask on scores[B,Hq,Sq,Sk]: key_idx > query_start + query_idx -> -inf.
void causal_mask_(Tensor& scores, int64_t query_start);

// Multi-head / GQA / MQA attention. q[B,Sq,Hq,D], k/v[B,Sk,Hkv,D] -> [B,Sq,Hq,D].
// Decode (Sq==1) uses decode attention; long sequences split KV. Prefill FP16/BF16 D=64/128 uses
// FlashAttention. Decode accepts a batch gap on K/V when [Sk,Hkv,D] itself is packed.
Tensor attention(const Tensor& q, const Tensor& k, const Tensor& v, bool causal = true);

// Decode attention (Sq==1, B>=1). Q is contiguous. K/V [S,H,D] must be packed;
// their batch stride may be wider.
Tensor decode_attention(const Tensor& q, const Tensor& k, const Tensor& v);

// Argmax over the last dimension. Ties keep the smaller index.
// A non-finite value in a row yields -1.
// x[..., V] -> x shape without V, INT32.
Tensor argmax_last_dim(const Tensor& x);

// Prefill FlashAttention (WMMA + online softmax). FP16/BF16 and D=64/128 only.
Tensor flash_attention(const Tensor& q, const Tensor& k, const Tensor& v, bool causal = true);

}  // namespace llm
