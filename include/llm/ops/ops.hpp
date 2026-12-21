#pragma once

#include <utility>

#include "llm/core/quantized_weight.hpp"
#include "llm/core/tensor.hpp"

namespace llm {

// TODO: drop this cap and decide from the real limits.
// FlashDecoding: split count, grid dimensions, and merge shared memory.
// Generic decode: shared memory for the full score row.
inline constexpr int64_t kDecodeAttentionMaxSeqLen = 65536;

// y = x @ W^T (+ b). weight is [N, K] (PyTorch nn.Linear). nullptr bias skips the add.
// FP32 / FP16 / BF16; cuBLASLt matmul with FP32 accumulate; bias fused via EPILOGUE_BIAS.
Tensor linear(const Tensor& x, const Tensor& weight, const Tensor* bias = nullptr);

// Dequantize to x.dtype(), then the dense linear above.
Tensor linear(const Tensor& x, const Int4Weight& weight, const Tensor* bias = nullptr);

// Dispatches on the dense or INT4 alternative. The choice is made on the host.
Tensor linear(const Tensor& x, const LinearWeight& weight, const Tensor* bias = nullptr);

// qzeros packing. V1 stores each zero point minus 1. V2 stores the zero point.
enum class GPTQFormat { V1, V2 };

// Transpose a symmetric GPTQ linear into runtime Int4Weight.
// qweight is INT32 [..., C/8, N], qzeros is INT32 [..., C/group_size, N/8],
// scales is FP16/BF16 [..., C/group_size, N], and g_idx is INT32 [C] or [..., C].
// group_size must be 128. Every decoded zero point must be 8, and g_idx[c] must be
// c / group_size. The check runs at load time.
Int4Weight repack_gptq(const Tensor& qweight, const Tensor& qzeros, const Tensor& scales,
                       const Tensor& g_idx, int64_t group_size, GPTQFormat format);

// Expand signed packed INT4 to a dense [..., N, C] tensor. One thread owns one word.
Tensor dequantize_int4(const Int4Weight& weight, DType dtype);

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
// position_ids, when set, is INT32[B] or INT32[B,1]. K/V then hold the cache capacity,
// and each row attends position_ids[b] + 1 keys. The grid is fixed from that capacity.
// A position outside the K/V extent yields NaN.
Tensor decode_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                        const Tensor* position_ids = nullptr);

// Argmax over the last dimension. Ties keep the smaller index.
// A non-finite value in a row yields -1.
// A short row count splits the vocabulary across CTAs.
// x[..., V] -> x shape without V, INT32.
Tensor argmax_last_dim(const Tensor& x);

// Same reduction as argmax_last_dim, written into an existing INT32 tensor.
// out keeps its address so a captured graph can reuse it as the next input.
void argmax_last_dim_out(const Tensor& x, Tensor& out);

// Top-k expert ids and routing weights for logits[M, E].
// Ties keep the smaller expert index. A non-finite logit returns ids 0..K-1 and NaN weights.
// normalize softmaxes the selected logits only. Otherwise each weight is that
// expert's probability under the full softmax.
struct RoutingResult {
    Tensor expert_ids;  // [M, K], INT32
    Tensor weights;     // [M, K]
};
RoutingResult moe_route(const Tensor& logits, int64_t top_k, bool normalize);

// Selects a weight matrix for each assignment.
// x[M, C] or x[M, K, C], weights[E, N, C], indices[M, K] INT32 -> [M, K, N].
// Rank-2 x is broadcast across K.
// All expert indices must be in [0, E). Index bounds are not checked.
Tensor indexed_linear(const Tensor& x, const Tensor& weights, const Tensor& indices);

// INT4 weights[E, N, C/8] with scales[E, N, C/128]. FP16/BF16 x only.
// One warp owns one assignment's output feature and reads that expert on device.
// Rank-2 x is broadcast across K. Index bounds are not checked.
Tensor indexed_linear(const Tensor& x, const Int4Weight& weights, const Tensor& indices);

// Packs token rows by expert.
// x[M, C], expert_ids[M, K] INT32 -> packed_x[M*K, C].
// expert_offsets[E+1] is the exclusive prefix sum of per-expert counts.
// assignment_to_slot[M, K] maps each assignment to its packed row.
// Expert ids must be in [0, E). Bounds are not checked.
// Order within an expert is unspecified.
struct MoEDispatchResult {
    Tensor packed_x;            // [M*K, C], same dtype as x
    Tensor expert_offsets;      // [E+1], INT32
    Tensor assignment_to_slot;  // [M, K], INT32
};
MoEDispatchResult moe_dispatch(const Tensor& x, const Tensor& expert_ids, int64_t num_experts);

// Grouped GEMM: for each expert, Y_e = X_e @ W_e^T.
// x[A, C], weights[E, N, C], expert_offsets[E+1] INT32 -> [A, N].
// offsets[E] == A. Empty experts (offsets[e] == offsets[e+1]) are allowed.
// FP16/BF16 with FP32 accumulate. C and N must be multiples of 8, and the base
// pointers of x and weights must be 16-byte aligned.
// weights[E, N, C] can be the B operand for dtype. The activation is checked
// by grouped_linear.
bool supports_grouped_linear(const Tensor& weights, DType dtype);
Tensor grouped_linear(const Tensor& x, const Tensor& weights, const Tensor& expert_offsets);

// y[m] = sum_k weights[m, k] * expert_out[m, k]. FP32 accumulate.
// expert_out[M, K, C], weights[M, K] -> [M, C].
Tensor moe_combine(const Tensor& expert_out, const Tensor& weights);

// y[m, c] = sum_k weights[m, k] * expert_out[slot[m, k], c]. FP32 accumulate.
// expert_out[M*K, C], weights[M, K], assignment_to_slot[M, K] INT32 -> [M, C].
// Slots must be in [0, M*K). Bounds are not checked.
Tensor grouped_moe_combine(const Tensor& expert_out, const Tensor& weights,
                           const Tensor& assignment_to_slot);

// Prefill FlashAttention (WMMA + online softmax). FP16/BF16 and D=64/128 only.
Tensor flash_attention(const Tensor& q, const Tensor& k, const Tensor& v, bool causal = true);

}  // namespace llm
