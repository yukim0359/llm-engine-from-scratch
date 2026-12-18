#include <cmath>
#include <cstdint>
#include <stdexcept>

#include "llm/core/profiler.hpp"
#include "llm/ops/op_checks.hpp"
#include "llm/ops/ops.hpp"

namespace llm {

Tensor attention(const Tensor& q, const Tensor& k, const Tensor& v, bool causal) {
    LLM_PROFILE_FUNCTION();

    require_cuda(q, "q");
    require_cuda(k, "k");
    require_cuda(v, "v");
    require_floating(q, "q");
    require_floating(k, "k");
    require_floating(v, "v");

    if (q.dtype() != k.dtype() || q.dtype() != v.dtype()) {
        throw std::invalid_argument("attention dtype mismatch");
    }
    if (q.shape().size() != 4 || k.shape().size() != 4 || v.shape().size() != 4) {
        throw std::invalid_argument("attention expects q/k/v[B,S,H,D]");
    }
    if (k.shape() != v.shape()) {
        throw std::invalid_argument("attention k and v shapes must match");
    }

    const int64_t B = q.size(0);
    const int64_t Sq = q.size(1);
    const int64_t Hq = q.size(2);
    const int64_t D = q.size(3);
    const int64_t Sk = k.size(1);
    const int64_t Hkv = k.size(2);

    if (k.size(0) != B) {
        throw std::invalid_argument("attention batch size mismatch");
    }
    if (k.size(3) != D) {
        throw std::invalid_argument("attention head dim mismatch");
    }
    if (D <= 0) {
        throw std::invalid_argument("attention requires D > 0");
    }
    if (Hq <= 0 || Hkv <= 0) {
        throw std::invalid_argument("attention requires positive head counts");
    }
    if (Hq % Hkv != 0) {
        throw std::invalid_argument("attention requires Hq % Hkv == 0");
    }
    if (Sk <= 0) {
        throw std::invalid_argument("attention requires Sk > 0");
    }
    if (causal && Sq > Sk) {
        throw std::invalid_argument("causal attention requires Sq <= Sk");
    }

    if (B >= 1 && Sq == 1 && Sk > 0 && Sk <= kDecodeAttentionMaxSeqLen) {
        return decode_attention(q, k, v);
    }

    require_contiguous(q, "q");
    require_contiguous(k, "k");
    require_contiguous(v, "v");

    const bool flash_aligned = q.numel() == 0 || (reinterpret_cast<uintptr_t>(q.data()) % 16 == 0 &&
                                                  reinterpret_cast<uintptr_t>(k.data()) % 16 == 0 &&
                                                  reinterpret_cast<uintptr_t>(v.data()) % 16 == 0);
    if (Sq > 1 && (D == 64 || D == 128) && (q.dtype() == DType::FP16 || q.dtype() == DType::BF16) &&
        flash_aligned) {
        return flash_attention(q, k, v, causal);
    }

    const int64_t G = Hq / Hkv;

    Tensor qh;
    Tensor kh;
    Tensor vh;
    {
        LLM_PROFILE_SCOPE("contiguous");
        // [B, S, H, D] -> [B, H, S, D]
        qh = q.transpose(1, 2).contiguous();
        kh = k.transpose(1, 2).contiguous();
        vh = v.transpose(1, 2).contiguous();
    }

    // Pack G query heads that share a KV head into the GEMM M dimension.
    qh = qh.view({B, Hkv, G * Sq, D});

    Tensor scores;
    {
        LLM_PROFILE_SCOPE("matmul");
        scores = matmul(qh, kh, /*transpose_a=*/false, /*transpose_b=*/true,
                        /*alpha=*/1.f / std::sqrt(static_cast<float>(D)));
    }

    // [B, Hkv, G*Sq, Sk] -> [B, Hq, Sq, Sk]
    scores = scores.view({B, Hq, Sq, Sk});

    // Decode (Sq==1) can see the full KV prefix; skip the mask kernel.
    if (causal && Sq > 1) {
        causal_mask_(scores, Sk - Sq);
    }

    auto probs = softmax(scores);
    probs = probs.view({B, Hkv, G * Sq, Sk});

    Tensor out;
    {
        LLM_PROFILE_SCOPE("matmul");
        out = matmul(probs, vh);
    }
    return out.view({B, Hq, Sq, D}).transpose(1, 2).contiguous();
}

}  // namespace llm
