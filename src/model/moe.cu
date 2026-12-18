#include <limits>
#include <stdexcept>

#include "llm/core/profiler.hpp"
#include "llm/model/model.hpp"
#include "llm/ops/op_checks.hpp"
#include "llm/ops/ops.hpp"

namespace llm {

Tensor moe(const Tensor& x, const MoEWeights& w, const MoEConfig& config) {
    LLM_PROFILE_FUNCTION();

    require_cuda_contiguous_floating(x, "x");
    if (x.shape().size() != 3) {
        throw std::invalid_argument("moe expects x[B,S,C]");
    }

    const int64_t B = x.size(0);
    const int64_t S = x.size(1);
    const int64_t C = x.size(2);
    if (C != w.router.size(1)) {
        throw std::invalid_argument("moe hidden size does not match router");
    }
    if (S == 0 || B == 0) {
        return Tensor(x.shape(), x.dtype(), Device::Cuda);
    }
    if (B > 0 && S > std::numeric_limits<int64_t>::max() / B) {
        throw std::overflow_error("moe token count overflow");
    }

    const int64_t M = B * S;
    const Tensor flat = x.view({M, C});
    const Tensor logits = linear(flat, w.router);
    const RoutingResult route =
        moe_route(logits, config.num_experts_per_tok, config.norm_topk_prob);
    const Tensor gate_up = indexed_linear(flat, w.gate_up_proj, route.expert_ids);
    const Tensor hidden = swiglu(gate_up);
    const Tensor expert_out = indexed_linear(hidden, w.down_proj, route.expert_ids);
    return moe_combine(expert_out, route.weights).view({B, S, C});
}

}  // namespace llm
