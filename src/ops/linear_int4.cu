#include "llm/core/profiler.hpp"
#include "llm/ops/ops.hpp"

namespace llm {

Tensor linear(const Tensor& x, const Int4Weight& weight, const Tensor* bias) {
    LLM_PROFILE_FUNCTION();
    const Tensor dense = dequantize_int4(weight, x.dtype());
    return linear(x, dense, bias);
}

}  // namespace llm
