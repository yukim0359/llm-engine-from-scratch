#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <stdexcept>

#include "llm/core/types.hpp"

namespace llm {

template <typename F>
auto dispatch_float(DType dtype, F&& f) {
    switch (dtype) {
        case DType::FP32:
            return f.template operator()<float>();
        case DType::FP16:
            return f.template operator()<__half>();
        case DType::BF16:
            return f.template operator()<__nv_bfloat16>();
        default:
            throw std::invalid_argument("unsupported floating-point dtype");
    }
}

template <typename F>
auto dispatch_dtype(DType dtype, F&& f) {
    switch (dtype) {
        case DType::FP32:
            return f.template operator()<float>();
        case DType::FP16:
            return f.template operator()<__half>();
        case DType::BF16:
            return f.template operator()<__nv_bfloat16>();
        case DType::INT32:
            return f.template operator()<int32_t>();
        case DType::INT64:
            return f.template operator()<int64_t>();
        default:
            throw std::invalid_argument("unsupported dtype");
    }
}

}  // namespace llm
