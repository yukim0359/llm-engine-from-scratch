#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <stdexcept>

#include "types.hpp"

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
