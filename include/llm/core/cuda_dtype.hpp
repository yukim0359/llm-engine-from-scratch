#pragma once

#include <cuda_runtime.h>

#include <stdexcept>

#include "llm/core/types.hpp"

namespace llm {

inline cudaDataType_t to_cuda_dtype(DType dtype) {
    switch (dtype) {
        case DType::FP32:
            return CUDA_R_32F;
        case DType::FP16:
            return CUDA_R_16F;
        case DType::BF16:
            return CUDA_R_16BF;
        case DType::INT32:
            return CUDA_R_32I;
        case DType::INT64:
            return CUDA_R_64I;
    }
    throw std::invalid_argument("unsupported dtype");
}

}  // namespace llm
