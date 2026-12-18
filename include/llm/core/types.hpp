#pragma once

#include <cstddef>

namespace llm {

enum class Device { Cpu, Cuda };

enum class DType { FP32, FP16, BF16, INT32, INT64 };

inline bool is_float_dtype(DType dtype) noexcept {
    return dtype == DType::FP32 || dtype == DType::FP16 || dtype == DType::BF16;
}

size_t dtype_nbytes(DType dtype);

}  // namespace llm
