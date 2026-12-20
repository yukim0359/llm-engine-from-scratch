#pragma once

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "llm/core/quantized_weight.hpp"
#include "llm/core/tensor.hpp"

namespace llm {

inline void require_cuda(const Tensor& t, const char* name) {
    if (t.device() != Device::Cuda) {
        throw std::invalid_argument(std::string(name) + " must be CUDA");
    }
}

inline void require_contiguous(const Tensor& t, const char* name) {
    if (!t.is_contiguous()) {
        throw std::invalid_argument(std::string(name) + " must be contiguous");
    }
}

inline void require_floating(const Tensor& t, const char* name) {
    if (!is_float_dtype(t.dtype())) {
        throw std::invalid_argument(std::string(name) + " must be floating-point");
    }
}

inline void require_cuda_contiguous(const Tensor& t, const char* name) {
    require_cuda(t, name);
    require_contiguous(t, name);
}

inline void require_cuda_contiguous_floating(const Tensor& t, const char* name) {
    require_cuda_contiguous(t, name);
    require_floating(t, name);
}

// Runtime Int4Weight: [..., N, C/8] packed INT32 and matching FP16/BF16 scales.
// Leading dimensions may be empty. Group size is the runtime-supported value.
inline void require_int4_weight(const Int4Weight& weight, const char* name) {
    require_cuda_contiguous(weight.packed, name);
    require_cuda_contiguous(weight.scales, name);
    if (weight.packed.dtype() != DType::INT32) {
        throw std::invalid_argument(std::string(name) + " dtype mismatch");
    }
    if (weight.scales.dtype() != DType::FP16 && weight.scales.dtype() != DType::BF16) {
        throw std::invalid_argument(std::string(name) + " scales dtype mismatch");
    }
    if (weight.group_size != kInt4SupportedGroupSize) {
        throw std::invalid_argument(std::string(name) + " group size mismatch");
    }

    const std::vector<int64_t>& packed = weight.packed.shape();
    const std::vector<int64_t>& scales = weight.scales.shape();
    if (packed.size() < 2 || packed.size() != scales.size()) {
        throw std::invalid_argument(std::string(name) + " shape mismatch");
    }
    for (size_t i = 0; i + 1 < packed.size(); ++i) {
        if (packed[i] != scales[i]) {
            throw std::invalid_argument(std::string(name) + " shape mismatch");
        }
    }

    const int64_t rows = packed[packed.size() - 2];
    const int64_t packs = packed.back();
    if (rows <= 0 || packs <= 0 ||
        packs > std::numeric_limits<int64_t>::max() / kInt4ValuesPerWord ||
        (packs * kInt4ValuesPerWord) % weight.group_size != 0) {
        throw std::invalid_argument(std::string(name) + " shape mismatch");
    }
    const int64_t groups = packs * kInt4ValuesPerWord / weight.group_size;
    if (scales.back() != groups) {
        throw std::invalid_argument(std::string(name) + " shape mismatch");
    }
}

}  // namespace llm
