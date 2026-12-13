#pragma once

#include <stdexcept>
#include <string>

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

}  // namespace llm
