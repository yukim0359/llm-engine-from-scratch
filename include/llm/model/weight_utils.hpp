#pragma once

#include <cstdint>
#include <stdexcept>
#include <vector>

#include "llm/core/tensor.hpp"

namespace llm {

// Concatenate 2D tensors along dim 0. Rows must share dtype, device, and size(1).
inline Tensor concat_rows(const std::vector<Tensor>& weights) {
    if (weights.empty()) {
        throw std::invalid_argument("concat_rows requires at least one tensor");
    }

    const Tensor& first = weights.front();
    if (first.shape().size() != 2) {
        throw std::invalid_argument("concat_rows expects rank-2 tensors");
    }

    const int64_t cols = first.size(1);
    const DType dtype = first.dtype();
    const Device device = first.device();

    int64_t total_rows = 0;
    for (const Tensor& w : weights) {
        if (w.shape().size() != 2) {
            throw std::invalid_argument("concat_rows expects rank-2 tensors");
        }
        if (w.size(1) != cols) {
            throw std::invalid_argument("concat_rows column size mismatch");
        }
        if (w.dtype() != dtype) {
            throw std::invalid_argument("concat_rows dtype mismatch");
        }
        if (w.device() != device) {
            throw std::invalid_argument("concat_rows device mismatch");
        }
        if (!w.is_contiguous()) {
            throw std::invalid_argument("concat_rows requires contiguous tensors");
        }
        total_rows += w.size(0);
    }

    Tensor out({total_rows, cols}, dtype, device);
    int64_t offset = 0;
    for (const Tensor& w : weights) {
        const int64_t rows = w.size(0);
        out.narrow(0, offset, rows).copy_(w);
        offset += rows;
    }
    return out;
}

}  // namespace llm
