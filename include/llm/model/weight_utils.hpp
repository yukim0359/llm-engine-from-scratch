#pragma once

#include <cstdint>
#include <stdexcept>
#include <variant>
#include <vector>

#include "llm/core/quantized_weight.hpp"
#include "llm/core/tensor.hpp"
#include "llm/ops/op_checks.hpp"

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

// Row-concat dense tensors, or INT4 packed and scale tensors. Kinds cannot be mixed.
inline LinearWeight concat_linear_rows(const std::vector<LinearWeight>& weights) {
    if (weights.empty()) {
        throw std::invalid_argument("concat_linear_rows requires at least one weight");
    }

    if (std::holds_alternative<Tensor>(weights.front())) {
        std::vector<Tensor> dense;
        dense.reserve(weights.size());
        for (const LinearWeight& weight : weights) {
            const auto* tensor = std::get_if<Tensor>(&weight);
            if (tensor == nullptr) {
                throw std::invalid_argument("concat_linear_rows mixed weight kinds");
            }
            dense.push_back(*tensor);
        }
        return concat_rows(dense);
    }

    std::vector<Tensor> packed;
    std::vector<Tensor> scales;
    packed.reserve(weights.size());
    scales.reserve(weights.size());
    const int64_t group_size = std::get<Int4Weight>(weights.front()).group_size;
    for (const LinearWeight& weight : weights) {
        const auto* quantized = std::get_if<Int4Weight>(&weight);
        if (quantized == nullptr) {
            throw std::invalid_argument("concat_linear_rows mixed weight kinds");
        }
        require_int4_weight(*quantized, "weight");
        if (quantized->group_size != group_size) {
            throw std::invalid_argument("concat_linear_rows group size mismatch");
        }
        packed.push_back(quantized->packed);
        scales.push_back(quantized->scales);
    }

    Int4Weight out;
    out.packed = concat_rows(packed);
    out.scales = concat_rows(scales);
    out.group_size = group_size;
    return out;
}

}  // namespace llm
