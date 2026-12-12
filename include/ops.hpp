#pragma once

#include "tensor.hpp"

// y = x @ W^T (+ b). weight is [N, K] (PyTorch nn.Linear). nullptr bias skips the add.
// FP32 / FP16 / BF16; cuBLASLt matmul with FP32 accumulate; bias fused via EPILOGUE_BIAS.
Tensor linear(const Tensor& x, const Tensor& weight, const Tensor* bias = nullptr);

// y_i = x_i / sqrt(mean(x^2) + eps) * weight_i over the last dim. FP32 accumulate.
Tensor rmsnorm(const Tensor& x, const Tensor& weight, float eps = 1e-6f);

// Elementwise ops; same shape/dtype/device; FP32 accumulate.
Tensor add(const Tensor& x, const Tensor& y);
Tensor mul(const Tensor& x, const Tensor& y);
Tensor silu(const Tensor& x);

// Gather weight rows by token ids. ids: INT32 [...], weight: [V, D] -> [..., D].
Tensor embedding(const Tensor& ids, const Tensor& weight);
