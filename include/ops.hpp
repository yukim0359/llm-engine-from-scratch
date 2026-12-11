#pragma once

#include "tensor.hpp"

// y = x @ W^T (+ b). weight is [N, K] (PyTorch nn.Linear). nullptr bias skips the add.
// FP32 / FP16 / BF16; cuBLASLt matmul with FP32 accumulate; bias fused via EPILOGUE_BIAS.
Tensor linear(const Tensor& x, const Tensor& weight, const Tensor* bias = nullptr);
