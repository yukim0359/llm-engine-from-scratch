#pragma once

#include <cstddef>

enum class Device { Cpu, Cuda };

enum class DType { FP32, FP16, BF16, INT32 };

size_t dtype_nbytes(DType dtype);
