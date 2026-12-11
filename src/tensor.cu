#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <utility>

#include "cuda_check.hpp"
#include "tensor.hpp"

size_t dtype_nbytes(DType dtype) {
    switch (dtype) {
        case DType::FP32:
        case DType::INT32:
            return 4;
        case DType::FP16:
        case DType::BF16:
            return 2;
    }
    throw std::invalid_argument("unknown dtype");
}

// TODO: O(rank); could compute once in the constructor and cache.
size_t Tensor::numel() const {
    // TODO: empty shape means uninitialized/moved-from, not a scalar (numel=1).
    if (shape_.empty()) {
        return 0;
    }

    bool has_zero = false;
    for (int64_t s : shape_) {
        if (s < 0) {
            throw std::invalid_argument("negative tensor dimension");
        }
        has_zero |= (s == 0);
    }

    if (has_zero) {
        return 0;
    }

    size_t n = 1;
    for (int64_t s : shape_) {
        if (n > std::numeric_limits<size_t>::max() / static_cast<size_t>(s)) {
            throw std::overflow_error("tensor size overflow");
        }
        n *= static_cast<size_t>(s);
    }
    return n;
}

size_t Tensor::nbytes() const {
    const size_t n = numel();
    const size_t elem_size = dtype_nbytes(dtype_);

    if (n > std::numeric_limits<size_t>::max() / elem_size) {
        throw std::overflow_error("tensor byte size overflow");
    }

    return n * elem_size;
}

int64_t Tensor::size(int dim) const {
    if (dim < 0 || dim >= static_cast<int>(shape_.size())) {
        throw std::out_of_range("tensor dimension out of range");
    }
    return shape_[dim];
}

Tensor::Tensor(std::vector<int64_t> shape, DType dtype, Device device)
    : shape_(std::move(shape)), dtype_(dtype), device_(device) {
    const size_t bytes = nbytes();
    if (bytes == 0) {
        return;
    }
    if (device_ == Device::Cuda) {
        check_cuda(cudaMalloc(&data_, bytes), "cudaMalloc");
    } else {
        data_ = std::malloc(bytes);
        if (data_ == nullptr) {
            throw std::runtime_error("host malloc failed");
        }
    }
}

void Tensor::release() noexcept {
    if (data_ == nullptr) {
        return;
    }
    if (device_ == Device::Cuda) {
        cudaFree(data_);
    } else {
        std::free(data_);
    }
    data_ = nullptr;
}

Tensor::~Tensor() {
    release();
}

Tensor::Tensor(Tensor&& other) noexcept
    : data_(other.data_),
      shape_(std::move(other.shape_)),
      dtype_(other.dtype_),
      device_(other.device_) {
    other.data_ = nullptr;
    other.shape_.clear();
}

Tensor& Tensor::operator=(Tensor&& other) noexcept {
    if (this != &other) {
        release();
        data_ = other.data_;
        shape_ = std::move(other.shape_);
        dtype_ = other.dtype_;
        device_ = other.device_;
        other.data_ = nullptr;
        other.shape_.clear();
    }
    return *this;
}
