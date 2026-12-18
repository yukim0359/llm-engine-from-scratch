#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "llm/core/storage.hpp"
#include "llm/core/types.hpp"

namespace llm {

template <typename T>
struct DTypeTraits {
    static_assert(sizeof(T) == 0, "unsupported host type for Tensor");
};

template <>
struct DTypeTraits<float> {
    static constexpr DType value = DType::FP32;
};

template <>
struct DTypeTraits<__half> {
    static constexpr DType value = DType::FP16;
};

template <>
struct DTypeTraits<__nv_bfloat16> {
    static constexpr DType value = DType::BF16;
};

template <>
struct DTypeTraits<int32_t> {
    static constexpr DType value = DType::INT32;
};

template <>
struct DTypeTraits<int64_t> {
    static constexpr DType value = DType::INT64;
};

class Tensor {
public:
    Tensor() = default;
    Tensor(std::vector<int64_t> shape, DType dtype, Device device);

    Tensor(const Tensor&) = default;
    Tensor& operator=(const Tensor& other);
    Tensor(Tensor&& other) noexcept;
    Tensor& operator=(Tensor&& other) noexcept;
    ~Tensor() = default;

    template <typename T>
    static Tensor from_host(std::vector<int64_t> shape, const std::vector<T>& host, Device device);

    template <typename T>
    std::vector<T> to_host() const;

    void* data() noexcept {
        if (!storage_ || numel_ == 0) {
            return nullptr;
        }
        return static_cast<char*>(storage_->data()) + storage_offset_ * dtype_nbytes(dtype_);
    }
    const void* data() const noexcept {
        if (!storage_ || numel_ == 0) {
            return nullptr;
        }
        return static_cast<const char*>(storage_->data()) + storage_offset_ * dtype_nbytes(dtype_);
    }

    template <typename T>
    T* data();
    template <typename T>
    const T* data() const;

    const std::vector<int64_t>& shape() const noexcept { return shape_; }
    const std::vector<size_t>& strides() const noexcept { return strides_; }
    DType dtype() const noexcept { return dtype_; }
    Device device() const noexcept { return storage_ ? storage_->device() : Device::Cpu; }

    size_t numel() const noexcept { return numel_; }
    size_t nbytes() const;
    int64_t size(int dim) const;
    size_t stride(int dim) const;
    bool is_contiguous() const noexcept;

    Tensor clone() const;
    Tensor contiguous() const;
    Tensor& copy_(const Tensor& src);
    Tensor view(std::vector<int64_t> shape) const;
    Tensor reshape(std::vector<int64_t> shape) const;
    Tensor transpose(int dim0, int dim1) const;
    Tensor permute(const std::vector<int>& dims) const;
    Tensor narrow(int dim, int64_t start, int64_t length) const;
    Tensor to(Device device) const;
    Tensor to(DType dtype) const;
    Tensor to(Device device, DType dtype) const;

private:
    Tensor copy_to(Device device) const;
    Tensor cast_to(DType dtype) const;

    static void copy_h2d(void* dst, const void* src, size_t nbytes);
    static void copy_d2h(void* dst, const void* src, size_t nbytes);

    std::shared_ptr<Storage> storage_;
    std::vector<int64_t> shape_;
    std::vector<size_t> strides_;
    DType dtype_ = DType::FP32;
    size_t numel_ = 0;
    size_t storage_offset_ = 0;
};

template <typename T>
T* Tensor::data() {
    if (dtype_ != DTypeTraits<T>::value) {
        throw std::invalid_argument("dtype mismatch");
    }
    return static_cast<T*>(data());
}

template <typename T>
const T* Tensor::data() const {
    if (dtype_ != DTypeTraits<T>::value) {
        throw std::invalid_argument("dtype mismatch");
    }
    return static_cast<const T*>(data());
}

template <typename T>
Tensor Tensor::from_host(std::vector<int64_t> shape, const std::vector<T>& host, Device device) {
    Tensor t(std::move(shape), DTypeTraits<T>::value, device);
    if (host.size() != t.numel()) {
        throw std::invalid_argument("host buffer size does not match tensor shape");
    }
    const size_t bytes = t.nbytes();
    if (bytes == 0) {
        return t;
    }
    if (device == Device::Cuda) {
        copy_h2d(t.data(), host.data(), bytes);
    } else {
        std::memcpy(t.data(), host.data(), bytes);
    }
    return t;
}

template <typename T>
std::vector<T> Tensor::to_host() const {
    if (!is_contiguous()) {
        return contiguous().to_host<T>();
    }
    if (dtype_ != DTypeTraits<T>::value) {
        throw std::invalid_argument("to_host dtype does not match requested type");
    }
    std::vector<T> host(numel());
    if (host.empty()) {
        return host;
    }
    if (device() == Device::Cuda) {
        copy_d2h(host.data(), data(), nbytes());
    } else {
        std::memcpy(host.data(), data(), nbytes());
    }
    return host;
}

}  // namespace llm
