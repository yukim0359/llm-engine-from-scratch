#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

#include "cuda_check.hpp"

enum class Device { Cpu, Cuda };

enum class DType { FP32, FP16, BF16, INT32 };

size_t dtype_nbytes(DType dtype);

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

class Tensor {
public:
    Tensor() = default;
    Tensor(std::vector<int64_t> shape, DType dtype, Device device);
    ~Tensor();

    Tensor(const Tensor&) = delete;
    Tensor& operator=(const Tensor&) = delete;
    Tensor(Tensor&& other) noexcept;
    Tensor& operator=(Tensor&& other) noexcept;

    template <typename T>
    static Tensor from_host(std::vector<int64_t> shape, const std::vector<T>& host, Device device);

    template <typename T>
    std::vector<T> to_host() const;

    void* data() noexcept { return data_; }
    const void* data() const noexcept { return data_; }

    template <typename T>
    T* data();
    template <typename T>
    const T* data() const;

    const std::vector<int64_t>& shape() const noexcept { return shape_; }
    DType dtype() const noexcept { return dtype_; }
    Device device() const noexcept { return device_; }

    size_t numel() const;
    size_t nbytes() const;
    int64_t size(int dim) const;

private:
    void release() noexcept;

    void* data_ = nullptr;
    std::vector<int64_t> shape_;
    DType dtype_ = DType::FP32;
    Device device_ = Device::Cpu;
};

template <typename T>
T* Tensor::data() {
    if (dtype_ != DTypeTraits<T>::value) {
        throw std::invalid_argument("dtype mismatch");
    }
    return static_cast<T*>(data_);
}

template <typename T>
const T* Tensor::data() const {
    if (dtype_ != DTypeTraits<T>::value) {
        throw std::invalid_argument("dtype mismatch");
    }
    return static_cast<const T*>(data_);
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
        check_cuda(cudaMemcpy(t.data_, host.data(), bytes, cudaMemcpyHostToDevice),
                   "cudaMemcpy H2D");
    } else {
        std::memcpy(t.data_, host.data(), bytes);
    }
    return t;
}

template <typename T>
std::vector<T> Tensor::to_host() const {
    if (dtype_ != DTypeTraits<T>::value) {
        throw std::invalid_argument("to_host dtype does not match requested type");
    }
    std::vector<T> host(numel());
    if (host.empty()) {
        return host;
    }
    if (device_ == Device::Cuda) {
        check_cuda(cudaMemcpy(host.data(), data_, nbytes(), cudaMemcpyDeviceToHost),
                   "cudaMemcpy D2H");
    } else {
        std::memcpy(host.data(), data_, nbytes());
    }
    return host;
}
