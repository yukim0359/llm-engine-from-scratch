#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "llm/core/cuda_check.hpp"
#include "llm/core/cuda_context.hpp"
#include "llm/core/profiler.hpp"
#include "llm/core/storage.hpp"
#include "llm/core/tensor.hpp"

namespace llm {

namespace {

size_t compute_numel(const std::vector<int64_t>& shape) {
    // Empty shape means uninitialized/default, not a scalar (numel=1).
    if (shape.empty()) {
        return 0;
    }

    bool has_zero = false;
    for (int64_t s : shape) {
        if (s < 0) {
            throw std::invalid_argument("negative tensor dimension");
        }
        has_zero |= (s == 0);
    }

    if (has_zero) {
        return 0;
    }

    size_t n = 1;
    for (int64_t s : shape) {
        if (n > std::numeric_limits<size_t>::max() / static_cast<size_t>(s)) {
            throw std::overflow_error("tensor size overflow");
        }
        n *= static_cast<size_t>(s);
    }
    return n;
}

std::vector<int64_t> infer_shape(std::vector<int64_t> shape, size_t numel) {
    if (shape.empty()) {
        throw std::invalid_argument("empty shape is not supported");
    }

    size_t infer_idx = shape.size();

    for (size_t i = 0; i < shape.size(); ++i) {
        if (shape[i] == -1) {
            if (infer_idx != shape.size()) {
                throw std::invalid_argument("only one dimension can be inferred");
            }
            infer_idx = i;
            shape[i] = 1;
        }
    }

    const size_t known = compute_numel(shape);

    if (infer_idx == shape.size()) {
        if (known != numel) {
            throw std::invalid_argument("incompatible shape");
        }
    } else {
        if (known == 0 || numel % known != 0) {
            throw std::invalid_argument("cannot infer dimension");
        }

        const size_t inferred = numel / known;
        if (inferred > static_cast<size_t>(std::numeric_limits<int64_t>::max())) {
            throw std::overflow_error("inferred dimension overflow");
        }

        shape[infer_idx] = static_cast<int64_t>(inferred);
    }

    return shape;
}

std::vector<size_t> compute_contiguous_strides(const std::vector<int64_t>& shape) {
    std::vector<size_t> strides(shape.size());
    size_t stride = 1;

    for (size_t d = shape.size(); d > 0; --d) {
        const size_t i = d - 1;
        strides[i] = stride;

        if (i == 0) {
            break;
        }

        const size_t extent = shape[i] == 0 ? 1 : static_cast<size_t>(shape[i]);

        if (stride > std::numeric_limits<size_t>::max() / extent) {
            throw std::overflow_error("tensor stride overflow");
        }

        stride *= extent;
    }

    return strides;
}

}  // namespace

size_t Tensor::nbytes() const {
    const size_t n = numel_;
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

size_t Tensor::stride(int dim) const {
    if (dim < 0 || dim >= static_cast<int>(strides_.size())) {
        throw std::out_of_range("tensor dimension out of range");
    }
    return strides_[dim];
}

bool Tensor::is_contiguous() const noexcept {
    if (!storage_) {
        return false;
    }

    if (numel_ == 0) {
        return true;
    }

    size_t expected = 1;

    for (size_t d = shape_.size(); d > 0; --d) {
        const size_t i = d - 1;

        if (shape_[i] == 1) {
            continue;
        }

        if (strides_[i] != expected) {
            return false;
        }

        expected *= static_cast<size_t>(shape_[i]);
    }

    return true;
}

Tensor::Tensor(std::vector<int64_t> shape, DType dtype, Device device)
    : shape_(std::move(shape)), dtype_(dtype), numel_(compute_numel(shape_)) {
    strides_ = compute_contiguous_strides(shape_);
    storage_ = std::make_shared<Storage>(nbytes(), device);
}

Tensor& Tensor::operator=(const Tensor& other) {
    if (this != &other) {
        *this = Tensor(other);
    }
    return *this;
}

Tensor::Tensor(Tensor&& other) noexcept
    : storage_(std::move(other.storage_)),
      shape_(std::move(other.shape_)),
      strides_(std::move(other.strides_)),
      dtype_(other.dtype_),
      numel_(other.numel_),
      storage_offset_(other.storage_offset_) {
    other.shape_.clear();
    other.strides_.clear();
    other.numel_ = 0;
    other.storage_offset_ = 0;
}

Tensor& Tensor::operator=(Tensor&& other) noexcept {
    if (this != &other) {
        storage_ = std::move(other.storage_);
        shape_ = std::move(other.shape_);
        strides_ = std::move(other.strides_);
        dtype_ = other.dtype_;
        numel_ = other.numel_;
        storage_offset_ = other.storage_offset_;
        other.shape_.clear();
        other.strides_.clear();
        other.numel_ = 0;
        other.storage_offset_ = 0;
    }
    return *this;
}

void Tensor::copy_h2d(void* dst, const void* src, size_t nbytes) {
    const cudaStream_t stream = get_cuda_context().stream();
    check_cuda(cudaMemcpyAsync(dst, src, nbytes, cudaMemcpyHostToDevice, stream),
               "cudaMemcpyAsync H2D");
    check_cuda(cudaStreamSynchronize(stream), "stream sync after H2D");
}

void Tensor::copy_d2h(void* dst, const void* src, size_t nbytes) {
    const cudaStream_t stream = get_cuda_context().stream();
    check_cuda(cudaMemcpyAsync(dst, src, nbytes, cudaMemcpyDeviceToHost, stream),
               "cudaMemcpyAsync D2H");
    check_cuda(cudaStreamSynchronize(stream), "stream sync after D2H");
}

Tensor Tensor::clone() const {
    if (!storage_) {
        return {};
    }
    if (!is_contiguous()) {
        return contiguous();
    }
    return copy_to(device());
}

Tensor Tensor::view(std::vector<int64_t> shape) const {
    if (!is_contiguous()) {
        throw std::invalid_argument("requires contiguous tensor");
    }

    shape = infer_shape(std::move(shape), numel_);

    Tensor result = *this;
    result.shape_ = std::move(shape);
    result.strides_ = compute_contiguous_strides(result.shape_);
    return result;
}

Tensor Tensor::reshape(std::vector<int64_t> shape) const {
    return contiguous().view(std::move(shape));
}

Tensor Tensor::transpose(int dim0, int dim1) const {
    if (!storage_) {
        throw std::invalid_argument("undefined tensor");
    }

    size(dim0);
    size(dim1);

    Tensor result = *this;
    std::swap(result.shape_[static_cast<size_t>(dim0)], result.shape_[static_cast<size_t>(dim1)]);
    std::swap(result.strides_[static_cast<size_t>(dim0)],
              result.strides_[static_cast<size_t>(dim1)]);
    return result;
}

Tensor Tensor::permute(const std::vector<int>& dims) const {
    if (!storage_) {
        throw std::invalid_argument("undefined tensor");
    }

    const size_t rank = shape_.size();
    if (dims.size() != rank) {
        throw std::invalid_argument("permute rank mismatch");
    }

    std::vector<bool> seen(rank, false);
    Tensor result = *this;

    for (size_t i = 0; i < rank; ++i) {
        const int d = dims[i];
        if (d < 0 || static_cast<size_t>(d) >= rank) {
            throw std::out_of_range("invalid permute dimension");
        }
        if (seen[static_cast<size_t>(d)]) {
            throw std::invalid_argument("duplicate permute dimension");
        }
        seen[static_cast<size_t>(d)] = true;
        result.shape_[i] = shape_[static_cast<size_t>(d)];
        result.strides_[i] = strides_[static_cast<size_t>(d)];
    }

    return result;
}

Tensor Tensor::narrow(int dim, int64_t start, int64_t length) const {
    if (!storage_) {
        throw std::invalid_argument("undefined tensor");
    }

    if (dim < 0 || static_cast<size_t>(dim) >= shape_.size()) {
        throw std::invalid_argument("invalid dimension");
    }

    const int64_t extent = shape_[static_cast<size_t>(dim)];

    if (start < 0 || length < 0 || start > extent || length > extent - start) {
        throw std::invalid_argument("invalid narrow range");
    }

    Tensor out = *this;
    out.shape_[static_cast<size_t>(dim)] = length;
    out.numel_ = compute_numel(out.shape_);

    if (out.numel_ != 0) {
        out.storage_offset_ += static_cast<size_t>(start) * strides_[static_cast<size_t>(dim)];
    }

    return out;
}

Tensor& Tensor::copy_(const Tensor& src) {
    LLM_PROFILE_FUNCTION();

    if (!storage_ || !src.storage_) {
        throw std::invalid_argument("undefined tensor");
    }
    if (shape_ != src.shape_) {
        throw std::invalid_argument("copy_ shape mismatch");
    }
    if (dtype_ != src.dtype_) {
        throw std::invalid_argument("copy_ dtype mismatch");
    }
    if (!is_contiguous() || !src.is_contiguous()) {
        throw std::invalid_argument("copy_ requires contiguous tensors");
    }

    if (numel_ == 0) {
        return *this;
    }

    if (storage_ == src.storage_) {
        if (storage_offset_ == src.storage_offset_) {
            return *this;
        }

        const size_t distance = storage_offset_ > src.storage_offset_
                                    ? storage_offset_ - src.storage_offset_
                                    : src.storage_offset_ - storage_offset_;

        if (distance < numel_) {
            throw std::invalid_argument("copy_ overlapping memory regions");
        }
    }

    const size_t bytes = nbytes();

    if (device() == Device::Cpu) {
        if (src.device() == Device::Cpu) {
            std::memcpy(data(), src.data(), bytes);
        } else {
            copy_d2h(data(), src.data(), bytes);
        }
    } else {
        if (src.device() == Device::Cpu) {
            copy_h2d(data(), src.data(), bytes);
        } else {
            check_cuda(cudaMemcpyAsync(data(), src.data(), bytes, cudaMemcpyDeviceToDevice,
                                       get_cuda_context().stream()),
                       "copy_ D2D");
        }
    }

    return *this;
}

Tensor Tensor::copy_to(Device dst_device) const {
    if (!is_contiguous()) {
        return contiguous().copy_to(dst_device);
    }

    Tensor result(shape_, dtype_, dst_device);
    result.copy_(*this);
    return result;
}

Tensor Tensor::to(Device device) const {
    return to(device, dtype_);
}

Tensor Tensor::to(DType dtype) const {
    return to(device(), dtype);
}

Tensor Tensor::to(Device dst_device, DType dst_dtype) const {
    LLM_PROFILE_FUNCTION();

    if (!storage_) {
        throw std::invalid_argument("undefined tensor");
    }

    if (dst_device == device() && dst_dtype == dtype_) {
        return *this;
    }
    if (dst_dtype == dtype_) {
        return copy_to(dst_device);
    }
    if (dst_device == device()) {
        return cast_to(dst_dtype);
    }
    return cast_to(dst_dtype).copy_to(dst_device);
}

}  // namespace llm
