#include <cstdlib>
#include <new>

#include "cuda_check.hpp"
#include "storage.hpp"

namespace llm {

Storage::Storage(size_t nbytes, Device device) : nbytes_(nbytes), device_(device) {
    if (nbytes_ == 0) {
        return;
    }

    if (device_ == Device::Cuda) {
        check_cuda(cudaMalloc(&data_, nbytes_), "cudaMalloc");
    } else {
        data_ = std::malloc(nbytes_);
        if (data_ == nullptr) {
            throw std::bad_alloc();
        }
    }
}

Storage::~Storage() {
    if (data_ == nullptr) {
        return;
    }

    if (device_ == Device::Cuda) {
        cudaFree(data_);
    } else {
        std::free(data_);
    }
}

}  // namespace llm
