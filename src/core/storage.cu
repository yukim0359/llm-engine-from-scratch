#include <cstdlib>
#include <new>

#include "llm/core/cuda_check.hpp"
#include "llm/core/profiler.hpp"
#include "llm/core/storage.hpp"

namespace llm {

Storage::Storage(size_t nbytes, Device device) : nbytes_(nbytes), device_(device) {
    LLM_PROFILE_SCOPE("Storage::ctor");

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
    LLM_PROFILE_SCOPE("Storage::dtor");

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
