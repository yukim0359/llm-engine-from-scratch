#include <cstdlib>
#include <new>

#include "llm/core/cuda_check.hpp"
#include "llm/core/cuda_context.hpp"
#include "llm/core/profiler.hpp"
#include "llm/core/storage.hpp"

namespace llm {

Storage::Storage(size_t nbytes, Device device) : nbytes_(nbytes), device_(device) {
    LLM_PROFILE_SCOPE("Storage::ctor");

    if (nbytes_ == 0) {
        return;
    }

    if (device_ == Device::Cuda) {
        check_cuda(cudaMallocAsync(&data_, nbytes_, get_cuda_context().stream()),
                   "cudaMallocAsync");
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
        cudaFreeAsync(data_, get_cuda_context().stream());
    } else {
        std::free(data_);
    }
}

}  // namespace llm
