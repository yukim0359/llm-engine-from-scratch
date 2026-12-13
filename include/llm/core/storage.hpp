#pragma once

#include <cstddef>

#include "llm/core/types.hpp"

namespace llm {

class Storage {
public:
    Storage(size_t nbytes, Device device);
    ~Storage();

    Storage(const Storage&) = delete;
    Storage& operator=(const Storage&) = delete;

    void* data() noexcept { return data_; }
    const void* data() const noexcept { return data_; }
    size_t nbytes() const noexcept { return nbytes_; }
    Device device() const noexcept { return device_; }

private:
    void* data_ = nullptr;
    size_t nbytes_ = 0;
    Device device_ = Device::Cpu;
};

}  // namespace llm
