#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "llm/core/tensor.hpp"

using namespace llm;

namespace test_st {

namespace fs = std::filesystem;

struct HostTensor {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<char> bytes;
};

inline void write_u64_le(std::ostream& out, uint64_t value) {
    char buf[8];
    for (int i = 0; i < 8; ++i) {
        buf[i] = static_cast<char>((value >> (8 * i)) & 0xff);
    }
    out.write(buf, 8);
}

inline void write_raw_safetensors_at(const fs::path& path, const std::string& header,
                                     const std::vector<char>& data = {}) {
    std::ofstream out(path, std::ios::binary);
    write_u64_le(out, header.size());
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    if (!data.empty()) {
        out.write(data.data(), static_cast<std::streamsize>(data.size()));
    }
    out.close();
    if (!out) {
        throw std::runtime_error("failed to write test file");
    }
}

inline fs::path write_raw_safetensors(const std::string& filename, const std::string& header,
                                      const std::vector<char>& data = {}) {
    const auto path = fs::temp_directory_path() / filename;
    write_raw_safetensors_at(path, header, data);
    return path;
}

inline void write_safetensors_at(const fs::path& path, const std::vector<HostTensor>& tensors) {
    nlohmann::json header = nlohmann::json::object();
    uint64_t offset = 0;
    std::vector<char> data;
    for (const auto& t : tensors) {
        const uint64_t nbytes = t.bytes.size();
        header[t.name] = {
            {"dtype", t.dtype},
            {"shape", t.shape},
            {"data_offsets", {offset, offset + nbytes}},
        };
        data.insert(data.end(), t.bytes.begin(), t.bytes.end());
        offset += nbytes;
    }
    write_raw_safetensors_at(path, header.dump(), data);
}

inline fs::path write_safetensors(const std::string& filename,
                                  const std::vector<HostTensor>& tensors) {
    const auto path = fs::temp_directory_path() / filename;
    write_safetensors_at(path, tensors);
    return path;
}

template <typename T>
HostTensor make_host_tensor(const std::string& name, std::vector<int64_t> shape,
                            const std::vector<T>& values) {
    std::string dtype;
    if constexpr (std::is_same_v<T, float>) {
        dtype = "F32";
    } else if constexpr (std::is_same_v<T, __half>) {
        dtype = "F16";
    } else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        dtype = "BF16";
    } else if constexpr (std::is_same_v<T, int32_t>) {
        dtype = "I32";
    } else if constexpr (std::is_same_v<T, int64_t>) {
        dtype = "I64";
    } else {
        static_assert(!std::is_same_v<T, T>, "unsupported dtype");
    }

    HostTensor t{name, std::move(dtype), std::move(shape),
                 std::vector<char>(values.size() * sizeof(T))};
    if (!t.bytes.empty()) {
        std::memcpy(t.bytes.data(), values.data(), t.bytes.size());
    }
    return t;
}

template <typename T>
HostTensor host_tensor_from_cuda(const std::string& name, const Tensor& tensor) {
    return make_host_tensor(name, tensor.shape(), tensor.to_host<T>());
}

}  // namespace test_st
