#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

#include "llm/core/tensor.hpp"

namespace llm {

struct TensorInfo {
    DType dtype = DType::FP32;
    std::vector<int64_t> shape;
    uint64_t begin = 0;
    uint64_t end = 0;
};

class SafetensorsFile {
public:
    explicit SafetensorsFile(const std::filesystem::path& path);

    Tensor load(const std::string& name) const;
    bool contains(const std::string& name) const;

private:
    std::filesystem::path path_;
    uint64_t data_start_ = 0;
    std::unordered_map<std::string, TensorInfo> entries_;
};

}  // namespace llm
