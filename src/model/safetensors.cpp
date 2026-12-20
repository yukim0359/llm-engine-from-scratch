#include "llm/model/safetensors.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <fstream>
#include <limits>
#include <memory>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "llm/core/cuda_check.hpp"
#include "llm/core/cuda_context.hpp"
#include "llm/core/types.hpp"
#include "llm/model/json_utils.hpp"

namespace llm {

static_assert(std::endian::native == std::endian::little,
              "Safetensors loader requires little-endian");

namespace {

constexpr uint64_t kMaxHeaderBytes = 100ULL * 1024ULL * 1024ULL;

DType parse_dtype(const std::string& dtype) {
    if (dtype == "F32") {
        return DType::FP32;
    }
    if (dtype == "F16") {
        return DType::FP16;
    }
    if (dtype == "BF16") {
        return DType::BF16;
    }
    if (dtype == "I32") {
        return DType::INT32;
    }
    if (dtype == "I64") {
        return DType::INT64;
    }
    throw std::invalid_argument("unsupported dtype: " + dtype);
}

uint64_t checked_numel(const std::vector<int64_t>& shape) {
    if (shape.empty()) {
        throw std::invalid_argument("scalar tensors are not supported");
    }
    uint64_t n = 1;
    for (int64_t dim : shape) {
        if (dim < 0) {
            throw std::invalid_argument("negative tensor shape");
        }
        const uint64_t d = static_cast<uint64_t>(dim);
        if (d != 0 && n > std::numeric_limits<uint64_t>::max() / d) {
            throw std::overflow_error("tensor numel overflow");
        }
        n *= d;
    }
    return n;
}

uint64_t checked_nbytes(uint64_t numel, DType dtype) {
    const uint64_t elem = dtype_nbytes(dtype);
    if (numel != 0 && elem > std::numeric_limits<uint64_t>::max() / numel) {
        throw std::overflow_error("tensor byte size overflow");
    }
    return numel * elem;
}

uint64_t file_size_u64(const std::filesystem::path& path) {
    const auto size = std::filesystem::file_size(path);
    if (static_cast<uintmax_t>(size) > std::numeric_limits<uint64_t>::max()) {
        throw std::overflow_error("file too large");
    }
    return static_cast<uint64_t>(size);
}

std::vector<int64_t> parse_shape(const nlohmann::json& j) {
    if (!j.is_array()) {
        throw std::invalid_argument("shape must be an array");
    }
    std::vector<int64_t> shape;
    shape.reserve(j.size());
    for (const auto& dim : j) {
        shape.push_back(parse_nonnegative_int64(dim));
    }
    return shape;
}

std::vector<uint64_t> parse_data_offsets(const nlohmann::json& j) {
    if (!j.is_array()) {
        throw std::invalid_argument("data_offsets must be an array");
    }
    std::vector<uint64_t> offsets;
    offsets.reserve(j.size());
    for (const auto& offset : j) {
        offsets.push_back(parse_uint64(offset));
    }
    return offsets;
}

// nlohmann::json keeps only the last duplicate key; detect dups during parse.
nlohmann::json parse_header(const std::string& header) {
    std::vector<std::unordered_set<std::string>> keys;

    const auto callback = [&](int, nlohmann::json::parse_event_t event, nlohmann::json& parsed) {
        switch (event) {
            case nlohmann::json::parse_event_t::object_start:
                keys.emplace_back();
                break;
            case nlohmann::json::parse_event_t::key:
                if (!keys.back().insert(parsed.get<std::string>()).second) {
                    throw std::invalid_argument("duplicate JSON key");
                }
                break;
            case nlohmann::json::parse_event_t::object_end:
                keys.pop_back();
                break;
            default:
                break;
        }
        return true;
    };

    return nlohmann::json::parse(header, callback);
}

}  // namespace

SafetensorsFile::SafetensorsFile(const std::filesystem::path& path) : path_(path) {
    const uint64_t file_size = file_size_u64(path_);
    if (file_size < 8) {
        throw std::invalid_argument("safetensors file too small");
    }

    std::ifstream file(path_, std::ios::binary);
    if (!file) {
        throw std::runtime_error("failed to open safetensors: " + path_.string());
    }

    uint64_t header_size = 0;
    file.read(reinterpret_cast<char*>(&header_size), sizeof(header_size));
    if (!file) {
        throw std::runtime_error("failed to read safetensors header size");
    }

    if (header_size > kMaxHeaderBytes) {
        throw std::invalid_argument("safetensors header too large");
    }
    if (header_size > file_size - 8) {
        throw std::invalid_argument("safetensors header exceeds file size");
    }

    std::string header(static_cast<size_t>(header_size), '\0');
    if (header_size != 0 && !file.read(header.data(), static_cast<std::streamsize>(header_size))) {
        throw std::runtime_error("failed to read safetensors header");
    }
    if (header.empty() || header.front() != '{') {
        throw std::invalid_argument("invalid safetensors header");
    }

    nlohmann::json j = parse_header(header);
    if (!j.is_object()) {
        throw std::invalid_argument("safetensors header must be a JSON object");
    }

    data_start_ = 8 + header_size;
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    ranges.reserve(j.size());

    for (auto it = j.begin(); it != j.end(); ++it) {
        const std::string& name = it.key();
        if (name == "__metadata__") {
            continue;
        }

        const auto& entry = it.value();
        if (!entry.is_object()) {
            throw std::invalid_argument("tensor entry must be an object: " + name);
        }

        TensorInfo info;
        info.dtype = parse_dtype(entry.at("dtype").get<std::string>());
        info.shape = parse_shape(entry.at("shape"));

        const auto offsets = parse_data_offsets(entry.at("data_offsets"));
        if (offsets.size() != 2) {
            throw std::invalid_argument("data_offsets must have length 2: " + name);
        }
        info.begin = offsets[0];
        info.end = offsets[1];
        if (info.end < info.begin) {
            throw std::invalid_argument("invalid data_offsets: " + name);
        }

        const uint64_t nbytes = info.end - info.begin;
        const uint64_t expected = checked_nbytes(checked_numel(info.shape), info.dtype);
        if (nbytes != expected) {
            throw std::invalid_argument("tensor byte size mismatch: " + name);
        }

        if (info.end > std::numeric_limits<uint64_t>::max() - data_start_) {
            throw std::overflow_error("tensor data offset overflow: " + name);
        }
        if (data_start_ + info.end > file_size) {
            throw std::invalid_argument("tensor data out of file range: " + name);
        }

        if (nbytes > static_cast<uint64_t>(std::numeric_limits<std::streamsize>::max()) ||
            data_start_ + info.begin >
                static_cast<uint64_t>(std::numeric_limits<std::streamoff>::max())) {
            throw std::overflow_error("tensor does not fit stream offsets: " + name);
        }

        ranges.emplace_back(info.begin, info.end);
        entries_.emplace(name, std::move(info));
    }

    std::sort(ranges.begin(), ranges.end());
    uint64_t cursor = 0;
    for (const auto& [begin, end] : ranges) {
        if (begin < cursor) {
            throw std::invalid_argument("overlapping tensor data ranges");
        }
        if (begin > cursor) {
            throw std::invalid_argument("gap in tensor data ranges");
        }
        cursor = end;
    }
    if (cursor != file_size - data_start_) {
        throw std::invalid_argument("unexpected trailing tensor data");
    }
}

bool SafetensorsFile::contains(const std::string& name) const {
    return entries_.find(name) != entries_.end();
}

Tensor SafetensorsFile::load(const std::string& name) const {
    const auto it = entries_.find(name);
    if (it == entries_.end()) {
        throw std::out_of_range("tensor not found: " + name);
    }
    const TensorInfo& info = it->second;

    const uint64_t nbytes_u64 = info.end - info.begin;
    if (nbytes_u64 > std::numeric_limits<size_t>::max()) {
        throw std::overflow_error("tensor too large for size_t");
    }
    const size_t nbytes = static_cast<size_t>(nbytes_u64);

    std::ifstream file(path_, std::ios::binary);
    if (!file) {
        throw std::runtime_error("failed to open safetensors: " + path_.string());
    }

    file.seekg(static_cast<std::streamoff>(data_start_ + info.begin));
    if (!file) {
        throw std::runtime_error("failed to seek tensor data: " + name);
    }

    std::vector<char> buffer(nbytes);
    if (nbytes != 0 && !file.read(buffer.data(), static_cast<std::streamsize>(nbytes))) {
        throw std::runtime_error("failed to read tensor data: " + name);
    }

    Tensor out(info.shape, info.dtype, Device::Cuda);
    if (nbytes != 0) {
        const cudaStream_t stream = get_cuda_context().stream();
        check_cuda(
            cudaMemcpyAsync(out.data(), buffer.data(), nbytes, cudaMemcpyHostToDevice, stream),
            "load tensor");
        check_cuda(cudaStreamSynchronize(stream), "load tensor synchronize");
    }
    return out;
}

SafetensorsCheckpoint::SafetensorsCheckpoint(const std::filesystem::path& dir) {
    const auto index_path = dir / "model.safetensors.index.json";

    // Unsharded checkpoint.
    if (!std::filesystem::exists(index_path)) {
        single_file_ = std::make_unique<SafetensorsFile>(dir / "model.safetensors");
        return;
    }

    // Sharded checkpoint.
    std::ifstream stream(index_path);
    if (!stream) {
        throw std::runtime_error("Failed to open safetensors index");
    }

    const auto index = nlohmann::json::parse(stream);

    if (!index.contains("weight_map") || !index["weight_map"].is_object() ||
        index["weight_map"].empty()) {
        throw std::runtime_error("Invalid safetensors weight_map");
    }

    for (const auto& [name, value] : index["weight_map"].items()) {
        if (!value.is_string()) {
            throw std::runtime_error("Invalid shard filename");
        }

        const auto filename = value.get<std::string>();
        const std::filesystem::path path(filename);

        if (filename.empty() || path.filename() != path || path.extension() != ".safetensors") {
            throw std::runtime_error("Invalid shard path: " + filename);
        }

        if (!files_.contains(filename)) {
            files_.emplace(filename, std::make_unique<SafetensorsFile>(dir / filename));
        }

        if (!files_.at(filename)->contains(name)) {
            throw std::runtime_error("Weight " + name + " not found in shard " + filename);
        }

        weight_map_.emplace(name, filename);
    }
}

bool SafetensorsCheckpoint::contains(const std::string& name) const {
    if (single_file_) {
        return single_file_->contains(name);
    }
    return weight_map_.find(name) != weight_map_.end();
}

Tensor SafetensorsCheckpoint::load(const std::string& name) const {
    if (single_file_) {
        return single_file_->load(name);
    }

    const auto it = weight_map_.find(name);
    if (it == weight_map_.end()) {
        throw std::out_of_range("Weight not found: " + name);
    }

    return files_.at(it->second)->load(name);
}

}  // namespace llm
