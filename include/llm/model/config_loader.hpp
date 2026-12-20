#pragma once

#include <filesystem>
#include <optional>

#include "llm/model/model.hpp"
#include "llm/ops/ops.hpp"

namespace llm {

// Checkpoint storage format. The runtime model does not keep this after repack.
struct GPTQConfig {
    int64_t group_size = kInt4SupportedGroupSize;
    GPTQFormat format = GPTQFormat::V1;

    bool operator==(const GPTQConfig&) const = default;
};

struct CheckpointConfig {
    ModelConfig model;
    bool tie_word_embeddings = false;
    std::optional<GPTQConfig> gptq;
};

CheckpointConfig load_config(const std::filesystem::path& path);

// Replaces eos_token_ids when the file exists and sets eos_token_id.
// A missing file leaves config unchanged.
void apply_generation_config(ModelConfig& config, const std::filesystem::path& path);

}  // namespace llm
