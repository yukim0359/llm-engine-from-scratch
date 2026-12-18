#pragma once

#include <filesystem>

#include "llm/model/model.hpp"

namespace llm {

struct CheckpointConfig {
    ModelConfig model;
    bool tie_word_embeddings = false;
};

CheckpointConfig load_config(const std::filesystem::path& path);

// Replaces eos_token_ids when the file exists and sets eos_token_id.
// A missing file leaves config unchanged.
void apply_generation_config(ModelConfig& config, const std::filesystem::path& path);

}  // namespace llm
