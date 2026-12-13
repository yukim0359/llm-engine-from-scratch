#pragma once

#include <filesystem>

#include "llm/model/model.hpp"

namespace llm {

struct CheckpointConfig {
    ModelConfig model;
    bool tie_word_embeddings = false;
};

CheckpointConfig load_config(const std::filesystem::path& path);

}  // namespace llm
