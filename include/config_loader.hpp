#pragma once

#include <filesystem>

#include "model.hpp"

struct CheckpointConfig {
    ModelConfig model;
    bool tie_word_embeddings = false;
};

CheckpointConfig load_config(const std::filesystem::path& path);
