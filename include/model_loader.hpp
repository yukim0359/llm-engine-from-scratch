#pragma once

#include <filesystem>
#include <optional>

#include "model.hpp"
#include "types.hpp"

namespace llm {

Model load_model(const std::filesystem::path& dir, std::optional<DType> dtype = std::nullopt);

}  // namespace llm
