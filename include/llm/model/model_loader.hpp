#pragma once

#include <filesystem>
#include <optional>

#include "llm/core/types.hpp"
#include "llm/model/model.hpp"

namespace llm {

Model load_model(const std::filesystem::path& dir, std::optional<DType> dtype = std::nullopt);

}  // namespace llm
