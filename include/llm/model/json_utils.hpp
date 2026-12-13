#pragma once

#include <cstdint>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace llm {

// Strict non-negative integer parse: rejects floats like 2048.5.
inline uint64_t parse_uint64(const nlohmann::json& j) {
    if (j.is_number_unsigned()) {
        return j.get<uint64_t>();
    }
    if (j.is_number_integer()) {
        const auto value = j.get<int64_t>();
        if (value >= 0) {
            return static_cast<uint64_t>(value);
        }
    }
    throw std::invalid_argument("expected non-negative integer");
}

inline int64_t parse_nonnegative_int64(const nlohmann::json& j) {
    const uint64_t value = parse_uint64(j);
    if (value > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        throw std::invalid_argument("integer exceeds INT64_MAX");
    }
    return static_cast<int64_t>(value);
}

}  // namespace llm
