#pragma once

#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace llm {

template <typename T>
int checked_int(T value, std::string_view name) {
    if (!std::in_range<int>(value)) {
        throw std::overflow_error(std::string(name) + " does not fit in int");
    }
    return static_cast<int>(value);
}

}  // namespace llm
