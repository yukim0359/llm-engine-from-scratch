#include <stdexcept>

#include "llm/core/types.hpp"

namespace llm {

size_t dtype_nbytes(DType dtype) {
    switch (dtype) {
        case DType::FP32:
        case DType::INT32:
            return 4;
        case DType::INT64:
            return 8;
        case DType::FP16:
        case DType::BF16:
            return 2;
    }
    throw std::invalid_argument("unknown dtype");
}

}  // namespace llm
