#include <gtest/gtest.h>

#include <stdexcept>
#include <vector>

#include "tensor.hpp"

TEST(TensorTest, Construction) {
    Tensor t({3, 4}, DType::FP32, Device::Cpu);

    EXPECT_EQ(t.numel(), 12u);
    EXPECT_EQ(t.nbytes(), 48u);
    EXPECT_EQ(t.size(0), 3);
    EXPECT_EQ(t.size(1), 4);
    EXPECT_EQ(t.dtype(), DType::FP32);
    EXPECT_EQ(t.device(), Device::Cpu);
}

TEST(TensorTest, NegativeDimension) {
    EXPECT_THROW(Tensor({3, -1}, DType::FP32, Device::Cpu), std::invalid_argument);
}

TEST(TensorTest, InvalidDimension) {
    Tensor t({3, 4}, DType::FP32, Device::Cpu);

    EXPECT_THROW(t.size(2), std::out_of_range);
    EXPECT_THROW(t.size(-1), std::out_of_range);
}
