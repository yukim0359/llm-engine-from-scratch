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

TEST(TensorTest, ShallowCopy) {
    Tensor x({3, 4}, DType::FP32, Device::Cpu);
    Tensor y = x;

    EXPECT_EQ(x.data(), y.data());
    EXPECT_EQ(x.shape(), y.shape());
    EXPECT_EQ(x.numel(), y.numel());
}

TEST(TensorTest, SharedStorageLifetime) {
    Tensor y;

    {
        auto x = Tensor::from_host({3}, std::vector<float>{1, 2, 3}, Device::Cpu);
        y = x;
    }

    EXPECT_EQ(y.to_host<float>(), (std::vector<float>{1, 2, 3}));
}
