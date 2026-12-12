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

TEST(TensorTest, Clone) {
    auto x = Tensor::from_host({3}, std::vector<float>{1, 2, 3}, Device::Cpu);
    auto y = x.clone();

    EXPECT_NE(x.data(), y.data());
    EXPECT_EQ(x.to_host<float>(), y.to_host<float>());
}

TEST(TensorTest, ToSameDevice) {
    Tensor x({3, 4}, DType::FP32, Device::Cuda);
    auto y = x.to(Device::Cuda);
    EXPECT_EQ(x.data(), y.data());
}

TEST(TensorTest, ToSameDType) {
    Tensor x({3, 4}, DType::FP32, Device::Cuda);
    auto y = x.to(DType::FP32);
    EXPECT_EQ(x.data(), y.data());
}

TEST(TensorTest, ToCuda) {
    auto x = Tensor::from_host({3}, std::vector<float>{1, 2, 3}, Device::Cpu);
    auto y = x.to(Device::Cuda);

    EXPECT_EQ(y.device(), Device::Cuda);
    EXPECT_NE(x.data(), y.data());
    EXPECT_EQ(y.to_host<float>(), (std::vector<float>{1, 2, 3}));
}

TEST(TensorTest, ToCpu) {
    auto x = Tensor::from_host({3}, std::vector<float>{1, 2, 3}, Device::Cuda);
    auto y = x.to(Device::Cpu);

    EXPECT_EQ(y.device(), Device::Cpu);
    EXPECT_NE(x.data(), y.data());
    EXPECT_EQ(y.to_host<float>(), (std::vector<float>{1, 2, 3}));
}

TEST(TensorTest, Cast) {
    auto x = Tensor::from_host({3}, std::vector<float>{1, 2, 3}, Device::Cpu);
    auto y = x.to(DType::FP16);
    EXPECT_EQ(y.dtype(), DType::FP16);
    EXPECT_EQ(y.to(DType::FP32).to_host<float>(), (std::vector<float>{1, 2, 3}));

    auto z = x.to(DType::BF16);
    EXPECT_EQ(z.dtype(), DType::BF16);
    EXPECT_EQ(z.to(DType::FP32).to_host<float>(), (std::vector<float>{1, 2, 3}));
}

TEST(TensorTest, ToDeviceAndDType) {
    auto x = Tensor::from_host({3}, std::vector<float>{1, 2, 3}, Device::Cpu);
    auto y = x.to(Device::Cuda, DType::FP16);

    EXPECT_EQ(y.device(), Device::Cuda);
    EXPECT_EQ(y.dtype(), DType::FP16);
    EXPECT_EQ(y.to(Device::Cpu, DType::FP32).to_host<float>(), (std::vector<float>{1, 2, 3}));
}

TEST(TensorTest, EmptyTensor) {
    Tensor x({0, 4}, DType::FP32, Device::Cpu);
    auto y = x.clone();
    EXPECT_EQ(y.numel(), 0u);
    EXPECT_EQ(y.shape(), x.shape());

    auto z = x.to(Device::Cuda);
    EXPECT_EQ(z.device(), Device::Cuda);
    EXPECT_EQ(z.numel(), 0u);

    auto w = x.to(DType::FP16);
    EXPECT_EQ(w.dtype(), DType::FP16);
    EXPECT_EQ(w.numel(), 0u);
}
