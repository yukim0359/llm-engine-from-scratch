#include <gtest/gtest.h>

#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

#include "llm/core/tensor.hpp"

using namespace llm;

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
    EXPECT_THROW(t.stride(2), std::out_of_range);
    EXPECT_THROW(t.stride(-1), std::out_of_range);
}

TEST(TensorTest, ShallowCopy) {
    Tensor x({3, 4}, DType::FP32, Device::Cpu);
    Tensor y = x;

    EXPECT_EQ(x.data(), y.data());
    EXPECT_EQ(x.shape(), y.shape());
    EXPECT_EQ(x.strides(), y.strides());
    EXPECT_EQ(x.numel(), y.numel());
}

TEST(TensorTest, Move) {
    Tensor x({2, 3, 4}, DType::FP32, Device::Cpu);
    const auto shape = x.shape();
    const auto strides = x.strides();
    void* data = x.data();

    Tensor y = std::move(x);
    EXPECT_EQ(y.data(), data);
    EXPECT_EQ(y.shape(), shape);
    EXPECT_EQ(y.strides(), strides);
    EXPECT_TRUE(x.strides().empty());
}

TEST(TensorTest, MoveAssignment) {
    Tensor x({2, 3, 4}, DType::FP32, Device::Cpu);
    Tensor y({5, 6}, DType::FP16, Device::Cpu);

    void* data = x.data();

    y = std::move(x);

    EXPECT_EQ(y.data(), data);
    EXPECT_EQ(y.shape(), (std::vector<int64_t>{2, 3, 4}));
    EXPECT_EQ(y.strides(), (std::vector<size_t>{12, 4, 1}));
    EXPECT_EQ(y.numel(), 24u);
    EXPECT_EQ(y.dtype(), DType::FP32);

    EXPECT_EQ(x.data(), nullptr);
    EXPECT_EQ(x.numel(), 0u);
    EXPECT_TRUE(x.shape().empty());
    EXPECT_TRUE(x.strides().empty());
}

TEST(TensorTest, SharedStorageLifetime) {
    Tensor y;

    {
        auto x = Tensor::from_host({2, 3}, std::vector<float>{1, 2, 3, 4, 5, 6}, Device::Cpu);
        y = x;
        EXPECT_EQ(y.strides(), x.strides());
    }

    EXPECT_EQ(y.to_host<float>(), (std::vector<float>{1, 2, 3, 4, 5, 6}));
    EXPECT_EQ(y.strides(), (std::vector<size_t>{3, 1}));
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

TEST(TensorTest, View) {
    const std::vector<float> values{1, 2, 3, 4, 5, 6};
    auto x = Tensor::from_host({2, 3}, values, Device::Cpu);
    auto y = x.view({3, 2});

    EXPECT_EQ(x.shape(), (std::vector<int64_t>{2, 3}));
    EXPECT_EQ(y.shape(), (std::vector<int64_t>{3, 2}));
    EXPECT_EQ(y.numel(), 6u);
    EXPECT_EQ(y.dtype(), x.dtype());
    EXPECT_EQ(y.device(), x.device());
    EXPECT_EQ(y.data(), x.data());
    EXPECT_EQ(y.to_host<float>(), values);
    EXPECT_EQ(x.strides(), (std::vector<size_t>{3, 1}));
    EXPECT_EQ(y.strides(), (std::vector<size_t>{2, 1}));
    EXPECT_TRUE(y.is_contiguous());
}

TEST(TensorTest, ViewLifetime) {
    Tensor y;

    {
        auto x = Tensor::from_host({2, 3}, std::vector<float>{1, 2, 3, 4, 5, 6}, Device::Cpu);
        y = x.view({6});
    }

    EXPECT_EQ(y.shape(), (std::vector<int64_t>{6}));
    EXPECT_EQ(y.to_host<float>(), (std::vector<float>{1, 2, 3, 4, 5, 6}));
}

TEST(TensorTest, InferShape) {
    Tensor x({2, 3, 4}, DType::FP32, Device::Cpu);

    EXPECT_EQ(x.view({2, 3, 4}).shape(), (std::vector<int64_t>{2, 3, 4}));
    EXPECT_EQ(x.view({-1}).shape(), (std::vector<int64_t>{24}));
    EXPECT_EQ(x.view({2, -1, 4}).shape(), (std::vector<int64_t>{2, 3, 4}));
    EXPECT_EQ(x.view({-1, 2}).shape(), (std::vector<int64_t>{12, 2}));
}

TEST(TensorTest, InvalidShape) {
    Tensor x({2, 3, 4}, DType::FP32, Device::Cpu);

    EXPECT_THROW(x.view({2, 3}), std::invalid_argument);
    EXPECT_THROW(x.view({5, -1}), std::invalid_argument);
    EXPECT_THROW(x.view({-1, -1}), std::invalid_argument);
    EXPECT_THROW(x.view({2, -2}), std::invalid_argument);
    EXPECT_THROW(x.view({}), std::invalid_argument);
    EXPECT_THROW(Tensor{}.view({1}), std::invalid_argument);
}

TEST(TensorTest, EmptyTensorView) {
    Tensor x({0, 4}, DType::FP32, Device::Cpu);

    auto y = x.view({0, 2, 2});
    EXPECT_EQ(y.shape(), (std::vector<int64_t>{0, 2, 2}));
    EXPECT_EQ(y.numel(), 0u);
    EXPECT_EQ(x.data(), y.data());

    EXPECT_EQ(x.view({-1}).shape(), (std::vector<int64_t>{0}));
    EXPECT_EQ(x.view({2, -1}).shape(), (std::vector<int64_t>{2, 0}));
    EXPECT_THROW(x.view({0, -1}), std::invalid_argument);
}

TEST(TensorTest, Reshape) {
    auto x = Tensor::from_host({3, 4}, std::vector<float>(12, 1.0f), Device::Cpu);
    auto y = x.reshape({2, 6});
    auto z = x.reshape({-1, 2});

    EXPECT_EQ(y.shape(), (std::vector<int64_t>{2, 6}));
    EXPECT_EQ(z.shape(), (std::vector<int64_t>{6, 2}));
    EXPECT_EQ(x.data(), y.data());
    EXPECT_EQ(x.data(), z.data());
}

TEST(TensorTest, ContiguousStrides) {
    EXPECT_EQ(Tensor({12}, DType::FP32, Device::Cpu).strides(), (std::vector<size_t>{1}));
    EXPECT_EQ(Tensor({3, 4}, DType::FP32, Device::Cpu).strides(), (std::vector<size_t>{4, 1}));
    EXPECT_EQ(Tensor({2, 3, 4}, DType::FP32, Device::Cpu).strides(),
              (std::vector<size_t>{12, 4, 1}));
    EXPECT_EQ(Tensor({2, 32, 128, 64}, DType::FP32, Device::Cpu).strides(),
              (std::vector<size_t>{262144, 8192, 64, 1}));
    EXPECT_EQ(Tensor({2, 3, 4}, DType::FP32, Device::Cpu).stride(1), 4u);
}

TEST(TensorTest, EmptyTensorStrides) {
    Tensor x({3, 0, 4}, DType::FP32, Device::Cpu);
    EXPECT_EQ(x.strides(), (std::vector<size_t>{4, 4, 1}));
    EXPECT_EQ(x.numel(), 0u);
}

TEST(TensorTest, IsContiguous) {
    Tensor x({3, 4}, DType::FP32, Device::Cpu);
    EXPECT_TRUE(x.is_contiguous());
    EXPECT_TRUE(Tensor({0, 4}, DType::FP32, Device::Cpu).is_contiguous());
    EXPECT_FALSE(Tensor{}.is_contiguous());

    EXPECT_FALSE(x.transpose(0, 1).is_contiguous());
    EXPECT_TRUE(Tensor({3, 1, 4}, DType::FP32, Device::Cpu).transpose(0, 1).is_contiguous());
}

TEST(TensorTest, StrideOverflow) {
    constexpr int64_t huge = static_cast<int64_t>(1) << 40;
    EXPECT_THROW(Tensor({0, huge, huge}, DType::FP32, Device::Cpu), std::overflow_error);
}

TEST(TensorTest, Transpose) {
    Tensor x({3, 4}, DType::FP32, Device::Cpu);
    auto y = x.transpose(0, 1);

    EXPECT_EQ(y.shape(), (std::vector<int64_t>{4, 3}));
    EXPECT_EQ(y.strides(), (std::vector<size_t>{1, 4}));
    EXPECT_EQ(y.data(), x.data());
    EXPECT_EQ(y.numel(), x.numel());
    EXPECT_FALSE(y.is_contiguous());
}

TEST(TensorTest, TransposeTwice) {
    Tensor x({2, 3, 4}, DType::FP32, Device::Cpu);
    auto y = x.transpose(0, 2).transpose(0, 2);

    EXPECT_EQ(y.shape(), x.shape());
    EXPECT_EQ(y.strides(), x.strides());
    EXPECT_EQ(y.data(), x.data());
    EXPECT_TRUE(y.is_contiguous());
}

TEST(TensorTest, Permute) {
    Tensor x({2, 3, 4}, DType::FP32, Device::Cpu);
    auto y = x.permute({2, 0, 1});

    EXPECT_EQ(y.shape(), (std::vector<int64_t>{4, 2, 3}));
    EXPECT_EQ(y.strides(), (std::vector<size_t>{1, 12, 4}));
    EXPECT_EQ(y.data(), x.data());
    EXPECT_EQ(y.numel(), x.numel());
    EXPECT_FALSE(y.is_contiguous());
}

TEST(TensorTest, InvalidTranspose) {
    Tensor x({2, 3, 4}, DType::FP32, Device::Cpu);

    EXPECT_THROW(x.transpose(-1, 0), std::out_of_range);
    EXPECT_THROW(x.transpose(0, 3), std::out_of_range);
    EXPECT_THROW(Tensor{}.transpose(0, 1), std::invalid_argument);
}

TEST(TensorTest, InvalidPermute) {
    Tensor x({2, 3, 4}, DType::FP32, Device::Cpu);

    EXPECT_THROW(x.permute({0, 1}), std::invalid_argument);
    EXPECT_THROW(x.permute({0, 1, 1}), std::invalid_argument);
    EXPECT_THROW(x.permute({0, 1, 3}), std::out_of_range);
    EXPECT_THROW(x.permute({-1, 0, 1}), std::out_of_range);
    EXPECT_THROW(Tensor{}.permute({}), std::invalid_argument);
}

TEST(TensorTest, NonContiguousRejected) {
    auto x = Tensor::from_host({2, 3}, std::vector<float>{1, 2, 3, 4, 5, 6}, Device::Cpu);
    auto y = x.transpose(0, 1);

    EXPECT_THROW(y.view({6}), std::invalid_argument);

    // Same device/dtype .to() only shares metadata.
    auto z = y.to(Device::Cpu);
    EXPECT_EQ(z.data(), y.data());
    EXPECT_EQ(z.strides(), y.strides());
}

TEST(TensorTest, ContiguousNoCopy) {
    Tensor x({3, 4}, DType::FP32, Device::Cpu);
    auto y = x.contiguous();

    EXPECT_EQ(y.data(), x.data());
    EXPECT_TRUE(y.is_contiguous());
}

TEST(TensorTest, ContiguousTranspose) {
    auto x = Tensor::from_host({2, 3}, std::vector<float>{0, 1, 2, 3, 4, 5}, Device::Cpu);
    auto y = x.transpose(0, 1);
    auto z = y.contiguous();

    EXPECT_TRUE(z.is_contiguous());
    EXPECT_EQ(z.shape(), (std::vector<int64_t>{3, 2}));
    EXPECT_EQ(z.strides(), (std::vector<size_t>{2, 1}));
    EXPECT_NE(z.data(), x.data());
    EXPECT_EQ(z.to_host<float>(), (std::vector<float>{0, 3, 1, 4, 2, 5}));
}

TEST(TensorTest, ContiguousTransposeCuda) {
    auto x = Tensor::from_host({2, 3}, std::vector<float>{0, 1, 2, 3, 4, 5}, Device::Cuda);
    auto z = x.transpose(0, 1).contiguous();

    EXPECT_EQ(z.device(), Device::Cuda);
    EXPECT_TRUE(z.is_contiguous());
    EXPECT_EQ(z.to_host<float>(), (std::vector<float>{0, 3, 1, 4, 2, 5}));
}

TEST(TensorTest, ContiguousPermute) {
    auto x = Tensor::from_host({2, 3, 4}, std::vector<float>(24), Device::Cpu);
    for (int i = 0; i < 24; ++i) {
        x.data<float>()[static_cast<size_t>(i)] = static_cast<float>(i);
    }

    auto y = x.permute({2, 0, 1}).contiguous();
    EXPECT_TRUE(y.is_contiguous());
    EXPECT_EQ(y.shape(), (std::vector<int64_t>{4, 2, 3}));
    EXPECT_EQ(y.strides(), (std::vector<size_t>{6, 3, 1}));

    // Logical (d2, d0, d1) reads x[d0, d1, d2] = ((d0*3+d1)*4+d2).
    const auto host = y.to_host<float>();
    ASSERT_EQ(host.size(), 24u);
    size_t i = 0;
    for (int d2 = 0; d2 < 4; ++d2) {
        for (int d0 = 0; d0 < 2; ++d0) {
            for (int d1 = 0; d1 < 3; ++d1) {
                EXPECT_EQ(host[i++], static_cast<float>((d0 * 3 + d1) * 4 + d2));
            }
        }
    }
}

TEST(TensorTest, ContiguousEmpty) {
    Tensor x({0, 4}, DType::FP32, Device::Cpu);
    auto y = x.contiguous();

    EXPECT_EQ(y.shape(), x.shape());
    EXPECT_EQ(y.strides(), x.strides());
    EXPECT_EQ(y.numel(), 0u);
    EXPECT_TRUE(y.is_contiguous());
}

TEST(TensorTest, ReshapeNonContiguous) {
    auto x = Tensor::from_host({2, 3}, std::vector<float>{0, 1, 2, 3, 4, 5}, Device::Cpu);
    auto y = x.transpose(0, 1).reshape({6});

    EXPECT_TRUE(y.is_contiguous());
    EXPECT_EQ(y.shape(), (std::vector<int64_t>{6}));
    EXPECT_NE(y.data(), x.data());
    EXPECT_EQ(y.to_host<float>(), (std::vector<float>{0, 3, 1, 4, 2, 5}));
}

TEST(TensorTest, NarrowContiguous) {
    auto x = Tensor::from_host({8}, std::vector<float>{0, 1, 2, 3, 4, 5, 6, 7}, Device::Cpu);
    auto y = x.narrow(0, 3, 4);

    EXPECT_EQ(y.shape(), (std::vector<int64_t>{4}));
    EXPECT_EQ(y.strides(), x.strides());
    EXPECT_TRUE(y.is_contiguous());
    EXPECT_EQ(y.to_host<float>(), (std::vector<float>{3, 4, 5, 6}));
    EXPECT_EQ(static_cast<const char*>(y.data()),
              static_cast<const char*>(x.data()) + 3 * sizeof(float));
}

TEST(TensorTest, NarrowContiguousCuda) {
    auto x = Tensor::from_host({8}, std::vector<float>{0, 1, 2, 3, 4, 5, 6, 7}, Device::Cuda);
    auto y = x.narrow(0, 3, 4);

    EXPECT_EQ(y.device(), Device::Cuda);
    EXPECT_TRUE(y.is_contiguous());
    EXPECT_EQ(y.to_host<float>(), (std::vector<float>{3, 4, 5, 6}));
}

TEST(TensorTest, NarrowNonContiguous) {
    auto x = Tensor::from_host({4, 6}, std::vector<float>(24), Device::Cpu);
    for (int i = 0; i < 24; ++i) {
        x.data<float>()[static_cast<size_t>(i)] = static_cast<float>(i);
    }
    auto y = x.narrow(1, 1, 3);

    EXPECT_EQ(y.shape(), (std::vector<int64_t>{4, 3}));
    EXPECT_EQ(y.strides(), (std::vector<size_t>{6, 1}));
    EXPECT_FALSE(y.is_contiguous());
    EXPECT_EQ(y.to_host<float>(), (std::vector<float>{1, 2, 3, 7, 8, 9, 13, 14, 15, 19, 20, 21}));
    EXPECT_EQ(static_cast<const char*>(y.data()),
              static_cast<const char*>(x.data()) + sizeof(float));
}

TEST(TensorTest, NarrowNonContiguousCuda) {
    std::vector<float> host(24);
    for (int i = 0; i < 24; ++i) {
        host[static_cast<size_t>(i)] = static_cast<float>(i);
    }
    auto x = Tensor::from_host({4, 6}, host, Device::Cuda);
    auto y = x.narrow(1, 1, 3);

    EXPECT_EQ(y.device(), Device::Cuda);
    EXPECT_FALSE(y.is_contiguous());
    EXPECT_EQ(y.to_host<float>(), (std::vector<float>{1, 2, 3, 7, 8, 9, 13, 14, 15, 19, 20, 21}));
}

TEST(TensorTest, NarrowSharedStorage) {
    auto x = Tensor::from_host({4}, std::vector<float>{0, 1, 2, 3}, Device::Cpu);
    auto y = x.narrow(0, 1, 2);

    EXPECT_EQ(y.to_host<float>(), (std::vector<float>{1, 2}));
    EXPECT_EQ(static_cast<const char*>(y.data()),
              static_cast<const char*>(x.data()) + sizeof(float));

    y.data<float>()[0] = 99.f;
    EXPECT_EQ(x.data<float>()[1], 99.f);
}

TEST(TensorTest, NarrowSharedStorageCuda) {
    auto x = Tensor::from_host({4}, std::vector<float>{0, 1, 2, 3}, Device::Cuda);
    auto y = x.narrow(0, 1, 2);

    EXPECT_EQ(y.device(), Device::Cuda);
    EXPECT_EQ(y.to_host<float>(), (std::vector<float>{1, 2}));
    EXPECT_EQ(static_cast<const char*>(y.data()),
              static_cast<const char*>(x.data()) + sizeof(float));
}

TEST(TensorTest, NestedNarrow) {
    auto x = Tensor::from_host({8}, std::vector<float>{0, 1, 2, 3, 4, 5, 6, 7}, Device::Cpu);
    auto y = x.narrow(0, 1, 5).narrow(0, 2, 3);

    EXPECT_EQ(y.shape(), (std::vector<int64_t>{3}));
    EXPECT_EQ(y.to_host<float>(), (std::vector<float>{3, 4, 5}));
    EXPECT_EQ(static_cast<const char*>(y.data()),
              static_cast<const char*>(x.data()) + 3 * sizeof(float));
}

TEST(TensorTest, NestedNarrowCuda) {
    auto x = Tensor::from_host({8}, std::vector<float>{0, 1, 2, 3, 4, 5, 6, 7}, Device::Cuda);
    auto y = x.narrow(0, 1, 5).narrow(0, 2, 3);

    EXPECT_EQ(y.device(), Device::Cuda);
    EXPECT_EQ(y.to_host<float>(), (std::vector<float>{3, 4, 5}));
}

TEST(TensorTest, NarrowThenTranspose) {
    auto x = Tensor::from_host({2, 4}, std::vector<float>{0, 1, 2, 3, 4, 5, 6, 7}, Device::Cpu);
    auto y = x.narrow(1, 1, 2).transpose(0, 1);

    EXPECT_EQ(y.shape(), (std::vector<int64_t>{2, 2}));
    EXPECT_EQ(y.strides(), (std::vector<size_t>{1, 4}));
    EXPECT_FALSE(y.is_contiguous());
    EXPECT_EQ(y.to_host<float>(), (std::vector<float>{1, 5, 2, 6}));
    EXPECT_EQ(static_cast<const char*>(y.data()),
              static_cast<const char*>(x.data()) + sizeof(float));
}

TEST(TensorTest, NarrowThenTransposeCuda) {
    auto x = Tensor::from_host({2, 4}, std::vector<float>{0, 1, 2, 3, 4, 5, 6, 7}, Device::Cuda);
    auto y = x.narrow(1, 1, 2).transpose(0, 1);

    EXPECT_EQ(y.device(), Device::Cuda);
    EXPECT_FALSE(y.is_contiguous());
    EXPECT_EQ(y.to_host<float>(), (std::vector<float>{1, 5, 2, 6}));
}

TEST(TensorTest, TransposeThenNarrow) {
    auto x = Tensor::from_host({3, 4}, std::vector<float>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11},
                               Device::Cpu);
    auto y = x.transpose(0, 1).narrow(1, 1, 2);

    EXPECT_EQ(y.shape(), (std::vector<int64_t>{4, 2}));
    EXPECT_EQ(y.strides(), (std::vector<size_t>{1, 4}));
    EXPECT_EQ(y.to_host<float>(), (std::vector<float>{4, 8, 5, 9, 6, 10, 7, 11}));
}

TEST(TensorTest, TransposeThenNarrowCuda) {
    auto x = Tensor::from_host({3, 4}, std::vector<float>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11},
                               Device::Cuda);
    auto y = x.transpose(0, 1).narrow(1, 1, 2);

    EXPECT_EQ(y.device(), Device::Cuda);
    EXPECT_EQ(y.to_host<float>(), (std::vector<float>{4, 8, 5, 9, 6, 10, 7, 11}));
}

TEST(TensorTest, NarrowThenView) {
    auto x = Tensor::from_host({4, 6}, std::vector<float>(24, 1.0f), Device::Cpu);
    auto y = x.narrow(0, 1, 2);
    auto z = y.view({12});

    EXPECT_TRUE(y.is_contiguous());
    EXPECT_EQ(z.shape(), (std::vector<int64_t>{12}));
    EXPECT_EQ(z.data(), y.data());
    EXPECT_EQ(z.to_host<float>(), y.to_host<float>());
}

TEST(TensorTest, NarrowThenViewCuda) {
    auto x = Tensor::from_host({4, 6}, std::vector<float>(24, 1.0f), Device::Cuda);
    auto y = x.narrow(0, 1, 2);
    auto z = y.view({12});

    EXPECT_EQ(z.device(), Device::Cuda);
    EXPECT_EQ(z.data(), y.data());
    EXPECT_EQ(z.to_host<float>(), y.to_host<float>());
}

TEST(TensorTest, NarrowThenClone) {
    auto x = Tensor::from_host({4, 6}, std::vector<float>(24), Device::Cpu);
    for (int i = 0; i < 24; ++i) {
        x.data<float>()[static_cast<size_t>(i)] = static_cast<float>(i);
    }
    auto y = x.narrow(1, 1, 3);
    auto z = y.clone();

    EXPECT_TRUE(z.is_contiguous());
    EXPECT_NE(z.data(), y.data());
    EXPECT_EQ(z.to_host<float>(), y.to_host<float>());
}

TEST(TensorTest, NarrowThenCloneCuda) {
    std::vector<float> host(24);
    for (int i = 0; i < 24; ++i) {
        host[static_cast<size_t>(i)] = static_cast<float>(i);
    }
    auto x = Tensor::from_host({4, 6}, host, Device::Cuda);
    auto y = x.narrow(1, 1, 3);
    auto z = y.clone();

    EXPECT_EQ(z.device(), Device::Cuda);
    EXPECT_TRUE(z.is_contiguous());
    EXPECT_NE(z.data(), y.data());
    EXPECT_EQ(z.to_host<float>(), y.to_host<float>());
}

TEST(TensorTest, NarrowThenCast) {
    auto x = Tensor::from_host({6}, std::vector<float>{0, 1, 2, 3, 4, 5}, Device::Cpu);
    auto y = x.narrow(0, 1, 3).to(DType::FP16).to(DType::FP32);

    EXPECT_EQ(y.dtype(), DType::FP32);
    EXPECT_EQ(y.to_host<float>(), (std::vector<float>{1, 2, 3}));
}

TEST(TensorTest, NarrowThenCastCuda) {
    auto x = Tensor::from_host({6}, std::vector<float>{0, 1, 2, 3, 4, 5}, Device::Cuda);
    auto y = x.narrow(0, 1, 3).to(DType::FP16).to(DType::FP32);

    EXPECT_EQ(y.device(), Device::Cuda);
    EXPECT_EQ(y.dtype(), DType::FP32);
    EXPECT_EQ(y.to_host<float>(), (std::vector<float>{1, 2, 3}));
}

TEST(TensorTest, EmptyNarrow) {
    Tensor x({4, 6}, DType::FP32, Device::Cpu);
    auto y = x.narrow(1, 2, 0);

    EXPECT_EQ(y.shape(), (std::vector<int64_t>{4, 0}));
    EXPECT_EQ(y.numel(), 0u);
    EXPECT_EQ(y.data(), nullptr);
    EXPECT_TRUE(y.to_host<float>().empty());
}

TEST(TensorTest, EmptyNarrowCuda) {
    Tensor x({4, 6}, DType::FP32, Device::Cuda);
    auto y = x.narrow(1, 2, 0);

    EXPECT_EQ(y.device(), Device::Cuda);
    EXPECT_EQ(y.numel(), 0u);
    EXPECT_EQ(y.data(), nullptr);
}

TEST(TensorTest, InvalidNarrowRange) {
    Tensor x({4, 6}, DType::FP32, Device::Cpu);

    EXPECT_THROW(x.narrow(-1, 0, 1), std::invalid_argument);
    EXPECT_THROW(x.narrow(2, 0, 1), std::invalid_argument);
    EXPECT_THROW(x.narrow(0, -1, 1), std::invalid_argument);
    EXPECT_THROW(x.narrow(0, 0, -1), std::invalid_argument);
    EXPECT_THROW(x.narrow(0, 5, 0), std::invalid_argument);
    EXPECT_THROW(x.narrow(1, 2, 5), std::invalid_argument);
    EXPECT_THROW(Tensor{}.narrow(0, 0, 0), std::invalid_argument);
}

TEST(TensorTest, InvalidNarrowRangeCuda) {
    Tensor x({4, 6}, DType::FP32, Device::Cuda);

    EXPECT_THROW(x.narrow(-1, 0, 1), std::invalid_argument);
    EXPECT_THROW(x.narrow(2, 0, 1), std::invalid_argument);
    EXPECT_THROW(x.narrow(0, -1, 1), std::invalid_argument);
    EXPECT_THROW(x.narrow(0, 0, -1), std::invalid_argument);
    EXPECT_THROW(x.narrow(0, 5, 0), std::invalid_argument);
    EXPECT_THROW(x.narrow(1, 2, 5), std::invalid_argument);
}

TEST(TensorTest, CopyCpuToCpu) {
    auto src = Tensor::from_host({3}, std::vector<float>{1, 2, 3}, Device::Cpu);
    Tensor dst({3}, DType::FP32, Device::Cpu);

    auto& ret = dst.copy_(src);

    EXPECT_EQ(&ret, &dst);
    EXPECT_EQ(dst.to_host<float>(), (std::vector<float>{1, 2, 3}));
}

TEST(TensorTest, CopyCpuToCuda) {
    auto src = Tensor::from_host({3}, std::vector<float>{1, 2, 3}, Device::Cpu);
    Tensor dst({3}, DType::FP32, Device::Cuda);

    dst.copy_(src);

    EXPECT_EQ(dst.device(), Device::Cuda);
    EXPECT_EQ(dst.to_host<float>(), (std::vector<float>{1, 2, 3}));
}

TEST(TensorTest, CopyCudaToCpu) {
    auto src = Tensor::from_host({3}, std::vector<float>{1, 2, 3}, Device::Cuda);
    Tensor dst({3}, DType::FP32, Device::Cpu);

    dst.copy_(src);

    EXPECT_EQ(dst.device(), Device::Cpu);
    EXPECT_EQ(dst.to_host<float>(), (std::vector<float>{1, 2, 3}));
}

TEST(TensorTest, CopyCudaToCuda) {
    auto src = Tensor::from_host({3}, std::vector<float>{1, 2, 3}, Device::Cuda);
    Tensor dst({3}, DType::FP32, Device::Cuda);

    dst.copy_(src);

    EXPECT_EQ(dst.device(), Device::Cuda);
    EXPECT_EQ(dst.to_host<float>(), (std::vector<float>{1, 2, 3}));
}

TEST(TensorTest, CopyIntoNarrow) {
    auto x = Tensor::from_host({5}, std::vector<float>{0, 0, 0, 0, 0}, Device::Cpu);
    auto y = Tensor::from_host({2}, std::vector<float>{10, 20}, Device::Cpu);

    x.narrow(0, 2, 2).copy_(y);

    EXPECT_EQ(x.to_host<float>(), (std::vector<float>{0, 0, 10, 20, 0}));
}

TEST(TensorTest, CopyIntoNarrowCuda) {
    auto x = Tensor::from_host({5}, std::vector<float>{0, 0, 0, 0, 0}, Device::Cuda);
    auto y = Tensor::from_host({2}, std::vector<float>{10, 20}, Device::Cuda);

    x.narrow(0, 2, 2).copy_(y);

    EXPECT_EQ(x.to_host<float>(), (std::vector<float>{0, 0, 10, 20, 0}));
}

TEST(TensorTest, CopyFromNarrow) {
    auto x = Tensor::from_host({5}, std::vector<float>{1, 2, 3, 4, 5}, Device::Cpu);
    Tensor dst({2}, DType::FP32, Device::Cpu);

    dst.copy_(x.narrow(0, 1, 2));

    EXPECT_EQ(dst.to_host<float>(), (std::vector<float>{2, 3}));
}

TEST(TensorTest, CopyFromNarrowCuda) {
    auto x = Tensor::from_host({5}, std::vector<float>{1, 2, 3, 4, 5}, Device::Cuda);
    Tensor dst({2}, DType::FP32, Device::Cuda);

    dst.copy_(x.narrow(0, 1, 2));

    EXPECT_EQ(dst.to_host<float>(), (std::vector<float>{2, 3}));
}

TEST(TensorTest, SelfCopy) {
    auto x = Tensor::from_host({3}, std::vector<float>{1, 2, 3}, Device::Cpu);
    void* ptr = x.data();

    x.copy_(x);

    EXPECT_EQ(x.data(), ptr);
    EXPECT_EQ(x.to_host<float>(), (std::vector<float>{1, 2, 3}));
}

TEST(TensorTest, SelfCopyCuda) {
    auto x = Tensor::from_host({3}, std::vector<float>{1, 2, 3}, Device::Cuda);
    void* ptr = x.data();

    x.copy_(x);

    EXPECT_EQ(x.data(), ptr);
    EXPECT_EQ(x.to_host<float>(), (std::vector<float>{1, 2, 3}));
}

TEST(TensorTest, SharedStorageDisjoint) {
    auto x = Tensor::from_host({6}, std::vector<float>{0, 0, 0, 1, 2, 3}, Device::Cpu);

    x.narrow(0, 0, 3).copy_(x.narrow(0, 3, 3));

    EXPECT_EQ(x.to_host<float>(), (std::vector<float>{1, 2, 3, 1, 2, 3}));
}

TEST(TensorTest, SharedStorageDisjointCuda) {
    auto x = Tensor::from_host({6}, std::vector<float>{0, 0, 0, 1, 2, 3}, Device::Cuda);

    x.narrow(0, 0, 3).copy_(x.narrow(0, 3, 3));

    EXPECT_EQ(x.to_host<float>(), (std::vector<float>{1, 2, 3, 1, 2, 3}));
}

TEST(TensorTest, OverlappingCopy) {
    Tensor x({8}, DType::FP32, Device::Cpu);

    EXPECT_THROW(x.narrow(0, 2, 3).copy_(x.narrow(0, 1, 3)), std::invalid_argument);
}

TEST(TensorTest, OverlappingCopyCuda) {
    Tensor x({8}, DType::FP32, Device::Cuda);

    EXPECT_THROW(x.narrow(0, 2, 3).copy_(x.narrow(0, 1, 3)), std::invalid_argument);
}

TEST(TensorTest, EmptyCopy) {
    Tensor src({0, 4}, DType::FP32, Device::Cpu);
    Tensor dst({0, 4}, DType::FP32, Device::Cpu);

    auto& ret = dst.copy_(src);

    EXPECT_EQ(&ret, &dst);
    EXPECT_EQ(dst.numel(), 0u);
}

TEST(TensorTest, EmptyCopyCuda) {
    Tensor src({0, 4}, DType::FP32, Device::Cuda);
    Tensor dst({0, 4}, DType::FP32, Device::Cuda);

    dst.copy_(src);

    EXPECT_EQ(dst.device(), Device::Cuda);
    EXPECT_EQ(dst.numel(), 0u);
}

TEST(TensorTest, InvalidCopyInput) {
    auto a = Tensor::from_host({2, 3}, std::vector<float>{1, 2, 3, 4, 5, 6}, Device::Cpu);
    auto b = Tensor::from_host({3}, std::vector<float>{1, 2, 3}, Device::Cpu);
    Tensor c({2, 3}, DType::FP16, Device::Cpu);
    auto t = a.transpose(0, 1);

    EXPECT_THROW(a.copy_(b), std::invalid_argument);
    EXPECT_THROW(c.copy_(a), std::invalid_argument);
    EXPECT_THROW(t.copy_(a.transpose(0, 1).contiguous()), std::invalid_argument);

    Tensor dst({3, 2}, DType::FP32, Device::Cpu);
    ASSERT_FALSE(t.is_contiguous());
    EXPECT_THROW(dst.copy_(t), std::invalid_argument);

    EXPECT_THROW(Tensor{}.copy_(a), std::invalid_argument);
    EXPECT_THROW(a.copy_(Tensor{}), std::invalid_argument);
}
