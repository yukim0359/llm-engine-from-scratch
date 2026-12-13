#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

#include "llm/ops/ops.hpp"
#include "test_utils.hpp"

namespace {

template <typename T>
void run_binary(std::vector<int64_t> shape, bool is_add, uint32_t seed = 0) {
    SCOPED_TRACE(::testing::PrintToString(shape));
    SCOPED_TRACE(is_add ? "add" : "mul");

    size_t n = 1;
    for (int64_t dim : shape) {
        n *= static_cast<size_t>(dim);
    }

    constexpr DType dtype = DTypeTraits<T>::value;
    const auto x_host = random_vector<T>(n, seed);
    const auto y_host = random_vector<T>(n, seed + 1);

    std::vector<double> expected(n);
    for (size_t i = 0; i < n; ++i) {
        const double a = to_f32(x_host[i]);
        const double b = to_f32(y_host[i]);
        expected[i] = is_add ? (a + b) : (a * b);
    }

    auto shape_y = shape;
    Tensor x = Tensor::from_host(std::move(shape), x_host, Device::Cuda);
    Tensor y = Tensor::from_host(std::move(shape_y), y_host, Device::Cuda);
    Tensor out = is_add ? add(x, y) : mul(x, y);

    ASSERT_EQ(out.shape(), x.shape());
    ASSERT_EQ(out.dtype(), dtype);
    expect_near_vec(out.to_host<T>(), expected);
}

template <typename T>
void run_silu(std::vector<int64_t> shape, const std::vector<float>& values) {
    SCOPED_TRACE(::testing::PrintToString(shape));

    size_t n = 1;
    for (int64_t dim : shape) {
        n *= static_cast<size_t>(dim);
    }
    ASSERT_EQ(values.size(), n);

    std::vector<T> x_host(n);
    std::vector<double> expected(n);
    for (size_t i = 0; i < n; ++i) {
        x_host[i] = from_f32<T>(values[i]);
        const double v = to_f32(x_host[i]);
        expected[i] = v / (1.0 + std::exp(-v));
    }

    Tensor x = Tensor::from_host(std::move(shape), x_host, Device::Cuda);
    Tensor out = silu(x);
    ASSERT_EQ(out.shape(), x.shape());
    expect_near_vec(out.to_host<T>(), expected);
}

}  // namespace

template <typename T>
class ElementwiseTest : public ::testing::Test {};

using ElementwiseTypes = ::testing::Types<float, __half, __nv_bfloat16>;
TYPED_TEST_SUITE(ElementwiseTest, ElementwiseTypes);

TYPED_TEST(ElementwiseTest, Add) {
    run_binary<TypeParam>({8}, true);
}

TYPED_TEST(ElementwiseTest, Mul) {
    run_binary<TypeParam>({8}, false);
}

TYPED_TEST(ElementwiseTest, Silu) {
    run_silu<TypeParam>({5}, {-2.f, -1.f, 0.f, 1.f, 2.f});
}

TYPED_TEST(ElementwiseTest, MultiDimensional) {
    run_binary<TypeParam>({2, 3, 4}, true);
    run_binary<TypeParam>({2, 3, 4}, false);
    run_silu<TypeParam>({2, 3}, {-1.f, -0.5f, 0.f, 0.5f, 1.f, 1.5f});
}

TYPED_TEST(ElementwiseTest, UnalignedSize) {
    run_binary<TypeParam>({257}, true);
    run_binary<TypeParam>({1025}, false);
}

TYPED_TEST(ElementwiseTest, EmptyInput) {
    run_binary<TypeParam>({0, 4}, true);
    run_binary<TypeParam>({0, 4}, false);

    Tensor x({0, 4}, DTypeTraits<TypeParam>::value, Device::Cuda);
    auto y = silu(x);
    EXPECT_EQ(y.numel(), 0u);
    EXPECT_EQ(y.shape(), x.shape());
}

TEST(ElementwiseTest, AliasedInput) {
    auto x = Tensor::from_host({3}, std::vector<float>{-2.f, 0.f, 3.f}, Device::Cuda);

    EXPECT_EQ(add(x, x).to_host<float>(), (std::vector<float>{-4.f, 0.f, 6.f}));
    EXPECT_EQ(mul(x, x).to_host<float>(), (std::vector<float>{4.f, 0.f, 9.f}));
    EXPECT_EQ(x.to_host<float>(), (std::vector<float>{-2.f, 0.f, 3.f}));
}

TEST(ElementwiseErrorTest, ShapeMismatch) {
    Tensor x({3, 4}, DType::FP32, Device::Cuda);
    Tensor y({4, 3}, DType::FP32, Device::Cuda);
    EXPECT_THROW(add(x, y), std::invalid_argument);
    EXPECT_THROW(mul(x, y), std::invalid_argument);
}

TEST(ElementwiseErrorTest, DTypeMismatch) {
    Tensor x({3, 4}, DType::FP32, Device::Cuda);
    Tensor y({3, 4}, DType::FP16, Device::Cuda);
    EXPECT_THROW(add(x, y), std::invalid_argument);
    EXPECT_THROW(mul(x, y), std::invalid_argument);
}

TEST(ElementwiseErrorTest, DeviceMismatch) {
    Tensor x({3, 4}, DType::FP32, Device::Cpu);
    Tensor y({3, 4}, DType::FP32, Device::Cuda);
    EXPECT_THROW(add(x, y), std::invalid_argument);
    EXPECT_THROW(mul(x, y), std::invalid_argument);
    EXPECT_THROW(silu(x), std::invalid_argument);
}

TEST(ElementwiseErrorTest, NonContiguous) {
    auto xt = Tensor({4, 3}, DType::FP32, Device::Cuda).transpose(0, 1);
    Tensor y({3, 4}, DType::FP32, Device::Cuda);

    ASSERT_FALSE(xt.is_contiguous());
    EXPECT_THROW(add(xt, y), std::invalid_argument);
    EXPECT_THROW(mul(y, xt), std::invalid_argument);
    EXPECT_THROW(silu(xt), std::invalid_argument);
}

TEST(ElementwiseErrorTest, UnsupportedDType) {
    Tensor x({3, 4}, DType::INT32, Device::Cuda);
    Tensor y({3, 4}, DType::INT32, Device::Cuda);
    EXPECT_THROW(add(x, y), std::invalid_argument);
    EXPECT_THROW(mul(x, y), std::invalid_argument);
    EXPECT_THROW(silu(x), std::invalid_argument);
}
