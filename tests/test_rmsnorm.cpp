#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "ops.hpp"
#include "test_utils.hpp"

namespace {

template <typename T>
std::vector<double> cpu_rmsnorm(const std::vector<T>& x, const std::vector<T>& weight, int64_t M,
                                int64_t K, float eps) {
    std::vector<double> y(static_cast<size_t>(M * K), 0.0);
    for (int64_t m = 0; m < M; ++m) {
        double sum_sq = 0.0;
        for (int64_t k = 0; k < K; ++k) {
            const double v = static_cast<double>(to_f32(x[static_cast<size_t>(m * K + k)]));
            sum_sq += v * v;
        }
        const double inv_rms = 1.0 / std::sqrt(sum_sq / static_cast<double>(K) + eps);
        for (int64_t k = 0; k < K; ++k) {
            const double v = static_cast<double>(to_f32(x[static_cast<size_t>(m * K + k)]));
            const double w = static_cast<double>(to_f32(weight[static_cast<size_t>(k)]));
            y[static_cast<size_t>(m * K + k)] = v * inv_rms * w;
        }
    }
    return y;
}

template <typename T>
void run_case(std::vector<int64_t> x_shape, uint32_t seed = 0, float eps = 1e-6f) {
    SCOPED_TRACE(::testing::PrintToString(x_shape));

    ASSERT_FALSE(x_shape.empty());
    const int64_t K = x_shape.back();
    size_t x_numel = 1;
    for (int64_t dim : x_shape) {
        x_numel *= static_cast<size_t>(dim);
    }
    const int64_t M = static_cast<int64_t>(x_numel / static_cast<size_t>(K));

    constexpr DType dtype = DTypeTraits<T>::value;
    const auto [atol, rtol] = tolerances(dtype);

    const auto x_host = random_vector<T>(x_numel, seed);
    const auto w_host = random_vector<T>(static_cast<size_t>(K), seed + 1);
    const auto expected = cpu_rmsnorm(x_host, w_host, M, K, eps);

    auto shape = x_shape;
    Tensor x = Tensor::from_host(std::move(x_shape), x_host, Device::Cuda);
    Tensor w = Tensor::from_host({K}, w_host, Device::Cuda);
    Tensor y = rmsnorm(x, w, eps);

    ASSERT_EQ(y.shape(), shape);
    ASSERT_EQ(y.dtype(), dtype);
    ASSERT_EQ(y.device(), Device::Cuda);

    const auto actual = y.to_host<T>();
    ASSERT_EQ(actual.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_NEAR(to_f32(actual[i]), expected[i], atol + rtol * std::abs(expected[i]))
            << "index = " << i;
    }
}

}  // namespace

template <typename T>
class RmsNormTest : public ::testing::Test {};

using RmsNormTypes = ::testing::Types<float, __half, __nv_bfloat16>;
TYPED_TEST_SUITE(RmsNormTest, RmsNormTypes);

TYPED_TEST(RmsNormTest, Small) {
    run_case<TypeParam>({3, 7});
}

TYPED_TEST(RmsNormTest, UnalignedHiddenSize) {
    run_case<TypeParam>({3, 33});
    run_case<TypeParam>({3, 257});
}

TYPED_TEST(RmsNormTest, Decode) {
    run_case<TypeParam>({1, 4096});
}

TYPED_TEST(RmsNormTest, Prefill) {
    run_case<TypeParam>({32, 4096});
}

TYPED_TEST(RmsNormTest, BatchedInput) {
    run_case<TypeParam>({2, 3, 128});
}

TYPED_TEST(RmsNormTest, EmptyInput) {
    run_case<TypeParam>({0, 128});
}

TYPED_TEST(RmsNormTest, AllZeros) {
    constexpr DType dtype = DTypeTraits<TypeParam>::value;
    const auto [atol, rtol] = tolerances(dtype);

    const std::vector<TypeParam> x_host(16, from_f32<TypeParam>(0.f));
    const auto w_host = random_vector<TypeParam>(16, 1);
    const auto expected = cpu_rmsnorm(x_host, w_host, 1, 16, 1e-6f);

    Tensor x = Tensor::from_host({1, 16}, x_host, Device::Cuda);
    Tensor w = Tensor::from_host({16}, w_host, Device::Cuda);
    const auto actual = rmsnorm(x, w).to_host<TypeParam>();

    ASSERT_EQ(actual.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_NEAR(to_f32(actual[i]), expected[i], atol + rtol * std::abs(expected[i]))
            << "index = " << i;
    }
}

TEST(RmsNormErrorTest, WeightShapeMismatch) {
    Tensor x({3, 4}, DType::FP32, Device::Cuda);
    Tensor w({5}, DType::FP32, Device::Cuda);
    EXPECT_THROW(rmsnorm(x, w), std::invalid_argument);
}

TEST(RmsNormErrorTest, WeightRankMismatch) {
    Tensor x({3, 4}, DType::FP32, Device::Cuda);
    Tensor w({1, 4}, DType::FP32, Device::Cuda);
    EXPECT_THROW(rmsnorm(x, w), std::invalid_argument);
}

TEST(RmsNormErrorTest, DTypeMismatch) {
    Tensor x({3, 4}, DType::FP32, Device::Cuda);
    Tensor w({4}, DType::FP16, Device::Cuda);
    EXPECT_THROW(rmsnorm(x, w), std::invalid_argument);
}

TEST(RmsNormErrorTest, DeviceMismatch) {
    Tensor x({3, 4}, DType::FP32, Device::Cpu);
    Tensor w({4}, DType::FP32, Device::Cuda);
    EXPECT_THROW(rmsnorm(x, w), std::invalid_argument);
}

TEST(RmsNormErrorTest, NonContiguous) {
    Tensor w({4}, DType::FP32, Device::Cuda);
    auto xt = Tensor({4, 3}, DType::FP32, Device::Cuda).transpose(0, 1);

    ASSERT_FALSE(xt.is_contiguous());
    ASSERT_EQ(xt.shape(), (std::vector<int64_t>{3, 4}));
    EXPECT_THROW(rmsnorm(xt, w), std::invalid_argument);
}

TEST(RmsNormErrorTest, ZeroK) {
    Tensor x({3, 0}, DType::FP32, Device::Cuda);
    Tensor w({0}, DType::FP32, Device::Cuda);
    EXPECT_THROW(rmsnorm(x, w), std::invalid_argument);
}

TEST(RmsNormErrorTest, InvalidEps) {
    Tensor x({3, 4}, DType::FP32, Device::Cuda);
    Tensor w({4}, DType::FP32, Device::Cuda);

    EXPECT_THROW(rmsnorm(x, w, 0.f), std::invalid_argument);
    EXPECT_THROW(rmsnorm(x, w, -1e-6f), std::invalid_argument);
    EXPECT_THROW(rmsnorm(x, w, std::numeric_limits<float>::quiet_NaN()), std::invalid_argument);
    EXPECT_THROW(rmsnorm(x, w, std::numeric_limits<float>::infinity()), std::invalid_argument);
}
