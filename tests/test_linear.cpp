#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

#include "ops.hpp"
#include "test_utils.hpp"

namespace {

template <typename T>
std::vector<double> cpu_linear(const std::vector<T>& x, const std::vector<T>& w,
                               const std::vector<T>* bias, int64_t M, int64_t N, int64_t K) {
    std::vector<double> y(static_cast<size_t>(M * N), 0.0);
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t n = 0; n < N; ++n) {
            double sum = 0.0;
            for (int64_t k = 0; k < K; ++k) {
                sum += static_cast<double>(to_f32(x[static_cast<size_t>(m * K + k)])) *
                       static_cast<double>(to_f32(w[static_cast<size_t>(n * K + k)]));
            }
            if (bias != nullptr) {
                sum += static_cast<double>(to_f32((*bias)[static_cast<size_t>(n)]));
            }
            y[static_cast<size_t>(m * N + n)] = sum;
        }
    }
    return y;
}

template <typename T>
void run_case(std::vector<int64_t> x_shape, int64_t N, bool has_bias, uint32_t seed = 0) {
    SCOPED_TRACE(::testing::PrintToString(x_shape));
    SCOPED_TRACE(N);
    SCOPED_TRACE(has_bias ? "bias" : "no bias");

    ASSERT_FALSE(x_shape.empty());
    const int64_t K = x_shape.back();
    size_t x_numel = 1;
    for (int64_t dim : x_shape) {
        x_numel *= static_cast<size_t>(dim);
    }
    const int64_t M = K == 0 ? 0 : static_cast<int64_t>(x_numel / static_cast<size_t>(K));

    constexpr DType dtype = DTypeTraits<T>::value;
    const auto [atol, rtol] = tolerances(dtype);

    const auto x_host = random_vector<T>(x_numel, seed);
    const auto w_host = random_vector<T>(static_cast<size_t>(N * K), seed + 1);
    const auto b_host = random_vector<T>(static_cast<size_t>(N), seed + 2);

    const auto expected = cpu_linear(x_host, w_host, has_bias ? &b_host : nullptr, M, N, K);

    auto y_shape = x_shape;
    y_shape.back() = N;

    Tensor x = Tensor::from_host(std::move(x_shape), x_host, Device::Cuda);
    Tensor w = Tensor::from_host({N, K}, w_host, Device::Cuda);
    Tensor b;
    if (has_bias) {
        b = Tensor::from_host({N}, b_host, Device::Cuda);
    }

    Tensor y = linear(x, w, has_bias ? &b : nullptr);

    ASSERT_EQ(y.shape(), y_shape);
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
class LinearTest : public ::testing::Test {};

using LinearTypes = ::testing::Types<float, __half, __nv_bfloat16>;
TYPED_TEST_SUITE(LinearTest, LinearTypes);

TYPED_TEST(LinearTest, NonSquare) {
    run_case<TypeParam>({3, 5}, 7, false);
    run_case<TypeParam>({3, 5}, 7, true);
}

TYPED_TEST(LinearTest, Decode) {
    run_case<TypeParam>({1, 128}, 64, false);
    run_case<TypeParam>({1, 128}, 64, true);
}

TYPED_TEST(LinearTest, Prefill) {
    run_case<TypeParam>({32, 64}, 128, false);
    run_case<TypeParam>({32, 64}, 128, true);
}

TYPED_TEST(LinearTest, EmptyInput) {
    run_case<TypeParam>({0, 5}, 7, false);
}

TYPED_TEST(LinearTest, EmptyOutput) {
    run_case<TypeParam>({3, 5}, 0, false);
}

TYPED_TEST(LinearTest, VectorInput) {
    run_case<TypeParam>({4}, 5, false);
    run_case<TypeParam>({4}, 5, true);
}

TYPED_TEST(LinearTest, BatchedInput) {
    run_case<TypeParam>({2, 3, 4}, 5, false);
    run_case<TypeParam>({2, 3, 4}, 5, true);
}

TYPED_TEST(LinearTest, HigherRankInput) {
    run_case<TypeParam>({2, 3, 4, 5}, 7, false);
    run_case<TypeParam>({2, 3, 4, 5}, 7, true);
}

TYPED_TEST(LinearTest, EmptyBatchedInput) {
    run_case<TypeParam>({2, 0, 4}, 5, false);
}

TEST(LinearErrorTest, IncompatibleShape) {
    Tensor x({3, 4}, DType::FP32, Device::Cuda);
    Tensor w({5, 6}, DType::FP32, Device::Cuda);
    EXPECT_THROW(linear(x, w, nullptr), std::invalid_argument);
}

TEST(LinearErrorTest, DTypeMismatch) {
    Tensor x({3, 4}, DType::FP32, Device::Cuda);
    Tensor w({5, 4}, DType::FP16, Device::Cuda);
    EXPECT_THROW(linear(x, w, nullptr), std::invalid_argument);
}

TEST(LinearErrorTest, DeviceMismatch) {
    Tensor x({3, 4}, DType::FP32, Device::Cpu);
    Tensor w({5, 4}, DType::FP32, Device::Cuda);
    EXPECT_THROW(linear(x, w, nullptr), std::invalid_argument);
}

TEST(LinearErrorTest, NonContiguous) {
    Tensor x({3, 4}, DType::FP32, Device::Cuda);
    Tensor w({5, 4}, DType::FP32, Device::Cuda);

    auto xt = Tensor({4, 3}, DType::FP32, Device::Cuda).transpose(0, 1);
    auto wt = Tensor({4, 5}, DType::FP32, Device::Cuda).transpose(0, 1);

    ASSERT_FALSE(xt.is_contiguous());
    ASSERT_FALSE(wt.is_contiguous());

    EXPECT_THROW(linear(xt, w, nullptr), std::invalid_argument);
    EXPECT_THROW(linear(x, wt, nullptr), std::invalid_argument);
}

TEST(LinearErrorTest, InvalidBias) {
    Tensor x({3, 4}, DType::FP32, Device::Cuda);
    Tensor w({5, 4}, DType::FP32, Device::Cuda);
    Tensor wrong_n({6}, DType::FP32, Device::Cuda);
    Tensor wrong_dtype({5}, DType::FP16, Device::Cuda);
    Tensor wrong_device({5}, DType::FP32, Device::Cpu);

    EXPECT_THROW(linear(x, w, &wrong_n), std::invalid_argument);
    EXPECT_THROW(linear(x, w, &wrong_dtype), std::invalid_argument);
    EXPECT_THROW(linear(x, w, &wrong_device), std::invalid_argument);
}

// TODO: when K == 0 is supported, assert zeros (+ optional bias) instead of throw.
TEST(LinearErrorTest, ZeroK) {
    Tensor x({3, 0}, DType::FP32, Device::Cuda);
    Tensor w({7, 0}, DType::FP32, Device::Cuda);
    Tensor b({7}, DType::FP32, Device::Cuda);

    EXPECT_THROW(linear(x, w, nullptr), std::invalid_argument);
    EXPECT_THROW(linear(x, w, &b), std::invalid_argument);
}

TEST(LinearCacheTest, ReusesHeuristic) {
    run_case<float>({8, 32}, 16, true, 0);
    run_case<float>({8, 32}, 16, true, 100);
}
