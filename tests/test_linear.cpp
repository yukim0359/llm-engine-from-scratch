#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "ops.hpp"
#include "test_utils.hpp"

namespace {

struct ShapeCase {
    int64_t M;
    int64_t N;
    int64_t K;
    const char* name;
};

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
void run_case(const ShapeCase& shape, bool has_bias, uint32_t seed = 0) {
    SCOPED_TRACE(shape.name);
    SCOPED_TRACE(has_bias ? "bias" : "no bias");

    const int64_t M = shape.M;
    const int64_t N = shape.N;
    const int64_t K = shape.K;
    constexpr DType dtype = DTypeTraits<T>::value;
    const auto [atol, rtol] = tolerances(dtype);

    const auto x_host = random_vector<T>(static_cast<size_t>(M * K), seed);
    const auto w_host = random_vector<T>(static_cast<size_t>(N * K), seed + 1);
    const auto b_host = random_vector<T>(static_cast<size_t>(N), seed + 2);

    const auto expected = cpu_linear(x_host, w_host, has_bias ? &b_host : nullptr, M, N, K);

    Tensor x = Tensor::from_host({M, K}, x_host, Device::Cuda);
    Tensor w = Tensor::from_host({N, K}, w_host, Device::Cuda);
    Tensor b;
    if (has_bias) {
        b = Tensor::from_host({N}, b_host, Device::Cuda);
    }

    Tensor y = linear(x, w, has_bias ? &b : nullptr);

    ASSERT_EQ(y.shape(), (std::vector<int64_t>{M, N}));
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
    run_case<TypeParam>({3, 7, 5, "nonsquare"}, false);
    run_case<TypeParam>({3, 7, 5, "nonsquare"}, true);
}

TYPED_TEST(LinearTest, Decode) {
    run_case<TypeParam>({1, 64, 128, "decode"}, false);
    run_case<TypeParam>({1, 64, 128, "decode"}, true);
}

TYPED_TEST(LinearTest, Prefill) {
    run_case<TypeParam>({32, 128, 64, "prefill"}, false);
    run_case<TypeParam>({32, 128, 64, "prefill"}, true);
}

TYPED_TEST(LinearTest, EmptyInput) {
    run_case<TypeParam>({0, 7, 5, "empty_input"}, false);
}

TYPED_TEST(LinearTest, EmptyOutput) {
    run_case<TypeParam>({3, 0, 5, "empty_output"}, false);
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

    EXPECT_THROW(linear(x.transpose(0, 1), w, nullptr), std::invalid_argument);
    EXPECT_THROW(linear(x, w.transpose(0, 1), nullptr), std::invalid_argument);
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
    run_case<float>({8, 16, 32, "cache_a"}, true, 0);
    run_case<float>({8, 16, 32, "cache_b"}, true, 100);
}
