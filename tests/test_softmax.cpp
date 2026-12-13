#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "llm/ops/ops.hpp"
#include "test_utils.hpp"

namespace {

template <typename T>
std::vector<double> cpu_softmax(const std::vector<T>& x, int64_t M, int64_t K) {
    std::vector<double> y(static_cast<size_t>(M * K));
    for (int64_t m = 0; m < M; ++m) {
        double max_val = -std::numeric_limits<double>::infinity();
        for (int64_t k = 0; k < K; ++k) {
            max_val =
                std::max(max_val, static_cast<double>(to_f32(x[static_cast<size_t>(m * K + k)])));
        }

        double sum = 0.0;
        for (int64_t k = 0; k < K; ++k) {
            const double v =
                std::exp(static_cast<double>(to_f32(x[static_cast<size_t>(m * K + k)])) - max_val);
            y[static_cast<size_t>(m * K + k)] = v;
            sum += v;
        }
        for (int64_t k = 0; k < K; ++k) {
            y[static_cast<size_t>(m * K + k)] /= sum;
        }
    }
    return y;
}

template <typename T>
void run_fixed(const std::vector<int64_t>& shape, const std::vector<T>& x_host) {
    SCOPED_TRACE(::testing::PrintToString(shape));

    ASSERT_FALSE(shape.empty());
    const int64_t K = shape.back();
    ASSERT_GT(K, 0);

    size_t numel = 1;
    for (int64_t dim : shape) {
        numel *= static_cast<size_t>(dim);
    }
    ASSERT_EQ(x_host.size(), numel);
    const int64_t M = static_cast<int64_t>(numel / static_cast<size_t>(K));

    constexpr DType dtype = DTypeTraits<T>::value;
    const auto expected = cpu_softmax(x_host, M, K);

    Tensor x = Tensor::from_host(shape, x_host, Device::Cuda);
    Tensor y = softmax(x);

    ASSERT_EQ(y.shape(), shape);
    ASSERT_EQ(y.dtype(), dtype);
    ASSERT_EQ(y.device(), Device::Cuda);
    expect_near_vec(y.template to_host<T>(), expected);
}

template <typename T>
void run_case(const std::vector<int64_t>& x_shape, uint32_t seed = 0) {
    ASSERT_FALSE(x_shape.empty());
    const int64_t K = x_shape.back();
    ASSERT_GT(K, 0);

    size_t numel = 1;
    for (int64_t dim : x_shape) {
        numel *= static_cast<size_t>(dim);
    }
    run_fixed<T>(x_shape, random_vector<T>(numel, seed));
}

}  // namespace

template <typename T>
class SoftmaxTest : public ::testing::Test {};

using SoftmaxTypes = ::testing::Types<float, __half, __nv_bfloat16>;
TYPED_TEST_SUITE(SoftmaxTest, SoftmaxTypes);

TYPED_TEST(SoftmaxTest, Small) {
    run_case<TypeParam>({3, 7});
}

TYPED_TEST(SoftmaxTest, SingleElement) {
    run_fixed<TypeParam>({4, 1}, {from_f32<TypeParam>(0.f), from_f32<TypeParam>(3.f),
                                  from_f32<TypeParam>(-2.f), from_f32<TypeParam>(100.f)});
}

TYPED_TEST(SoftmaxTest, UnalignedSize) {
    run_case<TypeParam>({3, 257});
}

TYPED_TEST(SoftmaxTest, LargeRow) {
    run_case<TypeParam>({4, 4096});
}

TYPED_TEST(SoftmaxTest, BatchedInput) {
    run_case<TypeParam>({2, 3, 128});
}

TYPED_TEST(SoftmaxTest, UniformInput) {
    constexpr int64_t K = 8;
    std::vector<TypeParam> x_host(static_cast<size_t>(K), from_f32<TypeParam>(2.5f));
    run_fixed<TypeParam>({1, K}, x_host);
}

TYPED_TEST(SoftmaxTest, NumericalStability) {
    run_fixed<TypeParam>({1, 3}, {from_f32<TypeParam>(1000.f), from_f32<TypeParam>(1001.f),
                                  from_f32<TypeParam>(1002.f)});
}

TYPED_TEST(SoftmaxTest, MaskedInput) {
    using T = TypeParam;
    const float inf = std::numeric_limits<float>::infinity();

    const std::vector<T> x_host = {from_f32<T>(1.f), from_f32<T>(2.f), from_f32<T>(-inf),
                                   from_f32<T>(-inf)};
    run_fixed<T>({1, 4}, x_host);

    const auto y = softmax(Tensor::from_host({1, 4}, x_host, Device::Cuda)).template to_host<T>();
    const auto [atol, rtol] = tolerances(DTypeTraits<T>::value);
    constexpr double p0 = 0.2689414213699951;
    constexpr double p1 = 0.7310585786300049;
    EXPECT_NEAR(to_f32(y[0]), p0, atol + rtol * p0);
    EXPECT_NEAR(to_f32(y[1]), p1, atol + rtol * p1);
    // Masked (-inf) positions must be exact zero after softmax.
    EXPECT_EQ(to_f32(y[2]), 0.f);
    EXPECT_EQ(to_f32(y[3]), 0.f);
}

TYPED_TEST(SoftmaxTest, EmptyInput) {
    run_case<TypeParam>({0, 128});
}

TEST(SoftmaxErrorTest, EmptyShape) {
    Tensor x({}, DType::FP32, Device::Cuda);
    EXPECT_THROW(softmax(x), std::invalid_argument);
}

TEST(SoftmaxErrorTest, ZeroK) {
    Tensor x({3, 0}, DType::FP32, Device::Cuda);
    EXPECT_THROW(softmax(x), std::invalid_argument);
}

TEST(SoftmaxErrorTest, DeviceMismatch) {
    Tensor x({3, 4}, DType::FP32, Device::Cpu);
    EXPECT_THROW(softmax(x), std::invalid_argument);
}

TEST(SoftmaxErrorTest, NonContiguous) {
    auto xt = Tensor({4, 3}, DType::FP32, Device::Cuda).transpose(0, 1);
    ASSERT_FALSE(xt.is_contiguous());
    ASSERT_EQ(xt.shape(), (std::vector<int64_t>{3, 4}));
    EXPECT_THROW(softmax(xt), std::invalid_argument);
}

TEST(SoftmaxErrorTest, UnsupportedDType) {
    Tensor x({3, 4}, DType::INT32, Device::Cuda);
    EXPECT_THROW(softmax(x), std::invalid_argument);
}
