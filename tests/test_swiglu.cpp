#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

#include "llm/model/weight_utils.hpp"
#include "llm/ops/ops.hpp"
#include "test_utils.hpp"

namespace {

template <typename T>
std::vector<double> cpu_swiglu(const std::vector<T>& x, int64_t I) {
    const size_t out_n = x.size() / 2;
    std::vector<double> y(out_n);
    for (size_t idx = 0; idx < out_n; ++idx) {
        const size_t row = idx / static_cast<size_t>(I);
        const size_t col = idx % static_cast<size_t>(I);
        const size_t base = row * static_cast<size_t>(2 * I);
        const double gate = to_f32(x[base + col]);
        const double up = to_f32(x[base + static_cast<size_t>(I) + col]);
        y[idx] = (gate / (1.0 + std::exp(-gate))) * up;
    }
    return y;
}

template <typename T>
void run_swiglu(std::vector<int64_t> shape, uint32_t seed = 0) {
    SCOPED_TRACE(::testing::PrintToString(shape));
    ASSERT_FALSE(shape.empty());
    const int64_t K = shape.back();
    ASSERT_GT(K, 0);
    ASSERT_EQ(K % 2, 0);
    const int64_t I = K / 2;

    size_t n = 1;
    for (int64_t dim : shape) {
        n *= static_cast<size_t>(dim);
    }

    constexpr DType dtype = DTypeTraits<T>::value;
    const auto x_host = random_vector<T>(n, seed);
    const auto expected = cpu_swiglu(x_host, I);

    auto out_shape = shape;
    out_shape.back() = I;

    Tensor x = Tensor::from_host(std::move(shape), x_host, Device::Cuda);
    Tensor y = swiglu(x);

    ASSERT_EQ(y.shape(), out_shape);
    ASSERT_EQ(y.dtype(), dtype);
    ASSERT_EQ(y.device(), Device::Cuda);
    expect_near_vec(y.to_host<T>(), expected);
}

template <typename T>
void expect_tensor_near(const Tensor& actual, const Tensor& expected) {
    ASSERT_EQ(actual.shape(), expected.shape());
    ASSERT_EQ(actual.dtype(), expected.dtype());

    const auto a = actual.template to_host<T>();
    const auto e = expected.template to_host<T>();
    ASSERT_EQ(a.size(), e.size());

    const auto [atol, rtol] = tolerances(DTypeTraits<T>::value);
    for (size_t i = 0; i < a.size(); ++i) {
        const float ref = to_f32(e[i]);
        EXPECT_NEAR(to_f32(a[i]), ref, atol + rtol * std::abs(ref)) << "index = " << i;
    }
}

}  // namespace

template <typename T>
class SwiGLUTest : public ::testing::Test {};

using SwiGLUTypes = ::testing::Types<float, __half, __nv_bfloat16>;
TYPED_TEST_SUITE(SwiGLUTest, SwiGLUTypes);

TYPED_TEST(SwiGLUTest, SwiGLU) {
    run_swiglu<TypeParam>({8});
    run_swiglu<TypeParam>({3, 16});
}

TYPED_TEST(SwiGLUTest, BatchedInput) {
    run_swiglu<TypeParam>({2, 4, 32});
}

TYPED_TEST(SwiGLUTest, Decode) {
    run_swiglu<TypeParam>({1, 1, 11264});
}

TYPED_TEST(SwiGLUTest, UnalignedSize) {
    run_swiglu<TypeParam>({2 * 257});
    run_swiglu<TypeParam>({3, 2 * 257});
}

TYPED_TEST(SwiGLUTest, EmptyInput) {
    Tensor x({0, 32}, DTypeTraits<TypeParam>::value, Device::Cuda);
    Tensor y = swiglu(x);
    EXPECT_EQ(y.numel(), 0u);
    EXPECT_EQ(y.shape(), (std::vector<int64_t>{0, 16}));
}

TYPED_TEST(SwiGLUTest, FusedMLPEquivalence) {
    const int64_t B = 1;
    const int64_t C = 16;
    const int64_t I = 32;

    auto wg = Tensor::from_host({I, C}, random_vector<TypeParam>(static_cast<size_t>(I * C), 1),
                                Device::Cuda);
    auto wu = Tensor::from_host({I, C}, random_vector<TypeParam>(static_cast<size_t>(I * C), 2),
                                Device::Cuda);
    auto wd = Tensor::from_host({C, I}, random_vector<TypeParam>(static_cast<size_t>(C * I), 3),
                                Device::Cuda);
    const Tensor gate_up_w = concat_rows({wg, wu});

    const auto run = [&](int64_t S) {
        SCOPED_TRACE(S);
        auto x = Tensor::from_host({B, S, C},
                                   random_vector<TypeParam>(static_cast<size_t>(B * S * C), 10 + S),
                                   Device::Cuda);

        const Tensor fused = linear(swiglu(linear(x, gate_up_w)), wd);
        const Tensor unfused = linear(mul(silu(linear(x, wg)), linear(x, wu)), wd);
        expect_tensor_near<TypeParam>(fused, unfused);
    };

    run(/*S=*/4);
    run(/*S=*/1);
}

TEST(SwiGLUErrorTest, InvalidInput) {
    EXPECT_THROW(swiglu(Tensor({5}, DType::FP32, Device::Cuda)), std::invalid_argument);
    EXPECT_THROW(swiglu(Tensor({0}, DType::FP32, Device::Cuda)), std::invalid_argument);
    EXPECT_THROW(swiglu(Tensor({4}, DType::FP32, Device::Cpu)), std::invalid_argument);
    EXPECT_THROW(swiglu(Tensor({4}, DType::INT32, Device::Cuda)), std::invalid_argument);

    auto xt = Tensor({4, 3}, DType::FP32, Device::Cuda).transpose(0, 1);
    ASSERT_FALSE(xt.is_contiguous());
    EXPECT_THROW(swiglu(xt), std::invalid_argument);
}
