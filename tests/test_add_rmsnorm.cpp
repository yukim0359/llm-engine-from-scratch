#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "llm/ops/ops.hpp"
#include "test_utils.hpp"

namespace {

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

template <typename T>
void run_equivalence(std::vector<int64_t> shape, uint32_t seed = 0, float eps = 1e-6f) {
    SCOPED_TRACE(::testing::PrintToString(shape));
    ASSERT_FALSE(shape.empty());
    const int64_t K = shape.back();

    size_t n = 1;
    for (int64_t dim : shape) {
        n *= static_cast<size_t>(dim);
    }

    constexpr DType dtype = DTypeTraits<T>::value;
    const auto x_host = random_vector<T>(n, seed);
    const auto y_host = random_vector<T>(n, seed + 1);
    const auto w_host = random_vector<T>(static_cast<size_t>(K), seed + 2);

    auto shape_y = shape;
    Tensor x = Tensor::from_host(std::move(shape), x_host, Device::Cuda);
    Tensor y = Tensor::from_host(std::move(shape_y), y_host, Device::Cuda);
    Tensor w = Tensor::from_host({K}, w_host, Device::Cuda);

    const Tensor residual_ref = add(x, y);
    const Tensor normalized_ref = rmsnorm(residual_ref, w, eps);

    auto [residual, normalized] = add_rmsnorm(x, y, w, eps);

    ASSERT_EQ(residual.shape(), residual_ref.shape());
    ASSERT_EQ(normalized.shape(), normalized_ref.shape());
    ASSERT_EQ(residual.dtype(), dtype);
    ASSERT_EQ(normalized.dtype(), dtype);

    expect_tensor_near<T>(residual, residual_ref);
    expect_tensor_near<T>(normalized, normalized_ref);
}

}  // namespace

template <typename T>
class AddRmsNormTest : public ::testing::Test {};

using AddRmsNormTypes = ::testing::Types<float, __half, __nv_bfloat16>;
TYPED_TEST_SUITE(AddRmsNormTest, AddRmsNormTypes);

TYPED_TEST(AddRmsNormTest, Equivalence) {
    run_equivalence<TypeParam>({3, 7});
    run_equivalence<TypeParam>({2, 4, 32});
}

TYPED_TEST(AddRmsNormTest, Decode) {
    run_equivalence<TypeParam>({1, 1, 2048});
    run_equivalence<TypeParam>({1, 1, 4096});
    run_equivalence<TypeParam>({1, 1, 5120});
}

TYPED_TEST(AddRmsNormTest, Prefill) {
    run_equivalence<TypeParam>({1, 32, 2048});
    run_equivalence<TypeParam>({1, 32, 4096});
    run_equivalence<TypeParam>({1, 32, 5120});
}

TYPED_TEST(AddRmsNormTest, SpecializedHiddenSizes) {
    run_equivalence<TypeParam>({1, 2048});
    run_equivalence<TypeParam>({1, 4096});
    run_equivalence<TypeParam>({1, 5120});
    run_equivalence<TypeParam>({4, 2048});
    run_equivalence<TypeParam>({4, 4096});
    run_equivalence<TypeParam>({4, 5120});
}

TYPED_TEST(AddRmsNormTest, UnalignedHiddenSize) {
    run_equivalence<TypeParam>({3, 33});
    run_equivalence<TypeParam>({3, 257});
}

TYPED_TEST(AddRmsNormTest, EmptyInput) {
    run_equivalence<TypeParam>({0, 128});
}

TEST(AddRmsNormErrorTest, InvalidInput) {
    Tensor x({3, 4}, DType::FP32, Device::Cuda);
    Tensor y({3, 4}, DType::FP32, Device::Cuda);
    Tensor w({4}, DType::FP32, Device::Cuda);

    EXPECT_THROW(add_rmsnorm(x, y, Tensor({5}, DType::FP32, Device::Cuda)), std::invalid_argument);
    EXPECT_THROW(add_rmsnorm(x, y, Tensor({1, 4}, DType::FP32, Device::Cuda)),
                 std::invalid_argument);
    EXPECT_THROW(add_rmsnorm(x, Tensor({3, 4}, DType::FP16, Device::Cuda), w),
                 std::invalid_argument);
    EXPECT_THROW(add_rmsnorm(x, Tensor({4, 3}, DType::FP32, Device::Cuda), w),
                 std::invalid_argument);
    EXPECT_THROW(add_rmsnorm(Tensor({3, 4}, DType::FP32, Device::Cpu), y, w),
                 std::invalid_argument);
    EXPECT_THROW(add_rmsnorm(x, y, w, 0.f), std::invalid_argument);
    EXPECT_THROW(add_rmsnorm(x, y, w, std::numeric_limits<float>::quiet_NaN()),
                 std::invalid_argument);

    auto xt = Tensor({4, 3}, DType::FP32, Device::Cuda).transpose(0, 1);
    ASSERT_FALSE(xt.is_contiguous());
    EXPECT_THROW(add_rmsnorm(xt, y, w), std::invalid_argument);
}
