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

template <typename T>
std::vector<double> cpu_rope(const std::vector<T>& x, const std::vector<int32_t>& position_ids,
                             int64_t B, int64_t S, int64_t H, int64_t D, float theta) {
    const int64_t half = D / 2;
    std::vector<double> y(static_cast<size_t>(B * S * H * D));

    for (int64_t b = 0; b < B; ++b) {
        for (int64_t s = 0; s < S; ++s) {
            const double pos = static_cast<double>(position_ids[static_cast<size_t>(b * S + s)]);
            for (int64_t h = 0; h < H; ++h) {
                const size_t base = static_cast<size_t>(((b * S + s) * H + h) * D);
                for (int64_t i = 0; i < half; ++i) {
                    const double freq =
                        std::pow(static_cast<double>(theta),
                                 -2.0 * static_cast<double>(i) / static_cast<double>(D));
                    const double angle = pos * freq;
                    const double c = std::cos(angle);
                    const double s_val = std::sin(angle);

                    const double a = to_f32(x[base + static_cast<size_t>(i)]);
                    const double b_val = to_f32(x[base + static_cast<size_t>(i + half)]);

                    y[base + static_cast<size_t>(i)] = a * c - b_val * s_val;
                    y[base + static_cast<size_t>(i + half)] = b_val * c + a * s_val;
                }
            }
        }
    }
    return y;
}

// Initial rope-only tolerances (not a guaranteed error bound). Shared tolerances() unchanged.
Tolerance rope_tolerances(DType dtype) {
    switch (dtype) {
        case DType::FP32:
            return {1e-4, 1e-5};
        case DType::FP16:
            return {1e-4, 1e-3};
        case DType::BF16:
            return {1e-3, 1e-2};
        default:
            throw std::invalid_argument("unsupported dtype");
    }
}

template <typename T>
void expect_rope_near(const std::vector<T>& actual, const std::vector<double>& expected) {
    const auto [atol, rtol] = rope_tolerances(DTypeTraits<T>::value);

    ASSERT_EQ(actual.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_NEAR(to_f32(actual[i]), expected[i], atol + rtol * std::abs(expected[i]))
            << "index = " << i;
    }
}

template <typename T>
void run_case(int64_t B, int64_t S, int64_t H, int64_t D, const std::vector<int32_t>& pos_host,
              float theta = 10000.f, uint32_t seed = 0) {
    SCOPED_TRACE(B);
    SCOPED_TRACE(S);
    SCOPED_TRACE(H);
    SCOPED_TRACE(D);
    SCOPED_TRACE(theta);

    ASSERT_EQ(pos_host.size(), static_cast<size_t>(B * S));

    const auto x_host = random_vector<T>(static_cast<size_t>(B * S * H * D), seed);
    const auto expected = cpu_rope(x_host, pos_host, B, S, H, D, theta);

    Tensor x = Tensor::from_host({B, S, H, D}, x_host, Device::Cuda);
    Tensor pos = Tensor::from_host({B, S}, pos_host, Device::Cuda);
    Tensor y = rope(x, pos, theta);

    EXPECT_EQ(y.shape(), (std::vector<int64_t>{B, S, H, D}));
    EXPECT_EQ(y.dtype(), DTypeTraits<T>::value);
    EXPECT_EQ(y.device(), Device::Cuda);
    expect_rope_near(y.template to_host<T>(), expected);
}

}  // namespace

template <typename T>
class RopeTest : public ::testing::Test {};

using RopeTypes = ::testing::Types<float, __half, __nv_bfloat16>;
TYPED_TEST_SUITE(RopeTest, RopeTypes);

TYPED_TEST(RopeTest, PositionZero) {
    run_case<TypeParam>(1, 3, 2, 8, {0, 0, 0});
}

TYPED_TEST(RopeTest, Rotation) {
    run_case<TypeParam>(1, 4, 1, 16, {0, 1, 2, 3});
}

TYPED_TEST(RopeTest, MultipleHeads) {
    run_case<TypeParam>(1, 2, 4, 32, {1, 2});
}

TYPED_TEST(RopeTest, BatchedInput) {
    run_case<TypeParam>(2, 3, 2, 16, {0, 1, 2, 3, 4, 5});
}

TYPED_TEST(RopeTest, DecodePosition) {
    run_case<TypeParam>(1, 1, 4, 128, {1024});
}

TYPED_TEST(RopeTest, UnalignedHeadDim) {
    run_case<TypeParam>(1, 3, 4, 130, {0, 1, 2});
}

TYPED_TEST(RopeTest, CustomTheta) {
    run_case<TypeParam>(1, 2, 1, 8, {1, 2}, 500000.f);
}

TYPED_TEST(RopeTest, EmptyInput) {
    run_case<TypeParam>(2, 0, 3, 8, {});
}

TEST(RopeErrorTest, InvalidHeadDim) {
    Tensor x({1, 2, 1, 3}, DType::FP32, Device::Cuda);
    Tensor pos = Tensor::from_host({1, 2}, std::vector<int32_t>{0, 1}, Device::Cuda);
    EXPECT_THROW(rope(x, pos), std::invalid_argument);

    Tensor x0({1, 2, 1, 0}, DType::FP32, Device::Cuda);
    EXPECT_THROW(rope(x0, pos), std::invalid_argument);
}

TEST(RopeErrorTest, ShapeMismatch) {
    Tensor x({1, 2, 1, 8}, DType::FP32, Device::Cuda);
    Tensor pos = Tensor::from_host({1, 3}, std::vector<int32_t>{0, 1, 2}, Device::Cuda);
    EXPECT_THROW(rope(x, pos), std::invalid_argument);
}

TEST(RopeErrorTest, RankMismatch) {
    Tensor x({2, 8}, DType::FP32, Device::Cuda);
    Tensor pos = Tensor::from_host({1, 2}, std::vector<int32_t>{0, 1}, Device::Cuda);
    EXPECT_THROW(rope(x, pos), std::invalid_argument);
}

TEST(RopeErrorTest, PositionIdsDType) {
    Tensor x({1, 2, 1, 8}, DType::FP32, Device::Cuda);
    Tensor pos({1, 2}, DType::FP32, Device::Cuda);
    EXPECT_THROW(rope(x, pos), std::invalid_argument);
}

TEST(RopeErrorTest, DeviceMismatch) {
    Tensor x({1, 2, 1, 8}, DType::FP32, Device::Cpu);
    Tensor pos = Tensor::from_host({1, 2}, std::vector<int32_t>{0, 1}, Device::Cuda);
    EXPECT_THROW(rope(x, pos), std::invalid_argument);
}

TEST(RopeErrorTest, NonContiguous) {
    auto x = Tensor({1, 2, 8, 2}, DType::FP32, Device::Cuda).transpose(2, 3);
    Tensor pos = Tensor::from_host({1, 2}, std::vector<int32_t>{0, 1}, Device::Cuda);

    ASSERT_FALSE(x.is_contiguous());
    ASSERT_EQ(x.shape(), (std::vector<int64_t>{1, 2, 2, 8}));
    EXPECT_THROW(rope(x, pos), std::invalid_argument);
}

TEST(RopeErrorTest, InvalidTheta) {
    Tensor x({1, 1, 1, 8}, DType::FP32, Device::Cuda);
    Tensor pos = Tensor::from_host({1, 1}, std::vector<int32_t>{0}, Device::Cuda);
    EXPECT_THROW(rope(x, pos, 0.f), std::invalid_argument);
    EXPECT_THROW(rope(x, pos, -1.f), std::invalid_argument);
}
