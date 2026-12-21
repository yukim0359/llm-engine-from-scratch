#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <random>
#include <vector>

#include "llm/ops/ops.hpp"
#include "test_utils.hpp"

namespace {

template <typename T>
std::vector<double> cpu_indexed(const std::vector<T>& x, const std::vector<T>& weights,
                                const std::vector<int32_t>& ids, int64_t M, int64_t K, int64_t N,
                                int64_t C, bool per_assignment) {
    std::vector<double> y(static_cast<size_t>(M * K * N), 0.0);
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t k = 0; k < K; ++k) {
            const int64_t slot = m * K + k;
            const int32_t expert = ids[static_cast<size_t>(slot)];
            const int64_t x_row = per_assignment ? slot : m;
            for (int64_t n = 0; n < N; ++n) {
                double sum = 0.0;
                for (int64_t c = 0; c < C; ++c) {
                    const double xv = to_f32(x[static_cast<size_t>(x_row * C + c)]);
                    const double wv =
                        to_f32(weights[static_cast<size_t>((expert * N + n) * C + c)]);
                    sum += xv * wv;
                }
                y[static_cast<size_t>(slot * N + n)] = sum;
            }
        }
    }
    return y;
}

template <typename T>
void run_case(bool per_assignment) {
    constexpr int64_t M = 3;
    constexpr int64_t K = 2;
    constexpr int64_t E = 4;
    constexpr int64_t N = 5;
    constexpr int64_t C = 6;

    const size_t x_count = static_cast<size_t>(per_assignment ? M * K * C : M * C);
    const auto x_host = random_vector<T>(x_count, 1);
    const auto w_host = random_vector<T>(static_cast<size_t>(E * N * C), 2);
    const std::vector<int32_t> ids = {0, 3, 1, 1, 2, 0};
    const auto expected = cpu_indexed(x_host, w_host, ids, M, K, N, C, per_assignment);

    Tensor x = Tensor::from_host(
        per_assignment ? std::vector<int64_t>{M, K, C} : std::vector<int64_t>{M, C}, x_host,
        Device::Cuda);
    Tensor weights = Tensor::from_host({E, N, C}, w_host, Device::Cuda);
    Tensor expert_ids = Tensor::from_host({M, K}, ids, Device::Cuda);
    Tensor y = indexed_linear(x, weights, expert_ids);

    ASSERT_EQ(y.shape(), (std::vector<int64_t>{M, K, N}));
    expect_near_vec(y.to_host<T>(), expected);
}

}  // namespace

template <typename T>
class IndexedLinearTest : public ::testing::Test {};

using IndexedLinearTypes = ::testing::Types<float, __half, __nv_bfloat16>;
TYPED_TEST_SUITE(IndexedLinearTest, IndexedLinearTypes);

TYPED_TEST(IndexedLinearTest, SharedToken) {
    run_case<TypeParam>(false);
}

TYPED_TEST(IndexedLinearTest, PerAssignment) {
    run_case<TypeParam>(true);
}

namespace {

int host_unpack_int4(uint32_t packed, int lane) {
    const int q = static_cast<int>((packed >> static_cast<unsigned>(4 * lane)) & 0xfu);
    return q >= 8 ? q - 16 : q;
}

template <typename Scale>
Int4Weight random_experts(int64_t experts, int64_t rows, int64_t cols, uint32_t seed) {
    const int64_t packs = cols / 8;
    const int64_t groups = cols / 128;
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> nibble(0, 15);
    std::uniform_real_distribution<float> scale_dist(0.5f, 1.5f);
    std::vector<int32_t> packed(static_cast<size_t>(experts * rows * packs));
    for (int32_t& word : packed) {
        uint32_t bits = 0;
        for (int lane = 0; lane < 8; ++lane) {
            bits |= (static_cast<uint32_t>(nibble(rng)) & 0xfu) << static_cast<unsigned>(4 * lane);
        }
        word = static_cast<int32_t>(bits);
    }
    std::vector<Scale> scales(static_cast<size_t>(experts * rows * groups));
    for (Scale& scale : scales) {
        scale = from_f32<Scale>(scale_dist(rng));
    }
    Int4Weight weight;
    weight.packed = Tensor::from_host({experts, rows, packs}, packed, Device::Cuda);
    weight.scales = Tensor::from_host({experts, rows, groups}, scales, Device::Cuda);
    weight.group_size = 128;
    return weight;
}

template <typename T, typename Scale>
void expect_int4_indexed(const Tensor& x, const Int4Weight& weight, const Tensor& indices,
                         bool per_assignment) {
    const int64_t M = indices.size(0);
    const int64_t K = indices.size(1);
    const int64_t N = weight.packed.size(1);
    const int64_t packs = weight.packed.size(2);
    const int64_t C = packs * 8;
    const int64_t groups = packs / 16;
    const auto xv = x.to_host<T>();
    const auto words = weight.packed.to_host<int32_t>();
    const auto scales = weight.scales.to_host<Scale>();
    const auto ids = indices.to_host<int32_t>();

    const Tensor actual = indexed_linear(x, weight, indices);
    ASSERT_EQ(actual.shape(), (std::vector<int64_t>{M, K, N}));
    const auto got = actual.to_host<T>();
    const Tolerance tol = tolerances(actual.dtype());

    for (int64_t m = 0; m < M; ++m) {
        for (int64_t k = 0; k < K; ++k) {
            const int64_t assignment = m * K + k;
            const int64_t expert = ids[static_cast<size_t>(assignment)];
            const int64_t row = per_assignment ? assignment : m;
            for (int64_t n = 0; n < N; ++n) {
                double acc = 0.0;
                const int64_t w_row = expert * N + n;
                for (int64_t c = 0; c < C; ++c) {
                    const uint32_t word =
                        static_cast<uint32_t>(words[static_cast<size_t>(w_row * packs + c / 8)]);
                    const double q = host_unpack_int4(word, static_cast<int>(c % 8));
                    const double scale =
                        to_f32(scales[static_cast<size_t>(w_row * groups + c / 128)]);
                    acc += to_f32(xv[static_cast<size_t>(row * C + c)]) * q * scale;
                }
                const float ref = to_f32(from_f32<T>(static_cast<float>(acc)));
                const size_t index = static_cast<size_t>((assignment * N) + n);
                EXPECT_NEAR(to_f32(got[index]), ref, tol.atol + tol.rtol * std::abs(ref))
                    << "assignment = " << assignment << " n = " << n;
            }
        }
    }
}

}  // namespace

TEST(IndexedLinearInt4Test, SharedToken) {
    constexpr int64_t M = 3;
    constexpr int64_t K = 2;
    constexpr int64_t C = 128;
    const Int4Weight weight = random_experts<__half>(4, 8, C, 11);
    Tensor x = Tensor::from_host({M, C}, random_vector<__half>(static_cast<size_t>(M * C), 12),
                                 Device::Cuda);
    Tensor ids = Tensor::from_host({M, K}, std::vector<int32_t>{0, 3, 1, 1, 2, 0}, Device::Cuda);
    expect_int4_indexed<__half, __half>(x, weight, ids, false);
}

TEST(IndexedLinearInt4Test, PerAssignment) {
    constexpr int64_t M = 2;
    constexpr int64_t K = 2;
    constexpr int64_t C = 384;
    const Int4Weight weight = random_experts<__half>(3, 9, C, 13);
    Tensor x = Tensor::from_host(
        {M, K, C}, random_vector<__nv_bfloat16>(static_cast<size_t>(M * K * C), 14), Device::Cuda);
    Tensor ids = Tensor::from_host({M, K}, std::vector<int32_t>{2, 0, 1, 2}, Device::Cuda);
    expect_int4_indexed<__nv_bfloat16, __half>(x, weight, ids, true);
}

TEST(IndexedLinearInt4Test, Bf16Scales) {
    constexpr int64_t M = 2;
    constexpr int64_t K = 2;
    constexpr int64_t C = 128;
    const Int4Weight weight = random_experts<__nv_bfloat16>(2, 4, C, 15);
    Tensor x = Tensor::from_host(
        {M, C}, random_vector<__nv_bfloat16>(static_cast<size_t>(M * C), 16), Device::Cuda);
    Tensor ids = Tensor::from_host({M, K}, std::vector<int32_t>{1, 0, 0, 1}, Device::Cuda);
    expect_int4_indexed<__nv_bfloat16, __nv_bfloat16>(x, weight, ids, false);
}

TEST(IndexedLinearInt4Test, EmptyAssignments) {
    const Int4Weight weight = random_experts<__half>(2, 4, 128, 17);
    Tensor x = Tensor::from_host({0, 128}, std::vector<__half>{}, Device::Cuda);
    Tensor ids = Tensor::from_host({0, 2}, std::vector<int32_t>{}, Device::Cuda);
    const Tensor y = indexed_linear(x, weight, ids);
    EXPECT_EQ(y.shape(), (std::vector<int64_t>{0, 2, 4}));
}
