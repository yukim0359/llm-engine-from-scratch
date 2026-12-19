#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "llm/ops/ops.hpp"
#include "test_utils.hpp"

namespace {

template <typename T>
std::vector<double> cpu_combine(const std::vector<T>& expert_out, const std::vector<T>& weights,
                                int64_t M, int64_t K, int64_t C) {
    std::vector<double> y(static_cast<size_t>(M * C), 0.0);
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t c = 0; c < C; ++c) {
            double sum = 0.0;
            for (int64_t k = 0; k < K; ++k) {
                const double weight = to_f32(weights[static_cast<size_t>(m * K + k)]);
                const double value = to_f32(expert_out[static_cast<size_t>((m * K + k) * C + c)]);
                sum += weight * value;
            }
            y[static_cast<size_t>(m * C + c)] = sum;
        }
    }
    return y;
}

template <typename T>
void run_case() {
    constexpr int64_t M = 4;
    constexpr int64_t K = 3;
    constexpr int64_t C = 5;
    const auto expert_host = random_vector<T>(static_cast<size_t>(M * K * C), 4);
    const auto weight_host = random_vector<T>(static_cast<size_t>(M * K), 5);
    const auto expected = cpu_combine(expert_host, weight_host, M, K, C);

    Tensor expert_out = Tensor::from_host({M, K, C}, expert_host, Device::Cuda);
    Tensor weights = Tensor::from_host({M, K}, weight_host, Device::Cuda);
    Tensor y = moe_combine(expert_out, weights);

    ASSERT_EQ(y.shape(), (std::vector<int64_t>{M, C}));
    expect_near_vec(y.to_host<T>(), expected);
}

template <typename T>
void run_grouped_case(const std::vector<int32_t>& slots) {
    constexpr int64_t M = 2;
    constexpr int64_t K = 2;
    constexpr int64_t C = 4;
    const auto expert_host = random_vector<T>(static_cast<size_t>(M * K * C), 6);
    const auto weight_host = random_vector<T>(static_cast<size_t>(M * K), 7);

    std::vector<double> expected(static_cast<size_t>(M * C), 0.0);
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t c = 0; c < C; ++c) {
            double sum = 0.0;
            for (int64_t k = 0; k < K; ++k) {
                const int32_t slot = slots[static_cast<size_t>(m * K + k)];
                sum += static_cast<double>(to_f32(weight_host[static_cast<size_t>(m * K + k)])) *
                       static_cast<double>(to_f32(expert_host[static_cast<size_t>(slot * C + c)]));
            }
            expected[static_cast<size_t>(m * C + c)] = sum;
        }
    }

    Tensor expert_out = Tensor::from_host({M * K, C}, expert_host, Device::Cuda);
    Tensor weights = Tensor::from_host({M, K}, weight_host, Device::Cuda);
    Tensor assignment = Tensor::from_host({M, K}, slots, Device::Cuda);
    Tensor y = grouped_moe_combine(expert_out, weights, assignment);
    ASSERT_EQ(y.shape(), (std::vector<int64_t>{M, C}));
    expect_near_vec(y.to_host<T>(), expected);
}

template <typename T>
void run_grouped_matches_combine() {
    constexpr int64_t M = 3;
    constexpr int64_t K = 2;
    constexpr int64_t C = 5;
    const auto expert_host = random_vector<T>(static_cast<size_t>(M * K * C), 8);
    const auto weight_host = random_vector<T>(static_cast<size_t>(M * K), 9);
    std::vector<int32_t> slots(static_cast<size_t>(M * K));
    for (int32_t i = 0; i < static_cast<int32_t>(slots.size()); ++i) {
        slots[static_cast<size_t>(i)] = i;
    }

    Tensor expert_out = Tensor::from_host({M, K, C}, expert_host, Device::Cuda);
    Tensor weights = Tensor::from_host({M, K}, weight_host, Device::Cuda);
    Tensor assignment = Tensor::from_host({M, K}, slots, Device::Cuda);
    Tensor grouped = grouped_moe_combine(expert_out.view({M * K, C}), weights, assignment);
    Tensor direct = moe_combine(expert_out, weights);
    const auto grouped_host = grouped.to_host<T>();
    const auto direct_host = direct.to_host<T>();
    std::vector<double> expected(direct_host.size());
    for (size_t i = 0; i < direct_host.size(); ++i) {
        expected[i] = to_f32(direct_host[i]);
    }
    expect_near_vec(grouped_host, expected);
}

}  // namespace

template <typename T>
class MoeCombineTest : public ::testing::Test {};

using MoeCombineTypes = ::testing::Types<float, __half, __nv_bfloat16>;
TYPED_TEST_SUITE(MoeCombineTest, MoeCombineTypes);

TYPED_TEST(MoeCombineTest, WeightedSum) {
    run_case<TypeParam>();
}

TYPED_TEST(MoeCombineTest, GroupedPermutation) {
    run_grouped_case<TypeParam>({3, 0, 2, 1});
}

TYPED_TEST(MoeCombineTest, GroupedIdentityMatchesCombine) {
    run_grouped_matches_combine<TypeParam>();
}
