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

}  // namespace

template <typename T>
class MoeCombineTest : public ::testing::Test {};

using MoeCombineTypes = ::testing::Types<float, __half, __nv_bfloat16>;
TYPED_TEST_SUITE(MoeCombineTest, MoeCombineTypes);

TYPED_TEST(MoeCombineTest, WeightedSum) {
    run_case<TypeParam>();
}
