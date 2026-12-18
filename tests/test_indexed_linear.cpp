#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <gtest/gtest.h>

#include <cstdint>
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
