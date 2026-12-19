#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "llm/ops/ops.hpp"
#include "test_utils.hpp"

namespace {

template <typename T>
std::vector<double> cpu_grouped(const std::vector<T>& x, const std::vector<T>& weights,
                                const std::vector<int32_t>& offsets, int64_t E, int64_t N,
                                int64_t C) {
    const int64_t rows = offsets.back();
    std::vector<double> y(static_cast<size_t>(rows * N), 0.0);
    for (int64_t expert = 0; expert < E; ++expert) {
        const int32_t begin = offsets[static_cast<size_t>(expert)];
        const int32_t end = offsets[static_cast<size_t>(expert + 1)];
        for (int32_t row = begin; row < end; ++row) {
            for (int64_t n = 0; n < N; ++n) {
                double sum = 0.0;
                for (int64_t c = 0; c < C; ++c) {
                    sum += static_cast<double>(to_f32(x[static_cast<size_t>(row * C + c)])) *
                           static_cast<double>(
                               to_f32(weights[static_cast<size_t>((expert * N + n) * C + c)]));
                }
                y[static_cast<size_t>(row * N + n)] = sum;
            }
        }
    }
    return y;
}

template <typename T>
void run_shaped(int64_t E, int64_t N, int64_t C, const std::vector<int32_t>& offsets,
                uint32_t seed) {
    ASSERT_EQ(offsets.size(), static_cast<size_t>(E + 1));
    const int64_t rows = offsets.back();
    const auto x_host = random_vector<T>(static_cast<size_t>(rows * C), seed);
    const auto weight_host = random_vector<T>(static_cast<size_t>(E * N * C), seed + 1);
    const auto expected = cpu_grouped(x_host, weight_host, offsets, E, N, C);

    const Tensor y = grouped_linear(Tensor::from_host({rows, C}, x_host, Device::Cuda),
                                    Tensor::from_host({E, N, C}, weight_host, Device::Cuda),
                                    Tensor::from_host({E + 1}, offsets, Device::Cuda));
    ASSERT_EQ(y.shape(), (std::vector<int64_t>{rows, N}));
    expect_near_vec(y.to_host<T>(), expected);
}

template <typename T>
void run_case() {
    run_shaped<T>(3, 8, 8, {0, 2, 2, 3}, 3);
}

template <typename T>
void run_after_dispatch() {
    constexpr int64_t M = 2;
    constexpr int64_t K = 2;
    constexpr int64_t C = 8;
    constexpr int64_t N = 8;
    constexpr int64_t E = 3;
    const auto x_host = random_vector<T>(static_cast<size_t>(M * C), 7);
    const auto weight_host = random_vector<T>(static_cast<size_t>(E * N * C), 8);
    const std::vector<int32_t> ids = {0, 2, 2, 0};

    const MoEDispatchResult dispatch =
        moe_dispatch(Tensor::from_host({M, C}, x_host, Device::Cuda),
                     Tensor::from_host({M, K}, ids, Device::Cuda), E);
    const Tensor y =
        grouped_linear(dispatch.packed_x, Tensor::from_host({E, N, C}, weight_host, Device::Cuda),
                       dispatch.expert_offsets);
    const auto actual = y.to_host<T>();
    const auto slots = dispatch.assignment_to_slot.to_host<int32_t>();

    std::vector<bool> seen(static_cast<size_t>(M * K), false);
    std::vector<double> expected(static_cast<size_t>(M * K * N), 0.0);
    for (int64_t i = 0; i < M * K; ++i) {
        const int32_t slot = slots[static_cast<size_t>(i)];
        ASSERT_GE(slot, 0);
        ASSERT_LT(slot, static_cast<int32_t>(M * K));
        ASSERT_FALSE(seen[static_cast<size_t>(slot)]);
        seen[static_cast<size_t>(slot)] = true;

        const int64_t token = i / K;
        const int32_t expert = ids[static_cast<size_t>(i)];
        for (int64_t n = 0; n < N; ++n) {
            double sum = 0.0;
            for (int64_t c = 0; c < C; ++c) {
                sum += static_cast<double>(to_f32(x_host[static_cast<size_t>(token * C + c)])) *
                       static_cast<double>(
                           to_f32(weight_host[static_cast<size_t>((expert * N + n) * C + c)]));
            }
            expected[static_cast<size_t>(slot * N + n)] = sum;
        }
    }
    expect_near_vec(actual, expected);
}

}  // namespace

TEST(GroupedLinearTest, FP16) {
    run_case<__half>();
}

TEST(GroupedLinearTest, BF16) {
    run_case<__nv_bfloat16>();
}

TEST(GroupedLinearTest, DispatchWithEmptyExpert) {
    run_after_dispatch<__half>();
    run_after_dispatch<__nv_bfloat16>();
}

TEST(GroupedLinearTest, MultiTileGemm) {
    // Rows per expert: 0, 1, 63, 64, 65, 0, 129. N and K cross the 128 and 32 tile edges.
    const std::vector<int32_t> offsets = {0, 0, 1, 64, 128, 193, 193, 322};
    run_shaped<__half>(7, 136, 72, offsets, 21);
    run_shaped<__nv_bfloat16>(7, 136, 72, offsets, 21);
}

TEST(GroupedLinearTest, ManyExperts) {
    // 128 experts x 2 M-tiles x 4 N-tiles = 1024 tiles, more than one wave of CTAs.
    constexpr int64_t E = 128;
    constexpr int64_t rows_per_expert = 65;
    std::vector<int32_t> offsets(static_cast<size_t>(E + 1));
    for (int64_t expert = 0; expert <= E; ++expert) {
        offsets[static_cast<size_t>(expert)] = static_cast<int32_t>(expert * rows_per_expert);
    }
    run_shaped<__half>(E, 512, 32, offsets, 31);
    run_shaped<__nv_bfloat16>(E, 512, 32, offsets, 31);
}

TEST(GroupedLinearTest, EmptyRows) {
    constexpr int64_t E = 2;
    constexpr int64_t N = 8;
    constexpr int64_t C = 8;
    const std::vector<int32_t> offsets = {0, 0, 0};
    const Tensor y = grouped_linear(Tensor({0, C}, DType::FP16, Device::Cuda),
                                    Tensor({E, N, C}, DType::FP16, Device::Cuda),
                                    Tensor::from_host({E + 1}, offsets, Device::Cuda));
    EXPECT_EQ(y.numel(), 0);
}

TEST(GroupedLinearTest, RejectsFp32) {
    constexpr int64_t E = 1;
    constexpr int64_t N = 8;
    constexpr int64_t C = 8;
    const std::vector<int32_t> offsets = {0, 1};
    EXPECT_THROW(grouped_linear(Tensor::from_host({1, C}, std::vector<float>(C, 0.f), Device::Cuda),
                                Tensor({E, N, C}, DType::FP32, Device::Cuda),
                                Tensor::from_host({E + 1}, offsets, Device::Cuda)),
                 std::invalid_argument);
}

TEST(GroupedLinearTest, RejectsUnalignedC) {
    constexpr int64_t E = 1;
    constexpr int64_t N = 8;
    constexpr int64_t C = 4;
    const std::vector<int32_t> offsets = {0, 1};
    const std::vector<__half> row(static_cast<size_t>(C));
    EXPECT_THROW(grouped_linear(Tensor::from_host({1, C}, row, Device::Cuda),
                                Tensor({E, N, C}, DType::FP16, Device::Cuda),
                                Tensor::from_host({E + 1}, offsets, Device::Cuda)),
                 std::invalid_argument);
}

TEST(GroupedLinearTest, RejectsUnalignedN) {
    constexpr int64_t E = 1;
    constexpr int64_t N = 4;
    constexpr int64_t C = 8;
    const std::vector<int32_t> offsets = {0, 1};
    const std::vector<__half> row(C);
    EXPECT_THROW(grouped_linear(Tensor::from_host({1, C}, row, Device::Cuda),
                                Tensor({E, N, C}, DType::FP16, Device::Cuda),
                                Tensor::from_host({E + 1}, offsets, Device::Cuda)),
                 std::invalid_argument);
}
