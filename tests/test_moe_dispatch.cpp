#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <vector>

#include "llm/ops/ops.hpp"

namespace {

using namespace llm;

template <typename T>
T pattern(size_t i);

template <>
inline float pattern<float>(size_t i) {
    return static_cast<float>(i + 1);
}

template <>
inline __half pattern<__half>(size_t i) {
    return __ushort_as_half(static_cast<unsigned short>(i + 1));
}

template <>
inline __nv_bfloat16 pattern<__nv_bfloat16>(size_t i) {
    return __ushort_as_bfloat16(static_cast<unsigned short>(i + 1));
}

template <typename T>
void expect_same_bits(T actual, T expected) {
    unsigned actual_bits = 0;
    unsigned expected_bits = 0;
    std::memcpy(&actual_bits, &actual, sizeof(T));
    std::memcpy(&expected_bits, &expected, sizeof(T));
    EXPECT_EQ(actual_bits, expected_bits);
}

template <typename T>
void run_case(int64_t M, int64_t K, int64_t C, int64_t E, const std::vector<int32_t>& ids) {
    ASSERT_EQ(ids.size(), static_cast<size_t>(M * K));

    std::vector<T> x(static_cast<size_t>(M * C));
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = pattern<T>(i);
    }

    const MoEDispatchResult result = moe_dispatch(Tensor::from_host({M, C}, x, Device::Cuda),
                                                  Tensor::from_host({M, K}, ids, Device::Cuda), E);
    const auto packed = result.packed_x.to_host<T>();
    const auto offsets = result.expert_offsets.to_host<int32_t>();
    const auto slots = result.assignment_to_slot.to_host<int32_t>();

    ASSERT_EQ(result.packed_x.shape(), (std::vector<int64_t>{M * K, C}));
    ASSERT_EQ(result.assignment_to_slot.shape(), (std::vector<int64_t>{M, K}));
    ASSERT_EQ(offsets.size(), static_cast<size_t>(E + 1));
    EXPECT_EQ(offsets.front(), 0);
    EXPECT_EQ(offsets.back(), static_cast<int32_t>(M * K));

    std::vector<int32_t> counts(static_cast<size_t>(E), 0);
    for (int32_t id : ids) {
        ASSERT_GE(id, 0);
        ASSERT_LT(id, static_cast<int32_t>(E));
        ++counts[static_cast<size_t>(id)];
    }
    for (int64_t expert = 0; expert < E; ++expert) {
        EXPECT_EQ(offsets[static_cast<size_t>(expert + 1)] - offsets[static_cast<size_t>(expert)],
                  counts[static_cast<size_t>(expert)]);
    }

    std::vector<bool> seen(static_cast<size_t>(M * K), false);
    for (int64_t i = 0; i < M * K; ++i) {
        const int32_t slot = slots[static_cast<size_t>(i)];
        ASSERT_GE(slot, 0);
        ASSERT_LT(slot, static_cast<int32_t>(M * K));
        ASSERT_FALSE(seen[static_cast<size_t>(slot)]);
        seen[static_cast<size_t>(slot)] = true;

        const int32_t expert = ids[static_cast<size_t>(i)];
        EXPECT_GE(slot, offsets[static_cast<size_t>(expert)]);
        EXPECT_LT(slot, offsets[static_cast<size_t>(expert + 1)]);

        const int64_t token = i / K;
        for (int64_t c = 0; c < C; ++c) {
            expect_same_bits(packed[static_cast<size_t>(slot * C + c)],
                             x[static_cast<size_t>(token * C + c)]);
        }
    }
}

TEST(MoeDispatchTest, PacksTokensByExpert) {
    run_case<float>(3, 2, 4, 3, {2, 0, 1, 2, 0, 1});
}

TEST(MoeDispatchTest, ScalarRow) {
    run_case<float>(2, 2, 1025, 4, {0, 1, 2, 3});
}

TEST(MoeDispatchTest, VectorizedHalf) {
    run_case<__half>(2, 2, 2048, 4, {0, 1, 1, 2});
}

TEST(MoeDispatchTest, VectorizedBFloat16) {
    run_case<__nv_bfloat16>(2, 2, 2048, 4, {0, 1, 1, 2});
}

TEST(MoeDispatchTest, VectorizedBFloat16MultipleIterations) {
    run_case<__nv_bfloat16>(2, 2, 4104, 4, {0, 3, 1, 1});
}

TEST(MoeDispatchTest, ManyExperts) {
    run_case<float>(4, 2, 8, 300, {0, 255, 256, 299, 0, 256, 255, 299});
}

TEST(MoeDispatchTest, SingleExpertAtomics) {
    constexpr int64_t M = 2048;
    run_case<float>(M, 1, 8, 4, std::vector<int32_t>(static_cast<size_t>(M), 0));
}

TEST(MoeDispatchTest, SkipsEmptyExpert) {
    run_case<float>(2, 1, 2, 3, {0, 2});
}

TEST(MoeDispatchTest, EmptyTokenCount) {
    constexpr int64_t K = 2;
    constexpr int64_t C = 4;
    constexpr int64_t E = 3;
    const Tensor tokens({0, C}, DType::FP32, Device::Cuda);
    const Tensor expert_ids({0, K}, DType::INT32, Device::Cuda);
    const MoEDispatchResult result = moe_dispatch(tokens, expert_ids, E);

    EXPECT_EQ(result.packed_x.numel(), 0);
    const auto offsets = result.expert_offsets.to_host<int32_t>();
    ASSERT_EQ(offsets.size(), static_cast<size_t>(E + 1));
    for (int32_t offset : offsets) {
        EXPECT_EQ(offset, 0);
    }
}

}  // namespace
