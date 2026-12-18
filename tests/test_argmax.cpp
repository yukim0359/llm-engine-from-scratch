#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

#include "llm/ops/ops.hpp"
#include "test_utils.hpp"

namespace {

std::vector<int32_t> cpu_argmax_rows(const std::vector<float>& data, int64_t rows, int64_t vocab) {
    std::vector<int32_t> out(static_cast<size_t>(rows));
    for (int64_t r = 0; r < rows; ++r) {
        const float* begin = data.data() + static_cast<size_t>(r * vocab);
        out[static_cast<size_t>(r)] =
            static_cast<int32_t>(std::max_element(begin, begin + vocab) - begin);
    }
    return out;
}

}  // namespace

TEST(ArgmaxTest, MatchesMaxElement) {
    constexpr int64_t B = 4;
    constexpr int64_t V = 17;
    const auto host = random_vector<float>(static_cast<size_t>(B * V), 11);
    Tensor x = Tensor::from_host({B, 1, V}, host, Device::Cuda);
    const auto got = argmax_last_dim(x).to_host<int32_t>();
    EXPECT_EQ(got, cpu_argmax_rows(host, B, V));
}

TEST(ArgmaxTest, TieKeepsSmallerIndex) {
    const std::vector<float> host = {0.f, 4.f, 1.f, 4.f, 9.f, 9.f, 2.f, 9.f};
    Tensor x = Tensor::from_host({2, 4}, host, Device::Cuda);
    EXPECT_EQ(argmax_last_dim(x).to_host<int32_t>(), (std::vector<int32_t>{1, 0}));
}

TEST(ArgmaxTest, NonFiniteIndex) {
    const std::vector<float> host = {
        1.f, std::numeric_limits<float>::quiet_NaN(), 3.f, 0.f, 2.f, 5.f,
    };
    Tensor x = Tensor::from_host({2, 3}, host, Device::Cuda);
    EXPECT_EQ(argmax_last_dim(x).to_host<int32_t>(), (std::vector<int32_t>{-1, 2}));
}
