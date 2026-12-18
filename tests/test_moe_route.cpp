#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <vector>

#include "llm/ops/ops.hpp"

namespace {

using namespace llm;

TEST(MoeRouteTest, NormalizedTopK) {
    const std::vector<float> logits = {1.f, 3.f, 2.f, 0.f};
    Tensor input = Tensor::from_host({1, 4}, logits, Device::Cuda);
    const RoutingResult route = moe_route(input, 2, true);

    EXPECT_EQ(route.expert_ids.to_host<int32_t>(), (std::vector<int32_t>{1, 2}));
    const double e0 = 1.0;
    const double e1 = std::exp(-1.0);
    const double sum = e0 + e1;
    const auto weights = route.weights.to_host<float>();
    EXPECT_NEAR(weights[0], e0 / sum, 1e-5);
    EXPECT_NEAR(weights[1], e1 / sum, 1e-5);
}

TEST(MoeRouteTest, TieKeepsSmallerIndex) {
    Tensor input = Tensor::from_host({1, 3}, std::vector<float>{5.f, 5.f, 1.f}, Device::Cuda);
    const RoutingResult route = moe_route(input, 2, true);

    EXPECT_EQ(route.expert_ids.to_host<int32_t>(), (std::vector<int32_t>{0, 1}));
    const auto weights = route.weights.to_host<float>();
    EXPECT_NEAR(weights[0], 0.5f, 1e-5);
    EXPECT_NEAR(weights[1], 0.5f, 1e-5);
}

TEST(MoeRouteTest, FullSoftmaxWeights) {
    Tensor input = Tensor::from_host({1, 2}, std::vector<float>{0.f, 0.f}, Device::Cuda);
    const RoutingResult route = moe_route(input, 1, false);

    EXPECT_EQ(route.expert_ids.to_host<int32_t>(), (std::vector<int32_t>{0}));
    EXPECT_NEAR(route.weights.to_host<float>()[0], 0.5f, 1e-5);
}

TEST(MoeRouteTest, NonFiniteLogitReturnsValidIdsAndNaNWeights) {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    Tensor input = Tensor::from_host(
        {2, 4}, std::vector<float>{1.f, nan, 0.f, 2.f, 1.f, 2.f, inf, 0.f}, Device::Cuda);
    const RoutingResult route = moe_route(input, 2, true);

    EXPECT_EQ(route.expert_ids.to_host<int32_t>(), (std::vector<int32_t>{0, 1, 0, 1}));
    for (float weight : route.weights.to_host<float>()) {
        EXPECT_TRUE(std::isnan(weight));
    }
}

TEST(MoeRouteTest, CrossWarpAndMultipleExpertsPerThread) {
    constexpr int64_t E = 257;

    std::vector<float> logits(E, -3.f);
    logits[31] = 5.f;
    logits[32] = 5.f;
    logits[127] = 6.f;
    logits[128] = 7.f;
    logits[256] = 7.f;

    Tensor input = Tensor::from_host({1, E}, logits, Device::Cuda);
    const RoutingResult route = moe_route(input, 5, true);

    EXPECT_EQ(route.expert_ids.to_host<int32_t>(), (std::vector<int32_t>{128, 256, 127, 31, 32}));
}

TEST(MoeRouteTest, RejectsTopKPastExpertCount) {
    Tensor input = Tensor::from_host({1, 2}, std::vector<float>{1.f, 2.f}, Device::Cuda);
    EXPECT_THROW(moe_route(input, 3, true), std::invalid_argument);
}

TEST(MoeRouteTest, EmptyTokens) {
    Tensor input({0, 4}, DType::FP32, Device::Cuda);
    const RoutingResult route = moe_route(input, 2, true);
    EXPECT_EQ(route.expert_ids.shape(), (std::vector<int64_t>{0, 2}));
    EXPECT_EQ(route.weights.shape(), (std::vector<int64_t>{0, 2}));
}

}  // namespace
