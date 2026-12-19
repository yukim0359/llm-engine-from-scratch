#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <vector>

#include "llm/model/model.hpp"
#include "llm/ops/ops.hpp"
#include "test_utils.hpp"

namespace {

double silu(double x) {
    return x / (1.0 + std::exp(-x));
}

int32_t better_index(const std::vector<double>& logits, const std::vector<char>& taken) {
    int32_t best = -1;
    for (int32_t i = 0; i < static_cast<int32_t>(logits.size()); ++i) {
        if (taken[static_cast<size_t>(i)]) {
            continue;
        }
        if (best < 0 || logits[static_cast<size_t>(i)] > logits[static_cast<size_t>(best)]) {
            best = i;
        }
    }
    return best;
}

std::vector<double> cpu_moe(const std::vector<float>& x, const std::vector<float>& router,
                            const std::vector<float>& gate_up, const std::vector<float>& down,
                            int64_t M, int64_t C, int64_t E, int64_t K, int64_t I, bool normalize) {
    std::vector<double> y(static_cast<size_t>(M * C), 0.0);
    for (int64_t m = 0; m < M; ++m) {
        std::vector<double> logits(static_cast<size_t>(E));
        for (int64_t e = 0; e < E; ++e) {
            double sum = 0.0;
            for (int64_t c = 0; c < C; ++c) {
                sum += static_cast<double>(x[static_cast<size_t>(m * C + c)]) *
                       static_cast<double>(router[static_cast<size_t>(e * C + c)]);
            }
            logits[static_cast<size_t>(e)] = sum;
        }

        std::vector<char> taken(static_cast<size_t>(E), 0);
        std::vector<int32_t> ids(static_cast<size_t>(K));
        std::vector<double> chosen(static_cast<size_t>(K));
        for (int64_t k = 0; k < K; ++k) {
            const int32_t id = better_index(logits, taken);
            ids[static_cast<size_t>(k)] = id;
            chosen[static_cast<size_t>(k)] = logits[static_cast<size_t>(id)];
            taken[static_cast<size_t>(id)] = 1;
        }

        double max_logit = normalize ? chosen[0] : logits[0];
        const int64_t nprob = normalize ? K : E;
        for (int64_t i = 0; i < nprob; ++i) {
            const double value =
                normalize ? chosen[static_cast<size_t>(i)] : logits[static_cast<size_t>(i)];
            max_logit = std::max(max_logit, value);
        }
        double denom = 0.0;
        for (int64_t i = 0; i < nprob; ++i) {
            const double value =
                normalize ? chosen[static_cast<size_t>(i)] : logits[static_cast<size_t>(i)];
            denom += std::exp(value - max_logit);
        }
        std::vector<double> probs(static_cast<size_t>(K));
        for (int64_t k = 0; k < K; ++k) {
            probs[static_cast<size_t>(k)] =
                std::exp(chosen[static_cast<size_t>(k)] - max_logit) / denom;
        }

        for (int64_t k = 0; k < K; ++k) {
            const int32_t e = ids[static_cast<size_t>(k)];
            std::vector<double> hidden(static_cast<size_t>(I));
            for (int64_t i = 0; i < I; ++i) {
                double gate = 0.0;
                double up = 0.0;
                for (int64_t c = 0; c < C; ++c) {
                    const double xv = x[static_cast<size_t>(m * C + c)];
                    gate += xv * gate_up[static_cast<size_t>((e * (2 * I) + i) * C + c)];
                    up += xv * gate_up[static_cast<size_t>((e * (2 * I) + I + i) * C + c)];
                }
                hidden[static_cast<size_t>(i)] = silu(gate) * up;
            }
            for (int64_t c = 0; c < C; ++c) {
                double sum = 0.0;
                for (int64_t i = 0; i < I; ++i) {
                    sum += hidden[static_cast<size_t>(i)] *
                           down[static_cast<size_t>((e * C + c) * I + i)];
                }
                y[static_cast<size_t>(m * C + c)] += probs[static_cast<size_t>(k)] * sum;
            }
        }
    }
    return y;
}

TEST(MoeTest, MatchesReference) {
    constexpr int64_t B = 1;
    constexpr int64_t S = 2;
    constexpr int64_t C = 4;
    constexpr int64_t E = 3;
    constexpr int64_t K = 2;
    constexpr int64_t I = 4;

    const auto x_host = random_vector<float>(static_cast<size_t>(B * S * C), 11);
    const auto router = random_vector<float>(static_cast<size_t>(E * C), 12);
    const auto gate_up = random_vector<float>(static_cast<size_t>(E * 2 * I * C), 13);
    const auto down = random_vector<float>(static_cast<size_t>(E * C * I), 14);
    const auto expected = cpu_moe(x_host, router, gate_up, down, B * S, C, E, K, I, true);

    MoEWeights weights;
    weights.router = Tensor::from_host({E, C}, router, Device::Cuda);
    weights.gate_up_proj = Tensor::from_host({E, 2 * I, C}, gate_up, Device::Cuda);
    weights.down_proj = Tensor::from_host({E, C, I}, down, Device::Cuda);
    Tensor x = Tensor::from_host({B, S, C}, x_host, Device::Cuda);

    MoEConfig config;
    config.num_experts = E;
    config.num_experts_per_tok = K;
    config.intermediate_size = I;
    config.norm_topk_prob = true;

    Tensor y = moe(x, weights, config);
    ASSERT_EQ(y.shape(), (std::vector<int64_t>{B, S, C}));
    expect_near_vec(y.to_host<float>(), expected);
}

TEST(MoeTest, GroupedGemmMatchesIndexed) {
    constexpr int64_t B = 1;
    constexpr int64_t S = 128;
    constexpr int64_t C = 8;
    constexpr int64_t E = 4;
    constexpr int64_t K = 2;
    constexpr int64_t I = 8;

    const auto x_host = random_vector<__nv_bfloat16>(static_cast<size_t>(B * S * C), 21);
    const auto router = random_vector<__nv_bfloat16>(static_cast<size_t>(E * C), 22);
    const auto gate_up = random_vector<__nv_bfloat16>(static_cast<size_t>(E * 2 * I * C), 23);
    const auto down = random_vector<__nv_bfloat16>(static_cast<size_t>(E * C * I), 24);

    MoEWeights weights;
    weights.router = Tensor::from_host({E, C}, router, Device::Cuda);
    weights.gate_up_proj = Tensor::from_host({E, 2 * I, C}, gate_up, Device::Cuda);
    weights.down_proj = Tensor::from_host({E, C, I}, down, Device::Cuda);
    Tensor x = Tensor::from_host({B, S, C}, x_host, Device::Cuda);

    MoEConfig config;
    config.num_experts = E;
    config.num_experts_per_tok = K;
    config.intermediate_size = I;
    config.norm_topk_prob = true;

    const int64_t M = B * S;
    const Tensor flat = x.view({M, C});
    const RoutingResult route = moe_route(linear(flat, weights.router), K, true);
    const Tensor indexed_gate_up = indexed_linear(flat, weights.gate_up_proj, route.expert_ids);
    const Tensor indexed_hidden = swiglu(indexed_gate_up);
    const Tensor expert_out = indexed_linear(indexed_hidden, weights.down_proj, route.expert_ids);
    const Tensor indexed = moe_combine(expert_out, route.weights);
    const auto indexed_host = indexed.to_host<__nv_bfloat16>();
    std::vector<double> expected(indexed_host.size());
    for (size_t i = 0; i < indexed_host.size(); ++i) {
        expected[i] = to_f32(indexed_host[i]);
    }

    Tensor y = moe(x, weights, config);
    ASSERT_EQ(y.shape(), (std::vector<int64_t>{B, S, C}));
    expect_near_vec(y.to_host<__nv_bfloat16>(), expected);
}

}  // namespace
