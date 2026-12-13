#include <gtest/gtest.h>

#include <cstdint>
#include <stdexcept>
#include <vector>

#include "llm/runtime/generation.hpp"
#include "test_model_utils.hpp"

namespace {

Tensor logits_from_host(int64_t S, int64_t V, const std::vector<float>& data) {
    return Tensor::from_host({1, S, V}, data, Device::Cpu);
}

}  // namespace

TEST(GenerationTest, GreedyNextToken) {
    constexpr int64_t S = 2;
    constexpr int64_t V = 4;
    // Last position: values [0.1, 0.5, 2.0, 1.0] -> argmax 2
    std::vector<float> data = {
        9.f,  9.f,  9.f,  9.f,  // ignored
        0.1f, 0.5f, 2.0f, 1.0f,
    };
    EXPECT_EQ(greedy_next_token(logits_from_host(S, V, data)), 2);
}

TEST(GenerationTest, CudaBF16Logits) {
    auto logits = logits_from_host(2, 4,
                                   {
                                       9.f,
                                       9.f,
                                       9.f,
                                       9.f,
                                       0.1f,
                                       0.5f,
                                       2.f,
                                       1.f,
                                   })
                      .to(Device::Cuda, DType::BF16);

    EXPECT_EQ(greedy_next_token(logits), 2);
}

TEST(GenerationTest, IgnorePreviousLogits) {
    constexpr int64_t S = 3;
    constexpr int64_t V = 4;
    // Position 0 has a huge peak at vocab 1; last position peaks at vocab 3.
    std::vector<float> data = {
        0.f, 100.f, 0.f, 0.f,  // pos 0
        0.f, 50.f,  0.f, 0.f,  // pos 1
        1.f, 2.f,   3.f, 4.f,  // pos 2 -> argmax 3
    };
    EXPECT_EQ(greedy_next_token(logits_from_host(S, V, data)), 3);
}

TEST(GenerationTest, TieBreaking) {
    constexpr int64_t S = 1;
    constexpr int64_t V = 5;
    // Equal maxima at indices 1 and 3; std::max_element picks the first.
    std::vector<float> data = {0.f, 7.f, 3.f, 7.f, 1.f};
    EXPECT_EQ(greedy_next_token(logits_from_host(S, V, data)), 1);
}

TEST(GenerationTest, EOSStopping) {
    const auto cfg = tiny_config(/*layers=*/1);
    Model model = make_model<float>(cfg, /*seed=*/11);

    const std::vector<int32_t> prompt = {1, 2, 3};
    auto one_step = generate_greedy(model, prompt,
                                    {
                                        .max_new_tokens = 1,
                                        .eos_token_id = -1,
                                    });
    ASSERT_EQ(one_step.size(), prompt.size() + 1);
    const int32_t first_new = one_step.back();

    auto stopped = generate_greedy(model, prompt,
                                   {
                                       .max_new_tokens = 16,
                                       .eos_token_id = first_new,
                                   });
    EXPECT_EQ(stopped, one_step);
}

TEST(GenerationTest, MaxNewTokens) {
    const auto cfg = tiny_config(/*layers=*/1);
    Model model = make_model<float>(cfg, /*seed=*/22);

    const std::vector<int32_t> prompt = {5, 6};
    auto out = generate_greedy(model, prompt,
                               {
                                   .max_new_tokens = 3,
                                   .eos_token_id = -1,
                               });
    ASSERT_EQ(out.size(), prompt.size() + 3);
    EXPECT_EQ(std::vector<int32_t>(out.begin(), out.begin() + 2), prompt);
}

TEST(GenerationTest, MaxSequenceLength) {
    auto cfg = tiny_config(/*layers=*/1);
    cfg.max_position_embeddings = 5;
    Model model = make_model<float>(cfg, /*seed=*/33);

    const std::vector<int32_t> prompt = {1, 2, 3};
    auto out = generate_greedy(model, prompt,
                               {
                                   .max_new_tokens = 100,
                                   .eos_token_id = -1,
                               });
    EXPECT_EQ(out.size(), 5u);
}

TEST(GenerationTest, EmptyPrompt) {
    const auto cfg = tiny_config(/*layers=*/1);
    Model model = make_model<float>(cfg, /*seed=*/44);

    EXPECT_THROW(generate_greedy(model, {}, {.max_new_tokens = 8}), std::invalid_argument);
}
