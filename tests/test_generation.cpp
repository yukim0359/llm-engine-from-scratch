#include <gtest/gtest.h>

#include <cstdint>
#include <stdexcept>
#include <vector>

#include "llm/runtime/generation.hpp"
#include "test_model_utils.hpp"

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

TEST(GenerationTest, BatchMatchesSingleRequests) {
    const auto cfg = tiny_config(/*layers=*/1);
    Model model = make_model<float>(cfg, /*seed=*/51);
    const TokenBatch prompts = {{1, 2, 3}, {4, 5, 6}, {7, 8, 9}};
    GenerationConfig config{
        .max_new_tokens = 4,
        .eos_token_id = -1,
        .use_kv_cache = true,
    };
    const TokenBatch batched = generate_greedy_batch(model, prompts, config);
    ASSERT_EQ(batched.size(), prompts.size());
    for (size_t i = 0; i < prompts.size(); ++i) {
        EXPECT_EQ(batched[i], generate_greedy(model, prompts[i], config));
    }

    config.use_kv_cache = false;
    const TokenBatch uncached = generate_greedy_batch(model, prompts, config);
    for (size_t i = 0; i < prompts.size(); ++i) {
        EXPECT_EQ(uncached[i], generate_greedy(model, prompts[i], config));
    }
}

TEST(GenerationTest, DifferentEosTimes) {
    const auto cfg = tiny_config(/*layers=*/1);
    Model model = make_model<float>(cfg, /*seed=*/63);
    const TokenBatch prompts = {{1, 2, 3}, {8, 7, 6}};
    GenerationConfig probe{
        .max_new_tokens = 1,
        .eos_token_id = -1,
        .use_kv_cache = true,
    };
    const int32_t eos = generate_greedy(model, prompts[0], probe).back();

    GenerationConfig config{
        .max_new_tokens = 5,
        .eos_token_id = eos,
        .use_kv_cache = true,
    };
    std::vector<int> callbacks(prompts.size(), 0);
    const TokenBatch batched =
        generate_greedy_batch(model, prompts, config,
                              [&](size_t index, int32_t) { ++callbacks[static_cast<int>(index)]; });

    ASSERT_EQ(batched.size(), 2u);
    for (size_t i = 0; i < prompts.size(); ++i) {
        const auto single = generate_greedy(model, prompts[i], config);
        EXPECT_EQ(batched[i], single);
        EXPECT_EQ(callbacks[static_cast<int>(i)],
                  static_cast<int>(single.size() - prompts[i].size()));
    }
    EXPECT_EQ(batched[0].back(), eos);
}

TEST(GenerationTest, UnequalPromptLengths) {
    const auto cfg = tiny_config(/*layers=*/1);
    Model model = make_model<float>(cfg, /*seed=*/65);
    EXPECT_THROW(generate_greedy_batch(model, {{1, 2}, {3}}), std::invalid_argument);
    EXPECT_THROW(generate_greedy_batch(model, {}), std::invalid_argument);
}

TEST(GenerationTest, EmptyPrompt) {
    const auto cfg = tiny_config(/*layers=*/1);
    Model model = make_model<float>(cfg, /*seed=*/44);

    EXPECT_THROW(generate_greedy(model, {}, {.max_new_tokens = 8}), std::invalid_argument);
}
