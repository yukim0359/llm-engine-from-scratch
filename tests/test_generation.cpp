#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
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
                                        .eos_token_ids = std::vector<int32_t>{},
                                    });
    ASSERT_EQ(one_step.size(), prompt.size() + 1);
    const int32_t first_new = one_step.back();

    auto stopped = generate_greedy(model, prompt,
                                   {
                                       .max_new_tokens = 16,
                                       .eos_token_ids = std::vector<int32_t>{first_new},
                                   });
    EXPECT_EQ(stopped, one_step);
}

TEST(GenerationTest, AnyListedEosStops) {
    const auto cfg = tiny_config(/*layers=*/1);
    Model model = make_model<float>(cfg, /*seed=*/12);
    const std::vector<int32_t> prompt = {1, 2, 3};
    GenerationConfig open{
        .max_new_tokens = 4,
        .eos_token_ids = std::vector<int32_t>{},
    };
    const auto full = generate_greedy(model, prompt, open);
    ASSERT_EQ(full.size(), prompt.size() + 4);
    const int32_t later = full[prompt.size() + 1];
    const std::vector<int32_t> eos_ids = {later, 100};

    GenerationConfig stop{
        .max_new_tokens = 4,
        .eos_token_ids = eos_ids,
    };
    const auto stopped = generate_greedy(model, prompt, stop);
    const auto hit =
        std::find_if(std::next(full.begin(), static_cast<std::ptrdiff_t>(prompt.size())),
                     full.end(), [&](int32_t token) {
                         return std::find(eos_ids.begin(), eos_ids.end(), token) != eos_ids.end();
                     });
    ASSERT_NE(hit, full.end());
    EXPECT_EQ(stopped, std::vector<int32_t>(full.begin(), hit + 1));
}

TEST(GenerationTest, MaxNewTokens) {
    const auto cfg = tiny_config(/*layers=*/1);
    Model model = make_model<float>(cfg, /*seed=*/22);

    const std::vector<int32_t> prompt = {5, 6};
    auto out = generate_greedy(model, prompt,
                               {
                                   .max_new_tokens = 3,
                                   .eos_token_ids = std::vector<int32_t>{},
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
                                   .eos_token_ids = std::vector<int32_t>{},
                               });
    EXPECT_EQ(out.size(), 5u);
}

TEST(GenerationTest, BatchMatchesSingleRequests) {
    const auto cfg = tiny_config(/*layers=*/1);
    Model model = make_model<float>(cfg, /*seed=*/51);
    const TokenBatch prompts = {{1, 2, 3}, {4, 5, 6}, {7, 8, 9}};
    GenerationConfig config{
        .max_new_tokens = 4,
        .eos_token_ids = std::vector<int32_t>{},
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
        .eos_token_ids = std::vector<int32_t>{},
        .use_kv_cache = true,
    };
    const int32_t eos = generate_greedy(model, prompts[0], probe).back();

    GenerationConfig config{
        .max_new_tokens = 5,
        .eos_token_ids = std::vector<int32_t>{eos},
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

TEST(GenerationTest, CudaGraphRejectsUnsupportedConfig) {
    const auto cfg = tiny_config(/*layers=*/1);
    Model model = make_model<float>(cfg, /*seed=*/71);
    GenerationConfig config{
        .max_new_tokens = 2,
        .eos_token_ids = std::vector<int32_t>{},
        .use_kv_cache = true,
        .use_cuda_graph = true,
    };
    const TokenBatch prompts = {{1, 2, 3}, {4, 5, 6}};
    EXPECT_THROW(generate_greedy_batch(model, prompts, config), std::invalid_argument);

    config.use_kv_cache = false;
    EXPECT_THROW(generate_greedy(model, {1, 2, 3}, config), std::invalid_argument);
}

TEST(GenerationTest, UnequalPromptLengths) {
    const auto cfg = tiny_config(/*layers=*/1);
    Model model = make_model<float>(cfg, /*seed=*/65);
    const TokenBatch unequal = {{1, 2}, {3}};
    const TokenBatch empty;
    EXPECT_THROW(generate_greedy_batch(model, unequal), std::invalid_argument);
    EXPECT_THROW(generate_greedy_batch(model, empty), std::invalid_argument);
}

TEST(GenerationTest, EmptyPrompt) {
    const auto cfg = tiny_config(/*layers=*/1);
    Model model = make_model<float>(cfg, /*seed=*/44);

    EXPECT_THROW(generate_greedy(model, {}, {.max_new_tokens = 8}), std::invalid_argument);
}
