#include <gtest/gtest.h>

#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include "llm/runtime/tokenizer.hpp"

using namespace llm;

namespace {

namespace fs = std::filesystem;

fs::path tokenizer_model_path() {
#ifdef TOKENIZER_MODEL_PATH
    return fs::path{TOKENIZER_MODEL_PATH};
#else
    // Fallbacks when running the binary from the build tree or repo root.
    const std::vector<fs::path> candidates = {
        fs::path("models/tinyllama/tokenizer.model"),
        fs::path("../models/tinyllama/tokenizer.model"),
        fs::path("../../models/tinyllama/tokenizer.model"),
    };
    for (const auto& p : candidates) {
        if (fs::exists(p)) {
            return p;
        }
    }
    throw std::runtime_error("tokenizer.model not found; set TOKENIZER_MODEL_PATH");
#endif
}

}  // namespace

TEST(TokenizerTest, VocabularySize) {
    const Tokenizer tok(tokenizer_model_path());
    EXPECT_EQ(tok.vocab_size(), 32000);
}

TEST(TokenizerTest, SpecialTokens) {
    const Tokenizer tok(tokenizer_model_path());
    EXPECT_EQ(tok.bos_id(), 1);
    EXPECT_EQ(tok.eos_id(), 2);

    auto expected = tok.encode("hi", /*add_bos=*/false, /*add_eos=*/false);
    ASSERT_FALSE(expected.empty());
    EXPECT_NE(expected.front(), tok.bos_id());

    expected.insert(expected.begin(), tok.bos_id());
    EXPECT_EQ(tok.encode("hi", /*add_bos=*/true, /*add_eos=*/false), expected);

    expected.push_back(tok.eos_id());
    EXPECT_EQ(tok.encode("hi", /*add_bos=*/true, /*add_eos=*/true), expected);
}

TEST(TokenizerTest, Encode) {
    const Tokenizer tok(tokenizer_model_path());
    // Matches Hugging Face AutoTokenizer.encode(..., add_special_tokens=True).
    const auto ids = tok.encode("The capital of Japan is", /*add_bos=*/true, /*add_eos=*/false);
    EXPECT_EQ(ids, (std::vector<int32_t>{1, 450, 7483, 310, 5546, 338}));
}

TEST(TokenizerTest, Decode) {
    const Tokenizer tok(tokenizer_model_path());
    const std::vector<int32_t> ids = {1, 450, 7483, 310, 5546, 338};
    EXPECT_EQ(tok.decode(ids), "The capital of Japan is");
}

TEST(TokenizerTest, RoundTrip) {
    const Tokenizer tok(tokenizer_model_path());
    const std::string text = "Hello world, this is a small tokenizer test.";
    const auto ids = tok.encode(text, /*add_bos=*/false, /*add_eos=*/false);
    EXPECT_FALSE(ids.empty());
    EXPECT_EQ(tok.decode(ids), text);
}

TEST(TokenizerTest, EmptyInput) {
    const Tokenizer tok(tokenizer_model_path());
    EXPECT_EQ(tok.encode("", /*add_bos=*/true, /*add_eos=*/false), (std::vector<int32_t>{1}));
    EXPECT_TRUE(tok.encode("", /*add_bos=*/false, /*add_eos=*/false).empty());
    EXPECT_EQ(tok.decode({}), "");
}

TEST(TokenizerTest, InvalidPath) {
    EXPECT_THROW(Tokenizer("/no/such/tokenizer.model"), std::runtime_error);
}
