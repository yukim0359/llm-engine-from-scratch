#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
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

struct TempDir {
    fs::path path;
    explicit TempDir(fs::path p) : path(std::move(p)) {
        fs::remove_all(path);
        fs::create_directories(path);
    }
    ~TempDir() { fs::remove_all(path); }
};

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

TEST(TokenizerTest, ModelDirectoryUsesSentencePiece) {
    const Tokenizer tok(tokenizer_model_path().parent_path());
    EXPECT_EQ(tok.bos_id(), 1);
    EXPECT_EQ(tok.eos_id(), 2);
    // TinyLlama omits add_bos_token. SentencePiece then prepends BOS.
    EXPECT_EQ(tok.encode("The capital of Japan is"),
              (std::vector<int32_t>{1, 450, 7483, 310, 5546, 338}));
}

TEST(TokenizerTest, SentencePieceAddBosDefaultsToTrue) {
    const auto model = tokenizer_model_path();
    TempDir root{fs::temp_directory_path() / "llm-tokenizer-add-bos"};
    const std::string text = "The capital of Japan is";
    const std::vector<int32_t> pieces = {450, 7483, 310, 5546, 338};
    const std::vector<int32_t> with_bos = {1, 450, 7483, 310, 5546, 338};

    const auto write_dir = [&](const char* name, const char* add_bos_field) {
        const auto dir = root.path / name;
        fs::create_directories(dir);
        fs::copy_file(model, dir / "tokenizer.model");
        std::ofstream out(dir / "tokenizer_config.json");
        out << "{\n"
            << "  \"bos_token\": \"<s>\",\n"
            << "  \"eos_token\": \"</s>\",\n"
            << "  \"tokenizer_class\": \"Qwen2Tokenizer\"";
        if (add_bos_field != nullptr) {
            out << ",\n  \"add_bos_token\": " << add_bos_field;
        }
        out << "\n}\n";
        return dir;
    };

    EXPECT_EQ(Tokenizer(write_dir("missing", nullptr)).encode(text), with_bos);
    EXPECT_EQ(Tokenizer(write_dir("disabled", "false")).encode(text), pieces);
}

TEST(TokenizerTest, MistralMatchesHuggingFace) {
    const fs::path dir = tokenizer_model_path().parent_path().parent_path() / "Mistral-7B-v0.3";
    if (!fs::exists(dir / "tokenizer.model")) {
        GTEST_SKIP() << "Mistral tokenizer is not available";
    }
    const Tokenizer tok(dir);
    EXPECT_EQ(tok.encode("The capital of Japan is"),
              (std::vector<int32_t>{1, 1183, 6333, 1070, 5488, 1117}));
}

TEST(TokenizerTest, Qwen3) {
#ifdef QWEN3_MODEL_DIR
    const fs::path dir{QWEN3_MODEL_DIR};
#else
    const fs::path dir{"models/Qwen3-8B"};
#endif
    if (!fs::exists(dir / "tokenizer.json")) {
        GTEST_SKIP() << "Qwen3 tokenizer is not available";
    }
    const Tokenizer tok(dir);
    EXPECT_EQ(tok.vocab_size(), 151669);
    EXPECT_LT(tok.bos_id(), 0);
    EXPECT_EQ(tok.eos_id(), 151645);

    const std::string text = "The capital of Japan is";
    // tokenizer.json post_processor is ByteLevel and adds no BOS or EOS.
    const std::vector<int32_t> ids = {785, 6722, 315, 6323, 374};
    EXPECT_EQ(tok.encode(text), ids);
    EXPECT_EQ(tok.encode(text, /*add_bos=*/false, /*add_eos=*/false), ids);
    EXPECT_EQ(tok.decode(ids), text);
    EXPECT_EQ(tok.decode({}), "");

    auto with_eos = ids;
    with_eos.push_back(tok.eos_id());
    EXPECT_EQ(tok.encode(text, /*add_bos=*/false, /*add_eos=*/true), with_eos);
    EXPECT_THROW(tok.encode(text, /*add_bos=*/true, /*add_eos=*/false), std::runtime_error);
}

TEST(TokenizerTest, HuggingFacePostProcessor) {
    TempDir root{fs::temp_directory_path() / "llm-tokenizer-post-processor"};
    {
        std::ofstream config(root.path / "tokenizer_config.json");
        config << "{\n"
               << "  \"add_bos_token\": false,\n"
               << "  \"bos_token\": \"<s>\",\n"
               << "  \"eos_token\": \"</s>\",\n"
               << "  \"tokenizer_class\": \"WordLevel\"\n"
               << "}\n";
        std::ofstream model(root.path / "tokenizer.json");
        model << R"({
  "version": "1.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [
    {"id": 0, "content": "<s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 1, "content": "</s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
  ],
  "normalizer": null,
  "pre_tokenizer": {"type": "Whitespace"},
  "post_processor": {
    "type": "TemplateProcessing",
    "single": [
      {"SpecialToken": {"id": "<s>", "type_id": 0}},
      {"Sequence": {"id": "A", "type_id": 0}},
      {"SpecialToken": {"id": "</s>", "type_id": 0}}
    ],
    "pair": [
      {"SpecialToken": {"id": "<s>", "type_id": 0}},
      {"Sequence": {"id": "A", "type_id": 0}},
      {"SpecialToken": {"id": "</s>", "type_id": 0}},
      {"Sequence": {"id": "B", "type_id": 1}},
      {"SpecialToken": {"id": "</s>", "type_id": 1}}
    ],
    "special_tokens": {
      "<s>": {"id": "<s>", "ids": [0], "tokens": ["<s>"]},
      "</s>": {"id": "</s>", "ids": [1], "tokens": ["</s>"]}
    }
  },
  "decoder": null,
  "model": {
    "type": "WordLevel",
    "vocab": {"<s>": 0, "</s>": 1, "hello": 2, "world": 3},
    "unk_token": "<s>"
  }
})";
    }

    const Tokenizer tok(root.path);
    EXPECT_EQ(tok.bos_id(), 0);
    EXPECT_EQ(tok.eos_id(), 1);
    EXPECT_EQ(tok.encode("hello world"), (std::vector<int32_t>{0, 2, 3, 1}));
    EXPECT_EQ(tok.encode("hello world", /*add_bos=*/false, /*add_eos=*/false),
              (std::vector<int32_t>{2, 3}));
    EXPECT_EQ(tok.encode("hello world", /*add_bos=*/true, /*add_eos=*/false),
              (std::vector<int32_t>{0, 2, 3}));
}
