#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace llm {

// SentencePiece for tokenizer.model, Hugging Face JSON for tokenizer.json.
// A model directory selects whichever file it ships.
class Tokenizer {
public:
    explicit Tokenizer(const std::filesystem::path& path);
    ~Tokenizer();

    Tokenizer(Tokenizer&&) noexcept;
    Tokenizer& operator=(Tokenizer&&) noexcept;
    Tokenizer(const Tokenizer&) = delete;
    Tokenizer& operator=(const Tokenizer&) = delete;

    // Hugging Face runs the tokenizer's post_processor. SentencePiece follows
    // add_bos_token, and a missing key prepends BOS.
    std::vector<int32_t> encode(const std::string& text) const;
    std::vector<int32_t> encode(const std::string& text, bool add_bos, bool add_eos) const;

    std::string decode(const std::vector<int32_t>& ids) const;

    int32_t bos_id() const;
    int32_t eos_id() const;
    int32_t vocab_size() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace llm
