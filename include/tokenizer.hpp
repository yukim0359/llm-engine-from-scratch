#pragma once

#include <sentencepiece_processor.h>

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace llm {

class Tokenizer {
public:
    explicit Tokenizer(const std::filesystem::path& path);

    std::vector<int32_t> encode(const std::string& text, bool add_bos = true,
                                bool add_eos = false) const;

    std::string decode(const std::vector<int32_t>& ids) const;

    int32_t bos_id() const;
    int32_t eos_id() const;
    int32_t vocab_size() const;

private:
    sentencepiece::SentencePieceProcessor processor_;
};

}  // namespace llm
