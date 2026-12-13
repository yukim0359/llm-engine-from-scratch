#include "llm/runtime/tokenizer.hpp"

#include <stdexcept>

namespace llm {

Tokenizer::Tokenizer(const std::filesystem::path& path) {
    const auto status = processor_.Load(path.string());
    if (!status.ok()) {
        throw std::runtime_error(status.ToString());
    }
}

std::vector<int32_t> Tokenizer::encode(const std::string& text, bool add_bos, bool add_eos) const {
    std::vector<int> pieces;
    const auto status = processor_.Encode(text, &pieces);
    if (!status.ok()) {
        throw std::runtime_error(status.ToString());
    }

    std::vector<int32_t> ids;
    ids.reserve(pieces.size() + static_cast<size_t>(add_bos) + static_cast<size_t>(add_eos));

    if (add_bos) {
        if (bos_id() < 0) {
            throw std::runtime_error("BOS is not defined");
        }
        ids.push_back(bos_id());
    }

    ids.insert(ids.end(), pieces.begin(), pieces.end());

    if (add_eos) {
        if (eos_id() < 0) {
            throw std::runtime_error("EOS is not defined");
        }
        ids.push_back(eos_id());
    }

    return ids;
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids) const {
    std::vector<int> pieces(ids.begin(), ids.end());

    std::string text;
    const auto status = processor_.Decode(pieces, &text);
    if (!status.ok()) {
        throw std::runtime_error(status.ToString());
    }
    return text;
}

int32_t Tokenizer::bos_id() const {
    return processor_.bos_id();
}

int32_t Tokenizer::eos_id() const {
    return processor_.eos_id();
}

int32_t Tokenizer::vocab_size() const {
    return processor_.GetPieceSize();
}

}  // namespace llm
