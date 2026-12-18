#include "llm/runtime/tokenizer.hpp"

#include <sentencepiece_processor.h>
#include <tokenizers_c.h>

#include <cstdint>
#include <fstream>
#include <limits>
#include <nlohmann/json.hpp>
#include <optional>
#include <sstream>
#include <stdexcept>

namespace llm {
namespace {

namespace fs = std::filesystem;

std::string read_file(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("failed to load tokenizer: " + path.string());
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

std::optional<std::string> json_token(const nlohmann::json& j, const char* key) {
    if (!j.contains(key) || j.at(key).is_null()) {
        return std::nullopt;
    }
    const auto& value = j.at(key);
    if (value.is_string()) {
        return value.get<std::string>();
    }
    if (value.is_object() && value.contains("content") && value.at("content").is_string()) {
        return value.at("content").get<std::string>();
    }
    return std::nullopt;
}

int32_t hf_token_id(TokenizerHandle handle, const std::optional<std::string>& token) {
    if (!token || token->empty()) {
        return -1;
    }
    int32_t id = -1;
    tokenizers_token_to_id(handle, token->data(), token->size(), &id);
    return id;
}

struct TokenizerFiles {
    fs::path model;
    fs::path config;
    bool huggingface = false;
};

TokenizerFiles resolve_tokenizer(const fs::path& path) {
    if (!fs::exists(path)) {
        throw std::runtime_error("failed to load tokenizer: " + path.string());
    }
    TokenizerFiles files;
    if (fs::is_directory(path)) {
        files.config = path / "tokenizer_config.json";
        if (fs::exists(path / "tokenizer.model")) {
            files.model = path / "tokenizer.model";
        } else if (fs::exists(path / "tokenizer.json")) {
            files.model = path / "tokenizer.json";
            files.huggingface = true;
        } else {
            throw std::runtime_error("failed to load tokenizer: " + path.string());
        }
        return files;
    }
    files.model = path;
    files.config = path.parent_path() / "tokenizer_config.json";
    files.huggingface = path.extension() == ".json";
    return files;
}

}  // namespace

struct Tokenizer::Impl {
    sentencepiece::SentencePieceProcessor sentencepiece;
    TokenizerHandle huggingface = nullptr;
    int32_t bos = -1;
    int32_t eos = -1;
    int32_t vocab = 0;
    bool add_bos = true;

    ~Impl() {
        if (huggingface != nullptr) {
            tokenizers_free(huggingface);
        }
    }

    std::vector<int32_t> encode_hf(const std::string& text, bool add_special_tokens) const {
        TokenizerEncodeResult result{};
        tokenizers_encode(huggingface, text.data(), text.size(),
                          static_cast<int>(add_special_tokens), &result);
        std::vector<int32_t> ids;
        if (result.len > 0 && result.token_ids != nullptr) {
            ids.assign(result.token_ids, result.token_ids + result.len);
        }
        tokenizers_free_encode_results(&result, 1);
        return ids;
    }
};

Tokenizer::Tokenizer(const fs::path& path) : impl_(std::make_unique<Impl>()) {
    const TokenizerFiles files = resolve_tokenizer(path);

    std::optional<std::string> bos_token;
    std::optional<std::string> eos_token;
    if (fs::exists(files.config)) {
        const auto config = nlohmann::json::parse(read_file(files.config));
        if (!files.huggingface) {
            impl_->add_bos = config.value("add_bos_token", true);
        }
        bos_token = json_token(config, "bos_token");
        eos_token = json_token(config, "eos_token");
    }

    if (!files.huggingface) {
        const auto status = impl_->sentencepiece.Load(files.model.string());
        if (!status.ok()) {
            throw std::runtime_error("failed to load tokenizer: " + status.ToString());
        }
        impl_->bos = impl_->sentencepiece.bos_id();
        impl_->eos = impl_->sentencepiece.eos_id();
        impl_->vocab = impl_->sentencepiece.GetPieceSize();
        return;
    }

    const std::string blob = read_file(files.model);
    impl_->huggingface = tokenizers_new_from_str(blob.data(), blob.size());
    if (impl_->huggingface == nullptr) {
        throw std::runtime_error("failed to load tokenizer: " + files.model.string());
    }
    size_t vocab = 0;
    tokenizers_get_vocab_size(impl_->huggingface, &vocab);
    if (vocab > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        throw std::runtime_error("tokenizer vocabulary does not fit in int32");
    }
    impl_->vocab = static_cast<int32_t>(vocab);
    impl_->bos = hf_token_id(impl_->huggingface, bos_token);
    impl_->eos = hf_token_id(impl_->huggingface, eos_token);
}

Tokenizer::~Tokenizer() = default;
Tokenizer::Tokenizer(Tokenizer&&) noexcept = default;
Tokenizer& Tokenizer::operator=(Tokenizer&&) noexcept = default;

std::vector<int32_t> Tokenizer::encode(const std::string& text) const {
    if (impl_->huggingface != nullptr) {
        return impl_->encode_hf(text, /*add_special_tokens=*/true);
    }
    return encode(text, impl_->add_bos, false);
}

std::vector<int32_t> Tokenizer::encode(const std::string& text, bool add_bos, bool add_eos) const {
    std::vector<int32_t> ids;
    if (impl_->huggingface == nullptr) {
        const auto status = impl_->sentencepiece.Encode(text, &ids);
        if (!status.ok()) {
            throw std::runtime_error("tokenize failed: " + status.ToString());
        }
    } else {
        ids = impl_->encode_hf(text, /*add_special_tokens=*/false);
    }
    if (add_bos) {
        if (impl_->bos < 0) {
            throw std::runtime_error("BOS id is not available");
        }
        ids.insert(ids.begin(), impl_->bos);
    }
    if (add_eos) {
        if (impl_->eos < 0) {
            throw std::runtime_error("EOS id is not available");
        }
        ids.push_back(impl_->eos);
    }
    return ids;
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids) const {
    // from_raw_parts requires a non-null pointer even when the length is zero.
    if (ids.empty()) {
        return {};
    }
    if (impl_->huggingface == nullptr) {
        std::string text;
        const auto status = impl_->sentencepiece.Decode(ids, &text);
        if (!status.ok()) {
            throw std::runtime_error("detokenize failed: " + status.ToString());
        }
        return text;
    }
    tokenizers_decode(impl_->huggingface, reinterpret_cast<const uint32_t*>(ids.data()), ids.size(),
                      0);
    const char* data = nullptr;
    size_t len = 0;
    tokenizers_get_decode_str(impl_->huggingface, &data, &len);
    if (data == nullptr) {
        return {};
    }
    return std::string(data, len);
}

int32_t Tokenizer::bos_id() const {
    return impl_->bos;
}
int32_t Tokenizer::eos_id() const {
    return impl_->eos;
}
int32_t Tokenizer::vocab_size() const {
    return impl_->vocab;
}

}  // namespace llm
