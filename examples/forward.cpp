#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "llm/model/model_loader.hpp"

using namespace llm;

namespace {

void write_logits(const Tensor& logits, const std::string& path) {
    auto host = logits.to(Device::Cpu, DType::FP32);
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(host.data<float>()),
              static_cast<std::streamsize>(host.numel() * sizeof(float)));
    out.close();
    if (!out) {
        throw std::runtime_error("failed to write logits: " + path);
    }
    std::cout << path << " numel=" << host.numel() << '\n';
}

DType parse_dtype(const std::string& s) {
    if (s == "fp32" || s == "FP32") {
        return DType::FP32;
    }
    if (s == "bf16" || s == "BF16") {
        return DType::BF16;
    }
    if (s == "fp16" || s == "FP16") {
        return DType::FP16;
    }
    throw std::invalid_argument("unsupported dtype: " + s);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 4 && argc != 5) {
        std::cerr << "Usage: forward <model_dir> <prefill_out> <decode_out> [dtype=fp32]\n";
        return 1;
    }

    const DType dtype = (argc == 5) ? parse_dtype(argv[4]) : DType::FP32;
    auto model = load_model(argv[1], dtype);

    const std::vector<int32_t> prefill_tokens = {1, 100, 200, 300};
    const std::vector<int32_t> decode_tokens = {400};
    const int64_t Sp = static_cast<int64_t>(prefill_tokens.size());

    std::vector<int32_t> prefill_pos(prefill_tokens.size());
    std::iota(prefill_pos.begin(), prefill_pos.end(), 0);

    auto prefill_ids = Tensor::from_host({1, Sp}, prefill_tokens, Device::Cuda);
    auto prefill_positions = Tensor::from_host({1, Sp}, prefill_pos, Device::Cuda);

    auto cache = model.make_kv_cache(Sp + 1);
    auto prefill_logits = model.forward(prefill_ids, prefill_positions, &cache);
    write_logits(prefill_logits, argv[2]);

    auto decode_ids = Tensor::from_host({1, 1}, decode_tokens, Device::Cuda);
    auto decode_positions = Tensor::from_host({1, 1}, std::vector<int32_t>{4}, Device::Cuda);
    auto decode_logits = model.forward(decode_ids, decode_positions, &cache);
    write_logits(decode_logits, argv[3]);

    std::cout << "Forward completed (prefill+decode)\n";
    return 0;
}
