#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "llm/model/model_loader.hpp"

using namespace llm;

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "Usage: forward <model_dir> <output>\n";
        return 1;
    }

    auto model = load_model(argv[1], DType::FP32);

    const std::vector<int32_t> tokens = {1, 100, 200, 300};
    const int64_t S = static_cast<int64_t>(tokens.size());

    std::vector<int32_t> positions(tokens.size());
    std::iota(positions.begin(), positions.end(), 0);

    auto ids = Tensor::from_host({1, S}, tokens, Device::Cuda);
    auto pos = Tensor::from_host({1, S}, positions, Device::Cuda);

    auto logits = model.forward(ids, pos);
    auto host = logits.to(Device::Cpu, DType::FP32);

    std::ofstream out(argv[2], std::ios::binary);
    out.write(reinterpret_cast<const char*>(host.data<float>()),
              static_cast<std::streamsize>(host.numel() * sizeof(float)));
    out.close();
    if (!out) {
        throw std::runtime_error("failed to write logits");
    }

    std::cout << "Forward completed\n";
    std::cout << "Logits numel: " << host.numel() << '\n';
    return 0;
}
