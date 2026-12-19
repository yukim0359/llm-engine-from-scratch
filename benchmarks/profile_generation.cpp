#include <cuda_profiler_api.h>

#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "llm/core/cuda_check.hpp"
#include "llm/core/cuda_context.hpp"
#include "llm/model/model_loader.hpp"
#include "llm/runtime/generation.hpp"

using namespace llm;

std::vector<int32_t> make_prompt(size_t prompt_len, int32_t vocab_size, uint32_t seed) {
    if (vocab_size <= 0) {
        throw std::invalid_argument("invalid vocab_size");
    }

    std::mt19937 rng(seed);
    std::uniform_int_distribution<int32_t> dist(0, vocab_size - 1);

    std::vector<int32_t> prompt(prompt_len);
    for (size_t i = 0; i < prompt_len; ++i) {
        prompt[i] = dist(rng);
    }
    return prompt;
}

int main(int argc, char** argv) {
    if (argc != 3 && argc != 4) {
        std::cerr << "Usage: profile_generation <model_dir> <prompt_len> [--cuda-graph]\n";
        return 1;
    }

    const std::string model_dir = argv[1];
    const size_t prompt_len = static_cast<size_t>(std::stoul(argv[2]));
    const bool use_cuda_graph = argc == 4;
    if (use_cuda_graph && std::string(argv[3]) != "--cuda-graph") {
        std::cerr << "Usage: profile_generation <model_dir> <prompt_len> [--cuda-graph]\n";
        return 1;
    }
    constexpr size_t kOutputLen = 8;
    constexpr int kWarmup = 2;

    auto model = load_model(model_dir, DType::BF16);
    const int32_t vocab_size = static_cast<int32_t>(model.config().vocab_size);

    if (prompt_len + kOutputLen > static_cast<size_t>(model.config().max_position_embeddings)) {
        throw std::runtime_error("prompt+output exceeds max_position_embeddings");
    }

    const auto prompt = make_prompt(prompt_len, vocab_size, /*seed=*/42);
    const GenerationConfig config{
        .max_new_tokens = kOutputLen,
        .eos_token_ids = std::vector<int32_t>{},
        .use_kv_cache = true,
        .use_cuda_graph = use_cuda_graph,
    };

    for (int w = 0; w < kWarmup; ++w) {
        (void)generate_greedy(model, prompt, config);
    }

    check_cuda(cudaStreamSynchronize(get_cuda_context().stream()), "warmup synchronize");
    check_cuda(cudaProfilerStart(), "profiler start");

    auto result = generate_greedy(model, prompt, config);

    check_cuda(cudaStreamSynchronize(get_cuda_context().stream()), "profile synchronize");
    check_cuda(cudaProfilerStop(), "profiler stop");

    std::cout << "profiled prompt_len=" << prompt_len
              << " output_tokens=" << (result.size() - prompt.size())
              << " cuda_graph=" << (use_cuda_graph ? 1 : 0) << '\n';
    return 0;
}
