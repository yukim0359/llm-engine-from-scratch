#include <chrono>
#include <cstdint>
#include <fstream>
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
using Clock = std::chrono::steady_clock;

struct BenchmarkResult {
    size_t prompt_tokens = 0;
    size_t output_tokens = 0;

    double ttft_ms = 0.0;
    double tpot_ms = 0.0;
    double decode_tokens_per_sec = 0.0;
    double e2e_tokens_per_sec = 0.0;
};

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

BenchmarkResult benchmark_generation(const Model& model, const std::vector<int32_t>& prompt,
                                     size_t max_new_tokens, bool use_kv_cache) {
    std::vector<Clock::time_point> timestamps;
    timestamps.reserve(max_new_tokens);

    check_cuda(cudaStreamSynchronize(get_cuda_context().stream()), "benchmark synchronize");

    const auto start = Clock::now();

    auto output = generate_greedy(model, prompt,
                                  {
                                      .max_new_tokens = max_new_tokens,
                                      .eos_token_id = -1,
                                      .use_kv_cache = use_kv_cache,
                                  },
                                  [&](int32_t) { timestamps.push_back(Clock::now()); });

    const size_t N = timestamps.size();

    if (N < 2 || N != max_new_tokens) {
        throw std::runtime_error("unexpected number of generated tokens");
    }
    if (output.size() != prompt.size() + N) {
        throw std::runtime_error("unexpected output length");
    }

    const double ttft = std::chrono::duration<double>(timestamps.front() - start).count();
    const double decode_time =
        std::chrono::duration<double>(timestamps.back() - timestamps.front()).count();
    const double total_time = ttft + decode_time;

    return {
        .prompt_tokens = prompt.size(),
        .output_tokens = N,
        .ttft_ms = ttft * 1000.0,
        .tpot_ms = decode_time * 1000.0 / static_cast<double>(N - 1),
        .decode_tokens_per_sec = static_cast<double>(N - 1) / decode_time,
        .e2e_tokens_per_sec = static_cast<double>(N) / total_time,
    };
}

int main(int argc, char** argv) {
    if (argc != 2 && argc != 3) {
        std::cerr << "Usage: benchmark_generation <model_dir> [csv_out]\n";
        return 1;
    }

    const std::string model_dir = argv[1];
    const std::string csv_path = (argc == 3) ? argv[2] : "";

    constexpr size_t kOutputLen = 64;
    constexpr int kWarmup = 3;
    constexpr int kTrials = 5;
    constexpr uint32_t kSeed = 42;
    const std::vector<size_t> prompt_lens = {32, 128, 256, 512, 1024};
    const std::vector<bool> kv_cache_modes = {false, true};

    auto model = load_model(model_dir, DType::BF16);
    const int32_t vocab_size = static_cast<int32_t>(model.config().vocab_size);

    std::ofstream csv;
    if (!csv_path.empty()) {
        csv.open(csv_path);
        if (!csv) {
            throw std::runtime_error("failed to open csv: " + csv_path);
        }
        csv << "use_kv_cache,prompt_len,output_len,trial,ttft_ms,tpot_ms,decode_tok_s,e2e_tok_s\n";
    }

    std::cout << "model=" << model_dir << " output_len=" << kOutputLen << " warmup=" << kWarmup
              << " trials=" << kTrials << '\n';

    for (bool use_kv_cache : kv_cache_modes) {
        std::cout << "\n=== use_kv_cache=" << (use_kv_cache ? "true" : "false") << " ===\n";

        for (size_t prompt_len : prompt_lens) {
            if (prompt_len + kOutputLen >
                static_cast<size_t>(model.config().max_position_embeddings)) {
                throw std::runtime_error("prompt+output exceeds max_position_embeddings");
            }

            const auto prompt =
                make_prompt(prompt_len, vocab_size, kSeed + static_cast<uint32_t>(prompt_len));

            for (int w = 0; w < kWarmup; ++w) {
                (void)benchmark_generation(model, prompt, kOutputLen, use_kv_cache);
            }

            std::cout << "\nprompt_len=" << prompt_len << '\n';
            for (int trial = 0; trial < kTrials; ++trial) {
                const auto r = benchmark_generation(model, prompt, kOutputLen, use_kv_cache);

                std::cout << "  trial=" << trial << " ttft_ms=" << r.ttft_ms
                          << " tpot_ms=" << r.tpot_ms << " decode_tok_s=" << r.decode_tokens_per_sec
                          << " e2e_tok_s=" << r.e2e_tokens_per_sec << '\n';

                if (csv.is_open()) {
                    csv << (use_kv_cache ? 1 : 0) << ',' << prompt_len << ',' << kOutputLen << ','
                        << trial << ',' << r.ttft_ms << ',' << r.tpot_ms << ','
                        << r.decode_tokens_per_sec << ',' << r.e2e_tokens_per_sec << '\n';
                    csv.flush();
                }
            }
        }
    }

    return 0;
}
