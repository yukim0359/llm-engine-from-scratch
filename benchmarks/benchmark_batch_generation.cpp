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
    size_t batch = 1;
    size_t prompt_tokens = 0;
    size_t output_tokens = 0;
    size_t kv_cache_bytes = 0;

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

size_t kv_cache_bytes(const Model& model, size_t batch, size_t seq_len) {
    const ModelConfig& config = model.config();
    return static_cast<size_t>(2) * static_cast<size_t>(config.num_hidden_layers) * batch *
           seq_len * static_cast<size_t>(config.num_key_value_heads) *
           static_cast<size_t>(config.head_dim) * 2u;
}

BenchmarkResult benchmark_batch_generation(const Model& model, const TokenBatch& prompts,
                                           size_t max_new_tokens) {
    std::vector<Clock::time_point> timestamps;
    timestamps.reserve(max_new_tokens);

    check_cuda(cudaStreamSynchronize(get_cuda_context().stream()), "benchmark synchronize");

    const auto start = Clock::now();

    auto output = generate_greedy_batch(model, prompts,
                                        {
                                            .max_new_tokens = max_new_tokens,
                                            .eos_token_ids = std::vector<int32_t>{},
                                            .use_kv_cache = true,
                                        },
                                        [&](size_t index, int32_t) {
                                            if (index == 0) {
                                                timestamps.push_back(Clock::now());
                                            }
                                        });

    const size_t N = timestamps.size();
    const size_t B = prompts.size();

    if (N < 2 || N != max_new_tokens) {
        throw std::runtime_error("unexpected number of generated tokens");
    }
    if (output.size() != B) {
        throw std::runtime_error("unexpected batch size");
    }
    for (size_t b = 0; b < B; ++b) {
        if (output[b].size() != prompts[b].size() + N) {
            throw std::runtime_error("unexpected output length");
        }
    }

    const double ttft = std::chrono::duration<double>(timestamps.front() - start).count();
    const double decode_time =
        std::chrono::duration<double>(timestamps.back() - timestamps.front()).count();
    const double total_time = ttft + decode_time;
    const double generated = static_cast<double>(B * (N - 1));

    return {
        .batch = B,
        .prompt_tokens = prompts[0].size(),
        .output_tokens = N,
        .kv_cache_bytes = kv_cache_bytes(model, B, prompts[0].size() + N),
        .ttft_ms = ttft * 1000.0,
        .tpot_ms = decode_time * 1000.0 / static_cast<double>(N - 1),
        .decode_tokens_per_sec = generated / decode_time,
        .e2e_tokens_per_sec = static_cast<double>(B * N) / total_time,
    };
}

int main(int argc, char** argv) {
    if (argc != 2 && argc != 3) {
        std::cerr << "Usage: benchmark_batch_generation <model_dir> [csv_out]\n";
        return 1;
    }

    const std::string model_dir = argv[1];
    const std::string csv_path = (argc == 3) ? argv[2] : "";

    constexpr size_t kOutputLen = 64;
    constexpr int kWarmup = 1;
    constexpr int kTrials = 1;
    constexpr uint32_t kSeed = 42;
    const std::vector<size_t> batch_sizes = {1, 2, 4, 8, 16, 32};
    const std::vector<size_t> prompt_lens = {128, 512, 2048, 8192};

    auto model = load_model(model_dir, DType::BF16);
    const int32_t vocab_size = static_cast<int32_t>(model.config().vocab_size);

    std::ofstream csv;
    if (!csv_path.empty()) {
        csv.open(csv_path);
        if (!csv) {
            throw std::runtime_error("failed to open csv: " + csv_path);
        }
        csv << "batch,prompt_len,output_len,trial,ttft_ms,tpot_ms,decode_tok_s,e2e_tok_s,kv_mib\n";
    }

    std::cout << "model=" << model_dir << " output_len=" << kOutputLen << " warmup=" << kWarmup
              << " trials=" << kTrials << '\n';

    for (size_t batch : batch_sizes) {
        for (size_t prompt_len : prompt_lens) {
            if (prompt_len + kOutputLen >
                static_cast<size_t>(model.config().max_position_embeddings)) {
                throw std::runtime_error("prompt+output exceeds max_position_embeddings");
            }

            const size_t kv_bytes = kv_cache_bytes(model, batch, prompt_len + kOutputLen);
            size_t free_bytes = 0;
            size_t total_bytes = 0;
            check_cuda(cudaMemGetInfo(&free_bytes, &total_bytes), "cudaMemGetInfo");
            if (kv_bytes > free_bytes / 2) {
                std::cout << "\nskip batch=" << batch << " prompt_len=" << prompt_len
                          << " kv_mib=" << (kv_bytes / (1024.0 * 1024.0)) << '\n';
                continue;
            }

            TokenBatch prompts;
            prompts.reserve(batch);
            for (size_t b = 0; b < batch; ++b) {
                prompts.push_back(make_prompt(
                    prompt_len, vocab_size,
                    kSeed + static_cast<uint32_t>(prompt_len) + static_cast<uint32_t>(b)));
            }

            for (int w = 0; w < kWarmup; ++w) {
                (void)benchmark_batch_generation(model, prompts, kOutputLen);
            }

            std::cout << "\nbatch=" << batch << " prompt_len=" << prompt_len << '\n';
            for (int trial = 0; trial < kTrials; ++trial) {
                const auto r = benchmark_batch_generation(model, prompts, kOutputLen);

                std::cout << "  trial=" << trial << " ttft_ms=" << r.ttft_ms
                          << " tpot_ms=" << r.tpot_ms << " decode_tok_s=" << r.decode_tokens_per_sec
                          << " e2e_tok_s=" << r.e2e_tokens_per_sec
                          << " kv_mib=" << (r.kv_cache_bytes / (1024.0 * 1024.0)) << '\n';

                if (csv.is_open()) {
                    csv << batch << ',' << prompt_len << ',' << kOutputLen << ',' << trial << ','
                        << r.ttft_ms << ',' << r.tpot_ms << ',' << r.decode_tokens_per_sec << ','
                        << r.e2e_tokens_per_sec << ',' << (r.kv_cache_bytes / (1024.0 * 1024.0))
                        << '\n';
                    csv.flush();
                }
            }
        }
    }

    return 0;
}
