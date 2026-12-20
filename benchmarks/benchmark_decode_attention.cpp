#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "llm/core/cuda_check.hpp"
#include "llm/core/cuda_context.hpp"
#include "llm/core/cuda_graph.hpp"
#include "llm/core/tensor.hpp"
#include "llm/ops/detail/decode_attention.hpp"

using namespace llm;
using namespace llm::detail;

constexpr int kWarmup = 50;
constexpr int kIterations = 500;
constexpr int kTrials = 5;

constexpr int64_t kBatch = 1;
constexpr int64_t kQueryHeads = 32;
constexpr int64_t kDefaultKvHeads = 8;
constexpr int64_t kHeadDim = 128;

void usage() {
    std::cerr << "Usage: benchmark_decode_attention <a|b> [--hkv N] [csv_path]\n"
              << "  a  Hq=32 D=128 BF16. KV length x single CTA and split chunk.\n"
              << "  b  Valid KV length 512, chunk 256. Vary cache capacity.\n"
              << "  --hkv  KV heads. Default 8. Qwen3-30B-A3B is 4.\n";
}

std::vector<__nv_bfloat16> random_bf16(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    std::vector<__nv_bfloat16> values(n);
    for (auto& value : values) {
        value = __float2bfloat16(dist(rng));
    }
    return values;
}

int64_t ceil_div(int64_t n, int64_t d) {
    return (n + d - 1) / d;
}

template <typename Fn>
float trial_us(Fn&& run) {
    for (int i = 0; i < kWarmup; ++i) {
        run();
    }

    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    check_cuda(cudaEventCreate(&start), "cudaEventCreate");
    check_cuda(cudaEventCreate(&stop), "cudaEventCreate");
    cudaStream_t stream = get_cuda_context().stream();
    check_cuda(cudaEventRecord(start, stream), "cudaEventRecord");
    for (int i = 0; i < kIterations; ++i) {
        run();
    }
    check_cuda(cudaEventRecord(stop, stream), "cudaEventRecord");
    check_cuda(cudaEventSynchronize(stop), "cudaEventSynchronize");
    float elapsed_ms = 0.f;
    check_cuda(cudaEventElapsedTime(&elapsed_ms, start, stop), "cudaEventElapsedTime");
    check_cuda(cudaEventDestroy(start), "cudaEventDestroy");
    check_cuda(cudaEventDestroy(stop), "cudaEventDestroy");
    return elapsed_ms * 1000.f / static_cast<float>(kIterations);
}

template <typename Fn>
float median_us(Fn&& run) {
    std::array<float, kTrials> samples{};
    for (float& sample : samples) {
        sample = trial_us(run);
    }
    std::sort(samples.begin(), samples.end());
    return samples[kTrials / 2];
}

// Capture is outside the timed region. One launch replays kIterations calls.
template <typename Fn>
float graph_median_us(Fn&& run) {
    cudaStream_t stream = get_cuda_context().stream();
    CudaGraph graph;
    graph.capture(stream, [&] {
        for (int i = 0; i < kIterations; ++i) {
            run();
        }
    });
    graph.launch(stream);

    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    check_cuda(cudaEventCreate(&start), "cudaEventCreate");
    check_cuda(cudaEventCreate(&stop), "cudaEventCreate");
    std::array<float, kTrials> samples{};
    for (float& sample : samples) {
        check_cuda(cudaEventRecord(start, stream), "cudaEventRecord");
        graph.launch(stream);
        check_cuda(cudaEventRecord(stop, stream), "cudaEventRecord");
        check_cuda(cudaEventSynchronize(stop), "cudaEventSynchronize");
        float elapsed_ms = 0.f;
        check_cuda(cudaEventElapsedTime(&elapsed_ms, start, stop), "cudaEventElapsedTime");
        sample = elapsed_ms * 1000.f / static_cast<float>(kIterations);
    }
    check_cuda(cudaEventDestroy(start), "cudaEventDestroy");
    check_cuda(cudaEventDestroy(stop), "cudaEventDestroy");
    std::sort(samples.begin(), samples.end());
    return samples[kTrials / 2];
}

void write_row(std::ostream& csv, int64_t kv_heads, int64_t kv_len, int64_t capacity,
               const char* mode_name, int csv_chunk, int64_t num_splits, int64_t active_splits,
               const char* execution_mode, float latency_us) {
    csv << kBatch << ',' << kQueryHeads << ',' << kv_heads << ',' << kHeadDim << ',' << kv_len
        << ',' << capacity << ',' << mode_name << ',' << csv_chunk << ',' << num_splits << ','
        << active_splits << ',' << execution_mode << ',' << latency_us << '\n';
    csv.flush();
}

void measure(std::ostream& csv, int64_t kv_heads, int64_t kv_len, int64_t capacity,
             DecodeAttentionMode mode, int chunk_size, bool dynamic_kv_length) {
    const char* mode_name = mode == DecodeAttentionMode::SingleCTA ? "single" : "split";
    const int csv_chunk = mode == DecodeAttentionMode::SingleCTA ? 0 : chunk_size;
    const int64_t num_splits =
        mode == DecodeAttentionMode::SingleCTA ? 1 : ceil_div(capacity, chunk_size);
    const int64_t active_splits =
        mode == DecodeAttentionMode::SingleCTA ? 1 : ceil_div(kv_len, chunk_size);

    std::cerr << mode_name << " hkv=" << kv_heads << " kv_len=" << kv_len
              << " capacity=" << capacity << " chunk=" << csv_chunk << '\n';

    const size_t qn = static_cast<size_t>(kQueryHeads * kHeadDim);
    const size_t kvn = static_cast<size_t>(capacity * kv_heads * kHeadDim);
    Tensor q =
        Tensor::from_host({kBatch, 1, kQueryHeads, kHeadDim}, random_bf16(qn, 1), Device::Cuda);
    Tensor k = Tensor::from_host({kBatch, capacity, kv_heads, kHeadDim}, random_bf16(kvn, 2),
                                 Device::Cuda);
    Tensor v = Tensor::from_host({kBatch, capacity, kv_heads, kHeadDim}, random_bf16(kvn, 3),
                                 Device::Cuda);
    Tensor pos = Tensor::from_host(
        {kBatch, 1}, std::vector<int32_t>{static_cast<int32_t>(kv_len - 1)}, Device::Cuda);
    const Tensor* positions = dynamic_kv_length ? &pos : nullptr;
    const DecodeAttentionOptions options{mode, chunk_size};

    auto run = [&] { (void)decode_attention(q, k, v, positions, options); };
    try {
        run();
    } catch (const std::exception& ex) {
        std::cerr << "skip " << mode_name << " hkv=" << kv_heads << " kv_len=" << kv_len
                  << " capacity=" << capacity << " chunk=" << csv_chunk << ": " << ex.what()
                  << '\n';
        return;
    }

    write_row(csv, kv_heads, kv_len, capacity, mode_name, csv_chunk, num_splits, active_splits,
              "eager", median_us(run));
    try {
        write_row(csv, kv_heads, kv_len, capacity, mode_name, csv_chunk, num_splits, active_splits,
                  "graph", graph_median_us(run));
    } catch (const std::exception& ex) {
        std::cerr << "skip graph " << mode_name << " hkv=" << kv_heads << " kv_len=" << kv_len
                  << " capacity=" << capacity << " chunk=" << csv_chunk << ": " << ex.what()
                  << '\n';
    }
}

void experiment_a(std::ostream& csv, int64_t kv_heads) {
    const int64_t kv_lens[] = {32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768};
    const int chunks[] = {128, 256, 512, 1024};
    for (int64_t kv_len : kv_lens) {
        measure(csv, kv_heads, kv_len, kv_len, DecodeAttentionMode::SingleCTA, /*chunk_size=*/0,
                /*dynamic_kv_length=*/false);
        for (int chunk : chunks) {
            measure(csv, kv_heads, kv_len, kv_len, DecodeAttentionMode::SplitKV, chunk,
                    /*dynamic_kv_length=*/false);
        }
    }
}

void experiment_b(std::ostream& csv, int64_t kv_heads) {
    constexpr int64_t kValidLen = 512;
    constexpr int kChunk = 256;
    const int64_t capacities[] = {512, 1024, 4096, 8192, 32768};
    for (int64_t capacity : capacities) {
        measure(csv, kv_heads, kValidLen, capacity, DecodeAttentionMode::SplitKV, kChunk,
                /*dynamic_kv_length=*/true);
    }
}

int main(int argc, char** argv) {
    if (argc < 2) {
        usage();
        return 1;
    }
    const std::string experiment = argv[1];
    if (experiment != "a" && experiment != "b") {
        usage();
        return 1;
    }

    int64_t kv_heads = kDefaultKvHeads;
    std::string csv_path;
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--hkv") {
            if (i + 1 >= argc) {
                usage();
                return 1;
            }
            try {
                kv_heads = std::stoll(argv[++i]);
            } catch (const std::exception&) {
                usage();
                return 1;
            }
            continue;
        }
        if (!csv_path.empty()) {
            usage();
            return 1;
        }
        csv_path = arg;
    }
    if (kv_heads < 1 || kQueryHeads % kv_heads != 0) {
        std::cerr << "hkv must be a positive divisor of " << kQueryHeads << '\n';
        return 1;
    }

    std::ofstream file;
    std::ostream* out = &std::cout;
    if (!csv_path.empty()) {
        file.open(csv_path);
        if (!file) {
            std::cerr << "failed to open " << csv_path << '\n';
            return 1;
        }
        out = &file;
    }

    *out << "B,Hq,Hkv,D,kv_len,capacity,mode,chunk_size,num_splits,active_splits,"
            "execution_mode,latency_us\n";
    if (experiment == "a") {
        experiment_a(*out, kv_heads);
    } else {
        experiment_b(*out, kv_heads);
    }
    return 0;
}
