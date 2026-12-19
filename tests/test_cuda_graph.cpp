#include <gtest/gtest.h>

#include <vector>

#include "llm/core/cuda_context.hpp"
#include "llm/core/cuda_graph.hpp"
#include "llm/model/kv_cache.hpp"
#include "llm/ops/ops.hpp"

using namespace llm;

TEST(CudaGraphTest, ReplaysElementwiseAdd) {
    Tensor x = Tensor::from_host({4}, std::vector<float>{1.f, 2.f, 3.f, 4.f}, Device::Cuda);
    Tensor out({4}, DType::FP32, Device::Cuda);
    const void* out_address = out.data();

    CudaGraph graph;
    const cudaStream_t stream = get_cuda_context().stream();
    graph.capture(stream, [&] {
        Tensor y = add(x, x);
        out.copy_(y);
    });

    graph.launch(stream);
    EXPECT_EQ(out.data(), out_address);
    EXPECT_EQ(out.to_host<float>(), (std::vector<float>{2.f, 4.f, 6.f, 8.f}));

    x.copy_(Tensor::from_host({4}, std::vector<float>{5.f, 6.f, 7.f, 8.f}, Device::Cuda));
    graph.launch(stream);
    EXPECT_EQ(out.to_host<float>(), (std::vector<float>{10.f, 12.f, 14.f, 16.f}));
}

TEST(CudaGraphTest, ReplaysCublasLinear) {
    Tensor x = Tensor::from_host({1, 4}, std::vector<float>{1.f, 2.f, 3.f, 4.f}, Device::Cuda);
    Tensor weight = Tensor::from_host(
        {2, 4}, std::vector<float>{1.f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f}, Device::Cuda);
    Tensor out({1, 2}, DType::FP32, Device::Cuda);

    // Warm the cuBLAS heuristic before capture so the captured step does not sync.
    Tensor warmed = linear(x, weight);
    EXPECT_EQ(warmed.to_host<float>(), (std::vector<float>{1.f, 2.f}));

    CudaGraph graph;
    const cudaStream_t stream = get_cuda_context().stream();
    graph.capture(stream, [&] {
        Tensor y = linear(x, weight);
        out.copy_(y);
    });

    graph.launch(stream);
    EXPECT_EQ(out.to_host<float>(), (std::vector<float>{1.f, 2.f}));

    x.copy_(Tensor::from_host({1, 4}, std::vector<float>{9.f, 8.f, 7.f, 6.f}, Device::Cuda));
    graph.launch(stream);
    EXPECT_EQ(out.to_host<float>(), (std::vector<float>{9.f, 8.f}));
}

TEST(CudaGraphTest, ReplaysPositionIncrement) {
    Tensor pos = Tensor::from_host({1, 1}, std::vector<int32_t>{4}, Device::Cuda);
    CudaGraph graph;
    const cudaStream_t stream = get_cuda_context().stream();
    graph.capture(stream, [&] { increment_position_ids_(pos); });

    graph.launch(stream);
    EXPECT_EQ(pos.to_host<int32_t>(), (std::vector<int32_t>{5}));
    graph.launch(stream);
    EXPECT_EQ(pos.to_host<int32_t>(), (std::vector<int32_t>{6}));
}
