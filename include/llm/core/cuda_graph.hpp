#pragma once

#include <cuda_runtime.h>

#include <functional>

namespace llm {

// Owns one captured graph and its executable. Capture records work on the given
// stream; launch replays that work without running the host function again.
class CudaGraph {
public:
    CudaGraph() = default;
    ~CudaGraph();

    CudaGraph(const CudaGraph&) = delete;
    CudaGraph& operator=(const CudaGraph&) = delete;
    CudaGraph(CudaGraph&& other) noexcept;
    CudaGraph& operator=(CudaGraph&& other) noexcept;

    void capture(cudaStream_t stream, const std::function<void()>& fn);
    void launch(cudaStream_t stream) const;

    bool empty() const noexcept { return exec_ == nullptr; }

private:
    void reset() noexcept;

    cudaGraph_t graph_ = nullptr;
    cudaGraphExec_t exec_ = nullptr;
};

}  // namespace llm
