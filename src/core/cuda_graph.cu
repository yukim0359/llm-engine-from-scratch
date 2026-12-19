#include <stdexcept>

#include "llm/core/cuda_check.hpp"
#include "llm/core/cuda_graph.hpp"

namespace llm {

CudaGraph::~CudaGraph() {
    reset();
}

CudaGraph::CudaGraph(CudaGraph&& other) noexcept : graph_(other.graph_), exec_(other.exec_) {
    other.graph_ = nullptr;
    other.exec_ = nullptr;
}

CudaGraph& CudaGraph::operator=(CudaGraph&& other) noexcept {
    if (this != &other) {
        reset();
        graph_ = other.graph_;
        exec_ = other.exec_;
        other.graph_ = nullptr;
        other.exec_ = nullptr;
    }
    return *this;
}

void CudaGraph::reset() noexcept {
    if (exec_ != nullptr) {
        cudaGraphExecDestroy(exec_);
        exec_ = nullptr;
    }
    if (graph_ != nullptr) {
        cudaGraphDestroy(graph_);
        graph_ = nullptr;
    }
}

void CudaGraph::capture(cudaStream_t stream, const std::function<void()>& fn) {
    reset();
    check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal),
               "cudaStreamBeginCapture");
    try {
        fn();
    } catch (...) {
        cudaGraph_t abandoned = nullptr;
        cudaStreamEndCapture(stream, &abandoned);
        if (abandoned != nullptr) {
            cudaGraphDestroy(abandoned);
        }
        throw;
    }
    try {
        check_cuda(cudaStreamEndCapture(stream, &graph_), "cudaStreamEndCapture");
        check_cuda(cudaGraphInstantiate(&exec_, graph_, nullptr, nullptr, 0),
                   "cudaGraphInstantiate");
    } catch (...) {
        reset();
        throw;
    }
}

void CudaGraph::launch(cudaStream_t stream) const {
    if (exec_ == nullptr) {
        throw std::logic_error("CUDA graph is empty");
    }
    check_cuda(cudaGraphLaunch(exec_, stream), "cudaGraphLaunch");
}

}  // namespace llm
