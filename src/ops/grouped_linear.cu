#include <cstdint>
#include <stdexcept>
#include <string>

#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/gemm/device/gemm_grouped.h"
#include "cutlass/gemm/kernel/default_gemm_grouped.h"
#include "cutlass/gemm/threadblock/threadblock_swizzle.h"
#include "llm/core/checked_cast.hpp"
#include "llm/core/cuda_check.hpp"
#include "llm/core/cuda_context.hpp"
#include "llm/core/profiler.hpp"
#include "llm/core/storage.hpp"
#include "llm/ops/op_checks.hpp"
#include "llm/ops/ops.hpp"

namespace llm {

namespace {

constexpr int kBlockSize = 256;
constexpr int kAlignment = 8;
constexpr int kPointerAlignment = 16;

void check_cutlass(cutlass::Status status, const char* what) {
    if (status != cutlass::Status::kSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cutlassGetStatusString(status));
    }
}

bool aligned_n(const void* ptr, int bytes) {
    return reinterpret_cast<uintptr_t>(ptr) % static_cast<unsigned>(bytes) == 0;
}

template <typename Element>
using GroupedGemmKernel = typename cutlass::gemm::kernel::DefaultGemmGrouped<
    Element, cutlass::layout::RowMajor, cutlass::ComplexTransform::kNone, kAlignment, Element,
    cutlass::layout::ColumnMajor, cutlass::ComplexTransform::kNone, kAlignment, Element,
    cutlass::layout::RowMajor, float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<64, 128, 32>, cutlass::gemm::GemmShape<32, 64, 32>,
    cutlass::gemm::GemmShape<16, 8, 16>,
    cutlass::epilogue::thread::LinearCombination<Element, kAlignment, float, float>,
    cutlass::gemm::threadblock::GemmBatchedIdentityThreadblockSwizzle, 3,
    cutlass::gemm::kernel::GroupScheduleMode::kDeviceOnly>::GemmKernel;

template <typename Element>
using GroupedGemm = cutlass::gemm::device::GemmGrouped<GroupedGemmKernel<Element>>;

template <typename Element>
__global__ void fill_grouped_gemm_metadata(const int32_t* __restrict__ expert_offsets,
                                           cutlass::gemm::GemmCoord* __restrict__ problem_sizes,
                                           Element** __restrict__ input_ptrs,
                                           Element** __restrict__ weight_ptrs,
                                           Element** __restrict__ output_ptrs,
                                           int64_t* __restrict__ lda, int64_t* __restrict__ ldb,
                                           int64_t* __restrict__ ldd, const Element* __restrict__ x,
                                           const Element* __restrict__ weights,
                                           Element* __restrict__ out, int experts, int n, int c) {
    const int expert = blockIdx.x * blockDim.x + threadIdx.x;
    if (expert >= experts) {
        return;
    }

    const int begin = expert_offsets[expert];
    const int end = expert_offsets[expert + 1];
    problem_sizes[expert] = cutlass::gemm::GemmCoord(end - begin, n, c);
    input_ptrs[expert] = const_cast<Element*>(x + static_cast<int64_t>(begin) * c);
    weight_ptrs[expert] = const_cast<Element*>(weights + static_cast<int64_t>(expert) * n * c);
    output_ptrs[expert] = out + static_cast<int64_t>(begin) * n;
    lda[expert] = c;
    ldb[expert] = c;
    ldd[expert] = n;
}

template <typename Element>
void run_grouped_gemm(const Tensor& x, const Tensor& weights, const Tensor& expert_offsets,
                      Tensor& out, int experts, int n, int c) {
    using Gemm = GroupedGemm<Element>;

    Storage problem_sizes(static_cast<size_t>(experts) * sizeof(cutlass::gemm::GemmCoord),
                          Device::Cuda);
    Tensor ptrs({3, experts}, DType::INT64, Device::Cuda);
    Tensor strides({3, experts}, DType::INT64, Device::Cuda);

    auto* input_ptrs = reinterpret_cast<Element**>(ptrs.data<int64_t>());
    auto* weight_ptrs = input_ptrs + experts;
    auto* output_ptrs = weight_ptrs + experts;
    auto* lda = strides.data<int64_t>();
    auto* ldb = lda + experts;
    auto* ldd = ldb + experts;

    const cudaStream_t stream = get_cuda_context().stream();
    const int grid = (experts + kBlockSize - 1) / kBlockSize;
    fill_grouped_gemm_metadata<Element><<<grid, kBlockSize, 0, stream>>>(
        expert_offsets.data<int32_t>(),
        reinterpret_cast<cutlass::gemm::GemmCoord*>(problem_sizes.data()), input_ptrs, weight_ptrs,
        output_ptrs, lda, ldb, ldd, reinterpret_cast<const Element*>(x.data()),
        reinterpret_cast<const Element*>(weights.data()), reinterpret_cast<Element*>(out.data()),
        experts, n, c);
    check_cuda(cudaGetLastError(), "fill_grouped_gemm_metadata launch");

    static const int threadblock_count = Gemm::sufficient();
    if (threadblock_count <= 0) {
        throw std::runtime_error("grouped GEMM occupancy is zero");
    }

    typename Gemm::Arguments args(
        reinterpret_cast<cutlass::gemm::GemmCoord*>(problem_sizes.data()), experts,
        threadblock_count, typename Gemm::EpilogueOutputOp::Params(1.f, 0.f), input_ptrs,
        weight_ptrs, output_ptrs, output_ptrs, lda, ldb, ldd, ldd, nullptr);

    Gemm gemm;
    check_cutlass(gemm.can_implement(args), "grouped GEMM can_implement");
    check_cutlass(gemm.initialize(args, nullptr, stream), "grouped GEMM initialize");
    check_cutlass(gemm.run(stream), "grouped GEMM run");
}

}  // namespace

bool supports_grouped_linear(const Tensor& weights, DType dtype) {
    if ((dtype != DType::FP16 && dtype != DType::BF16) || weights.dtype() != dtype ||
        weights.shape().size() != 3) {
        return false;
    }
    const int64_t experts = weights.size(0);
    const int64_t n = weights.size(1);
    const int64_t k = weights.size(2);
    if (experts <= 0 || n <= 0 || k <= 0 || n % kAlignment != 0 || k % kAlignment != 0) {
        return false;
    }
    return aligned_n(weights.data(), kPointerAlignment);
}

Tensor grouped_linear(const Tensor& x, const Tensor& weights, const Tensor& expert_offsets) {
    LLM_PROFILE_FUNCTION();

    require_cuda_contiguous_floating(x, "x");
    require_cuda_contiguous_floating(weights, "weights");
    require_cuda_contiguous(expert_offsets, "expert_offsets");
    if (x.dtype() != weights.dtype()) {
        throw std::invalid_argument("dtype mismatch");
    }
    if (x.dtype() != DType::FP16 && x.dtype() != DType::BF16) {
        throw std::invalid_argument("grouped_linear supports FP16 and BF16");
    }
    if (expert_offsets.dtype() != DType::INT32) {
        throw std::invalid_argument("expert_offsets must be INT32");
    }
    if (x.shape().size() != 2 || weights.shape().size() != 3 ||
        expert_offsets.shape().size() != 1) {
        throw std::invalid_argument(
            "grouped_linear expects x[A,C], weights[E,N,C], expert_offsets[E+1]");
    }

    const int64_t rows = x.size(0);
    const int64_t experts64 = weights.size(0);
    const int64_t n64 = weights.size(1);
    const int64_t c64 = weights.size(2);
    if (experts64 <= 0 || n64 <= 0 || c64 <= 0) {
        throw std::invalid_argument("grouped_linear requires positive E, N, and C");
    }
    if (x.size(1) != c64) {
        throw std::invalid_argument("grouped_linear K mismatch");
    }
    if (expert_offsets.size(0) != experts64 + 1) {
        throw std::invalid_argument("expert_offsets length must be E+1");
    }
    if (c64 % kAlignment != 0 || n64 % kAlignment != 0) {
        throw std::invalid_argument("grouped_linear requires C and N aligned to 8");
    }
    if (rows > 0 && (!aligned_n(x.data(), kPointerAlignment) ||
                     !aligned_n(weights.data(), kPointerAlignment))) {
        throw std::invalid_argument("grouped_linear requires 16-byte aligned pointers");
    }

    const int experts = checked_int(experts64, "E");
    const int n = checked_int(n64, "N");
    const int c = checked_int(c64, "C");
    checked_int(rows, "grouped_linear rows");

    Tensor out({rows, n64}, x.dtype(), Device::Cuda);
    if (rows == 0) {
        return out;
    }
    if (!aligned_n(out.data(), kPointerAlignment)) {
        throw std::invalid_argument("grouped_linear output is not 16-byte aligned");
    }

    if (x.dtype() == DType::FP16) {
        run_grouped_gemm<cutlass::half_t>(x, weights, expert_offsets, out, experts, n, c);
    } else {
        run_grouped_gemm<cutlass::bfloat16_t>(x, weights, expert_offsets, out, experts, n, c);
    }
    return out;
}

}  // namespace llm
