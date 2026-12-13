#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <stdexcept>
#include <vector>

#include "llm/ops/ops.hpp"
#include "test_utils.hpp"

namespace {

template <typename T>
std::vector<double> cpu_matmul(const std::vector<T>& a, const std::vector<T>& b,
                               const std::vector<int64_t>& a_shape,
                               const std::vector<int64_t>& b_shape, bool transpose_a,
                               bool transpose_b, float alpha) {
    const size_t rank = a_shape.size();
    const int64_t a_rows = a_shape[rank - 2];
    const int64_t a_cols = a_shape[rank - 1];
    const int64_t b_rows = b_shape[rank - 2];
    const int64_t b_cols = b_shape[rank - 1];

    const int64_t M = transpose_a ? a_cols : a_rows;
    const int64_t K = transpose_a ? a_rows : a_cols;
    const int64_t N = transpose_b ? b_rows : b_cols;

    int64_t batch = 1;
    for (size_t i = 0; i + 2 < rank; ++i) {
        batch *= a_shape[i];
    }

    const int64_t stride_a = a_rows * a_cols;
    const int64_t stride_b = b_rows * b_cols;
    const int64_t stride_c = M * N;

    std::vector<double> c(static_cast<size_t>(batch * stride_c));
    for (int64_t bi = 0; bi < batch; ++bi) {
        for (int64_t m = 0; m < M; ++m) {
            for (int64_t n = 0; n < N; ++n) {
                double sum = 0.0;
                for (int64_t k = 0; k < K; ++k) {
                    const size_t a_idx = transpose_a
                                             ? static_cast<size_t>(bi * stride_a + k * a_cols + m)
                                             : static_cast<size_t>(bi * stride_a + m * a_cols + k);
                    const size_t b_idx = transpose_b
                                             ? static_cast<size_t>(bi * stride_b + n * b_cols + k)
                                             : static_cast<size_t>(bi * stride_b + k * b_cols + n);
                    sum += static_cast<double>(to_f32(a[a_idx])) *
                           static_cast<double>(to_f32(b[b_idx]));
                }
                c[static_cast<size_t>(bi * stride_c + m * N + n)] =
                    static_cast<double>(alpha) * sum;
            }
        }
    }
    return c;
}

template <typename T>
void run_case(std::vector<int64_t> a_shape, std::vector<int64_t> b_shape, bool transpose_a = false,
              bool transpose_b = false, float alpha = 1.f, uint32_t seed = 0) {
    SCOPED_TRACE(::testing::PrintToString(a_shape));
    SCOPED_TRACE(::testing::PrintToString(b_shape));
    SCOPED_TRACE(transpose_a);
    SCOPED_TRACE(transpose_b);
    SCOPED_TRACE(alpha);

    ASSERT_EQ(a_shape.size(), b_shape.size());
    ASSERT_GE(a_shape.size(), 2u);

    size_t a_numel = 1;
    size_t b_numel = 1;
    for (int64_t d : a_shape) {
        a_numel *= static_cast<size_t>(d);
    }
    for (int64_t d : b_shape) {
        b_numel *= static_cast<size_t>(d);
    }

    const auto a_host = random_vector<T>(a_numel, seed);
    const auto b_host = random_vector<T>(b_numel, seed + 1);
    const auto expected =
        cpu_matmul(a_host, b_host, a_shape, b_shape, transpose_a, transpose_b, alpha);

    const size_t rank = a_shape.size();
    const int64_t a_rows = a_shape[rank - 2];
    const int64_t a_cols = a_shape[rank - 1];
    const int64_t b_rows = b_shape[rank - 2];
    const int64_t b_cols = b_shape[rank - 1];
    const int64_t M = transpose_a ? a_cols : a_rows;
    const int64_t N = transpose_b ? b_rows : b_cols;

    auto out_shape = a_shape;
    out_shape[rank - 2] = M;
    out_shape[rank - 1] = N;

    Tensor a = Tensor::from_host(std::move(a_shape), a_host, Device::Cuda);
    Tensor b = Tensor::from_host(std::move(b_shape), b_host, Device::Cuda);
    Tensor c = matmul(a, b, transpose_a, transpose_b, alpha);

    EXPECT_EQ(c.shape(), out_shape);
    EXPECT_EQ(c.dtype(), DTypeTraits<T>::value);
    EXPECT_EQ(c.device(), Device::Cuda);
    expect_near_vec(c.template to_host<T>(), expected);
}

}  // namespace

template <typename T>
class MatmulTest : public ::testing::Test {};

using MatmulTypes = ::testing::Types<float, __half, __nv_bfloat16>;
TYPED_TEST_SUITE(MatmulTest, MatmulTypes);

TYPED_TEST(MatmulTest, Matrix) {
    run_case<TypeParam>({3, 5}, {5, 7});
}

TYPED_TEST(MatmulTest, Batched) {
    run_case<TypeParam>({4, 3, 5}, {4, 5, 7});
}

TYPED_TEST(MatmulTest, MultiBatch) {
    run_case<TypeParam>({2, 3, 4, 5}, {2, 3, 5, 6});
}

TYPED_TEST(MatmulTest, UnalignedSize) {
    run_case<TypeParam>({3, 129, 257}, {3, 257, 131});
}

TYPED_TEST(MatmulTest, TransposeA) {
    // Physical A is [K, M] = [5, 3]; logical A^T -> [3, 5] @ [5, 7]
    run_case<TypeParam>({5, 3}, {5, 7}, /*transpose_a=*/true, /*transpose_b=*/false);
}

TYPED_TEST(MatmulTest, TransposeB) {
    // Physical B is [N, K] = [7, 5]; logical B^T -> [3, 5] @ [5, 7]
    run_case<TypeParam>({3, 5}, {7, 5}, /*transpose_a=*/false, /*transpose_b=*/true);
}

TYPED_TEST(MatmulTest, TransposeBoth) {
    // A phys [K,M]=[5,3], B phys [N,K]=[7,5] -> [3,7]
    run_case<TypeParam>({5, 3}, {7, 5}, true, true);
}

TYPED_TEST(MatmulTest, ScaledMatmul) {
    run_case<TypeParam>({2, 4, 6}, {2, 6, 5}, false, false, 0.25f);
}

TYPED_TEST(MatmulTest, EmptyInput) {
    run_case<TypeParam>({0, 3, 5}, {0, 5, 7});
    run_case<TypeParam>({2, 0, 5}, {2, 5, 7});
    run_case<TypeParam>({2, 3, 5}, {2, 5, 0});
}

TEST(MatmulErrorTest, RankMismatch) {
    Tensor a({2, 3, 4}, DType::FP32, Device::Cuda);
    Tensor b({3, 4}, DType::FP32, Device::Cuda);
    EXPECT_THROW(matmul(a, b), std::invalid_argument);
}

TEST(MatmulErrorTest, BatchMismatch) {
    Tensor a({2, 3, 4}, DType::FP32, Device::Cuda);
    Tensor b({3, 4, 5}, DType::FP32, Device::Cuda);
    EXPECT_THROW(matmul(a, b), std::invalid_argument);
}

TEST(MatmulErrorTest, KMismatch) {
    Tensor a({3, 4}, DType::FP32, Device::Cuda);
    Tensor b({5, 6}, DType::FP32, Device::Cuda);
    EXPECT_THROW(matmul(a, b), std::invalid_argument);
}

TEST(MatmulErrorTest, ZeroK) {
    Tensor a({3, 0}, DType::FP32, Device::Cuda);
    Tensor b({0, 4}, DType::FP32, Device::Cuda);
    EXPECT_THROW(matmul(a, b), std::invalid_argument);
}

TEST(MatmulErrorTest, DTypeMismatch) {
    Tensor a({3, 4}, DType::FP32, Device::Cuda);
    Tensor b({4, 5}, DType::FP16, Device::Cuda);
    EXPECT_THROW(matmul(a, b), std::invalid_argument);
}

TEST(MatmulErrorTest, DeviceMismatch) {
    Tensor a({3, 4}, DType::FP32, Device::Cpu);
    Tensor b({4, 5}, DType::FP32, Device::Cuda);
    EXPECT_THROW(matmul(a, b), std::invalid_argument);
}

TEST(MatmulErrorTest, NonContiguous) {
    auto at = Tensor({4, 3}, DType::FP32, Device::Cuda).transpose(0, 1);
    Tensor b({3, 5}, DType::FP32, Device::Cuda);
    ASSERT_FALSE(at.is_contiguous());
    EXPECT_THROW(matmul(at, b), std::invalid_argument);
}

TEST(MatmulErrorTest, RankTooLow) {
    Tensor a({4}, DType::FP32, Device::Cuda);
    Tensor b({4}, DType::FP32, Device::Cuda);
    EXPECT_THROW(matmul(a, b), std::invalid_argument);
}
