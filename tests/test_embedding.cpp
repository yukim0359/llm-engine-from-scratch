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
std::vector<T> expected_rows(const std::vector<int32_t>& ids, const std::vector<T>& weight,
                             int64_t D) {
    std::vector<T> out(ids.size() * static_cast<size_t>(D));
    for (size_t i = 0; i < ids.size(); ++i) {
        const size_t row = static_cast<size_t>(ids[i]);
        for (int64_t d = 0; d < D; ++d) {
            out[i * static_cast<size_t>(D) + static_cast<size_t>(d)] =
                weight[row * static_cast<size_t>(D) + static_cast<size_t>(d)];
        }
    }
    return out;
}

template <typename T>
void run_case(const std::vector<int64_t>& ids_shape, const std::vector<int32_t>& ids_host,
              int64_t V, int64_t D) {
    SCOPED_TRACE(::testing::PrintToString(ids_shape));
    SCOPED_TRACE(D);

    const auto w_host = random_vector<T>(static_cast<size_t>(V * D), 0);

    auto ids = Tensor::from_host(ids_shape, ids_host, Device::Cuda);
    auto weight = Tensor::from_host({V, D}, w_host, Device::Cuda);
    auto out = embedding(ids, weight);

    auto expected_shape = ids_shape;
    expected_shape.push_back(D);

    EXPECT_EQ(out.shape(), expected_shape);
    EXPECT_EQ(out.dtype(), DTypeTraits<T>::value);
    EXPECT_EQ(out.device(), Device::Cuda);
    EXPECT_EQ(out.template to_host<T>(), expected_rows(ids_host, w_host, D));
}

}  // namespace

template <typename T>
class EmbeddingTest : public ::testing::Test {};

using EmbeddingTypes = ::testing::Types<float, __half, __nv_bfloat16>;
TYPED_TEST_SUITE(EmbeddingTest, EmbeddingTypes);

TYPED_TEST(EmbeddingTest, Lookup) {
    run_case<TypeParam>({4}, {2, 0, 4, 2}, 5, 3);
}

TYPED_TEST(EmbeddingTest, BatchedInput) {
    run_case<TypeParam>({2, 2}, {0, 2, 5, 1}, 6, 4);
}

TYPED_TEST(EmbeddingTest, LargeHiddenSize) {
    run_case<TypeParam>({1}, {1}, 3, 4096);
}

TYPED_TEST(EmbeddingTest, UnalignedHiddenSize) {
    run_case<TypeParam>({3}, {2, 0, 1}, 3, 257);
}

TYPED_TEST(EmbeddingTest, EmptyInput) {
    run_case<TypeParam>({0, 4}, {}, 5, 8);
}

TEST(EmbeddingErrorTest, IdsDTypeMismatch) {
    Tensor ids({3}, DType::FP32, Device::Cuda);
    Tensor weight({5, 4}, DType::FP32, Device::Cuda);
    EXPECT_THROW(embedding(ids, weight), std::invalid_argument);
}

TEST(EmbeddingErrorTest, WeightRankMismatch) {
    Tensor ids = Tensor::from_host({2}, std::vector<int32_t>{0, 1}, Device::Cuda);
    Tensor weight({4}, DType::FP32, Device::Cuda);
    EXPECT_THROW(embedding(ids, weight), std::invalid_argument);
}

TEST(EmbeddingErrorTest, DeviceMismatch) {
    Tensor ids = Tensor::from_host({2}, std::vector<int32_t>{0, 1}, Device::Cpu);
    Tensor weight({5, 4}, DType::FP32, Device::Cuda);
    EXPECT_THROW(embedding(ids, weight), std::invalid_argument);
}

TEST(EmbeddingErrorTest, NonContiguous) {
    Tensor ids = Tensor::from_host({2}, std::vector<int32_t>{0, 1}, Device::Cuda);
    auto weight = Tensor({4, 5}, DType::FP32, Device::Cuda).transpose(0, 1);

    ASSERT_FALSE(weight.is_contiguous());
    ASSERT_EQ(weight.shape(), (std::vector<int64_t>{5, 4}));
    EXPECT_THROW(embedding(ids, weight), std::invalid_argument);
}

TEST(EmbeddingErrorTest, EmptyIdsShape) {
    Tensor ids;
    Tensor weight({5, 4}, DType::FP32, Device::Cuda);
    EXPECT_THROW(embedding(ids, weight), std::invalid_argument);
}
