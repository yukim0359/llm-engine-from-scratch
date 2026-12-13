#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "llm/model/weight_utils.hpp"
#include "llm/ops/ops.hpp"
#include "test_utils.hpp"

namespace {

template <typename T>
void expect_tensor_near(const Tensor& actual, const Tensor& expected) {
    ASSERT_EQ(actual.shape(), expected.shape());
    ASSERT_EQ(actual.dtype(), expected.dtype());

    const auto a = actual.template to_host<T>();
    const auto e = expected.template to_host<T>();
    ASSERT_EQ(a.size(), e.size());

    const auto [atol, rtol] = tolerances(DTypeTraits<T>::value);
    for (size_t i = 0; i < a.size(); ++i) {
        const float ref = to_f32(e[i]);
        EXPECT_NEAR(to_f32(a[i]), ref, atol + rtol * std::abs(ref)) << "index = " << i;
    }
}

Tensor host_matrix(std::vector<int64_t> shape, const std::vector<float>& values,
                   Device device = Device::Cpu) {
    return Tensor::from_host(std::move(shape), values, device);
}

}  // namespace

TEST(WeightUtilsTest, ConcatRows) {
    const Tensor a = host_matrix({2, 3}, {1, 2, 3, 4, 5, 6});
    const Tensor b = host_matrix({1, 3}, {7, 8, 9});
    const Tensor c = host_matrix({3, 3}, {10, 11, 12, 13, 14, 15, 16, 17, 18});

    const Tensor out = concat_rows({a, b, c});
    ASSERT_EQ(out.shape(), (std::vector<int64_t>{6, 3}));
    ASSERT_EQ(out.device(), Device::Cpu);
    EXPECT_EQ(out.to_host<float>(),
              (std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18}));
}

TEST(WeightUtilsTest, ConcatRowsCuda) {
    const Tensor a = host_matrix({2, 2}, {1, 2, 3, 4}, Device::Cuda);
    const Tensor b = host_matrix({3, 2}, {5, 6, 7, 8, 9, 10}, Device::Cuda);

    const Tensor out = concat_rows({a, b});
    ASSERT_EQ(out.shape(), (std::vector<int64_t>{5, 2}));
    ASSERT_EQ(out.device(), Device::Cuda);
    EXPECT_EQ(out.to_host<float>(), (std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}));
}

TEST(WeightUtilsTest, SingleTensor) {
    const Tensor a = host_matrix({3, 2}, {1, 2, 3, 4, 5, 6}, Device::Cuda);
    const Tensor out = concat_rows({a});
    ASSERT_EQ(out.shape(), a.shape());
    EXPECT_NE(out.data(), a.data());
    EXPECT_EQ(out.to_host<float>(), a.to_host<float>());
}

TEST(WeightUtilsTest, EmptyRows) {
    const Tensor a = host_matrix({2, 3}, {1, 2, 3, 4, 5, 6}, Device::Cuda);
    const Tensor empty({0, 3}, DType::FP32, Device::Cuda);
    const Tensor b = host_matrix({1, 3}, {7, 8, 9}, Device::Cuda);

    const Tensor out = concat_rows({a, empty, b});
    ASSERT_EQ(out.shape(), (std::vector<int64_t>{3, 3}));
    EXPECT_EQ(out.to_host<float>(), (std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8, 9}));
}

TEST(WeightUtilsTest, InvalidInput) {
    const Tensor a = host_matrix({2, 3}, {1, 2, 3, 4, 5, 6}, Device::Cuda);
    const Tensor b = host_matrix({1, 3}, {7, 8, 9}, Device::Cuda);

    EXPECT_THROW(concat_rows({}), std::invalid_argument);

    const Tensor rank1 = host_matrix({3}, {1, 2, 3}, Device::Cuda);
    EXPECT_THROW(concat_rows({rank1}), std::invalid_argument);
    EXPECT_THROW(concat_rows({a, rank1}), std::invalid_argument);

    const Tensor wrong_cols = host_matrix({1, 2}, {1, 2}, Device::Cuda);
    EXPECT_THROW(concat_rows({a, wrong_cols}), std::invalid_argument);

    const Tensor wrong_dtype = a.to(DType::FP16);
    EXPECT_THROW(concat_rows({a, wrong_dtype}), std::invalid_argument);

    const Tensor wrong_device = b.to(Device::Cpu);
    EXPECT_THROW(concat_rows({a, wrong_device}), std::invalid_argument);

    const Tensor non_contig =
        host_matrix({3, 2}, {1, 2, 3, 4, 5, 6}, Device::Cuda).transpose(0, 1);
    ASSERT_EQ(non_contig.shape(), a.shape());
    ASSERT_FALSE(non_contig.is_contiguous());
    EXPECT_THROW(concat_rows({non_contig}), std::invalid_argument);
    EXPECT_THROW(concat_rows({a, non_contig}), std::invalid_argument);
}

template <typename T>
class FusedQKVTest : public ::testing::Test {};

using FusedQKVTypes = ::testing::Types<float, __half, __nv_bfloat16>;
TYPED_TEST_SUITE(FusedQKVTest, FusedQKVTypes);

TYPED_TEST(FusedQKVTest, FusedQKVEquivalence) {
    constexpr DType dtype = DTypeTraits<TypeParam>::value;
    const int64_t B = 1;
    const int64_t C = 16;
    const int64_t Q = 16;
    const int64_t KV = 8;

    auto wq = Tensor::from_host({Q, C}, random_vector<TypeParam>(static_cast<size_t>(Q * C), 1),
                                Device::Cuda);
    auto wk = Tensor::from_host({KV, C}, random_vector<TypeParam>(static_cast<size_t>(KV * C), 2),
                                Device::Cuda);
    auto wv = Tensor::from_host({KV, C}, random_vector<TypeParam>(static_cast<size_t>(KV * C), 3),
                                Device::Cuda);
    const Tensor qkv_w = concat_rows({wq, wk, wv});

    const auto run = [&](int64_t S) {
        SCOPED_TRACE(S);
        auto x = Tensor::from_host({B, S, C},
                                   random_vector<TypeParam>(static_cast<size_t>(B * S * C), 10 + S),
                                   Device::Cuda);

        const Tensor fused = linear(x, qkv_w);
        const Tensor q = fused.narrow(2, 0, Q);
        const Tensor k = fused.narrow(2, Q, KV);
        const Tensor v = fused.narrow(2, Q + KV, KV);

        expect_tensor_near<TypeParam>(q, linear(x, wq));
        expect_tensor_near<TypeParam>(k, linear(x, wk));
        expect_tensor_near<TypeParam>(v, linear(x, wv));

        EXPECT_EQ(fused.dtype(), dtype);
        EXPECT_EQ(fused.shape(), (std::vector<int64_t>{B, S, Q + 2 * KV}));
    };

    run(/*S=*/4);  // Prefill
    run(/*S=*/1);  // Decode
}
