#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

#include "llm/core/tensor.hpp"

using namespace llm;

inline float to_f32(float v) {
    return v;
}

inline float to_f32(const __half& v) {
    unsigned short bits;
    std::memcpy(&bits, &v, sizeof(bits));
    return __half2float(__ushort_as_half(bits));
}

inline float to_f32(const __nv_bfloat16& v) {
    unsigned short bits;
    std::memcpy(&bits, &v, sizeof(bits));
    return __bfloat162float(__ushort_as_bfloat16(bits));
}

template <typename T>
T from_f32(float v);

template <>
inline float from_f32<float>(float v) {
    return v;
}

template <>
inline __half from_f32<__half>(float v) {
    return __float2half(v);
}

template <>
inline __nv_bfloat16 from_f32<__nv_bfloat16>(float v) {
    return __float2bfloat16(v);
}

template <typename T>
std::vector<T> random_vector(size_t size, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    std::vector<T> values(size);
    for (auto& v : values) {
        v = from_f32<T>(dist(rng));
    }
    return values;
}

struct Tolerance {
    double atol;
    double rtol;
};

inline Tolerance tolerances(DType dtype) {
    switch (dtype) {
        case DType::FP32:
            return {1e-5, 1e-5};
        case DType::FP16:
            return {1e-4, 1e-3};
        case DType::BF16:
            return {1e-3, 1e-2};
        default:
            throw std::invalid_argument("unsupported dtype");
    }
}

template <typename T>
void expect_near_vec(const std::vector<T>& actual, const std::vector<double>& expected,
                     Tolerance tol) {
    ASSERT_EQ(actual.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_NEAR(to_f32(actual[i]), expected[i], tol.atol + tol.rtol * std::abs(expected[i]))
            << "index = " << i;
    }
}

template <typename T>
void expect_near_vec(const std::vector<T>& actual, const std::vector<double>& expected) {
    expect_near_vec(actual, expected, tolerances(DTypeTraits<T>::value));
}
