#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

#include "llm/model/safetensors.hpp"
#include "test_safetensors_utils.hpp"
#include "test_utils.hpp"

namespace {

namespace fs = std::filesystem;
using test_st::make_host_tensor;
using test_st::write_raw_safetensors;
using test_st::write_safetensors;
using test_st::write_u64_le;

}  // namespace

TEST(SafetensorsTest, LoadFP32) {
    std::vector<float> values(12);
    for (int i = 0; i < 12; ++i) {
        values[i] = static_cast<float>(i);
    }
    const auto path =
        write_safetensors("st_f32.safetensors", {make_host_tensor("a", {3, 4}, values)});

    SafetensorsFile file(path);
    ASSERT_TRUE(file.contains("a"));
    Tensor t = file.load("a");
    EXPECT_EQ(t.shape(), (std::vector<int64_t>{3, 4}));
    EXPECT_EQ(t.dtype(), DType::FP32);
    EXPECT_EQ(t.to_host<float>(), values);
    fs::remove(path);
}

TEST(SafetensorsTest, LoadFP16) {
    std::vector<__half> values(8);
    for (int i = 0; i < 8; ++i) {
        values[i] = from_f32<__half>(static_cast<float>(i));
    }
    const auto path = write_safetensors("st_f16.safetensors", {make_host_tensor("b", {8}, values)});

    Tensor t = SafetensorsFile(path).load("b");
    EXPECT_EQ(t.shape(), (std::vector<int64_t>{8}));
    EXPECT_EQ(t.dtype(), DType::FP16);
    EXPECT_EQ(t.to_host<__half>(), values);
    fs::remove(path);
}

TEST(SafetensorsTest, LoadBF16) {
    std::vector<__nv_bfloat16> values(16);
    for (int i = 0; i < 16; ++i) {
        values[i] = from_f32<__nv_bfloat16>(static_cast<float>(i));
    }
    const auto path =
        write_safetensors("st_bf16.safetensors", {make_host_tensor("c", {4, 4}, values)});

    Tensor t = SafetensorsFile(path).load("c");
    EXPECT_EQ(t.shape(), (std::vector<int64_t>{4, 4}));
    EXPECT_EQ(t.dtype(), DType::BF16);
    EXPECT_EQ(t.to_host<__nv_bfloat16>(), values);
    fs::remove(path);
}

TEST(SafetensorsTest, LoadINT32) {
    const std::vector<int32_t> values = {1, -2, 3, 4, 5, 6};
    const auto path =
        write_safetensors("st_i32.safetensors", {make_host_tensor("qweight", {2, 3}, values)});

    Tensor t = SafetensorsFile(path).load("qweight");
    EXPECT_EQ(t.shape(), (std::vector<int64_t>{2, 3}));
    EXPECT_EQ(t.dtype(), DType::INT32);
    EXPECT_EQ(t.to_host<int32_t>(), values);
    fs::remove(path);
}

TEST(SafetensorsTest, MultipleTensors) {
    std::vector<float> a_vals = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    std::vector<__half> b_vals(8);
    for (int i = 0; i < 8; ++i) {
        b_vals[i] = from_f32<__half>(static_cast<float>(i));
    }

    const auto path = write_safetensors(
        "st_multi.safetensors",
        {make_host_tensor("a", {3, 4}, a_vals), make_host_tensor("b", {8}, b_vals)});

    SafetensorsFile file(path);
    EXPECT_EQ(file.load("a").to_host<float>(), a_vals);
    EXPECT_EQ(file.load("b").to_host<__half>(), b_vals);
    fs::remove(path);
}

TEST(SafetensorsTest, MissingTensor) {
    const auto path = write_safetensors("st_missing.safetensors",
                                        {make_host_tensor("a", {2}, std::vector<float>{1.f, 2.f})});
    SafetensorsFile file(path);
    EXPECT_FALSE(file.contains("nope"));
    EXPECT_THROW(file.load("nope"), std::out_of_range);
    fs::remove(path);
}

TEST(SafetensorsTest, InvalidHeader) {
    {
        const auto path = write_raw_safetensors("st_bad_header.safetensors", "{bad}");
        EXPECT_THROW({ SafetensorsFile file(path); }, nlohmann::json::exception);
        fs::remove(path);
    }
    {
        const fs::path path = fs::temp_directory_path() / "st_header_too_large.safetensors";
        {
            std::ofstream out(path, std::ios::binary);
            write_u64_le(out, 1000);  // claims more header than file has
            out.write("{}", 2);
        }
        EXPECT_THROW({ SafetensorsFile file(path); }, std::invalid_argument);
        fs::remove(path);
    }
}

TEST(SafetensorsTest, InvalidOffset) {
    const auto path = write_raw_safetensors(
        "st_bad_offset.safetensors",
        nlohmann::json{{"a", {{"dtype", "F32"}, {"shape", {2}}, {"data_offsets", {0, 8}}}}}.dump(),
        std::vector<char>(sizeof(float), 0));  // only 4 bytes, offsets claim 8
    EXPECT_THROW({ SafetensorsFile file(path); }, std::invalid_argument);
    fs::remove(path);
}

TEST(SafetensorsTest, SizeMismatch) {
    const auto path = write_raw_safetensors(
        "st_size_mismatch.safetensors",
        nlohmann::json{{"a", {{"dtype", "F32"}, {"shape", {2, 2}}, {"data_offsets", {0, 8}}}}}
            .dump(),
        std::vector<char>(8, 0));  // claims 8 bytes, shape needs 16
    EXPECT_THROW({ SafetensorsFile file(path); }, std::invalid_argument);
    fs::remove(path);
}

TEST(SafetensorsTest, NonIntegerShape) {
    const auto path = write_raw_safetensors(
        "st_non_int_shape.safetensors",
        R"({"a":{"dtype":"F32","shape":[2.5,4],"data_offsets":[0,32]}})", std::vector<char>(32, 0));
    EXPECT_THROW({ SafetensorsFile file(path); }, std::invalid_argument);
    fs::remove(path);
}

TEST(SafetensorsTest, DuplicateKey) {
    const auto path =
        write_raw_safetensors("st_dup_key.safetensors",
                              R"({"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},)"
                              R"("a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}})",
                              std::vector<char>(4, 0));
    EXPECT_THROW({ SafetensorsFile file(path); }, std::invalid_argument);
    fs::remove(path);
}

TEST(SafetensorsTest, TrailingData) {
    std::vector<char> data(8, 0);  // 4 bytes tensor + 4 bytes trailing
    const auto path = write_raw_safetensors(
        "st_trailing.safetensors",
        nlohmann::json{{"a", {{"dtype", "F32"}, {"shape", {1}}, {"data_offsets", {0, 4}}}}}.dump(),
        data);
    EXPECT_THROW({ SafetensorsFile file(path); }, std::invalid_argument);
    fs::remove(path);
}
