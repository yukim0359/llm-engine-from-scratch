#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

#include "llm/model/safetensors.hpp"
#include "test_safetensors_utils.hpp"

namespace {

namespace fs = std::filesystem;
using test_st::make_host_tensor;
using test_st::write_safetensors_at;

fs::path make_temp_dir(const std::string& name) {
    const fs::path dir = fs::temp_directory_path() / name;
    fs::remove_all(dir);
    fs::create_directories(dir);
    return dir;
}

void write_index(const fs::path& dir, const nlohmann::json& weight_map) {
    nlohmann::json index = {
        {"metadata", {{"total_size", 0}}},
        {"weight_map", weight_map},
    };
    std::ofstream out(dir / "model.safetensors.index.json");
    out << index.dump(2);
    if (!out) {
        throw std::runtime_error("failed to write index");
    }
}

}  // namespace

TEST(SafetensorsCheckpointTest, SingleFile) {
    const fs::path dir = make_temp_dir("st_ckpt_single");
    const std::vector<float> values = {1.f, 2.f, 3.f, 4.f};
    write_safetensors_at(dir / "model.safetensors", {make_host_tensor("w", {2, 2}, values)});

    SafetensorsCheckpoint ckpt(dir);
    EXPECT_TRUE(ckpt.contains("w"));
    EXPECT_FALSE(ckpt.contains("missing"));
    EXPECT_EQ(ckpt.load("w").to_host<float>(), values);
    fs::remove_all(dir);
}

TEST(SafetensorsCheckpointTest, ShardedCheckpoint) {
    const fs::path dir = make_temp_dir("st_ckpt_sharded");
    const std::vector<float> a = {1.f, 2.f};
    const std::vector<float> b = {3.f, 4.f, 5.f};
    write_safetensors_at(dir / "model-00001-of-00002.safetensors", {make_host_tensor("a", {2}, a)});
    write_safetensors_at(dir / "model-00002-of-00002.safetensors", {make_host_tensor("b", {3}, b)});
    write_index(dir, {
                         {"a", "model-00001-of-00002.safetensors"},
                         {"b", "model-00002-of-00002.safetensors"},
                     });

    SafetensorsCheckpoint ckpt(dir);
    EXPECT_TRUE(ckpt.contains("a"));
    EXPECT_TRUE(ckpt.contains("b"));
    EXPECT_FALSE(ckpt.contains("missing"));
    EXPECT_EQ(ckpt.load("a").to_host<float>(), a);
    EXPECT_EQ(ckpt.load("b").to_host<float>(), b);
    fs::remove_all(dir);
}

TEST(SafetensorsCheckpointTest, MultipleWeightsPerShard) {
    const fs::path dir = make_temp_dir("st_ckpt_multi");
    const std::vector<float> a = {1.f, 2.f};
    const std::vector<float> b = {3.f, 4.f};
    write_safetensors_at(dir / "model-00001-of-00001.safetensors",
                         {make_host_tensor("a", {2}, a), make_host_tensor("b", {2}, b)});
    write_index(dir, {
                         {"a", "model-00001-of-00001.safetensors"},
                         {"b", "model-00001-of-00001.safetensors"},
                     });

    SafetensorsCheckpoint ckpt(dir);
    EXPECT_EQ(ckpt.load("a").to_host<float>(), a);
    EXPECT_EQ(ckpt.load("b").to_host<float>(), b);
    fs::remove_all(dir);
}

TEST(SafetensorsCheckpointTest, MissingWeight) {
    const fs::path dir = make_temp_dir("st_ckpt_missing_weight");
    write_safetensors_at(dir / "model-00001-of-00001.safetensors",
                         {make_host_tensor("a", {2}, std::vector<float>{1.f, 2.f})});
    write_index(dir, {{"a", "model-00001-of-00001.safetensors"}});

    SafetensorsCheckpoint ckpt(dir);
    EXPECT_THROW(ckpt.load("missing"), std::out_of_range);
    fs::remove_all(dir);
}

TEST(SafetensorsCheckpointTest, MissingShard) {
    const fs::path dir = make_temp_dir("st_ckpt_missing_shard");
    write_index(dir, {{"a", "model-00001-of-00001.safetensors"}});
    EXPECT_THROW({ SafetensorsCheckpoint ckpt(dir); }, std::runtime_error);
    fs::remove_all(dir);
}

TEST(SafetensorsCheckpointTest, IndexShardMismatch) {
    const fs::path dir = make_temp_dir("st_ckpt_index_mismatch");
    write_safetensors_at(dir / "model-00001-of-00001.safetensors",
                         {make_host_tensor("a", {2}, std::vector<float>{1.f, 2.f})});
    write_index(dir, {{"missing_in_shard", "model-00001-of-00001.safetensors"}});
    EXPECT_THROW({ SafetensorsCheckpoint ckpt(dir); }, std::runtime_error);
    fs::remove_all(dir);
}

TEST(SafetensorsCheckpointTest, InvalidIndex) {
    {
        const fs::path dir = make_temp_dir("st_ckpt_bad_json");
        std::ofstream(dir / "model.safetensors.index.json") << "{not json";
        EXPECT_THROW({ SafetensorsCheckpoint ckpt(dir); }, nlohmann::json::exception);
        fs::remove_all(dir);
    }
    {
        const fs::path dir = make_temp_dir("st_ckpt_no_map");
        std::ofstream(dir / "model.safetensors.index.json") << "{\"metadata\":{}}";
        EXPECT_THROW({ SafetensorsCheckpoint ckpt(dir); }, std::runtime_error);
        fs::remove_all(dir);
    }
    {
        const fs::path dir = make_temp_dir("st_ckpt_empty_map");
        write_index(dir, nlohmann::json::object());
        EXPECT_THROW({ SafetensorsCheckpoint ckpt(dir); }, std::runtime_error);
        fs::remove_all(dir);
    }
    {
        const fs::path dir = make_temp_dir("st_ckpt_non_string");
        nlohmann::json index = {{"weight_map", {{"a", 1}}}};
        std::ofstream(dir / "model.safetensors.index.json") << index.dump();
        EXPECT_THROW({ SafetensorsCheckpoint ckpt(dir); }, std::runtime_error);
        fs::remove_all(dir);
    }
}

TEST(SafetensorsCheckpointTest, InvalidShardPath) {
    const auto expect_invalid = [](const std::string& dirname, const std::string& shard) {
        const fs::path dir = make_temp_dir(dirname);
        write_index(dir, {{"a", shard}});
        EXPECT_THROW({ SafetensorsCheckpoint ckpt(dir); }, std::runtime_error);
        fs::remove_all(dir);
    };

    expect_invalid("st_ckpt_path_parent", "../model.safetensors");
    expect_invalid("st_ckpt_path_subdir", "subdir/model.safetensors");
    expect_invalid("st_ckpt_path_empty", "");
    expect_invalid("st_ckpt_path_ext", "model.bin");
}
