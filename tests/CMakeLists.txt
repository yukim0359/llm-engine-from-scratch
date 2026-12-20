include(FetchContent)

FetchContent_Declare(
  googletest
  GIT_REPOSITORY https://github.com/google/googletest.git
  GIT_TAG v1.17.0
)
set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

add_executable(engine_tests
  test_tensor.cpp
  test_linear.cpp
  test_linear_weight.cpp
  test_gptq_repack.cpp
  test_dequantize_int4.cpp
  test_rmsnorm.cpp
  test_add_rmsnorm.cpp
  test_elementwise.cpp
  test_swiglu.cpp
  test_embedding.cpp
  test_rope.cpp
  test_softmax.cpp
  test_matmul.cpp
  test_attention.cpp
  test_model.cpp
  test_kv_cache.cpp
  test_safetensors.cpp
  test_safetensors_checkpoint.cpp
  test_config_loader.cpp
  test_model_loader.cpp
  test_weight_utils.cpp
  test_tokenizer.cpp
  test_generation.cpp
  test_argmax.cpp
  test_moe_route.cpp
  test_indexed_linear.cpp
  test_moe_dispatch.cpp
  test_grouped_linear.cpp
  test_moe_combine.cpp
  test_moe.cpp
  test_cuda_graph.cpp
)

target_link_libraries(engine_tests PRIVATE
  engine
  GTest::gtest_main
)

target_compile_definitions(engine_tests PRIVATE
  TOKENIZER_MODEL_PATH="${CMAKE_SOURCE_DIR}/models/tinyllama/tokenizer.model"
  QWEN3_MODEL_DIR="${CMAKE_SOURCE_DIR}/models/Qwen3-8B"
)

add_test(NAME engine_tests COMMAND engine_tests)
