cmake_minimum_required(VERSION 3.24)

# Read when CUDA is enabled inside project(), so this stays above it.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 90)
endif()

project(llm_engine_from_scratch LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_EXTENSIONS OFF)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(LLM_ENABLE_NVTX "Enable NVTX profiling" OFF)

find_package(CUDAToolkit REQUIRED)

include(FetchContent)
FetchContent_Declare(
  json
  GIT_REPOSITORY https://github.com/nlohmann/json.git
  GIT_TAG v3.11.3
  GIT_SHALLOW TRUE
)
set(JSON_BuildTests OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(json)

FetchContent_Declare(
  sentencepiece
  GIT_REPOSITORY https://github.com/google/sentencepiece.git
  GIT_TAG v0.2.1
  GIT_SHALLOW TRUE
)
set(SPM_ENABLE_SHARED OFF CACHE BOOL "" FORCE)
set(SPM_BUILD_TEST OFF CACHE BOOL "" FORCE)
set(SPM_ENABLE_TCMALLOC OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(sentencepiece)

FetchContent_Declare(
  cutlass
  GIT_REPOSITORY https://github.com/NVIDIA/cutlass.git
  GIT_TAG v3.9.2
  GIT_SHALLOW TRUE
  SOURCE_SUBDIR include
)
FetchContent_MakeAvailable(cutlass)

include(cmake/HuggingFaceTokenizer.cmake)

add_library(engine
  src/core/types.cu
  src/core/cuda_context.cu
  src/core/storage.cu
  src/core/cuda_graph.cu
  src/core/tensor.cu
  src/core/tensor_cast.cu
  src/core/tensor_contiguous.cu
  src/ops/linear.cu
  src/ops/linear_int4.cu
  src/ops/gptq_repack.cu
  src/ops/dequantize_int4.cu
  src/ops/rmsnorm.cu
  src/ops/elementwise.cu
  src/ops/embedding.cu
  src/ops/rope.cu
  src/ops/softmax.cu
  src/ops/matmul.cu
  src/ops/causal_mask.cu
  src/ops/attention.cu
  src/ops/argmax.cu
  src/ops/moe_route.cu
  src/ops/indexed_linear.cu
  src/ops/indexed_linear_int4.cu
  src/ops/moe_dispatch.cu
  src/ops/grouped_linear.cu
  src/ops/moe_combine.cu
  src/ops/decode_attention.cu
  src/ops/flash_attention.cu
  src/model/transformer_block.cu
  src/model/moe.cu
  src/model/model.cu
  src/model/kv_cache.cpp
  src/model/kv_cache_decode.cu
  src/model/config_loader.cpp
  src/model/safetensors.cpp
  src/model/model_loader.cpp
  src/runtime/tokenizer.cpp
  src/runtime/generation.cpp
)

target_include_directories(engine PUBLIC
  include
  ${sentencepiece_SOURCE_DIR}/src
)
target_include_directories(engine SYSTEM PRIVATE
  ${cutlass_SOURCE_DIR}/include
)
set_source_files_properties(src/ops/grouped_linear.cu PROPERTIES
  COMPILE_OPTIONS "--expt-relaxed-constexpr"
)
target_link_libraries(engine
  PUBLIC
    CUDA::cudart
    CUDA::cublas
    CUDA::cublasLt
    nlohmann_json::nlohmann_json
    sentencepiece-static
  PRIVATE
    hf_tokenizer
)

if(LLM_ENABLE_NVTX)
  target_compile_definitions(engine PRIVATE LLM_ENABLE_NVTX)
  target_include_directories(engine PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
  target_link_libraries(engine PRIVATE ${CMAKE_DL_LIBS})
endif()

add_executable(forward examples/forward.cpp)
target_link_libraries(forward PRIVATE engine)

add_executable(generate examples/generate.cpp)
target_link_libraries(generate PRIVATE engine)

add_executable(benchmark_generation benchmarks/benchmark_generation.cpp)
target_link_libraries(benchmark_generation PRIVATE engine)

add_executable(benchmark_batch_generation benchmarks/benchmark_batch_generation.cpp)
target_link_libraries(benchmark_batch_generation PRIVATE engine)

add_executable(profile_generation benchmarks/profile_generation.cpp)
target_link_libraries(profile_generation PRIVATE engine)

add_executable(profile_batch_generation benchmarks/profile_batch_generation.cpp)
target_link_libraries(profile_batch_generation PRIVATE engine)

add_executable(benchmark_decode_attention benchmarks/benchmark_decode_attention.cpp)
target_link_libraries(benchmark_decode_attention PRIVATE engine)

include(CTest)
if(BUILD_TESTING)
  add_subdirectory(tests)
endif()
