FetchContent_Declare(
  tokenizers_cpp
  GIT_REPOSITORY https://github.com/mlc-ai/tokenizers-cpp.git
  GIT_TAG c586c52f93f7b060753bd2388eb96a105cb7374d
  GIT_SUBMODULES ""
  SOURCE_SUBDIR rust
)
FetchContent_MakeAvailable(tokenizers_cpp)

find_program(CARGO_EXECUTABLE cargo
  HINTS "$ENV{HOME}/.cargo" "$ENV{CARGO_HOME}"
  PATH_SUFFIXES bin
  REQUIRED
)
# oniguruma uses computed goto, which nvc rejects. Build that crate with gcc
# even when the rest of the project is compiled by the CUDA toolchain.
find_program(TOKENIZERS_CC gcc REQUIRED)
find_program(TOKENIZERS_CXX g++ REQUIRED)

set(TOKENIZERS_RUST_DIR ${CMAKE_BINARY_DIR}/tokenizers-rust)
if(CMAKE_BUILD_TYPE STREQUAL "Debug")
  set(TOKENIZERS_RUST_PROFILE debug)
  set(TOKENIZERS_CARGO_FLAGS "")
else()
  set(TOKENIZERS_RUST_PROFILE release)
  set(TOKENIZERS_CARGO_FLAGS --release)
endif()
set(TOKENIZERS_RUST_LIB
  ${TOKENIZERS_RUST_DIR}/${TOKENIZERS_RUST_PROFILE}/libtokenizers_c.a
)

file(GLOB_RECURSE TOKENIZERS_RUST_SOURCES CONFIGURE_DEPENDS
  "${tokenizers_cpp_SOURCE_DIR}/rust/src/*.rs"
)

add_custom_command(
  OUTPUT ${TOKENIZERS_RUST_LIB}
  COMMAND ${CMAKE_COMMAND} -E env
          CARGO_TARGET_DIR=${TOKENIZERS_RUST_DIR}
          CC=${TOKENIZERS_CC}
          CXX=${TOKENIZERS_CXX}
          ${CARGO_EXECUTABLE} build ${TOKENIZERS_CARGO_FLAGS}
  WORKING_DIRECTORY ${tokenizers_cpp_SOURCE_DIR}/rust
  DEPENDS
    ${tokenizers_cpp_SOURCE_DIR}/rust/Cargo.toml
    ${TOKENIZERS_RUST_SOURCES}
  COMMENT "Building Hugging Face tokenizer"
  VERBATIM
)
add_custom_target(tokenizers_rust DEPENDS ${TOKENIZERS_RUST_LIB})

find_package(Threads REQUIRED)
add_library(hf_tokenizer STATIC IMPORTED GLOBAL)
set_target_properties(hf_tokenizer PROPERTIES
  IMPORTED_LOCATION ${TOKENIZERS_RUST_LIB}
  INTERFACE_INCLUDE_DIRECTORIES ${tokenizers_cpp_SOURCE_DIR}/include
)
target_link_libraries(hf_tokenizer INTERFACE
  Threads::Threads
  ${CMAKE_DL_LIBS}
)
add_dependencies(hf_tokenizer tokenizers_rust)
