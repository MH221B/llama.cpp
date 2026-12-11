# Kitty K storage-contract test.
#
# Opt-in with the rest of the Kitty tooling: only built when -DLLAMA_KITTY_DIR is
# set. Links the real `llama` target so the Vulkan backend is registered, and
# compiles the Kitty core sources directly for the reference oracle.

if (NOT LLAMA_KITTY_DIR)
    message(FATAL_ERROR "LLAMA_KITTY_DIR must point at the kitty/ directory")
endif()

add_executable(kitty-layout-test main.cpp)

target_sources(kitty-layout-test PRIVATE
    "${LLAMA_KITTY_DIR}/kitty_quant.cpp"
    "${LLAMA_KITTY_DIR}/kitty_dequant.cpp"
    "${LLAMA_KITTY_DIR}/kitty_page.cpp"
    "${LLAMA_KITTY_DIR}/kitty_value.cpp"
    "${LLAMA_KITTY_DIR}/kitty_regions.cpp"
    "${LLAMA_KITTY_DIR}/kitty_ref_attn.cpp")

target_include_directories(kitty-layout-test PRIVATE
    "${LLAMA_KITTY_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../include"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../src"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../ggml/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../ggml/src")

target_link_libraries(kitty-layout-test PRIVATE llama)

if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(kitty-layout-test PRIVATE -ffp-contract=off -fno-fast-math)
endif()
