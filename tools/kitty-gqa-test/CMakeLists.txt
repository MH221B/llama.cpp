# Kitty K accessor test for the GQA-collapse / small-N flash-attention shape,
# including the packed-page branch.
#
# Opt-in with the rest of the Kitty tooling: only built when -DLLAMA_KITTY_DIR is
# set. Links the real `llama` target so the Vulkan backend is registered, and
# compiles the Kitty core sources for the reference page encoder and the
# independent CPU decoders.

if (NOT LLAMA_KITTY_DIR)
    message(FATAL_ERROR "LLAMA_KITTY_DIR must point at the kitty/ directory")
endif()

add_executable(kitty-gqa-test main.cpp)

target_sources(kitty-gqa-test PRIVATE
    "${LLAMA_KITTY_DIR}/kitty_quant.cpp"
    "${LLAMA_KITTY_DIR}/kitty_dequant.cpp"
    "${LLAMA_KITTY_DIR}/kitty_page.cpp"
    "${LLAMA_KITTY_DIR}/kitty_value.cpp"
    "${LLAMA_KITTY_DIR}/kitty_ref_attn.cpp")

target_include_directories(kitty-gqa-test PRIVATE
    "${LLAMA_KITTY_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../include"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../src"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../ggml/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../ggml/src")

target_link_libraries(kitty-gqa-test PRIVATE llama)

if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(kitty-gqa-test PRIVATE -ffp-contract=off -fno-fast-math)
endif()

if (CMAKE_CXX_COMPILER_ID MATCHES "MSVC")
    # The extensionless build keeps /fp:precise (the default); only make sure
    # contraction is off so the reference encoder matches the GPU's `precise`
    # arithmetic.
    target_compile_options(kitty-gqa-test PRIVATE /fp:precise)
endif()
