# Kitty Phase C, task C-2: prefill-only measurement harness.
#
# Opt-in: only built when the caller sets -DLLAMA_KITTY_DIR=<path to the kitty/
# directory>. A normal build is unaffected. The kitty core is compiled from its
# own sources unmodified; nothing in this directory touches the engine.

if (NOT LLAMA_KITTY_DIR)
    message(FATAL_ERROR "LLAMA_KITTY_DIR must point at the kitty/ directory")
endif()

if (NOT EXISTS "${LLAMA_KITTY_DIR}/kitty_format.h")
    message(FATAL_ERROR "LLAMA_KITTY_DIR=${LLAMA_KITTY_DIR} does not contain kitty_format.h")
endif()

add_executable(kitty-check main.cpp)

target_sources(kitty-check PRIVATE
    "${LLAMA_KITTY_DIR}/kitty_quant.cpp"
    "${LLAMA_KITTY_DIR}/kitty_dequant.cpp"
    "${LLAMA_KITTY_DIR}/kitty_page.cpp"
    "${LLAMA_KITTY_DIR}/kitty_value.cpp"
    "${LLAMA_KITTY_DIR}/kitty_regions.cpp"
    "${LLAMA_KITTY_DIR}/kitty_ref_attn.cpp")

target_include_directories(kitty-check PRIVATE
    "${LLAMA_KITTY_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../include"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../src"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../ggml/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../ggml/src")

target_link_libraries(kitty-check PRIVATE llama)

if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    # The kitty format is defined under RNE with no contraction; these are the
    # INTERFACE flags kitty_core exports, applied by hand because this target
    # consumes the sources directly.
    target_compile_options(kitty-check PRIVATE -ffp-contract=off -fno-fast-math -Wall -Wextra)
endif()
