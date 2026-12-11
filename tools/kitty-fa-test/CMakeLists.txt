# Kitty fused-attention dispatch test.
#
# Opt-in with the rest of the Kitty tooling: only built when -DLLAMA_KITTY_DIR is
# set. Links the real `llama` target so the Vulkan backend is registered, and
# compiles the Kitty core sources directly for the reference oracle.

if (NOT LLAMA_KITTY_DIR)
    message(FATAL_ERROR "LLAMA_KITTY_DIR must point at the kitty/ directory")
endif()

add_executable(kitty-fa-test main.cpp)

add_executable(kitty-pack-test pack-test.cpp)

add_executable(kitty-v-pack-test v-pack-test.cpp)

foreach(tgt kitty-fa-test kitty-pack-test kitty-v-pack-test)
    target_sources(${tgt} PRIVATE
        "${LLAMA_KITTY_DIR}/kitty_quant.cpp"
        "${LLAMA_KITTY_DIR}/kitty_dequant.cpp"
        "${LLAMA_KITTY_DIR}/kitty_page.cpp"
        "${LLAMA_KITTY_DIR}/kitty_value.cpp"
        "${LLAMA_KITTY_DIR}/kitty_regions.cpp"
        "${LLAMA_KITTY_DIR}/kitty_ref_attn.cpp")

    target_include_directories(${tgt} PRIVATE
        "${LLAMA_KITTY_DIR}"
        "${CMAKE_CURRENT_SOURCE_DIR}/../../include"
        "${CMAKE_CURRENT_SOURCE_DIR}/../../src"
        "${CMAKE_CURRENT_SOURCE_DIR}/../../ggml/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/../../ggml/src")

    target_link_libraries(${tgt} PRIVATE llama)

    if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(${tgt} PRIVATE -ffp-contract=off -fno-fast-math)
    endif()
endforeach()
