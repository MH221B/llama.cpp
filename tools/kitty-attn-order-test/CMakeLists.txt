# Kitty K write-order regression test.
#
# Opt-in with the rest of the Kitty tooling: only built when -DLLAMA_KITTY_DIR is
# set. Builds the production cache graph and checks that the attention node is a
# graph descendant of every write that feeds the K it reads.

if (NOT LLAMA_KITTY_DIR)
    message(FATAL_ERROR "LLAMA_KITTY_DIR must point at the kitty/ directory")
endif()

add_executable(kitty-attn-order-test main.cpp)

target_include_directories(kitty-attn-order-test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/../../include"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../src"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../ggml/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../ggml/src")

target_link_libraries(kitty-attn-order-test PRIVATE llama)
