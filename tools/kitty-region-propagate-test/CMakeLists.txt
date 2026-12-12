# Kitty region descriptor propagation test.
#
# Opt-in with the rest of the Kitty tooling: only built when -DLLAMA_KITTY_DIR is
# set. Needs only ggml, because the check is on the graph builders, not on a
# backend.

if (NOT LLAMA_KITTY_DIR)
    message(FATAL_ERROR "LLAMA_KITTY_DIR must point at the kitty/ directory")
endif()

add_executable(kitty-region-propagate-test main.cpp)

target_include_directories(kitty-region-propagate-test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/../../ggml/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../ggml/src")

target_link_libraries(kitty-region-propagate-test PRIVATE ggml)
