cmake_minimum_required(VERSION 3.16)
project(kitty_kv_core LANGUAGES CXX)

# Standalone core: no ggml, no Vulkan, no model headers, no Windows-only APIs.
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

add_library(kitty_core STATIC
  kitty_quant.cpp
  kitty_dequant.cpp
  kitty_value.cpp
  kitty_page.cpp
  kitty_ref_attn.cpp
)
target_include_directories(kitty_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  # The packed bits are defined by IEEE binary32 round-to-nearest-even after each
  # named operation. Contraction into an FMA would change them, so it is off for
  # the library's own objects ...
  target_compile_options(kitty_core PRIVATE
    -ffp-contract=off -fno-fast-math -Wall -Wextra)
  # ... and, as INTERFACE options, for every target that links kitty_core: the
  # inline reconstruction in kitty_format.h is compiled under the caller's
  # flags, so the requirement has to travel with the library.
  target_compile_options(kitty_core INTERFACE
    -ffp-contract=off -fno-fast-math)
endif()

add_executable(kitty_tests tests/test_kitty.cpp)
target_link_libraries(kitty_tests PRIVATE kitty_core)
target_include_directories(kitty_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests")
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  # -ffp-contract=off / -fno-fast-math are inherited from kitty_core.
  target_compile_options(kitty_tests PRIVATE -Wall -Wextra -Wpedantic)
endif()

enable_testing()
add_test(NAME kitty_tests COMMAND kitty_tests)
set_tests_properties(kitty_tests PROPERTIES LABELS kitty)

# Phase B: independent cross-check.  dump_cpp links kitty_core (so it inherits
# -ffp-contract=off / -fno-fast-math through the INTERFACE options) and reads
# the same cases.bin dump_ref.py writes.
add_executable(dump_cpp tests/dump_cpp.cpp)
target_link_libraries(dump_cpp PRIVATE kitty_core)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(dump_cpp PRIVATE -Wall -Wextra)
endif()
