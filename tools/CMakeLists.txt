# dependencies

find_package(Threads REQUIRED)

# third-party

# ...

# flags

llama_add_compile_flags()

# tools

if (EMSCRIPTEN)
else()
    add_subdirectory(batched-bench)
    add_subdirectory(gguf-split)
    add_subdirectory(imatrix)
    add_subdirectory(llama-bench)
    add_subdirectory(completion)
    add_subdirectory(perplexity)
    add_subdirectory(quantize)
    if (LLAMA_BUILD_SERVER)
        # the chat app lives in ui/apps/chat, outside tools/
        add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../ui/apps/chat ${CMAKE_BINARY_DIR}/ui/apps/chat)
        add_subdirectory(cli)
        add_subdirectory(server)
    endif()
    add_subdirectory(tokenize)
    add_subdirectory(tts)
    add_subdirectory(mtmd)
    if (GGML_RPC)
        add_subdirectory(rpc)
    endif()
    if (LLAMA_CONNECT)
        add_subdirectory(connect)
    endif()
    if (NOT GGML_BACKEND_DL AND GGML_CPU)
        # these tools use backends directly (no dynamic loading) and depend on CPU backend symbols
        add_subdirectory(cvector-generator)
        add_subdirectory(export-lora)
    endif()
    add_subdirectory(fit-params)
    if (GGML_METAL)
        add_subdirectory(tuning)
    endif()
    add_subdirectory(results)
    if (LLAMA_KITTY_DIR)
        # Phase C measurement harness. Opt-in: absent unless -DLLAMA_KITTY_DIR is set.
        add_subdirectory(kitty-check)
        # Fused-attention dispatch test against the CPU oracle. Same opt-in.
        add_subdirectory(kitty-fa-test)
        # Storage-contract test: pages + sink + raw ring in one cache-shaped
        # allocation, padded through ggml_kitty_pack. Same opt-in.
        add_subdirectory(kitty-layout-test)
        # Accessor test for the GQA-collapse / small-N FA shape: 48 query heads,
        # 8 KV heads, one query token, KV padded far beyond the cached tokens.
        add_subdirectory(kitty-gqa-test)
        # Graph regression: the attention must be a descendant of every K write.
        add_subdirectory(kitty-attn-order-test)
        # Graph regression: a Kitty region descriptor must survive view, permute
        # and reshape, and be dropped by a view that moves the buffer base.
        add_subdirectory(kitty-region-propagate-test)
        # One CTest entry per kitty harness, all under label "kitty", so one
        # command runs everything: ctest --test-dir <build> -L kitty
        if (LLAMA_BUILD_TESTS)
            # kitty_tests and dump_cpp live in the core project; add it so one
            # ctest run covers them too.
            if (EXISTS "${LLAMA_KITTY_DIR}/CMakeLists.txt")
                add_subdirectory("${LLAMA_KITTY_DIR}" "${CMAKE_BINARY_DIR}/kitty")
            endif()

            set(LLAMA_KITTY_MODEL "" CACHE FILEPATH
                "kitty: GGUF model for the kitty-check ctest test. Empty: not registered.")

            foreach(_t kitty-fa-test kitty-layout-test kitty-gqa-test kitty-attn-order-test kitty-region-propagate-test)
                add_test(NAME ${_t} COMMAND ${_t})
                # No Vulkan device is an environment gap, not a regression.
                set_tests_properties(${_t} PROPERTIES LABELS kitty SKIP_RETURN_CODE 77)
            endforeach()

            # The cm1 mode forces the coopmat1 path and covers kitty V, so it
            # needs its own entry: the default run does not set GGML_VK_FA_PATH.
            add_test(NAME kitty-gqa-cm1-test COMMAND kitty-gqa-test cm1)
            set_tests_properties(kitty-gqa-cm1-test PROPERTIES LABELS kitty SKIP_RETURN_CODE 77)

            if (LLAMA_KITTY_MODEL)
                # Decodes a real model, so it only exists when a path is given.
                add_test(NAME kitty-check COMMAND kitty-check
                    -m "${LLAMA_KITTY_MODEL}" --n 512 --g 128 --boost 16 --eval-stride 32)
                set_tests_properties(kitty-check PROPERTIES LABELS kitty)
            else()
                message(STATUS "kitty: kitty-check ctest test not registered; set -DLLAMA_KITTY_MODEL=<model.gguf> to add it")
            endif()

            # compare.py: the independent NumPy reference against dump_cpp bytes.
            set(_kitty_python_ok OFF)
            if (TARGET dump_cpp)
                find_package(Python3 COMPONENTS Interpreter)
                if (Python3_Interpreter_FOUND)
                    execute_process(
                        COMMAND ${Python3_EXECUTABLE} -c "import numpy"
                        RESULT_VARIABLE _kitty_numpy
                        OUTPUT_QUIET ERROR_QUIET)
                    if (_kitty_numpy EQUAL 0)
                        set(_kitty_python_ok ON)
                    endif()
                endif()
            endif()

            if (_kitty_python_ok)
                add_test(NAME kitty-compare COMMAND
                    ${Python3_EXECUTABLE} "${LLAMA_KITTY_DIR}/tests/compare.py"
                    --exe $<TARGET_FILE:dump_cpp>
                    --out "${CMAKE_CURRENT_BINARY_DIR}/kitty-compare")
                set_tests_properties(kitty-compare PROPERTIES LABELS kitty)
            else()
                message(STATUS "kitty: compare.py ctest test not registered; needs the core project and python3 with numpy")
            endif()
        endif()
    endif()
endif()
