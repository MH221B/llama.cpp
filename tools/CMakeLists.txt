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
    endif()
endif()
