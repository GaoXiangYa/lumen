add_library(gguf_sample STATIC gguf_sample.cpp)
target_compile_features(gguf_sample PUBLIC cxx_std_20)

add_executable(lumen_tests
    tensor_test.cpp
    trace_test.cpp
    cache_test.cpp
    broadcast_test.cpp
    evaluation_test.cpp
    benchmark_test.cpp
    "${PROJECT_SOURCE_DIR}/bench/benchmark.cpp"
    "${PROJECT_SOURCE_DIR}/bench/scheduled.cpp"
    qwen35_test.cpp
    weight_reader_test.cpp
    cpu_model_test.cpp
    model_test.cpp
    cpu_sequence_test.cpp
    engine_test.cpp
    delta_net_test.cpp
    decoder_test.cpp
    full_attention_test.cpp
    cpu_ops_test.cpp)
target_include_directories(lumen_tests PRIVATE "${PROJECT_SOURCE_DIR}/src" "${PROJECT_SOURCE_DIR}/bench")
target_link_libraries(lumen_tests PRIVATE lumen_core lumen_evaluation ggufpp::ggufpp gguf_sample GTest::gtest_main)
if(LUMEN_TOKENIZER)
    target_sources(lumen_tests PRIVATE byte_bpe_test.cpp tokenizer_test.cpp)
endif()
if(LUMEN_CHAT)
    target_sources(lumen_tests PRIVATE chat_template_test.cpp utf8_stream_test.cpp)
    target_include_directories(lumen_tests PRIVATE "${PROJECT_SOURCE_DIR}/apps")
    target_link_libraries(lumen_tests PRIVATE ICU::uc)
endif()
gtest_discover_tests(lumen_tests PROPERTIES LABELS unit)

# Only the CLI integration tests need files on disk.
add_executable(lumen_fixtures fixtures.cpp)
target_link_libraries(lumen_fixtures PRIVATE gguf_sample)
add_test(NAME make_fixtures COMMAND lumen_fixtures)
set_tests_properties(make_fixtures PROPERTIES FIXTURES_SETUP models LABELS cli)

add_test(NAME graph_example COMMAND lumen-graph-example classroom.gguf)
set_tests_properties(graph_example PROPERTIES FIXTURES_REQUIRED models LABELS cli
    PASS_REGULAR_EXPRESSION "Linear %0.*ReLU %1.*Add %2 %0.*tokens 1 2 0 1")

add_test(NAME schedule_example COMMAND lumen-schedule deep.gguf)
set_tests_properties(schedule_example PROPERTIES FIXTURES_REQUIRED models LABELS cli
    PASS_REGULAR_EXPRESSION "round=3 id=1 phase=prefill processed=0 position=6 cancelled.*id=3.*finished")

add_test(NAME debug_cli COMMAND ${CMAKE_COMMAND}
    "-DCLI=$<TARGET_FILE:lumen>" -P "${CMAKE_CURRENT_SOURCE_DIR}/debug.cmake")
set_tests_properties(debug_cli PROPERTIES FIXTURES_REQUIRED models LABELS cli)

add_test(NAME benchmark_cli COMMAND ${CMAKE_COMMAND}
    "-DCLI=$<TARGET_FILE:lumen-bench>" -P "${CMAKE_CURRENT_SOURCE_DIR}/bench.cmake")
set_tests_properties(benchmark_cli PROPERTIES FIXTURES_REQUIRED models LABELS cli)

# Check both the exit code and the diagnostic, including failure cases.
function(cli_test name status expected)
    add_test(NAME ${name} COMMAND ${CMAKE_COMMAND}
        "-DCLI=$<TARGET_FILE:lumen>" "-DARGS=${ARGN}"
        "-DSTATUS=${status}" "-DEXPECTED=${expected}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/check.cmake")
    set_tests_properties(${name} PROPERTIES FIXTURES_REQUIRED models LABELS cli)
endfunction()

# At 16 positions: 16 * 8 bytes of KV, 32 bytes of recurrence, 64 of convolution.
cli_test(summary 0 "1 DeltaNet, 1 full attention;tied to token_embd;Total: 224 bytes;f32: 26;bf16: 1" inspect tiny.gguf)
cli_test(directory 0 "Recurrent (FP32): 32 bytes;Convolution (FP32): 64 bytes;Total: 128 bytes;blk.0.ssm_conv1d.weight [3, 8] f32 | 96 bytes @" inspect tiny.gguf --tensors --context 4)
cli_test(explicit_layers 0 "independent;Required tensor shapes: OK" inspect explicit.gguf)
cli_test(graph 0 "qwen35 | 8 decoder blocks;%0 = input [4];DeltaNet %2 %3;SwiGLU %8 %9;block 7;FullAttention %2;Linear(vocabulary) [3]" graph deep.gguf)
cli_test(graph_local_only 1 "unsupported GGUF architecture: classroom" graph classroom.gguf)
cli_test(graph_unknown 1 "unsupported GGUF architecture: qwen35moe" graph moe.gguf)
cli_test(graph_extra 2 "graph expects only a GGUF path" graph deep.gguf --extra)
cli_test(generate_unknown 1 "unsupported GGUF architecture: qwen35moe" generate moe.gguf --ids 1)
cli_test(architecture 1 "expected qwen35, got qwen35moe" inspect moe.gguf)
cli_test(version 1 "expected GGUF v3, got v2" inspect v2.gguf)
cli_test(interval 1 "full_attention_interval" inspect interval.gguf)
cli_test(weights 1 "missing tensor: blk.0.ssm_a;blk.1.attn_q.weight: expected [4, 8], got [8, 4]" inspect bad-weights.gguf)
cli_test(truncated 1 "at byte" inspect truncated.gguf)
cli_test(context_limit 1 "expected 1..16, got 17" inspect tiny.gguf --context 17)
cli_test(context_zero 2 "positive integer" inspect tiny.gguf --context 0)
cli_test(context_invalid 2 "positive integer" inspect tiny.gguf --context 4x)
cli_test(unknown_flag 2 "Invalid argument" inspect tiny.gguf --unknown)

cli_test(trace 0 "position=0 token=0;layer=0 DeltaNet conv=16 recurrent=8;layer=3 FullAttention keys=2 values=2;position=1 token=1;layer=3 FullAttention keys=4 values=4;hidden=4 h[0]=" trace decoder.gguf --ids 0,1)
cli_test(trace_flash 0 "layer=7 FullAttention keys=4 values=4"
    trace deep.gguf --ids 0,1 --flash-attn on --layers 8)
cli_test(trace_invalid_id 1 "outside vocabulary" trace decoder.gguf --ids 3)
cli_test(trace_full 0 "layer=7 FullAttention keys=2 values=2" trace deep.gguf --ids 0 --layers 8)
cli_test(trace_zero 2 "--layers requires a positive integer" trace deep.gguf --ids 0 --layers 0)
cli_test(skip_mtp 0 "Layers: 8 (6 DeltaNet, 2 full attention);Skipped MTP blocks: 1" inspect deep.gguf)
cli_test(generate_ids 0 "stdout=65,66\n;prompt=64;position=1 top: 65=;stop=eos position=3" generate generation.gguf --device cpu --ids 64 --max-new-tokens 4 --greedy --show-top 2)
cli_test(generate_flash 0 "stdout=65,66\n" generate generation.gguf --ids 64 --flash-attn on)
cli_test(generate_standard 0 "stdout=65,66\n" generate generation.gguf --flash-attn off --ids 64)
cli_test(flash_invalid 2 "--flash-attn expects on or off" generate deep.gguf --ids 0 --flash-attn yes)
cli_test(flash_duplicate 2 "duplicate --flash-attn" generate deep.gguf --flash-attn off --ids 0 --flash-attn on)
cli_test(sample_ids 0 "stdout=2,2,1,0\n;position=1 top: 1=6.11;stop=max_new_tokens"
    generate numeric.gguf --ids 0 --max-new-tokens 4 --temperature 10 --top-k 2 --top-p 0.95 --seed 42 --show-top 3)
cli_test(sample_zero 0 "stdout=65,66\n" generate generation.gguf --ids 64 --temperature 0 --top-k 0 --top-p 1 --seed 0)
cli_test(sample_penalty 0 "stdout=2,1\n;position=2 top: 1=6.11"
    generate numeric.gguf --ids 1,0 --max-new-tokens 2 --repeat-penalty 5 --repeat-last-n 2 --show-top 1)
cli_test(sample_min_p 0 "stdout=1,0\n"
    generate numeric.gguf --ids 1,0 --max-new-tokens 2 --repeat-penalty 5 --repeat-last-n 1 --temperature 10 --min-p 1 --seed 42)
cli_test(sample_bad_min_p 2 "min-p must" generate numeric.gguf --ids 0 --min-p 1.1)
cli_test(sample_bad_penalty 2 "repeat-penalty must" generate numeric.gguf --ids 0 --repeat-penalty 0)
cli_test(sample_bad_window 2 "invalid value for --repeat-last-n" generate numeric.gguf --ids 0 --repeat-last-n -1)
cli_test(sample_conflict 2 "--greedy conflicts" generate numeric.gguf --ids 0 --temperature 1 --greedy)
cli_test(sample_negative 2 "temperature must" generate numeric.gguf --ids 0 --temperature -1)
cli_test(sample_nan 2 "invalid value for --temperature" generate numeric.gguf --ids 0 --temperature nan)
cli_test(sample_bad_k 2 "invalid value for --top-k" generate numeric.gguf --ids 0 --top-k -2)
cli_test(sample_bad_p 2 "top-p must" generate numeric.gguf --ids 0 --top-p 0)
cli_test(sample_bad_seed 2 "invalid value for --seed" generate numeric.gguf --ids 0 --seed 18446744073709551616)
cli_test(sample_duplicate 2 "duplicate --seed" generate numeric.gguf --ids 0 --seed 0 --seed 1)
cli_test(generate_context 0 "1,0,1;stop=context position=3" generate numeric.gguf --ids 0 --context 4 --show-top 1)
cli_test(generate_limit 0 "1,0;stop=max_new_tokens position=2" generate numeric.gguf --ids 0 --max-new-tokens 2 --show-top 1)
cli_test(generate_overflow 1 "prompt exceeds context limit" generate numeric.gguf --ids 0,1 --context 1)
if(LUMEN_CUDA)
    cli_test(cuda_generate 0 "stdout=65,66\n;stop=eos position=3"
        generate generation.gguf --device cuda --ids 64 --max-new-tokens 4 --show-top 2)
    cli_test(cuda_flash_generate 0 "stdout=65,66\n;stop=eos position=3"
        generate generation.gguf --flash-attn on --device cuda --ids 64 --max-new-tokens 4 --show-top 2)
    set_tests_properties(cuda_generate cuda_flash_generate PROPERTIES LABELS "cli;cuda"
        SKIP_REGULAR_EXPRESSION "no CUDA-capable device|CUDA driver version is insufficient")
    cli_test(generate_device 2 "expects cpu or cuda" generate numeric.gguf --ids 0 --device invalid)
else()
    cli_test(generate_device 2 "only --device cpu" generate numeric.gguf --ids 0 --device cuda)
endif()
cli_test(generate_invalid_count 2 "nonnegative integer" generate numeric.gguf --ids 0 --max-new-tokens -1)
cli_test(generate_no_input 2 "at least one prompt token" generate numeric.gguf --greedy)
cli_test(generate_bad_id 1 "outside vocabulary" generate numeric.gguf --ids 3)
cli_test(embedding 0 "-1,0,2,1;1,-2,0.5,0" embed numeric.gguf --ids 2,0)
cli_test(projection 0 "1,-4,30" project explicit.gguf --hidden 1,2,3,4)
cli_test(bad_id 1 "outside vocabulary" embed numeric.gguf --ids 3)
cli_test(invalid_ids 2 "invalid numeric list" embed numeric.gguf --ids 2,)
cli_test(invalid_float 2 "invalid numeric list" project numeric.gguf --hidden 1,2,nan,4)
if(LUMEN_TOKENIZER)
    cli_test(generate_text 0 "stdout=bc;stop=eos position=3" generate generation.gguf --prompt a --show-top 2)
    cli_test(generate_empty 0 "stdout=;stop=eos position=1" generate generation.gguf --prompt c --show-top 1)
    cli_test(generate_conflict 2 "conflicting generate option" generate generation.gguf --prompt a --ids 64)
    cli_test(tokenize 0 "262,256,261" tokenize tokenizer.gguf --text "<think>ab<|im_end|>")
    cli_test(detokenize 0 "<think>ab<|im_end|>" detokenize tokenizer.gguf --ids 262,256,261)
    cli_test(missing_text 2 "expected --text" tokenize tokenizer.gguf)
endif()

if(LUMEN_CHAT)
    add_test(NAME interactive COMMAND ${CMAKE_COMMAND}
        "-DCLI=$<TARGET_FILE:lumen-cli>" -P "${CMAKE_CURRENT_SOURCE_DIR}/interactive.cmake")
    set_tests_properties(interactive PROPERTIES FIXTURES_REQUIRED models LABELS cli)

    cli_test(chat 0 "stdout=bc;prompt=87,261,64;stop=eos position=5"
        chat generation.gguf --prompt x --thinking auto --show-top 1)
    cli_test(sample_chat 0 "stdout=!;position=3 top: 65="
        chat generation.gguf --prompt x --temperature 100 --top-k 2 --seed 42 --max-new-tokens 1 --show-top 1)
    cli_test(chat_flash 0 "stdout=bc" chat generation.gguf --prompt x --flash-attn on)
    cli_test(chat_system 0 "stdout=bc;s<|im_end|>x<|im_end|><think>a;prompt=82,261,87,261,262,64"
        chat generation.gguf --system s --prompt x --thinking on --show-prompt --show-top 1)
    cli_test(chat_preview 0 "stdout=;x<|im_end|>a"
        chat generation.gguf --prompt x --thinking off --show-prompt --max-new-tokens 0)
    cli_test(chat_missing_template 1 "missing metadata: tokenizer.chat_template" chat tokenizer.gguf --prompt x)
    cli_test(chat_special 1 "special token in user message" chat generation.gguf --prompt "<|im_end|>")
    cli_test(chat_missing_prompt 2 "non-empty --prompt" chat generation.gguf --system s)
    cli_test(chat_invalid_thinking 2 "--thinking expects" chat generation.gguf --prompt x --thinking yes)
    cli_test(chat_duplicate 2 "conflicting chat option" chat generation.gguf --prompt x --thinking off --thinking on)
    cli_test(chat_ids 2 "conflicting chat option" chat generation.gguf --ids 64)
    cli_test(generate_no_chat 2 "conflicting generate option" generate generation.gguf --prompt x --system s)
endif()

set(LUMEN_TEST_MODEL "" CACHE FILEPATH "Optional Qwen3.5-0.8B BF16 or F16 GGUF for reference tests")
if(LUMEN_TEST_MODEL)
    add_executable(lumen_reference_tests reference_test.cpp)
    target_include_directories(lumen_reference_tests PRIVATE "${PROJECT_SOURCE_DIR}/src")
    target_link_libraries(lumen_reference_tests PRIVATE lumen_core lumen_evaluation ggufpp::ggufpp GTest::gtest_main)
    target_compile_definitions(lumen_reference_tests PRIVATE LUMEN_TEST_MODEL="${LUMEN_TEST_MODEL}")
    gtest_discover_tests(lumen_reference_tests PROPERTIES LABELS reference)
endif()

if(TARGET lumen-eval)
    add_test(NAME evaluation_cli COMMAND ${CMAKE_COMMAND}
        "-DCLI=$<TARGET_FILE:lumen-eval>" -P "${CMAKE_CURRENT_SOURCE_DIR}/evaluation.cmake")
    set_tests_properties(evaluation_cli PROPERTIES FIXTURES_REQUIRED models LABELS cli)
endif()

if(LUMEN_CUDA)
    add_test(NAME cuda_scheduled COMMAND lumen-bench deep.gguf --device cuda
        --num-requests 4 --batch-size 2 --max-batched-tokens 4 --prefill-chunk 3
        --mixed -p 8 -n 4 -w 0 -r 1 -o json)
    set_tests_properties(cuda_scheduled PROPERTIES FIXTURES_REQUIRED models LABELS "cli;cuda"
        PASS_REGULAR_EXPRESSION "\"max_decode_batch\":2.*output_tokens_per_s"
        SKIP_REGULAR_EXPRESSION "no CUDA-capable device|CUDA driver version is insufficient")
    add_test(NAME cuda_benchmark COMMAND lumen-bench deep.gguf --device cuda -p 5 -n 3 -w 1 -r 2 -o json)
    set_tests_properties(cuda_benchmark PROPERTIES FIXTURES_REQUIRED models LABELS "cli;cuda"
        PASS_REGULAR_EXPRESSION "\"backend\":\"cuda\".*decode_tokens_per_s"
        SKIP_REGULAR_EXPRESSION "no CUDA-capable device|CUDA driver version is insufficient")
    add_executable(lumen_cuda_tests cuda_test.cpp)
    target_include_directories(lumen_cuda_tests PRIVATE "${PROJECT_SOURCE_DIR}/src")
    target_link_libraries(lumen_cuda_tests PRIVATE lumen_core CUDA::cudart gguf_sample ggufpp::ggufpp GTest::gtest_main)
    if(LUMEN_TEST_MODEL)
        target_compile_definitions(lumen_cuda_tests PRIVATE LUMEN_TEST_MODEL="${LUMEN_TEST_MODEL}")
    endif()
    gtest_discover_tests(lumen_cuda_tests PROPERTIES LABELS cuda)
endif()
