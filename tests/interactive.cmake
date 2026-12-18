# Keep this test independent of Python and terminal drivers. The fixture emits
# b and c, then EOS. Each new turn adds the previous user and assistant to the prompt.
function(dialogue name input status expected diagnostic)
    set(path "${CMAKE_CURRENT_BINARY_DIR}/${name}.txt")
    file(WRITE "${path}" "${input}")
    execute_process(COMMAND "${CLI}" ${ARGN} INPUT_FILE "${path}"
        RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error TIMEOUT 15)
    file(REMOVE "${path}")
    string(FIND "${error}" "${diagnostic}" found)
    if(NOT "${result}" STREQUAL "${status}" OR NOT "${output}" STREQUAL "${expected}" OR found EQUAL -1)
        message(FATAL_ERROR "${name}: exit ${result}, stdout='${output}', stderr='${error}'")
    endif()
endfunction()

dialogue(turns "\n/help\nx\ny\n/clear\nz\n/exit\nignored\n" 0 "bc\nbc\nbc\n" "history cleared"
    -m generation.gguf)
dialogue(debug "x\n" 0 "bc\n" "[debug] lumen-cli | prompt_tokens=3" generation.gguf --log-level debug)
dialogue(flash "x\n" 0 "bc\n" "" generation.gguf --flash-attn on)
dialogue(initial "y\n" 0 "bc\nbc\n" "" generation.gguf -p x)
dialogue(limit "x\n" 0 "b\n" "token limit" --model generation.gguf -n 1)
# With -c 8 and a system prompt, the second turn exceeds the limit. /clear
# must retain that system prompt, so xxxx still leaves no room for generation.
dialogue(history "x\ny\n/clear\nxxxx\nz\n" 1 "bc\nbc\n" "context full"
    generation.gguf -s s -c 8)
dialogue(recover "<|im_end|>\nx\n" 1 "bc\n" "special token" generation.gguf -c 5)
dialogue(thinking "/thinking on\nx\n/thinking off\nx\n" 1 "b\n" "context full"
    generation.gguf -c 4)
dialogue(invalid "" 2 "" "positive integer" generation.gguf -n -1)
dialogue(missing "" 1 "" "tokenizer.chat_template" tokenizer.gguf)
dialogue(sample "x\n/clear\nx\n" 0 "!\n!\n" "token limit" generation.gguf -n 1
    --temperature 100 --top-k 2 --top-p 1 --seed 42)
dialogue(bad_seed "" 2 "" "invalid value for --seed" generation.gguf --seed -1)
dialogue(conflict "" 2 "" "--greedy conflicts" generation.gguf --greedy --temperature 0.5)

# The stable fixture re-encodes the first prompt and both forwarded answer IDs.
dialogue(reuse "x\ny\n/clear\nz\n" 0 "bc\nbc\nbc\n"
    "[reused=0 prefill=3]\n[reused=5 prefill=4]\n[history cleared]\n[reused=0 prefill=3]"
    session.gguf --show-reuse)
dialogue(last_prediction "x\ny\n" 0 "b\nb\n" "[reused=3 prefill=5]"
    session.gguf --show-reuse -n 1)
dialogue(rewrite "/thinking on\nx\n/thinking off\ny\n" 0 "bc\nbc\n" "[reused=0 prefill=9]"
    session.gguf --show-reuse)
dialogue(retokenize "x\ny\n" 0 "bc\nbc\n" "[reused=0 prefill=7]" generation.gguf --show-reuse)
dialogue(retry_after_overflow "x\nverylonginput\ny\n" 1 "bc\nbc\n" "[reused=5 prefill=4]"
    session.gguf --show-reuse)
