add_library(lumen_evaluation STATIC evaluation.cpp qwen35.cpp sha256.cpp)
target_link_libraries(lumen_evaluation PUBLIC lumen::runtime)
target_include_directories(lumen_evaluation PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")

# The core and its numerical tests never require the optional JSON frontend.
set(json_root "${PROJECT_SOURCE_DIR}/third_party/json/single_include")
set(have_json OFF)
if(EXISTS "${json_root}/nlohmann/json.hpp")
    set(have_json ON)
endif()
option(LUMEN_EVAL "Build the offline JSON evaluation tools" ${have_json})
if(NOT LUMEN_EVAL)
    return()
endif()
if(NOT have_json)
    message(FATAL_ERROR "Run git submodule update --init third_party/json or set LUMEN_EVAL=OFF")
endif()

add_library(lumen_eval_json STATIC json.cpp)
target_link_libraries(lumen_eval_json PUBLIC lumen_evaluation)
target_include_directories(lumen_eval_json SYSTEM PRIVATE "${json_root}")

add_custom_target(lumen_eval_revision
    COMMAND "${CMAKE_COMMAND}" -P "${CMAKE_CURRENT_SOURCE_DIR}/revision.cmake"
    BYPRODUCTS "${CMAKE_CURRENT_BINARY_DIR}/revision.hpp"
    VERBATIM)
add_executable(lumen-eval main.cpp)
add_dependencies(lumen-eval lumen_eval_revision)
set_target_properties(lumen-eval PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
target_link_libraries(lumen-eval PRIVATE lumen_core lumen_eval_json)
target_include_directories(lumen-eval PRIVATE "${PROJECT_SOURCE_DIR}/apps" "${CMAKE_CURRENT_BINARY_DIR}")
target_compile_definitions(lumen-eval PRIVATE
    LUMEN_EVAL_BUILD="${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION} $<CONFIG>")

option(LUMEN_LLAMA_REFERENCE "Enable optional offline llama.cpp CPU reference export" OFF)
if(LUMEN_LLAMA_REFERENCE)
    find_package(llama CONFIG REQUIRED)
    if(NOT LLAMA_BUILD_COMMIT)
        message(FATAL_ERROR "A versioned llama.cpp package is required for reference export")
    endif()
    target_sources(lumen-eval PRIVATE llama_reference.cpp)
    target_link_libraries(lumen-eval PRIVATE llama)
    target_compile_definitions(lumen-eval PRIVATE LUMEN_LLAMA_REVISION="${LLAMA_BUILD_COMMIT}")
endif()
