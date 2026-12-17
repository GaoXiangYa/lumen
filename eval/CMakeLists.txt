add_library(lumen_evaluation STATIC evaluation.cpp sha256.cpp)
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

execute_process(COMMAND git rev-parse HEAD WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
    OUTPUT_VARIABLE revision OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
if(NOT revision)
    set(revision "unversioned")
endif()
add_executable(lumen-eval main.cpp)
set_target_properties(lumen-eval PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
target_link_libraries(lumen-eval PRIVATE lumen_core lumen_eval_json)
target_include_directories(lumen-eval PRIVATE "${PROJECT_SOURCE_DIR}/apps")
target_compile_definitions(lumen-eval PRIVATE
    LUMEN_EVAL_BUILD="lumen ${revision} ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION} $<CONFIG>")
