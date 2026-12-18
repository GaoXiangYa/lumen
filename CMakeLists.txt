cmake_minimum_required(VERSION 3.20)
project(lumen LANGUAGES CXX)

include(CTest)
include(CMakeDependentOption)
include(FetchContent)
set(CMAKE_CXX_EXTENSIONS OFF)

# Keep dependency options local. FETCHCONTENT_SOURCE_DIR_GGUFPP allows offline builds.
function(lumen_add_ggufpp)
    set(BUILD_TESTING OFF)
    set(GGUFPP_BUILD_EXAMPLES OFF)
    if(POLICY CMP0135)
        cmake_policy(SET CMP0135 NEW)
    endif()
    FetchContent_Declare(ggufpp
        URL https://codeload.github.com/GaoXiangYa/ggufpp/tar.gz/381dd7187bcc9ff9c6474e5a3c3673ac43d003d4
        URL_HASH SHA256=4d9b4ffc87b3970ba0c8f0b0364aced7dcd624f5795bed0da1dd8279f8d43877)
    FetchContent_MakeAvailable(ggufpp)
endfunction()

option(LUMEN_SANITIZERS "Enable ASan and UBSan on GCC or Clang" OFF)
if(MSVC)
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:/W4;/permissive->")
else()
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic;-Wconversion;-Wsign-conversion>")
    if(LUMEN_SANITIZERS)
        add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-fsanitize=address,undefined;-fno-omit-frame-pointer>")
        add_link_options(-fsanitize=address,undefined)
    endif()
endif()

# An embedding application can supply its own backend and skip all model dependencies.
option(LUMEN_RUNTIME_ONLY "Build only the backend-neutral generation runtime" OFF)
add_library(lumen_runtime STATIC
    src/runtime/engine.cpp
    src/runtime/trace.cpp
    src/runtime/scheduler.cpp
    src/runtime/session.cpp
    src/runtime/turn.cpp
    src/runtime/sampler.cpp)
add_library(lumen::runtime ALIAS lumen_runtime)
target_compile_features(lumen_runtime PUBLIC cxx_std_20)
target_include_directories(lumen_runtime PUBLIC include)

if(BUILD_TESTING)
    find_package(GTest REQUIRED)
    include(GoogleTest)
    add_executable(lumen_backend_tests tests/backend_test.cpp tests/sampler_test.cpp tests/graph_test.cpp
        tests/memory_plan_test.cpp)
    target_include_directories(lumen_backend_tests PRIVATE src)
    target_link_libraries(lumen_backend_tests PRIVATE lumen::runtime GTest::gtest_main)
    gtest_discover_tests(lumen_backend_tests PROPERTIES LABELS unit)
endif()
if(LUMEN_RUNTIME_ONLY)
    return()
endif()

option(LUMEN_CUDA "Build single-GPU kernels and backend with the CUDA runtime" OFF)
if(LUMEN_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
endif()

lumen_add_ggufpp()
add_library(lumen_core STATIC
    src/backends/cpu/ops.cpp
    src/backends/cpu/output_projection.cpp
    src/io/inspect.cpp
    src/io/weight_reader.cpp
    src/models/registry.cpp
    src/models/qwen35/definition.cpp
    src/models/qwen35/config.cpp
    src/models/qwen35/cpu_model.cpp
    src/models/qwen35/delta_net.cpp
    src/models/qwen35/decoder.cpp
    src/models/qwen35/full_attention.cpp
    src/models/qwen35/graph.cpp
    src/models/qwen35/weights.cpp
    src/runtime/default_backend.cpp)
target_compile_features(lumen_core PUBLIC cxx_std_20)
target_include_directories(lumen_core PUBLIC include PRIVATE src)
target_link_libraries(lumen_core PUBLIC lumen::runtime ggufpp::ggufpp)

if(LUMEN_CUDA)
    set_target_properties(lumen_core PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON
        CUDA_EXTENSIONS OFF CUDA_RUNTIME_LIBRARY Shared)
    target_sources(lumen_core PRIVATE src/backends/cuda/runtime.cpp
        src/backends/cuda/matrix.cu src/backends/cuda/ops.cu
        src/backends/cuda/attention.cu src/backends/cuda/delta_net.cu
        src/models/qwen35/cuda_model.cpp)
    target_compile_definitions(lumen_core PUBLIC LUMEN_CUDA=1)
    target_link_libraries(lumen_core PRIVATE CUDA::cudart)
endif()

option(LUMEN_PACKED_PROJECTION "Cache 16-bit output weights for x86-64 SIMD projection" ON)
if(LUMEN_PACKED_PROJECTION)
    target_compile_definitions(lumen_core PRIVATE LUMEN_PACKED_PROJECTION=1)
endif()

# Row parallelism is opt-in per model. Serial inference also builds without OpenMP.
find_package(OpenMP QUIET COMPONENTS CXX)
if(OpenMP_CXX_FOUND)
    target_link_libraries(lumen_core PRIVATE OpenMP::OpenMP_CXX)
endif()

option(LUMEN_TOKENIZER "Build Qwen3.5 text support with ICU" ON)
if(LUMEN_TOKENIZER)
    find_package(ICU REQUIRED COMPONENTS uc i18n)
    target_sources(lumen_core PRIVATE src/tokenizer/byte_bpe.cpp src/tokenizer/tokenizer.cpp)
    target_compile_definitions(lumen_core PUBLIC LUMEN_TOKENIZER=1)
    target_link_libraries(lumen_core PRIVATE ICU::uc ICU::i18n)
endif()

cmake_dependent_option(LUMEN_CHAT "Render GGUF chat templates with Minja" ON "LUMEN_TOKENIZER" OFF)
if(LUMEN_CHAT)
    if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/minja/include/minja/minja.hpp" OR
       NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/json/single_include/nlohmann/json.hpp")
        message(FATAL_ERROR "Missing chat dependencies. Run git submodule update --init --recursive or configure with -DLUMEN_CHAT=OFF")
    endif()
    target_sources(lumen_core PRIVATE src/chat/chat_template.cpp)
    target_include_directories(lumen_core SYSTEM PRIVATE
        third_party/minja/include third_party/json/single_include)
    target_compile_definitions(lumen_core PUBLIC LUMEN_CHAT=1)

    add_executable(lumen-cli apps/lumen-cli.cpp)
    target_link_libraries(lumen-cli PRIVATE lumen_core ICU::uc)
endif()

add_subdirectory(eval)

add_executable(lumen-bench bench/main.cpp bench/benchmark.cpp bench/scheduled.cpp)
target_link_libraries(lumen-bench PRIVATE lumen_core)
target_include_directories(lumen-bench PRIVATE apps)
target_compile_definitions(lumen-bench PRIVATE
    LUMEN_BENCH_BUILD="${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION} $<CONFIG>")

add_executable(lumen-graph-example examples/graph_model.cpp)
target_link_libraries(lumen-graph-example PRIVATE lumen_core)

add_executable(lumen-schedule examples/schedule.cpp)
target_link_libraries(lumen-schedule PRIVATE lumen_core)

set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    apps/report.html apps/history.css apps/history.js apps/memory.css apps/memory.js)
file(READ apps/history.js history_js)
file(READ apps/history.css history_css)
file(READ apps/memory.js memory_js)
file(READ apps/memory.css memory_css)
file(READ apps/report.html report_template)
string(CONFIGURE "${report_template}" report_html @ONLY)
configure_file(apps/report_html.hpp.in report_html.hpp @ONLY)
add_executable(lumen apps/lumen.cpp apps/report.cpp)
target_include_directories(lumen PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(lumen PRIVATE lumen_core)

if(BUILD_TESTING)
    add_subdirectory(tests)
endif()
