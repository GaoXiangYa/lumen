cmake_minimum_required(VERSION 3.20)
project(lumen_custom_backend LANGUAGES CXX)

# Standalone consumer. Replace ../.. with the path to the Lumen checkout.
set(LUMEN_RUNTIME_ONLY ON)
set(BUILD_TESTING OFF)
add_subdirectory(../.. lumen)
add_executable(custom_backend main.cpp)
target_link_libraries(custom_backend PRIVATE lumen::runtime)
