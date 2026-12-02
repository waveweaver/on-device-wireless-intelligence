cmake_minimum_required(VERSION 3.20)
project(odwi_runtime LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()
if(MSVC)
  add_compile_options(/W4 /permissive- /utf-8)
else()
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

set(ODWI_MODELS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../models" CACHE PATH "exported model files")
add_library(odwi_runtime INTERFACE)
target_include_directories(odwi_runtime INTERFACE include)
target_compile_definitions(odwi_runtime INTERFACE ODWI_MODELS_DIR="${ODWI_MODELS_DIR}")

include(FetchContent)
FetchContent_Declare(googletest
  URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)
FetchContent_Declare(benchmark
  URL https://github.com/google/benchmark/archive/refs/tags/v1.9.1.tar.gz
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
set(BENCHMARK_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(benchmark)

enable_testing()
add_executable(runtime_tests tests/test_runtime.cpp)
target_link_libraries(runtime_tests PRIVATE odwi_runtime GTest::gtest_main)
include(GoogleTest)
gtest_discover_tests(runtime_tests)

add_executable(runtime_bench bench_runtime.cpp)
target_link_libraries(runtime_bench PRIVATE odwi_runtime benchmark::benchmark)
