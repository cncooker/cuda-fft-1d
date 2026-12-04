cmake_minimum_required(VERSION 3.24)
project(cuda_fft_1d LANGUAGES CXX CUDA)

find_package(CUDAToolkit REQUIRED)

add_library(cuda_fft STATIC
    src/fft.cu
    src/plan.cu
)
target_include_directories(cuda_fft PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_link_libraries(cuda_fft PUBLIC CUDA::cudart)
set_target_properties(cuda_fft PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
)

include(CTest)
if(BUILD_TESTING)
    add_executable(cuda_fft_smoke tests/smoke_test.cpp)
    target_compile_features(cuda_fft_smoke PRIVATE cxx_std_17)
    target_link_libraries(cuda_fft_smoke PRIVATE cuda_fft)
    add_test(NAME cuda_fft_smoke COMMAND cuda_fft_smoke)

    add_executable(cuda_fft_len2 tests/len2_test.cpp)
    target_compile_features(cuda_fft_len2 PRIVATE cxx_std_17)
    target_link_libraries(cuda_fft_len2 PRIVATE cuda_fft)
    add_test(NAME cuda_fft_len2 COMMAND cuda_fft_len2)

    add_executable(cuda_fft_len3 tests/len3_test.cpp)
    target_compile_features(cuda_fft_len3 PRIVATE cxx_std_17)
    target_link_libraries(cuda_fft_len3 PRIVATE cuda_fft)
    add_test(NAME cuda_fft_len3 COMMAND cuda_fft_len3)
endif()