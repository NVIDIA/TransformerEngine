# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

add_executable(test_util
               test_activation_table.cu
               test_c_api.c
               test_c_api.cpp
               test_nvrtc.cpp
               test_sigmoidf.cu
               test_string.cpp
               ../test_common.cu)


find_package(OpenMP REQUIRED)
find_package(Threads REQUIRED)
target_link_libraries(test_util PUBLIC
                      CUDA::cudart
                      GTest::gtest_main
                      ${TE_LIB}
                      CUDA::nvrtc
                      CUDNN::cudnn
                      OpenMP::OpenMP_CXX
                      Threads::Threads)
target_compile_options(test_util PRIVATE -O2 -fopenmp)

# test_c_api.c checks that the public headers are valid C, so compile it strictly.
set_source_files_properties(test_c_api.c PROPERTIES
                            COMPILE_OPTIONS "-pedantic-errors;-Werror;-Wall;-Wextra;-Wstrict-prototypes")
# test_sigmoidf.cu directly verifies the branch-free fast-math sigmoidf PTX path regardless of
# whether libtransformer_engine was built with NVTE_BUILD_ACTIVATION_WITH_FAST_MATH=ON.
set_source_files_properties(test_sigmoidf.cu PROPERTIES
                            COMPILE_OPTIONS "--use_fast_math"
                            COMPILE_DEFINITIONS "NVTE_FAST_MATH=1")
set_target_properties(test_util PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF)

# Check that test_c_api.c calls every function in the C API.
add_test(NAME CApiCoverage
         COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/check_c_api_coverage.py
                 ${CMAKE_SOURCE_DIR}/../../transformer_engine/common/include/transformer_engine
                 ${CMAKE_CURRENT_SOURCE_DIR}/test_c_api.c)

include(GoogleTest)
# MALLOC_PERTURB_ makes glibc overwrite freed memory, so a destructor that reads a destroyed object
# at exit crashes the test process, which ctest reports as a failure, instead of passing silently.
gtest_discover_tests(test_util DISCOVERY_TIMEOUT 600 PROPERTIES ENVIRONMENT "MALLOC_PERTURB_=165")
