# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

add_executable(test_operator
               test_cast.cu
               test_partial_cast.cu
               test_cast_current_scaling.cu
               test_cast_current_scaling_grouped.cu
               test_cast_dbias.cu
               test_cast_dbias_dgelu.cu
               test_cast_gated_swiglu.cu
               test_cast_mxfp8_gated_swiglu.cu
               test_qdq.cu
               test_cast_mxfp4.cu
               test_cast_mxfp8.cu
               test_cast_mxfp8_act_exact.cu
               test_cast_mxfp8_grouped.cu
               test_grouped_workspace.cu
               test_cast_mxfp8_grouped_scaled_swiglu.cu
               test_cast_nvfp4_transpose.cu
               test_row_scaled_nvfp4_grouped_amax.cu
               test_row_scaled_nvfp4_grouped_cast.cu
               test_cast_float8blockwise.cu
               test_cast_float8blockwise_grouped.cu
               test_dequantize_mxfp8.cu
               test_dequantize_mxfp8_grouped.cu
               test_requantize_mxfp8_grouped.cu
               test_dequantize_float8blockwise_grouped.cu
               test_dequantize_nvfp4.cu
               test_transpose.cu
               test_cast_transpose.cu
               test_cast_transpose_current_scaling.cu
               test_cast_transpose_dbias.cu
               test_cast_transpose_dbias_dgelu.cu
               test_cast_transpose_dgeglu.cu
               test_act.cu
               test_scaled_activation.cu
               test_normalization.cu
               test_normalization_mxfp8.cu
               test_fused_moe_aux_loss.cpp
               test_memset.cu
               test_splits_to_offsets.cu
               test_multi_cast_transpose.cu
               test_multi_padding.cu
               test_multi_unpadding.cu
               test_softmax.cu
               test_causal_softmax.cu
               test_swizzle.cu
               test_multi_swizzle.cu
               test_swizzle_block_scaling.cu
               test_swap_first_dims.cu
               test_gemm.cu
               test_grouped_gemm.cu
               test_linear_attention.cu
               ../test_common.cu)

# Find required packages
find_package(OpenMP REQUIRED)
list(APPEND test_operator_LINKER_LIBS CUDA::cudart GTest::gtest_main ${TE_LIB} CUDA::nvrtc CUDNN::cudnn)

target_link_libraries(test_operator PUBLIC ${test_operator_LINKER_LIBS} OpenMP::OpenMP_CXX)
target_compile_options(test_operator PRIVATE -O2 -fopenmp)

# For debugging, configure with NVTE_TEST_DEBUG_CPP_UT_IN_PARALLEL=1 to register each GoogleTest case as
# its own ctest test, so failures are reported per case and can be selected with `ctest -R`.
if("$ENV{NVTE_TEST_DEBUG_CPP_UT_IN_PARALLEL}" STREQUAL "1")
  include(GoogleTest)
  gtest_discover_tests(test_operator DISCOVERY_TIMEOUT 600 DISCOVERY_MODE PRE_TEST)
elseif(NOT NVTE_TEST_NUM_SHARDS OR NVTE_TEST_NUM_SHARDS LESS_EQUAL 1)
  add_test(NAME test_operator COMMAND test_operator)
else()
  # If NVTE_TEST_NUM_SHARDS is set, shard tests so they can run on different CPUs in parallel
  message(STATUS "Sharding test_operator into ${NVTE_TEST_NUM_SHARDS} shards")
  math(EXPR last_shard "${NVTE_TEST_NUM_SHARDS} - 1")
  foreach(shard_index RANGE ${last_shard})
    set(test_name test_operator_shard${shard_index})
    add_test(NAME ${test_name} COMMAND test_operator)
    set_tests_properties(${test_name} PROPERTIES ENVIRONMENT
      "GTEST_TOTAL_SHARDS=${NVTE_TEST_NUM_SHARDS};GTEST_SHARD_INDEX=${shard_index}")
  endforeach()
endif()

add_executable(test_tiny_amax_scale_host test_tiny_amax_scale_host.cpp)
target_compile_options(test_tiny_amax_scale_host PRIVATE -O2 -Wall -Wextra)
add_test(NAME test_tiny_amax_scale_host COMMAND test_tiny_amax_scale_host)
