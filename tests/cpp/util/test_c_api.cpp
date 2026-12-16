/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include <gtest/gtest.h>

// Defined in test_c_api.c, which is compiled as C.
extern "C" void call_every_c_api_function(void);

namespace {

// Read through a volatile so the compiler cannot prove the call unreachable.
volatile bool run_c_api_calls = false;

}  // namespace

// The C API calls are compiled as C and linked against the library, so building this test checks
// that the public headers are valid C and that every C API function is exported with C linkage.
// The calls use placeholder arguments, so they are never executed.
TEST(CApiTest, CompilesAndLinksAsC) {
  if (run_c_api_calls) {
    call_every_c_api_function();
  }
}
