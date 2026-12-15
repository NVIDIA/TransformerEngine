# Unit test conventions

Start with a realistic failure in a supported workload. Exercise a production entry point
and choose inputs or a sequence of calls that make the failure observable to the caller.
For example, if an operation might mix up two inputs, give them distinct values and
check the result against an independent reference. Do not add tests solely to increase
code coverage.

Would an equally correct and performant implementation pass? Avoid assertions on private
state, internal calls, or a particular implementation strategy, even when nearby tests
use them. If a test fails, rerun it with instrumentation or inspect private state to
diagnose the cause. Keep those diagnostics out of the permanent assertions. Use benchmarks
for performance claims.

## Whether and where

- Plan kernel and frontend coverage together. If C++ makes it easier to exercise distinct
  kernel paths, choose shapes and parameters that reach those paths there. A few representative
  PyTorch cases may suffice to check integration. If PyTorch already needs the full range of
  inputs and checks the kernel results, avoid repeating that matrix in C++. Keep cases that
  verify a separate contract, such as the bounds of a caller-provided buffer.
- Run the applicable checks in `AGENTS.md`. A validation requirement for several layers can
  often be satisfied by running existing tests and extending just one suite.
- Check the applicable `qa/` launcher for discovery and registration. For a new C++ test
  source, add it to the owning target, such as `test_operator` in
  [operator/CMakeLists.txt](../../../tests/cpp/operator/CMakeLists.txt) or `test_util` in
  [util/CMakeLists.txt](../../../tests/cpp/util/CMakeLists.txt). Use distributed coverage
  when the affected contract requires multiple ranks, as with FSDP checkpoint resharding.
- For a bug fix, prefer a small addition to an existing test that reproduces the original
  failure through the relevant production entry point and asserts the corrected outcome.

## Keep the suite small

- Fold new cases into an existing parametrized test by adding a value or parameter, not a sibling
  test.
- Cover what the change can break: boundary shapes (empty, one, not a multiple of the tile or block
  size), the affected dtypes and recipes, and forward plus backward when both change. Pick the axes
  the change touches instead of the full dtype x recipe x shape x layout product.
- Use small shapes, and share setup and reference computation across cases. Prefer one multi-case
  test over several that each repeat an expensive setup (distributed launch, CUDA graph capture,
  large module build).

## Writing the test

- Reuse helpers instead of local copies: `tests/pytorch/utils.py` (`dtype_tols`, `assert_close`,
  `assert_close_grads`, `reset_rng_states`) and the file's `make_reference_and_test_tensors`;
  `tests/jax/utils.py` (`assert_allclose`, `dtype_tols`); `tests/cpp/test_common.h`.
- Follow "Numerical and Backend Validation" in `AGENTS.md` for references, tolerances, quantized
  operands, and skip reasons. Check gradients when the backward changes.
- Check that the assertions would fail under the intended regression. Use a sentinel for
  caller-provided output buffers when it can expose an unwritten region, and check how the
  comparison treats it. Cover new rejection behavior where it is part of the contract.
- When testing multiple implementations, check each result before another call can overwrite
  it. Use separate output buffers or reset reused buffers so a skipped call cannot inherit a
  correct result from an earlier one.
- Seed deterministically and do not depend on test order or global state.
- Name each test for the behavior it checks, small enough to diagnose from its name.
