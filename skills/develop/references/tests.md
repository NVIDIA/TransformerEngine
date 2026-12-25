# Unit test conventions

Target a realistic failure in a supported workload through a production entry point, choosing
inputs or call sequences that make the failure caller-observable (e.g., distinct values for inputs
that could be swapped, checked against an independent reference). Do not add tests solely for code
coverage.

Ensure any equally correct and performant implementation would pass: avoid asserting on private
state, internal calls, or implementation strategy even if nearby tests do. Keep diagnostic
instrumentation out of permanent assertions, and use benchmarks for performance claims.

## Whether and where

- Plan kernel and frontend coverage together. Exercise distinct kernel paths in C++ when easier and
  use a few representative PyTorch cases for integration; if PyTorch already covers the input
  matrix and checks kernel results, do not repeat it in C++ except for separate C++ contracts (such
  as caller-buffer bounds).
- Run the applicable checks in `AGENTS.md`; multi-layer validation can often be met by running
  existing suites and extending just one.
- Check the relevant `qa/` launcher for discovery and registration. Add new C++ test sources to
  their owning target (`test_operator` in
  [operator/CMakeLists.txt](../../../tests/cpp/operator/CMakeLists.txt) or `test_util` in
  [util/CMakeLists.txt](../../../tests/cpp/util/CMakeLists.txt)). Use distributed tests when the
  contract requires multiple ranks (e.g., FSDP checkpoint resharding).
- For bug fixes, prefer a small addition to an existing test that reproduces the failure through
  the production entry point and asserts the corrected outcome.

## Keep the suite small

- Fold new cases into an existing parametrized test rather than adding a sibling test.
- Cover only the axes the change can break: boundary shapes (empty, 1, non-multiples of tile/block
  size), affected dtypes and recipes, and forward plus backward when both change—not the full
  `dtype x recipe x shape x layout` product.
- Use small shapes and share setup and reference computation across cases. Prefer one multi-case
  test over repeating expensive setup (distributed launch, CUDA graph capture, large module build).

## Writing the test

- Reuse shared helpers: `tests/pytorch/utils.py` (`dtype_tols`, `assert_close`,
  `assert_close_grads`, `reset_rng_states`) and the file's `make_reference_and_test_tensors`;
  `tests/jax/utils.py` (`assert_allclose`, `dtype_tols`); `tests/cpp/test_common.h`.
- Follow "Numerical and Backend Validation" in `AGENTS.md` for references, tolerances, quantized
  operands, and skip reasons. Check gradients when backward changes.
- Verify assertions fail under the intended regression. Prefill caller-provided output buffers with
  a sentinel when it can expose unwritten regions (checking how the comparison treats it), and
  cover new rejection behavior that is part of the contract.
- When testing multiple implementations, assert each result before another call can overwrite it,
  and use separate or reset buffers so a skipped call cannot inherit an earlier result.
- Seed deterministically, avoid order or global-state dependencies, and name each test for the
  behavior it checks.
