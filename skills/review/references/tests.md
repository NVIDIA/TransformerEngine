# Test and numerical review

## Regressions and integration paths

- For a bug fix, map the original symptom and trigger to the smallest test case through the
  production entry point that exhibited the failure. Check whether an existing test protects the
  corrected outcome or can do so with a small parameter addition.
- Ask what failure a caller would observe. When a test inspects private state, intercepts
  calls, or reproduces implementation logic, identify an input or sequence of calls that
  would expose the failure through the production API. For example, reproduce an attention
  backward crash with the triggering configuration and compare outputs and gradients.
  Use instrumentation on a diagnostic rerun to confirm dispatch or explain a failure.
  Keep those diagnostics out of the regression test. Use benchmarks for performance claims.
- If production coverage needs unavailable hardware or dependencies, record the gap. Use real
  capability guards for GPU behavior. A simulated capability cannot establish behavior
  on the corresponding device.
- Find the authoritative launcher under `qa/` and verify registration, settings, and supported
  hardware. Cover affected distributed contracts such as FSDP checkpointing or sharded optimizer
  state when single-process tests cannot observe the failure.

## Test audit

The test auditor reviews each added or materially changed test and meaningful parameter
group independently. Use the [repository guide](../../../AGENTS.md) and the
[test conventions](../../develop/references/tests.md). Report findings to the main reviewer
with file and line references. Do not edit files, post comments, or delegate.

For each case, record the inputs, production entry point, actual implementation, expected and
asserted results, reference, tolerance, missing checks, and overlap with existing coverage.
Include deleted or weakened assertions. For regressions, identify whether the case observes
the original symptom or checks an implementation decision, and why it would fail before the fix.

- Trace dispatch from the fixtures and inputs. For each new implementation or fallback, check
  whether the suite would expose an incorrect result on a supported workload. Focus boundary
  shapes, layouts, dtypes, recipes, and error cases on specific failure modes.
- Check correctness-bearing results, including auxiliary outputs, mutations, saved tensors,
  scales, metadata, groups, and gradients where they matter. Use an independent reference or
  analytical result.
- Trace each implementation's output to its assertion. Would the test fail if that call skipped
  its writes? Check whether earlier results could survive in a reused buffer or a later call
  could overwrite the evidence before the assertion.
- Before requesting another test, name a realistic failure that existing assertions across
  all layers would miss. Check the actual path and assertions together. A frontend test can
  verify kernel numerics, while a smoke test that merely launches the same kernel cannot.
  When suggesting consolidation, name the surviving test and explain how it catches the failure.

## Numerical evidence

- Apply the numerical guidance in `AGENTS.md`. Derive tolerance from the quantity under
  comparison, operand quantization, accumulation, reduction order, cast points, output rounding,
  and determinism. Expect exact agreement for a pure reorganization only when arithmetic and
  determinism are preserved. For example, when operands are exactly representable in the
  quantized format and the result is BF16, reason from the BF16 output and accumulation.
- Check that the oracle and tolerances would expose plausible errors such as incorrect scales,
  missing groups, transposed layouts, and unwritten outputs. For a dispatcher change, verify the
  actual selected backend and compare its results under the triggering configuration.
