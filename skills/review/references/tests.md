# Test and numerical review

## Design coverage before reading the proposed tests

Use the brief, production change and existing tests to sketch the smallest set of cases
that would expose distinct failures through real callers. For each case, name the failure,
input, observable result and assertion. Reuse existing coverage where it suffices. Add a
parameter combination only when the interaction could change the outcome.

Then read the proposed tests, helpers and launchers. Revise your sketch for any failure
you overlooked. After comparing the proposed tests with your sketch, check skipped and
expected-failure cases and any weakened assertions independently. Before removing a case,
describe a bug specific to its path and show which surviving assertion would catch it.
If the check needs to move, say where.

## Regressions and integration paths

- For bug fixes, map the symptom and trigger to the smallest test through the production entry
  point that failed, checking whether an existing test already covers it or can with a parameter
  addition.
- Focus on caller-observable failures: when a test inspects private state, intercepts calls, or
  duplicates implementation logic, replace it with inputs or call sequences that expose the failure
  through the production API (e.g., reproducing an attention backward crash and checking outputs
  and gradients). Keep diagnostic instrumentation out of regression tests, and use benchmarks for
  performance claims.
- Record coverage gaps from unavailable hardware or dependencies. Use real capability guards for
  GPU behavior rather than simulated capabilities.
- Verify registration, settings, and hardware support in the authoritative `qa/` launcher, and
  cover distributed contracts (e.g., FSDP checkpointing, sharded optimizer state) when
  single-process tests cannot expose the failure.

## Test audit

Review each added or modified test and parameter group independently using
[AGENTS.md](../../../AGENTS.md) and [test conventions](../../develop/references/tests.md). Report
findings with `file:line` references to the main reviewer; do not edit files, post comments, or
delegate.

For each case or parameter group, say whether to keep, combine, replace or drop it.
Name the distinct failure and where a real caller would see it. Record inputs, production
entry point, executed implementation, asserted results, reference, tolerance, missing checks,
deleted or weakened assertions, and overlap with existing tests. For regression tests, check
that they expose the user-visible symptom and explain why they fail before the fix.

- Trace dispatch from fixtures and inputs to verify each new path or fallback is tested on a
  supported workload, targeting boundary shapes, layouts, dtypes, recipes, and error cases at
  specific failure modes.
- For rejection, warning and dispatch tests, imagine a backend that handles the input
  correctly tomorrow. Would accepting it violate a caller guarantee? Separate a safety
  invariant from the current way of enforcing it. For example, a wrapper may copy a
  strided tensor or use a fallback. Test the result alongside other supported inputs.
  Before retaining a private rejection test, trace how a production caller can supply
  that input. If the test alone constructs the invalid state, look for a failure at
  the component that creates the data. Explain any independent safety risk that still
  warrants a lower-level check.
- Verify assertions cover all correctness-bearing outputs (auxiliary outputs, mutations, saved
  tensors, scales, metadata, groups, gradients) against an independent or analytical reference.
- Trace each implementation's output to its assertion to ensure skipped writes cannot pass via
  reused buffers or be overwritten before comparison.
- Before requesting a new test, name a realistic failure that existing checks across all layers
  would miss (noting that frontend tests can verify kernel numerics while launch-only smoke tests
  cannot).

## Numerical evidence

- Follow `AGENTS.md` numerical rules: derive tolerances from the compared quantity, operand
  quantization, accumulation, reduction order, casts, rounding, and determinism (e.g., use BF16
  output tolerances when quantized operands are constructed to be exact). Expect bitwise agreement
  for reorganizations only when arithmetic and determinism are unchanged.
- Verify references and tolerances catch wrong scales, missing groups, transposed layouts, and
  unwritten outputs, and confirm dispatcher changes select and validate the intended backend.
