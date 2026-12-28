# Correctness review

Use [AGENTS.md](../../../AGENTS.md) and relevant [develop](../../develop/SKILL.md) guidance. Work
independently of review discussion and other reviewers. Do not edit code, post comments, or
delegate.

## Trace the affected contracts

- Start from a real caller and trace the changed production path through dispatch and fallbacks to
  the observable result. If state persists across calls, trace what can change between calls and
  its next use.
- For bug fixes, identify the original user-visible failure and the smallest configuration that
  reproduces it through a production entry point.
- For numerical edge cases, show how a supported workload reaches the problematic range.
  Compare the base and the native framework at the same precision. Before recommending
  a slower algorithm, fallback, or regression test, identify the violated guarantee,
  newly introduced regression, or practical impact that justifies it.
- Read changed and relevant existing tests to check whether they exercise the failing path and
  assert the failure (leaving the full case-by-case audit to the test reviewer when available).
- Compare against the closest sibling or replaced path for dropped validation, cleanup, defaults,
  and observable behavior across both sides of affected framework, binding, and common boundaries.
- Check that synchronization, allocation, and dispatch changes preserve supported graph
  capture, replay, and compilation behavior.
- Attempt to disprove each finding via guards, callers, sibling code, and targeted checks (using
  `qa/` launchers for test settings and prerequisites). Ground claims in changed lines, callers,
  tests, or specs, and state the concrete correctness, user, or maintenance risk. Omit stylistic
  preferences.

## Configuration and compatibility

- Check whether new options could be inferred from existing inputs. Trace explicit settings through
  defaults, dispatch, and fallbacks to verify TE honors them or clearly reports incompatibility.
- For each new `NVTE_*` variable, record its purpose, owner, scope, and default; verify the PR
  justifies process-wide scope and `docs/envvars.rst` documents its default, read timing, and
  interaction with explicit options.
- For environment variables, mutable globals, or implicit cross-component state, trace writers and
  readers across init, steady state, and cleanup (checking read-once behavior, overrides,
  concurrency, and stale state); prefer explicit args, configs, or component-owned state for
  operation-internal values.
- Check C API source and binary compatibility (preserving function signatures and published enum
  values), checkpoint/state backward compatibility (including PyTorch `_extra_state`), documented
  fallbacks, and optional dependency imports across supported versions and hardware.
- Verify optional libraries stay optional at import/use time, framework imports stay in their
  owning layer, downstream integrations match the owning project's supported usage, and dependency
  symbols/paths work in installed wheels (isolating and documenting any unavoidable private
  dependency).

## Execution and state

- Trace device, stream, and buffer ownership through the last asynchronous use, including
  cross-stream ordering and when callers may reuse or free workspace (e.g., side-stream copies
  still reading a buffer after return).
- Check shared state under concurrency and partial failure: trace cleanup and retries for stale
  state, leaks, or repeated side effects (such as applying a scale update twice).
- Check cache keys, lifetime, invalidation, and growth. For kernel specializations, verify
  that dispatch respects each variant's preconditions and preserves numerical correctness.

## Documentation accuracy

- Verify links, symbols, deprecation notices, and example APIs against the reviewed revision and
  supported dependency versions. Ensure examples define acronyms, shapes, and notation for their
  target audience, and require evidence or qualified language for accuracy, stability, equivalence,
  or performance claims.
