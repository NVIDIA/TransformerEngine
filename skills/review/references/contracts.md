# Correctness review

Use the [repository guide](../../../AGENTS.md) and relevant
[development guidance](../../develop/SKILL.md). Work independently of review discussion
and other reviewers. Do not edit code, post comments, or delegate.

## Trace the affected contracts

- Start from a real caller and identify a plausible failure. Trace the changed production
  path through dispatch and any fallback to the observable result. If state survives a call,
  consider what can change between calls and trace the next use of that state.
- For a bug fix, identify the original user-visible failure and the smallest configuration
  that reproduces it through a production entry point.
- Read the changed tests yourself. Check relevant existing coverage even when no tests
  changed. Would the tests exercise the failing path and would an assertion catch the
  failure? Leave the detailed case-by-case audit to the test reviewer when available.
- Compare with the closest sibling or replaced path for dropped validation, cleanup,
  defaults, and observable behavior. Check contracts on both sides of any affected
  framework, binding, or common-layer boundary.
- Check performance-sensitive paths for device synchronization, launches, allocations, copies,
  and graph capture or compilation constraints. Use counts along the real path for structural
  claims and comparable measurements for timing claims, new kernel variants, or nontrivial caches.
  Scope findings to the affected execution path and its supported contracts.
- Try to disprove each finding using guards, callers, the sibling implementation, and targeted
  checks. Use the launchers in `qa/` to identify test settings and prerequisites. Ground claims in
  changed lines and relevant callers, tests, or specifications. Explain the concrete risk to
  correctness, users, or future maintenance. Omit purely stylistic preferences.

## Configuration and compatibility

- For each new option, ask whether TE can reliably infer the choice from existing inputs.
  Trace explicit settings through defaults, dispatch, and fallback. Check that TE honors the
  requested behavior or clearly reports an incompatible configuration.
- For every new `NVTE_*` variable, record its purpose, owner, scope, and default. Verify that
  the PR explains why process-wide scope is needed and that `docs/envvars.rst` describes the
  default, when it is read, and how it interacts with explicit options.
- For new or changed uses of environment variables, mutable globals, or other implicit state
  across components, trace writers and readers through initialization,
  steady state, and cleanup. Check read-once behavior, overrides, concurrency, and stale state
  across callers. Look for an explicit argument, configuration object, or component-owned state
  when the value is internal to the operation.
- Check both source and binary compatibility for public C APIs. Preserve existing function
  signatures and numeric values of published enums. Check older checkpoints and serialized
  state, including PyTorch `_extra_state`, against the changed reader. Evaluate documented
  fallbacks and optional dependency imports on supported versions and hardware.
- Follow repository placement and registration conventions. Confirm optional libraries stay
  optional at import or use time and framework imports stay in their owning layer. For a
  downstream integration, confirm the owning project supports the example or behavior.
- Check whether dependency symbols, paths, and behavior are supported across the required
  versions. For example, a loader that searches a dependency's source tree may fail with an
  installed wheel. Verify that unavoidable private dependencies are isolated and documented.

## Execution and state

- Trace device, stream, and buffer ownership from launch through the last asynchronous use.
  Check ordering across streams, including when a caller can reuse or release workspace.
  For example, a copy on a side stream can still be reading a buffer after the call returns.
- For shared state, check concurrent calls and failure paths. If an operation fails partway,
  trace cleanup and the next call or retry. Look for stale state, leaked resources, or repeated
  side effects such as applying a scale update twice.
- For caches, check the key, lifetime, invalidation, and growth. For kernel specializations,
  match the benchmark to the affected shapes, dtypes, backend, and hardware, and check numerical
  correctness alongside performance.

## Documentation accuracy

- Verify links and symbols against the reviewed revision. Check deprecation notices and make
  sure examples use supported APIs available in the stated versions of TE and its dependencies.
  Check that the intended audience can follow the examples, with acronyms, shapes, and notation
  defined before use. Ask for evidence or qualified language for material claims about accuracy,
  stability, equivalence, or performance.
