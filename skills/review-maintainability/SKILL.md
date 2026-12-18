---
name: review-maintainability
description: >-
  Review a Transformer Engine change for readability, coupling, workarounds, and the cost
  of maintaining its code, documentation, and tests. Use for independent maintainability review.
license: Apache-2.0
---

# Review maintainability

Read the change, the author's rationale, and the [repository guide](../../AGENTS.md). Assume the
change works and meets its performance goals. Trace the changed code with nearby callers and ask
what a maintainer must know to modify it safely. Work independently of review discussion and other
reviewers.

## Make the code easy to follow

- Check whether a function's name, signature, and call site clearly convey its behavior using
  established terminology; suggest a clearer name or split responsibilities when they do not.
- Spot decisions that require tracking distant setup, flags, or mutations. Keep related steps
  together. Trace one ordinary input through any new abstraction. Which helpers only forward it,
  which cases duplicate a general path, and what could disappear if the decision were
  made once where the required information first becomes available?
- Verify comments against the code: cut comments that restate the code, stale explanations,
  undefined labels, edit history, review dialogue, and agent notes; keep invariants, precision
  choices, and ordering constraints.

## Weigh reuse against coupling

- Look for existing functions with the same behavior. If reuse adds options, branches, or shared
  state, weigh the removed duplication against added complexity for existing callers; consider
  whether a smaller shared primitive keeps policies independent, and prefer fewer dependencies.
- For each special case, identify the underlying property and how other callers with that property
  behave. If the change works around a bug or gap elsewhere, recommend fixing it at the source and
  note any constraint that forces a local workaround.

## Review documentation and tests

- Read comments, docstrings, headers, and guides as their target audience. Cut repetition, routine
  behavior, and private details that do not affect callers (e.g., workspace docs should cover
  sizing and reuse, mentioning contents only if they affect caller obligations).
- Put symbol-specific parameters, defaults, restrictions, and compatibility notes in the symbol's
  docstring (such as PyTorch `DType` C enum mapping and legacy compatibility) rather than generic
  `.rst` prose; keep broader workflows in the guide and link to the API entry.
- Challenge tests that could fail on an equally correct, performant implementation (assertions on
  private state, intercepted calls, or implementation details, even if nearby tests use them).
  Name the caller-observable failure and production entry point instead, keeping instrumentation
  for diagnosis and benchmarks for performance.
- Flag tests that can be removed or folded into an existing suite, naming the surviving checks that
  protect the behavior (leaving detailed coverage and numerical audits to the test auditor).

## Return recommendations

For each material simplification, cite `file:line`, state the maintenance cost, and propose a
concrete change that preserves required behavior while noting material tradeoffs. Skip stylistic
preferences and unrelated refactors; if no simplification is warranted, say so. Do not edit files,
post comments, or delegate.
