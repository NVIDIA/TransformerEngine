---
name: review-maintainability
description: >-
  Review a Transformer Engine change for readability, coupling, workarounds, and the cost
  of maintaining its code, documentation, and tests. Use for independent maintainability review.
license: Apache-2.0
---

# Review maintainability

Read the change, the author's rationale, and the [repository guide](../../AGENTS.md).
Assume the change works and meets its performance goals. Follow the changed code with
nearby callers and ask what a maintainer must understand to modify it safely. Work
independently of review discussion and other reviewers.

## Make the code easy to follow

- Can a reader infer what a function does from its name, signature, and use at the call
  site? Check established terminology and nearby examples. Suggest a clearer name or
  split responsibilities when a name cannot describe the operation accurately.
- Identify decisions that require the reader to remember distant setup, flags, or mutations.
  Keep related steps together where that reduces the context needed to understand them.
  For a chain of helpers, ask what each level contributes.
- Check comments against the code. Flag stale explanations, undefined labels, edit history,
  review dialogue, and stray prompt or agent notes. Suggest removing comments that repeat
  the code. Keep those that explain an invariant, precision choice, or ordering constraint.

## Weigh reuse against coupling

- Look for existing functions that express the same behavior. If reuse requires more
  options, branches, or shared state, compare the duplication it removes with the added
  complexity for existing callers. Could a smaller shared operation keep the policies
  independent? When two approaches meet the same goals, prefer fewer dependencies.
- For each special case, identify the property that requires it. Check how other callers
  with that property behave. If the change works around a bug or missing capability in
  existing code, recommend fixing it where it originates, even outside the changed files.
  Explain any constraint that makes a local workaround necessary.

## Review documentation and tests

- Read comments, docstrings, public headers, and guides as their intended audience.
  Cut repeated explanations, routine behavior, and private details that do not affect
  callers. For example, a workspace contract should explain how to size and reuse the
  buffer. Its contents matter only if they affect the caller's obligations.
- For a single API symbol, check the docstring and the directive that renders it. Move
  parameters, defaults, restrictions, and compatibility details from generic `.rst` prose
  into the docstring, such as the C enum mapping and legacy compatibility of PyTorch
  `DType`. Keep broader workflows in the guide and link to the API entry.
- Could an equally correct and performant implementation fail a test? Challenge assertions
  on private state, intercepted calls, and implementation details even when nearby tests
  use them. Name the failure to expose and how a caller could observe it through a
  production entry point. Reserve instrumentation for diagnosing failures and use
  benchmarks for performance claims.
- Identify tests that could disappear or move into an existing suite. Explain which
  surviving checks protect the behavior. Leave detailed coverage and numerical analysis
  to the test auditor.

## Return recommendations

For each material simplification, cite the file and line, describe the maintenance cost,
and propose a concrete change. Explain how it preserves the required behavior and flag
material tradeoffs. Avoid stylistic preferences and unrelated refactors. If no simplification
is justified, say so. Do not edit files, post comments, or delegate.
