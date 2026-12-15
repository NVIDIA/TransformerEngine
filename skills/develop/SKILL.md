---
name: develop
description: >-
  Write or change Transformer Engine code (common C++/CUDA, PyTorch, JAX) so it reuses existing
  infrastructure, sits in the layer that owns it, and reads like the surrounding code. Use before
  adding an operation, module, binding, kernel, primitive, option, or test.
license: Apache-2.0
---

# Develop Transformer Engine code

Find what already exists before writing code, and let the nearest sibling set the structure.
`AGENTS.md` stays the authority for architecture, build, test, and contribution rules.

## Rules

- Search by behavior (verbs, shapes, dtypes), not only by the name you would give the code. Follow
  the closest existing operation, module, binding, kernel, or test. If something new is added, say
  in the PR why nothing existing fit.
- Reuse an existing function when the behavior fits. Before extending it, weigh the
  duplication avoided against the new branches, options, and dependencies its callers
  would have to understand. Keep a new helper next to its siblings, such as those in
  `common/common.h` or `common/util/` for C++.
- Decide dtype, recipe, and architecture behavior in one place (type-switch macro, capability
  function, or registry), not at every call site. Derive shape-specific behavior from the inputs.
- Base each special case on the property that requires different behavior. Check whether other
  recipes or implementations share that property. Fix limitations in the owning implementation
  where practical.
- Use supported dependency interfaces. Avoid relying on private attributes, internal package
  layouts, or undocumented behavior. If such a dependency is unavoidable, isolate it and
  document the compatibility assumptions.
- Avoid introducing configuration options for decisions TE can reliably make automatically.
  When users explicitly configure a behavior, respect their choice and report incompatible
  configurations clearly.
- Extend the existing argument or configuration when it already owns the behavior. Prefer
  explicit arguments or component-owned state for internal coordination.
- Reserve new `NVTE_*` variables for controls that need process-wide scope, such as expert
  performance tuning, diagnostics, or temporary compatibility overrides. Put per-operation or
  per-model choices in the owning API, recipe, or configuration. In the PR description,
  explain why the control needs process-wide scope. In `docs/envvars.rst`, document its default,
  when it is read, and how it interacts with explicit options.
- Validate inputs at the boundary: `NVTE_CHECK(cond, "message ", value, ".")` in C++;
  `ValueError`, `TypeError`, or `RuntimeError` naming the offending value in Python. Reject
  input outside the public contract. Use the established backend or eager fallback for
  supported input when a fast path is unavailable, and verify the fallback behavior.
  In the PR description, note any fallback path introduced by the change and when it runs.
- Keep functions focused, with no unused options or commented-out code. Prefer deleting code to
  adding it.
- In guides, docstrings, and C API comments, explain what callers can rely on, what they need
  to do, and how to interpret results. Omit implementation details, routine framework behavior,
  and edit history unless they affect how callers use the API.
- Put API details that belong to a specific function, class, or enum in its docstring. This
  includes parameters, defaults, return values, constraints, and symbol-specific compatibility
  notes. Let the generated API reference render those details. Use `.rst` prose for concepts
  and workflows that span APIs, and link to the relevant entries for details.

## References

Read only what the task touches.

- `transformer_engine/pytorch/` or its bindings: [references/pytorch.md](references/pytorch.md)
  (CPU overhead, host syncs, copies, fusible operations, quantizers).
- `transformer_engine/jax/` or its bindings: [references/jax.md](references/jax.md) (primitives,
  FFI handlers, `custom_vjp`, sharding, quantization).
- When deciding whether to add or change tests, check [existing coverage](references/tests.md)
  across layers and identify the failure a new case would catch.
- For review: [Review a Transformer Engine change](../review/SKILL.md).
