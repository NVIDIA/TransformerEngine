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
`AGENTS.md` remains the authority for architecture, build, test, and contribution rules.

## Rules

- Search by behavior (verbs, shapes, dtypes), not just the name you would pick. Follow the closest
  existing operation, module, binding, kernel, or test; if adding something new, state in the PR
  why nothing existing fit.
- Reuse an existing function when the behavior fits. Before extending it, weigh the avoided
  duplication against new branches, options, and caller complexity. Keep new helpers next to their
  siblings (e.g., `common/common.h` or `common/util/` in C++).
- Decide dtype, recipe, and architecture behavior in one place (type-switch macro, capability
  function, or registry), not at every call site. Derive shape-specific behavior from inputs.
- Base each special case on the property requiring different behavior, check whether other recipes
  or implementations share it, and fix limitations in the owning implementation where practical.
- Use supported dependency interfaces; avoid private attributes, internal package layouts, or
  undocumented behavior. If unavoidable, isolate the dependency and document compatibility
  assumptions.
- Avoid configuration options for decisions TE can infer reliably. Honor explicit user settings and
  report incompatible configurations clearly. Extend the existing argument or configuration that
  already owns the behavior, and prefer explicit arguments or component-owned state for internal
  coordination.
- Reserve new `NVTE_*` variables for process-wide controls (expert tuning, diagnostics, temporary
  compatibility overrides); keep per-op or per-model choices in the owning API, recipe, or config.
  Justify process-wide scope in the PR description, and document its default, read timing, and
  interaction with explicit options in `docs/envvars.rst`.
- Validate inputs at the boundary: `NVTE_CHECK(cond, "message ", value, ".")` in C++; `ValueError`,
  `TypeError`, or `RuntimeError` naming the offending value in Python. Reject inputs outside the
  public contract. When a fast path is unavailable for supported input, use and verify the
  established backend or eager fallback, and note any new fallback path and its trigger in the PR
  description.
- Keep functions focused, with no unused options or commented-out code. Prefer deleting code to
  adding it.
- In guides, docstrings, and C API comments, state what callers can rely on, must do, and how to
  interpret results; omit implementation details, routine framework behavior, and edit history
  unless they affect callers.
- Put symbol-specific API details (parameters, defaults, return values, constraints, compatibility
  notes) in the symbol's docstring for the generated API reference. Use `.rst` prose for cross-API
  concepts and workflows, linking to the relevant entries.

## References

Read only what the task touches:

- `transformer_engine/pytorch/` or its bindings: [references/pytorch.md](references/pytorch.md)
  (CPU overhead, host syncs, copies, fusible operations, quantizers).
- `transformer_engine/jax/` or its bindings: [references/jax.md](references/jax.md) (primitives,
  FFI handlers, `custom_vjp`, sharding, quantization).
- Adding or changing tests: check [existing coverage](references/tests.md) across layers and
  identify the failure a new case catches.
- Reviewing changes: [Review a Transformer Engine change](../review/SKILL.md).
