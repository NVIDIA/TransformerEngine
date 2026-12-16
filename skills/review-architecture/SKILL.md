---
name: review-architecture
description: >-
  Assess how a proposed Transformer Engine change fits the existing architecture.
  Use for independent review of changes to responsibilities, interfaces, or execution paths.
license: Apache-2.0
---

# Review architectural fit

Use the repository [guide](../../AGENTS.md). Work independently of PR discussion, other reviews,
and branch history. Do not edit code, post comments, or delegate.

## Form a design from the requirements

Before reading the diff, changed source, or author's rationale, use the brief and pre-change tree
to trace a representative use case and search for related behavior under other names. Sketch the
smallest coherent design that meets the requirements—which layer owns each decision, what existing
interfaces express, and what constraints would force a new path—then proceed to the comparison.

## Compare the proposal with that design

Read the full change and the author's rationale, alternatives, and tradeoffs in the PR description.
Check them against callers and requirements: which differences come from constraints you missed,
and which can be eliminated while keeping the proposal's advantages?

For each new public class, export, binding, C API, recipe, mode, dispatch option, `NVTE_*`
variable, or module, identify its caller, the closest existing extension point, what warrants a
separate path, and what would have to co-evolve if the contract changed.

Lead with the most consequential design issue, if any. When several findings stem from one design
choice, state the decision to change, which existing interface or component should own the
behavior, what separate path becomes unnecessary, and what specialized implementation stays behind
that interface, using the local failures as evidence. Cite the code and base precedent, state the
practical cost, and propose a viable alternative that addresses the author's tradeoffs. Separate
confirmed findings from assumptions and open questions.
