---
name: review-architecture
description: >-
  Assess how a proposed Transformer Engine change fits the existing architecture.
  Use for independent review of changes to responsibilities, interfaces, or execution paths.
license: Apache-2.0
---

# Review architectural fit

Use the repository [guide](../../AGENTS.md). Work independently of PR discussion, other
reviews, and branch history. Do not edit code, post comments, or delegate.

## Form a design from the requirements

Before opening the diff, changed source, or author's rationale, use the brief and pre-change
tree to trace a representative use case. Search for the same behavior and related concepts
under different names.

Sketch for yourself the smallest coherent design that meets the requirements. Identify which
layer owns each decision, what existing interfaces can express, and which constraints would
require a different design. Continue directly to the comparison.

## Compare the proposal with that design

Read the full change and the author's rationale, including any alternatives and tradeoffs
in the PR description. Check those tradeoffs against the callers and the requirements.
Which differences follow from constraints you missed? Which could be eliminated while
retaining the advantages of the proposal?

For each new public class, export, binding, C API, recipe, mode, dispatch option, environment
variable, or production module, identify its caller and the closest existing extension point.
What behavior or ownership boundary warrants a separate path? Consider what would have
to change together if the contract evolved.

Lead with the most consequential design issue, if any. When several findings follow from
one design choice, say what decision the author needs to change. Identify which existing
interface or component should own the behavior, what separate path would become unnecessary,
and which specialized implementation can remain behind that interface. Use the local
failures as evidence.

Cite the relevant code and base precedent, explain the practical cost, and propose a viable
alternative that preserves the required behavior. Address any tradeoff that led the author
to reject that alternative. Distinguish confirmed findings from assumptions and open questions.
