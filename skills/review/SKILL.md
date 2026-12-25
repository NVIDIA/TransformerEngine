---
name: review
description: >-
  Review a Transformer Engine diff or prepare a change for review. Check behavior, architecture,
  compatibility, GPU and framework performance, and whether the tests prove the affected contracts.
license: Apache-2.0
---

# Review a Transformer Engine change

Use [AGENTS.md](../../AGENTS.md) for repository requirements. Coordinate the independent reviews
and order their findings for the author. Edit files or post comments only when requested and
authorized.

## Establish the review target

- **Pull request**: verify repository, base, and head in forge metadata, and read the PR
  description and diff. On an initial review, defer reading reviewer discussion until after the
  independent reviews; on a follow-up, read prior findings and replies first and compare revisions.
- **Local changes**: use `git diff <base>...HEAD` for a branch, and `git status --short`,
  `git diff --cached`, `git diff`, plus relevant untracked files for a working tree (inspect both
  when both are present).

## Assign independent reviews

Prepare a brief from the description and diff naming the affected operations, required caller
behavior, and compatibility or performance constraints, omitting implementation choices. Separately
attach the author's rationale, alternatives, and tradeoffs from the PR description (or note if
none was given).

When delegation is available and authorized, launch five specialists in fresh contexts with the
brief, [AGENTS.md](../../AGENTS.md), relevant [develop](../develop/SKILL.md) guidance, role
instructions, and source access—withholding review discussion, other findings, and suspected issues:

- **[Architecture](../review-architecture/SKILL.md)**: pass the pre-change tree and point to the
  full change (including tests, docs, and untracked files) and rationale by location so it sketches
  its own design before reading them in one turn. Ask it to flag any design decision that must be
  resolved before local fixes make sense.
- **[Maintainability](../review-maintainability/SKILL.md)**: pass the full change and rationale up
  front to assess readability, coupling, and simplification opportunities.
- **[Test audit](references/tests.md)** to assess regression coverage. Give the auditor
  the production change and pre-change tests. Point to proposed tests, helpers and launcher
  changes separately so the auditor can design coverage before reading them.
- **[Correctness](references/contracts.md)**: pass the full change, rationale, and tests to trace
  behavior through real callers and compare with the base.
- **[Performance](references/performance.md)** to assess CPU overhead, GPU work and
  communication on new and existing paths. Provide the base, full change, rationale and
  any benchmark results and setup supplied by the author.

Have each specialist self-refute findings before returning them, reporting location, trigger,
impact, evidence, and suggested repair, separating open questions from confirmed issues, and
leading with actions in their assigned area before material findings outside it. If a role
cannot be delegated, apply its instructions separately and note the limitation.

## Order the fixes

Rank specialist findings by dependency, impact, and reachability without adding a separate review
or dropping findings you disagree with. Preserve every distinct concern, requested action, and
site. Combine duplicates only when one repair fixes them. When shortening a report, keep the
specific check that would settle each question, such as which calls to count or which test
can replace another. Keep disagreements visible with each side's reasons, and clarify
disputed facts with the specialist when possible.

If architecture identifies a blocking design issue, lead with the decision to revisit, its
consequences, and the proposed alternative. Note which issues still apply after a redesign, and
place implementation-specific findings under **If the current design is retained** with the paths
they affect. Otherwise present a single prioritized list.

## Report

Lead with the prioritized findings (`file:line`, trigger, user/maintainer impact, evidence, and
smallest practical repair), or state that there are no findings.

Briefly summarize the design (motivation, affected paths, extension points, material risks or
coverage gaps), public surface changes, new `NVTE_*` variables, which independent reviews ran, test
gaps or duplication, and verification status (including checks that could not run).

After the independent reviews, compare against existing inline comments, review summaries, and
unresolved threads, routing additional concerns to the relevant specialist for verification. On a
follow-up, have specialists check the current diff and report prior finding status alongside new
ones.

## Check the draft with the specialists

Send the complete draft (verdict and ordered fixes) to each original specialist to flag anything an
author following it could get wrong: missing or weakened requests, lost qualifications, misleading
priorities, or advice conflicting with evidence or the proposed design. Ask for the smallest
correction by passage, or "no change needed".

Collect all replies before revising the draft once—restoring dropped actions, fixing misstatements,
and preserving unresolved disagreements with their evidence. Keep this exchange out of the
author-facing review.
