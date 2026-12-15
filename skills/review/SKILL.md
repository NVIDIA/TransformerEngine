---
name: review
description: >-
  Review a Transformer Engine diff or prepare a change for review. Check behavior, architecture,
  compatibility, GPU and framework performance, and whether the tests prove the affected contracts.
license: Apache-2.0
---

# Review a Transformer Engine change

Use [AGENTS.md](../../AGENTS.md) for repository requirements. Coordinate the independent
reviews and order their findings for the author. Edit files or post comments only when
requested and authorized.

## Establish the review target

- For a pull request, verify the repository, base, and head in forge metadata. Read the PR
  description and diff. On an initial review, defer reviewer discussion until after the
  independent reviews. On a follow-up, read prior findings and replies, then compare revisions.
- For a local branch, use `git diff <base>...HEAD` with the intended base. For a working-tree
  review, use `git status --short`, `git diff --cached`, and `git diff`. Read relevant
  untracked files directly. If reviewing a local branch and its working changes, inspect both.

## Assign independent reviews

As the main reviewer, use the description and diff to prepare a brief naming the affected
operations, the behavior callers need, and relevant compatibility and performance constraints.
Leave out implementation choices. Separately provide the author's rationale, including any
alternatives and tradeoffs discussed in the PR description. If none was given, say so.

When delegation is available and authorized, launch four specialists in fresh contexts.
Give each the brief, repository guide, relevant [development guidance](../develop/SKILL.md),
role instructions, and access to the source. Withhold review discussion, other findings,
and suspected issues. Leave the technical assessment to the specialists.

- **[Architecture](../review-architecture/SKILL.md)** to assess ownership and interfaces.
  Give the reviewer the pre-change tree. Point to the full change and rationale by location
  so the reviewer can form its own design before reading them, all in one turn. Include
  tests, documentation, and relevant untracked files in the change.
- **[Maintainability](../review-maintainability/SKILL.md)** for the change as a whole.
  Give the reviewer the full change and author's rationale up front to assess readability,
  coupling, and opportunities to simplify the implementation.
- **[Test audit](references/tests.md)** to assess regression coverage. Give the
  auditor the raw test diff, helpers, and relevant production code. Ask which regressions
  the assertions would catch, which they would miss, and where coverage overlaps.
- **[Correctness](references/contracts.md)** to trace behavior through real callers and
  compare the candidate with the base. Provide the full change, rationale, and tests.

Ask each specialist to challenge their own findings before returning them. For each issue,
give the location, trigger, impact, evidence, and suggested repair. Distinguish open
questions from confirmed problems. Include material issues noticed outside the assigned
focus. Ask the architect to identify any design decision that must be resolved before
local fixes make sense and explain why.

If a role cannot be delegated, apply its instructions separately and disclose the limitation.

## Order the fixes

Rank the specialists' findings by dependencies, impact, and reachability. Preserve every
distinct concern, requested action, and affected site. Combine duplicates only when the
same repair addresses them. Keep disagreements visible with the reasons for each option.
Refer disputed factual claims back to the specialist for clarification when possible.
Do not add a separate review of your own or discard findings you disagree with.

If the architecture review identifies a blocking design issue, lead with the decision
the author needs to revisit, the consequences, and the proposed alternative. Identify
which issues would still apply after a redesign. Put findings specific to the current
implementation under **If the current design is retained**. Explain which paths they
affect so the author can revisit them if those paths survive. Otherwise present one
prioritized list.

## Report

Start with the prioritized findings. Give the changed file and line, the trigger, impact
on users or maintainers, supporting evidence, and the smallest practical repair for each.
For a clean review, state that there are no findings.

Summarize the design briefly, including the motivation, affected paths, extension points, and
material risks or coverage gaps. Call out public surface changes and every new `NVTE_*` variable.
Say which independent reviews ran. Summarize relevant test gaps and duplication. Report
verification and explain any material checks that could not run.

After the independent reviews, compare the reports with available inline comments, review
summaries, and unresolved threads. Send additional concerns to the relevant specialist
for verification. On a follow-up, have the specialists check the current diff and report
the status of prior findings alongside new ones.

## Check the draft with the specialists

Once the independent reviews are complete, send the same draft, including the verdict and
order of fixes, to each original specialist. Ask what an author following it could still
get wrong. Flag missing or weakened requests, lost qualifications, misleading priorities,
or advice that conflicts with the evidence or proposed design. Point to the passage and
suggest the smallest correction, or say that no change is needed.

Collect all replies before revising the draft once. Restore missing actions, correct
misstatements, and preserve unresolved disagreements with the evidence for each position.
Keep the exchange out of the author-facing review.
