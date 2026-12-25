# Performance review

Use the [repository guide](../../../AGENTS.md#performance-changes) and relevant
[development guidance](../../develop/SKILL.md). Work independently of review discussion
and other reviewers. Do not edit code, post comments, or delegate.

## What changes for a real caller?

Lead your specialist report with a short comparison of the work done on a warm call
in the base and candidate, including when the new feature is disabled. Identify the
backend and specialization. For compiled or cached paths, account for the key, guards
and host callbacks even when the same graph or kernel is reused.

- Count added and removed work per forward and backward call, including repetitions per
  tensor, expert, or layer. Separate setup, tracing, and warm-up from steady state.
  What can be done once, moved outside a loop, or skipped entirely?
- In eager PyTorch, follow CPU work through Python, ATen, and the bindings. Look for
  repeated queries, views, conversions, and device guards. For example, when `saved` is
  a list, `list(saved[:n])` creates two lists. One slice, `saved[:n]`, suffices.
  A binding that reads `tensor.attr("_rowwise_data")` for a `None` check and again for
  a cast can reuse the first lookup. Does the caller already handle autograd? Could
  internal code use the existing storage directly without constructing a tensor subclass?
- Inspect changed equality and hash implementations, including keys used indirectly
  by a framework. Report what is rebuilt or traversed per lookup and what can safely
  be reused. A launcher may serialize all kernel options on every hit. Compare calls
  with equivalent inputs represented differently. Which differences in identity,
  type or value actually require a different specialization?
- For compiled or captured paths, trace a second call through the changed helpers.
  Separate tracing, guards, graph execution and host callbacks. For each new validation
  or conversion, establish when it runs. A `torch.compile` guard can scan every
  quantizer field for a process group on every invocation. If frequency is unclear,
  specify where to count calls after warm-up before recommending a change.
- Compare launches, allocations, copies, and memory traffic. Does work scale with active
  data or allocated capacity? Could the producer or consumer avoid a separate cast,
  packing step, or requantization? Check for host waits on device values and dependencies
  that serialize communication and compute.

## What evidence would settle the question?

For optimizations, new kernel variants, nontrivial caches, performance claims, or credible
regression risks, check the benchmarks and request the smallest missing comparison.
Compare base and candidate on the target hardware with realistic shapes and distributions,
including uneven group sizes where relevant. Check existing workloads that share the
changed path. If a kernel adds a rowwise-only mode by branching around columnwise work,
also time the original dual-output case before and after the change. Verify numerical
agreement and actual dispatch. For example, reserving SMs for communication in one
grouped kernel cannot help workloads that dispatch to another.

Match the measurement to the concern. For CPU overhead, include a small input and measure
host dispatch separately from GPU work. Time the full eager call when graph replay hides
Python overhead. For fusion or overlap, compare the complete operation with the unfused
or sequential alternative, including preparation and communication. Check where a new
kernel wins or loses before recommending a dispatch rule.

Report the changed site, trigger, frequency, and practical remedy or specific measurement
needed. Use counts to describe added work and comparable timings to claim a slowdown.
Distinguish optional improvements from regressions that warrant blocking the change.
Skip speculative micro-optimizations and blanket requests for benchmarks.
