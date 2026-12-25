# PyTorch conventions

The steady-state path is usually bound by CPU launch overhead: every avoidable Python statement,
ATen call, allocation, and copy costs time.

- **Avoid host-device sync on the hot path.** `.item()`, `.tolist()`, `.cpu()`, `.numpy()`, `int()`
  or `bool()` on a device tensor, `torch.cuda.synchronize()`, boolean-mask indexing, `nonzero`, and
  Python branching on device values make the host wait for device data. Keep values like split
  sizes on device, or accept host integers from the caller. If a sync is necessary, document why,
  measure its hot-path impact, and verify supported CUDA graph capture still works.
- **Verify syncs, transfer carefully**: check with `torch.cuda.set_sync_debug_mode("error")` (a
  prototype that can miss some syncs). Use preallocated, reused pinned buffers with
  `non_blocking=True` (per-call pinning blocks), and do not read the destination before an event or
  sync.
- **No needless copies**: `.clone()` and `.to(copy=True)` always copy; `.contiguous()` and `.to()`
  no-op when unchanged but still cost a call. Prefer views, call them only when layout or dtype can
  differ, never copy "to be safe", and reject unsupported layouts when copying would be silent or
  costly.
- **Allocate less**: write into caller-provided buffers (`out=`). Prefer `torch.empty`; use `zeros`
  only when contents must start at zero.
- **Do per-configuration work once**: compute and cache metadata at construction or first use (as
  the fuser caches fused op lists and `functools.lru_cache` backs device queries). Return early
  when a step does not apply.
- **Fewer calls**: replace tensor loops or chains of small ATen ops with one C++ binding or fused
  kernel (using multi-tensor bindings for lists). Keep `torch.autograd.Function` arg lists short by
  grouping non-tensor args into a tuple (as `module/fp8_padding.py` does). Use quantized storage
  classes in internal hot paths when tensor-subclass behavior is unneeded.
- **Benchmark and preserve graph/compile support**: for steady-state changes, measure host launch
  overhead alongside kernel time using a small input in `benchmarks/`. Preserve CUDA graph capture
  and replay (stable pointers and shapes, no capture syncs) and `torch.compile` (no graph breaks in
  supported configs; preserve the established fallback and diagnostic under `fullgraph=True` for
  eager-only configs).
- **`torch.compile` integration**: pick the lightest fitting route, keep eager on the direct path
  (`torch.compiler.is_compiling()`), and provide fake metadata matching real outputs without
  aliasing inputs:
  - **Reuse existing registered ops** when an external library already registers `torch.library`
    custom ops (e.g., cuDNN Frontend linear attention in
    `pytorch/attention/linear_attention/base.py` or FlashAttention): do not re-wrap; resolve the
    callable in `__init__` and keep surrounding Python traceable.
  - **Direct `torch.library.custom_op`** for C++/CUDA bindings with only plain `torch.Tensor` and
    primitive args (as in `pytorch/attention/dot_product_attention/softmax.py` and
    `pytorch/permutation.py`): register the op (`mutates_args=()` when functional), `register_fake`
    metadata, and `register_autograd` with `setup_context` (wrapping native backward kernels in a
    second custom op).
  - **TE dynamo adapter** (`pytorch/dynamo/`: `register_custom_op`,
    `register_custom_op_with_autograd`, as in `pytorch/module/linear.py`) when inputs/outputs
    include `TensorOrQuantized`, `Quantizer` (value-opaque via `register_value_opaque_quantizer`),
    or `ProcessGroup`: define typed `@dataclass` fwd/bwd arg containers, caller-provided
    `fake_impl` / `fwd_fake_impl` + `bwd_fake_impl` using `TensorSpec` (`pytorch/dynamo/fake.py`)
    matching all `None` slots and `ctx_attrs`, and `setup_context` / `setup_saved_tensors`; fall
    back cleanly when registration returns `None`.
  - **Fusible / `Sequential` ops** (`BasicOperation` / `FusedOperation`, as in
    `pytorch/ops/basic/basic_linear.py` and `pytorch/ops/basic/activation.py`): set `fwd_args_type`
    and `bwd_args_type` dataclasses (auto-registered in `FusibleOperation.__init_subclass__`),
    implement `pack_*_args`, `*_compute` (avoiding input mutation when `in_custom_op=True`),
    `*_compute_fake` with `TensorSpec`, `forward_setup_context`, and `compile_unsupported_reason`.
- **Compose**: implement new behavior as a neighbor-independent `BasicOperation` in
  `pytorch/ops/basic/` and performance fusions as a `FusedOperation` in `pytorch/ops/fused/`: use
  `register_forward_fusion` or `register_backward_fusion` when the pass is interchangeable with its
  unfused counterpart, or `register_forward_backward_fusion` when forward and backward must
  cooperate (e.g., saving state only the matching backward consumes, as in `grouped_mlp.py`). Share
  module helpers via `pytorch/module/_common.py`, `pytorch/utils.py`, and `pytorch/ops/_common.py`.
- **Quantizers**: dispatch through the `Quantizer` / `QuantizedTensorStorage` interface and recipes
  rather than `isinstance` chains, overriding base-class methods (like
  `supports_only_rowwise_all_gather`) for per-type decisions.
