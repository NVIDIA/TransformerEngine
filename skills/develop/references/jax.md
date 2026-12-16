# JAX conventions

JAX code is traced and compiled: avoid retracing, host synchronization, and layout changes XLA
cannot fuse.

- **Primitive**: a `BasePrimitive` subclass in `jax/cpp_extensions/` implementing `abstract`,
  `lowering` (via `ffi.ffi_lowering`), `impl`, `batcher`, `partition`, and `shardy_sharding_rule`,
  registered with `register_primitive`. Never omit batching or sharding rules; reuse
  `get_padded_spec` and `check_valid_batch_dims`. Partition with `custom_partitioning` and Shardy
  (`shardy_sharding_rule`) unless the code owner specifies otherwise (`shard_map` is accepted but
  less preferred). Follow the closest primitive, such as `softmax.py`.
- **FFI handler** in `jax/csrc/extensions/`: `XLA_FFI_DEFINE_HANDLER_SYMBOL` with `FFI::Bind()`,
  `FFI_CudaGraph_Traits` when CUDA graph capturable, registered in `pybind.cpp`, ending with
  `ffi_with_cuda_error_check()`. Put one-time setup in an initialize handler. XLA owns all buffers:
  request scratch space as a workspace output instead of allocating, and alias outputs to inputs
  where possible via `operand_output_aliases` in `ffi.ffi_lowering` (as amax buffers do).
- **Keep host reads of device array values out of traced code.** `.item()`, `.tolist()`,
  `np.asarray`, and Python branching on array values sync in eager mode and fail under `jit`. For
  an intentional host-only transfer, document why it is needed and verify it stays outside traced
  paths. Check implicit transfers with `jax.transfer_guard("disallow")`, and pass static config as
  hashable primitive attributes.
- **No needless transposes, reshapes, casts, or copies** around a custom call.
- **API**: expose functions via `jax.custom_vjp` with static config in `nondiff_argnums`, as
  `dense.py` does (non-array values only; pass arrays as inputs with `None` cotangents). Flax
  modules call these functions rather than reimplementing them. Keep functions pure: no in-place
  mutation or new global state.
- **Sharding and quantization**: use `jax/sharding.py` (`MeshResource`,
  `with_sharding_constraint_by_logical_axes`) in public APIs instead of raw mesh/`PartitionSpec`
  handling (except in primitive `partition` rules). Quantize via `jax/quantize/` (`Quantizer`,
  `ScaledTensor`, `ScalingMode`) and dispatch on scaling mode, not tensor types.
