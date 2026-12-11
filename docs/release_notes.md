# Transformer Engine vX.YZ Release Notes

## Key Features and Enhancements

-

## Fixed Issues

- PyTorch cuDNN attention backend selection now validates a separate backward graph when
  autograd requires gradients, including in evaluation mode.
- C headers now compile under C99.

## Breaking Changes in This Release

- C APIs have been significantly modified. Backward compatibility should not be assumed.
- The C fused-attention APIs declared in `transformer_engine/common/include/transformer_engine/fused_attn.h`,
  deprecated in v2.22, have been removed. This covers the execution and support-query entry points
  and their `_v2` variants, the configuration and parameter attribute accessors, and the C++
  parameter wrappers. Use `transformer_engine.pytorch.DotProductAttention` or
  `transformer_engine.jax.attention.fused_attn` instead.
- Grouped quantization/dequantization/requantization and grouped activations
  now expect a workspace.
- The C API for partial casts has been changed from recipe-specific functions
  to a single generic function.
- Remove the legacy split-accumulator option from GEMM APIs and
  enable accurate FP8 accumulation automatically on Hopper. Remove
  `use_split_accumulator` arguments, `transformer_engine.common.recipe.MMParams`,
  and the recipe fields `fp8_gemm_fprop`, `fp8_gemm_dgrad`, and `fp8_gemm_wgrad`
  from callers. Native consumers must rebuild against the updated C/C++ APIs.
  The JAX environment variable `NVTE_FP8_GEMM_HIGH_PRECISION_ACCUMULATION` is
  also removed; accurate accumulation is always used.
- Deprecated C APIs with a `_v2` variant have been updated to match the `_v2` variant and the `_v2`
  variants have been deprecated.

## Deprecated Features

- The `deterministic` option in the fused MoE aux loss no longer has
  an effect because it is always computed deterministically.
