# Transformer Engine vX.YZ Release Notes

## Key Features and Enhancements

-

## Fixed Issues

- PyTorch cuDNN attention backend selection now validates a separate backward graph when
  autograd requires gradients, including in evaluation mode.

## Breaking Changes in This Release

- The C fused-attention APIs declared in `transformer_engine/common/include/transformer_engine/fused_attn.h`,
  deprecated in v2.22, have been removed. This covers the execution and support-query entry points
  and their `_v2` variants, the configuration and parameter attribute accessors, and the C++
  parameter wrappers. Use `transformer_engine.pytorch.DotProductAttention` or
  `transformer_engine.jax.attention.fused_attn` instead.
- Remove the legacy split-accumulator option from GEMM APIs and
  enable accurate FP8 accumulation automatically on Hopper. Remove
  `use_split_accumulator` arguments, `transformer_engine.common.recipe.MMParams`,
  and the recipe fields `fp8_gemm_fprop`, `fp8_gemm_dgrad`, and `fp8_gemm_wgrad`
  from callers. Native consumers must rebuild against the updated C/C++ APIs.
  The JAX environment variable `NVTE_FP8_GEMM_HIGH_PRECISION_ACCUMULATION` is
  also removed; accurate accumulation is always used.

## Deprecated Features

There are no deprecated features in this release.
