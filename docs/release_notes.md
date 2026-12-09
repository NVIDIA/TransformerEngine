# Transformer Engine vX.YZ Release Notes

## Key Features and Enhancements

## Fixed Issues

- PyTorch cuDNN attention backend selection now validates a separate backward graph when
  autograd requires gradients, including in evaluation mode.
- C headers now compile under C99.

## Breaking Changes in This Release

- C APIs have been significantly modified. Backward compatibility should not be assumed.
- Deprecated C APIs with a `_v2` variant have been updated to match the `_v2` variant and the `_v2`
  variants have been deprecated.
- The C fused-attention APIs declared in `transformer_engine/common/include/transformer_engine/fused_attn.h`,
  deprecated in v2.22, have been removed. This covers the execution and support-query entry points
  and their `_v2` variants, the configuration and parameter attribute accessors, and the C++
  parameter wrappers. Use `transformer_engine.pytorch.DotProductAttention` or
  `transformer_engine.jax.attention.fused_attn` instead.
- Grouped quantization/dequantization/requantization and grouped activations
  now expect a workspace.
- The C API for partial casts has been changed from recipe-specific functions
  to a single generic function.

## Deprecated Features

- The `deterministic` option in the fused MoE aux loss no longer has
  an effect because it is always computed deterministically.
