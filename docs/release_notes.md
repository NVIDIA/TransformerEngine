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

## Deprecated Features

There are no deprecated features in this release.
