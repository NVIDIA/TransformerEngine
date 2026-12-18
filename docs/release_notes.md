# Transformer Engine vX.YZ Release Notes

## Key Features and Enhancements

- 

## Fixed Issues

- 

## Breaking Changes in This Release

There are no breaking changes in this release.

## Deprecated Features

- The C fused-attention APIs declared in `transformer_engine/common/include/transformer_engine/fused_attn.h`
  are deprecated and will be removed in the next major release. This covers the execution and
  support-query entry points and their `_v2` variants, the configuration and parameter attribute
  accessors, and the C++ parameter wrappers. Use `transformer_engine.pytorch.DotProductAttention`
  or `transformer_engine.jax.attention.fused_attn` instead.
