# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Tests for the bounded default causal mask cache."""

import pytest
import torch

from transformer_engine.pytorch.attention.dot_product_attention import softmax


@pytest.fixture(autouse=True)
def _cpu_mask_cache(monkeypatch):
    monkeypatch.setattr(softmax, "te_device_type", lambda: "cpu")
    softmax._default_causal_mask.clear()
    softmax._default_causal_mask_cache_bytes = 0
    yield
    softmax._default_causal_mask.clear()
    softmax._default_causal_mask_cache_bytes = 0


def test_default_causal_mask_cache_evicts_least_recently_used(monkeypatch):
    monkeypatch.setattr(softmax, "_DEFAULT_CAUSAL_MASK_CACHE_MAX_ENTRIES", 2)
    first = softmax._get_default_causal_mask("causal", 4, 4)
    second = softmax._get_default_causal_mask("causal", 5, 5)
    assert softmax._get_default_causal_mask("causal", 4, 4) is first
    softmax._get_default_causal_mask("causal", 6, 6)
    assert list(softmax._default_causal_mask) == [("causal", 4, 4), ("causal", 6, 6)]
    assert second.shape == (5, 5)


def test_default_causal_mask_cache_respects_byte_limit(monkeypatch):
    monkeypatch.setattr(softmax, "_DEFAULT_CAUSAL_MASK_CACHE_MAX_BYTES", 32)
    softmax._get_default_causal_mask("causal", 4, 4)
    softmax._get_default_causal_mask("causal", 5, 5)
    assert softmax._default_causal_mask_cache_bytes <= 32
    assert list(softmax._default_causal_mask) == [("causal", 5, 5)]


def test_default_causal_mask_larger_than_byte_limit_is_not_cached(monkeypatch):
    monkeypatch.setattr(softmax, "_DEFAULT_CAUSAL_MASK_CACHE_MAX_BYTES", 15)
    mask = softmax._get_default_causal_mask("causal", 4, 4)
    assert torch.equal(mask, torch.triu(torch.ones(4, 4, dtype=torch.bool), diagonal=1))
    assert not softmax._default_causal_mask
    assert softmax._default_causal_mask_cache_bytes == 0
