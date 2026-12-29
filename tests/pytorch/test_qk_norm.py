# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

import warnings

import pytest
import torch

from transformer_engine.pytorch import MultiheadAttention, TransformerLayer
from transformer_engine.pytorch.attention.rope import RotaryPositionEmbedding


@pytest.mark.parametrize("qk_norm_type", [None, "L2Normalization", "RMSNorm", "LayerNorm"])
@pytest.mark.parametrize("attention_type", ["self", "cross"])
@pytest.mark.parametrize("qk_norm_eps", [1e-6, 1e-5])
@pytest.mark.parametrize("params_dtype", [torch.float32, torch.bfloat16])
def test_qk_norm_functionality(qk_norm_type, attention_type, qk_norm_eps, params_dtype) -> None:
    """Test QK normalization functionality, module structure, and numerical behavior."""
    hidden_size = 256
    num_attention_heads = 8
    seq_len = 128

    # Create MultiheadAttention module
    mha = MultiheadAttention(
        hidden_size=hidden_size,
        num_attention_heads=num_attention_heads,
        attention_type=attention_type,
        qk_norm_type=qk_norm_type,
        qk_norm_eps=qk_norm_eps,
        bias=False,
        device="cuda",
        params_dtype=params_dtype,
    ).cuda()

    # Check module structure based on qk_norm_type parameter
    if qk_norm_type is not None:
        assert mha.q_norm is not None, "Should have q_norm module when qk_norm_type is not None"
        assert mha.k_norm is not None, "Should have k_norm module when qk_norm_type is not None"

        # Check that the modules are of the correct type
        if qk_norm_type == "L2Normalization":
            from transformer_engine.pytorch.ops.basic.l2normalization import L2Normalization

            assert isinstance(
                mha.q_norm, L2Normalization
            ), "q_norm should be an L2Normalization module"
            assert isinstance(
                mha.k_norm, L2Normalization
            ), "k_norm should be an L2Normalization module"
            # For L2 normalization, q_norm and k_norm should be the same instance (parameter-free)
            assert (
                mha.q_norm is mha.k_norm
            ), "q_norm and k_norm should be the same instance for L2 normalization"

        elif qk_norm_type == "RMSNorm":
            from transformer_engine.pytorch.module.rmsnorm import RMSNorm

            assert isinstance(mha.q_norm, RMSNorm), "q_norm should be an RMSNorm module"
            assert isinstance(mha.k_norm, RMSNorm), "k_norm should be an RMSNorm module"
            # For RMS normalization, q_norm and k_norm should be separate instances
            assert (
                mha.q_norm is not mha.k_norm
            ), "q_norm and k_norm should be separate instances for RMS normalization"

        elif qk_norm_type == "LayerNorm":
            from transformer_engine.pytorch.module.layernorm import LayerNorm

            assert isinstance(mha.q_norm, LayerNorm), "q_norm should be a LayerNorm module"
            assert isinstance(mha.k_norm, LayerNorm), "k_norm should be a LayerNorm module"
            # For LayerNorm, q_norm and k_norm should be separate instances
            assert (
                mha.q_norm is not mha.k_norm
            ), "q_norm and k_norm should be separate instances for LayerNorm"

        else:
            # For extensibility - just ensure they exist
            assert mha.q_norm is not None, f"q_norm should exist for qk_norm_type={qk_norm_type}"
            assert mha.k_norm is not None, f"k_norm should exist for qk_norm_type={qk_norm_type}"
    else:
        assert mha.q_norm is None, "Should not have q_norm module when qk_norm_type is None"
        assert mha.k_norm is None, "Should not have k_norm module when qk_norm_type is None"

    # Create input tensors
    batch_size = 2  # Use a fixed batch size for testing
    hidden_states = torch.randn(seq_len, batch_size, hidden_size, device="cuda", dtype=params_dtype)

    if attention_type == "cross":
        encoder_output = torch.randn(
            seq_len, batch_size, hidden_size, device="cuda", dtype=params_dtype
        )
    else:
        encoder_output = None

    # Test forward pass
    with torch.no_grad():
        if attention_type == "cross":
            output = mha(hidden_states, encoder_output=encoder_output)
        else:
            output = mha(hidden_states)

    # Check output shape and numerical properties
    assert output.shape == (
        seq_len,
        batch_size,
        hidden_size,
    ), f"Output shape mismatch: {output.shape}"
    assert not torch.isnan(output).any(), "Output contains NaN"
    assert not torch.isinf(output).any(), "Output contains Inf"

    # Test with RoPE (if self-attention)
    if attention_type == "self":
        head_dim = hidden_size // num_attention_heads
        rotary_dim = head_dim // 2
        rotary_pos_emb = torch.randn(seq_len, 1, 1, rotary_dim, device="cuda", dtype=params_dtype)

        with torch.no_grad():
            output_with_rope = mha(hidden_states, rotary_pos_emb=rotary_pos_emb)

        assert output_with_rope.shape == (
            seq_len,
            batch_size,
            hidden_size,
        ), "Output shape with RoPE mismatch"
        assert not torch.isnan(output_with_rope).any(), "RoPE output contains NaN"
        assert not torch.isinf(output_with_rope).any(), "RoPE output contains Inf"


@pytest.mark.parametrize("qk_norm_type", ["L2Normalization", "RMSNorm", "LayerNorm"])
def test_qk_norm_output_difference(qk_norm_type) -> None:
    """Test that QK normalization actually changes the output compared to no normalization."""
    hidden_size = 256
    num_attention_heads = 8
    seq_len = 128
    batch_size = 2

    # Reset to a known seed for reproducible initialization
    torch.manual_seed(42)
    torch.cuda.manual_seed(42)

    # Create model with QK normalization
    mha_with_norm = MultiheadAttention(
        hidden_size=hidden_size,
        num_attention_heads=num_attention_heads,
        qk_norm_type=qk_norm_type,
        bias=False,
        device="cuda",
    ).cuda()

    # Reset to same seed for identical initialization
    torch.manual_seed(42)
    torch.cuda.manual_seed(42)

    # Create identical model without QK normalization
    mha_no_norm = MultiheadAttention(
        hidden_size=hidden_size,
        num_attention_heads=num_attention_heads,
        qk_norm_type=None,
        bias=False,
        device="cuda",
    ).cuda()

    # Create input tensors
    hidden_states = torch.randn(
        seq_len, batch_size, hidden_size, device="cuda", dtype=torch.float32
    )

    # Compare outputs with identical weights but different QK norm settings
    with torch.no_grad():
        output_with_norm = mha_with_norm(hidden_states)
        output_no_norm = mha_no_norm(hidden_states)

    # Outputs should be different when QK normalization is enabled
    assert not torch.allclose(
        output_with_norm, output_no_norm, atol=1e-6
    ), f"QK normalization ({qk_norm_type}) should change the output, but outputs are identical"


@pytest.mark.parametrize("qk_norm_type", ["L2Normalization", "RMSNorm", "LayerNorm"])
def test_qk_norm_with_fused_qkv(qk_norm_type) -> None:
    """Test QK normalization works with fused QKV parameters."""
    hidden_size = 256
    num_attention_heads = 8
    seq_len = 64

    mha = MultiheadAttention(
        hidden_size=hidden_size,
        num_attention_heads=num_attention_heads,
        fuse_qkv_params=True,
        qk_norm_type=qk_norm_type,
        bias=False,
        device="cuda",
    ).cuda()

    # Create input and test forward pass
    batch_size = 2  # Use a fixed batch size for testing
    hidden_states = torch.randn(
        seq_len, batch_size, hidden_size, device="cuda", dtype=torch.float32
    )

    with torch.no_grad():
        output = mha(hidden_states)

    assert output.shape == (
        seq_len,
        batch_size,
        hidden_size,
    ), f"Output shape mismatch: {output.shape}"


@pytest.mark.parametrize("qk_norm_type", ["L2Normalization", "RMSNorm", "LayerNorm"])
def test_qk_norm_transformer_layer_output_difference(qk_norm_type) -> None:
    """Test that QK normalization actually changes TransformerLayer output compared to no normalization."""
    from transformer_engine.pytorch import TransformerLayer

    hidden_size = 256
    ffn_hidden_size = 1024
    num_attention_heads = 8
    seq_len = 128
    batch_size = 2

    # Reset to a known seed for reproducible initialization
    torch.manual_seed(42)
    torch.cuda.manual_seed(42)

    # Create TransformerLayer with QK normalization
    transformer_with_norm = TransformerLayer(
        hidden_size=hidden_size,
        ffn_hidden_size=ffn_hidden_size,
        num_attention_heads=num_attention_heads,
        qk_norm_type=qk_norm_type,
        bias=False,
        device="cuda",
    ).cuda()

    # Reset to same seed for identical initialization
    torch.manual_seed(42)
    torch.cuda.manual_seed(42)

    # Create identical TransformerLayer without QK normalization
    transformer_no_norm = TransformerLayer(
        hidden_size=hidden_size,
        ffn_hidden_size=ffn_hidden_size,
        num_attention_heads=num_attention_heads,
        qk_norm_type=None,
        bias=False,
        device="cuda",
    ).cuda()

    # Create input tensors
    hidden_states = torch.randn(
        seq_len, batch_size, hidden_size, device="cuda", dtype=torch.float32
    )

    # Compare outputs with identical weights but different QK norm settings
    with torch.no_grad():
        output_with_norm = transformer_with_norm(hidden_states)
        output_no_norm = transformer_no_norm(hidden_states)

    # Outputs should be different when QK normalization is enabled
    assert not torch.allclose(output_with_norm, output_no_norm, atol=1e-6), (
        f"QK normalization ({qk_norm_type}) should change the TransformerLayer output, but outputs"
        " are identical"
    )

    # Check that outputs have expected shapes and properties
    assert output_with_norm.shape == (
        seq_len,
        batch_size,
        hidden_size,
    ), f"Output shape mismatch: {output_with_norm.shape}"
    assert not torch.isnan(output_with_norm).any(), "Output with QK norm contains NaN"
    assert not torch.isinf(output_with_norm).any(), "Output with QK norm contains Inf"
    assert not torch.isnan(output_no_norm).any(), "Output without QK norm contains NaN"
    assert not torch.isinf(output_no_norm).any(), "Output without QK norm contains Inf"


@pytest.mark.parametrize("qk_norm_type", ["L2Normalization", "RMSNorm", "LayerNorm"])
def test_qk_norm_before_after_rope(qk_norm_type) -> None:
    """Test QK normalization before/after RoPE defaults, warnings, and forward pass."""
    hidden_size = 256
    num_attention_heads = 8
    seq_len = 64
    batch_size = 2

    # Default should be qk_norm_before_rope=True with no QK-norm warning
    with warnings.catch_warnings(record=True) as caught_default:
        warnings.simplefilter("always", UserWarning)
        mha_before = MultiheadAttention(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            qk_norm_type=qk_norm_type,
            bias=False,
            device="cuda",
        ).cuda()
        layer_default = TransformerLayer(
            hidden_size=hidden_size,
            ffn_hidden_size=hidden_size * 4,
            num_attention_heads=num_attention_heads,
            qk_norm_type=qk_norm_type,
            bias=False,
            device="cuda",
        ).cuda()
    assert not [w for w in caught_default if "qk_norm" in str(w.message)]
    assert mha_before.qk_norm_before_rope is True, "MultiheadAttention should default to True"
    assert (
        layer_default.self_attention.qk_norm_before_rope is True
    ), "TransformerLayer should default to True"

    # Explicit qk_norm_before_rope=False warns for RMSNorm/LayerNorm, not L2Normalization
    if qk_norm_type in ("RMSNorm", "LayerNorm"):
        with pytest.warns(UserWarning, match="qk_norm_before_rope=True"):
            mha_after = MultiheadAttention(
                hidden_size=hidden_size,
                num_attention_heads=num_attention_heads,
                qk_norm_type=qk_norm_type,
                qk_norm_before_rope=False,
                bias=False,
                device="cuda",
            ).cuda()
    else:
        with warnings.catch_warnings(record=True) as caught_l2:
            warnings.simplefilter("always", UserWarning)
            mha_after = MultiheadAttention(
                hidden_size=hidden_size,
                num_attention_heads=num_attention_heads,
                qk_norm_type=qk_norm_type,
                qk_norm_before_rope=False,
                bias=False,
                device="cuda",
            ).cuda()
        assert not [w for w in caught_l2 if "qk_norm" in str(w.message)]

    hidden_states = torch.randn(
        seq_len, batch_size, hidden_size, device="cuda", dtype=torch.float32
    )

    # Create RoPE embeddings
    head_dim = hidden_size // num_attention_heads
    rotary_dim = head_dim // 2
    rotary_pos_emb = torch.randn(seq_len, 1, 1, rotary_dim, device="cuda", dtype=torch.float32)

    with torch.no_grad():
        output_after_rope = mha_after(hidden_states, rotary_pos_emb=rotary_pos_emb)
        output_before_rope = mha_before(hidden_states, rotary_pos_emb=rotary_pos_emb)

        output_after_no_rope = mha_after(hidden_states)
        output_before_no_rope = mha_before(hidden_states)

    # Check output shapes and properties
    expected_shape = (seq_len, batch_size, hidden_size)
    for output in [
        output_after_rope,
        output_before_rope,
        output_after_no_rope,
        output_before_no_rope,
    ]:
        assert output.shape == expected_shape, f"Output shape mismatch: {output.shape}"
        assert not torch.isnan(output).any(), "Output contains NaN"
        assert not torch.isinf(output).any(), "Output contains Inf"

    assert output_after_rope.shape == output_before_rope.shape, "Outputs should have same shape"
    assert mha_after.qk_norm_before_rope is False, "mha_after should have qk_norm_before_rope=False"
    assert mha_before.qk_norm_before_rope is True, "mha_before should have qk_norm_before_rope=True"


@pytest.mark.parametrize("qk_norm_type", ["L2Normalization", "RMSNorm", "LayerNorm"])
@pytest.mark.parametrize("rotary_pos_interleaved", [False, True])
def test_qk_norm_rope_shift_invariance(qk_norm_type, rotary_pos_interleaved) -> None:
    """Verify pre-RoPE QK norm preserves RoPE relative-position shift invariance."""
    hidden_size = 128
    num_attention_heads = 4
    head_dim = hidden_size // num_attention_heads
    seq_len = 32
    batch_size = 2
    # TF32-aware tolerance: TE runs FP32 cuBLASLt GEMMs in TF32 (~1e-4 noise vs >=2e-2 leakage)
    tol = dict(rtol=1e-3, atol=1e-3)

    torch.manual_seed(42)
    torch.cuda.manual_seed(42)

    mha_before = (
        MultiheadAttention(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            attention_dropout=0.0,
            attn_mask_type="no_mask",
            rotary_pos_interleaved=rotary_pos_interleaved,
            qk_norm_type=qk_norm_type,
            bias=False,
            device="cuda",
            params_dtype=torch.float32,
        )
        .cuda()
        .eval()
    )
    assert mha_before.qk_norm_before_rope is True

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        mha_after = (
            MultiheadAttention(
                hidden_size=hidden_size,
                num_attention_heads=num_attention_heads,
                attention_dropout=0.0,
                attn_mask_type="no_mask",
                rotary_pos_interleaved=rotary_pos_interleaved,
                qk_norm_type=qk_norm_type,
                qk_norm_before_rope=False,
                bias=False,
                device="cuda",
                params_dtype=torch.float32,
            )
            .cuda()
            .eval()
        )
    mha_after.load_state_dict(mha_before.state_dict())

    hidden_states = torch.randn(
        seq_len, batch_size, hidden_size, device="cuda", dtype=torch.float32
    )
    rope = RotaryPositionEmbedding(head_dim, interleaved=rotary_pos_interleaved)
    emb_0 = rope(seq_len, offset=0)
    emb_shift = rope(seq_len, offset=17)

    # LayerNorm post-RoPE breaks shift invariance even at step-0 initialization (gamma=1, beta=0)
    if qk_norm_type == "LayerNorm":
        with torch.no_grad():
            init_before_0 = mha_before(hidden_states, rotary_pos_emb=emb_0)
            init_before_shift = mha_before(hidden_states, rotary_pos_emb=emb_shift)
            init_after_0 = mha_after(hidden_states, rotary_pos_emb=emb_0)
            init_after_shift = mha_after(hidden_states, rotary_pos_emb=emb_shift)
        torch.testing.assert_close(init_before_0, init_before_shift, **tol)
        assert not torch.allclose(init_after_0, init_after_shift, **tol)

    # Assign non-uniform norm weights/biases (RMSNorm post-RoPE leakage appears once gamma trains)
    with torch.no_grad():
        for norm in (mha_before.q_norm, mha_before.k_norm):
            if hasattr(norm, "weight"):
                norm.weight.copy_(1.0 + 0.5 * torch.randn_like(norm.weight))
            if hasattr(norm, "bias"):
                norm.bias.copy_(0.5 * torch.randn_like(norm.bias))
    mha_after.load_state_dict(mha_before.state_dict())

    with torch.no_grad():
        out_before_0 = mha_before(hidden_states, rotary_pos_emb=emb_0)
        out_before_shift = mha_before(hidden_states, rotary_pos_emb=emb_shift)
        out_after_0 = mha_after(hidden_states, rotary_pos_emb=emb_0)
        out_after_shift = mha_after(hidden_states, rotary_pos_emb=emb_shift)

    # Pre-RoPE (default) preserves shift invariance for all norm types
    torch.testing.assert_close(out_before_0, out_before_shift, **tol)

    if qk_norm_type == "L2Normalization":
        # Parameter-free L2Normalization commutes identically with orthogonal RoPE
        torch.testing.assert_close(out_after_0, out_after_shift, **tol)
        torch.testing.assert_close(out_after_0, out_before_0, **tol)
    else:
        # Post-RoPE RMSNorm and LayerNorm leak absolute position under RoPE shift
        assert not torch.allclose(out_after_0, out_after_shift, **tol)


def test_different_qk_norm_types_produce_different_outputs() -> None:
    """Test that different QK normalization types produce different outputs."""
    hidden_size = 256
    num_attention_heads = 8
    seq_len = 128
    batch_size = 2

    # Use same random seed to ensure identical weight initialization
    torch.manual_seed(42)
    torch.cuda.manual_seed(42)

    # Create model with L2 normalization
    mha_l2 = MultiheadAttention(
        hidden_size=hidden_size,
        num_attention_heads=num_attention_heads,
        qk_norm_type="L2Normalization",
        bias=False,
        device="cuda",
    ).cuda()

    # Reset to same seed for identical initialization
    torch.manual_seed(42)
    torch.cuda.manual_seed(42)

    # Create model with RMS normalization
    mha_rms = MultiheadAttention(
        hidden_size=hidden_size,
        num_attention_heads=num_attention_heads,
        qk_norm_type="RMSNorm",
        bias=False,
        device="cuda",
    ).cuda()

    # Create input tensors
    hidden_states = torch.randn(
        seq_len, batch_size, hidden_size, device="cuda", dtype=torch.float32
    )

    # Compare outputs with identical weights but different QK norm types
    with torch.no_grad():
        output_l2 = mha_l2(hidden_states)
        output_rms = mha_rms(hidden_states)

    # Outputs should be different when using different normalization types
    assert not torch.allclose(
        output_l2, output_rms, atol=1e-6
    ), "L2 and RMS normalization should produce different outputs, but outputs are identical"

    # Check that outputs have expected shapes and properties
    assert output_l2.shape == output_rms.shape, "L2 and RMS outputs should have same shape"
    assert not torch.isnan(output_l2).any(), "L2 output contains NaN"
    assert not torch.isinf(output_l2).any(), "L2 output contains Inf"
    assert not torch.isnan(output_rms).any(), "RMS output contains NaN"
    assert not torch.isinf(output_rms).any(), "RMS output contains Inf"
