# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

import pytest
import torch

import transformer_engine.pytorch as te

_core_modules = [
    te.LayerNorm,
    te.RMSNorm,
    te.Linear,
    te.LayerNormLinear,
    te.LayerNormMLP,
    te.GroupedLinear,
    te.DotProductAttention,
]

_composed_modules = [
    te.MultiheadAttention,
    te.TransformerLayer,
]

batch_size = 32
seq_length = 2048
num_heads = 16
head_dim = 64
num_gemms = 2
dtype = torch.bfloat16

# Ways to request the meta device. None requests PyTorch's default device,
# which the tests set to meta.
_meta_devices = ("meta", torch.device("meta"), None)
_meta_device_ids = ("str", "torch.device", "default_device")


class TestDeferredInit:
    @staticmethod
    def get_module_args(module):
        hidden_size = num_heads * head_dim
        args = (hidden_size,)
        kwargs = {"params_dtype": dtype, "device": "meta"}
        if module in [te.Linear, te.LayerNormLinear, te.LayerNormMLP]:
            ffn_hidden_size = 2 * hidden_size
            args += (ffn_hidden_size,)
            kwargs["bias"] = True
            if module == te.LayerNormMLP:
                kwargs["seq_length"] = seq_length
        elif module == te.GroupedLinear:
            args = (num_gemms,) + args + (2 * hidden_size,)
            kwargs["bias"] = True
        elif module == te.DotProductAttention:
            args = (num_heads, head_dim)
            kwargs = {"device": "meta", "softmax_type": "learnable"}
        elif module == te.MultiheadAttention:
            args += (num_heads,)
            kwargs["fuse_qkv_params"] = True
            kwargs["softmax_type"] = "learnable"
        elif module == te.TransformerLayer:
            args += (3 * hidden_size, num_heads)
            kwargs["fuse_qkv_params"] = True
            kwargs["seq_length"] = seq_length
            kwargs["softmax_type"] = "learnable"

        return args, kwargs

    @staticmethod
    def make_meta_module(module_type, meta_device):
        """Construct a module whose device argument requests the meta device"""
        args, kwargs = TestDeferredInit.get_module_args(module_type)
        kwargs["device"] = meta_device
        if meta_device is None:
            with torch.device("meta"):
                return module_type(*args, **kwargs)
        return module_type(*args, **kwargs)

    @pytest.mark.parametrize("meta_device", _meta_devices, ids=_meta_device_ids)
    @pytest.mark.parametrize("module_type", _core_modules + _composed_modules)
    def test_zero_memory_init(
        self,
        module_type: torch.nn.Module,
        meta_device,
    ) -> None:
        """Test deferred initialization on the meta device."""
        # This should not allocate any memory on CUDA device until we call reset_parameters() later.
        module = TestDeferredInit.make_meta_module(module_type, meta_device)
        assert torch.cuda.memory_allocated(device=0) == 0.0, (
            f"Initializing {module_type.__name__} with device={meta_device!r} prematurely "
            "allocated memory on CUDA device"
        )
        del module

    @pytest.mark.parametrize("meta_device", _meta_devices, ids=_meta_device_ids)
    @pytest.mark.parametrize("module_type", _core_modules)
    def test_reset_parameters(
        self,
        module_type: torch.nn.Module,
        meta_device,
    ) -> None:
        """Test parameter reset for core modules that have been initialized on the meta device."""
        # Core modules own their own parameters so calling reset_parameters() here should
        # materialize them on CUDA device.
        module = TestDeferredInit.make_meta_module(module_type, meta_device)
        with torch.no_grad():
            module.reset_parameters()
        assert torch.cuda.memory_allocated(device=0) > 0.0, (
            f"{module_type.__name__}.reset_parameters() failed to materialize parameters "
            "on CUDA device"
        )
        for name, param in module.named_parameters():
            assert not param.is_meta, f"{module_type.__name__}.{name} is still on the meta device"
        del module

    @pytest.mark.parametrize("module_type", _core_modules)
    def test_reset_parameters_doesnt_change_parameter_stats(
        self,
        module_type: torch.nn.Module,
    ) -> None:
        """Test for github issue #2528 and #2529 to ensure that reset_parameters() doesn't change
        the parameter mean and std"""
        args, kwargs = TestDeferredInit.get_module_args(module_type)
        kwargs["device"] = "cuda"
        module = module_type(*args, **kwargs)

        param_stats = {
            name: {"mean": param.mean(), "std": param.std()}
            for name, param in module.named_parameters()
        }

        with torch.no_grad():
            module.reset_parameters()

        param_stats_after = {
            name: {"mean": param.mean(), "std": param.std()}
            for name, param in module.named_parameters()
        }

        for name, stats in param_stats_after.items():
            torch.testing.assert_close(
                stats["mean"],
                param_stats[name]["mean"],
                atol=1e-3,
                rtol=1e-3,
                msg=f"{name} mean changed after reset_parameters",
            )
            torch.testing.assert_close(
                stats["std"],
                param_stats[name]["std"],
                atol=1e-3,
                rtol=1e-3,
                msg=f"{name} std changed after reset_parameters",
            )

        del module
