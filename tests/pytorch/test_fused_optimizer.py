# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

import copy
from contextlib import nullcontext
import socket

import pytest
import torch
from torch import nn
import transformer_engine.pytorch as te
from transformer_engine.common.recipe import (
    DelayedScaling,
    Float8BlockScaling,
    Float8CurrentScaling,
    MXFP8BlockScaling,
)
from transformer_engine.pytorch import MultiheadAttention, quantized_model_init, is_bf16_available
from transformer_engine.pytorch import QuantizedTensor
from transformer_engine.pytorch.optimizers.fused_adam import (
    _MAX_TENSORS_PER_MULTI_TENSOR_ADAM_CALL,
)
from transformer_engine.pytorch.utils import gpu_autocast_ctx

# Check if FP8 is supported
fp8_available, reason_for_no_fp8 = te.is_fp8_available(return_reason=True)
mxfp8_available, reason_for_no_mxfp8 = te.is_mxfp8_available(return_reason=True)
fp8_block_scaling_available, reason_for_no_fp8_block_scaling = te.is_fp8_block_scaling_available(
    return_reason=True
)


class TestFusedOptimizer:

    def setup_method(self, *, iters: int = 7) -> None:
        self.iters = iters
        torch.manual_seed(9876)

    def gen_param_optim(self, tensors, options, tst_options=None):

        # Adding this to make backward compatible with existing tests. Just in
        # case "tst_options" are not provided, it gets a copy of options
        # which contains the parameters for the reference optimizer
        if tst_options == None:
            tst_options = options

        ref_param = []
        tst_param = []
        for tensor in tensors:
            ref_param.append(torch.nn.Parameter(tensor.clone()))
            tst_param.append(torch.nn.Parameter(tensor.clone()))

        ref_optim = self.ref_optim(ref_param, **options)
        tst_optim = self.fused_optim(tst_param, **tst_options)

        return (ref_param, tst_param, ref_optim, tst_optim)

    def gen_grad(self, ref_param, tst_param):
        for p_ref, p_tst in zip(ref_param, tst_param):
            p_ref.grad = torch.rand_like(p_ref)
            p_tst.grad = p_ref.grad

    def gen_mixed_grad(self, ref_param, tst_param, scale=1.0):
        half_grads = []
        for p_ref, p_tst in zip(ref_param, tst_param):
            half_grads.append(torch.rand_like(p_ref).half())
            p_ref.grad = half_grads[-1].float() / scale
        return half_grads

    def gen_single_type_test(
        self, param_type=torch.float, device="cuda", *, skip_assert: bool = False
    ):
        nelem = 278011

        # Some ref and test optimizers may require different set of options.
        # This is a quick workaround to add that functionality while making
        # minimum changes in existing code.
        # If there is no "tst_options" field provided, safe to initialize
        # the test optimizer with the parameters of reference optimizer.
        if not hasattr(self, "tst_options"):
            self.tst_options = self.options

        tensor = torch.rand(nelem, dtype=param_type, device=device)

        ref_param, tst_param, ref_optim, tst_optim = self.gen_param_optim(
            [tensor], self.options, self.tst_options
        )

        for i in range(self.iters):
            self.gen_grad(ref_param, tst_param)
            ref_optim.step()
            tst_optim.step()
            if skip_assert:
                return
            torch.testing.assert_close(ref_param, tst_param)


class TestFusedAdam(TestFusedOptimizer):

    def setup_method(self) -> None:
        super().setup_method()
        self.options = {
            "lr": 5e-4,
            "betas": (0.9, 0.999),
            "eps": 1e-08,
            "weight_decay": 0,
            "amsgrad": False,
        }
        self.ref_optim = torch.optim.Adam
        self.fused_optim = te.optimizers.FusedAdam

    @pytest.mark.parametrize("param_dtype", [torch.bfloat16, torch.float16, torch.float32])
    @pytest.mark.parametrize("store_remainders", [False, True])
    @pytest.mark.parametrize("initialized", [False, True])
    @pytest.mark.parametrize("source_device", ["cpu", "cuda"])
    def test_update_param(self, param_dtype, store_remainders, initialized, source_device):
        """Reload FP32 values exactly, preserving Adam history and the source tensor."""
        param = nn.Parameter(torch.ones(32, dtype=param_dtype, device="cuda"))
        optimizer = self.fused_optim(
            [param], master_weights=True, store_param_remainders=store_remainders, **self.options
        )
        if initialized:
            param.grad = torch.full_like(param, 0.125)
            optimizer.step()
        old_state = {
            name: (value, value.clone())
            for name, value in optimizer.state[param].items()
            if name != "master_param"
        }
        step = optimizer.param_groups[0].get("step")
        # A strided FP32 source with positive/negative BF16 rounding ties and adjacent values.
        source = torch.full((64,), 1.001, device=source_device)[::2]
        source[:8] = torch.tensor(
            [1.00390625, 1.01171875, -1.00390625, -1.01171875, 0.0, -0.0, 2**-130, -(2**-130)],
            device=source_device,
        )
        saved_source = source.clone()
        optimizer.update_param(param=param, values=source)
        assert torch.equal(source.view(torch.int32), saved_source.view(torch.int32))
        assert optimizer.param_groups[0].get("step") == step
        for name, (old_tensor, old_value) in old_state.items():
            assert optimizer.state[param][name] is old_tensor
            assert torch.equal(optimizer.state[param][name], old_value)
        if not initialized:
            for name in ("exp_avg", "exp_avg_sq"):
                assert torch.count_nonzero(optimizer.state[param][name]) == 0

        if store_remainders and param_dtype == torch.bfloat16:
            assert torch.equal(
                param[:4],
                torch.tensor(
                    [1.0078125, 1.015625, -1.0078125, -1.015625],
                    device="cuda",
                    dtype=torch.bfloat16,
                ),
            )
            remainder = optimizer.state[param]["master_param"]
            high = param.view(torch.int16) - (remainder < 0).to(torch.int16)
            restored = (high.to(torch.int32) << 16) | (remainder.to(torch.int32) & 0xFFFF)
            assert torch.equal(restored.cpu(), source.contiguous().view(torch.int32).cpu())
        else:
            master = optimizer.get_unscaled_state(param, "master_param")
            assert torch.equal(master.cpu(), source.cpu())
            assert torch.equal(param.cpu(), source.to(dtype=param_dtype, device="cpu"))

        # Reload must create complete optimizer state, so the following real update works too.
        reference = nn.Parameter(source.to(device="cuda").clone())
        reference_optimizer = self.fused_optim([reference], **self.options)
        reference_optimizer.state[reference] = {
            name: optimizer.state[param][name].clone() for name in ("exp_avg", "exp_avg_sq")
        }
        if step is not None:
            reference_optimizer.param_groups[0]["step"] = step
        param.grad = torch.full_like(param, 0.125)
        reference.grad = torch.full_like(reference, 0.125)
        optimizer.step()
        reference_optimizer.step()
        torch.testing.assert_close(param.float(), reference.float(), rtol=2**-7, atol=1e-7)

    @pytest.mark.parametrize(
        "recipe",
        [
            pytest.param(
                DelayedScaling,
                marks=pytest.mark.skipif(not fp8_available, reason=reason_for_no_fp8),
            ),
            pytest.param(
                Float8CurrentScaling,
                marks=pytest.mark.skipif(not fp8_available, reason=reason_for_no_fp8),
            ),
            pytest.param(
                MXFP8BlockScaling,
                marks=pytest.mark.skipif(not mxfp8_available, reason=reason_for_no_mxfp8),
            ),
            pytest.param(
                Float8BlockScaling,
                marks=pytest.mark.skipif(
                    not fp8_block_scaling_available, reason=reason_for_no_fp8_block_scaling
                ),
            ),
        ],
    )
    def test_update_quantized_param(self, recipe):
        """Quantized parameters keep exact FP32 masters and quantized model storage."""
        with quantized_model_init(enabled=True, recipe=recipe()):
            model = te.Linear(256, 256, bias=False, params_dtype=torch.bfloat16).cuda()
        param = model.weight
        assert isinstance(param, QuantizedTensor)
        optimizer = self.fused_optim(
            [param], master_weights=True, use_decoupled_grad=True, **self.options
        )
        source = torch.full(param.shape, 1.001, device="cuda")
        expected = param.detach().clone()
        expected.copy_(source)
        optimizer.update_param(param, source)
        assert isinstance(param, QuantizedTensor)
        assert torch.equal(optimizer.state[param]["master_param"], source)
        assert torch.equal(
            param.dequantize(dtype=torch.float32), expected.dequantize(dtype=torch.float32)
        )

        # The reloaded state must be complete enough for a real update.
        param.decoupled_grad = torch.full(param.shape, 0.125, device="cuda")
        optimizer.step()
        master = optimizer.state[param]["master_param"]
        assert torch.all(master < source)
        torch.testing.assert_close(
            param.dequantize(dtype=torch.float32), master, rtol=0.125, atol=0
        )

    @pytest.mark.parametrize("master_dtype", [torch.float32, torch.float16])
    def test_update_param_mixed_dtypes(self, master_dtype):
        """Remainders apply only to BF16 parameters, and scaled masters use the existing setter."""
        params = [
            nn.Parameter(torch.ones(16, dtype=dtype, device="cuda"))
            for dtype in (torch.bfloat16, torch.float32)
        ]
        optimizer = self.fused_optim(
            params,
            master_weights=True,
            master_weight_dtype=master_dtype,
            store_param_remainders=True,
            **self.options,
        )
        source = torch.full((16,), 1.001, device="cuda")
        original_source = source.clone()
        for param in params:
            optimizer.update_param(param, source)
        assert torch.equal(source, original_source)
        assert torch.equal(params[1], source)
        for param in params:
            state = optimizer.state[param]["master_param"]
            remainders = master_dtype == torch.float32 and param.dtype == torch.bfloat16
            assert state.dtype == (torch.int16 if remainders else master_dtype)
            if not remainders:
                torch.testing.assert_close(
                    optimizer.get_unscaled_state(param, "master_param"),
                    source,
                    rtol=2**-10,
                    atol=0,
                )

    @pytest.mark.parametrize("master_layout", ["matching", "local", "replicated", "plain_param"])
    def test_update_dtensor_param(self, master_layout):
        """DTensor masters must match the parameter's distribution; local tensors are accepted."""
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.tensor import DTensor, Replicate, Shard

        created_group = not torch.distributed.is_initialized()
        if created_group:
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            torch.distributed.init_process_group(
                "nccl", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1
            )
        try:
            mesh = init_device_mesh("cuda", (1,))
            values = torch.ones(8, device="cuda", dtype=torch.bfloat16)
            if master_layout == "plain_param":
                param = nn.Parameter(values)
            else:
                param = nn.Parameter(DTensor.from_local(values, mesh, [Shard(0)]))
            optimizer = self.fused_optim([param], master_weights=True, **self.options)
            local = torch.full((8,), 1.001, device="cuda")
            if master_layout == "local":
                source = local
            else:
                # On one rank Shard(0) and Replicate() have identical local shapes,
                # so only the explicit layout check can tell them apart.
                placement = Replicate() if master_layout == "replicated" else Shard(0)
                source = DTensor.from_local(local, mesh, [placement])

            if master_layout in ("replicated", "plain_param"):
                with pytest.raises(ValueError):
                    optimizer.update_param(param, source)
                assert len(optimizer.state) == 0
                return

            optimizer.update_param(param, source)
            state = optimizer.state[param]
            for name in ("exp_avg", "exp_avg_sq", "master_param"):
                assert isinstance(state[name], DTensor)
                assert state[name].placements == param.placements
            assert torch.equal(optimizer.get_unscaled_state(param, "master_param"), local)
            assert torch.equal(param.to_local(), local.bfloat16())
        finally:
            if created_group:
                torch.distributed.destroy_process_group()

    def test_float(self):
        self.gen_single_type_test(param_type=torch.float)

    @pytest.mark.skipif(
        not hasattr(torch.nn.Parameter(torch.empty(0)), "grad_dtype"),
        reason="PyTorch does not support parameter grad_dtype",
    )
    @pytest.mark.parametrize(
        "param_dtype,grad_dtype,master_weights",
        [
            (torch.float32, torch.bfloat16, False),
            (torch.bfloat16, torch.float32, True),
        ],
    )
    def test_capturable_mixed_param_grad_dtype(self, param_dtype, grad_dtype, master_weights):
        """Capturable Adam supports parameter and gradient tensors with different dtypes."""
        if param_dtype == torch.bfloat16 and not is_bf16_available():
            pytest.skip("BF16 is not supported")

        ref_param = torch.nn.Parameter(torch.ones(16, device="cuda", dtype=param_dtype))
        tst_param = torch.nn.Parameter(ref_param.detach().clone())
        for param in (ref_param, tst_param):
            param.grad_dtype = grad_dtype
            param.grad = torch.ones_like(param, dtype=grad_dtype)

        ref_optim = self.fused_optim(
            [ref_param], capturable=False, master_weights=master_weights, **self.options
        )
        tst_optim = self.fused_optim(
            [tst_param], capturable=True, master_weights=master_weights, **self.options
        )
        # Initialize optimizer state before CUDA graph capture.
        ref_optim.step()
        tst_optim.step()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            tst_optim.step()
        graph.replay()
        ref_optim.step()

        torch.testing.assert_close(tst_param, ref_param)
        torch.testing.assert_close(
            tst_optim.state[tst_param]["exp_avg"], ref_optim.state[ref_param]["exp_avg"]
        )
        torch.testing.assert_close(
            tst_optim.state[tst_param]["exp_avg_sq"], ref_optim.state[ref_param]["exp_avg_sq"]
        )
        if master_weights:
            torch.testing.assert_close(
                tst_optim.state[tst_param]["master_param"],
                ref_optim.state[ref_param]["master_param"],
            )

    # NOTE(mkozuki): Current threshold values look too small for BFloat16.
    # TODO(mkozuki): Refactor `TestFusedOptimizer`
    def test_half(self):
        self.gen_single_type_test(param_type=torch.float16, skip_assert=True)

    def test_bfloat16(self):
        self.gen_single_type_test(param_type=torch.bfloat16, skip_assert=True)

    def test_multi_params(self):
        sizes = [[4096, 1024], [4096], [4096, 2048], [32320, 1024], [1]]

        tensors = []
        for size in sizes:
            tensors.append(torch.rand(size, dtype=torch.float, device="cuda"))
        ref_param, tst_param, ref_optim, tst_optim = self.gen_param_optim(tensors, self.options)

        for i in range(self.iters):
            self.gen_grad(ref_param, tst_param)
            ref_optim.step()
            tst_optim.step()

            torch.testing.assert_close(ref_param, tst_param)

    @pytest.mark.parametrize(
        "param_dtype,master_weights,capturable",
        [
            (torch.float32, False, False),
            (torch.bfloat16, True, True),
        ],
    )
    def test_many_small_parameters(self, param_dtype, master_weights, capturable):
        """FusedAdam chunks large parameter groups without changing optimizer semantics."""
        if param_dtype == torch.bfloat16 and not is_bf16_available():
            pytest.skip("BF16 is not supported")

        # Keep this above the default 20 MiB handle-pool capacity so the test
        # fails without FusedAdam's per-call bound, not just at the slice boundary.
        num_params = 8 * _MAX_TENSORS_PER_MULTI_TENSOR_ADAM_CALL + 1
        values = torch.linspace(-1, 1, num_params, dtype=param_dtype, device="cuda")
        coefficients = torch.linspace(-0.5, 0.5, num_params, dtype=param_dtype, device="cuda")
        ref_param = torch.nn.Parameter(values.float())
        tst_params = [torch.nn.Parameter(value.reshape(1).clone()) for value in values]
        ref_optim = torch.optim.Adam([ref_param], **self.options)
        tst_optim = te.optimizers.FusedAdam(
            tst_params,
            capturable=capturable,
            master_weights=master_weights,
            **self.options,
        )

        def backward():
            ref_optim.zero_grad()
            tst_optim.zero_grad()
            ref_loss = (ref_param.to(param_dtype).float() * coefficients.float()).sum()
            tst_loss = (torch.cat(tst_params).float() * coefficients.float()).sum()
            torch.testing.assert_close(tst_loss, ref_loss)
            ref_loss.backward()
            tst_loss.backward()
            torch.testing.assert_close(
                torch.cat([param.grad.float() for param in tst_params]), ref_param.grad
            )

        backward()
        ref_optim.step()
        tst_optim.step()

        backward()
        if capturable:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                tst_optim.step()
            graph.replay()
        else:
            tst_optim.step()
        ref_optim.step()

        torch.testing.assert_close(
            torch.cat([param.detach() for param in tst_params]), ref_param.detach().to(param_dtype)
        )
        torch.testing.assert_close(
            torch.cat([tst_optim.state[param]["exp_avg"] for param in tst_params]),
            ref_optim.state[ref_param]["exp_avg"],
        )
        torch.testing.assert_close(
            torch.cat([tst_optim.state[param]["exp_avg_sq"] for param in tst_params]),
            ref_optim.state[ref_param]["exp_avg_sq"],
        )
        if master_weights:
            torch.testing.assert_close(
                torch.cat([tst_optim.state[param]["master_param"] for param in tst_params]),
                ref_param,
            )

    @pytest.mark.parametrize("bias_correction", [True, False])
    @pytest.mark.parametrize(
        "param_dtype,master_weights",
        [
            (torch.float32, False),
            (torch.bfloat16, True),
        ],
    )
    def test_capturable_large_parameter_multi_step(
        self, param_dtype, master_weights, bias_correction
    ):
        """Capturable Adam matches the non-capturable kernels on a multi-block tensor.

        The capturable kernels read the step count on the device and derive the bias
        corrections from it once per CUDA block. Use a tensor that spans many blocks and
        is not a multiple of the block or chunk size, and replay several steps so the
        corrections are exercised at more than one step count.
        """
        if param_dtype == torch.bfloat16 and not is_bf16_available():
            pytest.skip("BF16 is not supported")

        numel = (1 << 20) + 3
        num_replays = 5
        init = torch.randn(numel, device="cuda").to(param_dtype)
        ref_param = torch.nn.Parameter(init.clone())
        tst_param = torch.nn.Parameter(init.clone())
        options = dict(self.options, bias_correction=bias_correction)
        ref_optim = self.fused_optim(
            [ref_param], capturable=False, master_weights=master_weights, **options
        )
        tst_optim = self.fused_optim(
            [tst_param], capturable=True, master_weights=master_weights, **options
        )

        def set_grads():
            # Write in place: the captured graph reads the gradient from a fixed buffer.
            grad = torch.randn(numel, device="cuda").to(param_dtype)
            for param in (ref_param, tst_param):
                if param.grad is None:
                    param.grad = grad.clone()
                else:
                    param.grad.copy_(grad)

        # Initialize optimizer state before CUDA graph capture.
        set_grads()
        ref_optim.step()
        tst_optim.step()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            tst_optim.step()
        for _ in range(num_replays):
            set_grads()
            graph.replay()
            ref_optim.step()

        assert tst_optim.param_groups[0]["step"].item() == num_replays + 1
        assert ref_optim.param_groups[0]["step"] == num_replays + 1
        assert not torch.equal(tst_param.detach(), init), "the replayed steps did not update"
        torch.testing.assert_close(tst_param, ref_param)
        for name in ("exp_avg", "exp_avg_sq") + (("master_param",) if master_weights else ()):
            torch.testing.assert_close(
                tst_optim.state[tst_param][name], ref_optim.state[ref_param][name]
            )

    @pytest.mark.parametrize(
        "param_dtype,master_weights",
        [
            (torch.float32, False),
            # FP16 rather than BF16: the grad scaler's non-finite check has no BF16 kernel.
            (torch.float16, True),
        ],
    )
    def test_capturable_skips_step_on_nonfinite_grad(self, param_dtype, master_weights):
        """Capturable Adam leaves all state untouched when the grad scaler finds an inf.

        The skip is decided on the device, inside the kernel, so that it survives CUDA
        graph capture. A skipped step must not move the parameters, the moments or the
        master weights, must not count as a step, and the optimizer must keep working
        afterwards.

        The reference takes only the finite steps and uses no grad scaler: the scale is a
        power of two, so unscaling is exact.
        """
        numel = 4099
        init = torch.randn(numel, device="cuda").to(param_dtype)
        ref_param = torch.nn.Parameter(init.clone())
        tst_param = torch.nn.Parameter(init.clone())
        ref_optim = self.fused_optim(
            [ref_param], capturable=False, master_weights=master_weights, **self.options
        )
        tst_optim = self.fused_optim(
            [tst_param], capturable=True, master_weights=master_weights, **self.options
        )
        # A small scale keeps the scaled FP16 gradients finite; the default 2**16 would
        # overflow them and turn every step into a skipped one.
        scaler = torch.amp.GradScaler("cuda", enabled=True, init_scale=16.0)

        def scaled_step(coefficients):
            tst_optim.zero_grad()
            loss = (tst_param.float() * coefficients).sum()
            scaler.scale(loss).backward()
            scaler.step(tst_optim)
            scaler.update()

        def ref_step(coefficients):
            ref_param.grad = coefficients.to(param_dtype)
            ref_optim.step()

        def tst_state():
            names = ("exp_avg", "exp_avg_sq") + (("master_param",) if master_weights else ())
            state = {name: tst_optim.state[tst_param][name].clone() for name in names}
            state["param"] = tst_param.detach().clone()
            return state

        finite = torch.randn(numel, device="cuda")
        nonfinite = finite.clone()
        nonfinite[numel // 2] = float("inf")

        scaled_step(finite)
        ref_step(finite)
        before = tst_state()
        assert tst_optim.param_groups[0]["step"].item() == 1
        assert not torch.equal(before["param"], init), "the first, finite step did not update"

        scaled_step(nonfinite)
        after = tst_state()
        for name, expected in before.items():
            assert torch.equal(after[name], expected), f"{name} changed in a skipped step"

        # The step counter lags the skip decision by one call (it is advanced from the
        # previous call's overflow flag), so check it once a finite step has followed.
        scaled_step(finite)
        ref_step(finite)
        assert tst_optim.param_groups[0]["step"].item() == 2
        assert not torch.equal(tst_param.detach(), before["param"]), "step after a skip was lost"
        torch.testing.assert_close(tst_param, ref_param)
        for name in ("exp_avg", "exp_avg_sq") + (("master_param",) if master_weights else ()):
            torch.testing.assert_close(
                tst_optim.state[tst_param][name], ref_optim.state[ref_param][name]
            )

    def test_adam_option(self):
        nelem = 1
        adam_option = {
            "lr": 0.01,
            "betas": (0.6, 0.9),
            "eps": 3e-06,
            "weight_decay": 0,
            "amsgrad": False,
        }

        tensor = torch.rand(nelem, dtype=torch.float, device="cuda")
        ref_param, tst_param, ref_optim, tst_optim = self.gen_param_optim([tensor], adam_option)

        for i in range(self.iters):
            self.gen_grad(ref_param, tst_param)
            ref_optim.step()
            tst_optim.step()

            torch.testing.assert_close(ref_param, tst_param)

    def test_frozen_model(self):
        nelem = 1
        adam_option = {
            "lr": 0.01,
            "betas": (0.6, 0.9),
            "eps": 3e-06,
            "weight_decay": 0,
            "amsgrad": False,
        }

        tensor = torch.rand(nelem, dtype=torch.float, device="cuda")
        ref_param, tst_param, ref_optim, tst_optim = self.gen_param_optim([tensor], adam_option)

        # Add an empty param group which may occur for pipeline parallel p-tuning
        tst_optim.add_param_group({"params": []})

        for i in range(self.iters):
            self.gen_grad(ref_param, tst_param)
            ref_optim.step()
            tst_optim.step()

            torch.testing.assert_close(ref_param, tst_param)

    @pytest.mark.parametrize("capturable", [False, True])
    def test_empty_param_group_advances_step(self, capturable):
        # An empty param group must advance its step counter like a populated one.
        # The same group can be empty on one data-parallel rank and populated on
        # another, and "step" is part of the checkpoint, so a group that stops
        # counting makes a resumed run apply a stale bias correction.
        param = torch.nn.Parameter(torch.rand(4, dtype=torch.float, device="cuda"))
        tst_optim = self.fused_optim(
            [{"params": [param]}, {"params": []}], capturable=capturable, **self.options
        )

        num_steps = 3
        for _ in range(num_steps):
            param.grad = torch.rand_like(param)
            tst_optim.step()

        populated_step, empty_step = (int(g["step"]) for g in tst_optim.param_groups)
        assert populated_step == num_steps
        assert empty_step == populated_step

        # The counter is checkpointed through the param groups, so the empty group
        # has to round trip with the same value as the populated one.
        checkpoint = tst_optim.state_dict()
        assert int(checkpoint["param_groups"][1]["step"]) == num_steps

    def test_empty_param_at_end_of_group(self):
        tensors = [
            torch.ones(4, dtype=torch.float, device="cuda"),
            torch.empty(0, dtype=torch.float, device="cuda"),
        ]
        ref_param, tst_param, ref_optim, tst_optim = self.gen_param_optim(tensors, self.options)

        self.gen_grad(ref_param, tst_param)
        ref_optim.step()
        tst_optim.step()

        torch.testing.assert_close(ref_param, tst_param)

    def gen_precision_aware_test(
        self,
        use_fp8_params,
        param_dtype,
        use_master_weights,
        master_weight_dtype,
        grad_dtype,
        exp_avg_dtype,
        exp_avg_sq_dtype,
        store_param_remainders=False,
        model_rtol=None,
        model_atol=None,
        master_rtol=None,
        master_atol=None,
        skip_assert=False,
    ):
        build_model_context = nullcontext
        build_model_context_args = {}
        if use_fp8_params:
            build_model_context = quantized_model_init
            build_model_context_args["enabled"] = True

        with build_model_context(**build_model_context_args):
            model = MultiheadAttention(
                hidden_size=1024,
                num_attention_heads=16,
                layer_number=1,
                params_dtype=param_dtype,
                fuse_qkv_params=True,
            ).cuda()

        ref_params = []
        model_params = []

        for p in model.parameters():
            if p.requires_grad:
                ref_params.append(p.detach().clone().float())
                model_params.append(p)

        options = {
            "lr": 1,
            "betas": (0.1, 0.25),
            "eps": 1e-08,
            "weight_decay": 0,
            "amsgrad": False,
        }

        ref_optim = torch.optim.Adam(ref_params, **options)
        tst_optim = te.optimizers.FusedAdam(
            model_params,
            master_weights=use_master_weights,
            master_weight_dtype=master_weight_dtype,
            exp_avg_dtype=exp_avg_dtype,
            exp_avg_sq_dtype=exp_avg_sq_dtype,
            use_decoupled_grad=True,
            store_param_remainders=store_param_remainders,
            **options,
        )

        def test_one_iteration(ref_optimizer, tst_optimizer):
            for p_ref, p in zip(ref_params, model_params):
                p_ref.grad = torch.rand_like(p_ref)
                p.decoupled_grad = p_ref.grad.clone().to(grad_dtype)
            ref_optimizer.step()
            tst_optimizer.step()
            if use_master_weights and not store_param_remainders:
                master_weights_to_fp32 = [
                    tst_optim.get_unscaled_state(p, "master_param") for p in model_params
                ]
                if not skip_assert:
                    torch.testing.assert_close(
                        ref_params,
                        master_weights_to_fp32,
                        rtol=master_rtol,
                        atol=master_atol,
                        equal_nan=True,
                    )
            ref_params_to_model_dtype = [p.to(param_dtype) for p in ref_params]
            if not skip_assert:
                torch.testing.assert_close(
                    ref_params_to_model_dtype,
                    model_params,
                    rtol=model_rtol,
                    atol=model_atol,
                    equal_nan=True,
                )

        for i in range(self.iters):
            test_one_iteration(ref_optim, tst_optim)

        state_dict = tst_optim.state_dict()
        tst_optim = te.optimizers.FusedAdam(
            model_params,
            master_weights=use_master_weights,
            master_weight_dtype=master_weight_dtype,
            exp_avg_dtype=exp_avg_dtype,
            exp_avg_sq_dtype=exp_avg_sq_dtype,
            use_decoupled_grad=True,
            store_param_remainders=store_param_remainders,
            **options,
        )
        tst_optim.load_state_dict(state_dict)

        for i in range(self.iters):
            test_one_iteration(ref_optim, tst_optim)

    def test_fp32_no_master(self):
        self.gen_precision_aware_test(
            use_fp8_params=False,
            param_dtype=torch.float32,
            use_master_weights=False,
            master_weight_dtype=torch.float32,
            grad_dtype=torch.float32,
            exp_avg_dtype=torch.float32,
            exp_avg_sq_dtype=torch.float32,
        )

    @pytest.mark.skipif(not is_bf16_available(), reason="bf16 if not supported")
    def test_fp32_master(self):
        self.gen_precision_aware_test(
            use_fp8_params=False,
            param_dtype=torch.bfloat16,
            use_master_weights=True,
            master_weight_dtype=torch.float32,
            grad_dtype=torch.float32,
            exp_avg_dtype=torch.float32,
            exp_avg_sq_dtype=torch.float32,
        )

    @pytest.mark.skipif(not is_bf16_available(), reason="bf16 if not supported")
    def test_fp32_master_store_param_remainders(self):
        self.gen_precision_aware_test(
            use_fp8_params=False,
            param_dtype=torch.bfloat16,
            use_master_weights=True,
            master_weight_dtype=torch.float32,
            grad_dtype=torch.float32,
            exp_avg_dtype=torch.float32,
            exp_avg_sq_dtype=torch.float32,
            store_param_remainders=True,
        )

    @pytest.mark.skipif(not is_bf16_available(), reason="bf16 if not supported")
    def test_fp16_master(self):
        self.gen_precision_aware_test(
            use_fp8_params=False,
            param_dtype=torch.bfloat16,
            use_master_weights=True,
            master_weight_dtype=torch.half,
            grad_dtype=torch.float32,
            exp_avg_dtype=torch.float32,
            exp_avg_sq_dtype=torch.float32,
            master_rtol=2e-3,
            master_atol=2e-3,
        )

    @pytest.mark.skipif(not is_bf16_available(), reason="bf16 if not supported")
    def test_bf16_grad(self):
        self.gen_precision_aware_test(
            use_fp8_params=False,
            param_dtype=torch.bfloat16,
            use_master_weights=True,
            master_weight_dtype=torch.float32,
            grad_dtype=torch.bfloat16,
            exp_avg_dtype=torch.float32,
            exp_avg_sq_dtype=torch.float32,
            master_rtol=2e-3,
            master_atol=2e-3,
        )

    @pytest.mark.skipif(not is_bf16_available(), reason="bf16 if not supported")
    def test_fp16_exp_avg(self):
        self.gen_precision_aware_test(
            use_fp8_params=False,
            param_dtype=torch.bfloat16,
            use_master_weights=True,
            master_weight_dtype=torch.float32,
            grad_dtype=torch.float32,
            exp_avg_dtype=torch.half,
            exp_avg_sq_dtype=torch.float32,
            master_rtol=2e-3,
            master_atol=2e-3,
        )

    @pytest.mark.skipif(not is_bf16_available(), reason="bf16 if not supported")
    def test_bf16_exp_avg(self):
        self.gen_precision_aware_test(
            use_fp8_params=False,
            param_dtype=torch.bfloat16,
            use_master_weights=True,
            master_weight_dtype=torch.float32,
            grad_dtype=torch.float32,
            exp_avg_dtype=torch.bfloat16,
            exp_avg_sq_dtype=torch.float32,
            master_rtol=2e-3,
            master_atol=2e-3,
        )

    @pytest.mark.skipif(not is_bf16_available(), reason="bf16 if not supported")
    @pytest.mark.skipif(not fp8_available, reason=reason_for_no_fp8)
    def test_fp8_exp_avg(self):
        self.gen_precision_aware_test(
            use_fp8_params=False,
            param_dtype=torch.bfloat16,
            use_master_weights=True,
            master_weight_dtype=torch.float32,
            grad_dtype=torch.float32,
            exp_avg_dtype=torch.uint8,
            exp_avg_sq_dtype=torch.float32,
            master_rtol=1e-2,
            master_atol=1e-2,
        )

    @pytest.mark.skipif(not is_bf16_available(), reason="bf16 if not supported")
    def test_fp16_exp_avg_sq(self):
        self.gen_precision_aware_test(
            use_fp8_params=False,
            param_dtype=torch.bfloat16,
            use_master_weights=True,
            master_weight_dtype=torch.float32,
            grad_dtype=torch.float32,
            exp_avg_dtype=torch.float32,
            exp_avg_sq_dtype=torch.half,
            master_rtol=2e-3,
            master_atol=2e-3,
        )

    @pytest.mark.skipif(not is_bf16_available(), reason="bf16 if not supported")
    def test_bf16_exp_avg_sq(self):
        self.gen_precision_aware_test(
            use_fp8_params=False,
            param_dtype=torch.bfloat16,
            use_master_weights=True,
            master_weight_dtype=torch.float32,
            grad_dtype=torch.float32,
            exp_avg_dtype=torch.float32,
            exp_avg_sq_dtype=torch.bfloat16,
            master_rtol=2e-3,
            master_atol=2e-3,
        )

    @pytest.mark.skipif(not is_bf16_available(), reason="bf16 if not supported")
    def test_bf16_exp_avg_and_exp_avg_sq(self):
        self.gen_precision_aware_test(
            use_fp8_params=False,
            param_dtype=torch.bfloat16,
            use_master_weights=True,
            master_weight_dtype=torch.float32,
            grad_dtype=torch.float32,
            exp_avg_dtype=torch.bfloat16,
            exp_avg_sq_dtype=torch.bfloat16,
            master_rtol=2e-3,
            master_atol=2e-3,
        )

    @pytest.mark.skipif(not is_bf16_available(), reason="bf16 if not supported")
    @pytest.mark.skipif(not fp8_available, reason=reason_for_no_fp8)
    def test_fp8_exp_avg_sq(self):
        self.gen_precision_aware_test(
            use_fp8_params=False,
            param_dtype=torch.bfloat16,
            use_master_weights=True,
            master_weight_dtype=torch.float32,
            grad_dtype=torch.float32,
            exp_avg_dtype=torch.float32,
            exp_avg_sq_dtype=torch.uint8,
            skip_assert=True,
        )

    @pytest.mark.skipif(not is_bf16_available(), reason="bf16 if not supported")
    def test_bf16_model_weight_cast(self):
        dtype = torch.bfloat16
        model = MultiheadAttention(
            hidden_size=1024,
            num_attention_heads=16,
            layer_number=1,
            params_dtype=dtype,
            fuse_qkv_params=True,
        ).cuda()
        ref_params = []
        model_params = []
        for p in model.parameters():
            if p.requires_grad:
                ref_params.append(p.detach().clone().float())
                model_params.append(p)
        options = {
            "lr": 5e-4,
            "betas": (0.9, 0.999),
            "eps": 1e-08,
            "weight_decay": 0,
            "amsgrad": False,
        }
        ref_optim = torch.optim.Adam(ref_params, **options)
        tst_optim = te.optimizers.FusedAdam(
            model_params, master_weights=True, use_decoupled_grad=True, **options
        )

        for i in range(self.iters):
            for p_ref, p in zip(ref_params, model_params):
                p_ref.grad = torch.rand_like(p_ref)
                p.decoupled_grad = p_ref.grad.clone()
            ref_optim.step()
            tst_optim.step()
            master_params = [tst_optim.get_unscaled_state(p, "master_param") for p in model_params]
            torch.testing.assert_close(ref_params, master_params)
            model_params_to_fp32 = [p.float() for p in model_params]
            torch.testing.assert_close(
                ref_params, model_params_to_fp32, rtol=1e-3, atol=1e-3, equal_nan=True
            )

    @pytest.mark.skipif(not fp8_available, reason=reason_for_no_fp8)
    def test_fp8_model_weight_cast(self):
        dtype = torch.bfloat16
        with quantized_model_init(enabled=True, recipe=DelayedScaling()):
            model = MultiheadAttention(
                hidden_size=1024,
                num_attention_heads=16,
                layer_number=1,
                params_dtype=dtype,
                fuse_qkv_params=True,
            ).cuda()
        ref_params = []
        model_params = []
        for p in model.parameters():
            if p.requires_grad:
                ref_params.append(p.detach().clone().float())
                model_params.append(p)
        options = {
            "lr": 5e-4,
            "betas": (0.9, 0.999),
            "eps": 1e-08,
            "weight_decay": 0,
            "amsgrad": False,
        }
        ref_optim = torch.optim.Adam(ref_params, **options)
        tst_optim = te.optimizers.FusedAdam(
            model_params, master_weights=True, use_decoupled_grad=True, **options
        )

        for i in range(self.iters):
            for p_ref, p in zip(ref_params, model_params):
                p_ref.grad = torch.rand_like(p_ref)
                p.decoupled_grad = p_ref.grad.clone()
            ref_optim.step()
            tst_optim.step()
            master_params = [tst_optim.get_unscaled_state(p, "master_param") for p in model_params]
            torch.testing.assert_close(ref_params, master_params)
            model_params_to_fp32 = [p.float() for p in model_params]
            torch.testing.assert_close(
                ref_params, model_params_to_fp32, rtol=1e-2, atol=1e-2, equal_nan=True
            )


class TestFusedAdamMXFP8(TestFusedOptimizer):
    """FusedAdam with MXFP8BlockScaling quantized primary weights (single GPU, no FSDP)."""

    def setup_method(self) -> None:
        super().setup_method(iters=5)
        mxfp8_available, self.mxfp8_reason = te.is_mxfp8_available(return_reason=True)
        self.mxfp8_available = mxfp8_available

    def _build_model(self):
        recipe = MXFP8BlockScaling()
        with quantized_model_init(enabled=True, recipe=recipe):
            model = te.Linear(256, 256, params_dtype=torch.bfloat16).cuda()
        return model, recipe

    @pytest.mark.skipif(not fp8_available, reason=reason_for_no_fp8)
    def test_mxfp8_linear_fused_adam_master_weights(self):
        """quantized_model_init(MXFP8) + te.Linear + FusedAdam(master_weights=True).

        Verifies:
        - Model params are MXFP8 QuantizedTensors after init
        - FP32 master weights track a reference Adam optimizer
        - Params remain QuantizedTensors after training
        - Loss decreases over training steps
        """
        if not self.mxfp8_available:
            pytest.skip(self.mxfp8_reason)

        model, recipe = self._build_model()

        # Verify weight params are QuantizedTensors (bias stays bf16)
        for name, p in model.named_parameters():
            if "bias" not in name:
                assert isinstance(
                    p, QuantizedTensor
                ), f"Expected QuantizedTensor for {name}, got {type(p).__name__}"

        # Build reference: clone dequantized weights for a plain Adam
        ref_params = [p.detach().clone().float() for p in model.parameters()]

        options = {"lr": 5e-4, "betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0}
        ref_optim = torch.optim.Adam(ref_params, **options)
        tst_optim = te.optimizers.FusedAdam(
            list(model.parameters()),
            master_weights=True,
            master_weight_dtype=torch.float32,
            use_decoupled_grad=True,
            **options,
        )

        for _ in range(self.iters):
            for p_ref, p in zip(ref_params, model.parameters()):
                p_ref.grad = torch.rand_like(p_ref)
                p.decoupled_grad = p_ref.grad.clone()
            ref_optim.step()
            tst_optim.step()

            # FP32 master weights should match reference Adam exactly
            master_params = [
                tst_optim.get_unscaled_state(p, "master_param") for p in model.parameters()
            ]
            torch.testing.assert_close(ref_params, master_params)

        # Weight params should still be QuantizedTensors after training
        for name, p in model.named_parameters():
            if "bias" not in name:
                assert isinstance(
                    p, QuantizedTensor
                ), f"{name} lost QuantizedTensor type after training: {type(p).__name__}"

    @pytest.mark.skipif(not fp8_available, reason=reason_for_no_fp8)
    def test_mxfp8_linear_forward_backward_step(self):
        """End-to-end: quantized_model_init + autocast forward + backward + FusedAdam.step().

        Uses te.autocast with MXFP8BlockScaling recipe for the forward pass,
        verifying the full training loop works with quantized compute.
        """
        if not self.mxfp8_available:
            pytest.skip(self.mxfp8_reason)

        model, recipe = self._build_model()

        optimizer = te.optimizers.FusedAdam(
            model.parameters(),
            lr=1e-3,
            master_weights=True,
            master_weight_dtype=torch.float32,
        )

        batch_size, seq_len, hidden = 4, 32, 256
        x = torch.randn(batch_size, seq_len, hidden, dtype=torch.bfloat16, device="cuda")
        target = torch.randn_like(x)

        losses = []
        for i in range(self.iters):
            optimizer.zero_grad(set_to_none=True)
            with te.autocast(enabled=True, recipe=recipe):
                output = model(x)
            loss = torch.nn.functional.mse_loss(output, target)
            losses.append(loss.item())
            loss.backward()

            # Verify all params have non-None gradients after backward
            for name, p in model.named_parameters():
                assert p.grad is not None, f"Step {i}: {name} has no gradient after backward"
                assert (
                    p.grad.shape == p.shape
                ), f"Step {i}: {name} grad shape {p.grad.shape} != param shape {p.shape}"
                assert torch.isfinite(p.grad).all(), f"Step {i}: {name} has non-finite gradients"
                assert p.grad.any(), f"Step {i}: {name} gradient is all zeros"

            optimizer.step()

        # Verify loss decreased
        assert losses[-1] < losses[0], f"Loss did not decrease: {losses}"

        # Verify weight params remain QuantizedTensors
        for name, p in model.named_parameters():
            if "bias" not in name:
                assert isinstance(
                    p, QuantizedTensor
                ), f"{name} lost QuantizedTensor type: {type(p).__name__}"

        # Verify optimizer states are float32
        for name, p in model.named_parameters():
            state = optimizer.state[p]
            assert state["exp_avg"].dtype == torch.float32
            assert state["exp_avg_sq"].dtype == torch.float32
            if "bias" not in name:
                assert state["master_param"].dtype == torch.float32


class TestFusedAdamFloat8Block(TestFusedOptimizer):
    """FusedAdam with Float8BlockScaling quantized primary weights (single GPU, no FSDP)."""

    def setup_method(self) -> None:
        super().setup_method(iters=5)
        fp8_block_available, self.fp8_block_reason = te.is_fp8_block_scaling_available(
            return_reason=True
        )
        self.fp8_block_available = fp8_block_available

    def _build_model(self):
        recipe = Float8BlockScaling()
        with quantized_model_init(enabled=True, recipe=recipe):
            model = te.Linear(256, 256, params_dtype=torch.bfloat16).cuda()
        return model, recipe

    @pytest.mark.skipif(not fp8_available, reason=reason_for_no_fp8)
    def test_float8block_linear_fused_adam_master_weights(self):
        """quantized_model_init(Float8BlockScaling) + te.Linear + FusedAdam(master_weights=True).

        Verifies:
        - Model params are QuantizedTensors after init
        - FP32 master weights track a reference Adam optimizer
        - Params remain QuantizedTensors after training
        """
        if not self.fp8_block_available:
            pytest.skip(self.fp8_block_reason)

        model, recipe = self._build_model()

        # Verify weight params are QuantizedTensors (bias stays bf16)
        for name, p in model.named_parameters():
            if "bias" not in name:
                assert isinstance(
                    p, QuantizedTensor
                ), f"Expected QuantizedTensor for {name}, got {type(p).__name__}"

        # Build reference: clone dequantized weights for a plain Adam
        ref_params = [p.detach().clone().float() for p in model.parameters()]

        options = {"lr": 5e-4, "betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0}
        ref_optim = torch.optim.Adam(ref_params, **options)
        tst_optim = te.optimizers.FusedAdam(
            list(model.parameters()),
            master_weights=True,
            master_weight_dtype=torch.float32,
            use_decoupled_grad=True,
            **options,
        )

        for _ in range(self.iters):
            for p_ref, p in zip(ref_params, model.parameters()):
                p_ref.grad = torch.rand_like(p_ref)
                p.decoupled_grad = p_ref.grad.clone()
            ref_optim.step()
            tst_optim.step()

            # FP32 master weights should match reference Adam exactly
            master_params = [
                tst_optim.get_unscaled_state(p, "master_param") for p in model.parameters()
            ]
            torch.testing.assert_close(ref_params, master_params)

        # Weight params should still be QuantizedTensors after training
        for name, p in model.named_parameters():
            if "bias" not in name:
                assert isinstance(
                    p, QuantizedTensor
                ), f"{name} lost QuantizedTensor type after training: {type(p).__name__}"

    @pytest.mark.skipif(not fp8_available, reason=reason_for_no_fp8)
    def test_float8block_linear_forward_backward_step(self):
        """End-to-end: quantized_model_init + autocast forward + backward + FusedAdam.step().

        Uses te.autocast with Float8BlockScaling recipe for the forward pass,
        verifying the full training loop works with quantized compute.
        """
        if not self.fp8_block_available:
            pytest.skip(self.fp8_block_reason)

        model, recipe = self._build_model()

        optimizer = te.optimizers.FusedAdam(
            model.parameters(),
            lr=1e-3,
            master_weights=True,
            master_weight_dtype=torch.float32,
        )

        batch_size, seq_len, hidden = 4, 32, 256
        x = torch.randn(batch_size, seq_len, hidden, dtype=torch.bfloat16, device="cuda")
        target = torch.randn_like(x)

        losses = []
        for i in range(self.iters):
            optimizer.zero_grad(set_to_none=True)
            with te.autocast(enabled=True, recipe=recipe):
                output = model(x)
            loss = torch.nn.functional.mse_loss(output, target)
            losses.append(loss.item())
            loss.backward()

            # Verify all params have non-None gradients after backward
            for name, p in model.named_parameters():
                assert p.grad is not None, f"Step {i}: {name} has no gradient after backward"
                assert (
                    p.grad.shape == p.shape
                ), f"Step {i}: {name} grad shape {p.grad.shape} != param shape {p.shape}"
                assert torch.isfinite(p.grad).all(), f"Step {i}: {name} has non-finite gradients"
                assert p.grad.any(), f"Step {i}: {name} gradient is all zeros"

            optimizer.step()

        # Verify loss decreased
        assert losses[-1] < losses[0], f"Loss did not decrease: {losses}"

        # Verify weight params remain QuantizedTensors
        for name, p in model.named_parameters():
            if "bias" not in name:
                assert isinstance(
                    p, QuantizedTensor
                ), f"{name} lost QuantizedTensor type: {type(p).__name__}"

        # Verify optimizer states are float32
        for name, p in model.named_parameters():
            state = optimizer.state[p]
            assert state["exp_avg"].dtype == torch.float32
            assert state["exp_avg_sq"].dtype == torch.float32
            if "bias" not in name:
                assert state["master_param"].dtype == torch.float32


class TestFusedSGD(TestFusedOptimizer):

    def setup_method(self) -> None:
        super().setup_method()
        self.options = {"lr": 0.25, "momentum": 0.125}
        self.ref_optim = torch.optim.SGD
        self.fused_optim = te.optimizers.FusedSGD

    def test_float(self):
        self.gen_single_type_test(param_type=torch.float)

    def test_half(self):
        self.gen_single_type_test(param_type=torch.float16)

    def test_empty_param_at_end_of_group(self):
        tensors = [
            torch.ones(4, dtype=torch.float, device="cuda"),
            torch.empty(0, dtype=torch.float, device="cuda"),
        ]
        ref_param, tst_param, ref_optim, tst_optim = self.gen_param_optim(tensors, self.options)

        self.gen_grad(ref_param, tst_param)
        ref_optim.step()
        tst_optim.step()

        torch.testing.assert_close(ref_param, tst_param)


class Model(torch.nn.Module):
    def __init__(self):
        super(Model, self).__init__()
        self.conv1 = nn.Conv2d(1, 6, 5)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(256, 120)
        self.relu3 = nn.ReLU()
        self.fc2 = nn.Linear(120, 84)
        self.relu4 = nn.ReLU()
        self.fc3 = nn.Linear(84, 10)
        self.relu5 = nn.ReLU()

    def forward(self, x):
        y = self.conv1(x)
        y = self.relu1(y)
        y = self.pool1(y)
        y = self.conv2(y)
        y = self.relu2(y)
        y = self.pool2(y)
        y = y.reshape(y.shape[0], -1)
        y = self.fc1(y)
        y = self.relu3(y)
        y = self.fc2(y)
        y = self.relu4(y)
        y = self.fc3(y)
        y = self.relu5(y)
        return y


class TestAdamTest:

    def setup_method(self, *, seed: int = 0) -> None:
        torch.manual_seed(seed)

        self.model = Model().cuda()
        self.model_ = Model().cuda()
        self.model_.load_state_dict(copy.deepcopy(self.model.state_dict()))

        self.lr = 0.00001
        params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.Adam(params, lr=self.lr)

    def test_grad_scaler(self):
        params_ = [p for p in self.model_.parameters() if p.requires_grad]
        optimizer_ = te.optimizers.FusedAdam(params_, lr=self.lr, capturable=False)
        scaler = torch.amp.GradScaler("cuda", enabled=True)
        scaler_ = torch.amp.GradScaler("cuda", enabled=True)

        for i in range(100):
            x = torch.rand([32, 1, 28, 28]).cuda().to(memory_format=torch.channels_last)
            x_ = x.clone()
            gt = torch.rand([32, 10]).cuda()
            gt_ = gt.clone()

            # Reference
            with gpu_autocast_ctx(enabled=True):
                y = self.model(x)
                loss = ((gt - y) ** 2).mean()

            scaler.scale(loss).backward()
            scaler.step(self.optimizer)
            scaler.update()

            # DUT
            with gpu_autocast_ctx(enabled=True):
                y = self.model_(x)
                loss_ = ((gt_ - y) ** 2).mean()

            scaler_.scale(loss_).backward()
            scaler_.step(optimizer_)
            scaler_.update()

            for module in zip(self.model.modules(), self.model_.modules()):
                m = module[0]
                m_ = module[1]
                if isinstance(m, nn.Conv2d) or isinstance(m_, nn.Linear):
                    torch.testing.assert_close(
                        m.weight, m_.weight, atol=1e-3, rtol=1e-3, equal_nan=True
                    )
                    torch.testing.assert_close(
                        m.weight.grad,
                        m_.weight.grad,
                        atol=1e-3,
                        rtol=1e-3,
                        equal_nan=True,
                    )

            # Init for next iteration
            self.optimizer.zero_grad()
            optimizer_.zero_grad()

            self.model_.load_state_dict(copy.deepcopy(self.model.state_dict()))

    def test_grad_scaler_capturable(self):
        params_ = [p for p in self.model_.parameters() if p.requires_grad]
        optimizer_ = te.optimizers.FusedAdam(params_, lr=self.lr, capturable=True)
        scaler = torch.amp.GradScaler("cuda", enabled=True)
        scaler_ = torch.amp.GradScaler("cuda", enabled=True)

        for i in range(100):
            x = torch.rand([32, 1, 28, 28]).cuda().to(memory_format=torch.channels_last)
            x_ = x.clone()
            gt = torch.rand([32, 10]).cuda()
            gt_ = gt.clone()

            # Reference
            with gpu_autocast_ctx(enabled=True):
                y = self.model(x)
                loss = ((gt - y) ** 2).mean()

            scaler.scale(loss).backward()
            scaler.step(self.optimizer)
            scaler.update()

            # DUT
            with gpu_autocast_ctx(enabled=True):
                y = self.model_(x)
                loss_ = ((gt_ - y) ** 2).mean()

            scaler_.scale(loss_).backward()
            scaler_.step(optimizer_)
            scaler_.update()

            for module in zip(self.model.modules(), self.model_.modules()):
                m = module[0]
                m_ = module[1]
                if isinstance(m, nn.Conv2d) or isinstance(m_, nn.Linear):
                    torch.testing.assert_close(
                        m.weight, m_.weight, atol=1e-3, rtol=1e-3, equal_nan=True
                    )
                    torch.testing.assert_close(
                        m.weight.grad,
                        m_.weight.grad,
                        atol=1e-3,
                        rtol=1e-3,
                        equal_nan=True,
                    )

            # Init for next iteration
            self.optimizer.zero_grad()
            optimizer_.zero_grad()

            self.model_.load_state_dict(copy.deepcopy(self.model.state_dict()))

    def test_grad_scaler_capturable_master(self):
        # Cast conv layers to FP16
        for m in self.model_.modules():
            if m.__class__ in [torch.nn.Conv2d]:
                m.half()
        params_ = [p for p in self.model_.parameters() if p.requires_grad]
        master_weights = [p.float() for p in self.model_.parameters() if p.requires_grad]
        optimizer_ = te.optimizers.FusedAdam(
            params_, lr=self.lr, capturable=True, master_weights=master_weights
        )
        scaler = torch.amp.GradScaler("cuda", enabled=True)
        scaler_ = torch.amp.GradScaler("cuda", enabled=True)

        for i in range(100):
            x = torch.rand([32, 1, 28, 28]).cuda().to(memory_format=torch.channels_last)
            x_ = x.clone()
            gt = torch.rand([32, 10]).cuda()
            gt_ = gt.clone()

            # Reference
            with gpu_autocast_ctx(enabled=True):
                y = self.model(x)
                loss = ((gt - y) ** 2).mean()

            scaler.scale(loss).backward()
            scaler.step(self.optimizer)
            scaler.update()

            # DUT
            with gpu_autocast_ctx(enabled=True):
                y = self.model_(x)
                loss_ = ((gt_ - y) ** 2).mean()

            scaler_.scale(loss_).backward()
            scaler_.step(optimizer_)
            scaler_.update()

            for module in zip(self.model.modules(), self.model_.modules()):
                m = module[0]
                m_ = module[1]
                if isinstance(m, nn.Conv2d) or isinstance(m_, nn.Linear):
                    torch.testing.assert_close(
                        m.weight,
                        m_.weight.float(),
                        atol=1e-3,
                        rtol=1e-3,
                        equal_nan=True,
                    )
                    torch.testing.assert_close(
                        m.weight.grad,
                        m_.weight.grad.float(),
                        atol=1e-3,
                        rtol=1e-3,
                        equal_nan=True,
                    )

            # Init for next iteration
            self.optimizer.zero_grad()
            optimizer_.zero_grad()

            self.model_.load_state_dict(copy.deepcopy(self.model.state_dict()))

    def test_native(self):
        params_ = [p for p in self.model_.parameters() if p.requires_grad]
        optimizer_ = te.optimizers.FusedAdam(params_, lr=self.lr, capturable=False)

        for i in range(100):
            x = torch.rand([32, 1, 28, 28]).cuda().to(memory_format=torch.channels_last)
            x_ = x.clone()
            gt = torch.rand([32, 10]).cuda()
            gt_ = gt.clone()

            # Reference
            y = self.model(x)
            loss = ((gt - y) ** 2).mean()

            loss.backward()
            self.optimizer.step()

            # DUT
            y = self.model_(x)
            loss_ = ((gt_ - y) ** 2).mean()

            loss_.backward()
            optimizer_.step()

            for module in zip(self.model.modules(), self.model_.modules()):
                m = module[0]
                m_ = module[1]
                if isinstance(m, nn.Conv2d) or isinstance(m_, nn.Linear):
                    torch.testing.assert_close(
                        m.weight, m_.weight, atol=1e-3, rtol=1e-3, equal_nan=True
                    )
                    torch.testing.assert_close(
                        m.weight.grad,
                        m_.weight.grad,
                        atol=1e-3,
                        rtol=1e-3,
                        equal_nan=True,
                    )

            # Init for next iteration
            self.optimizer.zero_grad()
            optimizer_.zero_grad()

            self.model_.load_state_dict(copy.deepcopy(self.model.state_dict()))

    def test_large_tensor(self):
        import gc

        gc.collect()
        torch.cuda.empty_cache()
        if torch.cuda.memory.mem_get_info()[0] < 60 * 1024**3:
            pytest.skip("Insufficient available memory")
        t = torch.zeros(2359332864, dtype=torch.half, device="cuda")
        t2 = torch.zeros(2359332864, dtype=torch.half, device="cuda")
        grad = torch.randn_like(t)
        t.grad = grad
        t2.grad = grad
        params = [t]
        params2 = [t2]
        optimizer = te.optimizers.FusedAdam(params, lr=self.lr)
        optimizer.step()
        optimizer2 = torch.optim.Adam(params2, lr=self.lr)
        torch.testing.assert_close(t, t2)
        torch.cuda.synchronize()


@pytest.mark.skipif(not is_bf16_available(), reason="bf16 is not supported")
class TestFusedAdamStochasticRounding:

    @staticmethod
    def _reconstruct_sr_master(
        param_bf16: torch.Tensor, remainder_i16: torch.Tensor
    ) -> torch.Tensor:
        raw = remainder_i16.to(torch.int32) & 0xFFFF
        carry = raw >> 15
        lo15 = raw & 0x7FFF
        hi = ((param_bf16.view(torch.int16).to(torch.int32) & 0xFFFF) - carry) & 0xFFFF
        return ((hi << 16) | (lo15 << 1)).to(torch.int32).view(torch.float32)

    @pytest.mark.parametrize(
        "param_dtype,master_weights,store_remainders,capturable",
        [
            (torch.bfloat16, False, False, False),
            (torch.bfloat16, True, False, False),
            (torch.bfloat16, True, True, False),
            (torch.bfloat16, False, False, True),
            (torch.bfloat16, True, False, True),
            (torch.float16, False, False, False),
            (torch.float16, True, False, False),
            (torch.float16, False, False, True),
            (torch.float16, True, False, True),
        ],
    )
    @pytest.mark.parametrize("init_val", [1.0, -1.0, 1.9921875, -1.9921875])
    def test_unbiased_sub_ulp_updates_all_modes(
        self, param_dtype, master_weights, store_remainders, capturable, init_val
    ):
        n = 262144
        # Sub-ULP for both BF16 (ULP=7.8125e-3 at 1.0) and FP16 (ULP=9.765625e-4 at 1.0).
        lr = 1e-4
        grad = torch.ones((n,), dtype=torch.float32, device="cuda")

        p_rtn = nn.Parameter(torch.full((n,), init_val, dtype=param_dtype, device="cuda"))
        p_sr = nn.Parameter(torch.full((n,), init_val, dtype=param_dtype, device="cuda"))
        p_ref = nn.Parameter(torch.full((n,), init_val, dtype=torch.float32, device="cuda"))

        common_kwargs = dict(
            lr=lr,
            weight_decay=0.0,
            master_weights=master_weights,
            capturable=capturable,
            use_decoupled_grad=True,
            store_param_remainders=store_remainders,
        )
        opt_rtn = te.optimizers.FusedAdam([p_rtn], stochastic_rounding=False, **common_kwargs)
        opt_sr = te.optimizers.FusedAdam([p_sr], stochastic_rounding=True, **common_kwargs)
        opt_ref = torch.optim.AdamW([p_ref], lr=lr, weight_decay=0.0)

        p_rtn.decoupled_grad = grad.clone()
        p_sr.decoupled_grad = grad.clone()
        p_ref.grad = grad.clone()

        torch.cuda.manual_seed(12345)
        opt_rtn.step()
        opt_sr.step()
        opt_ref.step()

        target = p_ref[0].item()
        # Sub-ULP update stalls completely under RTN.
        assert torch.all(p_rtn == torch.tensor(init_val, dtype=param_dtype, device="cuda"))
        # Stochastic rounding is unbiased across the population.
        assert abs(p_sr.float().mean().item() - target) < 3e-5
        if master_weights and store_remainders:
            reconstructed = self._reconstruct_sr_master(p_sr, opt_sr.state[p_sr]["master_param"])
            torch.testing.assert_close(reconstructed, p_ref, rtol=0.0, atol=5e-7)
        elif master_weights:
            master = opt_sr.state[p_sr]["master_param"]
            torch.testing.assert_close(master, p_ref, rtol=0.0, atol=1e-7)

    @pytest.mark.parametrize("param_dtype", [torch.bfloat16, torch.float16])
    @pytest.mark.parametrize("master_weights", [False, True])
    def test_capturable_cuda_graph_replay(self, param_dtype, master_weights):
        n = 131072
        lr = 1e-4
        torch.cuda.manual_seed(99)
        p = nn.Parameter(torch.ones((n,), dtype=param_dtype, device="cuda"))
        p.decoupled_grad = torch.ones((n,), dtype=torch.float32, device="cuda")
        opt = te.optimizers.FusedAdam(
            [p],
            lr=lr,
            weight_decay=0.0,
            master_weights=master_weights,
            capturable=True,
            use_decoupled_grad=True,
            stochastic_rounding=True,
        )
        # Warmup to initialize optimizer state before graph capture.
        opt.step()
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            opt.step()

        snapshots = []
        for _ in range(4):
            graph.replay()
            torch.cuda.synchronize()
            snapshots.append(p.detach().clone())

        # Each graph replay advances the CUDA Philox offset and produces distinct samples.
        for prev, curr in zip(snapshots, snapshots[1:]):
            assert not torch.equal(prev, curr)
        # Total of 5 steps (1 warmup + 4 replays) at lr=1e-4 from 1.0 -> target 0.9995.
        assert abs(snapshots[-1].float().mean().item() - (1.0 - 5 * lr)) < 5e-5

    @pytest.mark.parametrize("param_dtype", [torch.bfloat16, torch.float16])
    @pytest.mark.parametrize("master_weights", [False, True])
    def test_mixed_16bit_and_fp32_params(self, param_dtype, master_weights):
        n = 131072
        lr = 1e-4
        torch.cuda.manual_seed(314)
        p_16 = nn.Parameter(torch.ones((n,), dtype=param_dtype, device="cuda"))
        p_fp32 = nn.Parameter(torch.ones((1024,), dtype=torch.float32, device="cuda"))
        ref_fp32 = nn.Parameter(torch.ones((1024,), dtype=torch.float32, device="cuda"))

        opt = te.optimizers.FusedAdam(
            [p_16, p_fp32],
            lr=lr,
            weight_decay=0.0,
            master_weights=master_weights,
            use_decoupled_grad=True,
            stochastic_rounding=True,
        )
        ref_opt = torch.optim.AdamW([ref_fp32], lr=lr, weight_decay=0.0)

        p_16.decoupled_grad = torch.ones((n,), dtype=torch.float32, device="cuda")
        p_fp32.decoupled_grad = torch.ones((1024,), dtype=torch.float32, device="cuda")
        ref_fp32.grad = torch.ones((1024,), dtype=torch.float32, device="cuda")

        opt.step()
        ref_opt.step()
        assert abs(p_16.float().mean().item() - (1.0 - lr)) < 5e-5
        torch.testing.assert_close(p_fp32, ref_fp32, rtol=0.0, atol=1e-7)

    @pytest.mark.parametrize("store_remainders", [False, True])
    @pytest.mark.parametrize("moment_dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize("grad_dtype", [torch.float32, torch.bfloat16])
    def test_multi_step_and_checkpoint_roundtrip(self, store_remainders, moment_dtype, grad_dtype):
        torch.manual_seed(7)
        torch.cuda.manual_seed(7)
        # Include tensors spanning multiple chunks (>65536 elements) and multiple tensors.
        shapes = [(131073,), (2048,), (65536,), (37,)]
        model_params = [
            nn.Parameter(torch.randn(shape, dtype=torch.bfloat16, device="cuda"))
            for shape in shapes
        ]
        ref_params = [nn.Parameter(p.detach().clone().float()) for p in model_params]
        options = {"lr": 1e-3, "betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0.01}

        def make_opt(params):
            return te.optimizers.FusedAdam(
                params,
                master_weights=True,
                master_weight_dtype=torch.float32,
                exp_avg_dtype=moment_dtype,
                exp_avg_sq_dtype=moment_dtype,
                use_decoupled_grad=True,
                store_param_remainders=store_remainders,
                stochastic_rounding=True,
                **options,
            )

        tst_optim = make_opt(model_params)
        ref_optim = torch.optim.AdamW(ref_params, **options)

        def run_steps(num_steps):
            for _ in range(num_steps):
                for p_ref, p in zip(ref_params, model_params):
                    g = torch.randn_like(p_ref) * 0.1
                    p_ref.grad = g
                    p.decoupled_grad = g.to(grad_dtype)
                ref_optim.step()
                tst_optim.step()

        run_steps(5)
        saved = copy.deepcopy(tst_optim.state_dict())
        tst_optim = make_opt(model_params)
        tst_optim.load_state_dict(saved)
        run_steps(5)

        tol = 1e-5 if (moment_dtype == torch.float32 and grad_dtype == torch.float32) else 5e-3
        for p_ref, p in zip(ref_params, model_params):
            state_master = tst_optim.state[p]["master_param"]
            if store_remainders:
                assert state_master.dtype == torch.int16
                master = self._reconstruct_sr_master(p, state_master)
            else:
                assert state_master.dtype == torch.float32
                master = state_master
            torch.testing.assert_close(master, p_ref, rtol=tol, atol=tol)
            # Every BF16 param must be within 1 BF16 ULP of its master weight.
            bf16_err = (p.float() - master).abs()
            max_ulp = torch.ldexp(
                torch.ones_like(master), torch.frexp(master.abs().clamp(min=2**-126))[1] - 8
            )
            assert torch.all(bf16_err <= max_ulp * 1.001)

    @pytest.mark.parametrize(
        "param_dtype,store_remainders",
        [(torch.bfloat16, False), (torch.bfloat16, True), (torch.float16, False)],
    )
    def test_deterministic_seed(self, param_dtype, store_remainders):
        def run_once(seed):
            torch.cuda.manual_seed(seed)
            p = nn.Parameter(torch.ones(65536, dtype=param_dtype, device="cuda"))
            p.decoupled_grad = torch.full((65536,), 1.0, dtype=torch.float32, device="cuda")
            opt = te.optimizers.FusedAdam(
                [p],
                lr=1e-4,
                master_weights=True,
                use_decoupled_grad=True,
                store_param_remainders=store_remainders,
                stochastic_rounding=True,
            )
            opt.step()
            return p.detach().clone(), opt.state[p]["master_param"].detach().clone()

        p1, r1 = run_once(2026)
        p2, r2 = run_once(2026)
        p3, r3 = run_once(2027)
        assert torch.equal(p1, p2)
        assert torch.equal(r1, r2)
        assert not torch.equal(p1, p3)

    @pytest.mark.parametrize(
        "param_dtype,master_weights,store_remainders",
        [
            (torch.bfloat16, True, True),
            (torch.bfloat16, False, False),
            (torch.float16, True, False),
        ],
    )
    def test_unaligned_and_odd_sizes(self, param_dtype, master_weights, store_remainders):
        # Exercises full vectorized tiles + odd scalar tail (n=7000) and unaligned views ([1:4097]).
        torch.cuda.manual_seed(123)
        lr = 1e-4
        odd_p = nn.Parameter(torch.ones(7000, dtype=param_dtype, device="cuda"))
        odd_p.decoupled_grad = torch.ones(7000, dtype=torch.float32, device="cuda")

        base_buf = torch.ones(4098, dtype=param_dtype, device="cuda")
        unaligned_p = nn.Parameter(base_buf[1:4097])
        unaligned_p.decoupled_grad = torch.ones(4096, dtype=torch.float32, device="cuda")

        opt = te.optimizers.FusedAdam(
            [odd_p, unaligned_p],
            lr=lr,
            weight_decay=0.0,
            master_weights=master_weights,
            use_decoupled_grad=True,
            store_param_remainders=store_remainders,
            stochastic_rounding=True,
        )
        opt.step()

        expected = 1.0 - lr
        for p in (odd_p, unaligned_p):
            assert abs(p.float().mean().item() - expected) < 5e-4
            if store_remainders:
                rec = self._reconstruct_sr_master(p, opt.state[p]["master_param"])
                torch.testing.assert_close(
                    rec, torch.full_like(rec, expected), rtol=0.0, atol=2e-6
                )
            elif master_weights:
                master = opt.state[p]["master_param"]
                torch.testing.assert_close(
                    master, torch.full_like(master, expected), rtol=0.0, atol=1e-7
                )

    def test_fp16_subnormal_and_satfinite_edges(self):
        # Verify unbiased FP16 subnormal & underflow-to-zero SR plus satfinite saturation >= 65504.
        n = 262144
        fp16_max = torch.finfo(torch.float16).max  # 65504.0
        for target_val in (2**-20 + 2**-26, -(2**-20 + 2**-26), 2**-26, -(2**-26)):
            torch.cuda.manual_seed(42)
            p = nn.Parameter(torch.zeros((n,), dtype=torch.float16, device="cuda"))
            opt = te.optimizers.FusedAdam(
                [p],
                lr=0.0,
                weight_decay=0.0,
                master_weights=True,
                use_decoupled_grad=True,
                stochastic_rounding=True,
            )
            opt.update_param(p, torch.full((n,), target_val, dtype=torch.float32, device="cuda"))
            p.decoupled_grad = torch.ones((n,), dtype=torch.float32, device="cuda")
            opt.step()
            assert abs(p.float().mean().item() - target_val) < 1e-8

        # Values >= FP16_MAX (including 65504, 65520, 1e10) saturate to finite +/-65504.
        edges = torch.tensor(
            [
                65504.0,
                -65504.0,
                65520.0,
                -65520.0,
                1e10,
                -1e10,
                0.0,
                -0.0,
                float("inf"),
                float("-inf"),
                float("nan"),
            ],
            dtype=torch.float32,
            device="cuda",
        )
        p_edge = nn.Parameter(torch.zeros_like(edges, dtype=torch.float16))
        opt_edge = te.optimizers.FusedAdam(
            [p_edge],
            lr=0.0,
            weight_decay=0.0,
            master_weights=True,
            use_decoupled_grad=True,
            stochastic_rounding=True,
        )
        opt_edge.update_param(p_edge, edges)
        p_edge.decoupled_grad = torch.zeros_like(edges)
        opt_edge.step()
        assert torch.all(torch.isfinite(p_edge[:8]))
        assert torch.all(p_edge[0:6:2] == fp16_max)
        assert torch.all(p_edge[1:6:2] == -fp16_max)
        assert p_edge[6].view(torch.int16).item() == 0
        assert p_edge[7].view(torch.int16).item() == -32768  # -0.0 sign preserved
        assert torch.isnan(p_edge[8]) and torch.isnan(p_edge[9]) and torch.isnan(p_edge[10])

        # Genuine +/-Inf produced during FP32 Adam update is preserved (not clamped to +/-FP16_MAX).
        ovf_param = nn.Parameter(torch.zeros(2, dtype=torch.float16, device="cuda"))
        ovf_opt = te.optimizers.FusedAdam(
            [ovf_param],
            lr=1e38,
            weight_decay=0.0,
            master_weights=True,
            use_decoupled_grad=True,
            stochastic_rounding=True,
        )
        ovf_opt.update_param(
            ovf_param, torch.tensor([3.3e38, -3.3e38], dtype=torch.float32, device="cuda")
        )
        ovf_param.decoupled_grad = torch.tensor([-1.0, 1.0], dtype=torch.float32, device="cuda")
        ovf_opt.step()
        assert torch.isposinf(ovf_param[0]) and torch.isneginf(ovf_param[1])

    def test_bf16_satfinite_and_edge_values(self):
        param = nn.Parameter(torch.ones(16, dtype=torch.bfloat16, device="cuda"))
        opt = te.optimizers.FusedAdam(
            [param],
            lr=1e-3,
            weight_decay=0.0,
            master_weights=True,
            use_decoupled_grad=True,
            store_param_remainders=True,
            stochastic_rounding=True,
        )
        flt_max = torch.finfo(torch.float32).max
        bf16_max = torch.finfo(torch.bfloat16).max
        source = torch.tensor(
            [
                1.00390625,
                1.01171875,
                -1.00390625,
                -1.01171875,
                0.0,
                -0.0,
                2**-130,
                -(2**-130),
                1.001,
                -1.001,
                flt_max,
                -flt_max,
                float("inf"),
                float("-inf"),
                float("nan"),
                3.1415927,
            ],
            dtype=torch.float32,
            device="cuda",
        )
        opt.update_param(param, source)
        rem = opt.state[param]["master_param"]
        restored = self._reconstruct_sr_master(param, rem)
        # Exact round-trip for even-bit0 values and <= 1 FP32 ULP for odd-bit0 values.
        finite_mask = torch.isfinite(source)
        torch.testing.assert_close(
            restored[finite_mask], source[finite_mask], rtol=2**-22, atol=2**-148
        )
        # Finite values above BF16_MAX (including +/-FLT_MAX) saturate param to finite +/-BF16_MAX.
        assert torch.all(torch.isfinite(param[finite_mask]))
        assert param[10].item() == bf16_max
        assert param[11].item() == -bf16_max
        assert torch.isposinf(restored[12]) and torch.isposinf(param[12])
        assert torch.isneginf(restored[13]) and torch.isneginf(param[13])
        assert torch.isnan(restored[14]) and torch.isnan(param[14])
        # Verify sign of -0.0 preserved.
        assert restored[5].view(torch.int32).item() == -2147483648

        # Follow-up optimizer step updates finite params cleanly and propagates non-finite NaNs
        # without wrapping carry bits or producing spurious finite values.
        param.decoupled_grad = torch.where(
            finite_mask, torch.full_like(source, 0.125), torch.zeros_like(source)
        )
        opt.step()
        rem_after = opt.state[param]["master_param"]
        restored_after = self._reconstruct_sr_master(param, rem_after)
        assert torch.all(torch.isfinite(restored_after[:12]))
        assert torch.all(torch.isfinite(param[:12]))
        assert torch.all(torch.isnan(restored_after[12:15]))
        assert torch.all(torch.isnan(param[12:15]))
        assert torch.all(rem_after[12:15] == 0)

        # Finite values in (BF16_MAX, FLT_MAX] (e.g. 0x7F7F4000 / 0xFF7F4000) must saturate
        # model-visible BF16 params to +/-BF16_MAX rather than stochastically overflowing to Inf,
        # across both remainder and full-master SR paths.
        near_max_bits = torch.tensor(
            [0x7F7F4000, 0xFF7F4000 - (1 << 32)] * 32768, dtype=torch.int32, device="cuda"
        )
        near_max_fp32 = near_max_bits.view(torch.float32)
        for store_rem in (True, False):
            sat_param = nn.Parameter(torch.empty_like(near_max_fp32, dtype=torch.bfloat16))
            sat_opt = te.optimizers.FusedAdam(
                [sat_param],
                lr=0.0,
                weight_decay=0.0,
                master_weights=True,
                use_decoupled_grad=True,
                store_param_remainders=store_rem,
                stochastic_rounding=True,
            )
            sat_opt.update_param(sat_param, near_max_fp32)
            sat_param.decoupled_grad = torch.ones_like(near_max_fp32)
            sat_opt.step()
            assert torch.all(torch.isfinite(sat_param))
            assert torch.all(sat_param[0::2] == bf16_max)
            assert torch.all(sat_param[1::2] == -bf16_max)
            if store_rem:
                sat_restored = self._reconstruct_sr_master(
                    sat_param, sat_opt.state[sat_param]["master_param"]
                )
            else:
                sat_restored = sat_opt.state[sat_param]["master_param"]
            torch.testing.assert_close(sat_restored, near_max_fp32, rtol=0.0, atol=0.0)

        # Verify CUDA kernel +/-Inf output path directly via finite overflow (no 0*inf NaN).
        for store_rem in (True, False):
            ovf_param = nn.Parameter(
                torch.tensor([3.3e38, -3.3e38], dtype=torch.bfloat16, device="cuda")
            )
            ovf_opt = te.optimizers.FusedAdam(
                [ovf_param],
                lr=1e38,
                weight_decay=0.0,
                master_weights=True,
                use_decoupled_grad=True,
                store_param_remainders=store_rem,
                stochastic_rounding=True,
            )
            ovf_param.decoupled_grad = torch.tensor([-1.0, 1.0], dtype=torch.float32, device="cuda")
            ovf_opt.step()
            assert torch.isposinf(ovf_param[0]) and torch.isneginf(ovf_param[1])
            if store_rem:
                ovf_rem = ovf_opt.state[ovf_param]["master_param"]
                ovf_restored = self._reconstruct_sr_master(ovf_param, ovf_rem)
                assert torch.isposinf(ovf_restored[0]) and torch.isneginf(ovf_restored[1])
                assert torch.all(ovf_rem == 0)
