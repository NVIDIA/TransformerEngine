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


def _make_fused_optimizer(name, params, **kwargs):
    if name == "sgd":
        return te.optimizers.FusedSGD(params, lr=0.1, momentum=0.9, **kwargs)
    return te.optimizers.FusedAdam(params, lr=0.1, **kwargs)


class TestFusedOptimizerMemoryLayout:

    @pytest.mark.parametrize("optimizer", ["adam", "sgd"])
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
    def test_non_contiguous_param(self, optimizer, dtype):
        fused = torch.ones(16, 48, device="cuda", dtype=dtype)
        param = nn.Parameter(fused[:, :16])
        param.grad = torch.ones_like(param)
        # A valid parameter of the same group must not be updated either
        other = nn.Parameter(torch.ones(16, 16, device="cuda", dtype=dtype))
        other.grad = torch.ones_like(other)

        with pytest.raises(ValueError, match="non-contiguous"):
            _make_fused_optimizer(optimizer, [other, param]).step()

        torch.testing.assert_close(fused, torch.ones_like(fused), rtol=0, atol=0)
        torch.testing.assert_close(other, torch.ones_like(other), rtol=0, atol=0)

    def test_rejected_sgd_step_keeps_first_run(self):
        """A rejected step must not create momentum buffers that skew the retry."""
        param = nn.Parameter(torch.ones(16, 16, device="cuda"))
        bad_grad = torch.ones(16, 48, device="cuda")[:, :16]
        param.grad = bad_grad
        optim = te.optimizers.FusedSGD([param], lr=0.1, momentum=0.9, dampening=0.5)

        with pytest.raises(ValueError, match="non-contiguous"):
            optim.step()
        assert "momentum_buffer" not in optim.state[param]

        param.grad = bad_grad.contiguous()
        optim.step()
        # First step uses the gradient unchanged, not scaled by (1 - dampening)
        torch.testing.assert_close(param, torch.full_like(param, 0.9))

    @pytest.mark.parametrize("optimizer", ["adam", "sgd"])
    def test_non_contiguous_grad(self, optimizer):
        param = nn.Parameter(torch.ones(16, 16, device="cuda"))
        param.grad = torch.ones(16, 48, device="cuda")[:, :16]

        with pytest.raises(ValueError, match="non-contiguous"):
            _make_fused_optimizer(optimizer, [param]).step()

        torch.testing.assert_close(param, torch.ones_like(param), rtol=0, atol=0)

    @pytest.mark.parametrize(
        "optimizer, state_name",
        [("adam", "exp_avg"), ("adam", "exp_avg_sq"), ("sgd", "momentum_buffer")],
    )
    def test_non_contiguous_state(self, optimizer, state_name):
        param = nn.Parameter(torch.ones(16, 16, device="cuda"))
        param.grad = torch.ones_like(param)
        optim = _make_fused_optimizer(optimizer, [param])
        optim.step()

        fused = torch.zeros(16, 48, device="cuda")
        optim.state[param][state_name] = fused[:, :16]
        with pytest.raises(ValueError, match="non-contiguous"):
            optim.step()

        torch.testing.assert_close(fused, torch.zeros_like(fused), rtol=0, atol=0)

    def test_non_contiguous_master_param(self):
        param = nn.Parameter(torch.ones(16, 16, device="cuda", dtype=torch.bfloat16))
        param.grad = torch.ones_like(param)
        optim = _make_fused_optimizer("adam", [param], master_weights=True)
        optim.step()

        fused = torch.ones(16, 48, device="cuda")
        optim.state[param]["master_param"] = fused[:, :16]
        with pytest.raises(ValueError, match="non-contiguous"):
            optim.step()

        torch.testing.assert_close(fused, torch.ones_like(fused), rtol=0, atol=0)

    @pytest.mark.parametrize("optimizer", ["adam", "sgd"])
    def test_shared_dense_layout(self, optimizer):
        """Non-contiguous tensors that share a dense layout are updated correctly."""
        torch.manual_seed(1234)
        init = torch.rand(2, 3, 4, 5, device="cuda").to(memory_format=torch.channels_last)
        ref_param = nn.Parameter(init.contiguous())
        tst_param = nn.Parameter(init.clone(memory_format=torch.preserve_format))
        assert not tst_param.is_contiguous()

        if optimizer == "sgd":
            ref_optim = torch.optim.SGD([ref_param], lr=0.1, momentum=0.9)
        else:
            ref_optim = torch.optim.AdamW([ref_param], lr=0.1, weight_decay=0.0)
        tst_optim = _make_fused_optimizer(optimizer, [tst_param])

        for _ in range(3):
            grad = torch.rand_like(init)
            ref_param.grad = grad.contiguous()
            tst_param.grad = grad
            ref_optim.step()
            tst_optim.step()

        torch.testing.assert_close(tst_param.contiguous(), ref_param)

    @pytest.mark.skipif(not fp8_available, reason=reason_for_no_fp8)
    def test_shared_dense_layout_fp8_states(self):
        """FP8 states are stored contiguously, which a channels_last parameter must accept."""
        torch.manual_seed(1234)
        init = torch.rand(2, 3, 4, 5, device="cuda")
        ref_param = nn.Parameter(init.clone())
        tst_param = nn.Parameter(init.to(memory_format=torch.channels_last))
        state_dtypes = {"exp_avg_dtype": torch.uint8, "exp_avg_sq_dtype": torch.uint8}
        ref_optim = _make_fused_optimizer("adam", [ref_param], **state_dtypes)
        tst_optim = _make_fused_optimizer("adam", [tst_param], **state_dtypes)

        for _ in range(3):
            grad = torch.rand_like(init)
            ref_param.grad = grad
            tst_param.grad = grad.to(memory_format=torch.channels_last)
            ref_optim.step()
            tst_optim.step()

        torch.testing.assert_close(tst_param.contiguous(), ref_param)
        for name in ("exp_avg", "exp_avg_sq"):
            torch.testing.assert_close(
                tst_optim.get_unscaled_state(tst_param, name),
                ref_optim.get_unscaled_state(ref_param, name),
            )

    @pytest.mark.parametrize("optimizer", ["adam", "sgd"])
    def test_mismatched_dense_layout(self, optimizer):
        init = torch.ones(2, 3, 4, 5, device="cuda")
        param = nn.Parameter(init.to(memory_format=torch.channels_last))
        param.grad = torch.ones_like(init)

        with pytest.raises(ValueError, match="non-contiguous"):
            _make_fused_optimizer(optimizer, [param]).step()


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
