# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""CP owner-gradient scatter, stream epochs, and reduction contracts."""
import datetime
import gc

import pytest
import torch

tex = pytest.importorskip("transformer_engine_torch")


@pytest.fixture(scope="module")
def epoch_buffers():
    # Epoch counters in the primitive are keyed by address. Keep test buffers
    # alive across cases so allocator reuse cannot introduce a stale counter.
    return []


@pytest.mark.parametrize("cp_size", [2, 4, 8])
@pytest.mark.parametrize("rank", [0, 1])
def test_cp_global_grad_return_slots(cp_size, rank, epoch_buffers):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if not hasattr(tex, "nvshmem_cp_global_grad_return_execute"):
        pytest.fail("Build TE with the CP gradient-return patch")
    shape = (4, 1, 2, 8)
    key = torch.zeros(shape, device="cuda", dtype=torch.bfloat16)
    peers_k = [torch.full((cp_size, *shape), float(o + 1), device="cuda") for o in range(cp_size)]
    peers_v = [x * 3 for x in peers_k]
    # Pre-satisfy remote writers. This test checks placement and accumulation;
    # true peer publication and waits are tested by the multi-GPU gate.
    epochs = [torch.full((cp_size,), 2, device="cuda", dtype=torch.int32) for _ in range(cp_size)]
    epoch_buffers.extend(epochs)
    for step in range(2):
        gk = torch.arange(cp_size * key.numel(), device="cuda", dtype=torch.float32)
        gk = gk.reshape(cp_size * shape[0], *shape[1:]) + step
        gv = gk * 2
        expected_k = peers_k[rank].sum(0) - peers_k[rank][rank]
        expected_v = peers_v[rank].sum(0) - peers_v[rank][rank]
        half = shape[0] // 2
        slots_k = [
            torch.cat(
                (
                    gk[o * half : (o + 1) * half],
                    gk[(2 * cp_size - 1 - o) * half : (2 * cp_size - o) * half],
                )
            )
            for o in range(cp_size)
        ]
        slots_v = [x * 2 for x in slots_k]
        dk, dv = tex.nvshmem_cp_global_grad_return_execute(
            gk,
            gv,
            key,
            key,
            peers_k[rank],
            peers_v[rank],
            epochs[rank],
            peers_k,
            peers_v,
            epochs,
            cp_size,
            rank,
        )
        torch.cuda.synchronize()
        for owner in range(cp_size):
            torch.testing.assert_close(peers_k[owner][rank], slots_k[owner])
            torch.testing.assert_close(peers_v[owner][rank], slots_v[owner])
        torch.testing.assert_close(dk, (expected_k + slots_k[rank]).to(key.dtype))
        torch.testing.assert_close(dv, (expected_v + slots_v[rank]).to(key.dtype))


def _run_symmetric_grad_return(rank, cp_size, init_file):
    import torch.distributed as dist
    import torch.distributed._symmetric_memory as sym

    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo",
        init_method="file://" + init_file,
        rank=rank,
        world_size=cp_size,
        timeout=datetime.timedelta(seconds=45),
    )
    shape = (4, 1, 2, 8)
    device = torch.device("cuda", rank)
    key = torch.zeros(shape, device=device, dtype=torch.bfloat16)
    grad_key = sym.empty(cp_size, *shape, device=device, dtype=torch.float32).zero_()
    grad_value = sym.empty(cp_size, *shape, device=device, dtype=torch.float32).zero_()
    epochs = sym.empty(cp_size, device=device, dtype=torch.int32).zero_()
    torch.cuda.synchronize()
    handles = [sym.rendezvous(x, dist.group.WORLD) for x in (grad_key, grad_value, epochs)]
    peer_key = [handles[0].get_buffer(r, (cp_size, *shape), torch.float32) for r in range(cp_size)]
    peer_value = [
        handles[1].get_buffer(r, (cp_size, *shape), torch.float32) for r in range(cp_size)
    ]
    peer_epochs = [handles[2].get_buffer(r, (cp_size,), torch.int32) for r in range(cp_size)]
    for step in range(3):
        global_grad = torch.arange(cp_size * key.numel(), device=device, dtype=torch.float32)
        global_grad = global_grad.reshape(cp_size * shape[0], *shape[1:]) + rank * 1000 + step
        dist.barrier()
        dk, dv = tex.nvshmem_cp_global_grad_return_execute(
            global_grad,
            global_grad * 2,
            key,
            key,
            grad_key,
            grad_value,
            epochs,
            peer_key,
            peer_value,
            peer_epochs,
            cp_size,
            rank,
        )
        torch.cuda.synchronize()
        half = shape[0] // 2
        local = torch.cat(
            (
                global_grad[rank * half : (rank + 1) * half],
                global_grad[(2 * cp_size - 1 - rank) * half : (2 * cp_size - rank) * half],
            )
        )
        expected = local * cp_size + (sum(range(cp_size)) - rank * cp_size) * 1000
        torch.testing.assert_close(dk, expected.to(key.dtype))
        torch.testing.assert_close(dv, (expected * 2).to(key.dtype))
        # Finish every owner's reduction before a writer reuses its return slot.
        dist.barrier()
    # Release views and allocations while their device and group remain live.
    del peer_key, peer_value, peer_epochs, handles, grad_key, grad_value, epochs
    gc.collect()
    torch.cuda.synchronize()
    dist.barrier()
    dist.destroy_process_group()


@pytest.mark.parametrize("cp_size", [2, 4, 8])
def test_cp_global_grad_return_symmetric_peers(cp_size, tmp_path):
    if torch.cuda.device_count() < cp_size:
        pytest.skip(f"Requires {cp_size} CUDA devices")
    sym = pytest.importorskip("torch.distributed._symmetric_memory")
    if not hasattr(sym, "empty") or not hasattr(sym, "rendezvous"):
        pytest.skip("Requires PyTorch CUDA symmetric-memory allocation and rendezvous")
    torch.multiprocessing.spawn(
        _run_symmetric_grad_return,
        args=(cp_size, str(tmp_path / "rendezvous")),
        nprocs=cp_size,
        join=True,
    )
