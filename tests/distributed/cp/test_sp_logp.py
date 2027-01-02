# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Sequence-parallel wrapper tests for fused logp (issue #110)."""

from __future__ import annotations

import queue
import tempfile
import time
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rl_engine.reference.definitions import masked_mean, sp_masked_mean
from rl_engine.reference.logprob.logp import NativeLogpOp
from rl_engine.reference.logprob.sp import SPLogpOp

NUM_SEQUENCES = 4
PADDED_SEQ_LEN = 24
VOCAB = 64
SEED = 20261228

_SPAWN_TIMEOUT_S = 180
_MEMORY_FRACTION = 0.02


def _bits(tensor: torch.Tensor) -> list[int]:
    view_dtype = {
        torch.float32: torch.int32,
        torch.bfloat16: torch.int16,
        torch.float16: torch.int16,
    }[tensor.dtype]
    return tensor.detach().cpu().contiguous().view(view_dtype).reshape(-1).tolist()


def _scalar_bits(tensor: torch.Tensor) -> int:
    return int(_bits(tensor.float())[0])


def _sp_logp_problem(*, device: str | torch.device, dtype: torch.dtype) -> dict[str, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(SEED)
    logits = torch.randn(
        NUM_SEQUENCES, PADDED_SEQ_LEN, VOCAB, generator=gen, dtype=torch.float32
    ).to(device=device, dtype=dtype)
    ids = torch.randint(
        0, VOCAB, (NUM_SEQUENCES, PADDED_SEQ_LEN), generator=gen, dtype=torch.long
    ).to(device=device)
    mask = (torch.rand(NUM_SEQUENCES, PADDED_SEQ_LEN, generator=gen) > 0.25).to(device=device)
    return {"logits": logits, "ids": ids, "mask": mask}


def _shared_weight_problem(device: str | torch.device) -> tuple[torch.Tensor, ...]:
    hidden_dim = 8
    gen = torch.Generator(device="cpu").manual_seed(123)
    x_full = torch.randn(
        NUM_SEQUENCES, PADDED_SEQ_LEN, hidden_dim, generator=gen, dtype=torch.float32
    ).to(device=device)
    w_init = torch.randn(hidden_dim, VOCAB, generator=gen, dtype=torch.float32).to(device=device)
    ids_full = torch.randint(
        0, VOCAB, (NUM_SEQUENCES, PADDED_SEQ_LEN), generator=gen, dtype=torch.long
    ).to(device=device)
    mask_full = (torch.rand(NUM_SEQUENCES, PADDED_SEQ_LEN, generator=gen) > 0.25).to(device=device)
    return x_full, w_init, ids_full, mask_full


def _construct_backend(name: str):
    if name == "native":
        return NativeLogpOp()
    if name == "triton":
        from rl_engine.backends.shared.triton.logprob.logp import TritonLogpOp

        return TritonLogpOp()
    if name == "cuda":
        from rl_engine.backends.cuda.logprob.logp import FusedLogpGenericOp

        return FusedLogpGenericOp()
    raise ValueError(f"unknown fused logp backend {name!r}")


def _backend_skip_reason(name: str) -> str | None:
    if name == "native":
        return None
    try:
        _construct_backend(name)
    except ImportError as exc:  # pragma: no cover - optional deps are host dependent
        return f"{name} fused logp backend unavailable: {type(exc).__name__}: {exc}"
    except RuntimeError as exc:
        # FusedLogpGenericOp reports a missing compiled extension with this exact reason.
        if "fused_logp" in str(exc) and "unavailable" in str(exc):
            return f"{name} fused logp backend unavailable: {type(exc).__name__}: {exc}"
        raise
    return None


def _single_process_reference(
    backend_name: str, device: torch.device, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    data = _sp_logp_problem(device=device, dtype=dtype)
    logits = data["logits"].clone().requires_grad_(True)
    op = _construct_backend(backend_name)
    logp = op(logits, data["ids"])
    loss = masked_mean(logp, data["mask"])
    loss.backward()
    assert logits.grad is not None
    return logp.detach(), loss.detach(), logits.grad.detach()


def _gloo_ready() -> bool:
    return bool(dist.is_available() and dist.is_gloo_available())


def _nccl_gpus_ready(count: int) -> bool:
    if not dist.is_available() or not dist.is_nccl_available():
        return False
    try:
        return torch.cuda.device_count() >= count
    except Exception:  # pragma: no cover
        return False


def _requires_gloo():
    return pytest.mark.skipif(not _gloo_ready(), reason="torch.distributed gloo is unavailable")


def _requires_nccl_gpus(count: int):
    return pytest.mark.skipif(
        not _nccl_gpus_ready(count),
        reason=f"needs {count} CUDA devices with NCCL for a real {count}-rank NCCL check",
    )


def _sp_worker(
    rank: int,
    world_size: int,
    dist_backend: str,
    init_method: str,
    result_queue,
    fn_name: str,
    case_args: tuple,
):
    payload: dict = {"rank": rank}
    try:
        device = torch.device("cpu")
        if dist_backend == "nccl":
            device_index = rank % torch.cuda.device_count()
            torch.cuda.set_device(device_index)
            torch.cuda.set_per_process_memory_fraction(_MEMORY_FRACTION, device_index)
            device = torch.device("cuda", device_index)
        dist.init_process_group(
            backend=dist_backend, init_method=init_method, world_size=world_size, rank=rank
        )
        group = dist.new_group(ranks=list(range(world_size)))

        if fn_name == "forward_backward":
            backend_name, bounds, dtype_name, wrapper_bounds = case_args
            dtype = torch.float32 if dtype_name == "fp32" else torch.bfloat16
            data = _sp_logp_problem(device=device, dtype=dtype)
            start, end = bounds[rank]
            op = _construct_backend(backend_name)
            wrapper = SPLogpOp(op, sp_group=group, token_shard_bounds=wrapper_bounds, seq_dim=-2)
            local_logits = data["logits"][:, start:end].clone().requires_grad_(True)
            local_ids = data["ids"][:, start:end].clone()
            local_mask = data["mask"][:, start:end].clone()
            logp = wrapper(local_logits, local_ids)
            loss = sp_masked_mean(
                logp, local_mask, sp_group=group, token_shard_bounds=wrapper_bounds, seq_dim=1
            )
            loss.backward()
            assert local_logits.grad is not None
            payload.update(
                ok=True,
                start=start,
                end=end,
                logp_shape=list(logp.shape),
                logp_bits=_bits(logp),
                loss_bits=_scalar_bits(loss),
                grad_bits=_bits(local_logits.grad),
            )
        elif fn_name == "validation_errors":
            mode, bounds = case_args
            data = _sp_logp_problem(device=device, dtype=torch.float32)
            start, end = bounds[rank]
            local_logits = data["logits"][:, start:end].clone()
            local_ids = data["ids"][:, start:end].clone()
            raised = False
            error = ""
            try:
                if mode == "non_contiguous_bounds":
                    SPLogpOp(
                        NativeLogpOp(),
                        sp_group=group,
                        token_shard_bounds=((0, 12), (13, 24)),
                    )
                elif mode == "length_mismatch":
                    bounds_arg = ((0, 12), (12, 25)) if rank == 1 else bounds
                    wrapper = SPLogpOp(
                        NativeLogpOp(), sp_group=group, token_shard_bounds=bounds_arg
                    )
                    wrapper(local_logits, local_ids)
                elif mode == "seq_dim_vocab":
                    wrapper = SPLogpOp(
                        NativeLogpOp(), sp_group=group, token_shard_bounds=bounds, seq_dim=-1
                    )
                    wrapper(local_logits, local_ids)
                else:
                    raise AssertionError(f"unknown validation mode {mode!r}")
            except ValueError as exc:
                raised = True
                error = str(exc)
            payload.update(ok=True, raised=raised, error=error)
        elif fn_name == "shared_weight_grad":
            (bounds,) = case_args
            x_full, w_init, ids_full, mask_full = _shared_weight_problem(device=device)
            start, end = bounds[rank]
            w = w_init.clone().requires_grad_(True)
            logits = x_full[:, start:end] @ w
            wrapper = SPLogpOp(
                NativeLogpOp(), sp_group=group, token_shard_bounds=bounds, seq_dim=-2
            )
            logp = wrapper(logits, ids_full[:, start:end].clone())
            loss = sp_masked_mean(
                logp,
                mask_full[:, start:end].clone(),
                sp_group=group,
                token_shard_bounds=bounds,
                seq_dim=1,
            )
            loss.backward()
            assert w.grad is not None
            payload.update(
                ok=True,
                start=start,
                end=end,
                logp_bits=_bits(logp),
                loss_bits=_scalar_bits(loss),
                w_grad=w.grad.detach().reshape(-1).float().cpu().tolist(),
            )
        else:
            raise AssertionError(f"unknown fn_name {fn_name!r}")
    except Exception as exc:
        payload["ok"] = False
        payload["error_type"] = type(exc).__name__
        payload["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        try:
            if dist.is_initialized():
                dist.destroy_process_group()
        except Exception:  # pragma: no cover
            pass
        result_queue.put(payload)


def _run_ranks(dist_backend: str, world_size: int, fn_name: str, case_args: tuple):
    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue()
    with tempfile.TemporaryDirectory(prefix=f"rlk_sp_logp_{dist_backend}_") as tmpdir:
        init_method = (Path(tmpdir) / "rendezvous").resolve().as_uri()
        procs = [
            ctx.Process(
                target=_sp_worker,
                args=(
                    rank,
                    world_size,
                    dist_backend,
                    init_method,
                    result_queue,
                    fn_name,
                    case_args,
                ),
            )
            for rank in range(world_size)
        ]
        for proc in procs:
            proc.start()

        results: list[dict] = []
        deadline = time.monotonic() + _SPAWN_TIMEOUT_S
        try:
            while len(results) < world_size:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"{world_size}-rank {dist_backend} SP logp worker timed out "
                        f"({len(results)}/{world_size} results, exit codes "
                        f"{[proc.exitcode for proc in procs]})"
                    )
                try:
                    results.append(result_queue.get(timeout=min(5.0, remaining)))
                except queue.Empty:
                    if all(proc.exitcode is not None for proc in procs):
                        # Allow the queue feeder thread a brief grace period for the last payload.
                        try:
                            results.append(result_queue.get(timeout=1.0))
                        except queue.Empty:
                            raise RuntimeError(
                                f"{world_size}-rank {dist_backend} SP logp worker exited "
                                f"without results: exit codes {[proc.exitcode for proc in procs]}"
                            ) from None
        finally:
            for proc in procs:
                proc.join(timeout=30)
                if proc.is_alive():
                    proc.kill()
            result_queue.close()
    results.sort(key=lambda item: item["rank"])
    return results


class TestSPLogpOpUnit:
    @pytest.mark.parametrize(
        ("logits_shape", "ids_shape", "seq_dim"),
        [
            ((4, 6, 16), (4, 6), -2),
            ((6, 16), (6,), -2),
            ((2, 3, 5, 12), (2, 3, 5), 2),
        ],
    )
    def test_passthrough_without_group_matches_native_op_bitwise(
        self, logits_shape, ids_shape, seq_dim
    ):
        gen = torch.Generator().manual_seed(7)
        vocab = logits_shape[-1]
        logits = torch.randn(*logits_shape, generator=gen, dtype=torch.float32)
        ids = torch.randint(0, vocab, ids_shape, generator=gen, dtype=torch.long)
        reference = NativeLogpOp()(logits, ids)
        wrapper = SPLogpOp(NativeLogpOp(), seq_dim=seq_dim)
        got = wrapper(logits, ids)
        assert got.shape == reference.shape
        assert got.dtype == reference.dtype
        assert _bits(got) == _bits(reference)
        assert _bits(wrapper.forward(logits, ids)) == _bits(reference)
        assert _bits(wrapper.apply(logits, ids)) == _bits(reference)

    def test_rejects_bounds_without_sp_group(self):
        bounds = ((0, 12), (12, 24))
        with pytest.raises(ValueError, match="token_shard_bounds requires a non-None sp_group"):
            SPLogpOp(NativeLogpOp(), token_shard_bounds=bounds)

    def test_rejects_uninitialized_dist_group(self, monkeypatch):
        monkeypatch.setattr(dist, "is_available", lambda: False)
        with pytest.raises(RuntimeError, match="torch.distributed"):
            SPLogpOp(NativeLogpOp(), sp_group=object())

    @pytest.mark.parametrize("bad_seq_dim", [True, 1.5, "seq"])
    def test_rejects_non_integer_seq_dim(self, bad_seq_dim):
        with pytest.raises(ValueError, match="seq_dim must be an integer"):
            SPLogpOp(NativeLogpOp(), seq_dim=bad_seq_dim)

    def test_rejects_non_callable_op(self):
        with pytest.raises(TypeError, match="callable"):
            SPLogpOp(object())

    def test_rejects_shape_mismatch_and_vocab_seq_dim(self):
        logits = torch.randn(4, 6, 10)
        ids = torch.zeros(4, 6, dtype=torch.long)
        with pytest.raises(ValueError, match="logits leading shape"):
            SPLogpOp(NativeLogpOp())(logits, torch.zeros(4, 5, dtype=torch.long))
        with pytest.raises(ValueError, match="indexes the vocabulary dimension"):
            SPLogpOp(NativeLogpOp(), seq_dim=-1)(logits, ids)
        with pytest.raises(ValueError, match="seq_dim=5 is out of bounds"):
            SPLogpOp(NativeLogpOp(), seq_dim=5)(logits, ids)


@_requires_gloo()
class TestSPLogpOpGloo:
    @pytest.mark.parametrize("dtype_name", ["fp32", "bf16"])
    @pytest.mark.parametrize(
        ("token_bounds", "wrapper_bounds"),
        [
            pytest.param(((0, 12), (12, 24)), ((0, 12), (12, 24)), id="even"),
            pytest.param(((0, 7), (7, 24)), ((0, 7), (7, 24)), id="uneven"),
            pytest.param(((0, 7), (7, 24)), None, id="uneven-inferred"),
        ],
    )
    def test_gloo_sp2_forward_backward_matches_single_process_bitwise(
        self, token_bounds, wrapper_bounds, dtype_name
    ):
        dtype = torch.float32 if dtype_name == "fp32" else torch.bfloat16
        ref_logp, ref_loss, ref_grad = _single_process_reference(
            "native", torch.device("cpu"), dtype
        )
        results = _run_ranks(
            "gloo",
            2,
            "forward_backward",
            ("native", token_bounds, dtype_name, wrapper_bounds),
        )
        assert len(results) == 2
        for item in results:
            assert item["ok"], item.get("error")
            start, end = item["start"], item["end"]
            assert item["logp_shape"] == [NUM_SEQUENCES, end - start]
            assert item["logp_bits"] == _bits(ref_logp[:, start:end])
            assert item["loss_bits"] == _scalar_bits(ref_loss)
            assert item["grad_bits"] == _bits(ref_grad[:, start:end])

    @pytest.mark.parametrize(
        ("mode", "expected_substr"),
        [
            ("non_contiguous_bounds", "must be contiguous from 0"),
            ("length_mismatch", "does not match token_shard_bounds[1] length 13"),
            ("seq_dim_vocab", "indexes the vocabulary dimension"),
        ],
    )
    def test_gloo_sp2_local_validation(self, mode, expected_substr):
        bounds = ((0, 12), (12, 24))
        results = _run_ranks("gloo", 2, "validation_errors", (mode, bounds))
        assert len(results) == 2
        for item in results:
            assert item["ok"], item.get("error")
            if mode == "length_mismatch" and item["rank"] == 0:
                assert not item["raised"]
            else:
                assert item["raised"]
                assert expected_substr in item["error"]


@_requires_nccl_gpus(2)
class TestSPLogpOpNCCL2:
    @pytest.mark.parametrize("backend_name", ["native", "triton", "cuda"])
    @pytest.mark.parametrize("dtype_name", ["fp32", "bf16"])
    @pytest.mark.parametrize(
        "token_bounds",
        [
            pytest.param(((0, 12), (12, 24)), id="even"),
            pytest.param(((0, 7), (7, 24)), id="uneven"),
        ],
    )
    def test_nccl_sp2_matches_single_gpu_bitwise(self, backend_name, dtype_name, token_bounds):
        skip_reason = _backend_skip_reason(backend_name)
        if skip_reason is not None:
            pytest.skip(skip_reason)
        dtype = torch.float32 if dtype_name == "fp32" else torch.bfloat16
        device = torch.device("cuda", 0)
        ref_logp, ref_loss, ref_grad = _single_process_reference(backend_name, device, dtype)
        results = _run_ranks(
            "nccl",
            2,
            "forward_backward",
            (backend_name, token_bounds, dtype_name, token_bounds),
        )
        assert len(results) == 2
        for item in results:
            assert item["ok"], item.get("error")
            start, end = item["start"], item["end"]
            assert item["logp_shape"] == [NUM_SEQUENCES, end - start]
            assert item["logp_bits"] == _bits(ref_logp[:, start:end])
            assert item["loss_bits"] == _scalar_bits(ref_loss)
            assert item["grad_bits"] == _bits(ref_grad[:, start:end])

    def test_nccl_sp2_shared_weight_grad_sum_contract(self):
        bounds = ((0, 7), (7, 24))
        device = torch.device("cuda", 0)
        x_full, w_init, ids_full, mask_full = _shared_weight_problem(device=device)

        # Independent full-batch reference for the parameter-gradient SUM tolerance contract.
        w_ref = w_init.clone().requires_grad_(True)
        loss_full_ref = masked_mean(NativeLogpOp()(x_full @ w_ref, ids_full), mask_full)
        loss_full_ref.backward()
        assert w_ref.grad is not None

        # The bitwise checks use per-shard GEMM shapes matching the workers, because GEMM
        # kernel selection can depend on M even though SPLogpOp itself is strictly row-local.
        local_ref_logps = [
            NativeLogpOp()(x_full[:, start:end] @ w_init, ids_full[:, start:end])
            for start, end in bounds
        ]
        ref_logp = torch.cat(local_ref_logps, dim=1)
        ref_loss = masked_mean(ref_logp, mask_full)

        results = _run_ranks("nccl", 2, "shared_weight_grad", (bounds,))
        assert len(results) == 2
        for item in results:
            assert item["ok"], item.get("error")
            start, end = item["start"], item["end"]
            assert item["logp_bits"] == _bits(ref_logp.detach()[:, start:end])
            assert item["loss_bits"] == _scalar_bits(ref_loss.detach())

        summed_w_grad = torch.tensor(results[0]["w_grad"], dtype=torch.float32) + torch.tensor(
            results[1]["w_grad"], dtype=torch.float32
        )
        # Cross-shard parameter-gradient summation changes the fp32 reduction order, so this
        # contract is a tolerance check rather than a raw-bit comparison.
        assert torch.allclose(
            summed_w_grad, w_ref.grad.detach().reshape(-1).cpu(), atol=1e-6, rtol=1e-6
        )


@_requires_nccl_gpus(4)
class TestSPLogpOpNCCL4:
    def test_nccl_sp4_matches_single_gpu_bitwise(self):
        bounds = ((0, 6), (6, 12), (12, 18), (18, 24))
        device = torch.device("cuda", 0)
        ref_logp, ref_loss, ref_grad = _single_process_reference("native", device, torch.float32)
        results = _run_ranks("nccl", 4, "forward_backward", ("native", bounds, "fp32", bounds))
        assert len(results) == 4
        for item in results:
            assert item["ok"], item.get("error")
            start, end = item["start"], item["end"]
            assert item["logp_shape"] == [NUM_SEQUENCES, end - start]
            assert item["logp_bits"] == _bits(ref_logp[:, start:end])
            assert item["loss_bits"] == _scalar_bits(ref_loss)
            assert item["grad_bits"] == _bits(ref_grad[:, start:end])
