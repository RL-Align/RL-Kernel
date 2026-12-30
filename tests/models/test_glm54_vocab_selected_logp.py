# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Qualification tests for GLM-5.4 final norm, LM head & vocab-parallel logp (RFC #1388 row 28)."""

from __future__ import annotations

import math
import queue
import tempfile
import traceback
from pathlib import Path

import pytest
import torch
import torch.multiprocessing as mp

from rl_engine.backends.cuda.logprob.vocab_parallel_logp import (
    CudaVocabParallelLogprobOp,
    native_tile_stats_available,
)
from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.contracts.operators.logprob import LogprobContractError
from rl_engine.models.glm_loop.vocab_logp import (
    GLM54_DEFAULT_NUM_VOCAB_TILES,
    GLM54_DEFAULT_PADDED_VOCAB,
    GLM54_EOS_TOKEN_IDS,
    GLM54_FINAL_RMSNORM_EPS,
    GLM54_HIDDEN_SIZE,
    GLM54_PAD_TOKEN_ID,
    GLM54_VOCAB_SIZE,
    _reduce_dx_tree,
    _validate_tp_dx_reduction,
    even_vocab_shard_bounds,
    glm54_final_norm_lm_head_logp,
    glm54_logprob_contract,
    glm54_vocab_logp_reference_fp64,
    shift_response_targets,
)

_SPAWN_TIMEOUT_S = 120


def _cuda_ready() -> bool:
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    try:
        import rl_engine._C as ext
    except ImportError:
        return False
    return bool(
        native_tile_stats_available()
        and hasattr(ext, "rmsnorm_forward")
        and hasattr(ext, "rmsnorm_backward_dx")
    )


def _requires_gpus(count: int):
    return pytest.mark.skipif(
        not _cuda_ready() or torch.cuda.device_count() < count,
        reason=f"requires {count} NVIDIA CUDA GPUs with compiled logprob/rmsnorm kernels",
    )


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    view_dtype = {
        torch.float32: torch.int32,
        torch.bfloat16: torch.int16,
        torch.float16: torch.int16,
    }[tensor.dtype]
    return tensor.contiguous().view(view_dtype)


def _assert_bytes(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert torch.isfinite(actual).all() and torch.isfinite(expected).all()
    assert torch.equal(_bits(actual), _bits(expected))


def _limit(op_class: str, dtype: torch.dtype, *, gradient: bool = False):
    return resolve_tolerance(
        load_contract(),
        judgment="gradient_accuracy" if gradient else "forward_accuracy",
        op_class=op_class,
        dtype=dtype,
    )


def test_glm54_shift_response_targets_eos_and_contract_cpu():
    """Verify shifted response alignment, first response target, real EOS IDs, and guards."""
    assert GLM54_PAD_TOKEN_ID == 154820
    assert GLM54_EOS_TOKEN_IDS == (154820, 154827, 154829)
    # Test all three actual GLM-5.4 EOS token IDs ([154820, 154827, 154829]) and pad ID (154820).
    for eos_id in GLM54_EOS_TOKEN_IDS:
        # Sequence: 3 prompt tokens [10, 20, 30], 3 response tokens [77440, 100, eos_id], 1 pad.
        token_ids = torch.tensor(
            [[10, 20, 30, 77440, 100, eos_id, GLM54_PAD_TOKEN_ID]], dtype=torch.long
        )
        response_mask = torch.tensor([[False, False, False, True, True, True, False]])

        targets, active = shift_response_targets(token_ids, response_mask)
        # Logit position 2 predicts the first response token (77440); position 4 predicts EOS.
        assert active.tolist() == [[False, False, True, True, True, False]]
        assert targets.tolist() == [[-100, -100, 77440, 100, eos_id, -100]]

    # Contract bounds divide GLM-5.4 unpadded (154,880) and padded (155,648) across TP 1/2/4/8.
    for vocab in (GLM54_VOCAB_SIZE, GLM54_DEFAULT_PADDED_VOCAB):
        assert vocab % GLM54_DEFAULT_NUM_VOCAB_TILES == 0
        for world in (1, 2, 4, 8):
            bounds = even_vocab_shard_bounds(vocab, world)
            assert len(bounds) == world
            assert bounds[0][0] == 0 and bounds[-1][1] == vocab

    # Out-of-range active target (padding column == 154,880) is rejected.
    bad_ids = token_ids.clone()
    bad_ids[0, 3] = GLM54_VOCAB_SIZE
    with pytest.raises(ValueError, match="active shifted targets"):
        shift_response_targets(bad_ids, response_mask)

    # Empty response mask is rejected.
    with pytest.raises(ValueError, match="zero active tokens"):
        shift_response_targets(token_ids, torch.zeros_like(response_mask))

    # Non-integer targets (e.g. float -0.5) and non-bool masks (e.g. int/float/NaN) are rejected.
    with pytest.raises(TypeError, match="integer tensor"):
        shift_response_targets(
            torch.tensor([[1.0, -0.5]], dtype=torch.float32),
            torch.tensor([[False, True]]),
        )
    with pytest.raises(TypeError, match="torch.bool"):
        glm54_logprob_contract(num_tokens=2, active_mask=torch.tensor([1, 0], dtype=torch.int64))
    with pytest.raises(TypeError, match="must be a bool"):
        glm54_logprob_contract(num_tokens=2, active_mask=[True, 2])
    with pytest.raises(TypeError, match="must be a bool"):
        glm54_logprob_contract(num_tokens=2, active_mask=[True, float("nan")])


def test_glm54_tp_dx_reduction_and_shard_bounds_guards_cpu(monkeypatch):
    """Fail closed on non-positive vocab, non-power-of-2/uneven TP splits, and group mismatch."""
    import torch.distributed as dist

    for bad_vocab in (0, -128):
        with pytest.raises(ValueError, match="padded_vocab_size must be > 0"):
            even_vocab_shard_bounds(bad_vocab, 2)

    t = torch.ones((2, 4), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="power-of-2"):
        _reduce_dx_tree([])
    with pytest.raises(ValueError, match="power-of-2"):
        _reduce_dx_tree([t, t, t])
    assert torch.equal(_reduce_dx_tree([t, t]), t + t)

    with pytest.raises(ValueError, match="power-of-2"):
        _validate_tp_dx_reduction(3, (64, 64, 64), None)
    with pytest.raises(ValueError, match="even vocab shard widths"):
        _validate_tp_dx_reduction(2, (64, 128), None)

    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)
    with pytest.raises(ValueError, match="tp_group world size"):
        _validate_tp_dx_reduction(4, (64, 64, 64, 64), None)
    _validate_tp_dx_reduction(2, (64, 64), None)


@_requires_gpus(1)
@pytest.mark.parametrize("padded_vocab", [GLM54_VOCAB_SIZE, GLM54_DEFAULT_PADDED_VOCAB])
def test_glm54_final_norm_lm_head_logp_vs_fp64_and_padding_isolation(padded_vocab):
    """Qualify full H=6,144, eps=1e-5, V=154,880 (and padded 155,648) forward & backward."""
    hidden = GLM54_HIDDEN_SIZE
    # 12 positions: 2 prompt (inactive), 9 active (shard boundaries + first response +
    # all 3 actual GLM-5.4 EOS token IDs 154820/154827/154829), 1 trailing pad (154820).
    token_ids = torch.tensor(
        [
            5,
            12,
            0,
            19359,
            19360,
            38720,
            77439,
            77440,
            *GLM54_EOS_TOKEN_IDS,
            GLM54_VOCAB_SIZE - 1,
            GLM54_PAD_TOKEN_ID,
        ],
        dtype=torch.long,
    )
    response_mask = torch.tensor(
        [False, False, False, True, True, True, True, True, True, True, True, True, False]
    )
    targets_cpu, active_cpu = shift_response_targets(token_ids, response_mask)
    targets = targets_cpu.cuda()
    active = active_cpu.cuda()
    num_tokens = targets.numel()

    g = torch.Generator(device="cuda").manual_seed(1388 + padded_vocab)
    x = torch.randn((num_tokens, hidden), device="cuda", generator=g).bfloat16()
    w_norm = (1.0 + 0.1 * torch.randn((hidden,), device="cuda", generator=g)).bfloat16()
    w_lm = (
        torch.randn((padded_vocab, hidden), device="cuda", generator=g) / math.sqrt(hidden)
    ).bfloat16()
    if padded_vocab > GLM54_VOCAB_SIZE:
        # Poison padding rows of LM head weight with large values; must have zero effect on output.
        w_lm[GLM54_VOCAB_SIZE:].fill_(50.0)

    contract = glm54_logprob_contract(
        num_tokens=num_tokens,
        active_mask=active_cpu,
        real_vocab_size=GLM54_VOCAB_SIZE,
        padded_vocab_size=padded_vocab,
        dtype="bf16",
    )

    x_req = x.clone().requires_grad_(True)
    wn_req = w_norm.clone().requires_grad_(True)
    logp, lse = glm54_final_norm_lm_head_logp(
        x_req,
        wn_req,
        w_lm,
        targets,
        contract=contract,
        eps=GLM54_FINAL_RMSNORM_EPS,
    )
    assert logp.dtype == torch.float32 and lse.dtype == torch.float32
    # Inactive prompt/padding positions have strictly zero logp; LSE stays finite on all rows.
    assert bool((logp[~active] == 0.0).all()) and bool(torch.isfinite(lse).all())

    # Scale grad_lp_x by sqrt(H) * 0.5 so RMS(dx) and RMS(dwn) sit near O(1),
    # and use O(1) grad_lp_w for LM-head weight gradient on active target rows.
    grad_lp_x = (
        torch.randn((num_tokens,), device="cuda", generator=g, dtype=torch.float32)
        * math.sqrt(hidden)
        * 0.5
    )
    grad_lp_w = torch.randn((num_tokens,), device="cuda", generator=g, dtype=torch.float32) * 1.5
    dx, dwn = torch.autograd.grad(logp, (x_req, wn_req), grad_lp_x, retain_graph=True)

    # Inactive-row LSE remains differentiable through RMSNorm (scaled so RMS(dwn_lse) ~ 0.5).
    grad_lse_inactive = torch.where(
        ~active,
        torch.full((num_tokens,), math.sqrt(hidden) * 10.0, device="cuda", dtype=torch.float32),
        torch.zeros((num_tokens,), device="cuda", dtype=torch.float32),
    )
    (dwn_lse_inactive,) = torch.autograd.grad(lse, (wn_req,), grad_lse_inactive)

    logp_cpu = logp.detach().cpu()
    lse_cpu = lse.detach().cpu()
    dx_cpu = dx.detach().cpu()
    dwn_cpu = dwn.detach().cpu()
    dwn_lse_inactive_cpu = dwn_lse_inactive.detach().cpu()
    del x_req, wn_req, logp, lse, dx, dwn, dwn_lse_inactive

    wlm_only = w_lm.clone().requires_grad_(True)
    logp_w, _ = glm54_final_norm_lm_head_logp(
        x,
        w_norm,
        wlm_only,
        targets,
        contract=contract,
        eps=GLM54_FINAL_RMSNORM_EPS,
    )
    (dwlm,) = torch.autograd.grad(logp_w, (wlm_only,), grad_lp_w)

    # Padding rows of LM head weight must receive strictly zero gradient.
    if padded_vocab > GLM54_VOCAB_SIZE:
        assert bool((dwlm[GLM54_VOCAB_SIZE:] == 0.0).all())
    dwlm_real_cpu = dwlm[:GLM54_VOCAB_SIZE].detach().cpu()
    del wlm_only, logp_w, dwlm

    # Negative control: padding columns cannot affect logp/lse bytes at all,
    # and fail-closed validation checks run while w_lm is still on CUDA.
    if padded_vocab > GLM54_VOCAB_SIZE:
        w_lm_alt = w_lm.clone()
        w_lm_alt[GLM54_VOCAB_SIZE:].fill_(-75.0)
        logp_alt, lse_alt = glm54_final_norm_lm_head_logp(
            x, w_norm, w_lm_alt, targets, contract=contract, eps=GLM54_FINAL_RMSNORM_EPS
        )
        _assert_bytes(logp_cpu, logp_alt.detach().cpu())
        _assert_bytes(lse_cpu, lse_alt.detach().cpu())
        del w_lm_alt, logp_alt, lse_alt

        # Active target pointing into padding column fails closed inside CudaVocabParallelLogprobOp.
        bad_targets = targets.clone()
        bad_targets[active.nonzero()[0, 0]] = GLM54_VOCAB_SIZE
        with pytest.raises(LogprobContractError, match="real vocabulary"):
            glm54_final_norm_lm_head_logp(
                x, w_norm, w_lm, bad_targets, contract=contract, eps=GLM54_FINAL_RMSNORM_EPS
            )

    # Fail-closed validation checks on dtype, target_ids dtype/shape, eps, and shard width.
    with pytest.raises(TypeError, match="bfloat16"):
        glm54_final_norm_lm_head_logp(
            x.float(), w_norm, w_lm, targets, contract=contract, eps=GLM54_FINAL_RMSNORM_EPS
        )
    with pytest.raises(TypeError, match="integer tensor"):
        glm54_final_norm_lm_head_logp(
            x, w_norm, w_lm, targets.float(), contract=contract, eps=GLM54_FINAL_RMSNORM_EPS
        )
    with pytest.raises(ValueError, match="target_ids shape"):
        glm54_final_norm_lm_head_logp(
            x, w_norm, w_lm, targets[:-1], contract=contract, eps=GLM54_FINAL_RMSNORM_EPS
        )
    with pytest.raises(ValueError, match="eps"):
        glm54_final_norm_lm_head_logp(x, w_norm, w_lm, targets, contract=contract, eps=0.0)
    with pytest.raises(ValueError, match="shard width"):
        glm54_final_norm_lm_head_logp(
            x, w_norm, w_lm[:-1], targets, contract=contract, eps=GLM54_FINAL_RMSNORM_EPS
        )

    # Move inputs to CPU and free GPU weights before building the FP64 golden so
    # GPU peak memory stays bounded (< 6 GiB) and fits comfortably on <= 24 GiB GPUs.
    x_cpu = x.detach().cpu()
    wn_cpu = w_norm.detach().cpu()
    wlm_real_cpu = w_lm[:GLM54_VOCAB_SIZE].detach().cpu()
    grad_lp_x_cpu = grad_lp_x.detach().cpu()
    grad_lp_w_cpu = grad_lp_w.detach().cpu()
    grad_lse_inactive_cpu = grad_lse_inactive.detach().cpu()
    del x, w_norm, w_lm, targets, active, grad_lp_x, grad_lp_w, grad_lse_inactive
    torch.cuda.empty_cache()

    # Independent FP64 golden on CPU (single wlm_d allocation, zero GPU memory).
    x_d = x_cpu.double().requires_grad_(True)
    wn_d = wn_cpu.double().requires_grad_(True)
    wlm_d = wlm_real_cpu.double().requires_grad_(True)
    lp_ref, lse_ref = glm54_vocab_logp_reference_fp64(
        x_d,
        wn_d,
        wlm_d,
        targets_cpu,
        active_cpu,
        real_vocab_size=GLM54_VOCAB_SIZE,
        eps=GLM54_FINAL_RMSNORM_EPS,
    )
    dx_ref, dwn_ref = torch.autograd.grad(
        lp_ref, (x_d, wn_d), grad_lp_x_cpu.double(), retain_graph=True
    )
    (dwn_lse_ref,) = torch.autograd.grad(
        lse_ref, (wn_d,), grad_lse_inactive_cpu.double(), retain_graph=True
    )
    (dwlm_ref,) = torch.autograd.grad(lp_ref, (wlm_d,), grad_lp_w_cpu.double())

    lim_bf = _limit("reduction", torch.bfloat16)
    lim_bf_g = _limit("reduction", torch.bfloat16, gradient=True)
    torch.testing.assert_close(logp_cpu, lp_ref.float(), atol=lim_bf.atol, rtol=lim_bf.rtol)
    torch.testing.assert_close(lse_cpu, lse_ref.float(), atol=lim_bf.atol, rtol=lim_bf.rtol)
    torch.testing.assert_close(
        dx_cpu.float(), dx_ref.float(), atol=lim_bf_g.atol, rtol=lim_bf_g.rtol
    )
    torch.testing.assert_close(
        dwn_cpu.float(), dwn_ref.float(), atol=lim_bf_g.atol, rtol=lim_bf_g.rtol
    )
    torch.testing.assert_close(
        dwn_lse_inactive_cpu.float(), dwn_lse_ref.float(), atol=lim_bf_g.atol, rtol=lim_bf_g.rtol
    )
    assert float(dwn_lse_ref.pow(2).mean().sqrt().item()) >= 0.25
    with pytest.raises(AssertionError):
        torch.testing.assert_close(
            torch.zeros_like(dwn_lse_inactive_cpu).float(),
            dwn_lse_ref.float(),
            atol=lim_bf_g.atol,
            rtol=lim_bf_g.rtol,
        )
    torch.testing.assert_close(
        dwlm_real_cpu.float(),
        dwlm_ref.float(),
        atol=lim_bf_g.atol,
        rtol=lim_bf_g.rtol,
    )

    # Gradient sensitivity negative controls: dx, dwn, and active target rows of dwlm
    # must all have non-trivial RMS and reject all-zero / negated gradients.
    active_target_ids = targets_cpu[active_cpu]
    for actual, ref in (
        (dx_cpu[active_cpu], dx_ref[active_cpu]),
        (dwn_cpu, dwn_ref),
        (dwlm_real_cpu[active_target_ids], dwlm_ref[active_target_ids]),
    ):
        rms = float(ref.pow(2).mean().sqrt().item())
        assert rms >= 0.25, f"expected non-trivial grad RMS, got {rms:.4f}"
        for bad in (torch.zeros_like(actual), -actual):
            with pytest.raises(AssertionError):
                torch.testing.assert_close(
                    bad.float(), ref.float(), atol=lim_bf_g.atol, rtol=lim_bf_g.rtol
                )


@_requires_gpus(1)
def test_glm54_vocab_logp_batch_invariance_and_repeatability():
    """Single-token vs batched & permuted evaluations produce identical FP32 logp/lse bits."""
    num_tokens = 12
    g = torch.Generator(device="cuda").manual_seed(2828)
    logits = torch.randn((num_tokens, GLM54_VOCAB_SIZE), device="cuda", generator=g).bfloat16()
    targets = torch.tensor(
        [0, 1, 19359, 19360, 38719, 38720, 77439, 77440, 116159, 116160, 154878, 154879],
        device="cuda",
        dtype=torch.long,
    )
    active = tuple(True for _ in range(num_tokens))
    contract = glm54_logprob_contract(
        num_tokens=num_tokens,
        active_mask=active,
        real_vocab_size=GLM54_VOCAB_SIZE,
        padded_vocab_size=GLM54_VOCAB_SIZE,
        dtype="bf16",
    )
    op = CudaVocabParallelLogprobOp()
    lp1, lse1 = op(logits, targets, contract=contract)
    lp2, lse2 = op(logits, targets, contract=contract)
    _assert_bytes(lp1, lp2)
    _assert_bytes(lse1, lse2)

    # Single token alone matches batched token bitwise.
    for idx in (0, 6, 7, 11):
        c_one = glm54_logprob_contract(
            num_tokens=1,
            active_mask=(True,),
            real_vocab_size=GLM54_VOCAB_SIZE,
            padded_vocab_size=GLM54_VOCAB_SIZE,
            dtype="bf16",
        )
        lp_s, lse_s = op(logits[idx : idx + 1], targets[idx : idx + 1], contract=c_one)
        _assert_bytes(lp_s, lp1[idx : idx + 1])
        _assert_bytes(lse_s, lse1[idx : idx + 1])

    # Permuted batch matches bitwise after unshuffling.
    perm = torch.randperm(num_tokens, generator=g, device="cuda")
    inv = perm.argsort()
    lp_p, lse_p = op(logits[perm], targets[perm], contract=contract)
    _assert_bytes(lp_p[inv], lp1)
    _assert_bytes(lse_p[inv], lse1)


def _glm54_tp_worker(rank, world_size, init_method, result_queue, padded_vocab):
    import torch.distributed as dist

    try:
        torch.cuda.set_device(rank)
        device = torch.device(f"cuda:{rank}")
        dist.init_process_group(
            backend="nccl",
            init_method=init_method,
            world_size=world_size,
            rank=rank,
        )
        bounds = even_vocab_shard_bounds(padded_vocab, world_size)
        start, end = bounds[rank]

        # Build targets hitting every rank's start & end-1 boundary, real EOS IDs, plus inactive.
        boundary_targets = [0, *GLM54_EOS_TOKEN_IDS, GLM54_VOCAB_SIZE - 1]
        for s, e in bounds:
            if s < GLM54_VOCAB_SIZE:
                boundary_targets.append(s)
            last_real = min(e, GLM54_VOCAB_SIZE) - 1
            if last_real >= 0:
                boundary_targets.append(last_real)
        boundary_targets.append(-100)  # trailing inactive token
        active = tuple(t >= 0 for t in boundary_targets)
        num_tokens = len(boundary_targets)

        g = torch.Generator(device="cpu").manual_seed(138800 + world_size * 10 + padded_vocab)
        full_logits = torch.randn((num_tokens, padded_vocab), generator=g, dtype=torch.float32).to(
            device=device, dtype=torch.bfloat16
        )
        if padded_vocab > GLM54_VOCAB_SIZE:
            full_logits[:, GLM54_VOCAB_SIZE:].fill_(100.0)
        targets = torch.tensor(boundary_targets, device=device, dtype=torch.long)

        op = CudaVocabParallelLogprobOp()
        c_tp = glm54_logprob_contract(
            num_tokens=num_tokens,
            active_mask=active,
            tp_rank=rank,
            tp_world_size=world_size,
            real_vocab_size=GLM54_VOCAB_SIZE,
            padded_vocab_size=padded_vocab,
            vocab_shard_bounds=bounds,
            dtype="bf16",
        )
        shard = full_logits[:, start:end].detach().clone().requires_grad_(True)
        lp_tp, lse_tp = op(shard, targets, contract=c_tp, tp_group=dist.group.WORLD)
        (lp_tp.sum() + 0.5 * lse_tp.sum()).backward()

        # Repeatability on TP=world_size.
        with torch.no_grad():
            lp_re, lse_re = op(shard.detach(), targets, contract=c_tp, tp_group=dist.group.WORLD)

        # In-process TP=1 reference on full logits.
        c_one = glm54_logprob_contract(
            num_tokens=num_tokens,
            active_mask=active,
            tp_rank=0,
            tp_world_size=1,
            real_vocab_size=GLM54_VOCAB_SIZE,
            padded_vocab_size=padded_vocab,
            dtype="bf16",
        )
        full_req = full_logits.detach().clone().requires_grad_(True)
        lp_one, lse_one = op(full_req, targets, contract=c_one)
        (lp_one.sum() + 0.5 * lse_one.sum()).backward()

        pad_grad_zero = True
        if end > GLM54_VOCAB_SIZE:
            local_pad_start = max(0, GLM54_VOCAB_SIZE - start)
            pad_grad_zero = bool((shard.grad[:, local_pad_start:] == 0.0).all())

        result_queue.put(
            {
                "ok": True,
                "rank": rank,
                "logp_bits_match": bool((_bits(lp_tp) == _bits(lp_one)).all()),
                "lse_bits_match": bool((_bits(lse_tp) == _bits(lse_one)).all()),
                "grad_bits_match": bool(
                    (_bits(shard.grad) == _bits(full_req.grad[:, start:end])).all()
                ),
                "rerun_bits_match": bool(
                    (_bits(lp_re) == _bits(lp_tp)).all() and (_bits(lse_re) == _bits(lse_tp)).all()
                ),
                "pad_grad_zero": pad_grad_zero,
                "logp_bits": _bits(lp_tp.detach().cpu()).tolist(),
                "lse_bits": _bits(lse_tp.detach().cpu()).tolist(),
            }
        )
    except Exception:  # pragma: no cover
        result_queue.put({"ok": False, "rank": rank, "traceback": traceback.format_exc()})
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _run_glm54_tp(world_size: int, padded_vocab: int) -> list[dict]:
    ctx = mp.get_context("spawn")
    with tempfile.TemporaryDirectory() as tmpdir:
        init_method = (Path(tmpdir) / "nccl_init").as_uri()
        q = ctx.Queue()
        procs = [
            ctx.Process(
                target=_glm54_tp_worker,
                args=(rank, world_size, init_method, q, padded_vocab),
            )
            for rank in range(world_size)
        ]
        results = []
        try:
            for p in procs:
                p.start()
            for _ in range(world_size):
                try:
                    results.append(q.get(timeout=_SPAWN_TIMEOUT_S))
                except queue.Empty:
                    for p in procs:
                        if p.is_alive():
                            p.terminate()
                    pytest.fail(f"timed out waiting for GLM-5.4 TP={world_size} workers")
        finally:
            for p in procs:
                p.join(timeout=30)
                if p.is_alive():
                    p.terminate()
    results.sort(key=lambda item: item["rank"])
    for res in results:
        assert res["ok"], res.get("traceback")
    for p in procs:
        assert p.exitcode == 0
    return results


@pytest.mark.parametrize("padded_vocab", [GLM54_VOCAB_SIZE, GLM54_DEFAULT_PADDED_VOCAB])
class TestGlm54CrossTPBitwise:
    """Real multi-GPU NCCL TP=2/4/8 equals TP=1 bit-for-bit at GLM-5.4 154,880 vocab."""

    @_requires_gpus(2)
    def test_glm54_tp2_bitwise_equal_to_tp1(self, padded_vocab):
        self._assert_tp(_run_glm54_tp(2, padded_vocab))

    @_requires_gpus(4)
    def test_glm54_tp4_bitwise_equal_to_tp1(self, padded_vocab):
        self._assert_tp(_run_glm54_tp(4, padded_vocab))

    @_requires_gpus(8)
    def test_glm54_tp8_bitwise_equal_to_tp1(self, padded_vocab):
        self._assert_tp(_run_glm54_tp(8, padded_vocab))

    @staticmethod
    def _assert_tp(results: list[dict]) -> None:
        for r in results:
            assert r["logp_bits_match"], f"rank {r['rank']} logp bits differ from TP=1"
            assert r["lse_bits_match"], f"rank {r['rank']} lse bits differ from TP=1"
            assert r["grad_bits_match"], f"rank {r['rank']} grad bits differ from TP=1"
            assert r["rerun_bits_match"], f"rank {r['rank']} rerun bits changed"
            assert r["pad_grad_zero"], f"rank {r['rank']} padding grad non-zero"
        for other in results[1:]:
            assert results[0]["logp_bits"] == other["logp_bits"]
            assert results[0]["lse_bits"] == other["lse_bits"]


def _glm54_end_to_end_tp2_worker(rank, init_method, result_queue):
    import torch.distributed as dist

    try:
        torch.cuda.set_device(rank)
        device = torch.device(f"cuda:{rank}")
        dist.init_process_group(backend="nccl", init_method=init_method, world_size=2, rank=rank)
        hidden = GLM54_HIDDEN_SIZE
        vocab = GLM54_VOCAB_SIZE
        bounds = even_vocab_shard_bounds(vocab, 2)
        start, end = bounds[rank]

        g = torch.Generator(device="cpu").manual_seed(2802)
        num_tokens = 8
        x = torch.randn((num_tokens, hidden), generator=g).to(device=device, dtype=torch.bfloat16)
        w_norm = (1.0 + 0.1 * torch.randn((hidden,), generator=g)).to(
            device=device, dtype=torch.bfloat16
        )
        w_lm_full = (torch.randn((vocab, hidden), generator=g) / math.sqrt(hidden)).to(
            device=device, dtype=torch.bfloat16
        )
        targets = torch.tensor(
            [-100, 0, 77439, 77440, *GLM54_EOS_TOKEN_IDS, -100], device=device, dtype=torch.long
        )
        active = (False, True, True, True, True, True, True, False)

        c_tp = glm54_logprob_contract(
            num_tokens=num_tokens,
            active_mask=active,
            tp_rank=rank,
            tp_world_size=2,
            real_vocab_size=vocab,
            padded_vocab_size=vocab,
            vocab_shard_bounds=bounds,
            dtype="bf16",
        )
        x_tp = x.detach().clone().requires_grad_(True)
        wn_tp = w_norm.detach().clone().requires_grad_(True)
        wlm_tp = w_lm_full[start:end].detach().contiguous().clone().requires_grad_(True)
        lp_tp, lse_tp = glm54_final_norm_lm_head_logp(
            x_tp,
            wn_tp,
            wlm_tp,
            targets,
            contract=c_tp,
            tp_group=dist.group.WORLD,
            eps=GLM54_FINAL_RMSNORM_EPS,
        )
        (lp_tp.sum() + 0.5 * lse_tp.sum()).backward()

        c_one = glm54_logprob_contract(
            num_tokens=num_tokens,
            active_mask=active,
            tp_rank=0,
            tp_world_size=1,
            real_vocab_size=vocab,
            padded_vocab_size=vocab,
            dtype="bf16",
        )
        x_one = x.detach().clone().requires_grad_(True)
        wn_one = w_norm.detach().clone().requires_grad_(True)
        wlm_one = w_lm_full.detach().clone().requires_grad_(True)
        lp_one, lse_one = glm54_final_norm_lm_head_logp(
            x_one,
            wn_one,
            wlm_one,
            targets,
            contract=c_one,
            eps=GLM54_FINAL_RMSNORM_EPS,
        )
        (lp_one.sum() + 0.5 * lse_one.sum()).backward()

        result_queue.put(
            {
                "ok": True,
                "rank": rank,
                "logp_match": bool((_bits(lp_tp) == _bits(lp_one)).all()),
                "lse_match": bool((_bits(lse_tp) == _bits(lse_one)).all()),
                "dx_match": bool((_bits(x_tp.grad) == _bits(x_one.grad)).all()),
                "dwn_match": bool((_bits(wn_tp.grad) == _bits(wn_one.grad)).all()),
                "dwlm_match": bool((_bits(wlm_tp.grad) == _bits(wlm_one.grad[start:end])).all()),
            }
        )
    except Exception:  # pragma: no cover
        result_queue.put({"ok": False, "rank": rank, "traceback": traceback.format_exc()})
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@_requires_gpus(2)
def test_glm54_end_to_end_final_norm_lm_head_logp_tp2_bitwise_equal_to_tp1():
    """End-to-end RMSNorm -> sharded LM head -> CudaVocabParallelLogprobOp TP2 == TP1 bitwise."""
    ctx = mp.get_context("spawn")
    with tempfile.TemporaryDirectory() as tmpdir:
        init_method = (Path(tmpdir) / "nccl_init_e2e").as_uri()
        q = ctx.Queue()
        procs = [
            ctx.Process(target=_glm54_end_to_end_tp2_worker, args=(rank, init_method, q))
            for rank in range(2)
        ]
        results = []
        try:
            for p in procs:
                p.start()
            for _ in range(2):
                results.append(q.get(timeout=_SPAWN_TIMEOUT_S))
        finally:
            for p in procs:
                p.join(timeout=30)
                if p.is_alive():
                    p.terminate()
    for r in results:
        assert r["ok"], r.get("traceback")
        assert r["logp_match"] and r["lse_match"]
        assert r["dx_match"] and r["dwn_match"] and r["dwlm_match"]
    for p in procs:
        assert p.exitcode == 0


def _glm54_sm90_cublaslt_sim_tp2_worker(rank, init_method, result_queue):
    import torch.distributed as dist

    from rl_engine.models.glm_loop import vocab_logp as vlp

    try:
        torch.cuda.set_device(rank)
        device = torch.device(f"cuda:{rank}")
        dist.init_process_group(backend="nccl", init_method=init_method, world_size=2, rank=rank)

        # Simulate SM90 cublaslt_nosplitk (full-K FP32 accumulation + single BF16 cast per call).
        orig_ready = vlp._sm90_det_gemm_ready
        orig_backend = vlp.det_gemm_backend
        orig_fwd = vlp.det_gemm_linear
        orig_dx = vlp.det_gemm_linear_input_gradient
        orig_dw = vlp.det_gemm_linear_weight_gradient

        def _sim_fwd(a: torch.Tensor, w: torch.Tensor, *, native_op=None) -> torch.Tensor:
            del native_op
            return (a.float() @ w.float().t()).bfloat16()

        def _sim_dx(dy: torch.Tensor, w: torch.Tensor, *, native_op=None) -> torch.Tensor:
            del native_op
            return (dy.float() @ w.float()).bfloat16()

        def _sim_dw(a: torch.Tensor, dy: torch.Tensor, *, native_op=None) -> torch.Tensor:
            del native_op
            return (dy.float().t() @ a.float()).bfloat16()

        vlp._sm90_det_gemm_ready = lambda device=None: True
        vlp.det_gemm_backend = lambda: "cublaslt_nosplitk"
        vlp.det_gemm_linear = _sim_fwd
        vlp.det_gemm_linear_input_gradient = _sim_dx
        vlp.det_gemm_linear_weight_gradient = _sim_dw
        try:
            hidden = 256
            vocab = 4096
            num_tiles = 64
            bounds = even_vocab_shard_bounds(vocab, 2)
            start, end = bounds[rank]

            g = torch.Generator(device="cpu").manual_seed(2890)
            num_tokens = 6
            x = torch.randn((num_tokens, hidden), generator=g).to(
                device=device, dtype=torch.bfloat16
            )
            w_norm = (1.0 + 0.1 * torch.randn((hidden,), generator=g)).to(
                device=device, dtype=torch.bfloat16
            )
            w_lm_full = (torch.randn((vocab, hidden), generator=g) / math.sqrt(hidden)).to(
                device=device, dtype=torch.bfloat16
            )
            targets = torch.tensor([-100, 0, 2047, 2048, vocab - 1, -100], device=device)
            active = (False, True, True, True, True, False)

            # Non-vacuous check: untiled single-K GEMM genuinely differs from 2-shard BF16 sum.
            dy_probe = torch.randn((num_tokens, vocab), generator=g).to(
                device=device, dtype=torch.bfloat16
            )
            dx_untiled_tp1 = _sim_dx(dy_probe, w_lm_full)
            dx_untiled_tp2 = _sim_dx(dy_probe[:, : vocab // 2], w_lm_full[: vocab // 2]) + _sim_dx(
                dy_probe[:, vocab // 2 :], w_lm_full[vocab // 2 :]
            )
            untiled_differs = not bool((_bits(dx_untiled_tp1) == _bits(dx_untiled_tp2)).all())

            c_tp = glm54_logprob_contract(
                num_tokens=num_tokens,
                active_mask=active,
                tp_rank=rank,
                tp_world_size=2,
                real_vocab_size=vocab,
                padded_vocab_size=vocab,
                vocab_shard_bounds=bounds,
                dtype="bf16",
            )
            x_tp = x.detach().clone().requires_grad_(True)
            wn_tp = w_norm.detach().clone().requires_grad_(True)
            wlm_tp = w_lm_full[start:end].detach().contiguous().clone().requires_grad_(True)
            lp_tp, lse_tp = glm54_final_norm_lm_head_logp(
                x_tp,
                wn_tp,
                wlm_tp,
                targets,
                contract=c_tp,
                tp_group=dist.group.WORLD,
                eps=GLM54_FINAL_RMSNORM_EPS,
                num_vocab_tiles=num_tiles,
            )
            (lp_tp.sum() + 0.5 * lse_tp.sum()).backward()

            c_one = glm54_logprob_contract(
                num_tokens=num_tokens,
                active_mask=active,
                tp_rank=0,
                tp_world_size=1,
                real_vocab_size=vocab,
                padded_vocab_size=vocab,
                dtype="bf16",
            )
            x_one = x.detach().clone().requires_grad_(True)
            wn_one = w_norm.detach().clone().requires_grad_(True)
            wlm_one = w_lm_full.detach().clone().requires_grad_(True)
            lp_one, lse_one = glm54_final_norm_lm_head_logp(
                x_one,
                wn_one,
                wlm_one,
                targets,
                contract=c_one,
                eps=GLM54_FINAL_RMSNORM_EPS,
                num_vocab_tiles=num_tiles,
            )
            (lp_one.sum() + 0.5 * lse_one.sum()).backward()

            result_queue.put(
                {
                    "ok": True,
                    "rank": rank,
                    "untiled_differs": untiled_differs,
                    "logp_match": bool((_bits(lp_tp) == _bits(lp_one)).all()),
                    "lse_match": bool((_bits(lse_tp) == _bits(lse_one)).all()),
                    "dx_match": bool((_bits(x_tp.grad) == _bits(x_one.grad)).all()),
                    "dwn_match": bool((_bits(wn_tp.grad) == _bits(wn_one.grad)).all()),
                    "dwlm_match": bool(
                        (_bits(wlm_tp.grad) == _bits(wlm_one.grad[start:end])).all()
                    ),
                }
            )
        finally:
            vlp._sm90_det_gemm_ready = orig_ready
            vlp.det_gemm_backend = orig_backend
            vlp.det_gemm_linear = orig_fwd
            vlp.det_gemm_linear_input_gradient = orig_dx
            vlp.det_gemm_linear_weight_gradient = orig_dw
    except Exception:  # pragma: no cover
        result_queue.put({"ok": False, "rank": rank, "traceback": traceback.format_exc()})
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@_requires_gpus(2)
def test_glm54_end_to_end_sm90_cublaslt_sim_tp2_bitwise_equal_to_tp1():
    """Canonical vocab-tile tree keeps TP2 == TP1 bit-identical under single-K cuBLASLt."""
    ctx = mp.get_context("spawn")
    with tempfile.TemporaryDirectory() as tmpdir:
        init_method = (Path(tmpdir) / "nccl_init_sm90_sim").as_uri()
        q = ctx.Queue()
        procs = [
            ctx.Process(
                target=_glm54_sm90_cublaslt_sim_tp2_worker,
                args=(rank, init_method, q),
            )
            for rank in range(2)
        ]
        results = []
        try:
            for p in procs:
                p.start()
            for _ in range(2):
                results.append(q.get(timeout=_SPAWN_TIMEOUT_S))
        finally:
            for p in procs:
                p.join(timeout=30)
                if p.is_alive():
                    p.terminate()
    for r in results:
        assert r["ok"], r.get("traceback")
        assert r["untiled_differs"], "probe should distinguish untiled TP1 vs TP2 cuBLASLt rounding"
        assert r["logp_match"] and r["lse_match"]
        assert r["dx_match"] and r["dwn_match"] and r["dwlm_match"]
    for p in procs:
        assert p.exitcode == 0
