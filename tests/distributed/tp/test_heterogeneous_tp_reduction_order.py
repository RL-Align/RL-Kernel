# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Reduction order under heterogeneous TP (training TP != rollout TP), on CPU.

A row-parallel projection (attention ``o_proj``, FFN ``down_proj``) produces one
partial sum per TP rank, and the TP all-reduce adds them. With a different TP
size on each side, the K dimension is cut at different boundaries and each
partial GEMM rounds once over a different width, so a plain TP2 rollout and a
TP4 trainer add different BF16 numbers in a different order.

The strict paths fix this with a virtual layout, ``RL_KERNEL_STRICT_CANONICAL_TP``
= C: every physical rank computes its ``C / tp`` adjacent canonical chunks
separately, sums them with the lower half of a balanced tree, and the
deterministic collective adds the rank results with the upper half of the same
tree (TP 1/2/4/8 are nested prefixes). The result is then the C-leaf tree for
every physical TP.

These tests drive the production chunking helpers with a CPU stand-in GEMM that
rounds once per call, the way a deterministic GEMM over a whole shard does, and
the production balanced-tree collective over Gloo. They check:

* nesting: local subtree + rank tree == canonical tree, for every TP dividing C;
* the rollout packed FFN and the Megatron column dgrad helpers are invariant
  over physical TP 1/2/4/8 at C=8;
* without a shared canonical TP, or with a different C on each side, the sums
  differ, so this is a configuration that must fail closed;
* the helpers' own local checks reject an invalid C before computing anything.

No GPU kernel runs here; the H100 matrix covers the CUDA paths end to end.
"""

from __future__ import annotations

import os
import socket
from datetime import timedelta
from typing import Any

import pytest
import torch
import torch.multiprocessing as mp

import rl_engine.backends.cuda.ffn.ffn as cuda_ffn
import rl_engine.ops.gemm.det_gemm as det_gemm_module
from rl_engine.distributed import TorchDistributedDeterministicCollective
from rl_engine.integrations.engines.train.megatron.runtime import _canonical_column_input_gradient

CANONICAL_ENV = "RL_KERNEL_STRICT_CANONICAL_TP"
CANONICAL_TP = 8
PHYSICAL_TPS = (1, 2, 4, 8)
_balanced_tree_sum = TorchDistributedDeterministicCollective._balanced_tree_sum


# --------------------------------------------------------------------------- #
# CPU stand-ins for the deterministic GEMMs: FP32 accumulate, one rounding.
# --------------------------------------------------------------------------- #


def _rounded_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a.float() @ b.float()).to(a.dtype)


def _packed_ffn_shard(
    rmsnorm_output: torch.Tensor,
    packed_gate_up: torch.Tensor,
    down_weight: torch.Tensor,
) -> torch.Tensor:
    """One rank's (or one canonical chunk's) SwiGLU + down-projection partial."""

    gate, up = torch.split(packed_gate_up, packed_gate_up.size(0) // 2, dim=0)
    x = rmsnorm_output.float()
    activated = (torch.nn.functional.silu(x @ gate.float().t()) * (x @ up.float().t())).to(
        rmsnorm_output.dtype
    )
    return _rounded_matmul(activated, down_weight.t())


def _install_cpu_gemms(monkeypatch: Any) -> None:
    monkeypatch.setattr(cuda_ffn, "_qwen3_ffn_packed_inference", _packed_ffn_shard)
    # Anything but "cublaslt_nosplitk" selects the per-chunk Python loop.
    monkeypatch.setattr(cuda_ffn, "det_gemm_backend", lambda: "cpu_reference")
    monkeypatch.setattr(
        det_gemm_module,
        "det_gemm_linear_input_gradient",
        lambda grad_output, weight: _rounded_matmul(grad_output, weight),
    )


class _Patch:
    """Minimal monkeypatch for spawned workers (no pytest fixture there)."""

    def setattr(self, owner: Any, name: str, value: Any) -> None:
        setattr(owner, name, value)


# --------------------------------------------------------------------------- #
# Workload: one Qwen3-like FFN slice, sharded the way TP shards it.
# --------------------------------------------------------------------------- #

_TOKENS, _HIDDEN, _INTERMEDIATE = 6, 64, 256


def _ffn_weights(seed: int, dtype: torch.dtype) -> tuple[torch.Tensor, ...]:
    generator = torch.Generator().manual_seed(seed)

    def rand(*shape: int, scale: float) -> torch.Tensor:
        return (torch.randn(*shape, generator=generator) * scale).to(dtype)

    x = rand(_TOKENS, _HIDDEN, scale=1.0)
    gate = rand(_INTERMEDIATE, _HIDDEN, scale=_HIDDEN**-0.5)
    up = rand(_INTERMEDIATE, _HIDDEN, scale=_HIDDEN**-0.5)
    down = rand(_HIDDEN, _INTERMEDIATE, scale=_INTERMEDIATE**-0.5)
    return x, gate, up, down


def _ffn_rank_inputs(
    weights: tuple[torch.Tensor, ...],
    tp: int,
    rank: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Megatron/vLLM TP sharding: column-split gate/up, row-split down."""

    x, gate, up, down = weights

    width = _INTERMEDIATE // tp
    rows = slice(rank * width, (rank + 1) * width)
    packed = torch.cat((gate[rows], up[rows]), dim=0).contiguous()
    return x, packed, down[:, rows].contiguous()


def _ffn_local_partial(weights: tuple[torch.Tensor, ...], tp: int, rank: int) -> torch.Tensor:
    """The rank's input to the TP all-reduce, from the production helper."""

    canonical = int(os.environ.get(CANONICAL_ENV, str(tp)))
    if canonical < tp or canonical % tp:
        raise ValueError(f"canonical TP {canonical} must be a positive multiple of TP={tp}")
    return cuda_ffn._canonical_packed_ffn_local_output(
        *_ffn_rank_inputs(weights, tp, rank),
        canonical // tp,
    )


def _ffn_tp_output(weights: tuple[torch.Tensor, ...], tp: int) -> torch.Tensor:
    partials = [_ffn_local_partial(weights, tp, rank) for rank in range(tp)]
    return _balanced_tree_sum(torch.stack(partials))


def _canonical_ffn_reference(weights: tuple[torch.Tensor, ...]) -> torch.Tensor:
    leaves = [
        _packed_ffn_shard(*_ffn_rank_inputs(weights, CANONICAL_TP, leaf))
        for leaf in range(CANONICAL_TP)
    ]
    return _balanced_tree_sum(torch.stack(leaves))


# --------------------------------------------------------------------------- #
# Single-process checks
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("canonical", [2, 4, 8])
def test_local_subtree_then_rank_tree_is_the_canonical_tree(
    dtype: torch.dtype, canonical: int
) -> None:
    generator = torch.Generator().manual_seed(20261207 + canonical)
    leaves = torch.randn(canonical, 129, generator=generator).to(dtype)
    expected = _balanced_tree_sum(leaves.clone())
    for tp in (size for size in PHYSICAL_TPS if canonical % size == 0):
        per_rank = canonical // tp
        rank_inputs = torch.stack(
            [
                _balanced_tree_sum(leaves[r * per_rank : (r + 1) * per_rank].clone())
                for r in range(tp)
            ]
        )
        assert torch.equal(_balanced_tree_sum(rank_inputs), expected), f"TP{tp} of C{canonical}"


def test_rank_ordered_left_fold_is_not_the_fixed_tree() -> None:
    # A ring/left-fold all-reduce (what NCCL may do) is a different expression,
    # so it is not TP-invariant even with canonical rank inputs.
    generator = torch.Generator().manual_seed(7)
    leaves = torch.randn(8, 4096, generator=generator).to(torch.bfloat16)
    folded = leaves[0].clone()
    for leaf in leaves[1:]:
        folded = folded + leaf
    assert not torch.equal(folded, _balanced_tree_sum(leaves.clone()))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_rollout_ffn_canonical_tp_is_physical_tp_invariant(monkeypatch, dtype) -> None:
    _install_cpu_gemms(monkeypatch)
    monkeypatch.setenv(CANONICAL_ENV, str(CANONICAL_TP))
    weights = _ffn_weights(1207, dtype)
    reference = _canonical_ffn_reference(weights)
    for tp in PHYSICAL_TPS:
        assert torch.equal(_ffn_tp_output(weights, tp), reference), f"rollout FFN TP{tp}"


def test_without_shared_canonical_tp_train_tp4_and_rollout_tp2_differ(monkeypatch) -> None:
    # Default canonical TP = physical TP: each side keeps its own reduction
    # boundaries. This is today's AReaL adapter state for heterogeneous TP.
    _install_cpu_gemms(monkeypatch)
    monkeypatch.delenv(CANONICAL_ENV, raising=False)
    weights = _ffn_weights(1207, torch.bfloat16)
    train_tp4 = _ffn_tp_output(weights, 4)
    rollout_tp2 = _ffn_tp_output(weights, 2)
    assert not torch.equal(train_tp4, rollout_tp2)


def test_different_canonical_tp_per_side_differs(monkeypatch) -> None:
    # Each side passes its own local divisibility check, so nothing raises:
    # the mismatch is silent unless a cross-side check refuses it up front.
    _install_cpu_gemms(monkeypatch)
    weights = _ffn_weights(1207, torch.bfloat16)
    monkeypatch.setenv(CANONICAL_ENV, "4")
    train_tp4_c4 = _ffn_tp_output(weights, 4)
    monkeypatch.setenv(CANONICAL_ENV, "8")
    rollout_tp4_c8 = _ffn_tp_output(weights, 4)
    assert not torch.equal(train_tp4_c4, rollout_tp4_c8)


def test_megatron_column_dgrad_canonical_tp_is_physical_tp_invariant(monkeypatch) -> None:
    _install_cpu_gemms(monkeypatch)
    monkeypatch.setenv(CANONICAL_ENV, str(CANONICAL_TP))
    generator = torch.Generator().manual_seed(99)
    grad_output = torch.randn(_TOKENS, _INTERMEDIATE, generator=generator).to(torch.bfloat16)
    weight = (torch.randn(_INTERMEDIATE, _HIDDEN, generator=generator) * 0.06).to(torch.bfloat16)

    def dgrad(tp: int) -> torch.Tensor:
        width = _INTERMEDIATE // tp
        partials = [
            _canonical_column_input_gradient(
                grad_output[:, r * width : (r + 1) * width].contiguous(),
                weight[r * width : (r + 1) * width].contiguous(),
                tp,
            )
            for r in range(tp)
        ]
        return _balanced_tree_sum(torch.stack(partials))

    reference = dgrad(CANONICAL_TP)
    for tp in PHYSICAL_TPS:
        assert torch.equal(dgrad(tp), reference), f"Megatron column dgrad TP{tp}"
    monkeypatch.delenv(CANONICAL_ENV)
    assert not torch.equal(dgrad(2), reference)


@pytest.mark.parametrize(
    ("canonical", "tp", "message"),
    [
        ("2", 4, "positive multiple"),
        ("6", 4, "positive multiple"),
        ("6", 2, "balanced binary tree"),
    ],
)
def test_megatron_canonical_tp_fails_closed_locally(monkeypatch, canonical, tp, message) -> None:
    _install_cpu_gemms(monkeypatch)
    monkeypatch.setenv(CANONICAL_ENV, canonical)
    grad_output = torch.zeros(2, 24, dtype=torch.bfloat16)
    weight = torch.zeros(24, 8, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match=message):
        _canonical_column_input_gradient(grad_output, weight, tp)


def test_rollout_ffn_rejects_canonical_tp_that_is_not_a_multiple(monkeypatch) -> None:
    monkeypatch.setenv(CANONICAL_ENV, "2")
    x, gate, up, down = _ffn_weights(1, torch.bfloat16)
    packed = torch.cat((gate, up), dim=0)
    with pytest.raises(ValueError, match="positive multiple of rollout TP=4"):
        cuda_ffn.qwen3_ffn_packed_inference(x, packed, down, tp_world_size=4)


# --------------------------------------------------------------------------- #
# Multi-process: training and rollout TP groups side by side over Gloo (CPU)
# and over NCCL (one CUDA GPU per rank).
# --------------------------------------------------------------------------- #

_WORLD = 8
# (training TP, rollout TP) on disjoint ranks: training uses ranks [0, tp),
# rollout uses the next rollout_tp ranks.
_PAIRS = ((1, 1), (1, 4), (2, 4), (4, 2), (4, 4), (4, 1), (2, 2), (1, 2))


def _worker(rank: int, port: int, queue: Any, backend: str = "gloo") -> None:
    import torch.distributed as dist

    os.environ[CANONICAL_ENV] = str(CANONICAL_TP)
    _install_cpu_gemms(_Patch())
    device = torch.device("cpu")
    if backend == "nccl":
        torch.cuda.set_device(rank)
        device = torch.device("cuda", rank)
    dist.init_process_group(
        backend,
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=_WORLD,
        timeout=timedelta(minutes=2),
    )
    try:
        weights = _ffn_weights(1207, torch.bfloat16)
        for pair_index, (train_tp, rollout_tp) in enumerate(_PAIRS):
            sides = (("training", 0, train_tp), ("rollout", train_tp, rollout_tp))
            groups = [dist.new_group(list(range(start, start + size))) for _, start, size in sides]
            for (side, start, size), group in zip(sides, groups):
                if not start <= rank < start + size:
                    continue
                collective = TorchDistributedDeterministicCollective(group=group, device=device)
                try:
                    # The local canonical partial stays on the CPU stand-in GEMMs; only the
                    # rank tree runs on the backend under test.
                    partial = _ffn_local_partial(weights, size, rank - start).to(device)
                    output = collective.all_reduce(partial).cpu()
                finally:
                    collective.close()
                if rank == start:
                    queue.put((pair_index, side, output))
            dist.barrier()
    finally:
        dist.destroy_process_group()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _run_tp_pairs(monkeypatch, backend: str) -> None:
    _install_cpu_gemms(monkeypatch)
    monkeypatch.setenv(CANONICAL_ENV, str(CANONICAL_TP))
    reference = _canonical_ffn_reference(_ffn_weights(1207, torch.bfloat16))

    context = mp.get_context("spawn")
    queue = context.Queue()
    port = _free_port()
    processes = [
        context.Process(target=_worker, args=(rank, port, queue, backend)) for rank in range(_WORLD)
    ]
    for process in processes:
        process.start()
    results: dict[tuple[int, str], torch.Tensor] = {}
    try:
        for _ in range(2 * len(_PAIRS)):
            pair_index, side, output = queue.get(timeout=180)
            results[(pair_index, side)] = output
    finally:
        for process in processes:
            process.join(timeout=60)
            if process.is_alive():
                process.terminate()
    assert all(process.exitcode == 0 for process in processes)
    for pair_index, (train_tp, rollout_tp) in enumerate(_PAIRS):
        training = results[(pair_index, "training")]
        rollout = results[(pair_index, "rollout")]
        label = f"training TP{train_tp} / rollout TP{rollout_tp}"
        assert torch.equal(training, rollout), label
        assert torch.equal(training, reference), label


def test_gloo_training_and_rollout_tp_pairs_agree_bitwise(monkeypatch) -> None:
    _run_tp_pairs(monkeypatch, "gloo")


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < _WORLD,
    reason="requires eight visible CUDA GPUs",
)
def test_nccl_training_and_rollout_tp_pairs_agree_bitwise(monkeypatch) -> None:
    _run_tp_pairs(monkeypatch, "nccl")
