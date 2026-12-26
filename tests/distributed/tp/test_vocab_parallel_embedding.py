# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Compare TP embedding activations and per-rank weight gradients to a dense oracle."""

from datetime import timedelta
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rl_engine.contracts.operators.embedding import EmbeddingShardingSpec, VocabShardBounds
from rl_engine.ops.embedding.vocab_parallel_embedding import (
    LocalWeightSpec,
    VocabParallelEmbeddingOp,
)
from rl_engine.platforms.device import is_musa_available
from rl_engine.reference.embedding.vocab_parallel_embedding import (
    PyTorchKernels,
    PyTorchVocabParallelEmbeddingOp,
)
from rl_engine.runtime.registry import kernel_registry

_WEIGHT_DTYPES = (torch.float32, torch.float16, torch.bfloat16)


def _single_rank_spec(
    *, real_vocab_size: int, padded_vocab_size: int | None = None
) -> EmbeddingShardingSpec:
    """Place the whole vocabulary, including any padding, on rank 0."""
    if padded_vocab_size is None:
        padded_vocab_size = real_vocab_size
    return EmbeddingShardingSpec(
        vocab_shard_bounds=(VocabShardBounds(start=0, end=padded_vocab_size),),
        real_vocab_size=real_vocab_size,
        padded_vocab_size=padded_vocab_size,
    )


def _two_rank_spec(
    *, split: int, real_vocab_size: int, padded_vocab_size: int
) -> EmbeddingShardingSpec:
    """Split the table at the first global row owned by rank 1."""
    return EmbeddingShardingSpec(
        vocab_shard_bounds=(
            VocabShardBounds(start=0, end=split),
            VocabShardBounds(start=split, end=padded_vocab_size),
        ),
        real_vocab_size=real_vocab_size,
        padded_vocab_size=padded_vocab_size,
    )


def _check_lookup(
    op: VocabParallelEmbeddingOp,
    spec: EmbeddingShardingSpec,
    *,
    hidden: int,
    dtype: torch.dtype,
    device: torch.device,
    group: dist.ProcessGroup | None = None,
) -> None:
    """Compare activations and this rank's weight gradient with a full dense table."""
    real_vocab = spec.real_vocab_size
    padded_vocab = spec.padded_vocab_size
    split = spec.vocab_shard_bounds[0].end if len(spec.vocab_shard_bounds) > 1 else real_vocab // 2
    tp_rank = 0 if group is None else dist.get_rank(group)
    shard = spec.shard_for_rank(tp_rank)
    local_rows = slice(shard.start, shard.end)
    gen = torch.Generator().manual_seed(9)
    table = torch.randn(padded_vocab, hidden, generator=gen).to(dtype)
    table[0, 0] = -0.0
    if dtype == torch.float32:
        table.view(torch.int32)[split, 0] = 0x7FC01234  # quiet NaN with a payload
    # Use a noncontiguous local table to exercise both gather implementations.
    weight = table[local_rows].to(device).T.contiguous().T.detach().requires_grad_()
    ids = torch.tensor(
        [
            [split, 0, split - 1, split, -42],
            [split - 1, split, real_vocab - 1, real_vocab, split - 1],
        ],
        dtype=torch.int32,
    )
    mask = (ids >= 0) & (ids < real_vocab)
    dy = torch.randn(*ids.shape, hidden, generator=gen).to(dtype)
    dy[~mask] = float("nan")
    # A per-step bf16 cast loses 1 in channel 0. Reordering FP32 additions
    # changes channel 1. Both effects are visible at the repeated boundary id.
    for pos, small, large in [(0, 256, 32768), (3, 1, 2**-12), (6, -256, -32768)]:
        dy.reshape(-1, hidden)[pos, :2] = torch.tensor([small, large], dtype=dtype)

    expected = torch.zeros(*ids.shape, hidden, dtype=dtype)
    expected[mask] = table[ids[mask].long()]
    expected_dw = torch.zeros(padded_vocab, hidden)
    for token, row, active in zip(
        ids.flatten().tolist(), dy.reshape(-1, hidden), mask.flatten(), strict=True
    ):
        if active:
            expected_dw[token] += row.float()
    assert expected_dw[split, :2].tolist() == [1.0, 0.0]

    inputs = ids.to(device).T.contiguous().T
    active = mask.to(device)
    out = op(inputs, weight, sharding=spec, tp_group=group, token_mask=active)
    assert out.shape == expected.shape and out.dtype == dtype
    assert torch.equal(out.cpu().view(torch.uint8), expected.view(torch.uint8))
    # Make the hidden axis strided while keeping the token axes flattenable.
    upstream = dy.to(device).movedim(-1, 0).contiguous().movedim(0, -1)
    out.backward(upstream)
    assert weight.grad is not None
    assert torch.equal(
        weight.grad.cpu().contiguous().view(torch.uint8),
        expected_dw[local_rows].to(dtype).view(torch.uint8),
    )

    # Removing masked positions keeps the live rows and every local dW unchanged.
    packed = op(inputs[active], weight, sharding=spec, tp_group=group)
    assert torch.equal(packed.cpu().view(torch.uint8), expected[mask].view(torch.uint8))
    (packed_dw,) = torch.autograd.grad(packed, weight, dy[mask].to(device))
    assert torch.equal(packed_dw, weight.grad)

    # Check an idle shard before all_reduce. Two -0.0 sign bytes (128 + 128)
    # can wrap to zero in the uint8 sum and hide an incorrect local fill.
    skipped_ids = torch.tensor([-1, -1], device=device)
    skipped_rows = op.kernels.lookup_local(skipped_ids, weight.detach())
    assert skipped_rows.view(torch.uint8).count_nonzero().item() == 0

    # A single token leaves every other owner idle. All-padding and empty
    # batches must likewise produce zero gradients without leaking into row 0.
    for token_ids, token_mask in [
        (torch.tensor(0), None),
        (torch.tensor([0, -1]), torch.tensor([False, False])),
        (torch.empty((2, 0), dtype=torch.long), None),
    ]:
        local_mask = None if token_mask is None else token_mask.to(device)
        result = op(
            token_ids.to(device), weight, sharding=spec, tp_group=group, token_mask=local_mask
        )
        assert result.shape == (*token_ids.shape, hidden)
        upstream = torch.ones_like(result)
        if token_ids.ndim == 0:
            upstream[0] = -0.0
        (grad,) = torch.autograd.grad(result, weight, upstream)
        target = torch.zeros_like(weight)
        if token_ids.ndim == 0:
            assert upstream[0].signbit().item()
            assert torch.equal(result.cpu().view(torch.uint8), table[0].view(torch.uint8))
            if shard.start == 0:
                target[0].fill_(1)
                target[0, 0] = 0.0  # FP32 left fold starts from positive zero.
        else:
            # Floating-point count_nonzero accepts both +0.0 and -0.0.
            assert result.view(torch.uint8).count_nonzero().item() == 0
        assert torch.equal(
            grad.contiguous().view(torch.uint8), target.contiguous().view(torch.uint8)
        )


@pytest.mark.parametrize("device", ["cpu", "cuda"], ids=["cpu", "rocm"])
def test_pytorch_backend_binding(device, monkeypatch):
    # ROCm also exposes devices as "cuda". Exercise its PyTorch default on any host.
    if device == "cuda":
        monkeypatch.setattr(torch.version, "hip", "6.3")
    op = kernel_registry.get_op("vocab_parallel_embedding", device=device)
    assert isinstance(op, PyTorchVocabParallelEmbeddingOp)
    assert op.family == "pytorch"
    assert op.kernels is PyTorchKernels


def test_cuda_triton_backend_binding(monkeypatch):
    pytest.importorskip("triton.runtime.jit")
    from rl_engine.backends.shared.triton.embedding.vocab_parallel_embedding import (
        TritonKernels,
        TritonVocabParallelEmbeddingOp,
    )

    monkeypatch.setattr(torch.version, "hip", None)
    op = kernel_registry.get_op("vocab_parallel_embedding", device="cuda")
    assert isinstance(op, TritonVocabParallelEmbeddingOp)
    assert op.family == "triton"
    assert op.kernels is TritonKernels


def test_triton_rejects_cpu_before_launch():
    pytest.importorskip("triton.runtime.jit")
    from rl_engine.backends.shared.triton.embedding.vocab_parallel_embedding import (
        TritonVocabParallelEmbeddingOp,
    )

    op = TritonVocabParallelEmbeddingOp()
    spec = _single_rank_spec(real_vocab_size=2)
    with pytest.raises(ValueError, match="device type.*cpu"):
        op(torch.tensor([0]), torch.ones(2, 3), sharding=spec)


@pytest.mark.parametrize("dtype", _WEIGHT_DTYPES)
def test_tp1_matches_dense(dtype):
    op = kernel_registry.get_op("vocab_parallel_embedding", device="cpu")
    spec = _single_rank_spec(real_vocab_size=9, padded_vocab_size=12)
    _check_lookup(op, spec, hidden=7, dtype=dtype, device=torch.device("cpu"))


def test_backward_uses_kernels_selected_in_forward():
    kernels = Mock(wraps=PyTorchKernels)
    op = VocabParallelEmbeddingOp(family="test", kernels=kernels)
    weight = torch.ones(2, 3, requires_grad=True)
    output = op(
        torch.tensor([[1, 0, 1]]),
        weight,
        sharding=_single_rank_spec(real_vocab_size=2),
        token_mask=torch.tensor([[True, False, True]]),
    )
    # Rebinding the operator must leave an outstanding autograd graph intact.
    op.kernels = PyTorchKernels
    output.sum().backward()

    kernels.lookup_local.assert_called_once()
    kernels.reduce_local_grad_weight.assert_called_once()
    assert kernels.reduce_local_grad_weight.call_args.kwargs["weight_spec"] == LocalWeightSpec(
        local_vocab_size=2, hidden_size=3, dtype=weight.dtype
    )
    for action in (kernels.lookup_local, kernels.reduce_local_grad_weight):
        assert action.call_args.args[0].tolist() == [1, -1, 1]
    assert weight.grad.tolist() == [[0.0] * 3, [2.0] * 3]


@pytest.mark.parametrize("kind", ["cuda", "musa"])
def test_accelerator_tp1_matches_dense_and_restores_device(kind):
    if kind == "musa" and not is_musa_available():
        pytest.skip("requires MUSA")
    api = torch.get_device_module(kind)
    if not api.is_available():
        pytest.skip(f"requires {kind}")
    current = api.current_device()
    device = torch.device(kind, (current + 1) % api.device_count())
    op = kernel_registry.get_op("vocab_parallel_embedding", device=device)
    spec = _single_rank_spec(real_vocab_size=9, padded_vocab_size=12)
    for dtype in _WEIGHT_DTYPES:
        _check_lookup(op, spec, hidden=7, dtype=dtype, device=device)
        assert api.current_device() == current
    # Cross both Triton tile boundaries with only one live column in the tail.
    _check_lookup(op, spec, hidden=1025, dtype=torch.bfloat16, device=device)
    assert api.current_device() == current


def test_cpu_grad_weight_seeds_each_token_once():
    ids = torch.tensor([1, 0, 1])
    # A quiet NaN followed by a signaling NaN makes it observable on some CPUs
    # if the reducer adds zero to every contribution before folding.
    bits = torch.tensor([0x7FC00123, -(2**31), 0x7F800456], dtype=torch.int32)
    dy = bits.view(torch.float32).reshape(-1, 1)
    weight = torch.zeros(2, 1, requires_grad=True)
    expected = torch.zeros_like(weight)
    for token, row in zip(ids.tolist(), dy, strict=True):
        expected[token] += row

    op = kernel_registry.get_op("vocab_parallel_embedding", device="cpu")
    out = op(ids, weight, sharding=_single_rank_spec(real_vocab_size=2))
    (grad,) = torch.autograd.grad(out, weight, dy)
    assert torch.equal(grad.view(torch.int32), expected.view(torch.int32))


@pytest.mark.parametrize("kind", ["cpu", "cuda", "musa"])
@pytest.mark.parametrize("dtype", _WEIGHT_DTYPES)
def test_skewed_repeat_counts_match_ordered_weight_gradient(kind, dtype):
    """Exercise singletons, full prefetch windows and tails in the same sorted input."""
    if kind == "cpu":
        op = kernel_registry.get_op("vocab_parallel_embedding", device="cpu")
    else:
        if kind == "musa" and not is_musa_available():
            pytest.skip("requires MUSA")
        if not torch.get_device_module(kind).is_available():
            pytest.skip(f"requires {kind}")
        pytest.importorskip("triton.runtime.jit")
        from rl_engine.backends.shared.triton.embedding.vocab_parallel_embedding import (
            TritonVocabParallelEmbeddingOp,
        )

        op = TritonVocabParallelEmbeddingOp()

    gen = torch.Generator().manual_seed(642)
    counts = torch.ones(128, dtype=torch.long)
    counts[:8] = torch.tensor([64, 8, 8, 3, 7, 9, 10, 16])
    counts[-2:] = torch.tensor([17, 257])
    ids = torch.repeat_interleave(torch.arange(len(counts)), counts)
    ids = ids[torch.randperm(ids.numel(), generator=gen)]
    # Stride along hidden and exercise a one-column tail in the second tile.
    dy = torch.randn(129, ids.numel(), generator=gen).to(dtype).T
    hot = (ids == 0).nonzero(as_tuple=True)[0]
    dy[hot, :2] = 0
    dy[hot[:3], 0] = torch.tensor([256, 1, -256], dtype=dy.dtype)
    # A separate subtotal for the second window would leave 2**-9 instead of 0.
    dy[hot[8:11], 1] = torch.tensor([2**-9, 32768, -32768], dtype=dy.dtype)
    expected = torch.zeros(128, 129)
    for token, contribution in zip(ids.tolist(), dy.float(), strict=True):
        expected[token] += contribution
    assert expected[0, :2].tolist() == [1.0, 0.0]

    weight = torch.zeros_like(expected, device=kind, dtype=dy.dtype, requires_grad=True)
    out = op(ids.to(kind), weight, sharding=_single_rank_spec(real_vocab_size=128))
    (grad,) = torch.autograd.grad(out, weight, dy.to(kind))
    assert torch.equal(grad.cpu().view(torch.uint8), expected.to(dtype).view(torch.uint8))


def _check_one_busy_shard(
    op: VocabParallelEmbeddingOp, device: torch.device, group: dist.ProcessGroup
) -> None:
    """Only rank 1 owns the repeated ID. Rank 0 still joins the forward collective."""
    spec = _two_rank_spec(split=4, real_vocab_size=7, padded_vocab_size=8)
    rank = dist.get_rank(group)
    shard = spec.shard_for_rank(rank)
    table = torch.arange(8 * 3, dtype=torch.float32).reshape(8, 3)
    weight = table[shard.start : shard.end].to(device).requires_grad_()

    # One seed row, two full windows and one tail, interleaved with padding.
    ids = torch.tensor([6, 7] * 18, device=device)
    mask = ids == 6
    out = op(ids, weight, sharding=spec, tp_group=group, token_mask=mask)
    expected = torch.zeros_like(out)
    expected[mask] = table[6].to(device)
    assert torch.equal(out, expected)

    dy = torch.ones_like(out)
    dy[~mask] = float("nan")
    dy[16:22:2, 0] = torch.tensor([2**-9, 32768, -32768], device=device)
    (grad,) = torch.autograd.grad(out, weight, dy)
    target = torch.zeros_like(weight)
    if rank == 1:
        # The tiny term at occurrence 9 rounds away before cancellation.
        target[2] = torch.tensor([15, 18, 18], device=device)
    assert torch.equal(grad.view(torch.uint8), target.view(torch.uint8))


def _tp2_worker(rank, kind, backend_override, init_method):
    if kind == "musa":
        is_musa_available()  # register the device and MCCL in the spawned process
    device = torch.device("cpu") if kind == "cpu" else torch.device(kind, rank)
    if kind != "cpu":
        torch.get_device_module(device).set_device(device)
    backend = {"cpu": "gloo", "cuda": "nccl", "musa": "mccl"}[kind]
    dist.init_process_group(
        backend, init_method=init_method, rank=rank, world_size=2, timeout=timedelta(seconds=90)
    )
    try:
        op = kernel_registry.get_op("vocab_parallel_embedding", device=device)
        if backend_override == "triton":
            from rl_engine.backends.shared.triton.embedding.vocab_parallel_embedding import (
                TritonVocabParallelEmbeddingOp,
            )

            op = TritonVocabParallelEmbeddingOp()
        uneven = _two_rank_spec(split=4, real_vocab_size=9, padded_vocab_size=12)
        for dtype in _WEIGHT_DTYPES:
            _check_lookup(op, uneven, hidden=7, dtype=dtype, device=device, group=dist.group.WORLD)
        _check_one_busy_shard(op, device, dist.group.WORLD)
        # Exercise both real Qwen3.6 axes separately to keep CI memory bounded.
        full_vocab = _two_rank_spec(split=124160, real_vocab_size=248320, padded_vocab_size=248320)
        _check_lookup(
            op, full_vocab, hidden=3, dtype=torch.bfloat16, device=device, group=dist.group.WORLD
        )
        full_width = _two_rank_spec(split=6, real_vocab_size=9, padded_vocab_size=12)
        _check_lookup(
            op, full_width, hidden=2048, dtype=torch.bfloat16, device=device, group=dist.group.WORLD
        )
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    ("kind", "backend_override"),
    [
        ("cpu", None),
        ("cuda", None),
        # ROCm dispatches to PyTorch by default. Also test its opt-in Triton path.
        *([("cuda", "triton")] if torch.version.hip is not None else []),
        ("musa", None),
        ("musa", "triton"),
    ],
)
def test_tp2_matches_dense(kind, backend_override, tmp_path):
    if kind == "cpu" and not dist.is_gloo_available():
        pytest.skip("requires Gloo")
    if kind == "cuda" and (torch.cuda.device_count() < 2 or not dist.is_nccl_available()):
        pytest.skip("requires two CUDA/ROCm devices and NCCL/RCCL")
    if kind == "musa" and (not is_musa_available() or torch.musa.device_count() < 2):
        pytest.skip("requires two MUSA devices and MCCL")
    if backend_override == "triton":
        pytest.importorskip("triton")
    mp.spawn(
        _tp2_worker, args=(kind, backend_override, (tmp_path / "rendezvous").as_uri()), nprocs=2
    )


def _tp_subgroup_worker(rank: int, init_method: str) -> None:
    """Exercise two TP groups with interleaved global ranks and unequal shard sizes."""
    dist.init_process_group(
        "gloo", init_method=init_method, rank=rank, world_size=4, timeout=timedelta(seconds=60)
    )
    try:
        groups = [dist.new_group(ranks=[0, 2]), dist.new_group(ranks=[1, 3])]
        replica = rank % 2
        group = groups[replica]
        op = PyTorchVocabParallelEmbeddingOp()
        spec = _two_rank_spec(split=3, real_vocab_size=7, padded_vocab_size=8)
        # Global ranks 0 and 1 both own the first shard, ranks 2 and 3 the second.
        _check_lookup(
            op, spec, hidden=3, dtype=torch.float32, device=torch.device("cpu"), group=group
        )

        # A default group can exist even when the caller requests an unsharded lookup.
        full_table = _single_rank_spec(real_vocab_size=7, padded_vocab_size=8)
        _check_lookup(op, full_table, hidden=3, dtype=torch.float32, device=torch.device("cpu"))

        ids = torch.tensor([0])
        weight = torch.ones(3, 2)
        with pytest.raises(ValueError, match="num_shards=2, tp_world_size=4"):
            op(ids, weight, sharding=spec, tp_group=dist.group.WORLD)
        with pytest.raises(ValueError, match="outside the tensor-parallel group"):
            op(ids, weight, sharding=spec, tp_group=groups[1 - replica])
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_tp_subgroups_select_shards_by_group_rank(tmp_path):
    mp.spawn(_tp_subgroup_worker, args=((tmp_path / "rendezvous").as_uri(),), nprocs=4)


def test_invalid_inputs():
    kernels = Mock()
    op = VocabParallelEmbeddingOp(family="test", kernels=kernels)
    spec = _single_rank_spec(real_vocab_size=5, padded_vocab_size=6)
    weight = torch.ones(6, 3)
    with pytest.raises(TypeError, match="EmbeddingShardingSpec"):
        op(torch.tensor([0]), weight, sharding=object())
    for invalid in (-1, 5, 6):
        with pytest.raises(RuntimeError, match="real vocabulary"):
            op(torch.tensor([invalid]), weight, sharding=spec)
    with pytest.raises(ValueError, match="local_vocab_size=6"):
        op(torch.tensor([0]), weight[:5], sharding=spec)
    wrong_group = _two_rank_spec(split=6, real_vocab_size=9, padded_vocab_size=12)
    with pytest.raises(ValueError, match="num_shards=2, tp_world_size=1"):
        op(torch.tensor([0]), weight, sharding=wrong_group)
    with pytest.raises(TypeError, match="weight"):
        op(torch.tensor([0]), weight.double(), sharding=spec)
    with pytest.raises(TypeError, match="int32 or int64"):
        op(torch.tensor([0.5]), weight, sharding=spec)
    with pytest.raises(ValueError, match="share a device"):
        op(torch.tensor([0], device="meta"), weight, sharding=spec)
    with pytest.raises(TypeError, match="boolean"):
        op(torch.tensor([0]), weight, sharding=spec, token_mask=torch.ones(1))
    with pytest.raises(ValueError, match="shape and device"):
        op(torch.tensor([0]), weight, sharding=spec, token_mask=torch.ones(1, 1, dtype=torch.bool))
    kernels.lookup_local.assert_not_called()
