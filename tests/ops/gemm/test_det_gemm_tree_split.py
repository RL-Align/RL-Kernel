# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""The CUDA det_gemm kernels that spread one K tree over more threads keep its bits.

* the SM90 tile kernel splits the top of the tree over CTAs when there are few output tiles;
* off SM90 the forward runs one leaf per thread for few rows;
* the grouped GEMM gives each row its own right-hand side;
* every entry point runs on the device of its operands.
"""

from __future__ import annotations

import pytest
import torch

from rl_engine.backends.extension import _C

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or not hasattr(_C, "det_gemm_grouped_rhs_transposed"),
    reason="needs rl_engine._C with the grouped det_gemm",
)

SHAPES = [
    # (N, K); uniform trees: 1 leaf, short, 7 x 2^n (28-wide leaves), several warps per column
    (768, 3584), (3584, 384), (384, 32), (64, 3584), (32, 384), (48, 96), (33, 7168),
    (70, 14336), (5, 64),
    # no uniform tree (odd split): the scalar kernel
    (40, 3104),
]  # fmt: skip


def _bits(t):
    return t.contiguous().view(torch.int16)


def _wide_range(g, *shape):
    """Values over 24 binades, so the rounding of every tree node matters."""
    scale = torch.exp2(torch.randint(-12, 12, shape, generator=g, device="cuda").float())
    return (torch.randn(*shape, generator=g, device="cuda") * scale).to(torch.bfloat16)


def _has_sm90_tiles():
    return _C.det_gemm_group_row_tile() != 1


@pytest.mark.parametrize("m", [1, 17, 300])
@pytest.mark.parametrize("n,k", SHAPES)
def test_forward_equals_the_scalar_kernel(n, k, m):
    if _has_sm90_tiles() and n % 64 == 0 and k % 32 == 0:
        pytest.skip("SM90 tiles accumulate a leaf in tensor cores, not in the scalar order")
    g = torch.Generator(device="cuda").manual_seed(n * k + m)
    x, w = _wide_range(g, m, k), _wide_range(g, n, k)
    x[0] = -0.0
    got = _C.det_gemm_fwd_rhs_transposed(x, w)
    assert torch.equal(_bits(got), _bits(_C.det_gemm_naive_rhs_transposed(x, w)))
    if k >= 384 and m > 1:  # the same sum over rotated leaves is another tree
        order = torch.arange(k, device="cuda").roll(16)
        moved = _C.det_gemm_fwd_rhs_transposed(x[:, order].contiguous(), w[:, order].contiguous())
        assert not torch.equal(_bits(moved), _bits(got))


@pytest.mark.parametrize("rows", [1, 7, 129, 1024])
@pytest.mark.parametrize(
    "n,k",
    # the last three: two parts of 8 tiles, parts of 8 and 9 tiles, too short to split
    [(128, 7168), (1536, 7168), (896, 7168), (64, 32768), (1536, 512), (64, 544), (7168, 128)],
)
def test_split_over_ctas_is_byte_identical(n, k, rows, monkeypatch):
    if not _has_sm90_tiles():
        pytest.skip("needs the SM90 det_gemm kernel")
    g = torch.Generator(device="cuda").manual_seed(n + k + rows)
    x, w = _wide_range(g, rows, k), _wide_range(g, n, k)

    def run(levels):
        monkeypatch.setenv("RL_KERNEL_DET_GEMM_MAX_TREE_SPLIT", str(levels))
        return _C.det_gemm_fwd_rhs_transposed(x, w), _C.det_gemm_fwd(x, w.t().contiguous())

    serial = run(0)
    for levels in (1, 2, 3, 4):
        for got, want in zip(run(levels), serial):
            assert torch.equal(got, want), levels
    # a token alone (the most split case) equals the same token in the batch
    assert torch.equal(_C.det_gemm_fwd_rhs_transposed(x[-1:].clone(), w), serial[0][-1:])


@pytest.mark.parametrize("n,k", SHAPES)
def test_grouped_equals_one_call_per_group(n, k):
    tile = _C.det_gemm_group_row_tile()
    g = torch.Generator(device="cuda").manual_seed(n + k)
    sizes = [1, 130, 5, 128]
    padded = [-(-size // tile) * tile for size in sizes]
    w = _wide_range(g, len(sizes), n, k)
    x = torch.zeros(sum(padded), k, device="cuda", dtype=torch.bfloat16)
    groups = torch.repeat_interleave(torch.arange(4, dtype=torch.int32), torch.tensor(padded))
    spans, start = [], 0
    for size, step in zip(sizes, padded):
        x[start : start + size] = _wide_range(g, size, k)
        spans.append(slice(start, start + size))
        start += step
    got = _C.det_gemm_grouped_rhs_transposed(x, w, groups.cuda())
    for i, span in enumerate(spans):
        want = _C.det_gemm_fwd_rhs_transposed(x[span].clone(), w[i].clone())
        assert torch.equal(_bits(got[span]), _bits(want)), (n, k, i)


def test_grouped_rejects_bad_shapes():
    tile = _C.det_gemm_group_row_tile()
    x = torch.zeros(tile, 64, device="cuda", dtype=torch.bfloat16)
    w = torch.zeros(2, 64, 64, device="cuda", dtype=torch.bfloat16)
    groups = torch.zeros(tile, device="cuda", dtype=torch.int32)
    call = _C.det_gemm_grouped_rhs_transposed
    assert call(x[:0], w, groups[:0]).shape == (0, 64)
    with pytest.raises(RuntimeError, match="K mismatch"):
        call(x[:, :32].clone(), w, groups)
    with pytest.raises(RuntimeError, match="one group per row"):
        call(x, w, groups[:-1].clone())
    with pytest.raises(RuntimeError, match="CUDA int32"):
        call(x, w, groups.long())
    with pytest.raises(RuntimeError, match="no group"):
        call(x, w[:0], groups)
    if tile > 1:
        with pytest.raises(RuntimeError, match="whole group tiles"):
            call(x[:-1].clone(), w, groups[:-1].clone())


def _device_cases():
    """``name -> (call, operands)``: every det_gemm entry point, operands on ``cuda:0``."""
    tile = _C.det_gemm_group_row_tile()
    g = torch.Generator(device="cuda").manual_seed(7)
    x, w, dy = _wide_range(g, 40, 512), _wide_range(g, 128, 512), _wide_range(g, 40, 128)
    groups = torch.arange(2, dtype=torch.int32, device="cuda").repeat_interleave(tile)
    grouped = (_wide_range(g, 2 * tile, 512), torch.stack([w, -w]), groups)
    return {
        "fwd": (_C.det_gemm_fwd, (x, w.t().contiguous())),
        "fwd_rhs_transposed": (_C.det_gemm_fwd_rhs_transposed, (x, w)),
        "naive": (_C.det_gemm_naive_rhs_transposed, (x, w)),
        "grouped": (_C.det_gemm_grouped_rhs_transposed, grouped),
        "da": (_C.det_gemm_da, (dy, w.t().contiguous())),
        "db": (_C.det_gemm_db, (x, dy)),
        "db_transposed": (_C.det_gemm_db_transposed, (x, dy)),
        "db_transposed_short": (_C.det_gemm_db_transposed, (x[:4].clone(), dy[:4].clone())),
    }


_DEVICE_CASES = ["fwd", "fwd_rhs_transposed", "naive", "grouped", "da", "db", "db_transposed",
                 "db_transposed_short"]  # fmt: skip
needs_two_gpus = pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")


@needs_two_gpus
@pytest.mark.parametrize("name", _DEVICE_CASES)
def test_runs_on_the_device_of_its_operands(name):
    """With ``cuda:0`` current, operands on ``cuda:1`` are used on ``cuda:1``, in its stream order.

    The operands get their values behind queued work. A launch on ``cuda:0`` would not wait for it,
    and reads zeros (or faults where the GPUs have no peer access)."""
    call, operands = _device_cases()[name]
    want = call(*operands)
    ready = [t.to("cuda:1") for t in operands]
    late = [torch.zeros_like(t) for t in ready]
    busy = torch.eye(8192, device="cuda:1")
    # Load the kernels and cache the memory first, so that the call below returns at once. With
    # zeros: the call's own copies reuse these blocks, and must not find the right values there.
    with torch.cuda.device(1):
        call(*late)
        busy = busy @ busy
    torch.cuda.synchronize(1)
    assert torch.cuda.current_device() == 0
    for _ in range(20):
        busy = busy @ busy
    for dst, src in zip(late, ready):
        dst.copy_(src)
    filled = torch.cuda.current_stream(1).record_event()
    got = call(*late)
    assert (
        not filled.query()
    ), "the operands were ready before the call returned: nothing was tested"
    assert torch.cuda.current_device() == 0
    assert got.device == torch.device("cuda:1")
    assert want.count_nonzero() and torch.equal(_bits(got.to("cuda:0")), _bits(want))


@needs_two_gpus
@pytest.mark.parametrize("name", _DEVICE_CASES)
def test_operands_on_two_devices_are_refused(name):
    call, operands = _device_cases()[name]
    for i in range(1, len(operands)):
        mixed = [t.to("cuda:1") if i == j else t for j, t in enumerate(operands)]
        with pytest.raises(RuntimeError, match="must be on the device of the left operand"):
            call(*mixed)
