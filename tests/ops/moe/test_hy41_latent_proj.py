# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Hy4.1-flash latent projections and the shared-expert merge (RFC #1408 row 17a).

Contract tests run on the CPU golden and, on SM90 or SM100, on the CUDA kernel. The kernel's
accumulation order inside a tile belongs to the hardware, so it is compared with an FP64 oracle
under the FP32 summation bound, and byte for byte only with itself. Synthetic inputs at the
released widths, 3072 and 1536.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from rl_engine.kernels.ops.pytorch.moe import hy41_latent_proj as golden
from rl_engine.kernels.ops.pytorch.moe import hy41_route_plan as plan_golden
from rl_engine.ops.autograd.canonical_backward import CanonicalBackwardSession

H, L = golden.HIDDEN, golden.LATENT
BF16, FP32 = torch.bfloat16, torch.float32
T = 67  # one ragged row tile


@pytest.fixture(autouse=True, scope="module")
def _few_threads():
    """The golden is many small steps; on a large host, more threads only slow it down."""
    before = torch.get_num_threads()
    torch.set_num_threads(min(before, 8))
    yield
    torch.set_num_threads(before)


def _cuda_ready() -> bool:
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    try:
        import triton  # noqa: F401
    except ImportError:
        return False
    return torch.cuda.get_device_capability()[0] in (9, 10)


needs_cuda = pytest.mark.skipif(not _cuda_ready(), reason="needs Triton and an SM90 or SM100 GPU")


@pytest.fixture(params=["golden", pytest.param("cuda", marks=needs_cuda)])
def ops(request):
    names = ("gemm", "down_proj", "up_proj", "up_backward", "down_backward", "weight_grad")
    if request.param == "golden":
        return SimpleNamespace(device="cpu", **{n: getattr(golden, n) for n in names})
    from rl_engine.kernels.ops.cuda.moe import hy41_latent_proj as cuda

    return SimpleNamespace(device="cuda", **{n: getattr(cuda, f"{n}_cuda") for n in names})


@pytest.fixture
def cuda_ops():
    from rl_engine.kernels.ops.cuda.moe import hy41_latent_proj as cuda

    return cuda


def _randn(shape, seed, device="cpu", dtype=BF16, std=1.0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(shape, generator=g) * std).to(dtype).to(device)


def _inputs(device, t=T):
    return SimpleNamespace(
        x=_randn((t, H), 0, device),
        down=_randn((L, H), 1, device, std=H**-0.5),
        routed=_randn((t, L), 2, device),
        up=_randn((H, L), 3, device, std=L**-0.5),
        shared=_randn((t, H), 4, device),
        dy=_randn((t, H), 5, device),
        dx_lat=_randn((t, L), 6, device, FP32),
        dx_shared=_randn((t, H), 7, device),
    )


def _same(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape
    assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def _assert_fp32_sum(got, a, b, residual=None):
    """``got`` (FP32) is within the error bound of an FP32 sum of the exact products."""
    a, b = a.double(), b.double()
    exact, size = a @ b, a.abs() @ b.abs()
    if residual is not None:
        exact, size = exact + residual.double(), size + residual.double().abs()
    bound = (a.shape[1] + 1) * 2.0**-24 * size
    assert got.dtype == FP32
    assert bool(((got.double() - exact).abs() <= bound).all())


# --- accuracy and rounding ------------------------------------------------------------------


def test_every_path_accumulates_in_fp32(ops):
    i = _inputs(ops.device)
    dx = i.dx_lat.to(BF16)
    _assert_fp32_sum(ops.gemm(i.x, i.down.t(), None, FP32), i.x, i.down.t())
    _assert_fp32_sum(ops.up_proj(i.routed, i.up, i.shared, FP32), i.routed, i.up.t(), i.shared)
    _assert_fp32_sum(ops.gemm(i.dy, i.up, None, FP32), i.dy, i.up)
    _assert_fp32_sum(
        ops.down_backward(i.dx_lat, i.down, i.dx_shared, FP32), dx, i.down, i.dx_shared
    )
    _assert_fp32_sum(ops.weight_grad(i.routed, i.dy), i.dy.t(), i.routed)


def test_bf16_outputs_are_the_fp32_sum_rounded_once(ops):
    i = _inputs(ops.device)
    _same(ops.down_proj(i.x, i.down), ops.gemm(i.x, i.down.t(), None, FP32).to(BF16))
    _same(ops.up_backward(i.dy, i.up), ops.gemm(i.dy, i.up, None, FP32).to(BF16))
    for op, args in (
        (ops.up_proj, (i.routed, i.up, i.shared)),
        (ops.down_backward, (i.dx_lat, i.down, i.dx_shared)),
        (ops.weight_grad, (i.x, i.dx_lat)),
    ):
        _same(op(*args, BF16), op(*args, FP32).to(BF16))


def test_shared_joins_the_fp32_sum_last(ops):
    i = _inputs(ops.device)
    plain = ops.gemm(i.routed, i.up.t(), None, FP32)
    _same(ops.up_proj(i.routed, i.up, i.shared, FP32), plain + i.shared.float())
    # A separate BF16 up-projection followed by an add rounds twice and gives other bytes.
    twice = (plain.to(BF16).float() + i.shared.float()).to(BF16)
    assert not torch.equal(ops.up_proj(i.routed, i.up, i.shared), twice)


def test_merge_does_not_round_the_projection_first(ops):
    """1 + 2^-8 + 2^-16 rounds up to 1 + 2^-7. Rounding the projection first loses the tie."""
    routed = torch.zeros(1, L, dtype=BF16, device=ops.device)
    up = torch.zeros(H, L, dtype=BF16, device=ops.device)
    routed[0, 0] = 1.0
    up[:, 0] = 2.0**-8
    routed[0, -1] = 1.0
    up[:, -1] = 2.0**-16
    shared = torch.ones(1, H, dtype=BF16, device=ops.device)
    assert bool((ops.up_proj(routed, up, shared) == 1 + 2.0**-7).all())


def test_golden_is_the_ascending_scalar_sum():
    a, b, r = _randn((3, 40), 0), _randn((40, 5), 1), _randn((3, 5), 2)
    want = torch.empty(3, 5)
    for m in range(3):
        for n in range(5):
            acc = torch.zeros(())
            for k in range(40):
                acc = acc + a[m, k].float() * b[k, n].float()
            want[m, n] = acc + r[m, n].float()
    _same(golden.gemm(a, b, r, FP32), want)


# --- a row's bytes depend only on that row --------------------------------------------------


def _row_outputs(ops, i, rows):
    return (
        ops.down_proj(i.x[rows], i.down),
        ops.up_proj(i.routed[rows], i.up, i.shared[rows]),
        ops.up_proj(i.routed[rows], i.up, i.shared[rows], FP32),  # BF16 can hide a changed sum
        ops.up_backward(i.dy[rows], i.up),
        ops.down_backward(i.dx_lat[rows], i.down, i.dx_shared[rows]),
    )


def test_rows_do_not_depend_on_the_batch(ops):
    big = 1300 if ops.device == "cuda" else T
    i = _inputs(ops.device, big)
    full = _row_outputs(ops, i, slice(None))
    perm = torch.randperm(big, generator=torch.Generator().manual_seed(9)).to(ops.device)
    for got, want in zip(_row_outputs(ops, i, perm), full):
        _same(got, want[perm])
    sizes = (1, 2, 63, 64, 65, 127, 128, 129, 257, 1024, 1025) if ops.device == "cuda" else (1, 17)
    for size in sizes:
        rows = slice(big - size, big)  # also moves every row to another tile position
        for got, want in zip(_row_outputs(ops, i, rows), full):
            _same(got, want[rows])


def test_repeated_runs_are_identical(ops):
    i = _inputs(ops.device)
    first = (*_row_outputs(ops, i, slice(None)), ops.weight_grad(i.x, i.dx_lat))
    for _ in range(5 if ops.device == "cuda" else 1):
        again = (*_row_outputs(ops, i, slice(None)), ops.weight_grad(i.x, i.dx_lat))
        for got, want in zip(again, first):
            _same(got, want)


def test_padding_tokens_do_not_change_the_weight_grad(ops):
    """Zero gradients at the end add nothing, also when they fill the last tile."""
    i = _inputs(ops.device)
    want = ops.weight_grad(i.routed, i.dy)
    for pad in (1, 128 - T, 130 - T):
        x = torch.cat((i.routed, _randn((pad, L), 8, ops.device)))
        dy = torch.cat((i.dy, i.dy.new_zeros(pad, H)))
        _same(ops.weight_grad(x, dy), want)


def test_strided_operands_match_contiguous(ops):
    i = _inputs(ops.device)
    wide = torch.zeros(T, 2 * L, dtype=BF16, device=ops.device)
    wide[:, ::2] = i.routed
    want = ops.up_proj(i.routed, i.up, i.shared)
    _same(ops.up_proj(wide[:, ::2], i.up, i.shared), want)
    _same(ops.up_proj(i.routed, i.up.t().contiguous().t(), i.shared), want)
    _same(ops.up_proj(i.routed, i.up, i.shared.t().contiguous().t()), want)


def test_empty_batch(ops):
    i = _inputs(ops.device, 0)
    assert [list(o.shape) for o in _row_outputs(ops, i, slice(None))] == [
        [0, L],
        [0, H],
        [0, H],
        [0, L],
        [0, H],
    ]
    grad = ops.weight_grad(i.x, i.dx_lat)
    assert list(grad.shape) == [L, H] and not grad.any()


# --- gradients ------------------------------------------------------------------------------


def test_backward_matches_fp64_autograd(ops):
    i = _inputs(ops.device)
    x, down, routed, up, shared = (
        v.double().requires_grad_() for v in (i.x, i.down, i.routed, i.up, i.shared)
    )
    (routed @ up.t() + shared).backward(i.dy.double())
    dlat = i.dx_lat.to(BF16)
    (x @ down.t()).backward(dlat.double())

    def close(got, want):
        torch.testing.assert_close(got.double(), want, rtol=2.0**-8, atol=1e-4 * float(want.std()))

    close(ops.up_backward(i.dy, i.up), routed.grad)
    assert torch.equal(shared.grad, i.dy.double())
    close(ops.weight_grad(i.routed, i.dy), up.grad)
    close(ops.weight_grad(i.x, i.dx_lat), down.grad)
    zero = torch.zeros_like(i.dx_shared)
    close(ops.down_backward(i.dx_lat, i.down, zero), x.grad)


def test_weight_grad_is_canonical_across_microbatches(ops):
    i = _inputs(ops.device)
    want = ops.weight_grad(i.routed, i.dy)
    perm = torch.randperm(T, generator=torch.Generator().manual_seed(3)).to(ops.device)
    # Negative control: the token order is part of the bytes, so it has to be restored.
    assert not torch.equal(ops.weight_grad(i.routed[perm], i.dy[perm]), want)

    session = CanonicalBackwardSession()
    parts = perm.split([1, 30, T - 31])
    keys = [torch.stack((torch.zeros_like(p), p), dim=1) for p in parts]
    slots = [session.register("up", k) for k in keys]
    grads = [
        session.submit_linear("up", s, i.routed[p], i.dy[p], ops.weight_grad)
        for s, p in reversed(list(zip(slots, parts)))
    ]
    assert grads[0] is None and grads[1] is None
    _same(grads[2], want)


def test_block_with_the_route_plan():
    """17a, 17b and 17c together, forward and backward, against FP64 autograd."""
    t, experts = 5, 32
    i = _inputs("cpu", t)
    g = torch.Generator().manual_seed(11)
    ids = torch.rand(t, experts, generator=g).topk(16, -1).indices
    weights = torch.rand(t, 16, generator=g)
    scale = _randn((experts, L), 12)  # each expert is an elementwise scale
    plan = plan_golden.build_plan(ids, experts)
    expert = ids.reshape(-1)[plan.perm]

    x_lat = golden.down_proj(i.x, i.down)
    rows, p = plan_golden.dispatch(x_lat, weights, plan)
    y_rows = p.reshape(-1, 1) * (rows.float() * scale[expert].float())
    routed = plan_golden.combine(y_rows, plan)
    out = golden.up_proj(routed, i.up, i.shared)

    x = i.x.double().requires_grad_()
    lat = x @ i.down.double().t()
    mix = torch.einsum("ts,tsh->th", weights.double(), scale.double()[ids])
    want = (lat * mix) @ i.up.double().t() + i.shared.double()
    want.backward(i.dy.double())
    want = want.detach()
    assert float((out.double() - want).norm() / want.norm()) < 1e-2

    dy_rows = plan_golden.combine_backward(golden.up_backward(i.dy, i.up), plan)
    dx_rows = dy_rows.float() * p.reshape(-1, 1) * scale[expert].float()
    dx_lat = plan_golden.dispatch_backward(dx_rows, plan)
    dx = golden.down_backward(dx_lat, i.down, torch.zeros_like(i.x))
    assert float((dx.double() - x.grad).norm() / x.grad.norm()) < 1e-2


# --- negative cases -------------------------------------------------------------------------


def test_missing_shared_operand_is_rejected(ops):
    i = _inputs(ops.device, 2)
    with pytest.raises(ValueError, match="shared is required"):
        ops.up_proj(i.routed, i.up, None)
    with pytest.raises(ValueError, match="dx_shared is required"):
        ops.down_backward(i.dx_lat, i.down, None)


def test_shared_at_latent_width_is_rejected(ops):
    """The shared expert joins at 3072, after the up-projection, never at 1536."""
    i = _inputs(ops.device, 2)
    with pytest.raises(ValueError, match="accumulate input must be"):
        ops.up_proj(i.routed, i.up, i.routed)
    with pytest.raises(ValueError, match="accumulate input must be"):
        ops.up_proj(i.routed, i.up, i.shared[:1])


def test_swapped_projections_are_rejected(ops):
    i = _inputs(ops.device, 2)
    with pytest.raises(ValueError, match="weight must be"):
        ops.down_proj(i.x, i.up)
    with pytest.raises(ValueError, match="weight must be"):
        ops.up_proj(i.routed, i.down, i.shared)


def test_other_dtypes_are_rejected(ops):
    i = _inputs(ops.device, 2)
    with pytest.raises(TypeError, match="operands must be BF16"):
        ops.up_proj(i.routed.float(), i.up, i.shared)  # the FP32 sum must be rounded by combine
    with pytest.raises(TypeError, match="operands must be BF16"):
        ops.down_proj(i.x, i.down.half())
    with pytest.raises(TypeError, match="accumulate input must be"):
        ops.up_proj(i.routed, i.up, i.shared.half())
    with pytest.raises(TypeError, match="output must be"):
        ops.up_proj(i.routed, i.up, i.shared, torch.float16)


def test_cuda_entry_rejects_cpu_tensors(cuda_ops):
    """No silent fallback to the golden or to cuBLAS."""
    i = _inputs("cpu", 2)
    with pytest.raises(RuntimeError, match="need"):
        cuda_ops.down_proj_cuda(i.x, i.down)


# --- CUDA only ------------------------------------------------------------------------------


@needs_cuda
@pytest.mark.parametrize("spread", [0, 12])
def test_both_tiles_give_the_same_bytes(cuda_ops, spread):
    """The tile is chosen by output size, so a row's bytes hold only if the tiles agree.

    ``spread`` scales every element by a random power of two, so the sum depends on its order.
    """

    def wide_range(x, seed):
        g = torch.Generator(device="cuda").manual_seed(seed)
        return x * 2.0 ** torch.randint(-spread, spread + 1, x.shape, generator=g, device="cuda")

    for t in (1, T, 1000, 1024):
        i = _inputs("cuda", t)
        x, routed, dy, down, up = (
            wide_range(v, s).to(BF16)
            for s, v in enumerate((i.x, i.routed, i.dy, i.down, i.up), start=30)
        )
        for a, b, residual in (
            (x, down.t(), None),
            (routed, up.t(), i.shared),
            (dy, up, None),
            (routed, down, i.dx_shared),
            (dy.t(), routed, None),
            (routed.t(), x, None),
        ):
            narrow, wide = (
                cuda_ops.gemm_cuda(a, b, residual, FP32, tile)
                for tile in (cuda_ops.TILE, cuda_ops.WIDE_TILE)
            )
            _same(wide, narrow)


@needs_cuda
def test_rows_keep_their_bytes_across_the_tile_switch(cuda_ops):
    t = 4200
    i = _inputs("cuda", t)
    assert t * H >= cuda_ops.WIDE_FROM > 1000 * H
    full = cuda_ops.up_proj_cuda(i.routed, i.up, i.shared, FP32)
    for rows in (slice(0, 1000), slice(3111, 3112), slice(3300, t)):
        _same(cuda_ops.up_proj_cuda(i.routed[rows], i.up, i.shared[rows], FP32), full[rows])


@needs_cuda
def test_cuda_graph_replay_matches_eager(cuda_ops):
    i = _inputs("cuda")
    routed, shared = i.routed.clone(), i.shared.clone()
    cuda_ops.up_proj_cuda(routed, i.up, shared)  # compile outside the capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = cuda_ops.up_proj_cuda(routed, i.up, shared)
    for seed in (20, 21):
        routed.copy_(_randn(routed.shape, seed, "cuda"))
        shared.copy_(_randn(shared.shape, seed + 10, "cuda"))
        graph.replay()
        torch.cuda.synchronize()
        _same(out, cuda_ops.up_proj_cuda(routed, i.up, shared))
