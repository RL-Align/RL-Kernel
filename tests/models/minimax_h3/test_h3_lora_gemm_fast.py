# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""``lora_gemm="fast"`` (``h3-parallel-lora-fast-v1``): the BF16-valued LoRA products on the base
GEMM.

CPU: the option's checks, the grid field, the refiner context and the rollout report's replay of
the recorded setting. GPU: with ``"fast"`` the four BF16-valued products (``z = x A^T`` and ``dy B``
of the column and row targets) are exactly ``base_gemm.gemm`` with FP32 output, unit by unit as in
``"ieee"``, and every product with an FP32 operand stays the ``ieee`` GEMM; FP32 adapters run
``ieee`` in both settings; the errors to FP64 stay at the ``ieee`` run's. TP / SP / CP equal the
canonical ``Grid(1, 1)`` run bitwise with ``"fast"``: ``test_h3_parallel_lora``'s grid test runs
both settings.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from rl_engine.backends.cuda.model_specific.minimax_h3 import base_gemm as bg
from rl_engine.backends.cuda.model_specific.minimax_h3 import parallel as par
from rl_engine.backends.cuda.model_specific.minimax_h3 import parallel_lora as pl
from rl_engine.backends.shared.triton.gemm import h3_projection as g
from rl_engine.distributed.algorithms.hierarchical import tree_add
from rl_engine.validation.models import h3_lora, h3_tp

F32 = torch.float32
SCALE = 2.0


class TestOption:
    def test_contracts(self):
        assert pl.GEMMS == {"ieee": "h3-parallel-lora-v2", "fast": "h3-parallel-lora-fast-v1"}
        assert pl.GEMMS["ieee"] == pl.CONTRACT
        with pytest.raises(ValueError, match="unknown LoRA gemm 'tc'"):
            pl.check_gemm("tc")

    def test_the_grid_defaults_to_ieee_and_make_grid_refuses_before_any_group(self):
        assert h3_tp.Grid(1, 1, 0, 0).lora_gemm == "ieee"
        with pytest.raises(ValueError, match="unknown LoRA gemm"):
            h3_tp.make_grid(1, 1, lora_gemm="tc")  # no process group exists here

    def test_the_linears_refuse_an_unknown_gemm(self):
        x = torch.zeros(4, 64)
        with pytest.raises(ValueError, match="unknown LoRA gemm"):
            pl.column_parallel_lora_linear(
                x,
                [torch.zeros(64, 64)],
                [(torch.zeros(2, 64), [torch.zeros(64, 2)])],
                2.0,
                gemm="x",
            )
        with pytest.raises(ValueError, match="unknown LoRA gemm"):
            pl.row_parallel_lora_linear(
                x, torch.zeros(8, 64), torch.zeros(2, 64), torch.zeros(8, 2), 2.0, gemm="x"
            )

    def test_the_refiner_runs_the_contexts_gemm_and_gets_its_own_back(self):
        blocks = [torch.nn.Module(), torch.nn.Module()]
        blocks[1].__dict__[h3_lora.REFINER_GEMM_ATTR] = "ieee"
        model = SimpleNamespace(token_refiner=SimpleNamespace(refiner_blocks=blocks))
        with h3_lora.refiner_lora_gemm(model, "fast"):
            assert all(b.__dict__[h3_lora.REFINER_GEMM_ATTR] == "fast" for b in blocks)
        assert h3_lora.REFINER_GEMM_ATTR not in blocks[0].__dict__
        assert blocks[1].__dict__[h3_lora.REFINER_GEMM_ATTR] == "ieee"
        with pytest.raises(ValueError, match="unknown LoRA gemm"):
            with h3_lora.refiner_lora_gemm(model, "tc"):
                pass

    def test_the_canonical_replay_runs_the_recorded_gemm(self):
        from tools.validation.models import h3_omni_rollout_report as tool

        engine = {
            "install": [{"attention": "fa4", "strict_boundaries": False, "lora_gemm": "fast"}]
        }
        assert tool.canonical_lora_gemm(engine, None) == "fast"
        assert tool.canonical_lora_gemm(engine, "fast") == "fast"
        with pytest.raises(ValueError, match="differs from the engine run's 'fast'"):
            tool.canonical_lora_gemm(engine, "ieee")
        assert tool.canonical_lora_gemm({"install": [{"attention": "h3_full"}]}, None) == "ieee"
        assert tool.canonical_lora_gemm({}, "fast") == "fast"


# --- GPU --------------------------------------------------------------------------------------


def _needs_gpu():
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    pytest.importorskip("triton")


def _case(k, n, t=96, r=64, seed=0):
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(t, k, generator=gen).bfloat16().cuda()
    w = (torch.randn(n, k, generator=gen) / k**0.5).bfloat16().cuda()
    a = (torch.randn(r, k, generator=gen) / r).bfloat16().cuda()
    b = (torch.randn(n, r, generator=gen) * 0.02).bfloat16().cuda()
    dy = torch.randn(t, n, generator=gen).bfloat16().cuda()
    return x, w, a, b, dy


def _leaf(t):
    return t.detach().clone().requires_grad_(True)


def _run(kind, x, w, a, b, dy, gemm):
    xs, al, bl = _leaf(x), _leaf(a), _leaf(b)
    if kind == "col":
        (y,) = pl.column_parallel_lora_linear(xs, [w], [(al, [bl])], SCALE, gemm=gemm)
    else:
        y = pl.row_parallel_lora_linear(xs, w, al, bl, SCALE, gemm=gemm)
    y.backward(dy)
    return y.detach(), xs.grad, al.grad, bl.grad


def _fast(a, b, **kw):
    return bg.gemm(a, b, out_dtype=F32, **kw)


def _units(a, b, local=par.UNITS, *, cols_of_a=True):
    """FP32 tree of ``fast`` over the 8 units: K-units of ``a @ b.T`` (row ``z``) or N-units of
    ``dy B`` (column ``dz``)."""

    if cols_of_a:  # z = sum_K x A^T, K-units
        u = a.shape[1] // local
        return tree_add(
            [
                _fast(a[:, i * u : (i + 1) * u], b[:, i * u : (i + 1) * u], b_t=True)
                for i in range(local)
            ]
        )
    u = a.shape[1] // local  # dz = sum_N dy B, N-units
    return tree_add(
        [_fast(a[:, j * u : (j + 1) * u], b[j * u : (j + 1) * u]) for j in range(local)]
    )


def _expected(kind, x, w, a, b, dy):
    """The ``"fast"`` program written out: the four BF16-valued products on ``base_gemm.gemm``,
    the rest ``ieee`` (``gemm_f32``), in the order of ``parallel_lora`` at ``tp=1``."""

    if kind == "col":
        z = _fast(x, a, b_t=True)
        base = par.kernel_of("projection")(x, w, b_t=True, out_dtype=F32)
        y = (base + SCALE * g.gemm_f32(z, b, b_t=True)).to(x.dtype)
        dz = _units(dy, b, cols_of_a=False) * SCALE
        u, kernel = dy.shape[1] // par.UNITS, par.kernel_of("projection")
        base_dx = tree_add(
            [
                kernel(dy[:, j * u : (j + 1) * u], w[j * u : (j + 1) * u], out_dtype=F32)
                for j in range(par.UNITS)
            ]
        )
        dx = (base_dx + g.gemm_f32(dz.contiguous(), a.float())).to(x.dtype)
    else:
        z = _units(x, a)
        base = par._units_partial(x, w, 1)
        y = (base + SCALE * g.gemm_f32(z, b, b_t=True)).to(x.dtype)
        dz = _fast(dy, b) * SCALE
        dx = (bg.gemm(dy, w, out_dtype=F32) + g.gemm_f32(dz, a.float())).to(x.dtype)
    da = g.gemm_f32(dz, x.float(), a_t=True).to(a.dtype)
    db = (g.gemm_f32(dy, z, a_t=True) * SCALE).to(b.dtype)
    return y, dx, da, db


@pytest.mark.parametrize("kind", ["col", "row"])
def test_fast_runs_the_base_gemm_for_the_bf16_valued_products_only(kind):
    _needs_gpu()
    k, n = (1792, 2048) if kind == "col" else (2048, 1792)
    x, w, a, b, dy = _case(k, n, seed=11)
    got = _run(kind, x, w, a, b, dy, "fast")
    for name, o, e in zip(("y", "dx", "dA", "dB"), got, _expected(kind, x, w, a, b, dy)):
        assert torch.equal(o, e), (kind, name)


@pytest.mark.parametrize("kind", ["col", "row"])
def test_fp32_adapters_run_ieee_in_both_settings(kind):
    _needs_gpu()
    k, n = (896, 1024) if kind == "col" else (1024, 896)
    x, w, a, b, dy = _case(k, n, seed=12)
    a, b = a.float(), b.float()
    for i, j in zip(_run(kind, x, w, a, b, dy, "fast"), _run(kind, x, w, a, b, dy, "ieee")):
        assert torch.equal(i, j)


@pytest.mark.parametrize("kind", ["col", "row"])
def test_fast_errors_against_fp64_stay_at_ieee(kind):
    """Recipe shapes (K = 5376 / 7168). Every output is BF16-rounded, so ``"fast"``'s tile-order
    error (~6e-6 rel. L2 in FP32) stays under the rounding: within 5 % of the ``ieee`` run's."""

    _needs_gpu()
    k, n = (5376, 7168) if kind == "col" else (7168, 5376)
    x, w, a, b, dy = _case(k, n, t=256, seed=13)
    xd, wd, ad, bd, dyd = (t.double() for t in (x, w, a, b, dy))
    z = xd @ ad.t()
    dz = SCALE * dyd @ bd
    ref = (xd @ wd.t() + SCALE * z @ bd.t(), dyd @ wd + dz @ ad, dz.t() @ xd, SCALE * dyd.t() @ z)

    def rel(o, r):
        return float((o.double() - r).norm() / r.norm())

    fast, ieee = _run(kind, x, w, a, b, dy, "fast"), _run(kind, x, w, a, b, dy, "ieee")
    for name, f, i, r in zip(("y", "dx", "dA", "dB"), fast, ieee, ref):
        assert rel(f, r) <= 1.05 * rel(i, r) + 1e-6, (name, rel(f, r), rel(i, r))
