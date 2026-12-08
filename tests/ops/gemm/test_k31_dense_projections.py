# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kimi-K3.1 dense projections (RFC #924 item 09): strict GEMM profiles on every K3.1 shape.

For each projection family and each available strict profile:

* forward and input-gradient rows are byte-identical whether a token is computed alone
  (decode), in a small batch or in the full batch (prefill);
* every rollout-side fused projection, sliced to a part, equals that part's split projection;
* the tree profile's scalar fallback is reported and fails closed unless allowed.

``tree`` needs the compiled det_gemm kernels; ``nosplitk`` needs SM90 and the cuBLASLt startup
contract (``CUBLAS_WORKSPACE_CONFIG=:16:8 CUBLASLT_WORKSPACE_SIZE=1``).
"""

from __future__ import annotations

import os

import pytest
import torch

from rl_engine.contracts.operators.dense_projections import (
    det_gemm_tree_route,
    kimi_k31_dense_projection_contract,
)
from tests.contracts.operators.test_dense_projections_contract import K31_CONFIG

CONTRACT = kimi_k31_dense_projection_contract(K31_CONFIG)
T = 129  # not a multiple of the 128-row SM90 tile, so full-batch rows are padded
SUBSETS = ((0, 1), (5, 12), (64, 129))


def _has_tree() -> bool:
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    from rl_engine.backends.extension import _C, _EXT_AVAILABLE

    return _EXT_AVAILABLE and hasattr(_C, "det_gemm_fwd_rhs_transposed")


def _has_nosplitk() -> bool:
    return (
        torch.cuda.is_available()
        and torch.version.hip is None
        and torch.cuda.get_device_capability()[0] == 9
        and os.getenv("CUBLAS_WORKSPACE_CONFIG", "") == ":16:8"
        and os.getenv("CUBLASLT_WORKSPACE_SIZE", "") == "1"
    )


def _sm90_tree_compiled() -> bool:
    if not _has_tree():
        return False
    from rl_engine.backends.extension import _C

    return bool(_C.det_gemm_sm90_compiled()) and torch.cuda.get_device_capability()[0] >= 9


PROFILES = [
    pytest.param("tree", marks=pytest.mark.skipif(not _has_tree(), reason="needs det_gemm")),
    pytest.param(
        "nosplitk",
        marks=pytest.mark.skipif(not _has_nosplitk(), reason="needs SM90 + cuBLASLt contract"),
    ),
]
SHAPES = sorted(CONTRACT.shape_families().items())  # one representative family per shape


def _weight(out_f, in_f, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(out_f, in_f, device="cuda", generator=gen) * in_f**-0.5).to(torch.bfloat16)


def _x(rows, in_f, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(rows, in_f, device="cuda", generator=gen).to(torch.bfloat16)


def _fwd_dx(x, w, dy, family, profile):
    from rl_engine.ops.gemm.k31_projection import k31_projection

    xg = x.clone().requires_grad_()
    y = k31_projection(xg, w, family=family, profile=profile, allow_scalar=True)
    (dx,) = torch.autograd.grad(y, xg, dy)
    return y.detach(), dx


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("shape, names", SHAPES, ids=[n[0] for _, n in SHAPES])
def test_rows_are_batch_invariant(shape, names, profile):
    """Decode (1 row), small batches and the full batch give the same bytes per token."""
    family = CONTRACT.families[names[0]]
    out_f, in_f = shape
    w = _weight(out_f, in_f, seed=out_f + in_f)
    x = _x(T, in_f, seed=1)
    dy = _x(T, out_f, seed=2)
    y_full, dx_full = _fwd_dx(x, w, dy, family, profile)
    assert y_full.shape == (T, out_f) and dx_full.shape == (T, in_f)
    for lo, hi in SUBSETS:
        y, dx = _fwd_dx(x[lo:hi], w, dy[lo:hi], family, profile)
        assert torch.equal(y, y_full[lo:hi]), f"forward rows {lo}:{hi} differ"
        assert torch.equal(dx, dx_full[lo:hi]), f"dx rows {lo}:{hi} differ"


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("name", sorted(CONTRACT.fused))
def test_fused_rollout_projection_equals_split_projections(name, profile):
    """SGLang's fused GEMM, sliced per part, equals the trainer's split GEMMs byte for byte.

    For ``tree`` this holds by construction (same route). For ``nosplitk`` it is a measured
    qualification of the cuBLASLt build (H200, CUDA 13.0: all five forms), like
    ``NOSPLITK_PAD_OUT``; a failure on another build means that build is not qualified."""
    from rl_engine.ops.gemm.k31_projection import k31_fused_projection, k31_projection

    fused = CONTRACT.fused[name]
    parts = [CONTRACT.families[p] for p in fused.parts]
    weights = [_weight(*p.shape, seed=10 + i) for i, p in enumerate(parts)]
    x = _x(T, fused.in_features, seed=3)
    with torch.no_grad():
        got = k31_fused_projection(x, weights, fused=fused, profile=profile, allow_scalar=True)
        for part, w, y in zip(parts, weights, got, strict=True):
            ref = k31_projection(x, w, family=part, profile=profile, allow_scalar=True)
            assert torch.equal(y, ref), f"{part.name} slice of {name} differs"


@pytest.mark.parametrize("profile", PROFILES)
def test_weight_gradient_is_deterministic(profile):
    from rl_engine.ops.gemm.k31_projection import k31_projection

    family = CONTRACT.families["mla.q_a_proj"]
    w = _weight(*family.shape, seed=5)
    x, dy = _x(T, family.in_features, 6), _x(T, family.out_features, 7)

    def dw():
        wg = w.clone().requires_grad_()
        y = k31_projection(x, wg, family=family, profile=profile)
        return torch.autograd.grad(y, wg, dy)[0]

    a, b = dw(), dw()
    assert a.shape == family.shape and a.dtype == torch.bfloat16
    assert torch.equal(a, b)


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("name", ["kda.q_proj", "mla.kv_b_proj", "mlp.down_proj"])
def test_accuracy_vs_fp64(name, profile):
    from rl_engine.ops.gemm.k31_projection import k31_projection

    family = CONTRACT.families[name]
    w = _weight(*family.shape, seed=8)
    x = _x(64, family.in_features, seed=9)
    with torch.no_grad():
        y = k31_projection(x, w, family=family, profile=profile, allow_scalar=True)
    ref = x.double() @ w.double().t()
    rel = float((y.double() - ref).norm() / ref.norm())
    # One BF16 rounding is ~2e-3 relative L2; the tree adds one rounding per level.
    assert rel < (4e-3 if profile == "nosplitk" else 1.5e-2), rel


@pytest.mark.skipif(not _has_tree(), reason="needs det_gemm")
def test_tree_scalar_fallback_fails_closed_and_is_reported():
    from rl_engine.ops.gemm.k31_projection import k31_projection, projection_provenance

    family = CONTRACT.families["kda.b_proj"]  # N = 96: never the SM90 path
    w = _weight(*family.shape, seed=11)
    x = _x(4, family.in_features, seed=12)
    with pytest.raises(RuntimeError, match="scalar kernel"):
        k31_projection(x, w, family=family, profile="tree")
    info = projection_provenance(*family.shape, profile="tree")
    assert info["routes"]["fwd"] == "scalar" and info["scalar_leaf_widths"]["fwd"] == [28]
    assert k31_projection(x, w, family=family, profile="tree", allow_scalar=True).shape == (4, 96)


@pytest.mark.skipif(not _sm90_tree_compiled(), reason="needs the SM90 det_gemm kernel")
def test_tree_column_slice_breaks_when_the_route_changes():
    """A part whose split GEMM takes the scalar route differs from its slice of a fused GEMM
    that takes the SM90 route (different leaf widths): fusing must not change the route."""
    from rl_engine.ops.gemm.k31_projection import projection_provenance

    from rl_engine.backends.extension import _C

    b = _weight(96, 7168, seed=13)  # kda.b_proj
    pad = _weight(32, 7168, seed=14)  # make the fused N a multiple of 64
    x = _x(T, 7168, seed=15)
    split = _C.det_gemm_fwd_rhs_transposed(x, b)
    fused = _C.det_gemm_fwd_rhs_transposed(x, torch.cat([b, pad]))[:, :96]
    assert projection_provenance(96, 7168, profile="tree")["routes"]["fwd"] == "scalar"
    assert projection_provenance(128, 7168, profile="tree")["routes"]["fwd"] == "sm90"
    assert not torch.equal(split, fused)


def _split_levels(rows: int, n: int, k: int, max_levels: int) -> int:
    """Split levels ``gemm_dispatch`` picks (mirrors ``tree_split_levels``; 0 = serial)."""
    route = det_gemm_tree_route(n, k, sm90_compiled=True, sm_major=9)
    if route != "sm90":
        return 0
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    out_tiles = -(-n // 64) * -(-rows // 128)
    levels = 0
    while levels < max_levels and (out_tiles << levels) < sms and (k // 32) >> (levels + 1) >= 1:
        levels += 1
    return levels


@pytest.mark.skipif(not _sm90_tree_compiled(), reason="needs the SM90 det_gemm kernel")
@pytest.mark.parametrize("rows", [1, 7, 129, 1024])
@pytest.mark.parametrize("shape, names", SHAPES, ids=[n[0] for _, n in SHAPES])
def test_tree_split_k_is_byte_identical(shape, names, rows, monkeypatch):
    """Splitting the top of the K tree across CTAs (decode / narrow N) changes no byte.

    Only GEMMs that actually split are compared; a case where neither the forward nor dx splits
    on this GPU is skipped rather than comparing the serial result with itself.
    """
    from rl_engine.backends.extension import _C

    out_f, in_f = shape
    gemms = {"forward": (out_f, in_f), "dx": (in_f, out_f)}  # (N, K) of each GEMM
    split = {name: _split_levels(rows, n, k, 4) for name, (n, k) in gemms.items()}
    if not any(split.values()):
        pytest.skip(f"no split-K at {rows} rows for {shape} on this GPU")
    w = _weight(out_f, in_f, seed=out_f + 3)
    x, dy = _x(rows, in_f, seed=31), _x(rows, out_f, seed=32)

    def run(levels):
        monkeypatch.setenv("RL_KERNEL_DET_GEMM_MAX_TREE_SPLIT", str(levels))
        return dict(forward=_C.det_gemm_fwd_rhs_transposed(x, w), dx=_C.det_gemm_fwd(dy, w))

    serial = run(0)
    for levels in (1, 4):
        got = run(levels)
        for name in gemms:
            if split[name]:
                assert torch.equal(got[name], serial[name]), f"{name} differs at {levels} levels"


def test_split_k_matrix_exercises_the_split():
    """The parametrization above must contain split cases (decode on narrow outputs)."""
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU to read the SM count")
    if torch.cuda.get_device_properties(0).multi_processor_count < 64:
        pytest.skip("the expectations below assume at least 64 SMs")
    assert _split_levels(1, 128, 7168, 4) == 4  # kda.f_a_proj decode
    assert _split_levels(1, 1536, 7168, 4) > 0  # mla.q_a_proj decode
    assert sum(_split_levels(r, *s, 4) > 0 for s, _ in SHAPES for r in (1, 7)) >= 10


@pytest.mark.skipif(not _has_nosplitk(), reason="needs SM90 + cuBLASLt contract")
@pytest.mark.parametrize("name", ["kda.b_proj", "dsa.indexer.weights_proj", "kda.f_a_proj"])
def test_nosplitk_narrow_outputs_are_invariant_at_every_row_count(name):
    """Decode (M = 1) included: plain cuBLASLt [96, 7168] fails at M = 1; the padded forward
    the contract prescribes must not."""
    from rl_engine.ops.gemm.k31_projection import k31_projection, projection_provenance

    family = CONTRACT.families[name]
    w = _weight(*family.shape, seed=41)
    x = _x(4096, family.in_features, seed=42)
    with torch.no_grad():
        ref = k31_projection(x, w, family=family, profile="nosplitk")
        for m in (1, 2, 3, 7, 8, 16, 31, 64, 127, 128, 129, 512, 2048):
            y = k31_projection(x[:m], w, family=family, profile="nosplitk")
            assert torch.equal(y, ref[:m]), f"M = {m} differs"
    info = projection_provenance(*family.shape, profile="nosplitk")
    assert info["forward_padded_to"] == (128 if name == "kda.b_proj" else None)


def test_profile_and_shape_validation():
    from rl_engine.ops.gemm.k31_projection import k31_projection

    family = CONTRACT.families["kda.f_a_proj"]
    w = torch.zeros(family.shape, dtype=torch.bfloat16)
    x = torch.zeros(2, family.in_features, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="CUDA"):
        k31_projection(x, w, family=family, profile="tree")
    with pytest.raises(ValueError, match=r"weight must be \[128, 7168\]"):
        k31_projection(x, w[:64], family=family, profile="tree")
    with pytest.raises(ValueError, match="BF16"):
        k31_projection(x.float(), w, family=family, profile="tree")
    if torch.cuda.is_available():
        with pytest.raises(ValueError, match="profile"):
            k31_projection(x.cuda(), w.cuda(), family=family, profile="cublas")
