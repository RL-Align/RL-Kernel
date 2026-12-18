# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Item 27: reduced 4-layer KDA+DSA+MoE chain on real Kimi-K3.1 tensors (H20, strict env).

Needs the real-tensor cache (``K31_TEXT4L_CACHE`` or /root/autodl-tmp/work/k31_text4l), a CUDA SM90
device, ``CUBLAS_WORKSPACE_CONFIG=:16:8`` and ``CUBLASLT_WORKSPACE_SIZE=1`` before the process
starts.
"""

import json
import os

import pytest
import torch

from rl_engine.validation.k31_chain import weights as W
from rl_engine.validation.k31_chain.ops import kda_short_conv, kda_short_conv_step

_ok, _why = W.cache_available()
pytestmark = [
    pytest.mark.skipif(not _ok, reason=_why or "tensor cache missing"),
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (H20)"),
    pytest.mark.skipif(
        os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":16:8"
        or os.environ.get("CUBLASLT_WORKSPACE_SIZE") != "1",
        reason="strict det-GEMM env (CUBLAS_WORKSPACE_CONFIG=:16:8 CUBLASLT_WORKSPACE_SIZE=1)",
    ),
]


@pytest.fixture(scope="module")
def matrix():
    from rl_engine.validation.k31_chain.chain import build_fixture
    from rl_engine.validation.k31_chain.config import DEFAULT_LENGTHS, DEFAULT_SEED
    from rl_engine.validation.k31_chain.matrix import Matrix

    w = W.ChainWeights(layers=4)
    fx = build_fixture(w, DEFAULT_LENGTHS, DEFAULT_SEED)
    return Matrix(w, fx)


def test_manifest_provenance():
    s = W.verify_manifest()
    assert s["tensors"] >= 111 + 3 * 96
    m = json.load(open(os.path.join(W.cache_dir(), "manifest.json")))
    for layer in ("1", "2", "3"):
        assert len(m["expert_subsets"][layer]) == 32
        cal = m["expert_calibration"][layer]
        assert cal["router_tokens"] == 2848 and cal["subset"] == m["expert_subsets"][layer]
    ent = m["tensors"][
        "language_model.model.layers.1.block_sparse_moe.experts.%d.w1.weight_packed"
        % m["expert_subsets"]["1"][0]
    ]
    assert (
        ent["dtype"] == "U8"
        and len(ent["sha256"]) == 64
        and ent["source_shard"].endswith(".safetensors")
    )


def test_manifest_fails_closed(tmp_path):
    with pytest.raises(Exception):
        W.verify_manifest(str(tmp_path))
    ok, why = W.cache_available(str(tmp_path))
    assert not ok and "manifest" in why
    with pytest.raises(W.CacheMissingError):
        W.ChainWeights(str(tmp_path))


def test_fixture_has_dsa_selection_window(matrix):
    assert max(matrix.fx.lengths) > 2048
    assert matrix.w.layers[3].kind == "dsa" and all(lw.kind == "kda" for lw in matrix.w.layers[:3])
    assert matrix.w.layers[0].mlp == "dense" and matrix.w.layers[1].mlp == "moe"


def test_short_conv_step_equals_prefill_and_chunking():
    torch.manual_seed(0)
    c = 256
    x = torch.randn(40, c, device="cuda").bfloat16()
    w = torch.randn(c, 4, device="cuda")
    y_full, st = kda_short_conv(x, w, [0, 40])
    y1, s1 = kda_short_conv(x[:17], w, [0, 17])
    y2, s2 = kda_short_conv(x[17:], w, [0, 23], s1)
    assert torch.equal(torch.cat([y1, y2]), y_full) and torch.equal(s2, st)
    pool = torch.zeros(3, 3, c, dtype=torch.bfloat16, device="cuda")
    slot = torch.tensor([2], dtype=torch.int64, device="cuda")
    ys = torch.cat([kda_short_conv_step(x[t : t + 1], w, pool, slot) for t in range(40)])
    assert torch.equal(ys, y_full) and torch.equal(pool[2:3], st)
    with pytest.raises(ValueError):
        kda_short_conv(x, w.double(), [0, 40])
    with pytest.raises(ValueError):
        kda_short_conv(x, w, [0, 39])


def test_A0_strict_train_vs_rollout_bitwise(matrix):
    row = matrix.A0()
    assert row["bitwise_zero"], row["first_drift"]
    assert row["compared_boundaries"] >= 100 and row["trace_identical"]


def test_C0_batch_composition(matrix):
    assert matrix.C0()["bitwise_zero"]


def test_C1_request_reorder(matrix):
    assert matrix.C1()["bitwise_zero"]


def test_C2_run_to_run(matrix):
    assert matrix.C2()["bitwise_zero"]


def test_backward_rows_bitwise(matrix):
    row = matrix.backward_rows()
    assert row["bitwise_zero"] and row["grad_boundaries"] == 6


@pytest.mark.parametrize("key", ["A1", "A2", "A3", "A4", "A5"])
def test_ablation_detected_with_correct_first_drift(matrix, key):
    row = matrix.ablation(key)
    assert row["detected"], f"{key} not detected"
    f = row["first_drift"]
    assert row["first_drift_correct"], (key, f, row["expected_first_drift"])
    assert row["growth"][0]["mismatch_rows"] > 0


def test_hf_reference_reports_drift_not_zero(matrix):
    d = matrix.hf_reference()
    assert not d["bitwise_zero"] and d["first_drift"] is not None
    assert d["logp_max_abs_diff"] > 0 and d["rows"] == matrix.fx.total


def test_restricted_router_never_selects_excluded_experts(matrix):
    r = matrix.strict.run_train(matrix.fx)
    for li in (1, 2, 3):
        ids = r.store.buf[(li, "router", "moe_ids")].long()
        allowed = matrix.w.layers[li].expert_mask
        assert bool(allowed[ids].all())
        assert ids.shape[1] == 16


def test_unknown_ablation_fails_closed(matrix):
    with pytest.raises(KeyError):
        matrix.ablation("A9")


def test_strict_chain_calls_cuda_short_conv_kernel(matrix, monkeypatch):
    """The strict chain routes q/k/v conv through the CUDA kernel and fails closed without it."""
    from rl_engine.ops.linear_attn import k31_short_conv as kern
    from rl_engine.validation.k31_chain import chain as C

    assert C.StrictOps().meta("conv").profile == kern.K31_SHORT_CONV_PROFILE
    calls = {"fwd": 0, "dec": 0}
    real = kern._C

    class Spy:
        def __getattr__(self, n):
            return getattr(real, n)

        def k31_kda_short_conv_fwd(self, *a):
            calls["fwd"] += 1
            return real.k31_kda_short_conv_fwd(*a)

        def k31_kda_short_conv_decode(self, *a):
            calls["dec"] += 1
            return real.k31_kda_short_conv_decode(*a)

    monkeypatch.setattr(kern, "_C", Spy())
    chain = C.K31Chain(matrix.w)
    chain.run_train(matrix.fx, record=False)
    assert calls["fwd"] == 9  # 3 KDA layers x q/k/v, one packed call each
    chain.run_rollout(matrix.fx, record=False)
    assert calls["fwd"] > 9 and calls["dec"] == 9 * 16  # 16 decode steps x 3 layers x q/k/v

    class Missing:
        def __getattr__(self, n):
            if n.startswith("k31_kda_short_conv"):
                raise AttributeError(n)
            return getattr(real, n)

    monkeypatch.setattr(kern, "_C", Missing())
    with pytest.raises(RuntimeError, match="no silent fallback"):
        C.K31Chain(matrix.w).run_train(matrix.fx, record=False)


def test_cuda_short_conv_vs_torch_standin_on_real_conv_weights(matrix):
    """Kernel vs the chain's former torch stand-in (real layer 0..2 conv weights).

    NOT byte-equal by construction: the kernel's golden is the exp2-based SiLU while the stand-in
    uses ``F.silu``. The final conv state is exactly equal, y differs in rare last-ulp elements.
    """
    from rl_engine.validation.k31_chain import chain as C

    ops = C.StrictOps()
    torch.manual_seed(1)
    n = 700
    for li in range(3):
        for s in "qkv":
            w = matrix.w.layers[li].t[f"self_attn.{s}_conv1d.weight"].reshape(-1, 4)
            assert w.dtype == torch.float32 and w.is_contiguous()
            x = (torch.randn(n, w.shape[0], device=w.device) * 3).bfloat16()
            y_k, f_k = ops.conv_prefill(x, w, [0, 300, n])
            y_t, f_t = kda_short_conv(x, w, [0, 300, n])
            assert torch.equal(f_k, f_t.transpose(1, 2))
            assert (y_k != y_t).float().mean().item() < 1e-3
            assert (y_k.float() - y_t.float()).abs().max().item() <= 0.0079  # 1 bf16 ulp at |y|~1
