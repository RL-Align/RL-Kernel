# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""ARITH v5 (= v4 with quack as the BF16 GEMM): trainer == rollout, bitwise.

What v5 adds to v4 is one risk: a quack GEMM over a K shard is not a subtree of the full GEMM, so
every row-parallel GEMM must say which canonical K slices it holds. On the CPU quack is replaced by
a fold that is row- and column-independent but, like quack, *not* TP-consistent by itself: a call
site that forgets its slices breaks the equality here. The v4 seam tests that do not spell out the
K-tree run again under v5 (imported below). The ``gpu`` tests run the real quack.
"""

from __future__ import annotations

import sys
import types

import pytest
import torch

from rl_engine.integrations.common import kimi_k31_strict_env as contract
from rl_engine.integrations.common import kimi_k31_strict_math as sm

from . import test_k31_v4_lora_seams as lora_seams

# collected again here, under the autouse v5 fixture
from .test_k31_v4_decode_rows import (  # noqa: F401
    test_batched_decode_equals_per_request,
    test_changed_mxfp4_bytes_fail_before_the_logits_or_at_the_next_forward,
    test_long_contexts_select_2048_of_more_keys,
    test_lora_batch_info_is_remembered_per_batch_object_only,
    test_positions_are_read_again_for_every_forward,
    test_wrong_table_or_slot_order_is_caught,
)
from .test_k31_v4_dp_attention_groups import (  # noqa: F401
    test_attention_output_projection_never_reduces_over_the_tp_group,
    test_row_host_reduces_over_its_own_group,
    used,
)
from .test_k31_v4_lora_seams import (  # noqa: F401
    ROWS,
    SCALE,
    TP,
    H,
    K,
    R,
    _dense_backend,
    _rand,
    _row_case,
    env,
    test_column_two_slice_lora_matches_miles_split_fc1,
    test_routed_expert_lora_sabotage_is_caught,
    test_routed_expert_lora_trainer_equals_rollout_tp2,
    test_trainer_hook_replaces_the_per_rank_order,
)
from .test_k31_v4_mla_seams import (  # noqa: F401
    cpu_kernels,
    test_request_cache_grows_with_positions_not_context_length,
    test_rollout_mla_skips_dp_attention_padding,
    test_trainer_packed_equals_rollout_chunked_prefill_and_decode,
)
from .test_k31_v4_moe_grouped import (  # noqa: F401
    _case,
    _reference,
    full_seams,
    test_expert_parallel_ranks_sum_to_the_unsplit_experts,
)

CACHED = (sm.group_row_tile, sm.gemm_kernel, sm.require_gemm, sm.mlp_row_slices)


def fake_quack(x, w, split, cu_seqlens_m=None):
    """Ascending FP32 fold over 8-wide chunks inside each of ``split`` parts, then over the parts;
    one BF16 rounding at the end."""
    assert w.shape[-2] % sm.QUACK_COL_MULTIPLE == 0, "quack refuses this width"
    if cu_seqlens_m is not None:
        assert cu_seqlens_m.data_ptr() % sm.QUACK_ALIGN == 0, "quack refuses this address"
        cu = cu_seqlens_m.tolist()
        assert len(cu) == w.shape[0] + 1 and cu[-1] <= x.shape[0] and split == 1
        out = x.new_full((x.shape[0], w.shape[-2]), float("nan"))  # rows of no group: not written
        for g, (a, b) in enumerate(zip(cu, cu[1:])):
            out[a:b] = fake_quack(x[a:b], w[g], 1)
        return out
    total = None
    for xs, ws in zip(x.float().chunk(split, -1), w.float().chunk(split, -1)):
        part = x.new_zeros((x.shape[0], w.shape[0]), dtype=torch.float32)
        for a in range(0, xs.shape[1], 8):
            prod = xs[:, None, a : a + 8] * ws[None, :, a : a + 8]
            for i in range(prod.shape[-1]):
                part = part + prod[..., i]
        total = part if total is None else total + part
    return total.to(torch.bfloat16)


@pytest.fixture(autouse=True)
def v5(monkeypatch):
    for fn in CACHED:
        fn.cache_clear()
    monkeypatch.setattr(sm, "gemm_impl", lambda: "quack")
    real = sm._quack_gemm
    monkeypatch.setattr(
        sm, "_quack_gemm", lambda x, *a: real(x, *a) if x.is_cuda else fake_quack(x, *a)
    )
    monkeypatch.setattr(sm, "det_tree_linear", lambda *a: pytest.fail("det_gemm under v5"))
    yield
    for fn in CACHED:
        fn.cache_clear()


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int16)


def _wide(g, *shape, device="cpu"):
    """BF16 over 12 binades: a different summation order gives different bits."""
    mag = torch.exp2(torch.randint(-6, 7, shape, generator=g, device=device).float())
    return (torch.randn(*shape, generator=g, device=device) * mag).to(torch.bfloat16)


# ------------------------------------------------------------------------------- contract
def test_v5_is_v4_with_another_gemm():
    v4 = contract.backend_names({contract.ARITH: "v4"})
    names = contract.backend_names({contract.ARITH: "v5"})
    assert {**names, "arith": "v4"} == v4
    assert contract.ARITH_PARAMS["v5"] == contract.ARITH_PARAMS["v4"]
    assert set(contract.ARITH_GEMM) == set(contract.ARITH_BACKENDS)
    assert contract.gemm_impl({contract.ARITH: "v5"}) == "quack"
    assert contract.gemm_impl({contract.ARITH: "v4"}) == contract.gemm_impl({}) == "det"
    profiles = {
        v: {op: contract.profile_id(op, str(names[op]), v) for op in contract.OP_GROUPS}
        for v in ("v4", "v5")
    }
    differ = {op for op in contract.OP_GROUPS if profiles["v4"][op] != profiles["v5"][op]}
    assert differ == {"gemm", "mla", "moe", "lm_head"}


def test_mlp_row_slices_are_part_of_the_contract():
    v5 = {contract.ARITH: "v5"}
    assert contract.mlp_row_slices(v5) == contract.mlp_row_slices({}) == sm.CANONICAL_TP
    default = contract.profile_id("gemm", "cuda", "v5", v5)
    assert default == contract.QUACK_PROFILES["gemm"]
    env32 = {**v5, contract.MLP_ROW_SLICES: "32"}
    assert contract.mlp_row_slices(env32) == 32
    assert contract.profile_id("gemm", "cuda", "v5", env32) == default + "+mlp-row-k-slices32"
    for op in ("mla", "moe", "lm_head", "tp_reduce"):
        want = contract.profile_id(op, "cuda", "v5", v5)
        assert contract.profile_id(op, "cuda", "v5", env32) == want
    for bad in ("4", "12", "64", "x"):
        with pytest.raises(ValueError, match="expected one of"):
            contract.mlp_row_slices({**v5, contract.MLP_ROW_SLICES: bad})
    for arith in ("v3", "v4"):
        with pytest.raises(ValueError, match="needs .*v5"):
            contract.mlp_row_slices({contract.ARITH: arith, contract.MLP_ROW_SLICES: "32"})
        assert contract.mlp_row_slices({contract.ARITH: arith, contract.MLP_ROW_SLICES: "8"}) == 8


def test_the_launcher_runs_v5_eagerly():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "scripts/kimi_k31_multiupdate_run.py"
    spec = importlib.util.spec_from_file_location("k31_multiupdate_run", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert set(mod.FULL_STRICT) == {
        v for v, b in contract.ARITH_BACKENDS.items() if b["mla"] == "cuda"
    }


# ---------------------------------------------------------------------------------- GEMM
def _tp_result(x, w, tp: int, slices: int | None = None):
    k = x.shape[1] // tp
    parts = [
        sm.quack_linear(x[:, r * k : (r + 1) * k], w[:, r * k : (r + 1) * k],
                        sm.k_slices(tp) if slices is None else slices)
        for r in range(tp)
    ]  # fmt: skip
    return sm.fixed_tree(parts)


def test_row_parallel_gemm_does_not_depend_on_the_tp_size():
    g = torch.Generator().manual_seed(0)
    x, w = _wide(g, 9, 512), _wide(g, 12, 512)
    want = _tp_result(x, w, 8)
    for tp in (1, 2, 4):
        assert torch.equal(_bits(_tp_result(x, w, tp)), _bits(want))
        # sabotage: a rank that does not say which slices it holds
        assert not torch.equal(_bits(_tp_result(x, w, tp, slices=1)), _bits(want))
    with pytest.raises(ValueError, match="does not divide"):
        sm.k_slices(16)
    with pytest.raises(ValueError, match="equal slices"):
        sm.quack_linear(x[:, :36], w[:, :36], 8)


@pytest.mark.parametrize("total", [16, 32])
def test_mlp_rows_do_not_depend_on_the_tp_size_up_to_their_slices(monkeypatch, total):
    monkeypatch.setattr(sm, "mlp_row_slices", lambda: total)
    g = torch.Generator().manual_seed(11)
    x, w = _wide(g, 9, 512), _wide(g, 12, 512)
    want = _tp_result(x, w, total, slices=1)
    tp = 1
    while tp <= total:
        got = _tp_result(x, w, tp, slices=sm.row_slices(tp, mlp=True))
        assert torch.equal(_bits(got), _bits(want)), tp
        tp *= 2
    assert not torch.equal(_bits(_tp_result(x, w, 8)), _bits(want))  # 8 slices: other bits
    assert sm.row_slices(4) == 2  # attention rows and experts keep 8
    with pytest.raises(ValueError, match="MLP_ROW_SLICES"):
        sm.row_slices(16)
    with pytest.raises(ValueError, match="does not divide"):
        sm.row_slices(64, mlp=True)


def test_rows_columns_and_padding_do_not_change_an_element():
    g = torch.Generator().manual_seed(1)
    x, w = _wide(g, 9, 64), _wide(g, 21, 64)
    full = sm.quack_linear(x, w)
    assert full.shape == (9, 21)
    assert torch.equal(_bits(sm.quack_linear(x[3:4], w)), _bits(full[3:4]))
    assert torch.equal(_bits(sm.quack_linear(x, w[5:8])), _bits(full[:, 5:8]))
    assert sm.quack_linear(x[:0], w).shape == (0, 21)


def test_the_split_follows_k_only(monkeypatch):
    seen = []

    def record(x, w, split, cu=None):
        seen.append((x.shape[-1], split))
        return x.new_zeros((x.shape[0], w.shape[-2]))

    monkeypatch.setattr(sm, "_quack_gemm", record)
    for rows in (1, 4096):
        for k in (7168, 3584, 32):
            sm.quack_linear(torch.zeros(rows, k, dtype=torch.bfloat16),
                            torch.zeros(8, k, dtype=torch.bfloat16))  # fmt: skip
    assert seen == [(7168, 4), (3584, 1), (32, 1)] * 2


@pytest.mark.parametrize("slices", [1, 8])
def test_grouped_equals_per_group(slices):
    g = torch.Generator().manual_seed(2)
    x, w = _wide(g, 11, 128), _wide(g, 5, 12, 128)
    row_group = torch.tensor([0, 0, 0, 2, 3, 3, 3, 3, 3, 3, 3], dtype=torch.int32)  # 1, 4: empty
    want = torch.cat([sm.quack_linear(x[:3], w[0], slices), sm.quack_linear(x[3:4], w[2], slices),
                      sm.quack_linear(x[4:], w[3], slices)])  # fmt: skip
    assert torch.equal(_bits(sm._quack_grouped(x, w, row_group, slices)), _bits(want))
    assert torch.equal(_bits(sm.det_grouped_linear(x, w, row_group, slices)), _bits(want))
    with pytest.raises(ValueError, match="grouped"):
        sm._quack_grouped(x.new_zeros(1, 7168), w.new_zeros(1, 8, 7168), row_group[:1], 1)


def test_grouped_slices_are_views_of_the_weights(monkeypatch):
    """One copy of ``w`` per slice took three times as long as the GEMMs (4-layer decode step)."""
    g = torch.Generator().manual_seed(4)
    x, w = _wide(g, 6, 128), _wide(g, 3, 16, 128)
    seen = []

    def record(xs, ws, split, cu=None):
        seen.append((xs.storage_offset(), ws.storage_offset()))
        for part, full in ((xs, x), (ws, w)):
            assert part.untyped_storage().data_ptr() == full.untyped_storage().data_ptr()
        return fake_quack(xs, ws, split, cu)

    monkeypatch.setattr(sm, "_quack_gemm", record)
    sm._quack_grouped(x, w, torch.tensor([0, 0, 1, 2, 2, 2]), 8)
    assert seen == [(16 * i, 16 * i) for i in range(8)]


def test_gradients_are_the_plain_ones():
    g = torch.Generator().manual_seed(3)
    x, w = _rand(g, 6, 1, 64).requires_grad_(), _rand(g, 16, 64).requires_grad_()
    y = sm.strict_linear(x, w, slices=8)
    dy = _rand(g, *y.shape)
    y.backward(dy)
    assert torch.equal(x.grad, (dy.reshape(6, 16) @ w).view_as(x))
    assert torch.equal(w.grad, dy.reshape(6, 16).t() @ x.reshape(6, 64))


# --------------------------------------------------------------- the trainer's grouped experts
LORA = ("w1_A", "w3_A", "w1_B", "w3_B", "w2_A", "w2_B")


def _trainer_experts(device, n=6, latent=64, inter=128, r=32, t=40, topk=3, seed=11):
    """Miles' grouped experts with trainable adapters, and routed rows with an idle expert (2), a
    crowded one (0) and EP padding rows (expert -1). Global expert ids start at 100."""
    g = torch.Generator().manual_seed(seed)
    fc1 = {f"weight{i}": lora_seams._mxfp4_rows(g, 2 * inter, latent) for i in range(n)}
    fc2 = {f"weight{i}": lora_seams._mxfp4_rows(g, latent, inter) for i in range(n)}
    lora = {
        "w1_A": _rand(g, r, latent), "w3_A": _rand(g, r, latent),
        "w1_B": _rand(g, n, inter, r, s=0.2), "w3_B": _rand(g, n, inter, r, s=0.2),
        "w2_A": _rand(g, n, r, inter), "w2_B": _rand(g, latent, r, s=0.2),
    }  # fmt: skip
    fc1, fc2 = ({k: v.to(device) for k, v in d.items()} for d in (fc1, fc2))
    lora = {k: v.to(device).requires_grad_() for k, v in lora.items()}
    others = torch.tensor([e for e in range(n) if e != 2])
    ids = others[torch.rand(t, len(others), generator=g).argsort(1)[:, :topk]] + 100
    ids[: t // 2, 0] = torch.where((ids[: t // 2] == 100).any(1), ids[: t // 2, 0], 100)
    ids[5, 1] = 100 + n  # another rank's expert
    ids[-3:] = -1
    x = _rand(g, t, latent, s=1.0).to(device).requires_grad_()
    return lora_seams._miles_experts(fc1, fc2, lora), lora, x, ids.int().to(device), n


def _loop_experts(sf, experts, x, ids, lo, hi, out):
    for e, tok, slot in sm.expert_plan(ids, lo, hi):
        tok, slot = tok.to(x.device), slot.to(x.device)
        o = sm.expert_mlp(
            x[tok], *sf._expert_weights(experts, e - lo), sm.SITU_BETA, sm.SITU_LINEAR_BETA,
            sf._expert_lora(experts, e - lo),
        )  # fmt: skip
        out.index_put_((tok, slot), o)


def _run_experts(fn, case, dy=None):
    experts, lora, x, ids, n = case
    out = x.new_zeros((*ids.shape, x.shape[1]))
    fn(experts, x, ids, 100, 100 + n, out)
    if dy is None:
        dy = _rand(torch.Generator().manual_seed(12), *out.shape).to(out.device)
    leaves = (x, *lora.values())
    return out.detach(), dict(zip(("x", *LORA), torch.autograd.grad(out, leaves, dy)))


def _close(got, want, tol):
    for name in want:
        a, b = got[name].double(), want[name].double()
        assert b.norm() > 0 and (a - b).norm() <= tol * b.norm(), name


def _smooth_situ(gu, beta, linear_beta):
    from rl_engine.ops.activation.situ_glu import situ_glu_reference

    return situ_glu_reference(gu, beta, linear_beta, dtype=torch.float32).to(gu.dtype)


DEVICES = [
    "cpu",
    pytest.param(
        "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
    ),
]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("chunk", [2, 32])
def test_the_trainers_grouped_experts_equal_the_loop(monkeypatch, device, chunk):
    from rl_engine.integrations.orchestrators.miles.kimi_k31_megatron import strict_full as sf

    if device == "cpu":
        monkeypatch.setattr(sm, "situ", _smooth_situ)
    monkeypatch.setattr(sf, "EXPERT_CHUNK", chunk)
    case = _trainer_experts(device)
    want, want_grad = _run_experts(lambda *a: _loop_experts(sf, *a), case)
    got, got_grad = _run_experts(sf._grouped_experts, case)
    assert torch.equal(_bits(got), _bits(want)) and want.count_nonzero()
    _close(got_grad, want_grad, 1e-2)  # two BF16 results of plain math
    assert not got_grad["w1_B"][2].any() and got_grad["w1_B"][0].any()
    again = _run_experts(sf._grouped_experts, case)[1]
    assert all(torch.equal(again[k], got_grad[k]) for k in got_grad)
    # without gradients (log_probs), and with no expert of this rank
    with torch.no_grad():
        out = torch.zeros_like(got)
        sf._grouped_experts(case[0], case[2], case[3], 100, 100 + case[4], out)
        assert torch.equal(_bits(out), _bits(want))
        sf._grouped_experts(case[0], case[2], case[3], 500, 506, out.zero_())
        assert not out.any()


def test_expert_groups_are_the_expert_plan():
    _, _, _, ids, n = _trainer_experts("cpu")
    active, tok, slot, counts = sm.expert_groups(ids, 100, 100 + n)
    plan = sm.expert_plan(ids, 100, 100 + n)
    assert active.tolist() == [e - 100 for e, _, _ in plan] == [0, 1, 3, 4, 5]
    assert counts == [len(rows) for _, rows, _ in plan]
    assert torch.equal(tok, torch.cat([rows for _, rows, _ in plan]))
    assert torch.equal(slot, torch.cat([s for _, _, s in plan]))


def test_grouped_gradients_are_the_per_group_ones():
    g = torch.Generator().manual_seed(13)
    counts = [3, 0, 1, 9, 2]
    x, dy, w = _rand(g, 15, 24), _rand(g, 15, 16), _rand(g, 5, 16, 24)
    group = torch.repeat_interleave(torch.arange(5), torch.tensor(counts))
    dw, dx = sm._grouped_weight_grad(dy, x, counts), sm._grouped_input_grad(dy, w, group)
    for e in range(5):
        rows = group == e
        torch.testing.assert_close(dw[e], dy[rows].t() @ x[rows], rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(dx[rows], dy[rows] @ w[e], rtol=1e-2, atol=1e-2)
    with pytest.raises(ValueError, match="sum to"):
        sm._grouped_weight_grad(dy, x, counts[:-1])


def test_v5_refuses_gpus_and_packages_it_was_not_checked_on(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (8, 0))
    with pytest.raises(RuntimeError, match="H100 / B200 only"):
        sm.require_gemm()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (10, 0))
    old = types.ModuleType("quack.gemm_interface")
    old.gemm, old.SplitKMode = object(), types.SimpleNamespace(SERIAL=0)
    monkeypatch.setitem(sys.modules, "quack", types.ModuleType("quack"))
    monkeypatch.setitem(sys.modules, "quack.gemm_interface", old)
    with pytest.raises(RuntimeError, match="SEPARATE"):
        sm.require_gemm()
    old.SplitKMode.SEPARATE = 2
    sm.require_gemm()


# ------------------------------------------------------------------------- call sites
def _trainer_modules(monkeypatch, tp: int):
    """The Megatron names the trainer seams import, for one rank of ``tp``."""
    from rl_engine.integrations.orchestrators.miles.kimi_k31_megatron import strict_full

    names = ("megatron", "megatron.core", "megatron.core.tensor_parallel")
    for name in names:
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    mappings = types.ModuleType("megatron.core.tensor_parallel.mappings")
    for fn in ("copy_to_tensor_model_parallel_region", "gather_from_sequence_parallel_region",
               "reduce_from_tensor_model_parallel_region",
               "reduce_scatter_to_sequence_parallel_region"):  # fmt: skip
        setattr(mappings, fn, lambda *a, **k: pytest.fail("native collective"))
    monkeypatch.setitem(sys.modules, "megatron.core.tensor_parallel.mappings", mappings)
    state = types.ModuleType("megatron.core.parallel_state")
    state.get_tensor_model_parallel_world_size = lambda: tp
    sys.modules["megatron.core"].parallel_state = state
    monkeypatch.setitem(sys.modules, "megatron.core.parallel_state", state)
    monkeypatch.setattr(strict_full, "_active", lambda op: True)
    monkeypatch.setattr(strict_full, "_visit", lambda *a, **k: None)
    monkeypatch.setattr(sm, "tp_all_reduce", lambda y, group: y)  # the test sums the ranks
    return strict_full


def _row_weight(w):
    p = torch.nn.Parameter(w.contiguous(), requires_grad=False)
    p.tensor_model_parallel, p.partition_dim = True, 1
    return p


@pytest.mark.parametrize("tp", [1, 2, 4, 8])
def test_trainer_row_linears_give_the_tp8_bits(monkeypatch, tp):
    """The two ways Miles runs a row-parallel GEMM: a TE row linear, and ``F.linear`` on a weight
    that Megatron marks as sharded over K (KDA ``out_proj``, the ``A`` of a row adapter)."""
    strict_full = _trainer_modules(monkeypatch, tp)
    x, w, _, _ = _row_case(6)
    want = _tp_result(x, w, 8)
    forward = strict_full._strict_te_linear_forward(lambda *a: pytest.fail("native"))
    group = types.SimpleNamespace(size=lambda: tp)
    k = K // tp
    te, plain = [], []
    for r in range(tp):
        ks = slice(r * k, (r + 1) * k)
        weight = _row_weight(w[:, ks])
        module = types.SimpleNamespace(weight=weight, parallel_mode="row", tp_group=group)
        te.append(forward(module, x[:, ks])[0])
        slices = strict_full._f_linear_slices(weight)
        plain.append(sm.strict_linear(x[:, ks], weight, slices=slices))
        module.parallel_mode = None
        with pytest.raises(RuntimeError, match="K-sharded"):
            forward(module, x[:, ks])
    assert torch.equal(_bits(sm.fixed_tree(te)), _bits(want))
    assert torch.equal(_bits(sm.fixed_tree(plain)), _bits(want))
    column = torch.nn.Parameter(w)
    column.tensor_model_parallel, column.partition_dim = True, 0
    assert strict_full._f_linear_slices(column) == strict_full._f_linear_slices(w) == 1


def _mlp_row_ranks(strict_full, weight_of, x, tp, marked=True):
    """Every rank's partial of a TE row linear; ``marked``: the ``linear_fc2`` of a hooked MLP."""
    forward = strict_full._strict_te_linear_forward(lambda *a: pytest.fail("native"))
    k = K // tp
    out = []
    for r in range(tp):
        ks = slice(r * k, (r + 1) * k)
        fc2 = types.SimpleNamespace(
            weight=_row_weight(weight_of(ks)), parallel_mode="row",
            tp_group=types.SimpleNamespace(size=lambda: tp),
        )  # fmt: skip

        class MLP:
            def __init__(self):
                self.linear_fc2 = fc2

        class SharedExpertMLP(MLP):  # the class Megatron derives for the shared experts
            pass

        if marked:
            module = types.SimpleNamespace(MLP=MLP)
            strict_full._hook_mlp(module)
            strict_full._hook_mlp(module)  # idempotent
        SharedExpertMLP()
        out.append((fc2, forward(fc2, x[:, ks])[0]))
    return out


@pytest.mark.parametrize("tp", [1, 2, 4, 8])
def test_trainer_mlp_rows_give_the_tp32_bits(monkeypatch, tp):
    """``linear_fc2`` and the ``A`` of its adapter; other row linears keep the 8 slices."""
    strict_full = _trainer_modules(monkeypatch, tp)
    monkeypatch.setattr(sm, "mlp_row_slices", lambda: 32)
    visits: list[str] = []
    monkeypatch.setattr(strict_full, "_visit", lambda op, entry, **k: visits.append((op, entry)))
    x, w, a, _ = _row_case(9)
    ranks = _mlp_row_ranks(strict_full, lambda ks: w[:, ks], x, tp)
    want = _tp_result(x, w, 32, slices=1)
    assert torch.equal(_bits(sm.fixed_tree([y for _, y in ranks])), _bits(want))
    assert {entry for op, entry in visits if op == "gemm"} == {"TELinear.row.mlp"}
    plain = _mlp_row_ranks(strict_full, lambda ks: w[:, ks], x, tp, marked=False)
    eight = _tp_result(x, w, 8)
    assert torch.equal(_bits(sm.fixed_tree([y for _, y in plain])), _bits(eight))

    # Miles' classes: every row adapter inherits bind_host, the KDA one has its own order
    class NativeLoRAAdapter:
        def __init__(self, a):
            self.param_prefix, self.down_A = "down", a

        def bind_host(self, host):
            self.host = host

    class LoRALinear(NativeLoRAAdapter):
        pass

    class LoRAUnreducedRowLinear(LoRALinear):
        pass

    module = types.SimpleNamespace(
        LoRALinear=LoRALinear, LoRAUnreducedRowLinear=LoRAUnreducedRowLinear
    )
    strict_full._hook_miles_lora(module)
    strict_full._hook_miles_lora(module)  # idempotent
    assert LoRAUnreducedRowLinear.bind_host is not LoRALinear.bind_host  # both hooks are there
    k = K // tp
    for hosts, total in ((ranks, 32), (plain, 8)):
        parts = []
        for r, (host, _) in enumerate(hosts):
            ks = slice(r * k, (r + 1) * k)
            weight = _row_weight(a[:, ks])
            LoRALinear(weight).bind_host(host)
            slices = strict_full._f_linear_slices(weight)
            assert slices == total // tp
            parts.append(sm.strict_linear(x[:, ks], weight, slices=slices))
        assert torch.equal(_bits(sm.fixed_tree(parts)), _bits(_tp_result(x, a, total, slices=1)))
    with pytest.raises(RuntimeError, match="not marked as sharded"):
        LoRALinear(torch.nn.Parameter(a)).bind_host(ranks[0][0])


def test_rollout_marks_the_mlp_rows(monkeypatch):
    from rl_engine.integrations.engines.rollout.sglang.kimi_k31_strict import full_seams as fs

    class Block(torch.nn.Module):
        def __init__(self, name, wrapped=False):
            super().__init__()
            host = torch.nn.Module()
            host.input_is_parallel = True
            host.tp_group = types.SimpleNamespace(world_size=8, device_group="g")
            row = types.SimpleNamespace(base_layer=host) if wrapped else host
            object.__setattr__(self, name, row)
            object.__setattr__(self, "host", host)

    classes = {n: type(n, (Block,), {}) for n in
               ("KimiK3DeltaAttention", "KimiK3MLAAttention", "KimiK3MLP")}  # fmt: skip
    for name in ("sglang", "sglang.srt", "sglang.srt.models", "sglang.srt.models.kimi_k3"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    vars(sys.modules["sglang.srt.models.kimi_k3"]).update(classes)
    monkeypatch.setattr(sm, "mlp_row_slices", lambda: 32)
    model = torch.nn.Module()
    model.kda = classes["KimiK3DeltaAttention"]("o_proj")
    model.mla = classes["KimiK3MLAAttention"]("o_proj")
    model.mlp = classes["KimiK3MLP"]("down_proj")
    model.lora = classes["KimiK3MLP"]("down_proj", wrapped=True)
    assert fs.mark_row_lora_modes(model) == 4
    slices = {name: fs._row_slices(block.host) for name, block in model.named_children()}
    assert slices == {"kda": 1, "mla": 1, "mlp": 4, "lora": 4}
    model.mlp.host.tp_group.world_size = 32
    assert fs._row_slices(model.mlp.host) == 1


def _rollout_row(env, mode, case, sabotage=False, mlp=False):  # noqa: F811 - the fixture's value
    """A row host at rollout TP2, base GEMM through the patched ``quant_method.apply`` rule."""
    ex, fs = env
    x, wt, a, b = case
    k = K // TP

    def rank_fn(rank):
        ks = slice(rank * k, (rank + 1) * k)
        xr, wr = x[:, ks].contiguous(), wt[:, ks].contiguous()
        host = types.SimpleNamespace(
            input_is_parallel=True, _rlk_row_mode=mode, tp_group=ex.coord(), weight=wr,
            _rlk_mlp_row=mlp,
        )  # fmt: skip
        slices = 1 if sabotage else fs._row_slices(host)
        out = fs.strict_forward_with_base(
            _dense_backend(), types.SimpleNamespace(base_layer=host), xr,
            lambda: sm.strict_linear(xr, wr, None, slices),
            torch.stack([a[:, ks].contiguous(), torch.zeros(R, k, dtype=torch.bfloat16)]),
            torch.stack([b, torch.zeros_like(b)]), (0, H),
        )  # fmt: skip
        return ex.reduce(out, "tp")

    return ex.run(rank_fn)


def test_row_adapters_rollout_tp2_equals_trainer_tp8(env):  # noqa: F811
    from rl_engine.integrations.engines.rollout.sglang.kimi_k31_strict import full_seams as fs

    case = x, wt, a, b = _row_case(7)
    base = _tp_result(x, wt, 8)
    # Miles LoRALinear ROW: tree(base), tree(A x), B, torch.add
    first = base.clone()
    down = _tp_result(x[ROWS], a, 8)
    first[ROWS] = torch.add(base[ROWS], sm.strict_linear(down, b), alpha=SCALE)
    # Miles LoRAUnreducedRowLinear at TP8: bf16(base_r + s B A_r x_r), then the reduce
    k = K // 8
    parts = []
    for r in range(8):
        ks = slice(r * k, (r + 1) * k)
        p = sm.strict_linear(x[:, ks], wt[:, ks])
        delta = sm.lora_delta(x[ROWS][:, ks], a[:, ks], b)
        p[ROWS] = sm.lora_add(p[ROWS], delta, SCALE)
        parts.append(p)
    for mode, want in ((fs.ROW_REDUCE_FIRST, first), (fs.ROW_PER_RANK, sm.fixed_tree(parts))):
        for got in _rollout_row(env, mode, case):
            assert torch.equal(_bits(got), _bits(want)), mode
        assert not torch.equal(_bits(_rollout_row(env, mode, case, True)[0]), _bits(want)), mode


def test_mlp_row_adapter_rollout_tp2_equals_tp32(env, monkeypatch):  # noqa: F811
    from rl_engine.integrations.engines.rollout.sglang.kimi_k31_strict import full_seams as fs

    monkeypatch.setattr(sm, "mlp_row_slices", lambda: 32)
    case = x, wt, a, b = _row_case(10)
    want = _tp_result(x, wt, 32, slices=1)
    down = _tp_result(x[ROWS], a, 32, slices=1)
    want[ROWS] = torch.add(want[ROWS], sm.strict_linear(down, b), alpha=SCALE)
    for got in _rollout_row(env, fs.ROW_REDUCE_FIRST, case, mlp=True):
        assert torch.equal(_bits(got), _bits(want))
    # sabotage: a rollout that treats the MLP row like an attention row
    assert not torch.equal(_bits(_rollout_row(env, fs.ROW_REDUCE_FIRST, case)[0]), _bits(want))


@pytest.mark.parametrize("slices", [1, 4])
def test_grouped_experts_equal_per_expert(full_seams, monkeypatch, slices):  # noqa: F811
    from .test_k31_v4_lora_seams import _situ

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        monkeypatch.setattr(sm, "situ", _situ)
    native = sm.expert_mlp_partial
    monkeypatch.setattr(sm, "expert_mlp_partial", lambda *a: native(*a, slices=slices))
    case = _case(device, 140)
    out, inner, _ = full_seams._experts_partials(*case, slices)
    want_out, want_inner = _reference(*case)
    assert torch.equal(_bits(out), _bits(want_out))
    assert torch.equal(_bits(inner), _bits(want_inner))
    assert out.abs().sum() > 0 and inner.abs().sum() > 0


def test_expert_parallel_rollout_equals_the_trainer(env, monkeypatch):  # noqa: F811
    """EP2: each rank keeps whole experts, so its K holds all 8 slices although the TP group that
    sums the ranks has 2 members, and the ranks are summed without gathering them."""
    ex, fs = env
    monkeypatch.setattr(sm, "tp_tree_all_reduce", lambda *a: pytest.fail("gathers every rank"))
    monkeypatch.setattr(sm.dist, "get_world_size", lambda group=None: ex.world)
    monkeypatch.setattr(sm.dist, "all_reduce", ex.sum_in_place)
    monkeypatch.setattr(lora_seams, "IR", lora_seams.INTER)  # whole intermediates
    case = fc1, fc2, lora, x, ids, w, has_lora = lora_seams._moe_case()
    half = lora_seams.E // 2

    def rank_fn(rank):
        experts = lora_seams._sglang_experts(fs, fc1, fc2, lora, 0, has_lora)
        own = slice(rank * half, (rank + 1) * half)
        raw = tuple(b[own] for b in experts.base_layer._rlk_mxfp4_raw)
        experts.base_layer = types.SimpleNamespace(
            _rlk_mxfp4_raw=raw, _rlk_mxfp4_fp=fs._fingerprint(raw), moe_ep_size=2,
            moe_ep_rank=rank, moe_tp_size=1, num_experts=lora_seams.E,
        )  # fmt: skip
        experts.gate_up_lora_b_weights = experts.gate_up_lora_b_weights[:, own]
        experts.down_lora_a_weights = experts.down_lora_a_weights[:, own]
        fwd = fs._moe_experts_forward(None, experts, lambda *a, **k: pytest.fail("native"))
        return fwd(x, types.SimpleNamespace(topk_ids=ids.to(torch.int32), topk_weights=w))

    want = lora_seams._trainer_comb(*case)
    for got in ex.run(rank_fn):
        assert torch.equal(_bits(got), _bits(want))

    monkeypatch.setattr(ex, "coord", None)
    sys.modules["sglang.srt.distributed"].get_tp_group = lambda: types.SimpleNamespace(
        world_size=4, device_group="tp"
    )
    with pytest.raises(RuntimeError, match="2 EP ranks in a TP group of 4"):
        rank_fn(0)


@pytest.mark.parametrize("world", [None, 1, 2, 8])
def test_rollout_linear_hook_passes_the_slices_of_its_host(env, monkeypatch, world):  # noqa: F811
    """``UnquantizedLinearMethod.apply`` / ``apply_into`` / ``apply_with_addend``."""
    _, fs = env

    class UnquantizedLinearMethod:
        def apply(self, layer, x, bias=None):
            pytest.fail("native")

        apply_into = apply_with_addend = apply

    unquant = types.ModuleType("sglang.srt.layers.quantization.unquant")
    unquant.UnquantizedLinearMethod = UnquantizedLinearMethod
    gemm = types.ModuleType("sglang.kernels.ops.gemm")
    for name, mod in (("sglang.srt.layers", None), ("sglang.srt.layers.quantization", None),
                      ("sglang.kernels", None), ("sglang.kernels.ops", types.ModuleType("ops")),
                      (unquant.__name__, unquant), (gemm.__name__, gemm)):  # fmt: skip
        monkeypatch.setitem(sys.modules, name, mod or types.ModuleType(name))
    sys.modules["sglang.kernels.ops"].gemm = gemm
    sys.modules["sglang.kernels"].ops = sys.modules["sglang.kernels.ops"]
    monkeypatch.setattr(
        sys.modules["sglang"], "kernels", sys.modules["sglang.kernels"], raising=False
    )
    monkeypatch.setattr(fs, "_bf16_2d", lambda x, w: True)
    fs._install_gemm()
    x, w, _, _ = _row_case(8)
    group = None if world is None else types.SimpleNamespace(world_size=world, device_group="g")
    row = types.SimpleNamespace(weight=w, input_is_parallel=True, tp_group=group)
    want = sm.quack_linear(x, w, 8 // (world or 1))
    method = UnquantizedLinearMethod()
    assert torch.equal(_bits(method.apply(row, x)), _bits(want))
    assert torch.equal(_bits(method.apply_into(row, x, torch.empty_like(want))), _bits(want))
    zero = torch.zeros_like(want)
    assert torch.equal(_bits(method.apply_with_addend(row, x, zero)), _bits(want + zero))
    column = types.SimpleNamespace(weight=w)
    assert torch.equal(_bits(method.apply(column, x)), _bits(sm.quack_linear(x, w)))


# -------------------------------------------------------------------------- the real quack
def _gpu():
    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    pytest.importorskip("quack")
    sm.require_gemm()
    return torch.Generator(device="cuda").manual_seed(4)


@pytest.mark.parametrize(
    "n,k", [(7168, 7168), (144, 7168), (12, 7168), (7168, 3584), (3072, 512), (7168, 32)]
)
def test_quack_rows_and_columns_are_independent(n, k):
    g = _gpu()
    x, w = _wide(g, 300, k, device="cuda"), _wide(g, n, k, device="cuda")
    full = sm.quack_linear(x, w)
    for a, b in ((0, 1), (5, 21), (100, 300)):
        assert torch.equal(_bits(sm.quack_linear(x[a:b], w)), _bits(full[a:b]))
    part = slice(n // 4, n // 2)
    assert torch.equal(_bits(sm.quack_linear(x, w[part])), _bits(full[:, part]))
    ref = x[:8].double() @ w.double().t()
    assert (full[:8].double() - ref).abs().max() < 0.1 * ref.square().mean().sqrt()


@pytest.mark.parametrize("n,k", [(7168, 28672), (7168, 12288), (3584, 3072)])
def test_quack_row_parallel_does_not_depend_on_the_tp_size(n, k):
    g = _gpu()
    x, w = _wide(g, 40, k, device="cuda"), _wide(g, n, k, device="cuda")
    want = _tp_result(x, w, 8)
    for tp in (1, 2, 4):
        assert torch.equal(_bits(_tp_result(x, w, tp)), _bits(want))
    assert not torch.equal(_bits(_tp_result(x, w, 1, slices=1)), _bits(want))


@pytest.mark.parametrize("tp", [1, 2, 4, 8])
def test_quack_row_lora_trains_at_every_tp_size(monkeypatch, tp):
    """One rank of the KDA ``o_proj`` at the model's size: the bits and the gradients of autograd
    through the reference tree."""
    g = _gpu()
    k = 12288 // tp
    x, w = _wide(g, 300, k, device="cuda"), _wide(g, 7168, k, device="cuda")
    a, b = _wide(g, 32, k, device="cuda"), _wide(g, 7168, 32, device="cuda")
    dy = _wide(g, 300, 7168, device="cuda")

    def run():
        leaves = [t.clone().requires_grad_() for t in (x, a, b)]
        y = sm.row_lora_partial(leaves[0], w, leaves[1], leaves[2], SCALE, tp)
        y.backward(dy)
        return [y.detach(), *(t.grad for t in leaves)]

    got = run()
    monkeypatch.setattr(sm, "fixed_tree", sm.fixed_tree_reference)
    for name, p, q in zip(("y", "dx", "dA", "dB"), got, run()):
        assert p.any() and torch.equal(_bits(p), _bits(q)), name


@pytest.mark.parametrize("n,k", [(7168, 33792), (7168, 6144), (32, 33792)])
def test_quack_mlp_rows_do_not_depend_on_the_tp_size(monkeypatch, n, k):
    """The released model's dense MLP and shared experts, and an adapter's ``A``, at 32 slices."""
    g = _gpu()
    monkeypatch.setattr(sm, "mlp_row_slices", lambda: 32)
    x, w = _wide(g, 40, k, device="cuda"), _wide(g, n, k, device="cuda")
    want = _tp_result(x, w, 32, slices=1)
    for tp in (1, 2, 4, 8, 16):
        got = _tp_result(x, w, tp, slices=sm.row_slices(tp, mlp=True))
        assert torch.equal(_bits(got), _bits(want)), tp
    assert not torch.equal(_bits(_tp_result(x, w, 8)), _bits(want))
    ref = x.double() @ w.double().t()
    assert (want.double() - ref).abs().max() < 0.1 * ref.square().mean().sqrt()


@pytest.mark.parametrize(
    "sizes", [[1, 0, 130, 5, 0, 128], [3, 1, 2] + [0] * 60 + [50]], ids=["mixed", "mostly_empty"]
)
@pytest.mark.parametrize(
    "n,k,slices", [(768, 3584, 1), (3584, 384, 1), (3584, 3072, 8), (32, 3072, 8), (3584, 1536, 4)]
)
def test_quack_grouped_equals_per_group(n, k, slices, sizes):
    g = _gpu()
    x = _wide(g, sum(sizes), k, device="cuda")
    w = _wide(g, len(sizes), n, k, device="cuda")
    rg = torch.repeat_interleave(torch.arange(len(sizes)), torch.tensor(sizes)).cuda()
    got = sm.det_grouped_linear(x, w, rg, slices)
    r0 = 0
    for i, c in enumerate(sizes):
        if c:
            want = sm.quack_linear(x[r0 : r0 + c], w[i], slices)
            assert torch.equal(_bits(got[r0 : r0 + c]), _bits(want)), i
        r0 += c
