# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #924 item 40: the rollout seams of the contract groups item 39 binds on the trainer.

AttnRes, RMSNorm, DSA top-k and the returned selected-token logprob. Without SGLang: the
hooks run against stand-ins of SGLang's classes (strict replaces the op, ``noop_control``
calls SGLang's op and still claims strict, an unbound group stays native, every
unsupported variant fails closed). With CUDA and ``rl_engine._C``: each strict seam
returns exactly what the RL-Kernel operator returns, and the probe's offline recompute
accepts the served output and rejects a one-ulp change (the negative control at the
operator level; the server-level one is the probe's ``noop_control`` run).
"""

from __future__ import annotations

import os
import sys
import types
from types import SimpleNamespace

import pytest
import torch

from rl_engine.integrations.common import kimi_k31_strict_env as contract
from rl_engine.integrations.engines.rollout.sglang.kimi_k31_strict import contract_seams as cs
from rl_engine.integrations.engines.rollout.sglang.kimi_k31_strict import rollout_env as renv
from rl_engine.integrations.engines.rollout.sglang.kimi_k31_strict.dispatch import (
    DispatchLedger,
    SeamCapture,
)
from rl_engine.integrations.engines.rollout.sglang.kimi_k31_strict.seams import (
    PENDING_SEAMS,
    SEAMS,
    SeamContext,
)

IMPLS = {
    "kda": "cuda",
    "situ_glu": "cuda",
    "router_top16": "cuda",
    "attn_res": "cuda",
    "rmsnorm": "canonical",
    "dsa_topk": "cuda",
    "logp": "cuda",
    "kda_conv": "cuda",
    "kda_norm": "cuda",
}
NATIVE_NAMES = ("attn_res_forward", "forward_sp_all_gather", "forward_sp_reduce_scatter",
                "topk_func", "sampler_forward", "input_logprob_forward")  # fmt: skip
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))))  # fmt: skip


def _has_ext(*symbols: str) -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        from rl_engine import _C
    except Exception:
        return False
    return all(hasattr(_C, s) for s in symbols)


_REAL_TP = cs._tp


def _ctx(mode: str, impls: dict | None = None, capture: str | None = None, device="cpu"):
    ledger = DispatchLedger(SEAMS, torch.device(device))
    return SeamContext(mode, dict(IMPLS if impls is None else impls), ledger,
                       SeamCapture(capture, 8))  # fmt: skip


def _count(ctx, seam: str, path: str = "strict") -> int:
    return int(ctx.ledger.snapshot()["seams"][seam][path])


@pytest.fixture(autouse=True)
def _no_active_model(monkeypatch):
    def unset(*_a, **_k):
        raise AssertionError("native SGLang op called")

    monkeypatch.setattr(cs, "_NATIVE", {name: unset for name in NATIVE_NAMES})
    monkeypatch.setattr(cs, "_ACTIVE", None)
    monkeypatch.setattr(cs, "_LOGP_VALIDATED", False)
    monkeypatch.setattr(cs, "_tp", lambda: (0, 1, None))


# ------------------------------------------------------------------ contract coverage
def test_every_contract_group_has_a_rollout_seam():
    assert set(renv.SEAM_OF_GROUP) == set(contract.OP_GROUPS)
    assert set(renv.SEAM_OF_GROUP.values()) <= set(SEAMS)
    bound = renv.bound_seams(contract.backend_names({}))
    default = contract.ARITH_BACKENDS[contract.DEFAULT_ARITH]
    want = {g: default[g] for g in contract.OP_GROUPS if default[g] != "native"}
    assert bound == {**want, "router_top16": "cuda"}
    # ARITH v4 binds every group, the full-chain ones included
    v4 = renv.bound_seams(contract.backend_names({contract.ARITH: "v4"}))
    assert set(contract.FULL_GROUPS) <= set(v4)
    assert bound["kda_conv"] == bound["kda_norm"] == "cuda"
    # ARITH v1 leaves the KDA conv and gated norm native: their seams are not installed
    v1 = renv.bound_seams(contract.backend_names({contract.ARITH: "v1"}))
    assert "kda_conv" not in v1 and "kda_norm" not in v1 and v1["logp"] == "cuda"
    names = contract.backend_names({contract.backend_env_var("logp"): "native"})
    assert "logp" not in renv.bound_seams(names)


def test_a_strict_group_without_a_rollout_seam_is_refused(monkeypatch):
    backends = contract.backend_names({contract.ARITH: "v4"})
    for group in contract.FULL_GROUPS:
        monkeypatch.delitem(renv.SEAM_OF_GROUP, group, raising=False)
    with pytest.raises(ValueError, match="no SGLang seam.*gemm.*lm_head"):
        renv.bound_seams(backends)
    native = {**backends, **{g: "native" for g in contract.FULL_GROUPS}}
    assert not set(contract.FULL_GROUPS) & set(renv.bound_seams(native))


def test_pending_seams_name_their_owner_rows():
    for name in ("dense_projections", "routed_experts_mxfp4", "gated_mla_projections",
                 "dsa_indexer_scores", "dsa_sparse_attention", "lm_head_projection"):  # fmt: skip
        assert name in PENDING_SEAMS and "row" in PENDING_SEAMS[name]
    assert not {"attn_res", "rmsnorm", "dsa_topk", "logp"} & set(PENDING_SEAMS)


def test_model_requires_extension_symbols_per_seam():
    pytest.importorskip("sglang")
    from rl_engine.integrations.engines.rollout.sglang.kimi_k31_strict import model

    for seam in SEAMS:
        # the TP reductions are NCCL and PyTorch, without a kernel of their own
        assert model.REQUIRED_SYMBOLS[seam] or seam == "tp_reduce"
    assert "canonical" in model.EXTENSION_BACKENDS


def test_contract_record_complete_once_every_group_ran():
    from rl_engine.integrations.engines.rollout.sglang.kimi_k31_strict.readback import (
        contract_record,
    )

    row = {"strict": 3, "native": 0, "impl_id": "x", "installed_modules": 1,
           "expected_per_forward": None}  # fmt: skip
    snap = {"forwards": 3, "seams": {s: dict(row) for s in SEAMS}}
    rec = contract_record(snap, contract.backend_names({}), "strict", rank=0)
    assert rec["complete"] and rec["fallback_free"]
    assert all(rec["ops"][op]["visits"] == 3 for op in contract.OP_GROUPS)
    assert rec["ops"]["rmsnorm"]["profile"] == "canonical-rms-norm"
    assert rec["ops"]["logp"]["profile"] == "cuda-vocab-parallel-logp-ws2"
    # only SGLang call sites outside the contract are left unbound
    assert all(u.split(" ")[0] in PENDING_SEAMS for u in rec["unbound"])
    snap["seams"]["dsa_topk"]["strict"] = 0
    rec = contract_record(snap, contract.backend_names({}), "strict", rank=0)
    assert not rec["complete"] and not rec["fallback_free"]


# --------------------------------------------------------------------------- RMSNorm
class _Norm(torch.nn.Module):
    def __init__(self, hidden=16, **attrs):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.rand(hidden) + 0.5)
        self.variance_epsilon = 1e-5
        self.cast_x_before_out_mul = False
        self.override_orig_dtype = None
        self.variance_size_override = None
        self.native_calls = 0
        for k, v in attrs.items():
            setattr(self, k, v)

    def forward(self, x, residual=None):
        self.native_calls += 1
        y = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-5)
        out = (y * self.weight.float()).to(x.dtype)
        return out if residual is None else (out, x + residual)


def test_rmsnorm_noop_control_calls_native_and_claims_strict(tmp_path):
    ctx = _ctx("noop_control", capture=str(tmp_path))
    norm = _Norm()
    seam = cs.RMSNormSeam(norm, ctx, "input")
    x = torch.randn(5, 16)
    torch.testing.assert_close(seam(x), _Norm.forward(norm, x), rtol=0, atol=0)
    assert norm.native_calls == 2 and _count(ctx, "rmsnorm") == 1
    saved = torch.load(next(tmp_path.glob("rmsnorm-*.pt")), weights_only=False)
    assert saved["kind"] == "unknown-w0-input" and saved["mode"] == "noop_control"
    assert saved["impl"] == "canonical" and saved["eps"] == pytest.approx(1e-5)


def test_rmsnorm_strict_refuses_fused_residual_and_variants():
    ctx = _ctx("strict")
    seam = cs.RMSNormSeam(_Norm(), ctx, "post_attn")
    with pytest.raises(cs.StrictSeamError, match="fused residual"):
        seam(torch.randn(2, 16), torch.randn(2, 16))
    # noop_control passes the fused form through to SGLang
    noop = cs.RMSNormSeam(_Norm(), _ctx("noop_control"), "post_attn")
    assert isinstance(noop(torch.randn(2, 16), torch.randn(2, 16)), tuple)
    for attr in ("cast_x_before_out_mul", "override_orig_dtype", "variance_size_override"):
        with pytest.raises(cs.StrictSeamError, match=attr):
            cs.RMSNormSeam(_Norm(**{attr: True}), ctx, "q_a")


def test_rmsnorm_weight_shape_is_checked():
    with pytest.raises(cs.StrictSeamError, match="weight"):
        cs.rms_norm(torch.randn(3, 16), torch.ones(8), 1e-5)


def test_norm_labels_and_score_norms():
    assert cs.norm_label("language_model.model.layers.3.input_layernorm") == "input"
    assert cs.norm_label("language_model.model.layers.1.mlp.routed_expert_norm") == "latent"
    assert cs.norm_label("language_model.model.layers.3.self_attn.kv_a_layernorm") == "kv_a"
    assert cs.norm_label("language_model.model.norm") == "final"
    assert "language_model.model.layers.0.mlp_res_norm".endswith(cs.SCORE_NORM_SUFFIXES)


# --------------------------------------------------------------------------- AttnRes
class _Bank:
    """Stand-in of SGLang's ``AttnResidual`` (same fields the hook reads)."""

    def __init__(self, tokens=4, blocks=3, hidden=16, valid=0, dtype=torch.float32):
        self.block_residual = torch.randn(tokens, blocks, hidden, dtype=dtype)
        self.num_valid_blocks = valid
        self.written_on_slice = False

    def write(self, prefix, rows=None):
        self.block_residual[:, self.num_valid_blocks, :].copy_(prefix)
        self.num_valid_blocks += 1


def _score_modules(hidden=16):
    proj = SimpleNamespace(weight=torch.randn(1, hidden))
    norm = SimpleNamespace(weight=torch.rand(hidden) + 0.5, variance_epsilon=1e-6)
    return proj, norm


def _fake_attn_residual(monkeypatch, mixed_by_native):
    mod = types.ModuleType("sglang.srt.layers.attn_residual")
    mod.aggregate_stream = mixed_by_native
    for name in ("sglang", "sglang.srt", "sglang.srt.layers"):
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name) or types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "sglang.srt.layers.attn_residual", mod)


def test_attn_res_layer0_read_is_the_output_norm_alone(monkeypatch):
    ctx = _ctx("strict")
    cs.activate(ctx)
    bank = _Bank(valid=0)
    proj, snorm = _score_modules()
    x = torch.randn(4, 16)
    normed, prefix = cs._attn_res_forward(bank, x, None, proj, snorm, lambda t: t * 2, write=True)
    torch.testing.assert_close(normed, x * 2)
    assert prefix is x and bank.num_valid_blocks == 1
    torch.testing.assert_close(bank.block_residual[:, 0], x)
    assert _count(ctx, "attn_res") == 0  # no mix: nothing banked yet


def test_attn_res_noop_control_mixes_natively_then_norms(monkeypatch, tmp_path):
    seen = {}

    def native_mix(prefix, bank, nvb, proj, norm):
        seen["nvb"] = nvb
        return prefix + bank[:, :nvb].sum(1)

    _fake_attn_residual(monkeypatch, native_mix)
    ctx = _ctx("noop_control", capture=str(tmp_path))
    cs.activate(ctx)
    bank = _Bank(valid=2)
    proj, snorm = _score_modules()
    residual, contribution = torch.randn(4, 16), torch.randn(4, 16)
    normed, prefix = cs._attn_res_forward(
        bank, contribution, residual, proj, snorm, lambda t: -t, write=True
    )
    torch.testing.assert_close(prefix, residual + contribution)
    torch.testing.assert_close(normed, -(prefix + bank.block_residual[:, :2].sum(1)))
    assert seen["nvb"] == 2 and bank.num_valid_blocks == 3
    assert _count(ctx, "attn_res") == 1
    saved = torch.load(next(tmp_path.glob("attn_res-*.pt")), weights_only=False)
    assert saved["kind"] == "unknown-w0-nvb2" and tuple(saved["bank"].shape) == (4, 2, 16)


def test_attn_res_refuses_a_full_read_after_a_slice_write():
    cs.activate(_ctx("strict"))
    bank = _Bank(valid=1)
    bank.written_on_slice = True
    proj, snorm = _score_modules()
    with pytest.raises(RuntimeError, match="stale"):
        cs._attn_res_forward(bank, torch.randn(4, 16), None, proj, snorm, lambda t: t)


def test_attn_res_unbound_group_and_no_model_stay_native():
    calls = []
    cs._NATIVE["attn_res_forward"] = lambda *a: calls.append(a) or ("native", None)
    proj, snorm = _score_modules()
    assert cs._attn_res_forward(_Bank(valid=1), torch.randn(4, 16), None, proj, snorm,
                                lambda t: t)[0] == "native"  # fmt: skip
    cs.activate(_ctx("strict", {k: v for k, v in IMPLS.items() if k != "attn_res"}))
    assert cs._attn_res_forward(_Bank(valid=1), torch.randn(4, 16), None, proj, snorm,
                                lambda t: t)[0] == "native"  # fmt: skip
    assert len(calls) == 2


def test_fused_bank_kernels_are_declined_in_strict_only():
    cs._NATIVE["forward_sp_all_gather"] = lambda self, *a, **k: "fused"
    declined = cs._declined("forward_sp_all_gather")
    assert declined(object()) == "fused"  # no strict model
    cs.activate(_ctx("noop_control"))
    assert declined(object()) == "fused"
    cs.activate(_ctx("strict"))
    assert declined(object()) is None  # SGLang falls back to the unfused read


# ------------------------------------------------------------------------- DSA top-k
def test_dsa_topk_noop_control_calls_native(tmp_path):
    native_out = torch.tensor([[1, 0, -1]], dtype=torch.int32)
    cs._NATIVE["topk_func"] = lambda self, score, lengths, topk, row_starts=None: native_out
    ctx = _ctx("noop_control", capture=str(tmp_path))
    cs.activate(ctx)
    score = torch.randn(1, 5)
    out = cs._topk_func(None, score, torch.tensor([2]), 3, row_starts=torch.tensor([1]))
    assert out is native_out and _count(ctx, "dsa_topk") == 1
    saved = torch.load(next(tmp_path.glob("dsa_topk-*.pt")), weights_only=False)
    assert saved["starts"].tolist() == [1] and saved["ends"].tolist() == [3]
    assert saved["topk"] == 3 and saved["impl"] == "cuda"


def test_dsa_topk_strict_ranks_fp32_only():
    cs.activate(_ctx("strict"))
    with pytest.raises(cs.StrictSeamError, match="FP32"):
        cs._topk_func(None, torch.randn(2, 8, dtype=torch.bfloat16), torch.tensor([8, 8]), 4)


def test_dsa_topk_golden_matches_sglang_semantics():
    """Request-local indices, ties to the larger index, -1 for short rows and -inf scores."""
    score = torch.tensor([[0.5, 2.0, 2.0, -1.0, 9.0, float("-inf")],
                          [3.0, 1.0, float("-inf"), 0.0, 0.0, 0.0]])  # fmt: skip
    starts = torch.tensor([1, 0], dtype=torch.int32)
    ends = torch.tensor([4, 3], dtype=torch.int32)
    try:
        out = cs.dsa_topk(score, starts, ends, 4, "golden")
    except (RuntimeError, ValueError) as exc:  # golden needs the device the scores are on
        pytest.skip(f"golden top-k unavailable here: {exc}")
    assert out.tolist() == [[1, 0, 2, -1], [0, 1, -1, -1]]


# ------------------------------------------------------------------------------ logp
def _ws2_reference(z: torch.Tensor, ids: torch.Tensor, tiles: int) -> torch.Tensor:
    from rl_engine.contracts.operators.logprob import (
        LogprobContract,
        LogprobDType,
        LogprobRole,
        MaskSpec,
        ReductionSpec,
        ShardingSpec,
    )
    from rl_engine.reference.logprob.vocab_parallel_logp import VocabParallelLogprobOp

    rows, vocab = z.shape
    spec = LogprobContract(
        role=LogprobRole.TRAIN,  # the trainer's role: the arithmetic does not depend on it
        dtype=LogprobDType.FP32,
        mask=MaskSpec(num_tokens=rows, active_mask=(True,) * rows),
        sharding=ShardingSpec(
            tp_rank=0,
            tp_world_size=1,
            vocab_shard_bounds=((0, vocab),),
            real_vocab_size=vocab,
            padded_vocab_size=vocab,
        ),  # fmt: skip
        reduction=ReductionSpec(),
    )
    return VocabParallelLogprobOp().apply(z, ids, contract=spec, num_vocab_tiles=tiles)[0]


def _tiles() -> int:
    return contract.ARITH_PARAMS["v1"]["logp_num_vocab_tiles"]


def test_selected_logp_is_the_trainers_ws2_op():
    z = torch.randn(6, 64 * 8) * 4
    ids = torch.randint(0, z.shape[1], (6,))
    got = cs.selected_logp(z, ids, "reference")
    assert torch.equal(got, _ws2_reference(z, ids, _tiles()))
    torch.testing.assert_close(got, torch.log_softmax(z, -1).gather(1, ids[:, None])[:, 0])
    assert cs.selected_logp(z[:0], ids[:0], "reference").shape == (0,)


def test_logp_merges_over_the_attention_tp_group(monkeypatch):
    """DP attention: each DP group samples its own rows, so the WS2 merge group is the
    attention-TP group, not the full TP group (row 53, rollout TP32 with attention DP 4)."""
    import sys

    def coord(rank, world, tag):
        return SimpleNamespace(rank_in_group=rank, world_size=world, device_group=tag)

    ps = SimpleNamespace(get_tp_group=lambda: coord(16, 32, "tp"),
                         get_attn_tp_group=lambda: coord(0, 8, "attn_tp"))  # fmt: skip
    dist = SimpleNamespace(parallel_state=ps)
    monkeypatch.setitem(
        sys.modules, "sglang", SimpleNamespace(srt=SimpleNamespace(distributed=dist))
    )
    monkeypatch.setitem(sys.modules, "sglang.srt", sys.modules["sglang"].srt)
    monkeypatch.setitem(sys.modules, "sglang.srt.distributed", dist)
    monkeypatch.setitem(sys.modules, "sglang.srt.distributed.parallel_state", ps)
    assert _REAL_TP() == (0, 8, "attn_tp")
    # an SGLang without the attention-TP getter: the TP group
    del ps.get_attn_tp_group
    assert _REAL_TP() == (16, 32, "tp")


def test_selected_logp_refuses_uneven_vocab_shards(monkeypatch):
    monkeypatch.setattr(cs, "_tp", lambda: (0, 3, None))
    with pytest.raises(cs.StrictSeamError, match="evenly"):
        cs.selected_logp(torch.randn(2, 64), torch.tensor([0, 1]), "reference")


def _sampling(temps, greedy=False, custom=False, support=None):
    return SimpleNamespace(temperatures=temps, is_all_greedy=greedy,
                           has_custom_logit_processor=custom,
                           sampling_support_logprobs_capture_indices=support)  # fmt: skip


def _native_sampler(self, logits_output, sampling_info, return_logprob, top_nums=(),
                    token_ids=(), *_, **__):  # fmt: skip
    """SGLang's in-place pattern: scale, softmax, sample, write the logprobs (top-k by
    ``torch.topk`` of the log-softmax, as SGLang's ``get_top_logprobs``)."""
    logits = logits_output.next_token_logits
    if not sampling_info.is_all_greedy:
        logits.div_(sampling_info.temperatures)
    ids = logits.argmax(-1)
    lp = torch.log_softmax(logits, -1)
    logits[:] = torch.softmax(logits, -1)  # the probs overwrite the logits
    if return_logprob:
        logits_output.next_token_logprobs = lp.gather(1, ids[:, None])[:, 0]
        if any(top_nums):
            v, i = lp.topk(max(top_nums), dim=-1)
            logits_output.next_token_top_logprobs_val = [v[r, :k] for r, k in enumerate(top_nums)]
            logits_output.next_token_top_logprobs_idx = [i[r, :k] for r, k in enumerate(top_nums)]
        if any(t is not None for t in token_ids):
            logits_output.next_token_token_ids_logprobs_val = [
                lp[r, torch.tensor(t or [], dtype=torch.long)] for r, t in enumerate(token_ids)
            ]
            logits_output.next_token_token_ids_logprobs_idx = [t or [] for t in token_ids]
    return ids


def _logits(rows=5, vocab=64 * 4):
    return SimpleNamespace(next_token_logits=torch.randn(rows, vocab) * 3,
                           next_token_logprobs=None, next_token_top_logprobs_val=None,
                           next_token_top_logprobs_idx=None,
                           next_token_token_ids_logprobs_val=None,
                           next_token_token_ids_logprobs_idx=None)  # fmt: skip


def _ws2_lse(z, tiles):
    from rl_engine.contracts.operators.logprob import (  # fmt: skip
        LogprobContract,
        LogprobDType,
        LogprobRole,
        MaskSpec,
        ReductionSpec,
        ShardingSpec,
    )
    from rl_engine.reference.logprob.vocab_parallel_logp import VocabParallelLogprobOp

    rows, vocab = z.shape
    spec = LogprobContract(
        role=LogprobRole.INFER, dtype=LogprobDType.FP32,
        mask=MaskSpec(num_tokens=rows, active_mask=(True,) * rows),
        sharding=ShardingSpec(tp_rank=0, tp_world_size=1, vocab_shard_bounds=((0, vocab),),
                              real_vocab_size=vocab, padded_vocab_size=vocab),
        reduction=ReductionSpec(),
    )  # fmt: skip
    ids = torch.zeros(rows, dtype=torch.long)
    return VocabParallelLogprobOp().apply(z, ids, contract=spec, num_vocab_tiles=tiles)[1]


def _sorted_reference(z, k):
    """Independent order: value descending, equal values to the larger id, by a plain sort."""
    vocab = z.shape[1]
    ids = torch.arange(vocab).expand_as(z)
    # a stable descending sort of the ids reversed puts the larger id first among ties
    order = torch.sort(z.flip(1), dim=1, descending=True, stable=True).indices
    return (vocab - 1 - order)[:, :k], ids


@pytest.mark.parametrize("greedy", [False, True])
def test_sampler_strict_returns_ws2_logp_of_the_scaled_logits(greedy, tmp_path):
    cs._NATIVE["sampler_forward"] = _native_sampler
    ctx = _ctx("strict", {**IMPLS, "logp": "reference"}, capture=str(tmp_path))
    cs.activate(ctx)
    out = _logits()
    raw = out.next_token_logits.clone()
    temps = torch.full((5, 1), 0.7)
    ids = cs._sampler_forward(None, out, _sampling(temps, greedy), True, [0] * 5, [None] * 5,
                              torch.arange(5))  # fmt: skip
    z = raw if greedy else raw / temps
    assert torch.equal(out.next_token_logprobs, _ws2_reference(z, ids, _tiles()))
    assert _count(ctx, "logp") == 1
    saved = torch.load(next(tmp_path.glob("logp-*.pt")), weights_only=False)
    assert saved["kind"] == "sample-w0" and torch.equal(saved["z"], z)
    assert (saved["tp_world"], saved["num_vocab_tiles"]) == (1, _tiles())


def test_sampler_noop_control_keeps_sglang_logp():
    cs._NATIVE["sampler_forward"] = _native_sampler
    ctx = _ctx("noop_control", {**IMPLS, "logp": "reference"})
    cs.activate(ctx)
    out = _logits()
    raw = out.next_token_logits.clone()
    ids = cs._sampler_forward(None, out, _sampling(torch.ones(5, 1)), True, [], [], None)
    native = torch.log_softmax(raw, -1).gather(1, ids[:, None])[:, 0]
    torch.testing.assert_close(out.next_token_logprobs, native)
    assert _count(ctx, "logp") == 1


def test_sampler_without_logprobs_is_untouched():
    cs._NATIVE["sampler_forward"] = _native_sampler
    ctx = _ctx("strict")
    cs.activate(ctx)
    out = _logits()
    cs._sampler_forward(None, out, _sampling(torch.ones(5, 1)), False, [], [], None)
    assert out.next_token_logprobs is None and _count(ctx, "logp") == 0


@pytest.mark.parametrize("greedy", [False, True])
def test_sampler_strict_top_logprobs_are_ws2_over_a_stable_top_k(greedy, tmp_path):
    cs._NATIVE["sampler_forward"] = _native_sampler
    ctx = _ctx("strict", {**IMPLS, "logp": "reference"}, capture=str(tmp_path))
    cs.activate(ctx)
    out = _logits(rows=4)
    # ties: equal logits must rank the larger id first, whatever torch.topk does
    out.next_token_logits[0, 10] = out.next_token_logits[0, 200] = 50.0
    raw = out.next_token_logits.clone()
    temps = torch.full((4, 1), 0.8)
    top_nums = [3, 0, 7, 7]
    ids = cs._sampler_forward(None, out, _sampling(temps, greedy), True, top_nums, [None] * 4,
                              None)  # fmt: skip
    z = raw if greedy else raw / temps
    lse = _ws2_lse(z, _tiles())
    ref_ids, _ = _sorted_reference(z, 7)
    for r, k in enumerate(top_nums):
        assert torch.equal(out.next_token_top_logprobs_idx[r], ref_ids[r, :k])
        assert torch.equal(out.next_token_top_logprobs_val[r], z[r, ref_ids[r, :k]] - lse[r])
    assert out.next_token_top_logprobs_idx[0][:2].tolist() == [200, 10]
    # the sampled token, when it is a candidate, carries its returned logprob bit for bit
    for r in (0, 2, 3):
        hit = (out.next_token_top_logprobs_idx[r] == ids[r]).nonzero()
        assert hit.numel() == 1
        assert torch.equal(
            out.next_token_top_logprobs_val[r][hit[0, 0]], out.next_token_logprobs[r]
        )
    assert _count(ctx, "logp") == 1
    saved = torch.load(next(tmp_path.glob("logp-*.pt")), weights_only=False)
    assert saved["kind"] == "sample_top-w0" and saved["top_nums"] == top_nums
    assert torch.equal(saved["top_ids"][3], out.next_token_top_logprobs_idx[3])


def test_sampler_strict_token_id_logprobs_use_the_ws2_normaliser():
    cs._NATIVE["sampler_forward"] = _native_sampler
    cs.activate(_ctx("strict", {**IMPLS, "logp": "reference"}))
    out = _logits(rows=3)
    raw = out.next_token_logits.clone()
    wanted = [[5, 1, 5], None, []]
    cs._sampler_forward(None, out, _sampling(torch.ones(3, 1)), True, [0, 0, 0], wanted, None)
    lse = _ws2_lse(raw, _tiles())
    vals = out.next_token_token_ids_logprobs_val
    assert torch.equal(vals[0], raw[0, [5, 1, 5]] - lse[0])
    assert vals[1].numel() == 0 and vals[2].numel() == 0
    assert out.next_token_token_ids_logprobs_idx == [[5, 1, 5], [], []]
    assert out.next_token_top_logprobs_val is None


def test_sampler_noop_control_serves_sglang_top_logprobs(tmp_path):
    cs._NATIVE["sampler_forward"] = _native_sampler
    ctx = _ctx("noop_control", {**IMPLS, "logp": "reference"}, capture=str(tmp_path))
    cs.activate(ctx)
    out = _logits(rows=2)
    raw = out.next_token_logits.clone()
    cs._sampler_forward(None, out, _sampling(torch.ones(2, 1)), True, [4, 4], [None] * 2, None)
    v, i = torch.log_softmax(raw, -1).topk(4, dim=-1)
    assert torch.equal(out.next_token_top_logprobs_idx[1], i[1])
    torch.testing.assert_close(out.next_token_top_logprobs_val[1], v[1])
    saved = torch.load(next(tmp_path.glob("logp-*.pt")), weights_only=False)
    assert saved["kind"] == "sample_top-w0"


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"top": [0, 257]}, "outside"),
        ({"top": [0, 2049]}, "outside"),
        ({"ids": [None, [256]]}, "outside"),
        ({"support": torch.tensor([0])}, "support-mode"),
        ({"custom": True}, "custom logit"),
        ({"watermark": True}, "watermark"),
    ],
)
def test_sampler_strict_fails_closed(kwargs, message):
    cs._NATIVE["sampler_forward"] = _native_sampler
    cs.activate(_ctx("strict", {**IMPLS, "logp": "reference"}))
    out = _logits(rows=2)
    sampling = _sampling(torch.ones(2, 1), custom=kwargs.get("custom", False),
                         support=kwargs.get("support"))  # fmt: skip
    native = cs._NATIVE["sampler_forward"]
    cs._NATIVE["sampler_forward"] = lambda s, lo, si, rl, tn, ti, *a, **k: native(
        s, lo, si, rl, [0] * len(tn), [None] * len(ti), *a, **k)  # fmt: skip
    with pytest.raises(cs.StrictSeamError, match=message):
        cs._sampler_forward(
            None, out, sampling, True,
            kwargs.get("top", [0, 0]), kwargs.get("ids", [None, None]), None,
            logprob_logits=out.next_token_logits if kwargs.get("watermark") else None,
        )  # fmt: skip


def test_prefill_only_top_and_token_id_logprobs_are_refused_in_strict_only():
    cs._NATIVE["compute_logprobs_only"] = lambda self, *a, **k: "native"
    cs.activate(_ctx("strict"))
    # a prompt-scoring request asks for neither: SGLang returns nothing, nothing to bind
    assert cs._compute_logprobs_only(None, None, None, [0, 0], [None, []]) == "native"
    for top, ids in (([0, 5], [None, None]), ([0, 0], [None, [3]])):
        with pytest.raises(cs.StrictSeamError, match="prefill-only"):
            cs._compute_logprobs_only(None, None, None, top, ids)
    cs.activate(_ctx("noop_control"))
    assert cs._compute_logprobs_only(None, None, None, [5], [[3]]) == "native"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_top_logprobs_equal_the_golden():
    pytest.importorskip("rl_engine._C")
    from rl_engine.backends.extension import _C

    if not hasattr(_C, "stable_topk_per_row_out"):
        pytest.skip("rl_engine._C lacks stable_topk_per_row_out")
    z = (torch.randn(9, 163840, device="cuda") * 4).round()  # many ties
    lse = torch.logsumexp(z, -1)
    got_v, got_i = cs.top_logprobs(z, lse, 128, "cuda")
    ref_v, ref_i = cs.top_logprobs(z, lse, 128, "reference")
    assert torch.equal(got_i, ref_i) and torch.equal(got_v, ref_v)


def _native_input(self, *, pruned_states, input_logprob_indices, get_logits_fn,
                  logits_metadata, **_):  # fmt: skip
    """Two chunks, logits per chunk, log_softmax per row (SGLang's unchunked semantics)."""
    weight = logits_metadata.weight
    pieces = []
    for lo, hi in ((0, 3), (3, pruned_states.shape[0])):
        chunk = get_logits_fn(pruned_states[lo:hi], None, logits_metadata)
        idx = [i - lo for i in logits_metadata.input_logprob_indices_cpu if lo <= i < hi]
        rows = torch.tensor(idx, dtype=torch.long)
        lp = torch.log_softmax(chunk[rows], -1)
        n0 = sum(1 for i in logits_metadata.input_logprob_indices_cpu if i < lo)
        tgt = logits_metadata.extend_input_logprob_token_ids_gpu[n0 : n0 + len(idx)]
        pieces.append(lp.gather(1, tgt[:, None])[:, 0])
    del weight
    return SimpleNamespace(token_logprobs=torch.cat(pieces), input_copy_done=None), "sampled"


def _input_kwargs(weight, states):
    idx = [0, 1, 2, 4, 5]
    md = SimpleNamespace(
        weight=weight,
        input_logprob_indices_cpu=idx,
        extend_input_logprob_token_ids_gpu=torch.tensor([3, 9, 1, 200, 7]),
        extend_return_top_logprob=False,
        extend_token_ids_logprob=False,
    )
    return dict(
        pruned_states=states,
        sample_indices=None,
        input_logprob_indices=torch.tensor(idx),
        token_to_seq_idx=None,
        lm_head=None,
        get_logits_fn=lambda s, _h, _m, **_k: s @ weight,
        logits_metadata=md,
        skip_chunking_for_dp_attn=False,
    )


def test_input_logprobs_strict_are_ws2_per_chunk_in_order(tmp_path):
    cs._NATIVE["input_logprob_forward"] = _native_input
    ctx = _ctx("strict", {**IMPLS, "logp": "reference"}, capture=str(tmp_path))
    cs.activate(ctx)
    weight, states = torch.randn(8, 256), torch.randn(6, 8)
    kw = _input_kwargs(weight, states)
    result, sampled = cs._input_logprob_forward(None, **kw)
    # the seam's input is the logits SGLang computed per chunk (rows 0:3, 3:6): a CPU GEMM
    # may pick another kernel for 3 rows than for 6, so the full-batch product is not them
    z = torch.cat([states[:3] @ weight, states[3:] @ weight])[torch.tensor([0, 1, 2, 4, 5])]
    ids = kw["logits_metadata"].extend_input_logprob_token_ids_gpu
    assert sampled == "sampled"
    assert torch.equal(result.token_logprobs, _ws2_reference(z, ids, _tiles()))
    assert _count(ctx, "logp") == 1
    kinds = {torch.load(p, weights_only=False)["kind"] for p in tmp_path.glob("logp-*.pt")}
    assert kinds == {"prompt-w0"}


def test_input_logprobs_noop_and_refusals():
    cs._NATIVE["input_logprob_forward"] = _native_input
    weight, states = torch.randn(8, 256), torch.randn(6, 8)
    cs.activate(_ctx("noop_control", {**IMPLS, "logp": "reference"}))
    native, _ = _native_input(None, **_input_kwargs(weight, states))
    result, _ = cs._input_logprob_forward(None, **_input_kwargs(weight, states))
    assert torch.equal(result.token_logprobs, native.token_logprobs)
    cs.activate(_ctx("strict", {**IMPLS, "logp": "reference"}))
    kw = _input_kwargs(weight, states)
    kw["logits_metadata"].extend_return_top_logprob = True
    with pytest.raises(cs.StrictSeamError, match="top / token-id"):
        cs._input_logprob_forward(None, **kw)


# --------------------------------------------------------------------- class hooks
def test_install_class_hooks_replaces_sglang_methods_once(monkeypatch):
    classes = {}
    specs = {
        "sglang.srt.layers.attention.dsa.dsa_topk_backend": ("DSATopKBackend", ("topk_func",)),
        "sglang.srt.layers.attn_residual": (
            "AttnResidual", ("forward", "forward_sp_all_gather", "forward_sp_reduce_scatter")),
        "sglang.srt.layers.logprob_processor": ("InputLogprobProcessor", ("forward",)),
        "sglang.srt.layers.sampler": ("Sampler", ("forward", "compute_logprobs_only")),
    }  # fmt: skip
    for modname, (cls_name, methods) in specs.items():
        cls = type(cls_name, (), {m: (lambda self, *a, **k: m) for m in methods})
        mod = types.ModuleType(modname)
        setattr(mod, cls_name, cls)
        monkeypatch.setitem(sys.modules, modname, mod)
        classes[cls_name] = cls
    cs._NATIVE.clear()
    cs.install_class_hooks()
    assert classes["AttnResidual"].forward is cs._attn_res_forward
    assert classes["DSATopKBackend"].topk_func is cs._topk_func
    assert classes["Sampler"].forward is cs._sampler_forward
    assert classes["Sampler"].compute_logprobs_only is cs._compute_logprobs_only
    assert classes["InputLogprobProcessor"].forward is cs._input_logprob_forward
    natives = dict(cs._NATIVE)
    cs.install_class_hooks()  # idempotent: the natives are not re-read from the hooks
    assert cs._NATIVE == natives and len(natives) == 7


def test_unfuse_dsa_topk_sets_sglang_switch(monkeypatch):
    monkeypatch.delenv("SGLANG_DSA_FUSE_TOPK", raising=False)
    cs.unfuse_dsa_topk()
    try:  # with SGLang, its own setter owns the variable's spelling
        from sglang.srt.environ import envs

        assert envs.SGLANG_DSA_FUSE_TOPK.get() is False
    except ImportError:
        assert os.environ["SGLANG_DSA_FUSE_TOPK"] == "0"


def test_ledger_bump_is_atomic_per_counter():
    ledger = DispatchLedger(SEAMS, torch.device("cpu"))
    for _ in range(3):
        ledger.bump("rmsnorm", "strict")
    ledger.bump("rmsnorm", "native")
    ledger.bump("logp", "strict")
    snap = ledger.snapshot()["seams"]
    assert (snap["rmsnorm"]["strict"], snap["rmsnorm"]["native"]) == (3, 1)
    assert snap["logp"]["strict"] == 1 and snap["kda"]["strict"] == 0


# ------------------------------------------------- CUDA: seam == operator, recompute
def _probe():
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    try:
        import kimi_k31_sglang_strict_check as probe
    finally:
        sys.path.pop(0)
    return probe


def _bump_one_ulp(t: torch.Tensor) -> torch.Tensor:
    flat = t.clone().reshape(-1)
    if flat.dtype.is_floating_point:
        width = {2: torch.int16, 4: torch.int32}[flat.element_size()]
        flat.view(width)[0] += 1
    else:
        flat[0] += 1
    return flat.reshape(t.shape)


def _recompute_accepts_and_rejects(seam: str, rec: dict) -> None:
    probe = _probe()
    row = probe.RECOMPUTE[seam](rec)
    assert probe._mismatches(row) == 0, row
    rec = {**rec, "out": _bump_one_ulp(rec["out"])}
    assert probe._mismatches(probe.RECOMPUTE[seam](rec)) > 0


@pytest.mark.skipif(not _has_ext("rmsnorm_forward"), reason="needs CUDA and rl_engine._C")
def test_strict_rmsnorm_seam_is_the_operator(tmp_path):
    from rl_engine.backends.extension import _C

    ctx = _ctx("strict", capture=str(tmp_path), device="cuda")
    norm = _Norm(hidden=1536).cuda().to(torch.bfloat16)
    seam = cs.RMSNormSeam(norm, ctx, "q_a")
    latent = torch.randn(33, 2048, device="cuda", dtype=torch.bfloat16)
    x = latent[:, :1536]  # MLA's kv split hands the norm a strided view
    out = seam(x)
    ref, _ = _C.rmsnorm_forward(x.contiguous(), norm.weight.contiguous(), 1e-5)
    assert torch.equal(out, ref) and norm.native_calls == 0
    rec = torch.load(next(tmp_path.glob("rmsnorm-*.pt")), weights_only=False)
    _recompute_accepts_and_rejects("rmsnorm", rec)


@pytest.mark.skipif(
    not _has_ext("attn_res_fwd", "rmsnorm_forward"), reason="needs CUDA and rl_engine._C"
)
def test_strict_attn_res_seam_is_the_operator(tmp_path):
    from rl_engine.contracts.operators.attn_res import AttnResContract
    from rl_engine.ops.norm.attn_res import attn_res_mix

    ctx = _ctx("strict", capture=str(tmp_path), device="cuda")
    cs.activate(ctx)
    hidden = 7168
    bank = _Bank(tokens=9, blocks=4, hidden=hidden, valid=3, dtype=torch.bfloat16)
    bank.block_residual = bank.block_residual.cuda()
    proj = SimpleNamespace(weight=torch.randn(1, hidden, device="cuda", dtype=torch.bfloat16))
    snorm = SimpleNamespace(weight=torch.rand(hidden, device="cuda", dtype=torch.bfloat16) + 0.5,
                            variance_epsilon=1e-5)  # fmt: skip
    out_norm = _Norm(hidden=hidden).cuda().to(torch.bfloat16)
    out_seam = cs.RMSNormSeam(out_norm, ctx, "input")
    residual = torch.randn(9, hidden, device="cuda", dtype=torch.bfloat16)
    contribution = torch.randn(9, hidden, device="cuda", dtype=torch.bfloat16)
    banked = bank.block_residual[:, :3].contiguous()
    normed, prefix = cs._attn_res_forward(bank, contribution, residual, proj, snorm, out_seam)
    mixed = attn_res_mix(residual + contribution, banked, snorm.weight,
                         proj.weight.reshape(hidden),
                         contract=AttnResContract(hidden=hidden, eps=1e-5))  # fmt: skip
    assert torch.equal(prefix, residual + contribution)
    assert torch.equal(normed, cs.rms_norm(mixed, out_norm.weight, 1e-5))
    assert _count(ctx, "attn_res") == 1 and _count(ctx, "rmsnorm") == 1
    rec = torch.load(next(tmp_path.glob("attn_res-*.pt")), weights_only=False)
    _recompute_accepts_and_rejects("attn_res", rec)


@pytest.mark.skipif(not _has_ext("stable_topk_per_row_out"), reason="needs CUDA and rl_engine._C")
def test_strict_dsa_topk_seam_is_the_operator(tmp_path):
    from rl_engine.contracts.operators.dsa_topk import DSATopKContract
    from rl_engine.ops.attention.dsa_topk import dsa_topk_select

    ctx = _ctx("strict", capture=str(tmp_path), device="cuda")
    cs.activate(ctx)
    score = torch.randn(7, 3000, device="cuda")
    score[2, 10:40] = float("-inf")  # masked keys inside a row's range
    score[:, 100:200] = 0.25  # ties: the larger index wins
    lengths = torch.tensor([3000, 2500, 50, 2048, 1, 2049, 700], device="cuda")
    starts = torch.tensor([0, 100, 0, 500, 7, 0, 2000], device="cuda", dtype=torch.int32)
    lengths = torch.minimum(lengths, 3000 - starts.long())
    out = cs._topk_func(None, score, lengths, 2048, row_starts=starts)
    ref = dsa_topk_select(score, starts, starts + lengths.int(),
                          contract=DSATopKContract(top_k=2048))  # fmt: skip
    expect = ref.masked_fill(ref >= 0, 0) + ref  # same indices ...
    assert torch.equal(out[ref < 0], ref[ref < 0])
    keep = out >= 0
    assert torch.equal(out[keep], expect[keep])
    # ... except that -inf scores read -1, as in SGLang's own top-k
    assert int((out[2] >= 0).sum()) == 20
    rec = torch.load(next(tmp_path.glob("dsa_topk-*.pt")), weights_only=False)
    _recompute_accepts_and_rejects("dsa_topk", rec)


@pytest.mark.skipif(
    not _has_ext("deterministic_logp_tile_stats"), reason="needs CUDA and rl_engine._C"
)
def test_strict_logp_seam_is_the_trainers_operator(tmp_path):
    from rl_engine.backends.cuda.logprob.vocab_parallel_logp import CudaVocabParallelLogprobOp
    from rl_engine.contracts.operators.logprob import (
        LogprobContract,
        LogprobDType,
        LogprobRole,
        MaskSpec,
        ReductionSpec,
        ShardingSpec,
    )

    cs._NATIVE["sampler_forward"] = _native_sampler
    ctx = _ctx("strict", capture=str(tmp_path), device="cuda")
    cs.activate(ctx)
    rows, vocab = 12, 163840
    out = SimpleNamespace(next_token_logits=torch.randn(rows, vocab, device="cuda") * 5,
                          next_token_logprobs=None)  # fmt: skip
    temps = torch.full((rows, 1), 0.8, device="cuda")
    z = out.next_token_logits / temps
    ids = cs._sampler_forward(None, out, _sampling(temps), True, [], [], None)
    # what item 39's compute_log_probs runs on the same FP32 logits at TP 1
    spec = LogprobContract(
        role=LogprobRole.TRAIN,
        dtype=LogprobDType.FP32,
        mask=MaskSpec(num_tokens=rows, active_mask=(True,) * rows),
        sharding=ShardingSpec(
            tp_rank=0,
            tp_world_size=1,
            vocab_shard_bounds=((0, vocab),),
            real_vocab_size=vocab,
            padded_vocab_size=vocab,
        ),  # fmt: skip
        reduction=ReductionSpec(),
    )
    ref, _ = CudaVocabParallelLogprobOp().apply(z, ids, contract=spec, num_vocab_tiles=_tiles())
    assert torch.equal(out.next_token_logprobs, ref)
    rec = torch.load(next(tmp_path.glob("logp-*.pt")), weights_only=False)
    _recompute_accepts_and_rejects("logp", rec)


@pytest.mark.skipif(
    not _has_ext("deterministic_logp_tile_stats"), reason="needs CUDA and rl_engine._C"
)
def test_ws2_tiles_are_global_so_tp_shards_equal_tp1():
    """Why the recompute runs at TP 1 with the served tile count: the contract's
    ``num_vocab_tiles`` tiles span the whole vocabulary, a TP rank reduces the tiles of
    its shard, and the merge runs in global tile order. Two ranks are emulated with the
    op's own tile kernel and merge."""
    from rl_engine.backends.cuda.logprob.vocab_parallel_logp import _CudaKernels
    from rl_engine.reference.logprob.vocab_parallel_logp import _merge_tile_partials

    z = torch.randn(5, 163840, device="cuda") * 4
    n, world = _tiles(), 2
    width = z.shape[1] // world
    parts = [_CudaKernels.tile_stats(z[:, r * width : (r + 1) * width].contiguous(), r * width,
                                     z.shape[1], n // world) for r in range(world)]  # fmt: skip
    m = torch.cat([p[0] for p in parts], 1)
    s = torch.cat([p[1] for p in parts], 1)
    m1, s1 = _CudaKernels.tile_stats(z.contiguous(), 0, z.shape[1], n)
    assert torch.equal(m, m1) and torch.equal(s, s1)
    assert torch.equal(_merge_tile_partials(m, s), _merge_tile_partials(m1, s1))


def test_logp_contract_checks_run_once_per_process(monkeypatch):
    seen = []

    class Op:
        def apply(self, z, ids, *, contract, tp_group, num_vocab_tiles, validate):
            seen.append(validate)
            return torch.zeros(z.shape[0]), None

    monkeypatch.setattr(cs, "_LOGP_OPS", {"reference": Op()})
    for _ in range(3):
        cs.selected_logp(torch.randn(2, 64), torch.tensor([0, 1]), "reference")
    assert seen == [True, False, False]


# ------------------------------------------------------- KDA short conv / gated norm (v2)
from rl_engine.integrations.engines.rollout.sglang.kimi_k31_strict import (  # noqa: E402
    kda_contract_seams as ks,
)


@pytest.fixture
def kda_natives(monkeypatch):
    calls = []

    def prefill(self, layer, fb, x, pool, idx):
        calls.append("prefill")
        return x * 2

    def update(x, pool, w, b=None, activation=None, conv_state_indices=None, **kw):
        calls.append("decode")
        return x * 3

    monkeypatch.setattr(
        ks, "_NATIVE", {"convolve_prefill": prefill, "causal_conv1d_update": update}
    )
    return calls


def _layer(dtype=torch.float32, bias=None, channels=16):
    return SimpleNamespace(conv_weights=torch.randn(channels, 4, dtype=dtype), bias=bias)


def _pool(slots=6, channels=16, dtype=torch.bfloat16):
    # SGLang's KDA conv pool is [slots, K - 1, C]; the conv sees its [slots, C, K - 1] view
    return torch.randn(slots, 3, channels).to(dtype).transpose(-1, -2)


def _extend_batch(seq_lens, prefix_lens, device="cpu"):
    # SGLang keeps extend_prefix_lens on the device, the per-request lengths on the host
    return SimpleNamespace(extend_seq_lens_cpu=list(seq_lens),
                           extend_prefix_lens=torch.tensor(prefix_lens, device=device))  # fmt: skip


def test_kda_conv_noop_control_runs_native_and_zeroes_fresh_rows(kda_natives, tmp_path):
    ctx = _ctx("noop_control", capture=str(tmp_path))
    cs.activate(ctx)
    pool = _pool()
    x = torch.randn(7, 16).to(torch.bfloat16)
    fb = _extend_batch([3, 4], [0, 5])
    y = ks._convolve_prefill(None, _layer(), fb, x, pool, torch.tensor([4, 1]))
    assert torch.equal(y, x * 2) and kda_natives == ["prefill"]
    assert _count(ctx, "kda_conv") == 1
    saved = torch.load(next(tmp_path.glob("kda_conv-*.pt")), weights_only=False)
    assert saved["seq_lens"] == [3, 4] and saved["impl"] == "cuda"
    assert not saved["state_before"][0].any()  # no prefix: zero initial state
    assert torch.equal(saved["state_before"][1], pool[1])


def test_kda_conv_strict_fails_closed(kda_natives):
    cs.activate(_ctx("strict"))
    x, fb, idx = torch.randn(3, 16).to(torch.bfloat16), _extend_batch([3], [0]), torch.tensor([0])
    with pytest.raises(cs.StrictSeamError, match="FP32 checkpoint"):
        ks._convolve_prefill(None, _layer(torch.bfloat16), fb, x, _pool(), idx)
    with pytest.raises(cs.StrictSeamError, match="no bias"):
        ks._convolve_prefill(None, _layer(bias=torch.zeros(16)), fb, x, _pool(), idx)
    with pytest.raises(cs.StrictSeamError, match="BF16 conv states"):
        ks._convolve_prefill(None, _layer(), fb, x, _pool(dtype=torch.float32), idx)
    with pytest.raises(cs.StrictSeamError, match="SiLU"):
        ks._conv_update(x, _pool(), _layer().conv_weights, None, activation=None,
                        conv_state_indices=torch.tensor([0, 1, 2]))  # fmt: skip
    assert kda_natives == []


def test_kda_conv_unbound_stays_native(kda_natives):
    impls = {k: v for k, v in IMPLS.items() if k != "kda_conv"}  # ARITH v1 / native override
    cs.activate(_ctx("strict", impls))
    x = torch.randn(2, 16)
    assert torch.equal(ks._conv_update(x, _pool(), _layer().conv_weights,
                                       conv_state_indices=torch.tensor([0, 1])), x * 3)  # fmt: skip
    assert kda_natives == ["decode"]


class _GatedNorm:
    def __init__(self, activation="sigmoid", hidden=8):
        self.activation, self.eps = activation, 1e-6
        self.weight, self.bias = torch.rand(hidden) + 0.5, None
        self.native_calls = 0

    def forward(self, x, g, residual=None, prenorm=False, residual_in_fp32=False):
        self.native_calls += 1
        return x * torch.sigmoid(g)


def test_kda_norm_seam_noop_refusals_and_install():
    with pytest.raises(cs.StrictSeamError, match="sigmoid"):
        ks.KDANormSeam(_GatedNorm("swish"), _ctx("strict"), "o_norm")
    ctx = _ctx("noop_control", {**IMPLS, "kda_norm": "cuda"})
    norm = _GatedNorm()
    seam = ks.KDANormSeam(norm, ctx, "o_norm")
    x, g = torch.randn(1, 3, 2, 8), torch.randn(3, 2, 8)
    assert torch.equal(seam(x, g), x * torch.sigmoid(g)) and _count(ctx, "kda_norm") == 1
    strict = ks.KDANormSeam(_GatedNorm(), _ctx("strict"), "o_norm")
    with pytest.raises(cs.StrictSeamError, match="residual"):
        strict(x, g, residual=x)
    with pytest.raises(cs.StrictSeamError, match="cuda only"):
        ks.check_backends({**IMPLS, "kda_norm": "golden"})
    ks.check_backends({**IMPLS, "kda_conv": "cuda", "kda_norm": "cuda"})


def test_kda_norm_install_binds_o_norm_only(monkeypatch):
    FusedRMSNormGated = type("FusedRMSNormGated", (torch.nn.Module,), {
        "__init__": lambda self: (torch.nn.Module.__init__(self), _GatedNorm.__init__(self))[0],
        "forward": _GatedNorm.forward,
    })  # fmt: skip
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([torch.nn.Module() for _ in range(2)])
    for layer in model.layers:
        layer.self_attn = torch.nn.Module()
        layer.self_attn.o_norm = FusedRMSNormGated()
        layer.self_attn.other = FusedRMSNormGated()
    ctx = _ctx("strict", {**IMPLS, "kda_norm": "cuda"})
    assert ks.install_kda_norm_seams(model, ctx) == 2
    assert ks.install_kda_norm_seams(model, ctx) == 2  # idempotent
    assert isinstance(model.layers[0].self_attn.o_norm.forward, ks.KDANormSeam)
    assert not isinstance(model.layers[0].self_attn.other.forward, ks.KDANormSeam)


def _conv_ext():
    return _has_ext("k31_kda_short_conv_fwd", "k31_kda_short_conv_decode")


@pytest.mark.skipif(not _conv_ext(), reason="needs CUDA and rl_engine._C with #983's conv")
def test_strict_kda_conv_chunked_prefill_and_decode_equal_one_shot(tmp_path):
    """The trainer's one-shot conv over a whole sequence == the rollout's prefill chunk,
    continuation chunk (initial state from SGLang's pool) and decode steps, bit for bit."""
    from rl_engine.ops.linear_attn.k31_short_conv import kda_short_conv

    ctx = _ctx("strict", {**IMPLS, "kda_conv": "cuda"}, capture=str(tmp_path), device="cuda")
    cs.activate(ctx)
    C, slot = 3 * 256, 2
    w = torch.randn(C, 4, device="cuda")
    layer = SimpleNamespace(conv_weights=w, bias=None)
    pool_raw = torch.randn(5, 3, C, device="cuda").to(torch.bfloat16)  # [slots + spare, K-1, C]
    pool = pool_raw.transpose(-1, -2)
    seq = torch.randn(23, C, device="cuda").to(torch.bfloat16)
    one_shot, _ = kda_short_conv(seq, w, torch.tensor([0, 23], dtype=torch.int32))
    idx = torch.tensor([slot], device="cuda", dtype=torch.int32)
    y1 = ks._convolve_prefill(None, layer, _extend_batch([9], [0], "cuda"), seq[:9], pool, idx)
    y2 = ks._convolve_prefill(None, layer, _extend_batch([11], [9], "cuda"), seq[9:20], pool, idx)
    # decode with a CUDA-graph pad row (slot -1 -> SGLang's spare last row)
    ys = []
    rows = torch.tensor([slot, -1], device="cuda")
    for t in range(20, 23):
        x = torch.stack([seq[t], torch.randn(C, device="cuda").to(torch.bfloat16)])
        ys.append(ks._conv_update(x, pool, w, None, activation="silu", conv_state_indices=rows)[0])
    assert torch.equal(torch.cat([y1, y2, torch.stack(ys)]), one_shot)
    assert _count(ctx, "kda_conv") == 5
    for path in sorted(tmp_path.glob("kda_conv-*.pt")):
        _recompute_accepts_and_rejects("kda_conv", torch.load(path, weights_only=False))


@pytest.mark.skipif(not _has_ext("rmsnorm_gated_forward"), reason="needs CUDA and rl_engine._C")
def test_strict_kda_norm_seam_is_the_trainers_operator(tmp_path):
    from rl_engine.backends.cuda.norm.rmsnorm import rmsnorm_gated_cuda

    ctx = _ctx("strict", {**IMPLS, "kda_norm": "cuda"}, capture=str(tmp_path), device="cuda")
    norm = _GatedNorm(hidden=128)
    norm.weight = norm.weight.cuda().to(torch.bfloat16)
    seam = ks.KDANormSeam(norm, ctx, "o_norm")
    x = torch.randn(1, 37, 8, 128, device="cuda").to(torch.bfloat16)
    g = torch.randn(37, 8, 128, device="cuda").to(torch.bfloat16)
    out = seam(x, g)
    ref = rmsnorm_gated_cuda(x.reshape(-1, 128).contiguous(), norm.weight, g.reshape(-1, 128),
                             eps=1e-6, activation="sigmoid")  # fmt: skip
    assert torch.equal(out, ref.reshape(x.shape)) and norm.native_calls == 0
    _recompute_accepts_and_rejects(
        "kda_norm", torch.load(next(tmp_path.glob("kda_norm-*.pt")), weights_only=False)
    )


@pytest.mark.skipif(
    not _has_ext("deterministic_logp_tile_stats", "stable_topk_per_row_out"),
    reason="needs CUDA and rl_engine._C",
)
def test_strict_top_logprobs_recompute_accepts_and_rejects(tmp_path):
    """Miles' score-centering request (top-128) and token-id logprobs on the CUDA path:
    the offline recompute reproduces both and rejects a one-ulp value or a swapped id."""
    cs._NATIVE["sampler_forward"] = _native_sampler
    ctx = _ctx("strict", capture=str(tmp_path), device="cuda")
    cs.activate(ctx)
    rows, vocab = 6, 163840
    out = _logits(rows=rows, vocab=vocab)
    out.next_token_logits = (out.next_token_logits.cuda() * 2).round()  # many ties
    temps = torch.full((rows, 1), 0.8, device="cuda")
    wanted = [[0, 5, 9], None, [], [163839], None, [1]]
    cs._sampler_forward(None, out, _sampling(temps), True, [128] * rows, wanted, None)
    rec = torch.load(next(tmp_path.glob("logp-*.pt")), weights_only=False)
    assert rec["kind"] == "sample_top-w0"
    probe = _probe()
    row = probe.RECOMPUTE["logp"](rec)
    assert probe._mismatches(row) == 0 and row["elements"] == rows + 2 * 128 * rows + 5, row
    bumped = [t.clone() for t in rec["top_vals"]]
    bumped[3] = _bump_one_ulp(bumped[3])
    assert probe.RECOMPUTE["logp"]({**rec, "top_vals": bumped})["top_vals_mismatch"] > 0
    swapped = [t.clone() for t in rec["top_ids"]]
    swapped[1][[0, 1]] = swapped[1][[1, 0]]
    assert probe.RECOMPUTE["logp"]({**rec, "top_ids": swapped})["top_ids_mismatch"] > 0
    tid = [t.clone() for t in rec["token_ids_vals"]]
    tid[0] = _bump_one_ulp(tid[0])
    assert probe.RECOMPUTE["logp"]({**rec, "token_ids_vals": tid})["token_ids_mismatch"] > 0


def _fake_conv_decode(x, weight, state, rows, check_slots=True):
    """Stand-in for #983's decode with the same in-place contract: shift in x, y = sum."""
    y = (state[rows] * weight[:, :-1]).sum(-1) + x * weight[:, -1]
    state[rows] = torch.cat([state[rows, :, 1:], x[:, :, None]], dim=-1)
    return y


def test_conv_decode_pad_rows_never_touch_a_live_slot(monkeypatch):
    """SGLang hands out slots 1..size and reserves row 0 as the pads' dummy write target;
    a CUDA-graph pad row carries slot -1, which under Python indexing is row ``size``, a
    live slot."""
    from rl_engine.ops.linear_attn import k31_short_conv

    monkeypatch.setattr(k31_short_conv, "kda_short_conv_decode_", _fake_conv_decode)
    size, C, W = 4, 3, 2
    storage = torch.randn(size + 1, W, C)  # SGLang's [slots, K - 1, C] pool
    weight = torch.randn(C, W + 1)
    x = torch.randn(3, C)
    live = torch.tensor([2, size])  # the last slot is live
    ref_pool = storage.clone()
    y_ref, _, _ = ks.conv_decode(x[:2], weight, ref_pool.transpose(1, 2), live)
    padded_pool = storage.clone()
    y, before, _ = ks.conv_decode(
        x, weight, padded_pool.transpose(1, 2), torch.tensor([2, size, -1], dtype=torch.int32)
    )
    assert before is None  # only a capture keeps the state before the step
    assert torch.equal(padded_pool[1:], ref_pool[1:])  # live slots updated once
    assert torch.equal(y[:2], y_ref)
    assert not torch.equal(padded_pool[size], storage[size])
    # the pad row read and wrote row 0, SGLang's dummy target, and nothing else
    pad_state = storage[0].transpose(0, 1).clone()[None]
    y_pad = _fake_conv_decode(x[2:], weight, pad_state, torch.tensor([0]))
    assert torch.equal(y[2:], y_pad)
    assert torch.equal(padded_pool[0], pad_state[0].transpose(0, 1))


def test_conv_decode_keeps_the_state_before_for_a_capture(monkeypatch):
    from rl_engine.ops.linear_attn import k31_short_conv

    monkeypatch.setattr(k31_short_conv, "kda_short_conv_decode_", _fake_conv_decode)
    storage = torch.randn(4, 2, 3)
    pool = storage.clone()
    slots = torch.tensor([3, 1])
    _, before, after = ks.conv_decode(torch.randn(2, 3), torch.randn(3, 3),
                                      pool.transpose(1, 2), slots, keep_before=True)  # fmt: skip
    assert torch.equal(before, storage.transpose(1, 2)[slots])
    assert torch.equal(after, pool.transpose(1, 2)[slots])
    assert before.is_contiguous() and after.is_contiguous()


def test_pad_safe_maps_only_pad_rows_to_row_zero():
    slots = torch.tensor([5, -1, 0, 7, -1], dtype=torch.int32)
    out = ks.pad_safe(slots)
    assert out.tolist() == [5, 0, 0, 7, 0] and out.dtype == torch.int32


def test_rows_is_an_arange_slice():
    a = ks._rows(3, torch.device("cpu"))
    b = ks._rows(1000, torch.device("cpu"))
    assert a.tolist() == [0, 1, 2] and a.dtype == torch.int64
    assert torch.equal(b, torch.arange(1000))
