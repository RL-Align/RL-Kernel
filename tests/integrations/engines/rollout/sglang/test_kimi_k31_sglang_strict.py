# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #924 item 40: strict Kimi-K3.1 SGLang binding, the parts that run without SGLang.

The SGLang server path is checked by ``scripts/kimi_k31_sglang_strict_check.py`` in the
Miles image; here: the env contract, the dispatch ledger and its verdict, the seam
capture, the fail-closed checks of the seams, and (CUDA + ``rl_engine._C``) that the
SiTU and KDA seams return exactly what the RL-Kernel operators return.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from types import SimpleNamespace

import pytest
import torch

from rl_engine.integrations.common import kimi_k31_strict_env as contract
from rl_engine.integrations.engines.rollout.sglang.kimi_k31_strict import rollout_env as renv
from rl_engine.integrations.engines.rollout.sglang.kimi_k31_strict.dispatch import (
    DispatchLedger,
    SeamCapture,
    ledger_verdict,
    register_buffers,
)
from rl_engine.integrations.engines.rollout.sglang.kimi_k31_strict.seams import (
    PENDING_SEAMS,
    SEAMS,
    SeamContext,
    SituSeam,
    StrictKDADispatcher,
    TopKSeam,
)

IMPLS = {"kda": "cuda", "situ_glu": "cuda", "router_top16": "cuda"}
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


# ------------------------------------------------------------------------ env contract
# The shared names and their parsing are item 39's (kimi_k31_strict_env); here only
# how the rollout reads them and the SGLang-side diagnostics.
def test_rollout_names_share_the_contract_prefix():
    for name in (renv.SGLANG_MODE, renv.SGLANG_CAPTURE_DIR, renv.SGLANG_CAPTURE_LIMIT):
        assert name.startswith(contract.PREFIX)
        assert name not in (contract.STRICT, contract.MODE, contract.ARITH, contract.READBACK_DIR)


def test_sglang_mode_follows_the_contract_mode():
    assert renv.sglang_mode({}) == "passthrough"
    assert renv.sglang_mode({contract.MODE: "audit"}) == "passthrough"
    assert renv.sglang_mode({contract.STRICT: "1"}) == "strict"
    assert (
        renv.sglang_mode({contract.STRICT: "1", renv.SGLANG_MODE: "noop_control"}) == "noop_control"
    )
    with pytest.raises(ValueError):  # the counterfeit needs the strict switch
        renv.sglang_mode({renv.SGLANG_MODE: "noop_control"})
    with pytest.raises(ValueError):
        renv.sglang_mode({contract.STRICT: "1", renv.SGLANG_MODE: "native"})
    with pytest.raises(ValueError):  # contract contradiction surfaces here too
        renv.sglang_mode({contract.STRICT: "1", contract.MODE: "audit"})


def test_bound_seams_follow_arith_and_overrides():
    assert renv.bound_seams(contract.backend_names({})) == {
        "kda": "cuda",
        "situ_glu": "cuda",
        "attn_res": "cuda",
        "dsa_topk": "cuda",
        "rmsnorm": "canonical",
        "logp": "cuda",
        "kda_conv": "cuda",
        "kda_norm": "cuda",
        "router_top16": "cuda",
    }
    names = contract.backend_names({contract.backend_env_var("kda"): "triton"})
    assert names["overrides"] == ["kda=triton"]
    assert renv.bound_seams(names)["kda"] == "triton"
    names = contract.backend_names({contract.backend_env_var("situ_glu"): "native"})
    assert "situ_glu" not in renv.bound_seams(names)


def test_capture_limit():
    assert renv.capture_limit({}) == renv.DEFAULT_CAPTURE_LIMIT
    assert renv.capture_limit({renv.SGLANG_CAPTURE_LIMIT: "3"}) == 3
    with pytest.raises(ValueError):
        renv.capture_limit({renv.SGLANG_CAPTURE_LIMIT: "-1"})


@pytest.mark.parametrize("mode", ["passthrough", "strict", "noop_control"])
def test_server_env_loads_package(mode):
    env = renv.server_env(mode, {"X": "1"})
    assert env["SGLANG_EXTERNAL_MODEL_PACKAGE"] == renv.SGLANG_PACKAGE
    assert env[renv.SGLANG_MODE] == mode
    assert env[contract.STRICT] == ("0" if mode == "passthrough" else "1")
    assert contract.mode(env) == ("off" if mode == "passthrough" else "strict")
    assert renv.sglang_mode(env) == mode
    assert env["X"] == "1"


def test_server_env_native_adds_nothing():
    assert renv.server_env("native", {"X": "1"}) == {"X": "1"}
    with pytest.raises(ValueError):
        renv.server_env("strict-ish", {})


def test_package_constant_names_this_package():
    assert importlib.util.find_spec(renv.SGLANG_PACKAGE) is not None
    # item 39's bootstrap sets SGLANG_EXTERNAL_MODEL_PACKAGE when this file exists
    assert os.path.exists(os.path.join(REPO, *renv.SGLANG_PACKAGE.split("."), "__init__.py"))


# ------------------------------------------------------------------------------ ledger
def _ledger(**per_forward):
    ledger = DispatchLedger(tuple(per_forward), torch.device("cpu"))
    for seam, per in per_forward.items():
        ledger.per_forward[seam] = per
        ledger.installed[seam] = per
        ledger.impl_ids[seam] = f"{seam}-v1"
    return ledger


def test_ledger_counts_and_snapshot():
    ledger = _ledger(kda=3, situ_glu=2)
    for _ in range(2):
        ledger.bump_forward()
        for _ in range(3):
            ledger.bump("kda", "strict")
        for _ in range(2):
            ledger.bump("situ_glu", "strict")
    snap = ledger.snapshot()
    assert snap["forwards"] == 2
    assert snap["seams"]["kda"] == {
        "impl_id": "kda-v1",
        "installed_modules": 3,
        "expected_per_forward": 3,
        "strict": 6,
        "native": 0,
    }
    assert ledger_verdict(snap, "strict") == {"ok": True, "problems": []}


def test_ledger_verdict_flags_bypass_native_and_idle_seams():
    ledger = _ledger(kda=3, situ_glu=2, router_top16=1)
    ledger.bump_forward()
    ledger.bump("kda", "strict")  # two of three layers took a fused path
    ledger.bump("situ_glu", "strict")
    ledger.bump("situ_glu", "native")
    problems = ledger_verdict(ledger.snapshot(), "strict")["problems"]
    assert any("kda: 1 strict calls < 3 x 1" in p for p in problems)
    assert any("situ_glu: 1 native calls" in p for p in problems)
    assert any("router_top16: never dispatched" in p for p in problems)


def test_ledger_tallies_a_forward_on_the_host_and_adds_it_once():
    ledger = _ledger(kda=3, situ_glu=2, logp=1)
    for step in range(2):
        ledger.begin_forward()
        ledger.bump_forward()
        for _ in range(3):
            ledger.bump("kda", "strict")
        ledger.bump("situ_glu", "strict")
        ledger.bump("situ_glu", "native")
        # nothing of this forward reaches the device counters before it closes
        open_snap = ledger.snapshot()
        assert open_snap["forwards"] == step
        assert open_snap["seams"]["kda"]["strict"] == 3 * step
        ledger.end_forward()
        ledger.bump("logp", "strict")  # the sampler, outside the forward: at once
    snap = ledger.snapshot()
    assert snap["forwards"] == 2
    assert snap["seams"]["kda"]["strict"] == 6
    assert (snap["seams"]["situ_glu"]["strict"], snap["seams"]["situ_glu"]["native"]) == (2, 2)
    assert snap["seams"]["logp"]["strict"] == 2
    assert len(ledger._increments) == 1  # the same tally reuses one device increment


def test_ledger_tally_matches_immediate_bumps_and_nests():
    tallied, direct = _ledger(kda=1, rmsnorm=2), _ledger(kda=1, rmsnorm=2)
    tallied.begin_forward()
    tallied.begin_forward()  # a nested forward folds into the outer tally
    for led in (tallied, direct):
        led.bump_forward()
        led.bump("kda", "strict")
        led.bump("rmsnorm", "native")
    tallied.end_forward()
    assert tallied.snapshot()["seams"]["kda"]["strict"] == 0  # still open
    tallied.end_forward()
    tallied.end_forward()  # an unmatched close is a no-op
    assert tallied.snapshot() == direct.snapshot()


def test_ledger_verdict_is_silent_outside_strict():
    ledger = _ledger(kda=1)
    ledger.bump_forward()
    ledger.bump("kda", "native")
    assert ledger_verdict(ledger.snapshot(), "noop_control")["ok"]


def _release_resume(module, restore: bool):
    """SGLang's weights release / resume without host copy (weight_updater.py)."""
    stash = [(n, b.detach().clone()) for n, b in module.named_buffers()]  # _export_static_state
    for _, b in module.named_buffers():
        b.data.zero_()  # the resumed region: fresh pages, nothing restored
    if restore:
        bufs = dict(module.named_buffers())  # _import_static_state
        for n, t in stash:
            bufs[n][...] = t


def _bumped(ledger, forwards, tally=False):
    for _ in range(forwards):
        if tally:
            ledger.begin_forward()
        ledger.bump_forward()
        for _ in range(3):
            ledger.bump("kda", "strict")
        if tally:
            ledger.end_forward()


@pytest.mark.parametrize("tally", [False, True])
def test_ledger_survives_weights_release_as_registered_buffers(tally):
    # row 54's fix (H100 S3N2 r3): the counters must be in SGLang's restore set
    ledger = _ledger(kda=3)
    model = torch.nn.Module()
    register_buffers(model, ledger)
    names = {n for n, _ in model.named_buffers()}
    assert names == {f"rlk_ledger_{k}" for k in ("counts", "slots", "one")}
    assert not model.state_dict()  # non-persistent: no checkpoint key
    assert all(getattr(b, "_skip_weight_check", False) for b in model.buffers())
    _bumped(ledger, 2, tally)
    assert ledger.snapshot()["forwards"] == 2
    _release_resume(model, restore=True)
    _bumped(ledger, 1, tally)
    snap = ledger.snapshot()
    assert (snap["forwards"], snap["seams"]["kda"]["strict"], snap["resets"]) == (3, 9, 0)
    assert ledger_verdict(snap, "strict")["ok"]


@pytest.mark.parametrize("tally", [False, True])
def test_ledger_follows_a_buffer_data_swap(tally):
    # SGLang's post-load staging may reassign a buffer's ``.data``
    ledger = _ledger(kda=3)
    _bumped(ledger, 1, tally)
    for t in ledger.buffers().values():
        t.data = t.data.clone()
    _bumped(ledger, 1, tally)
    snap = ledger.snapshot()
    assert (snap["forwards"], snap["seams"]["kda"]["strict"], snap["resets"]) == (2, 6, 0)


@pytest.mark.parametrize("tally", [False, True])
def test_ledger_reports_lost_counters_not_bypass(tally):
    # r3's failure mode: counters outside SGLang's restore set come back zeroed
    ledger = _ledger(kda=3)
    model = torch.nn.Module()
    register_buffers(model, ledger)
    _bumped(ledger, 2, tally)
    ledger.snapshot()
    _release_resume(model, restore=False)
    _bumped(ledger, 1, tally)
    snap = ledger.snapshot()
    assert snap["resets"] == 1 and snap["forwards"] == 1
    problems = ledger_verdict(snap, "strict")["problems"]
    assert problems[0] == "ledger: counters lost 1 time(s)"


# ----------------------------------------------------------------------------- capture
def test_capture_limit_per_seam_and_kind(tmp_path):
    cap = SeamCapture(str(tmp_path), limit=2)
    for _ in range(3):
        if cap.wants("kda", "decode-w0"):
            cap.save("kda", "decode-w0", {"x": torch.arange(4), "mode": "strict"})
    assert cap.wants("kda", "prefill-w0")
    files = sorted(os.listdir(tmp_path))
    assert len(files) == 2 and all(f.startswith("kda-decode-w0-") for f in files)
    rec = torch.load(tmp_path / files[0])
    assert rec["seam"] == "kda" and rec["kind"] == "decode-w0" and rec["mode"] == "strict"
    assert torch.equal(rec["x"], torch.arange(4))


def test_capture_save_once(tmp_path):
    cap = SeamCapture(str(tmp_path), limit=1)
    a = cap.save_once("gate-L1-w0", torch.ones(2))
    b = cap.save_once("gate-L1-w0", torch.zeros(2))
    assert a == b and torch.equal(torch.load(tmp_path / a), torch.ones(2))
    assert cap.save_once("gate-L1-w1", torch.zeros(2)) != a


def test_capture_disabled_without_directory():
    assert not SeamCapture(None, limit=8).wants("kda", "decode-w0")


# ------------------------------------------------------------------------------- seams
def _ctx(mode="strict", tmp=None, limit=0):
    ledger = DispatchLedger(SEAMS, torch.device("cpu"))
    return SeamContext(mode, IMPLS, ledger, SeamCapture(tmp, limit))


def test_seam_context_rejects_passthrough():
    with pytest.raises(ValueError):
        _ctx("passthrough")


def test_seam_context_kind_labels():
    ctx = _ctx()
    assert ctx.kind() == "unknown-w0"

    class Mode:
        def __init__(self, decode):
            self._decode = decode

        def is_decode(self):
            return self._decode

    ctx.forward_batch = SimpleNamespace(forward_mode=Mode(True))
    assert ctx.kind() == "decode-w0"
    ctx.forward_batch = SimpleNamespace(forward_mode=Mode(False), extend_prefix_lens_cpu=[0, 0])
    ctx.weight_version = 2
    assert ctx.kind() == "prefill-w2"
    ctx.forward_batch = SimpleNamespace(forward_mode=Mode(False), extend_prefix_lens_cpu=[0, 64])
    assert ctx.kind() == "extend_cached-w2"


class _FakeSitu(torch.nn.Module):
    beta, linear_beta = 4.0, 25.0

    def forward(self, x):
        return x[..., : x.shape[-1] // 2] * 0  # deliberately not SiTU


def test_noop_control_situ_seam_calls_native_but_claims_strict(tmp_path):
    ctx = _ctx("noop_control", str(tmp_path), limit=4)
    op = _FakeSitu()
    seam = SituSeam(op, ctx, "dense")
    x = torch.randn(3, 8)
    out = seam(x)
    assert torch.equal(out, torch.zeros(3, 4))
    snap = ctx.ledger.snapshot()["seams"]["situ_glu"]
    assert (snap["strict"], snap["native"]) == (1, 0)  # the counterfeit ledger
    rec = torch.load(tmp_path / os.listdir(tmp_path)[0])
    assert rec["mode"] == "noop_control" and rec["beta"] == 4.0 and rec["linear_beta"] == 25.0


def _topk(top_k=16, fmt=None, scoring="sigmoid"):
    cfg = SimpleNamespace(
        top_k=top_k,
        routed_scaling_factor=1.0,
        renormalize=True,
        scoring_func=scoring,
        num_expert_group=1,
        topk_group=1,
        output_format=fmt,
    )
    return SimpleNamespace(topk_config=cfg, forward=lambda *a, **k: None)


def _gate(experts=896, hidden=7168):
    return SimpleNamespace(
        weight=torch.empty(experts, hidden, dtype=torch.bfloat16),
        e_score_correction_bias=torch.zeros(experts),
        forward=lambda *a, **k: None,
    )


def test_topk_seam_accepts_k31_geometry():
    seam = TopKSeam(_topk(), _gate(), _ctx(), layer_id=1)
    assert seam.contract.num_experts == 896 and seam.contract.top_k == 16


@pytest.mark.parametrize(
    "topk, gate",
    [
        (_topk(top_k=18), _gate()),  # shared-expert fusion appends slots
        (_topk(scoring="softmax"), _gate()),
        (_topk(), _gate(experts=64)),  # reduced-expert fixtures
    ],
)
def test_topk_seam_fails_closed(topk, gate):
    with pytest.raises(ValueError):
        TopKSeam(topk, gate, _ctx(), layer_id=1)


def test_topk_seam_rejects_non_standard_output():
    with pytest.raises(RuntimeError, match="StandardTopKOutput"):
        TopKSeam(_topk(fmt=SimpleNamespace(name="BYPASSED")), _gate(), _ctx(), layer_id=1)


def _kda_args(T=3, H=2, K=4, V=4, slots=4):
    q = torch.randn(1, T, H, K)
    return dict(
        q=q,
        k=torch.randn(1, T, H, K),
        v=torch.randn(1, T, H, V),
        g=torch.randn(1, T, H * K),
        beta=torch.randn(1, T, H),
        ssm_states=torch.zeros(slots, H, V, K),
        cache_indices=torch.tensor([0], dtype=torch.int32),
        query_start_loc=torch.tensor([0, T], dtype=torch.int32),
        A_log=torch.zeros(H),
        dt_bias=torch.zeros(H * K),
        lower_bound=-5.0,
        beta_is_raw=True,
        extend_seq_lens_cpu=[T],
        extend_prefix_lens=torch.tensor([0]),
    )


@pytest.mark.parametrize(
    "override, message",
    [
        ({"return_intermediate_states": True}, "track snapshots"),
        ({"track_state": torch.zeros(1)}, "track snapshots"),
        ({"is_spec_decode": True}, "speculative"),
        ({"beta_is_raw": False}, "raw"),
        ({"extend_seq_lens_cpu": None}, "extend_seq_lens_cpu"),
    ],
)
def test_kda_extend_fails_closed(override, message):
    disp = StrictKDADispatcher(SimpleNamespace(), _ctx())
    args = _kda_args()
    args.update(override)
    with pytest.raises(RuntimeError, match=message):
        disp.extend(**args)


def test_kda_dispatcher_disables_packed_paths_and_verify():
    native = SimpleNamespace(other_attr=7, supports_packed_decode=True)
    disp = StrictKDADispatcher(native, _ctx())
    assert disp.supports_packed_decode is False
    assert disp.supports_track_state_snapshot is False
    assert disp.packed_decode() is None
    assert disp.effective_extend_kernel() is disp
    assert disp.other_attr == 7  # everything else delegates to SGLang's dispatcher
    with pytest.raises(RuntimeError, match="speculative"):
        disp.target_verify()


def test_pending_seams_are_disjoint_and_explained():
    assert not set(PENDING_SEAMS) & set(SEAMS)
    assert all(len(reason) > 20 for reason in PENDING_SEAMS.values())


# --------------------------------------------------------------- probe-script helpers
def _probe_module():
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    try:
        import kimi_k31_sglang_strict_check as probe
    finally:
        sys.path.pop(0)
    return probe


def test_probe_compare_lists_counts_bits_and_tokens():
    probe = _probe_module()
    a = [{"tokens": [1, 2, 3], "logprobs": [-1.0, -2.0, -3.0]}, [-0.5, -0.25]]
    b = [{"tokens": [1, 2, 4], "logprobs": [-1.0, -2.5, -9.0]}, [-0.5, -0.0 - 0.25]]
    out = probe.compare_lists(a, b)
    assert out["token_mismatch_rows"] == 1
    # up to and including the first diverging token: [-1, -2, -3] vs [-1, -2.5, -9]
    assert out["bit_mismatch"] == 2 and out["values"] == 5


def test_probe_window_drops_decode_steps_past_the_topk_window():
    probe = _probe_module()
    # window 4: prefill positions 0..3 (at most 5 keys); decode step s of a prompt of
    # length L sees L + s keys, so a 3-token prompt keeps steps 0..2 and a 6-token none
    run = {
        "prompt_lens": [3, 6],
        "prefill_solo": [[-1.0, -2.0], [-1.0, -2.0, -3.0, -4.0, -5.0]],
        "gen_solo": [
            {"tokens": [1, 2, 3, 4], "logprobs": [-1.0, -2.0, -3.0, -4.0]},
            {"tokens": [5, 6], "logprobs": [-1.0, -2.0]},
        ],
    }
    other = {
        "prompt_lens": [3, 6],
        "prefill_solo": [[-1.0, -2.0], [-1.0, -2.0, -3.0, -4.0, -9.0]],
        "gen_solo": [
            {"tokens": [1, 2, 3, 4], "logprobs": [-1.0, -2.0, -3.0, -9.0]},
            {"tokens": [5, 6], "logprobs": [-9.0, -2.0]},
        ],
    }
    windowed = probe.compare_runs(run, other, 4)
    assert windowed["prefill_solo"]["bit_mismatch"] == 0 and windowed["prefill_solo"]["values"] == 6
    assert windowed["gen_solo"]["bit_mismatch"] == 0 and windowed["gen_solo"]["values"] == 3
    full = probe.compare_runs(run, other)
    assert full["prefill_solo"]["bit_mismatch"] == 1 and full["gen_solo"]["bit_mismatch"] == 2


def test_probe_bitwise_eq_tells_signed_zero_apart():
    probe = _probe_module()
    assert probe._eq(torch.tensor([0.0]), torch.tensor([-0.0])) == 1
    assert probe._eq(torch.tensor([1, 2]), torch.tensor([1, 2])) == 0
    assert probe._eq(torch.zeros(2), torch.zeros(3)) == 3


def test_probe_kda_continuity():
    probe = _probe_module()
    a_log = torch.zeros(2)
    s0, s1, s2 = (torch.full((1, 2, 2), float(i)) for i in range(3))

    def rec(kind, slots, before, after, prefix=None):
        return {
            "A_log": a_log,
            "kind": kind,
            "slots": torch.tensor(slots),
            "prefix_lens": prefix,
            "state_before": torch.stack(before),
            "state_after": torch.stack(after),
        }

    ok = [
        ("0", rec("prefill-w0", [5], [s0], [s1], torch.tensor([0]))),
        ("1", rec("decode-w0", [5], [s1], [s2])),
    ]
    assert probe.kda_continuity(ok) == {"pairs_checked": 1, "pairs_mismatched": 0}
    broken = [ok[0], ("1", rec("decode-w0", [5], [s0], [s2]))]
    assert probe.kda_continuity(broken)["pairs_mismatched"] == 1
    # a new request on the slot starts a new chain
    fresh = [ok[0], ("1", rec("extend_cached-w0", [5], [s0], [s2], torch.tensor([0])))]
    assert probe.kda_continuity(fresh) == {"pairs_checked": 0, "pairs_mismatched": 0}
    # layers keyed by their ordinal in the forward, not by A_log (equal under dummy weights)
    l0, l1 = rec("prefill-w0", [5], [s0], [s1], torch.tensor([0])), rec(
        "prefill-w0", [5], [s0], [s2], torch.tensor([0]))  # fmt: skip
    d0, d1 = rec("decode-w0", [5], [s1], [s0]), rec("decode-w0", [5], [s2], [s0])
    for r, k in ((l0, 0), (l1, 1), (d0, 0), (d1, 1)):
        r["kda_layer"] = k
    layered = [("0", l0), ("1", l1), ("2", d0), ("3", d1)]
    assert probe.kda_continuity(layered) == {"pairs_checked": 2, "pairs_mismatched": 0}


def test_probe_fixture_keeps_k31_geometry():
    probe = _probe_module()
    cfg = probe.fixture_config(4)
    text = cfg["text_config"]
    assert text["num_hidden_layers"] == 4
    assert text["num_experts"] == 896 and text["num_experts_per_token"] == 16
    assert text["linear_attn_config"]["kda_layers"] == [1, 2, 3]
    assert text["dsa_config"]["dsa_layers"] == [4]
    assert "quantization_config" not in text
    assert cfg["language_model_only"] is True


# ------------------------------------------------------------------- CUDA: seam == op
@pytest.mark.skipif(not _has_ext("situ_glu_fwd"), reason="needs CUDA and rl_engine._C")
def test_strict_situ_seam_is_the_operator():
    from rl_engine.ops.activation.situ_glu import situ_glu

    ctx = SeamContext("strict", IMPLS, DispatchLedger(SEAMS, torch.device("cuda")),
                      SeamCapture(None, 0))  # fmt: skip
    seam = SituSeam(_FakeSitu(), ctx, "shared")
    x = torch.randn(37, 2 * 3072, device="cuda", dtype=torch.bfloat16)
    out = seam(x)
    ref = situ_glu(x, beta=4.0, linear_beta=25.0, impl="cuda")
    assert torch.equal(out.view(torch.int16), ref.view(torch.int16))
    assert ctx.ledger.snapshot()["seams"]["situ_glu"]["strict"] == 1


@pytest.mark.skipif(not _has_ext("kda_recurrent_fwd"), reason="needs CUDA and rl_engine._C")
def test_strict_kda_seam_decode_and_chunked_extend_equal_the_operator():
    """Prefill in two chunks + one decode step through the seam == one-shot kda_decode_."""
    from rl_engine.contracts.operators.kda import KDAContract
    from rl_engine.ops.linear_attn.kda import kda_decode_

    torch.manual_seed(0)
    H, K, V, T, slots = 4, 128, 128, 9, 6
    dev = "cuda"
    ctx = SeamContext("strict", IMPLS, DispatchLedger(SEAMS, torch.device(dev)),
                      SeamCapture(None, 0))  # fmt: skip
    disp = StrictKDADispatcher(SimpleNamespace(), ctx)
    q = torch.randn(1, T + 1, H, K, device=dev, dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn(1, T + 1, H, V, device=dev, dtype=torch.bfloat16)
    g = torch.randn(1, T + 1, H * K, device=dev, dtype=torch.bfloat16)
    beta = torch.randn(1, T + 1, H, device=dev, dtype=torch.bfloat16)
    A_log = torch.randn(1, 1, H, 1, device=dev)
    dt_bias = torch.randn(H * K, device=dev)
    pool = torch.randn(slots, H, V, K, device=dev)  # stale state: a first extend must ignore it
    slot = torch.tensor([3], device=dev, dtype=torch.int32)
    outs = []
    for lo, hi, prefix in ((0, 5, 0), (5, T, 5)):
        outs.append(disp.extend(
            q[:, lo:hi], k[:, lo:hi], v[:, lo:hi], g[:, lo:hi], beta[:, lo:hi],
            ssm_states=pool, cache_indices=slot, query_start_loc=None, A_log=A_log,
            dt_bias=dt_bias, lower_bound=-5.0, beta_is_raw=True, extend_seq_lens_cpu=[hi - lo],
            extend_prefix_lens=torch.tensor([prefix], device=dev),
        ))  # fmt: skip
    outs.append(disp.decode(
        q[:, T:], k[:, T:], v[:, T:], g[:, T:], beta[:, T:], A_log=A_log, dt_bias=dt_bias,
        ssm_states=pool, cache_indices=slot, query_start_loc=None, lower_bound=-5.0,
    ))  # fmt: skip
    served = torch.cat([o[0] for o in outs], 0)

    contract = KDAContract(num_heads=H, num_v_heads=H, head_k_dim=K, head_v_dim=V,
                           gate_mode="lower_bound_sigmoid", lower_bound=-5.0)  # fmt: skip
    ref_pool = torch.zeros(1, H, V, K, device=dev)
    ref = kda_decode_(
        q[0], k[0], v[0], g[0].reshape(T + 1, H, K), beta[0], A_log.reshape(-1), dt_bias,
        ref_pool, torch.zeros(1, dtype=torch.int64, device=dev), contract=contract,
        cu_seqlens=torch.tensor([0, T + 1]), out_dtype=torch.bfloat16,
    )  # fmt: skip
    assert torch.equal(served.view(torch.int16), ref.view(torch.int16))
    assert torch.equal(pool[3].view(torch.int32), ref_pool[0].view(torch.int32))
    assert ctx.ledger.snapshot()["seams"]["kda"]["strict"] == 3


# ------------------------------------------------------------- shared readback schema
def _snap(strict=4, native=0, seams=None):
    seam = {"impl_id": "x", "installed_modules": 1, "expected_per_forward": 1,
            "strict": strict, "native": native}  # fmt: skip
    names = seams or ("kda", "situ_glu", "router_top16", "attn_res", "rmsnorm", "dsa_topk",
                      "logp", "kda_conv", "kda_norm")  # fmt: skip
    return {"forwards": 4, "seams": {name: dict(seam) for name in names}}


def test_contract_record_matches_item39_schema():
    from rl_engine.integrations.engines.rollout.sglang.kimi_k31_strict.readback import (
        SCHEMA,
        contract_record,
    )

    rec = contract_record(_snap(), contract.backend_names({}), "strict", rank=1)
    assert SCHEMA == "rlkernel.k31.miles_binding_readback.v1"
    shared = "schema t side rank pid mode arith ops bound unbound overrides fallbacks audit"
    for key in shared.split() + ["complete", "fallback_free"]:
        assert key in rec
    assert (rec["side"], rec["rank"], rec["mode"], rec["arith"]) == (
        "rollout", 1, "strict", contract.DEFAULT_ARITH
    )  # fmt: skip
    # one profile lookup on both sides: kda_norm's id follows the contract version
    assert rec["ops"]["kda_norm"]["profile"] == contract.profile_id(
        "kda_norm", "cuda", contract.DEFAULT_ARITH
    )
    v2 = contract.backend_names({contract.ARITH: "v2"})
    assert contract_record(_snap(), v2, "strict", rank=1)["ops"]["kda_norm"]["profile"] == (
        "rmsnorm-gated-sigmoid-cuda-v1"
    )
    assert set(rec["ops"]) == set(contract.OP_GROUPS)
    kda = rec["ops"]["kda"]
    assert (kda["requested"], kda["actual"], kda["visits"]) == ("cuda", ["cuda"], 4)
    assert kda["profile"] == "kda-recurrent-cuda-v1"
    assert rec["ops"]["rmsnorm"]["actual"] == ["canonical"]
    assert rec["complete"] is True and rec["fallback_free"] is True
    assert not rec["fallbacks"]
    # a group whose seam never ran stays requested and unvisited: not complete
    rec = contract_record(_snap(seams=("kda", "situ_glu", "router_top16")),
                          contract.backend_names({}), "strict", rank=1)  # fmt: skip
    assert rec["ops"]["logp"]["visits"] == 0
    assert rec["complete"] is False and rec["fallback_free"] is False


def test_contract_record_flags_native_visits_and_overrides():
    from rl_engine.integrations.engines.rollout.sglang.kimi_k31_strict.readback import (
        contract_record,
    )

    rec = contract_record(_snap(native=2), contract.backend_names({}), "strict", rank=0)
    assert rec["ops"]["kda"]["actual"] == ["cuda", "native"]
    assert "kda: ran a non-requested backend" in rec["fallbacks"]
    names = contract.backend_names({contract.backend_env_var("kda"): "triton"})
    rec = contract_record(_snap(), names, "strict", rank=0)
    assert rec["overrides"] == ["kda=triton"] and rec["ops"]["kda"]["actual"] == ["triton"]
    # the counterfeit reports the shared strict mode; only sglang_mode tells
    rec = contract_record(_snap(), contract.backend_names({}), "noop_control", rank=0)
    assert (rec["mode"], rec["sglang_mode"]) == ("strict", "noop_control")


def test_probe_topk_consistency_flags_what_a_score_centering_client_would_misread():
    probe = _probe_module()
    k = probe.TOP_K
    ids = list(range(k))
    vals = [-float(i) for i in range(k)]
    good = {
        "gen_topk": [{"tokens": [999], "logprobs": [-0.5], "top_ids": [ids], "top_vals": [vals]}],
        "gen_topk_greedy": [{"tokens": [3], "logprobs": [-3.0], "top_ids": [ids],
                             "top_vals": [vals]}],
        "gen_tokenids": [{"token_ids": [probe.TOKEN_IDS],
                          "token_ids_vals": [[-1.0] * len(probe.TOKEN_IDS)]}],
    }  # fmt: skip
    res = probe.topk_consistency(good)
    assert res["ok"] and res["sampled_candidates"] == 1 and res["tokens"] == 2
    bad = json.loads(json.dumps(good))
    bad["gen_topk_greedy"][0]["logprobs"][0] = -3.0000002  # one ulp from the candidate value
    bad["gen_topk"][0]["top_vals"][0] = vals[::-1]
    res = probe.topk_consistency(bad)
    assert not res["ok"] and res["sampled_value_mismatch"] == 1 and res["not_sorted"] == 1
    # no candidate equals a generated token: nothing to check the values against
    none = json.loads(json.dumps(good))
    del none["gen_topk_greedy"]
    res = probe.topk_consistency(none)
    assert not res["ok"] and res["sampled_candidates"] == 0
