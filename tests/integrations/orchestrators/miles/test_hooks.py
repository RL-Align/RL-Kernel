# SPDX-License-Identifier: Apache-2.0
"""CPU tests of hooks H1-H6 on stub Miles modules (pins bypassed here; test_pins covers them)."""

import types
from types import SimpleNamespace

import pytest
import torch

from rl_engine.integrations.orchestrators.miles import env as menv
from rl_engine.integrations.orchestrators.miles import hooks


@pytest.fixture(autouse=True)
def _no_pins(monkeypatch):
    monkeypatch.setattr(hooks.pins, "verify", lambda *a, **k: "stub")
    monkeypatch.setattr(hooks.pins, "verify_all", lambda *a, **k: {})
    monkeypatch.setitem(hooks.STATE, "model", None)
    monkeypatch.setitem(hooks.STATE, "exports", [])
    monkeypatch.setitem(hooks.STATE, "rollout_id", None)


def _mod(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    return m


def good_args(**over):
    a = dict(
        train_backend="torchtitan", titan_model_name="rlk_muse_glimmer", true_on_policy_mode=False,
        rollout_temperature=1.0, rollout_top_p=1.0, rollout_top_k=-1, entropy_coef=0.0,
        observe_training_entropy=False, use_kl_loss=False, kl_coef=0.0, use_rollout_logprobs=False,
        skip_actor_forward_only=False, get_mismatch_metrics=True, custom_tis_function_path=hooks.GATE_PATH,
        use_tis=False, multi_lora=False, lora_train_only=False, use_sampling_support_replay=False,
        log_probs_backend="torch", context_parallel_size=1, pipeline_model_parallel_size=1,
        num_steps_per_rollout=1, global_batch_size=64, rollout_batch_size=8, n_samples_per_prompt=8,
        update_weights_interval=1, tensor_model_parallel_size=1, rollout_num_gpus_per_engine=1,
        lora_rank=32, lora_alpha=64, lora_dropout=0.0, lora_type="lora", exclude_modules=None,
        target_modules=",".join(hooks.ALLOWED_TARGETS),
        loss_type="policy_loss", advantage_estimator="grpo", use_opsm=False, titan_fp8_recipe=None,
        recompute_logprobs_via_prefill=False, fully_async=False,
        actor_num_nodes=1, actor_num_gpus_per_node=1, micro_batch_size=1,
    )
    a.update(over)
    return SimpleNamespace(**a)


def test_h1_prepends_root_once():
    m = _mod("cfg", _MODEL_PACKAGE_ROOTS=("miles.x", "torchtitan.models"), load_hf_config=lambda p: p)
    hooks.patch_titan_config(m)
    hooks.patch_titan_config(m)
    assert m._MODEL_PACKAGE_ROOTS == (menv.TITAN_MODEL_ROOT, "miles.x", "torchtitan.models")


def test_h1_missing_symbol_raises():
    with pytest.raises(hooks.HookError, match="_MODEL_PACKAGE_ROOTS"):
        hooks.patch_titan_config(_mod("cfg"))


def test_h2b_tie_word_embeddings_exposed_and_tied_refused():
    class Cfg:
        model_type = "muse_glimmer"

        def __init__(self, tied):
            self.text_config = SimpleNamespace(tie_word_embeddings=tied)

    c = hooks.expose_tie_word_embeddings(Cfg(False))
    assert c.tie_word_embeddings is False
    with pytest.raises(hooks.HookError, match="True"):
        hooks.expose_tie_word_embeddings(Cfg(True))
    other = SimpleNamespace(model_type="qwen3")
    assert hooks.expose_tie_word_embeddings(other) is other


def test_h2_widens_only_our_name_and_keeps_native_checks():
    seen = []

    def native_lora(args):
        seen.append(args.titan_model_name)
        if args.titan_model_name != "qwen3":
            raise ValueError("qwen3 only")
        if args.lora_dropout != 0:
            raise ValueError("native dropout check")

    m = _mod("arguments", _validate_lora_args=native_lora, validate_torchtitan_args=lambda a: m._validate_lora_args(a))
    hooks.patch_titan_arguments(m)
    a = good_args()
    m.validate_torchtitan_args(a)
    assert seen == ["qwen3"] and a.titan_model_name == "rlk_muse_glimmer"
    with pytest.raises(ValueError, match="qwen3 only"):
        m._validate_lora_args(good_args(titan_model_name="muse_glimmer"))
    with pytest.raises(ValueError, match="native dropout"):
        m._validate_lora_args(good_args(lora_dropout=0.1))


@pytest.mark.parametrize(
    "targets,match",
    [
        ("gate_proj,up_proj", "attention output gate"),
        ("*.self_attn.gate_proj", "fully qualified"),
        ("self_attn.q_proj", "fully qualified"),
        ("lm_head", "fully qualified"),
        ("all-linear", "fully qualified"),
    ],
)
def test_lora_target_refusals(targets, match):
    with pytest.raises(hooks.HookError, match=match):
        hooks.check_strict_lora_args(good_args(target_modules=targets))


@pytest.mark.parametrize("over", [dict(lora_rank=16), dict(lora_rank=64), dict(lora_alpha=16), dict(lora_alpha=None)])
def test_lora_rank_32_alpha_64_only(over):
    with pytest.raises(hooks.HookError, match="plan D5"):
        hooks.check_strict_lora_args(good_args(**over))


@pytest.mark.parametrize(
    "over,match",
    [
        (dict(loss_type="sft_loss"), "loss-type policy_loss"),
        (dict(advantage_estimator="gspo"), "advantage-estimator grpo"),
        (dict(use_opsm=True), "use-opsm"),
        (dict(titan_fp8_recipe="rowwise"), "titan-fp8-recipe"),
        (dict(recompute_logprobs_via_prefill=True), "recompute-logprobs-via-prefill"),
        (dict(fully_async=True), "fully-async"),
        (dict(actor_num_gpus_per_node=3), "splits evenly over DP 3"),
        (dict(actor_num_gpus_per_node=4, micro_batch_size=32), "splits evenly over DP 4 x micro batch 32"),
    ],
)
def test_strict_arg_guards_review_round(over, match):
    with pytest.raises(hooks.HookError, match=match):
        hooks.check_strict_args(good_args(**over))


@pytest.mark.parametrize(
    "over,match",
    [
        (dict(rollout_temperature=0.7), "temperature"),
        (dict(entropy_coef=0.01), "entropy"),
        (dict(use_rollout_logprobs=True), "use-rollout-logprobs"),
        (dict(skip_actor_forward_only=True), "scoring pass"),
        (dict(custom_tis_function_path="x.y"), "custom-tis"),
        (dict(global_batch_size=128), "one optimizer update"),
        (dict(num_steps_per_rollout=2), "num-steps-per-rollout"),
        (dict(true_on_policy_mode=True), "true-on-policy"),
        (dict(titan_model_name="muse_glimmer"), "titan-model-name"),
        (dict(log_probs_backend="fused"), "log-probs-backend"),
    ],
)
def test_strict_arg_guards(over, match):
    with pytest.raises(hooks.HookError, match=match):
        hooks.check_strict_args(good_args(**over))


@pytest.mark.parametrize("dp", [1, 2, 4, 8])
def test_strict_args_accept_dp_n_with_one_update(dp):
    """Item 23 8x layout: FSDP2 DP-N with global batch = rollout batch (64 = 8 x 8) passes the guard."""
    hooks.check_strict_args(good_args(actor_num_gpus_per_node=dp))


@pytest.mark.parametrize("key", ["tensor_model_parallel_size", "rollout_num_gpus_per_engine"])
def test_tp_gt_1_raises_item23(key):
    with pytest.raises(RuntimeError, match=r"TP>1 not yet qualified \(milestone TP-F\)"):
        hooks.check_strict_args(good_args(**{key: 2}))


def test_missing_arg_is_api_drift():
    a = good_args()
    del a.use_tis
    with pytest.raises(hooks.HookError, match="API drift"):
        hooks.check_strict_args(a)


def test_h3_forwards_muse_env(monkeypatch):
    monkeypatch.setenv("RL_KERNEL_MUSE_GEN2", "1")
    monkeypatch.setenv("SGLANG_EXTERNAL_MODEL_PACKAGE", menv.SGLANG_PACKAGE)
    monkeypatch.setenv("CUBLASLT_WORKSPACE_SIZE", "1")
    m = _mod("common", train_env_vars=lambda *a, **k: {"PYTHONUNBUFFERED": "1"})
    hooks.patch_train_env_vars(m)
    hooks.patch_train_env_vars(m)
    out = m.train_env_vars(None, {}, config=None)
    assert out["RL_KERNEL_MUSE_GEN2"] == "1" and out["SGLANG_EXTERNAL_MODEL_PACKAGE"] == menv.SGLANG_PACKAGE
    assert out["CUBLASLT_WORKSPACE_SIZE"] == "1" and out["PYTHONUNBUFFERED"] == "1"


def test_h4_bf16_and_digest_matches_l1(monkeypatch, tmp_path):
    from rl_engine.models.muse_glimmer import lora as l1_lora

    monkeypatch.setenv("RL_KERNEL_MUSE_READBACK_DIR", str(tmp_path))
    a = torch.randn(32, 64)
    tensors = {"base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": a}
    m = _mod("hw", hf_adapter_weights=lambda trainer, **kw: iter(tensors.items()))
    hooks.patch_hf_weight_iterator(m)
    hooks.publish_rollout_id(3)
    out = list(m.hf_adapter_weights(None, complete_across_pp=True))
    assert out[0][1].dtype == torch.bfloat16
    rec = hooks.last_export()
    want = l1_lora.adapter_sha256({"model.layers.0.self_attn.q_proj.lora_A.weight": a.to(torch.bfloat16)})
    assert rec["sha256"] == want and rec["rollout_id"] == 3 and rec["export_index"] == 0
    assert (tmp_path / "adapter-trainer-rank0.jsonl").exists()


def test_h4_bad_dtype_raises():
    m = _mod("hw", hf_adapter_weights=lambda trainer, **kw: iter([("x", torch.zeros(2, dtype=torch.int64))]))
    hooks.patch_hf_weight_iterator(m)
    with pytest.raises(hooks.HookError, match="dtype"):
        list(m.hf_adapter_weights(None))


class _Head(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, rows, targets):
        self.calls += 1
        return rows.float().sum(-1) + targets.float()


class _Model(torch.nn.Module):
    rlk_strict = True
    rlk_contract = "c1"

    def __init__(self):
        super().__init__()
        self.lm_head = _Head()


def _lp_module(chunks, tp=1):
    return _mod(
        "lp",
        _iter_response_chunks=lambda hidden, **kw: iter(chunks),
        get_parallel_state=lambda: SimpleNamespace(tp=SimpleNamespace(size=tp)),
        _torch_log_probs_and_entropy=lambda *a, **k: "native",
        _fused_log_probs_and_entropy=lambda *a, **k: "native",
    )


def _score_kw(**over):
    kw = dict(args=SimpleNamespace(true_on_policy_mode=False, rollout_temperature=1.0, loss_type="policy_loss"),
              unconcat_tokens=None, total_lengths=None, response_lengths=None, with_entropy=False,
              entropy_requires_grad=False, max_seq_lens=None, rollout_sampling_mask=None)
    kw.update(over)
    return kw


def test_h5_one_head_call_per_microbatch_split_per_sample():
    model = _Model()
    hooks.bind_strict_head(model)
    c1 = (torch.ones(2, 4, dtype=torch.bfloat16), torch.tensor([1, 2]), ())
    c2 = (torch.ones(3, 4, dtype=torch.bfloat16), torch.tensor([3, 4, 5]), ())
    m = _lp_module([c1, c2])
    hooks.patch_logit_processors(m)
    res = m._torch_log_probs_and_entropy(torch.zeros(1, 5, 4, dtype=torch.bfloat16), **_score_kw())
    assert model.lm_head.calls == 1
    assert [t.tolist() for t in res["log_probs"]] == [[5.0, 6.0], [7.0, 8.0, 9.0]]
    with pytest.raises(hooks.HookError, match="fused"):
        m._fused_log_probs_and_entropy()


def test_h5_refusals():
    model = _Model()  # bind keeps a weakref only
    hooks.bind_strict_head(model)
    chunk = (torch.ones(1, 4, dtype=torch.bfloat16), torch.tensor([1]), ())
    m = _lp_module([chunk])
    hooks.patch_logit_processors(m)
    h = torch.zeros(1, 1, 4, dtype=torch.bfloat16)
    with pytest.raises(hooks.HookError, match="entropy"):
        m._torch_log_probs_and_entropy(h, **_score_kw(with_entropy=True))  # grad enabled: a loss term
    with torch.no_grad():  # Miles' forward-only pass asks for the logged entropy metric: omitted, logprobs strict
        assert set(m._torch_log_probs_and_entropy(h, **_score_kw(with_entropy=True, entropy_requires_grad=True))) == {"log_probs"}
    four_d = m._torch_log_probs_and_entropy(h.unsqueeze(0), **_score_kw())  # Miles' loss wrapper adds a dim
    assert [t.tolist() for t in four_d["log_probs"]] == [t.tolist() for t in m._torch_log_probs_and_entropy(h, **_score_kw())["log_probs"]]
    with pytest.raises(hooks.HookError, match=r"\[1, T, H\]"):
        m._torch_log_probs_and_entropy(torch.zeros(2, 1, 4, dtype=torch.bfloat16), **_score_kw())
    with pytest.raises(hooks.HookError, match="BF16"):
        m._torch_log_probs_and_entropy(h.float(), **_score_kw())
    with pytest.raises(hooks.HookError, match="sampling mask"):
        m._torch_log_probs_and_entropy(h, **_score_kw(rollout_sampling_mask=[1]))
    m2 = _lp_module([chunk], tp=2)
    hooks.patch_logit_processors(m2)
    with pytest.raises(RuntimeError, match="TP-F"):
        m2._torch_log_probs_and_entropy(h, **_score_kw())


def test_h5_without_bound_model_raises():
    m = _lp_module([(torch.ones(1, 4, dtype=torch.bfloat16), torch.tensor([1]), ())])
    hooks.patch_logit_processors(m)
    with pytest.raises(hooks.HookError, match="bind_strict_head"):
        m._torch_log_probs_and_entropy(torch.zeros(1, 1, 4, dtype=torch.bfloat16), **_score_kw())


def test_h5_head_wrong_dtype_raises():
    class BadHead(torch.nn.Module):
        def forward(self, rows, targets):
            return rows.sum(-1)  # bf16

    model = _Model()
    model.lm_head = BadHead()
    hooks.bind_strict_head(model)
    with pytest.raises(hooks.HookError, match="float32"):
        hooks.strict_rows_logprob(torch.ones(2, 4, dtype=torch.bfloat16), torch.tensor([0, 1]))


def test_bind_strict_head_requires_marker():
    m = torch.nn.Module()
    with pytest.raises(hooks.HookError, match="rlk_strict"):
        hooks.bind_strict_head(m)


def test_contract_may_be_unset_at_bind_but_not_at_scoring(monkeypatch):
    monkeypatch.setitem(hooks.STATE, "model", None)
    monkeypatch.setitem(hooks.STATE, "contract", None)
    m = _Model()
    m.rlk_contract = None  # track T: kernels (and the contract id) are built at the first forward
    hooks.bind_strict_head(m)
    with pytest.raises(hooks.HookError, match="rlk_contract is still unset"):
        hooks.strict_rows_logprob(torch.ones(2, 3), torch.zeros(2))
    m.rlk_contract = "c1"
    hooks.strict_rows_logprob(torch.ones(2, 3), torch.zeros(2))
    m.rlk_contract = "c2"
    with pytest.raises(hooks.HookError, match="contract changed"):
        hooks.strict_rows_logprob(torch.ones(2, 3), torch.zeros(2))


def test_h5_padded_rows_refused():
    class PaddedRows:
        def score(self):
            return "native"

        def forward_log_probs(self):
            return "native"

    m = _mod("rl", PaddedRows=PaddedRows)
    hooks.patch_response_layout(m)
    with pytest.raises(hooks.HookError, match="PaddedRows"):
        PaddedRows().score()


def test_h6_train_publishes_rollout_id_and_init_checks_tp():
    class Base:
        def init(self, args, role, **kw):
            return "init"

        def train(self, rollout_id, data):
            return ("trained", rollout_id)

    class TorchtitanTrainRayActor(Base):
        pass

    class Model(torch.nn.Module):
        def __init__(self, ok):
            super().__init__()
            self.ok = ok

        def weight_guard_report(self, *, reset):
            return {"ok": self.ok, "reset": reset}

    m = _mod("actor", TorchtitanTrainRayActor=TorchtitanTrainRayActor)
    hooks.patch_titan_actor(m)
    actor = TorchtitanTrainRayActor()
    actor.model_parts = [Model(True)]
    assert actor.train(5, None) == ("trained", 5) and hooks.STATE["rollout_id"] == 5
    # FIX_REVIEW m-1: an incomplete item-27 guard (a layer check skipped or never run) fails the step
    actor.model_parts = [Model(False)]
    with pytest.raises(hooks.HookError, match="item-27 weight guard incomplete"):
        actor.train(6, None)
    actor.model_parts = [torch.nn.Linear(2, 2)]
    with pytest.raises(hooks.HookError, match="weight_guard_report"):
        actor.train(7, None)
    ok = SimpleNamespace(backend=SimpleNamespace(titan_model_name="rlk_muse_glimmer", tensor_model_parallel_size=1))
    assert actor.init(ok, "actor") == "init"
    bad = SimpleNamespace(backend=SimpleNamespace(titan_model_name="rlk_muse_glimmer", tensor_model_parallel_size=2))
    with pytest.raises(RuntimeError, match="TP-F"):
        actor.init(bad, "actor")
