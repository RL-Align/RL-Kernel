# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU tests for VllmRolloutScorer, MegatronTrainingScorer, workers and vocab contract."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from rl_engine.validation.ablation._common import parse_score_dtype
from rl_engine.validation.ablation.engines import (
    MegatronTrainingScorer,
    VllmRolloutScorer,
)
from rl_engine.validation.ablation.engines.megatron_worker import (
    maybe_install_linear_ce_compat,
    maybe_isolate_flash_attn_cute,
    resolve_output_projection,
)
from rl_engine.validation.ablation.engines.vllm_worker import (
    build_causal_tokens_prompts,
    extract_prompt_logprobs_tensor,
    validate_vllm_request,
)
from rl_engine.validation.ablation.engines.worker_io import (
    extract_sequence_slices,
    save_worker_output,
)
from rl_engine.validation.ablation.fixed_input import (
    FixedInputManifest,
    FixedInputModel,
    FixedInputParallelLayout,
    FixedInputProbability,
    dump_fixed_input,
)
from rl_engine.validation.ablation.runner import (
    AblationRunnerError,
    build_side_environment,
    run_matrix,
)
from rl_engine.validation.ablation.scoring import ScorerExecutionError, ScoringContext
from rl_engine.validation.ablation.selection import (
    UNIT_IDS,
    AblationCase,
    GroupSelection,
)
from rl_engine.validation.cross_config.artifacts import ArtifactStore
from rl_engine.validation.cross_config.schema import (
    CanonicalScoringBatch,
    MaterializationStatus,
    ScoreSide,
    SemanticIdentitySpec,
)


def _identity() -> SemanticIdentitySpec:
    return SemanticIdentitySpec(
        checkpoint_id="qwen3-test",
        model_version="v0",
        tokenizer_policy="exact-ids",
        pre_update_state="step-0",
        token_ids=((10, 20, 30, 40), (50, 60, 0, 0)),
        selected_token_ids=((20, 30, 40, 41), (60, 61, 0, 0)),
        active_mask=((False, True, True, True), (False, True, False, False)),
        attention_mask=((True, True, True, True), (True, True, False, False)),
        position_ids=((0, 1, 2, 3), (0, 1, 0, 0)),
    )


def _batch(identity: SemanticIdentitySpec) -> CanonicalScoringBatch:
    return CanonicalScoringBatch(
        identity=identity,
        input_ids=torch.tensor(identity.token_ids, dtype=torch.long),
        selected_token_ids=torch.tensor(identity.selected_token_ids, dtype=torch.long),
        active_mask=torch.tensor(identity.active_mask, dtype=torch.bool),
        attention_mask=torch.tensor(identity.attention_mask, dtype=torch.bool),
        position_ids=torch.tensor(identity.position_ids, dtype=torch.long),
    )


def _manifest(
    *,
    tp: int = 1,
    cp: int = 1,
    temperature: float = 1.0,
    real_vocab_size: int | None = 151936,
    padded_vocab_size: int | None = 152064,
    checkpoint_path: str = "/tmp/fake-ckpt",
) -> FixedInputManifest:
    return FixedInputManifest(
        identity=_identity(),
        experiment_id="exp-engine-scorers",
        model=FixedInputModel(
            model_id="qwen3-test",
            checkpoint_digest="a" * 64,
            checkpoint_path=checkpoint_path,
            real_vocab_size=real_vocab_size,
            padded_vocab_size=padded_vocab_size,
        ),
        probability=FixedInputProbability(temperature=temperature, score_dtype="float32"),
        parallel=FixedInputParallelLayout(tp=tp, cp=cp),
        scenario_id="cpu-unit",
    )


def test_build_side_environment_enforces_strict_rollout_vocab_contract(tmp_path):
    selection = GroupSelection.from_units({unit: "rl_kernel" for unit in UNIT_IDS})

    for bad_padded in (None, 151936, 151937):
        manifest = _manifest(real_vocab_size=151936, padded_vocab_size=bad_padded)
        with pytest.raises(AblationRunnerError, match="vocab_contract"):
            build_side_environment(
                manifest, selection, side=ScoreSide.ROLLOUT, readback_dir=tmp_path / "rb_r"
            )

    valid_manifest = _manifest(real_vocab_size=151936, padded_vocab_size=152064)
    rollout_env = build_side_environment(
        valid_manifest, selection, side=ScoreSide.ROLLOUT, readback_dir=tmp_path / "rb_v"
    )
    training_env = build_side_environment(
        valid_manifest, selection, side=ScoreSide.TRAINING, readback_dir=tmp_path / "rb_t"
    )
    assert rollout_env["RL_KERNEL_VLLM_REAL_VOCAB_SIZE"] == "151936"
    assert rollout_env["RL_KERNEL_VLLM_PADDED_VOCAB_SIZE"] == "152064"
    assert rollout_env["RL_KERNEL_STRICT_CANONICAL_VOCAB_SIZE"] == "152064"
    assert training_env["RL_KERNEL_STRICT_CANONICAL_VOCAB_SIZE"] == "152064"


def test_engine_scorers_command_and_env_construction(tmp_path):
    manifest = _manifest(tp=2, cp=2, real_vocab_size=151936, padded_vocab_size=152064)
    relaxed_sel = GroupSelection.from_units(
        {"attention": "native", "ffn": "rl_kernel", "logp": "rl_kernel"}
    )
    native_sel = GroupSelection.from_units({unit: "native" for unit in UNIT_IDS})
    case = AblationCase(case_id="strict-no-attention", selection=relaxed_sel, category="custom")

    vllm_scorer = VllmRolloutScorer(
        python_executable="/opt/py",
        gpu_memory_utilization=0.5,
        max_model_len=512,
        enforce_eager=False,
    )
    megatron_scorer = MegatronTrainingScorer(
        python_executable="/opt/py",
        make_vocab_size_divisible_by=128,
        seed=7,
    )

    rollout_ctx = ScoringContext(
        manifest=manifest,
        case=case,
        attempt_dir=tmp_path / "attempt",
        readback_dir=tmp_path / "rb_r",
        runtime_env=build_side_environment(
            manifest, relaxed_sel, side=ScoreSide.ROLLOUT, readback_dir=tmp_path / "rb_r"
        ),
    )
    training_ctx = ScoringContext(
        manifest=manifest,
        case=case,
        attempt_dir=tmp_path / "attempt",
        readback_dir=tmp_path / "rb_t",
        runtime_env=build_side_environment(
            manifest, relaxed_sel, side=ScoreSide.TRAINING, readback_dir=tmp_path / "rb_t"
        ),
    )

    vllm_env = vllm_scorer.build_worker_env(rollout_ctx, relaxed_sel)
    megatron_env = megatron_scorer.build_worker_env(training_ctx, relaxed_sel)
    assert vllm_env["VLLM_ENABLE_V1_MULTIPROCESSING"] == "0"
    assert vllm_env["RL_KERNEL_MODE"] == "strict"
    assert megatron_env["RL_KERNEL_MODE"] == "strict"

    native_ctx = ScoringContext(
        manifest=manifest,
        case=AblationCase(case_id="native", selection=native_sel, category="native-baseline"),
        attempt_dir=tmp_path / "attempt_n",
        readback_dir=tmp_path / "rb_n",
        runtime_env=build_side_environment(
            manifest, native_sel, side=ScoreSide.TRAINING, readback_dir=tmp_path / "rb_n"
        ),
    )
    assert megatron_scorer.build_worker_env(native_ctx, native_sel)["RL_KERNEL_MODE"] == "off"

    vllm_cmd = vllm_scorer.build_command(
        tmp_path / "req.json", tmp_path / "batch.pt", tmp_path / "out.pt", rollout_ctx
    )
    megatron_cmd = megatron_scorer.build_command(
        tmp_path / "req.json", tmp_path / "batch.pt", tmp_path / "out.pt", training_ctx
    )
    assert vllm_cmd[:3] == ["/opt/py", "-m", "rl_engine.validation.ablation.engines.vllm_worker"]
    assert "--no-enforce-eager" in vllm_cmd
    assert "--max-model-len" in vllm_cmd and "512" in vllm_cmd
    assert megatron_cmd[:5] == [
        "/opt/py",
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc_per_node=4",
    ]
    assert "rl_engine.validation.ablation.engines.megatron_worker" in megatron_cmd
    assert "--seed" in megatron_cmd and "7" in megatron_cmd

    with pytest.raises(ScorerExecutionError):
        VllmRolloutScorer(gpu_memory_utilization=1.5)
    with pytest.raises(ScorerExecutionError):
        MegatronTrainingScorer(make_vocab_size_divisible_by=0)


def test_vllm_causal_prompt_construction_and_logprob_extraction():
    batch = _batch(_identity())
    tensors = {
        "input_ids": batch.input_ids,
        "selected_token_ids": batch.selected_token_ids,
        "active_mask": batch.active_mask,
        "attention_mask": batch.attention_mask,
        "position_ids": batch.position_ids,
    }
    slices = extract_sequence_slices(tensors)
    assert [sl.valid_length for sl in slices] == [4, 2]

    prompts = build_causal_tokens_prompts(slices)
    assert prompts == [[10, 20, 30, 40, 41], [50, 60, 61]]

    fake_outputs = [
        SimpleNamespace(
            prompt_logprobs=[
                None,
                {20: SimpleNamespace(logprob=-1.25)},
                {30: SimpleNamespace(logprob=-2.50)},
                {40: SimpleNamespace(logprob=-0.75)},
                {41: SimpleNamespace(logprob=-3.00)},
            ]
        ),
        SimpleNamespace(
            prompt_logprobs=[
                None,
                {60: SimpleNamespace(logprob=-4.00)},
                {61: SimpleNamespace(logprob=-0.50)},
            ]
        ),
    ]
    extracted = extract_prompt_logprobs_tensor(
        fake_outputs,
        slices,
        shape=(2, 4),
        score_dtype=torch.float32,
        active_mask=batch.active_mask,
    )
    expected = torch.tensor(
        [[0.0, -2.50, -0.75, -3.00], [0.0, -0.50, 0.0, 0.0]],
        dtype=torch.float32,
    )
    assert extracted.dtype == torch.float32
    assert torch.allclose(extracted, expected)

    bad_outputs = [
        SimpleNamespace(prompt_logprobs=[None, {20: -1.0}, {999: -2.0}, {40: -0.5}, {41: -1.0}]),
        fake_outputs[1],
    ]
    with pytest.raises(RuntimeError, match="missing logprob for target token 30"):
        extract_prompt_logprobs_tensor(
            bad_outputs,
            slices,
            shape=(2, 4),
            score_dtype=torch.float32,
            active_mask=batch.active_mask,
        )


def test_vllm_worker_rejects_non_unit_temperature():
    assert validate_vllm_request(_manifest(temperature=1.0)) == "/tmp/fake-ckpt"
    with pytest.raises(ValueError, match="temperature=1.0"):
        validate_vllm_request(_manifest(temperature=0.7))


def test_megatron_worker_compat_isolation_only_for_native(monkeypatch):
    monkeypatch.delitem(sys.modules, "flash_attn.cute", raising=False)
    monkeypatch.delitem(
        sys.modules, "megatron.core.transformer.linear_cross_entropy", raising=False
    )

    real_import = importlib.import_module

    def fake_import(name: str, package=None):
        if name == "flash_attn.cute":
            raise AttributeError("module 'cutlass.cute.core' has no attribute 'ThrMma'")
        if name == "megatron.core.transformer.linear_cross_entropy":
            raise ModuleNotFoundError(
                "No module named 'megatron.core.transformer.linear_cross_entropy'"
            )
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", fake_import)

    assert maybe_isolate_flash_attn_cute("rl_kernel") is False
    assert "flash_attn.cute" not in sys.modules

    assert maybe_isolate_flash_attn_cute("native") is True
    assert "flash_attn.cute" in sys.modules
    assert sys.modules["flash_attn.cute"].flash_attn_varlen_func is None

    assert maybe_install_linear_ce_compat() is True
    lce_mod = sys.modules["megatron.core.transformer.linear_cross_entropy"]
    assert hasattr(lce_mod, "LinearCrossEntropyModule")


_FAKE_VLLM_INIT = """\
from types import SimpleNamespace
from rl_engine.integrations.engines.rollout.vllm.adapter import VllmIntegration
from rl_engine.integrations.common.state import get_active_integration, set_active_integration
from rl_engine.runtime.plan import integration_plan_from_environment

class SamplingParams:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

class LLM:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        plan = integration_plan_from_environment()
        integ = get_active_integration("vllm")
        if integ is None:
            def _noop(*a, **kw):
                return None
            _noop.backend_id = "rlkernel.fake"
            _noop.provenance = {"runtime_platform": "cuda", "fallback": False}
            integ = VllmIntegration(
                plan,
                rl_kernel_operators={"attention": _noop, "ffn": _noop, "logp": _noop},
            )
            set_active_integration("vllm", integ)
        for mod in ("attention", "ffn", "logp"):
            integ.record_installed_hook(mod, f"fake.vllm.{mod}")
            is_rk = plan.implementation_for(mod, "rollout").value == "rl_kernel"
            def _fn():
                return None
            _fn.backend_id = f"rlkernel.{mod}.fake" if is_rk else f"vllm.production.{mod}"
            _fn.provenance = {"runtime_platform": "cuda", "fallback": False}
            if is_rk:
                integ.install_operator(mod, _fn)
            integ.execute(mod, _fn)

    def generate(self, prompts, sampling_params):
        outs = []
        for p in prompts:
            pl = [None]
            for tok in p.prompt_token_ids[1:]:
                pl.append({int(tok): SimpleNamespace(logprob=-0.25 * (int(tok) % 5 + 1))})
            outs.append(SimpleNamespace(prompt_logprobs=pl))
        return outs
"""

_FAKE_MEGATRON_WORKER = """\
import json
import os
import torch
from rl_engine.validation.ablation._common import parse_score_dtype
from rl_engine.validation.ablation.engines.worker_io import (
    build_base_worker_parser,
    load_worker_inputs,
    observe_worker_environment,
    save_worker_output,
)

p = build_base_worker_parser("fake")
p.add_argument("--dtype", default="bfloat16")
p.add_argument("--make-vocab-size-divisible-by", type=int, default=128)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()
inputs = load_worker_inputs(args.request, batch_path=args.batch, output_path=args.output)
dtype = parse_score_dtype(inputs.manifest.probability.score_dtype)
tok = inputs.batch.selected_token_ids.to(torch.float32)
logp = (-0.25 * (tok % 5 + 1)).to(dtype)
if inputs.selection.is_native():
    logp = logp + 0.05
logp.masked_fill_(~inputs.batch.active_mask.to(torch.bool), 0.0)
rb_dir = inputs.readback_dir
rb_dir.mkdir(parents=True, exist_ok=True)
unit_sel = inputs.selection.summary_unit_selection()
ops = {}
for u in ("attention", "ffn", "logp"):
    impl = unit_sel.implementation_for(u)
    ops[u] = {
        "module": u,
        "case_id": unit_sel.unit_case(u),
        "implementation": impl,
        "backend_id": f"rlkernel.{u}.fake" if impl == "rl_kernel" else f"megatron.production.{u}",
        "call_count": 1,
        "provenance": {"fallback": False, "runtime_platform": "cuda"},
    }
(rb_dir / f"megatron-training-{os.getpid()}.json").write_text(
    json.dumps({"framework": "megatron", "target": "training", "operators": ops, "fallbacks": []}),
    encoding="utf-8",
)
save_worker_output(
    inputs.output_path,
    selected_logprobs=logp,
    active_mask=inputs.batch.active_mask,
    metadata={
        "device": "cpu",
        "backend": "megatron-mock",
        "observed_selection": observe_worker_environment(),
    },
)
"""


def test_resolve_output_projection_handles_tied_and_untied_weights():
    embed_w = torch.ones((4, 2))
    lm_w = torch.full((4, 2), 2.0)
    lm_b = torch.zeros((4,))

    untied = SimpleNamespace(
        output_layer=SimpleNamespace(weight=lm_w, bias=lm_b),
        shared_embedding_or_output_weight=lambda: embed_w,
    )
    w_u, b_u = resolve_output_projection(untied)
    assert w_u is lm_w
    assert b_u is lm_b

    tied = SimpleNamespace(
        output_layer=SimpleNamespace(weight=None, bias=None),
        shared_embedding_or_output_weight=lambda: embed_w,
    )
    w_t, b_t = resolve_output_projection(tied)
    assert w_t is embed_w
    assert b_t is None


def test_worker_io_roundtrip_and_mock_engine_scorers_run_matrix(tmp_path):
    mod_dir = tmp_path / "fake_pkgs"
    (mod_dir / "vllm").mkdir(parents=True)
    (mod_dir / "vllm" / "inputs.py").write_text(
        "class TokensPrompt:\n"
        "    def __init__(self, prompt_token_ids):\n"
        "        self.prompt_token_ids = list(prompt_token_ids)\n",
        encoding="utf-8",
    )
    (mod_dir / "vllm" / "__init__.py").write_text(_FAKE_VLLM_INIT, encoding="utf-8")

    fake_train_dir = tmp_path / "fake_train"
    fake_train_dir.mkdir(parents=True)
    (fake_train_dir / "fake_megatron_worker.py").write_text(_FAKE_MEGATRON_WORKER, encoding="utf-8")

    class _MockMegatronScorer(MegatronTrainingScorer):
        @property
        def worker_module(self) -> str:
            return "fake_megatron_worker"

    manifest = _manifest(tp=1, cp=1, real_vocab_size=151936, padded_vocab_size=152064)
    batch = _batch(manifest.identity)
    store = ArtifactStore(tmp_path / "store")
    dump_fixed_input(store, manifest, batch)

    repo_root = str(Path(__file__).resolve().parents[3])
    rollout = VllmRolloutScorer(
        python_executable=sys.executable,
        require_strict_readback=False,
        extra_env={"PYTHONPATH": f"{mod_dir}:{repo_root}"},
    )
    training = _MockMegatronScorer(
        python_executable=sys.executable,
        extra_env={"PYTHONPATH": f"{fake_train_dir}:{repo_root}"},
    )
    cases = (
        AblationCase(
            case_id="native",
            selection=GroupSelection.from_units({u: "native" for u in UNIT_IDS}),
            category="native-baseline",
        ),
        AblationCase(
            case_id="strict-no-attention",
            selection=GroupSelection.from_units(
                {"attention": "native", "ffn": "rl_kernel", "logp": "rl_kernel"}
            ),
            category="leave-one-out",
        ),
    )

    results = run_matrix(
        store,
        manifest=manifest,
        batch=batch,
        rollout_scorer=rollout,
        training_scorer=training,
        cases=cases,
    )
    assert len(results) == 2
    assert results[0].alignment is not None and results[0].alignment.mismatch_count > 0
    assert results[1].alignment is not None and results[1].alignment.mismatch_count == 0
    actual_strict = json.loads((results[1].attempt_dir / "actual.json").read_text(encoding="utf-8"))
    assert actual_strict["rollout"]["materialized"]["worker_metadata"]["prompt_logp_route"] == (
        "vllm.prompt_logprobs"
    )
    assert actual_strict["unverified_strict"] is True
    assert actual_strict["training"]["status"] == MaterializationStatus.APPLIED.value

    assert parse_score_dtype("bf16") is torch.bfloat16
    out_file = tmp_path / "roundtrip.pt"
    save_worker_output(
        out_file,
        selected_logprobs=torch.zeros((2, 4)),
        active_mask=batch.active_mask,
        metadata={"ok": True},
    )
    loaded = torch.load(out_file, map_location="cpu", weights_only=True)
    assert loaded["metadata"]["ok"] is True
