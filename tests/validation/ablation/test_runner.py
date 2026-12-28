# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU coverage for fixed-input ablation scoring, subprocess isolation and matrix runner."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from rl_engine.reference.logprob.logp import NativeLogpOp
from rl_engine.validation.ablation.engines import SubprocessEngineScorer
from rl_engine.validation.ablation.engines.worker_io import (
    WorkerInputs,
    extract_sequence_slices,
    load_worker_inputs,
    persist_integration_readback,
    validate_worker_batch_contract,
)
from rl_engine.validation.ablation.fixed_input import (
    FixedInputManifest,
    FixedInputModel,
    FixedInputParallelLayout,
    dump_fixed_input,
)
from rl_engine.validation.ablation.runner import (
    ABLATION_RUNNER_IMPLEMENTATION_FINGERPRINT,
    AblationRunnerError,
    CaseAttempt,
    MatrixManifest,
    build_side_environment,
    load_matrix_manifest,
    run_ablation_case,
    run_matrix,
)
from rl_engine.validation.ablation.scoring import (
    ReferenceScorerError,
    ReferenceTorchScorer,
    ScorerExecutionError,
    ScoringContext,
    SideScore,
)
from rl_engine.validation.ablation.selection import (
    GROUP_IDS,
    UNIT_IDS,
    AblationCase,
    GroupSelection,
    build_default_matrix,
)
from rl_engine.validation.cross_config.artifacts import ArtifactStore
from rl_engine.validation.cross_config.comparison import compare_score_artifacts
from rl_engine.validation.cross_config.schema import (
    CanonicalScoringBatch,
    RuntimeProvenance,
    ScoreArtifact,
    ScorerSpec,
    ScoreSide,
    SemanticIdentitySpec,
)


class TinyCausalLM:
    """Deterministic toy LM returning reproducible [batch, seq, vocab] logits."""

    def __init__(self, vocab_size: int = 17):
        self.vocab_size = vocab_size

    def __call__(self, input_ids, attention_mask=None, position_ids=None):
        batch, seq = input_ids.shape
        vocab = torch.arange(self.vocab_size, dtype=torch.float32).view(1, 1, -1)
        token_bias = ((input_ids.float() + 1.0) * 0.1).unsqueeze(-1)
        logits = torch.sin(token_bias + vocab * 0.25)
        if position_ids is not None:
            logits = logits + position_ids.float().unsqueeze(-1) * 0.01
        if attention_mask is not None:
            logits = logits * attention_mask.float().unsqueeze(-1)
        return SimpleNamespace(logits=logits)


def _identity(token_offset: int = 0) -> SemanticIdentitySpec:
    return SemanticIdentitySpec(
        checkpoint_id="tiny-ckpt",
        model_version="tiny-v0",
        tokenizer_policy="exact-ids",
        pre_update_state="step-0",
        token_ids=((1 + token_offset, 2, 3, 4), (5, 6, 7, 0)),
        selected_token_ids=((2, 3, 4, 8), (6, 7, 9, 0)),
        active_mask=((False, True, True, True), (False, True, True, False)),
        attention_mask=((True, True, True, True), (True, True, True, False)),
        position_ids=((0, 1, 2, 3), (0, 1, 2, 0)),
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
    experiment_id: str = "exp-runner",
    *,
    tp: int = 1,
    cp: int = 1,
    real_vocab_size: int | None = 17,
    padded_vocab_size: int | None = 128,
) -> FixedInputManifest:
    return FixedInputManifest(
        identity=_identity(),
        experiment_id=experiment_id,
        model=FixedInputModel(
            model_id="tiny",
            checkpoint_digest="b" * 64,
            real_vocab_size=real_vocab_size,
            padded_vocab_size=padded_vocab_size,
        ),
        parallel=FixedInputParallelLayout(tp=tp, cp=cp),
        scenario_id="cpu-unit",
    )


def _native_case(granularity: str = "group") -> AblationCase:
    if granularity == "group":
        selection = GroupSelection.from_groups(())
    else:
        selection = GroupSelection.from_units({unit: "native" for unit in UNIT_IDS})
    return AblationCase(case_id="native", selection=selection, category="native-baseline")


def _reference_pair():
    model = TinyCausalLM()
    return (
        ReferenceTorchScorer(side=ScoreSide.ROLLOUT, model=model, model_id="tiny"),
        ReferenceTorchScorer(side=ScoreSide.TRAINING, model=model, model_id="tiny"),
    )


def _dumped_store(tmp_path, manifest) -> ArtifactStore:
    store = ArtifactStore(tmp_path)
    dump_fixed_input(store, manifest, _batch(manifest.identity))
    return store


class DivergentTrainingScorer(ReferenceTorchScorer):
    """Test-only scorer injecting deterministic noise when any key is native."""

    perturbation: float = 1e-2

    def score(self, batch, selection, *, context=None):
        score = super().score(batch, selection, context=context)
        if any(value == "native" for value in selection.units.values()):
            noise = torch.arange(score.selected_logprobs.numel()).float() % 7.0 + 1.0
            noise = (noise / 8.0) * self.perturbation
            noise = noise.reshape(score.selected_logprobs.shape)
            perturbed = (score.selected_logprobs + noise).to(torch.float32)
            actual = dict(score.provenance.actual)
            actual["logp"] = actual["logp"] + "+deterministic-perturbation"
            provenance = dataclasses.replace(
                score.provenance,
                actual=actual,
                implementation_fingerprint="test.divergent.v1",
            )
            return SideScore(
                selected_logprobs=perturbed,
                active_mask=score.active_mask,
                scorer=score.scorer,
                provenance=provenance,
                metadata=score.metadata,
            )
        return score


_DUMMY_WORKER_CODE = """
import json, os, subprocess, sys, time
from pathlib import Path

def main():
    mode = os.environ.get("DUMMY_BEHAVIOR", "ok")
    if mode == "sleep_with_grandchild":
        pid_file = Path(os.environ["GRANDCHILD_PID_FILE"])
        proc = subprocess.Popen(
            [
                sys.executable,
                "-c",
                "import os, time; from pathlib import Path; "
                "Path(os.environ['GRANDCHILD_PID_FILE']).write_text(str(os.getpid())); "
                "time.sleep(30.0)",
            ],
            start_new_session=True,
        )
        while not pid_file.is_file():
            time.sleep(0.01)
        time.sleep(15.0)
        proc.wait()
        return

    if mode == "crash_with_grandchild":
        pid_file = Path(os.environ["GRANDCHILD_PID_FILE"])
        subprocess.Popen(
            [
                sys.executable,
                "-c",
                "import os, time; from pathlib import Path; "
                "Path(os.environ['GRANDCHILD_PID_FILE']).write_text(str(os.getpid())); "
                "time.sleep(30.0)",
            ],
            start_new_session=True,
        )
        while not pid_file.is_file():
            time.sleep(0.01)
        sys.exit(3)

    import torch
    from rl_engine.validation.ablation.engines.worker_io import (
        build_base_worker_parser,
        load_worker_inputs,
        observe_worker_environment,
        save_worker_output,
    )
    from rl_engine.validation.ablation.readback import (
        EXPECTED_PROMPT_LOGP_ROUTE,
        REQUIRED_GROUP_SUBPATHS,
    )

    parser = build_base_worker_parser("dummy")
    args = parser.parse_args()
    inputs = load_worker_inputs(args.request, batch_path=args.batch, output_path=args.output)
    side = inputs.side

    if mode == "fail":
        raise RuntimeError("boom from dummy worker")

    active = inputs.batch.active_mask
    base = torch.full_like(inputs.batch.input_ids, -0.5, dtype=torch.float32)
    logp = torch.where(active, base, 0.0)
    if side == "training" and os.environ.get("RL_KERNEL_GROUP_MODE") != "strict" and mode != "zero":
        logp = torch.where(active, logp + 0.02, 0.0)

    observed = observe_worker_environment()
    if mode == "mismatch_selection":
        observed = {
            "selection": {
                **observed["selection"],
                "units": {k: "native" for k in observed["selection"]["units"]},
            },
            "env_keys_present": observed["env_keys_present"],
        }

    metadata = {
        "device": "cpu",
        "observed_vllm_integration": os.environ.get("RL_KERNEL_VLLM_INTEGRATION", ""),
        "observed_groups": os.environ.get("RL_KERNEL_GROUPS", ""),
        "observed_group_mode": os.environ.get("RL_KERNEL_GROUP_MODE", ""),
        "observed_rl_kernel_mode": os.environ.get("RL_KERNEL_MODE", ""),
        "observed_vocab": os.environ.get("RL_KERNEL_STRICT_CANONICAL_VOCAB_SIZE", ""),
        "observed_stale_backend": os.environ.get("VLLM_ATTENTION_BACKEND", ""),
        "observed_stale_v1": os.environ.get("VLLM_USE_V1", ""),
        "observed_selection": observed,
    }
    if mode == "omit_observed_selection":
        metadata.pop("observed_selection")

    summary_units = inputs.selection.summary_unit_selection()
    if side == "rollout" and summary_units.implementation_for("logp") == "rl_kernel":
        metadata["prompt_logp_evidence"] = {
            "prompt_logp_route": EXPECTED_PROMPT_LOGP_ROUTE,
            "prompt_tokens_scored": int(active.bool().sum().item()),
            "prompt_logp_calls": 1,
            "prompt_logp_fallback": False,
        }

    save_worker_output(
        inputs.output_path,
        selected_logprobs=logp,
        active_mask=active,
        metadata=metadata,
    )

    if mode == "no_readback":
        return

    readback_dir = inputs.readback_dir
    readback_dir.mkdir(parents=True, exist_ok=True)
    fallback_flag = mode == "fallback"
    groups = {}
    for gid, impl in inputs.selection.units.items():
        if gid == "G5" and impl == "rl_kernel" and inputs.manifest.parallel.tp == 1:
            groups[gid] = {
                "actual_backend": "none",
                "call_count": 0,
                "fallback": False,
                "tp_world": 1,
                "cp_world": 1,
            }
        elif impl == "rl_kernel":
            subpaths = {
                sub: {
                    "actual_backend": (
                        "native.fallback" if fallback_flag else f"rlkernel.{gid.lower()}.{sub}"
                    ),
                    "call_count": 2,
                    "fallback": fallback_flag,
                }
                for sub in REQUIRED_GROUP_SUBPATHS.get(gid, ())
            }
            groups[gid] = {
                "actual_backend": "native.fallback" if fallback_flag else f"rlkernel.{gid.lower()}",
                "call_count": 2,
                "fallback": fallback_flag,
                "subpaths": subpaths,
            }
        else:
            groups[gid] = {
                "actual_backend": f"native.{gid.lower()}",
                "call_count": 2,
                "fallback": False,
            }
    payload = {
        "framework": "vllm" if side == "rollout" else "megatron",
        "target": side,
        "groups": groups,
    }
    (readback_dir / f"dummy-{side}-{os.getpid()}.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )

if __name__ == "__main__":
    main()
"""


class DummySubprocessScorer(SubprocessEngineScorer):
    def __init__(
        self,
        side: ScoreSide,
        *,
        worker_module_dir: Path,
        option_tag: str = "default",
        **kwargs,
    ):
        extra = dict(kwargs.pop("extra_env", ()))
        existing_pp = extra.get("PYTHONPATH") or os.environ.get("PYTHONPATH", "")
        extra["PYTHONPATH"] = (
            f"{worker_module_dir}{os.pathsep}{existing_pp}"
            if existing_pp
            else str(worker_module_dir)
        )
        self.option_tag = option_tag
        super().__init__(side, extra_env=extra, **kwargs)

    @property
    def backend_id(self) -> str:
        return f"dummy-{self.side.value}"

    @property
    def worker_module(self) -> str:
        return "dummy_ablation_worker"

    @property
    def implementation_fingerprint(self) -> str:
        return "test.dummy_subprocess_scorer.v1"

    def construction_options(self, context=None, selection=None) -> dict:
        del context, selection
        return {"option_tag": self.option_tag}

    def device_label(self, context) -> str:
        del context
        return "cpu"


def _write_dummy_worker(tmp_path: Path) -> Path:
    mod_dir = tmp_path / "dummy_mod"
    mod_dir.mkdir(parents=True, exist_ok=True)
    (mod_dir / "dummy_ablation_worker.py").write_text(_DUMMY_WORKER_CODE, encoding="utf-8")
    return mod_dir


def test_runner_implementation_fingerprint_is_pinned():
    assert ABLATION_RUNNER_IMPLEMENTATION_FINGERPRINT == "ablation.fixed_input_runner.v4"


def test_build_side_environment_contracts(tmp_path):
    manifest = _manifest(tp=2, real_vocab_size=151936, padded_vocab_size=152064)
    selection = GroupSelection.from_groups(GROUP_IDS)

    rollout_env = build_side_environment(
        manifest, selection, side=ScoreSide.ROLLOUT, readback_dir=tmp_path / "rb_r"
    )
    training_env = build_side_environment(
        manifest, selection, side=ScoreSide.TRAINING, readback_dir=tmp_path / "rb_t"
    )

    assert rollout_env["RL_KERNEL_READBACK_DIR"] == str(tmp_path / "rb_r")
    assert rollout_env["RL_KERNEL_STRICT_CANONICAL_TP"] == "2"
    assert rollout_env["RL_KERNEL_STRICT_CANONICAL_VOCAB_SIZE"] == "152064"
    assert rollout_env["RL_KERNEL_VLLM_INTEGRATION"] == "1"
    assert rollout_env["RL_KERNEL_VLLM_REAL_VOCAB_SIZE"] == "151936"
    assert rollout_env["RL_KERNEL_VLLM_PADDED_VOCAB_SIZE"] == "152064"
    assert rollout_env["RL_KERNEL_GROUPS"] == "G1,G2,G3,G4,G5"

    assert training_env["RL_KERNEL_READBACK_DIR"] == str(tmp_path / "rb_t")
    assert training_env["RL_KERNEL_STRICT_CANONICAL_VOCAB_SIZE"] == "152064"
    assert "RL_KERNEL_VLLM_INTEGRATION" not in training_env
    assert "RL_KERNEL_VLLM_REAL_VOCAB_SIZE" not in training_env

    # Missing or incompatible vocab_contract must fail closed for rollout rl_kernel logp/G4.
    for bad_manifest in (
        _manifest(tp=1, real_vocab_size=None, padded_vocab_size=None),
        _manifest(tp=1, real_vocab_size=151936, padded_vocab_size=151936),
        _manifest(tp=4, real_vocab_size=128, padded_vocab_size=130),
    ):
        with pytest.raises(AblationRunnerError, match="vocab_contract"):
            build_side_environment(
                bad_manifest,
                selection,
                side=ScoreSide.ROLLOUT,
                readback_dir=tmp_path / "rb_bad",
            )


def test_side_score_canonicalizes_inactive_slots_and_preserves_active_nan():
    spec = ScorerSpec(side=ScoreSide.ROLLOUT, backend_id="test", dtype="float32")
    prov = RuntimeProvenance(requested={}, normalized={}, materialized={}, actual={})
    raw = torch.tensor([[float("-0.0"), float("nan"), -1.0], [float("inf"), -2.0, -3.0]])
    mask = torch.tensor([[False, True, True], [False, True, False]])

    side_score = SideScore(selected_logprobs=raw, active_mask=mask, scorer=spec, provenance=prov)
    assert side_score.selected_logprobs[0, 0].item() == 0.0
    assert str(side_score.selected_logprobs[0, 0].item()) == "0.0"
    assert side_score.selected_logprobs[1, 0].item() == 0.0
    assert side_score.selected_logprobs[1, 2].item() == 0.0
    assert torch.isnan(side_score.selected_logprobs[0, 1])


def test_worker_io_preflight_and_persist_readback(tmp_path):
    manifest = _manifest()
    batch = _batch(manifest.identity)
    validate_worker_batch_contract(
        batch, require_contiguous_zero_positions=True, require_causal_shift=True
    )

    bad_active = _batch(manifest.identity)
    bad_active.active_mask[1, 3] = True
    with pytest.raises(ValueError, match="attention_mask is False"):
        validate_worker_batch_contract(bad_active)

    zero_active = _batch(manifest.identity)
    zero_active.active_mask.fill_(False)
    with pytest.raises(ValueError, match="at least one active token"):
        validate_worker_batch_contract(zero_active)

    # All-padding rows must fail closed in validation, matching the contract
    # extract_sequence_slices enforces on the same batch.
    padding_row = _batch(manifest.identity)
    padding_row.attention_mask[1] = False
    padding_row.active_mask[1] = False
    with pytest.raises(ValueError, match="zero valid tokens"):
        validate_worker_batch_contract(padding_row)
    with pytest.raises(ValueError, match="zero valid tokens"):
        extract_sequence_slices(padding_row)

    bad_pos = _batch(manifest.identity)
    bad_pos.position_ids[0, 2] = 99
    with pytest.raises(ValueError, match="position_ids"):
        validate_worker_batch_contract(bad_pos, require_contiguous_zero_positions=True)

    bad_shift = _batch(manifest.identity)
    bad_shift.selected_token_ids[0, 1] = 999
    with pytest.raises(ValueError, match="causal next-token shift"):
        validate_worker_batch_contract(bad_shift, require_causal_shift=True)

    # persist_integration_readback priority: persist_readback > flush_readback > _persist_readback
    calls = []

    class PublicPersist:
        def persist_readback(self):
            calls.append("persist_readback")

        def _persist_readback(self):
            calls.append("private")

    class FlushOnly:
        def flush_readback(self):
            calls.append("flush_readback")

    class PrivateOnly:
        def _persist_readback(self):
            calls.append("_persist_readback")

    assert persist_integration_readback(None) is False
    assert persist_integration_readback(PublicPersist()) is True
    assert persist_integration_readback(FlushOnly()) is True
    assert persist_integration_readback(PrivateOnly()) is True
    assert calls == ["persist_readback", "flush_readback", "_persist_readback"]

    # load_worker_inputs single-argument loading returns frozen WorkerInputs.
    req_path = tmp_path / "worker_request.json"
    batch_path = tmp_path / "worker_batch.pt"
    out_path = tmp_path / "worker_output.pt"
    rb_dir = tmp_path / "rb"
    torch.save(batch.to_tensor_dict(), batch_path)
    req_path.write_text(
        json.dumps(
            {
                "side": "rollout",
                "readback_dir": str(rb_dir),
                "batch_path": str(batch_path),
                "output_path": str(out_path),
                "manifest": manifest.to_dict(),
                "selection": GroupSelection.from_groups(GROUP_IDS).to_dict(),
            }
        ),
        encoding="utf-8",
    )
    loaded = load_worker_inputs(req_path)
    assert isinstance(loaded, WorkerInputs)
    assert loaded.output_path == out_path
    assert loaded.readback_dir == rb_dir
    assert torch.equal(loaded.batch.input_ids, batch.input_ids)


def test_reference_scorer_native_and_rl_kernel_paths():
    manifest = _manifest()
    batch = _batch(manifest.identity)
    model = TinyCausalLM()
    scorer = ReferenceTorchScorer(side=ScoreSide.ROLLOUT, model=model, model_id="tiny")

    native_selection = GroupSelection.from_units({unit: "native" for unit in UNIT_IDS})
    rl_selection = GroupSelection.from_units({unit: "rl_kernel" for unit in UNIT_IDS})
    group_strict = GroupSelection.from_groups(GROUP_IDS)

    native_score = scorer.score(batch, native_selection)
    rl_score = scorer.score(batch, rl_selection)
    group_score = scorer.score(batch, group_strict)

    assert native_score.provenance.actual["logp"] == "native/torch-log-softmax"
    assert native_score.provenance.actual["attention"] == "reference-model-forward"
    assert rl_score.provenance.actual["logp"].startswith("rl_kernel/reference:")
    assert group_score.provenance.actual["logp"].startswith("rl_kernel/reference:")
    assert group_score.provenance.requested == group_strict.to_dict()
    assert "observed_selection" in group_score.metadata
    assert torch.equal(native_score.selected_logprobs, rl_score.selected_logprobs)


def test_reference_scorer_requires_callable_model():
    with pytest.raises(ReferenceScorerError, match="callable"):
        ReferenceTorchScorer(side=ScoreSide.ROLLOUT, model=None)


def test_run_case_zero_row_for_reference_pair(tmp_path):
    manifest = _manifest()
    store = _dumped_store(tmp_path, manifest)
    rollout, training = _reference_pair()

    result = run_ablation_case(
        store,
        case=_native_case(),
        manifest=manifest,
        batch=_batch(manifest.identity),
        rollout_scorer=rollout,
        training_scorer=training,
    )

    assert result.resumed is False
    assert result.alignment is not None
    assert result.alignment.mismatch_count == 0
    assert result.alignment.active_token_count == 5
    assert result.summary["selection_match"] is True
    assert result.summary["unverified_strict"] is False
    assert "execution_fingerprint" in result.summary
    assert (result.attempt_dir / "COMPLETE").is_file()
    store.validate_completed_attempt(result.attempt_dir, expected_case_id="native")


def test_run_case_requires_sealed_input_and_rejects_drifted_manifest_or_mutated_batch(tmp_path):
    manifest = _manifest()
    empty_store = ArtifactStore(tmp_path / "empty")
    rollout, training = _reference_pair()

    with pytest.raises(AblationRunnerError, match="no sealed fixed input"):
        run_ablation_case(
            empty_store,
            case=_native_case(),
            manifest=manifest,
            batch=_batch(manifest.identity),
            rollout_scorer=rollout,
            training_scorer=training,
        )

    store = _dumped_store(tmp_path / "sealed", manifest)
    other = _batch(_identity(token_offset=1))
    with pytest.raises(AblationRunnerError, match="does not match the manifest identity"):
        run_ablation_case(
            store,
            case=_native_case(),
            manifest=manifest,
            batch=other,
            rollout_scorer=rollout,
            training_scorer=training,
        )

    # Drifted manifest under the same experiment_id (even before any case ran) must be refused.
    drifted_manifest = FixedInputManifest(
        identity=manifest.identity,
        experiment_id=manifest.experiment_id,
        model=FixedInputModel(model_id="tiny", checkpoint_digest="c" * 64),
        scenario_id="cpu-unit",
    )
    with pytest.raises(AblationRunnerError, match="different fixed input"):
        run_ablation_case(
            store,
            case=_native_case(),
            manifest=drifted_manifest,
            batch=_batch(manifest.identity),
            rollout_scorer=rollout,
            training_scorer=training,
        )

    # Mutating a batch tensor in place without touching identity must be refused.
    mutated_batch = _batch(manifest.identity)
    mutated_batch.input_ids[0, 0] = 999
    with pytest.raises(AblationRunnerError, match="differs from the sealed fixed input"):
        run_ablation_case(
            store,
            case=_native_case(),
            manifest=manifest,
            batch=mutated_batch,
            rollout_scorer=rollout,
            training_scorer=training,
        )


def test_run_case_refuses_mutated_selection_for_same_case_id(tmp_path):
    manifest = _manifest()
    store = _dumped_store(tmp_path, manifest)
    rollout, training = _reference_pair()
    batch = _batch(manifest.identity)

    run_ablation_case(
        store,
        case=_native_case(),
        manifest=manifest,
        batch=batch,
        rollout_scorer=rollout,
        training_scorer=training,
    )
    same_id_other_selection = AblationCase(
        case_id="native",
        selection=GroupSelection.from_groups(GROUP_IDS),
        category="custom",
    )
    with pytest.raises(AblationRunnerError, match="different"):
        run_ablation_case(
            store,
            case=same_id_other_selection,
            manifest=manifest,
            batch=batch,
            rollout_scorer=rollout,
            training_scorer=training,
        )


def test_run_case_resume_is_gated_by_execution_fingerprint_and_strict_readback(tmp_path):
    mod_dir = _write_dummy_worker(tmp_path)
    manifest = _manifest()
    store = _dumped_store(tmp_path / "store", manifest)
    batch = _batch(manifest.identity)
    strict_case = build_default_matrix()[1]

    # 1. Run with ReferenceTorchScorer first (synthetic=True).
    ref_rollout, ref_training = _reference_pair()
    r1 = run_ablation_case(
        store,
        case=strict_case,
        manifest=manifest,
        batch=batch,
        rollout_scorer=ref_rollout,
        training_scorer=ref_training,
    )
    assert r1.resumed is False
    assert r1.attempt_id == "attempt-0001"

    # 2. Switching to strict SubprocessEngineScorer must NOT resume the synthetic run.
    strict_rollout = DummySubprocessScorer(
        ScoreSide.ROLLOUT,
        worker_module_dir=mod_dir,
        python_executable=sys.executable,
        require_strict_readback=True,
    )
    strict_training = DummySubprocessScorer(
        ScoreSide.TRAINING,
        worker_module_dir=mod_dir,
        python_executable=sys.executable,
        require_strict_readback=True,
    )
    r2 = run_ablation_case(
        store,
        case=strict_case,
        manifest=manifest,
        batch=batch,
        rollout_scorer=strict_rollout,
        training_scorer=strict_training,
    )
    assert r2.resumed is False
    assert r2.attempt_id == "attempt-0002"

    # 3. Identical strict scorers DO resume attempt-0002 with unified summary keys.
    r2_resume = run_ablation_case(
        store,
        case=strict_case,
        manifest=manifest,
        batch=batch,
        rollout_scorer=strict_rollout,
        training_scorer=strict_training,
    )
    assert r2_resume.resumed is True
    assert r2_resume.attempt_id == "attempt-0002"
    assert set(r2_resume.summary.keys()) == set(r2.summary.keys())

    # 4. Changing construction_options must NOT resume attempt-0002.
    changed_rollout = DummySubprocessScorer(
        ScoreSide.ROLLOUT,
        worker_module_dir=mod_dir,
        python_executable=sys.executable,
        require_strict_readback=True,
        option_tag="v2",
    )
    r3 = run_ablation_case(
        store,
        case=strict_case,
        manifest=manifest,
        batch=batch,
        rollout_scorer=changed_rollout,
        training_scorer=strict_training,
    )
    assert r3.resumed is False
    assert r3.attempt_id == "attempt-0003"

    # 5. Unverified strict attempt (--allow-unverified-strict) must NOT be resumed by strict run.
    unverified_case = AblationCase(
        case_id="unverified-case",
        selection=GroupSelection.from_groups(GROUP_IDS),
        category="custom",
    )
    unstrict_rollout = DummySubprocessScorer(
        ScoreSide.ROLLOUT,
        worker_module_dir=mod_dir,
        python_executable=sys.executable,
        require_strict_readback=False,
        extra_env={"DUMMY_BEHAVIOR": "no_readback"},
    )
    u1 = run_ablation_case(
        store,
        case=unverified_case,
        manifest=manifest,
        batch=batch,
        rollout_scorer=unstrict_rollout,
        training_scorer=strict_training,
    )
    assert u1.summary["unverified_strict"] is True
    u2 = run_ablation_case(
        store,
        case=unverified_case,
        manifest=manifest,
        batch=batch,
        rollout_scorer=strict_rollout,
        training_scorer=strict_training,
    )
    assert u2.resumed is False
    assert u2.attempt_id == "attempt-0002"


def test_run_case_records_mismatch_for_divergent_pair_and_clears_under_strict(tmp_path):
    manifest = _manifest()
    store = _dumped_store(tmp_path, manifest)
    model = TinyCausalLM()
    rollout = ReferenceTorchScorer(side=ScoreSide.ROLLOUT, model=model, model_id="tiny")
    training = DivergentTrainingScorer(side=ScoreSide.TRAINING, model=model, model_id="tiny")

    result = run_ablation_case(
        store,
        case=_native_case(),
        manifest=manifest,
        batch=_batch(manifest.identity),
        rollout_scorer=rollout,
        training_scorer=training,
    )
    assert result.alignment is not None
    assert result.alignment.mismatch_count > 0

    strict_res = run_ablation_case(
        store,
        case=build_default_matrix()[1],
        manifest=manifest,
        batch=_batch(manifest.identity),
        rollout_scorer=rollout,
        training_scorer=training,
    )
    assert strict_res.alignment is not None
    assert strict_res.alignment.mismatch_count == 0


def test_run_matrix_writes_and_loads_matrix_manifest(tmp_path):
    manifest = _manifest()
    store = _dumped_store(tmp_path, manifest)
    rollout, training = _reference_pair()
    unit_cases = build_default_matrix(granularity="unit")

    results = run_matrix(
        store,
        manifest=manifest,
        batch=_batch(manifest.identity),
        rollout_scorer=rollout,
        training_scorer=training,
        cases=unit_cases,
    )

    assert [result.case.case_id for result in results] == [case.case_id for case in unit_cases]
    assert len(results) == 8

    loaded_matrix = load_matrix_manifest(store, manifest.experiment_id)
    assert isinstance(loaded_matrix, MatrixManifest)
    assert loaded_matrix.experiment_id == manifest.experiment_id
    assert loaded_matrix.granularity == "unit"
    assert loaded_matrix.include_g5 is False
    assert loaded_matrix.case_ids == tuple(case.case_id for case in unit_cases)


def test_run_matrix_rejects_duplicate_case_ids(tmp_path):
    manifest = _manifest()
    store = _dumped_store(tmp_path, manifest)
    rollout, training = _reference_pair()
    cases = (build_default_matrix()[0], build_default_matrix()[0])

    with pytest.raises(AblationRunnerError, match="duplicate"):
        run_matrix(
            store,
            manifest=manifest,
            batch=_batch(manifest.identity),
            rollout_scorer=rollout,
            training_scorer=training,
            cases=cases,
        )


def test_run_matrix_records_wall_clock_cost_and_seals_actual_json(tmp_path):
    manifest = _manifest()
    store = _dumped_store(tmp_path, manifest)
    rollout, training = _reference_pair()

    results = run_matrix(
        store,
        manifest=manifest,
        batch=_batch(manifest.identity),
        rollout_scorer=rollout,
        training_scorer=training,
        cases=(_native_case(),),
    )

    assert len(results) == 1
    result = results[0]
    actual_path = result.attempt_dir / "actual.json"
    actual = json.loads(actual_path.read_text(encoding="utf-8"))
    cost = actual["cost"]
    assert set(cost) == {"schema_version", "measurement", "rollout_ms", "training_ms"}
    assert cost["schema_version"] == "ablation.cost.v1"
    assert cost["measurement"] == "runner_wall_clock"
    for key in ("rollout_ms", "training_ms"):
        assert isinstance(cost[key], float)
        assert math.isfinite(cost[key])
        assert cost[key] >= 0.0
    assert "cost" not in actual["environment"]
    canonical_env = json.dumps(actual["environment"], sort_keys=True, separators=(",", ":"))
    assert (
        actual["environment_fingerprint"]
        == hashlib.sha256(canonical_env.encode("utf-8")).hexdigest()
    )
    store.validate_completed_attempt(result.attempt_dir, expected_case_id="native")


def test_resumed_attempt_keeps_original_sealed_cost_untouched(tmp_path):
    manifest = _manifest()
    store = _dumped_store(tmp_path, manifest)
    rollout, training = _reference_pair()
    case = _native_case()

    fresh = run_matrix(
        store,
        manifest=manifest,
        batch=_batch(manifest.identity),
        rollout_scorer=rollout,
        training_scorer=training,
        cases=(case,),
    )
    actual_path = fresh[0].attempt_dir / "actual.json"
    sealed_bytes = actual_path.read_bytes()
    sealed_cost = json.loads(sealed_bytes)["cost"]

    resumed = run_matrix(
        store,
        manifest=manifest,
        batch=_batch(manifest.identity),
        rollout_scorer=rollout,
        training_scorer=training,
        cases=(case,),
    )

    assert resumed[0].resumed is True
    assert resumed[0].attempt_dir == fresh[0].attempt_dir
    assert actual_path.read_bytes() == sealed_bytes
    assert json.loads(actual_path.read_text(encoding="utf-8"))["cost"] == sealed_cost
    store.validate_completed_attempt(resumed[0].attempt_dir, expected_case_id="native")


def test_write_results_without_cost_omits_cost_key(tmp_path):
    manifest = _manifest()
    store = _dumped_store(tmp_path, manifest)
    case = _native_case()
    batch = _batch(manifest.identity)
    rollout_scorer, training_scorer = _reference_pair()
    attempt = CaseAttempt.allocate(store, manifest, case)
    rollout_ctx = ScoringContext(
        manifest=manifest,
        case=case,
        attempt_dir=attempt.attempt_dir,
        readback_dir=attempt.rollout_readback_dir,
        runtime_env={},
    )
    training_ctx = ScoringContext(
        manifest=manifest,
        case=case,
        attempt_dir=attempt.attempt_dir,
        readback_dir=attempt.training_readback_dir,
        runtime_env={},
    )
    rollout_score = rollout_scorer.score(batch, case.selection, context=rollout_ctx)
    training_score = training_scorer.score(batch, case.selection, context=training_ctx)
    rollout_artifact = ScoreArtifact(
        case_id=case.case_id,
        attempt_id=attempt.attempt_id,
        side=ScoreSide.ROLLOUT,
        identity=batch.identity,
        scorer=rollout_score.scorer,
        selected_logprobs=rollout_score.selected_logprobs,
        active_mask=rollout_score.active_mask,
        provenance=rollout_score.provenance,
    )
    training_artifact = ScoreArtifact(
        case_id=case.case_id,
        attempt_id=attempt.attempt_id,
        side=ScoreSide.TRAINING,
        identity=batch.identity,
        scorer=training_score.scorer,
        selected_logprobs=training_score.selected_logprobs,
        active_mask=training_score.active_mask,
        provenance=training_score.provenance,
    )
    alignment = compare_score_artifacts(rollout_artifact, training_artifact)
    environment = {"selection_match": True}

    attempt.write_results(
        rollout_artifact=rollout_artifact,
        training_artifact=training_artifact,
        alignment=alignment,
        environment=environment,
        readback_evidence={},
        runtime_granularity="none",
        fallback_detected=False,
        unverified_strict=False,
        execution_fingerprint="test-execution-fingerprint",
    )

    actual = json.loads((attempt.attempt_dir / "actual.json").read_text(encoding="utf-8"))
    assert "cost" not in actual
    assert actual["environment"] == environment
    assert actual["rollout"] == rollout_artifact.provenance.to_dict()
    assert actual["training"] == training_artifact.provenance.to_dict()


def test_cost_does_not_change_environment_fingerprint(tmp_path, monkeypatch):
    manifest = _manifest()
    rollout, training = _reference_pair()

    baseline_ticks = [10.0, 10.25, 20.0, 21.5]
    monkeypatch.setattr(
        "rl_engine.validation.ablation.runner.time",
        SimpleNamespace(perf_counter=lambda: baseline_ticks.pop(0)),
    )
    store_dir = tmp_path / "store"
    baseline_store = _dumped_store(store_dir, manifest)
    baseline_results = run_matrix(
        baseline_store,
        manifest=manifest,
        batch=_batch(manifest.identity),
        rollout_scorer=rollout,
        training_scorer=training,
        cases=(_native_case(),),
    )
    baseline_actual = json.loads(
        (baseline_results[0].attempt_dir / "actual.json").read_text(encoding="utf-8")
    )

    faster_ticks = [1.0, 1.1, 2.0, 2.05]
    monkeypatch.setattr(
        "rl_engine.validation.ablation.runner.time",
        SimpleNamespace(perf_counter=lambda: faster_ticks.pop(0)),
    )
    shutil.rmtree(store_dir)
    faster_store = _dumped_store(store_dir, manifest)
    faster_results = run_matrix(
        faster_store,
        manifest=manifest,
        batch=_batch(manifest.identity),
        rollout_scorer=rollout,
        training_scorer=training,
        cases=(_native_case(),),
    )
    faster_actual = json.loads(
        (faster_results[0].attempt_dir / "actual.json").read_text(encoding="utf-8")
    )

    assert baseline_actual["cost"]["rollout_ms"] == pytest.approx(250.0)
    assert baseline_actual["cost"]["training_ms"] == pytest.approx(1500.0)
    assert faster_actual["cost"]["rollout_ms"] == pytest.approx(100.0)
    assert faster_actual["cost"]["training_ms"] == pytest.approx(50.0)
    assert baseline_actual["environment_fingerprint"] == faster_actual["environment_fingerprint"]
    assert "cost" not in baseline_actual["environment"]


def test_subprocess_scorer_env_whitelist_isolation_and_forbidden_extra_env(tmp_path, monkeypatch):
    mod_dir = _write_dummy_worker(tmp_path)
    manifest = _manifest()
    store = _dumped_store(tmp_path / "store", manifest)
    batch = _batch(manifest.identity)

    for forbidden_key in (
        "RL_KERNEL_GROUPS",
        "RL_KERNEL_GROUP_MODE",
        "VIME_RL_KERNEL_STRICT",
        "RL_KERNEL_READBACK_DIR",
    ):
        with pytest.raises(AblationRunnerError, match="extra_env"):
            DummySubprocessScorer(
                ScoreSide.ROLLOUT,
                worker_module_dir=mod_dir,
                extra_env={forbidden_key: "tamper"},
            )

    # Inject stale host env pollution; workers must never inherit it.
    monkeypatch.setenv("RL_KERNEL_GROUPS", "G1")
    monkeypatch.setenv("RL_KERNEL_GROUP_MODE", "relaxed")
    monkeypatch.setenv("VLLM_ATTENTION_BACKEND", "TRITON_MLA")
    monkeypatch.setenv("VLLM_USE_V1", "0")

    rollout = DummySubprocessScorer(
        ScoreSide.ROLLOUT, worker_module_dir=mod_dir, python_executable=sys.executable
    )
    training = DummySubprocessScorer(
        ScoreSide.TRAINING, worker_module_dir=mod_dir, python_executable=sys.executable
    )

    unit_case = build_default_matrix(granularity="unit")[4]  # only-logp (relaxed unit)
    res = run_ablation_case(
        store,
        case=unit_case,
        manifest=manifest,
        batch=batch,
        rollout_scorer=rollout,
        training_scorer=training,
    )
    actual = json.loads((res.attempt_dir / "actual.json").read_text(encoding="utf-8"))
    meta_r = actual["rollout"]["materialized"]["worker_metadata"]
    assert meta_r["observed_stale_backend"] == ""
    assert meta_r["observed_stale_v1"] == ""
    assert meta_r["observed_groups"] == ""
    assert meta_r["observed_group_mode"] == ""
    assert meta_r["observed_rl_kernel_mode"] == "strict"
    assert actual["rollout"]["normalized"]["runtime_mode_bridged"] is True
    assert actual["rollout"]["normalized"]["requested_rl_kernel_mode"] == "relaxed"
    assert actual["rollout"]["normalized"]["effective_rl_kernel_mode"] == "strict"
    assert "worker_env" in actual["rollout"]["normalized"]
    assert "worker_env_sha256" in actual["rollout"]["normalized"]


def test_selection_match_uses_worker_observed_selection_and_detects_mismatch(tmp_path):
    mod_dir = _write_dummy_worker(tmp_path)
    manifest = _manifest()
    store = _dumped_store(tmp_path / "store", manifest)
    batch = _batch(manifest.identity)
    strict_case = build_default_matrix()[1]

    mismatched_rollout = DummySubprocessScorer(
        ScoreSide.ROLLOUT,
        worker_module_dir=mod_dir,
        python_executable=sys.executable,
        extra_env={"DUMMY_BEHAVIOR": "mismatch_selection"},
    )
    ok_training = DummySubprocessScorer(
        ScoreSide.TRAINING, worker_module_dir=mod_dir, python_executable=sys.executable
    )
    res = run_ablation_case(
        store,
        case=strict_case,
        manifest=manifest,
        batch=batch,
        rollout_scorer=mismatched_rollout,
        training_scorer=ok_training,
    )
    assert res.summary["selection_match"] is False

    # Omitting observed_selection also triggers selection_match=False.
    omitted_case = AblationCase(
        case_id="omitted-obs",
        selection=GroupSelection.from_groups(GROUP_IDS),
        category="custom",
    )
    omitted_rollout = DummySubprocessScorer(
        ScoreSide.ROLLOUT,
        worker_module_dir=mod_dir,
        python_executable=sys.executable,
        extra_env={"DUMMY_BEHAVIOR": "omit_observed_selection"},
    )
    res_omitted = run_ablation_case(
        store,
        case=omitted_case,
        manifest=manifest,
        batch=batch,
        rollout_scorer=omitted_rollout,
        training_scorer=ok_training,
    )
    assert res_omitted.summary["selection_match"] is False


def test_subprocess_timeout_kills_process_group_and_detached_grandchild(tmp_path):
    mod_dir = _write_dummy_worker(tmp_path)
    manifest = _manifest()
    store = _dumped_store(tmp_path / "store", manifest)
    batch = _batch(manifest.identity)
    pid_file = tmp_path / "grandchild.pid"

    timeout_rollout = DummySubprocessScorer(
        ScoreSide.ROLLOUT,
        worker_module_dir=mod_dir,
        python_executable=sys.executable,
        timeout_seconds=4.0,
        extra_env={
            "DUMMY_BEHAVIOR": "sleep_with_grandchild",
            "GRANDCHILD_PID_FILE": str(pid_file),
        },
    )
    ok_training = DummySubprocessScorer(
        ScoreSide.TRAINING, worker_module_dir=mod_dir, python_executable=sys.executable
    )
    with pytest.raises(AblationRunnerError, match="timed out"):
        run_ablation_case(
            store,
            case=_native_case(),
            manifest=manifest,
            batch=batch,
            rollout_scorer=timeout_rollout,
            training_scorer=ok_training,
        )

    assert pid_file.is_file()
    grandchild_pid = int(pid_file.read_text(encoding="utf-8").strip())
    # Poll briefly for kernel process teardown after SIGKILL.
    deadline = time.monotonic() + 2.0
    alive = True
    while time.monotonic() < deadline:
        try:
            os.kill(grandchild_pid, 0)
        except ProcessLookupError:
            alive = False
            break
        time.sleep(0.05)
    assert alive is False


def test_subprocess_nonzero_exit_sweeps_detached_grandchild(tmp_path):
    mod_dir = _write_dummy_worker(tmp_path)
    manifest = _manifest()
    store = _dumped_store(tmp_path / "store", manifest)
    batch = _batch(manifest.identity)
    pid_file = tmp_path / "grandchild.pid"

    crash_rollout = DummySubprocessScorer(
        ScoreSide.ROLLOUT,
        worker_module_dir=mod_dir,
        python_executable=sys.executable,
        extra_env={
            "DUMMY_BEHAVIOR": "crash_with_grandchild",
            "GRANDCHILD_PID_FILE": str(pid_file),
        },
    )
    ok_training = DummySubprocessScorer(
        ScoreSide.TRAINING, worker_module_dir=mod_dir, python_executable=sys.executable
    )
    with pytest.raises(AblationRunnerError, match="exited with code 3"):
        run_ablation_case(
            store,
            case=_native_case(),
            manifest=manifest,
            batch=batch,
            rollout_scorer=crash_rollout,
            training_scorer=ok_training,
        )

    assert pid_file.is_file()
    grandchild_pid = int(pid_file.read_text(encoding="utf-8").strip())
    # Poll briefly for kernel process teardown after the run-token sweep.
    deadline = time.monotonic() + 2.0
    alive = True
    while time.monotonic() < deadline:
        try:
            os.kill(grandchild_pid, 0)
        except ProcessLookupError:
            alive = False
            break
        time.sleep(0.05)
    assert alive is False


def test_selection_environment_beats_stale_host_preset(tmp_path, monkeypatch):
    """The in-process scoring env must override a stale host RL_KERNEL_PRESET."""

    from rl_engine.validation.ablation.scoring import (
        _observe_in_process_env,
        _selection_environment,
    )

    monkeypatch.setenv("RL_KERNEL_PRESET", "dense-no-g5")
    manifest = _manifest()
    selection = GroupSelection.from_groups(("G1",))

    env = build_side_environment(
        manifest, selection, side=ScoreSide.ROLLOUT, readback_dir=tmp_path / "rb"
    )
    with _selection_environment(env):
        observed = _observe_in_process_env()
    assert observed["selection"]["preset"] is None


def test_subprocess_matrix_e2e_zero_parent_env_pollution_and_resume(tmp_path):
    mod_dir = _write_dummy_worker(tmp_path)
    manifest = _manifest(real_vocab_size=128, padded_vocab_size=192)
    store = _dumped_store(tmp_path / "store", manifest)
    batch = _batch(manifest.identity)

    sentinel_key = "RL_KERNEL_GROUPS"
    had_sentinel = sentinel_key in os.environ
    env_before = dict(os.environ)

    rollout = DummySubprocessScorer(
        ScoreSide.ROLLOUT, worker_module_dir=mod_dir, python_executable=sys.executable
    )
    training = DummySubprocessScorer(
        ScoreSide.TRAINING, worker_module_dir=mod_dir, python_executable=sys.executable
    )

    results = run_matrix(
        store,
        manifest=manifest,
        batch=batch,
        rollout_scorer=rollout,
        training_scorer=training,
    )

    assert dict(os.environ) == env_before
    if not had_sentinel:
        assert sentinel_key not in os.environ

    expected_cases = build_default_matrix()
    assert len(results) == 11
    assert [r.case.case_id for r in results] == [c.case_id for c in expected_cases]
    assert all(not r.resumed for r in results)
    assert all(r.summary["selection_match"] is True for r in results)

    native_result = results[0]
    strict_result = results[1]
    assert native_result.alignment is not None
    assert native_result.alignment.mismatch_count > 0
    assert strict_result.alignment is not None
    assert strict_result.alignment.mismatch_count == 0

    matrix_manifest = load_matrix_manifest(store, manifest.experiment_id)
    assert matrix_manifest.granularity == "group"
    assert matrix_manifest.include_g5 is True
    assert matrix_manifest.case_ids == tuple(c.case_id for c in expected_cases)

    rerun = run_matrix(
        store,
        manifest=manifest,
        batch=batch,
        rollout_scorer=rollout,
        training_scorer=training,
    )
    assert all(r.resumed for r in rerun)
    for fresh, resumed in zip(results, rerun, strict=True):
        assert set(resumed.summary.keys()) == set(fresh.summary.keys())


def test_subprocess_scorer_requires_context_and_default_operator():
    scorer = DummySubprocessScorer(ScoreSide.ROLLOUT, worker_module_dir=Path("."))
    batch = _batch(_identity())
    with pytest.raises(ScorerExecutionError, match="ScoringContext"):
        scorer.score(batch, GroupSelection.from_groups(GROUP_IDS))
    ref = ReferenceTorchScorer(side=ScoreSide.ROLLOUT, model=TinyCausalLM())
    assert isinstance(ref.logp_operator, NativeLogpOp)


@pytest.mark.parametrize("actual, observed", [({"logp": "native.logp"}, "native.logp"), ({}, None)])
def test_comparison_provenance_reports_logp_backends_without_inventing_one(actual, observed):
    from rl_engine.validation.ablation.runner import _comparison_provenance
    from rl_engine.validation.cross_config.divergence import runtime_identity

    selection = GroupSelection.from_units({unit: "native" for unit in UNIT_IDS})
    provenance = _comparison_provenance(
        RuntimeProvenance(
            requested=selection.to_dict(), normalized={}, materialized={}, actual=actual
        ),
        selection,
    )
    identity = runtime_identity(provenance.to_dict(), model_version="m", checkpoint_id="c")

    assert identity["requested_backend"] == selection.unit_case("logp")
    assert identity["actual_backend"] == observed
