# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Adversarial CPU tests for VllmRolloutScorer, MegatronTrainingScorer, workers, and contracts."""

from __future__ import annotations

import importlib
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from rl_engine.integrations.common.linear_logp import publish_rollout_linear_logp_context
from rl_engine.integrations.engines.rollout.vllm.adapter import VllmIntegration
from rl_engine.integrations.engines.train.megatron.adapter import MegatronIntegration
from rl_engine.runtime.plan import Implementation, IntegrationPlan
from rl_engine.validation.ablation._common import parse_score_dtype
from rl_engine.validation.ablation.dumper import (
    CheckpointInputDumper,
    DumpSpec,
    FixedInputSample,
    verify_checkpoint_weights,
)
from rl_engine.validation.ablation.engines import MegatronTrainingScorer, VllmRolloutScorer
from rl_engine.validation.ablation.engines.megatron_worker import (
    _score_megatron,
    maybe_install_linear_ce_compat,
    maybe_isolate_flash_attn_cute,
    resolve_make_vocab_size_divisible_by,
    resolve_output_projection,
    score_megatron_native_logits,
    validate_megatron_request,
)
from rl_engine.validation.ablation.engines.vllm_worker import (
    build_causal_tokens_prompts,
    extract_prompt_logprobs_tensor,
    install_prompt_logprobs_hook,
    validate_vllm_request,
    verify_vllm_loaded_vocab,
)
from rl_engine.validation.ablation.engines.worker_io import (
    extract_sequence_slices,
    save_worker_output,
    validate_worker_batch_contract,
)
from rl_engine.validation.ablation.fixed_input import (
    FixedInputError,
    FixedInputManifest,
    FixedInputModel,
    FixedInputParallelLayout,
    FixedInputProbability,
    VocabContract,
)
from rl_engine.validation.ablation.readback import ReadbackCollector
from rl_engine.validation.ablation.runner import (
    AblationRunnerError,
    build_side_environment,
    run_matrix,
)
from rl_engine.validation.ablation.scoring import ScorerExecutionError, ScoringContext
from rl_engine.validation.ablation.selection import UNIT_IDS, AblationCase, GroupSelection
from rl_engine.validation.cross_config.artifacts import ArtifactStore
from rl_engine.validation.cross_config.schema import (
    CanonicalScoringBatch,
    MaterializationStatus,
    ScoreSide,
    SemanticIdentitySpec,
)


def _identity(
    *,
    token_ids=((10, 20, 30, 40), (50, 60, 0, 0)),
    selected_token_ids=((20, 30, 40, 41), (60, 61, 0, 0)),
    active_mask=((False, True, True, True), (False, True, False, False)),
    attention_mask=((True, True, True, True), (True, True, False, False)),
    position_ids=((0, 1, 2, 3), (0, 1, 0, 0)),
) -> SemanticIdentitySpec:
    return SemanticIdentitySpec(
        checkpoint_id="qwen3-test",
        model_version="v0",
        tokenizer_policy="exact-ids",
        pre_update_state="step-0",
        token_ids=token_ids,
        selected_token_ids=selected_token_ids,
        active_mask=active_mask,
        attention_mask=attention_mask,
        position_ids=position_ids,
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
    sequence_parallel: bool = False,
    temperature: float = 1.0,
    real_vocab_size: int | None = 151936,
    padded_vocab_size: int | None = 152064,
    checkpoint_path: str = "/tmp/fake-ckpt",
    checkpoint_digest: str = "a" * 64,
) -> FixedInputManifest:
    return FixedInputManifest(
        identity=_identity(),
        experiment_id="exp-engine-scorers",
        model=FixedInputModel(
            model_id="qwen3-test",
            checkpoint_digest=checkpoint_digest,
            checkpoint_path=checkpoint_path,
            real_vocab_size=real_vocab_size,
            padded_vocab_size=padded_vocab_size,
        ),
        probability=FixedInputProbability(temperature=temperature, score_dtype="float32"),
        parallel=FixedInputParallelLayout(tp=tp, cp=cp, sequence_parallel=sequence_parallel),
        scenario_id="cpu-unit",
    )


def _create_sealed_checkpoint(
    tmp_path: Path, *, real_vocab_size: int = 151936, padded_vocab_size: int = 152064
):
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3",
                "vocab_size": real_vocab_size,
                "tie_word_embeddings": False,
            }
        ),
        encoding="utf-8",
    )
    (ckpt_dir / "model.safetensors").write_bytes(b"fake-safetensors-weights-v1")

    class _FakeTokenizer:
        pad_token_id = 0
        eos_token_id = 2

        def encode(self, text: str, add_special_tokens: bool = False):
            del add_special_tokens
            return [10 + (ord(ch) % 20) for ch in text]

    dumper = CheckpointInputDumper(
        DumpSpec(
            max_seq_len=64,
            digest_mode="full_sha256",
            padded_vocab_size=padded_vocab_size,
            require_strict_vocab_padding=True,
        )
    )
    samples = [
        FixedInputSample(
            sample_id="s0",
            prompt_token_ids=(10, 20),
            response_token_ids=(30, 40, 41),
        ),
        FixedInputSample(
            sample_id="s1",
            prompt_token_ids=(50,),
            response_token_ids=(60, 61),
        ),
    ]
    store = ArtifactStore(tmp_path / "store")
    dumped = dumper.dump(
        root=store.root,
        experiment_id="exp-engine-scorers",
        checkpoint_dir=ckpt_dir,
        samples=samples,
        tokenizer=_FakeTokenizer(),
        parallel=FixedInputParallelLayout(tp=1, cp=1),
    )
    return ckpt_dir, store, dumped


def _make_plan(*, logp_impl: Implementation) -> IntegrationPlan:
    return IntegrationPlan.from_case_ids(
        logp="R/R" if logp_impl is Implementation.RL_KERNEL else "P/P"
    )


def test_build_side_environment_enforces_strict_rollout_vocab_contract(tmp_path):
    selection = GroupSelection.from_units({unit: "rl_kernel" for unit in UNIT_IDS})

    # (None, None) means no vocab_contract; half-set vocab fields are now
    # rejected by FixedInputModel at construction (see test_fixed_input.py).
    for bad_real, bad_padded in ((None, None), (151936, 151936), (151936, 151937)):
        manifest = _manifest(real_vocab_size=bad_real, padded_vocab_size=bad_padded)
        with pytest.raises(AblationRunnerError, match="vocab_contract"):
            build_side_environment(
                manifest, selection, side=ScoreSide.ROLLOUT, readback_dir=tmp_path / "rb_r"
            )

    manifest_ok = _manifest(tp=4, real_vocab_size=151936, padded_vocab_size=152064)
    env_rollout = build_side_environment(
        manifest_ok, selection, side=ScoreSide.ROLLOUT, readback_dir=tmp_path / "rb_ok"
    )
    assert env_rollout["RL_KERNEL_STRICT_CANONICAL_TP"] == "4"
    assert env_rollout["RL_KERNEL_STRICT_CANONICAL_VOCAB_SIZE"] == "152064"
    assert env_rollout["RL_KERNEL_VLLM_INTEGRATION"] == "1"
    assert env_rollout["RL_KERNEL_VLLM_REAL_VOCAB_SIZE"] == "151936"
    assert env_rollout["RL_KERNEL_VLLM_PADDED_VOCAB_SIZE"] == "152064"

    manifest_bad_tp = _manifest(tp=5, real_vocab_size=151936, padded_vocab_size=152064)
    with pytest.raises(AblationRunnerError, match="not strict-rollout compatible"):
        build_side_environment(
            manifest_bad_tp, selection, side=ScoreSide.ROLLOUT, readback_dir=tmp_path / "rb_tp"
        )


def test_engine_scorers_command_and_env_construction(tmp_path):
    manifest = _manifest(tp=4, cp=1, real_vocab_size=151936, padded_vocab_size=152064)
    case = AblationCase(
        case_id="strict-case",
        selection=GroupSelection.from_units({unit: "rl_kernel" for unit in UNIT_IDS}),
        category="strict",
    )
    vllm_scorer = VllmRolloutScorer(
        python_executable="/opt/py",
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
        attempt_dir=tmp_path / "att",
        readback_dir=tmp_path / "rb_r",
        runtime_env=build_side_environment(
            manifest, case.selection, side=ScoreSide.ROLLOUT, readback_dir=tmp_path / "rb_r"
        ),
    )
    training_ctx = ScoringContext(
        manifest=manifest,
        case=case,
        attempt_dir=tmp_path / "att",
        readback_dir=tmp_path / "rb_t",
        runtime_env=build_side_environment(
            manifest, case.selection, side=ScoreSide.TRAINING, readback_dir=tmp_path / "rb_t"
        ),
    )

    vllm_env = vllm_scorer.build_worker_env(rollout_ctx, case.selection)
    assert vllm_env["VLLM_ENABLE_V1_MULTIPROCESSING"] == "0"
    assert vllm_env["RL_KERNEL_VLLM_INTEGRATION"] == "1"

    native_sel = GroupSelection.from_units({unit: "native" for unit in UNIT_IDS})
    native_ctx = ScoringContext(
        manifest=manifest,
        case=AblationCase(case_id="native", selection=native_sel, category="native-baseline"),
        attempt_dir=tmp_path / "att_n",
        readback_dir=tmp_path / "rb_n",
        runtime_env=build_side_environment(
            manifest, native_sel, side=ScoreSide.TRAINING, readback_dir=tmp_path / "rb_n"
        ),
    )
    assert megatron_scorer.build_worker_env(native_ctx, native_sel)["RL_KERNEL_MODE"] == "off"

    trust_scorer = VllmRolloutScorer(
        python_executable="/opt/py",
        max_model_len=512,
        enforce_eager=False,
        trust_remote_code=True,
    )
    trust_cmd = trust_scorer.build_command(
        tmp_path / "req.json", tmp_path / "batch.pt", tmp_path / "out.pt", rollout_ctx
    )
    assert "--trust-remote-code" in trust_cmd

    trust_megatron = MegatronTrainingScorer(
        python_executable="/opt/py",
        make_vocab_size_divisible_by=128,
        seed=7,
        trust_remote_code=True,
    )
    trust_megatron_cmd = trust_megatron.build_command(
        tmp_path / "req.json", tmp_path / "batch.pt", tmp_path / "out.pt", training_ctx
    )
    assert "--trust-remote-code" in trust_megatron_cmd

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
    slices = extract_sequence_slices(batch)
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


def test_vllm_worker_request_validation_rejects_bad_topology_and_lengths():
    slices = extract_sequence_slices(_batch(_identity()))
    assert validate_vllm_request(_manifest(temperature=1.0), slices=slices) == "/tmp/fake-ckpt"
    assert (
        validate_vllm_request(_manifest(temperature=0.7), slices=slices, max_model_len=6)
        == "/tmp/fake-ckpt"
    )
    with pytest.raises(ValueError, match="max_model_len"):
        validate_vllm_request(_manifest(temperature=1.0), slices=slices, max_model_len=5)
    with pytest.raises(ValueError, match="cp=2"):
        validate_vllm_request(_manifest(cp=2), slices=slices)
    with pytest.raises(ValueError, match="sequence_parallel=True"):
        validate_vllm_request(_manifest(sequence_parallel=True), slices=slices)
    with pytest.raises(ValueError, match="tp_size == 1"):
        validate_vllm_request(_manifest(tp=2), slices=slices)


def test_tp_gt_1_fails_fast_in_preflight_before_model_load():
    """tp_size > 1 is rejected by both worker preflights before any model loads."""

    for tp in (2, 4):
        with pytest.raises(ValueError, match="driver-process-only patch"):
            validate_vllm_request(_manifest(tp=tp))
        with pytest.raises(ValueError, match="make_vocab_size_divisible_by"):
            validate_megatron_request(_manifest(tp=tp))


def test_megatron_native_consumes_real_logits_and_trims_padded_vocab(monkeypatch):
    # real_vocab=2, padded_vocab=3 with all-zero logits MUST yield -log(2), not -log(3).
    class _FakeGPT(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.output_layer = SimpleNamespace(
                weight=torch.full((3, 4), 7.0, dtype=torch.bfloat16),
                bias=None,
            )

        def forward(self, input_ids, position_ids, attention_mask=None):
            del position_ids, attention_mask
            batch_sz, seq_ln = input_ids.shape
            return torch.zeros((batch_sz, seq_ln, 3), dtype=torch.bfloat16, device=input_ids.device)

    def _forbid_linear(*_args, **_kwargs):
        raise AssertionError("Megatron native path must not recompute F.linear")

    monkeypatch.setattr(F, "linear", _forbid_linear)

    from megatron.core import parallel_state as mpu

    monkeypatch.setattr(mpu, "get_tensor_model_parallel_group", lambda: None)
    monkeypatch.setattr(mpu, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(mpu, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(mpu, "get_context_parallel_rank", lambda: 0)
    monkeypatch.setattr(mpu, "get_context_parallel_world_size", lambda: 1)

    integration = MegatronIntegration(
        _make_plan(logp_impl=Implementation.PRODUCTION), rl_kernel_operators={}
    )
    batch = _batch(
        _identity(
            token_ids=((0, 1, 0, 1), (1, 0, 0, 0)),
            selected_token_ids=((1, 0, 1, 0), (0, 1, 0, 0)),
        )
    )
    scores, backend_id = _score_megatron(
        _FakeGPT(),
        integration,
        tensors=batch.to_tensor_dict(),
        real_vocab_size=2,
        padded_vocab_size=3,
        temperature=1.0,
        score_dtype=torch.float32,
        logp_impl="native",
    )
    assert backend_id == "megatron.production.logp"
    expected_val = -math.log(2.0)
    assert torch.allclose(scores[0, 1:], torch.full((3,), expected_val), atol=1e-6)
    assert torch.allclose(scores[1, 1:2], torch.tensor([expected_val]), atol=1e-6)
    assert integration.readback()["operators"]["logp"]["backend_id"] == "megatron.production.logp"
    assert integration.readback()["operators"]["logp"]["call_count"] == 1

    # Verify padded vocab column poisoning (col 2 = 100.0) and temperature=0.5 scaling.
    req = SimpleNamespace(
        logits=torch.tensor([[1.0, 2.0, 100.0]], dtype=torch.bfloat16),
        target_ids=torch.tensor([1], dtype=torch.long),
        temperature=0.5,
        tensor_parallel_group=None,
        metadata={"tp_world_size": 1, "real_vocab_size": 2},
    )
    res = score_megatron_native_logits(req)
    expected_scaled = F.log_softmax(torch.tensor([[2.0, 4.0]]), dim=-1)[0, 1]
    assert torch.allclose(res.logp, expected_scaled.unsqueeze(0), atol=1e-6)


def _stub_megatron_parallel_state(monkeypatch) -> None:
    from megatron.core import parallel_state as mpu

    monkeypatch.setattr(mpu, "get_tensor_model_parallel_group", lambda: None)
    monkeypatch.setattr(mpu, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(mpu, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(mpu, "get_context_parallel_rank", lambda: 0)
    monkeypatch.setattr(mpu, "get_context_parallel_world_size", lambda: 1)


class _StubOutputLayer(torch.nn.Module):
    """Megatron-style output layer recording native forward invocations."""

    def __init__(self, vocab_size: int, hidden_size: int) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.ones((vocab_size, hidden_size), dtype=torch.bfloat16)
        )
        self.native_calls = 0
        self.forward_was_wrapped = False

    def forward(self, input_: torch.Tensor) -> torch.Tensor:
        self.native_calls += 1
        self.forward_was_wrapped = "forward" in self.__dict__
        return F.linear(input_, self.weight)


class _StubReadbackGPT(torch.nn.Module):
    """Minimal GPTModel stand-in feeding [S, B, H] hidden states to output_layer."""

    def __init__(self, output_layer: torch.nn.Module, hidden_size: int, **output_kwargs) -> None:
        super().__init__()
        self.output_layer = output_layer
        self.hidden_size = hidden_size
        self.output_kwargs = output_kwargs

    def forward(self, input_ids, position_ids, attention_mask=None):
        del position_ids, attention_mask
        batch_size, seq_len = input_ids.shape
        hidden = torch.ones(
            (seq_len, batch_size, self.hidden_size),
            dtype=self.output_layer.weight.dtype,
            device=input_ids.device,
        )
        _ = self.output_layer(hidden, **self.output_kwargs)
        return None


def _install_stub_lm_head_projection(monkeypatch, strict_calls) -> None:
    def _stub_strict_tp_lm_head_logits(
        hidden, weight, bias, tp_group, *, deterministic_collectives=True
    ):
        del tp_group
        strict_calls.append((tuple(hidden.shape), bool(deterministic_collectives)))
        logits = F.linear(hidden, weight)
        if bias is not None:
            logits = logits + bias
        return logits

    monkeypatch.setattr(
        "rl_engine.integrations.engines.train.megatron.runtime.strict_tp_lm_head_logits",
        _stub_strict_tp_lm_head_logits,
    )


def _make_stub_logp_operator(seen):
    def _stub_logp(request):
        seen.append(request)
        context = request.context
        if context.reuse_local_logits:
            logits = context.local_logits
            if not isinstance(logits, torch.Tensor):
                raise RuntimeError("stub logp operator is missing reusable local logits")
        else:
            logits = F.linear(context.hidden, context.projection.weight)
        trimmed = logits[..., : int(context.vocab_partition.real_size)].float()
        if float(request.temperature) != 1.0:
            trimmed = trimmed / float(request.temperature)
        log_probs = F.log_softmax(trimmed, dim=-1)
        selected = log_probs.gather(-1, request.target_ids.reshape(-1, 1).to(torch.long)).squeeze(
            -1
        )
        return SimpleNamespace(logp=selected, backend_id="rlkernel.logp.stub.test")

    _stub_logp.backend_id = "rlkernel.logp.stub.test"
    _stub_logp.provenance = {"fallback": False, "runtime_platform": "cpu"}
    return _stub_logp


def _expected_active_logp_scores(batch, value: float) -> torch.Tensor:
    expected = torch.zeros(batch.input_ids.shape, dtype=torch.float32)
    expected[batch.active_mask] = value
    return expected


def test_megatron_unit_plan_with_linear_ce_compat_keeps_unit_semantics(monkeypatch):
    _stub_megatron_parallel_state(monkeypatch)
    strict_calls: list = []
    _install_stub_lm_head_projection(monkeypatch, strict_calls)
    seen: list = []
    integration = MegatronIntegration(
        _make_plan(logp_impl=Implementation.RL_KERNEL),
        rl_kernel_operators={"logp": _make_stub_logp_operator(seen)},
    )
    execute_group_calls: list = []
    original_execute_group = integration.execute_group

    def _spy_execute_group(*args, **kwargs):
        execute_group_calls.append(tuple(args)[:2])
        return original_execute_group(*args, **kwargs)

    integration.execute_group = _spy_execute_group
    output_layer = _StubOutputLayer(vocab_size=3, hidden_size=4)
    original_forward = output_layer.forward
    batch = _batch(
        _identity(
            token_ids=((0, 1, 0, 1), (1, 0, 0, 0)),
            selected_token_ids=((1, 0, 1, 0), (0, 1, 0, 0)),
        )
    )

    scores, backend_id = _score_megatron(
        _StubReadbackGPT(output_layer, hidden_size=4),
        integration,
        tensors=batch.to_tensor_dict(),
        real_vocab_size=2,
        padded_vocab_size=3,
        temperature=1.0,
        score_dtype=torch.float32,
        logp_impl="rl_kernel",
        linear_ce_compat=True,
    )

    assert execute_group_calls == []
    assert strict_calls == []
    assert output_layer.native_calls == 1
    assert output_layer.forward_was_wrapped is False
    assert output_layer.forward == original_forward
    assert backend_id == "rlkernel.logp.stub.test"
    assert torch.allclose(scores, _expected_active_logp_scores(batch, -math.log(2.0)), atol=1e-6)
    (request,) = seen
    assert request.context.reuse_local_logits is False
    assert request.logits is None
    assert request.context.local_logits is None
    readback = integration.readback()
    assert "groups" not in readback
    assert readback["operators"]["logp"]["call_count"] == 1


def test_megatron_grouped_g4_lm_head_readback_reuses_strict_logits(monkeypatch, tmp_path):
    _stub_megatron_parallel_state(monkeypatch)
    strict_calls: list = []
    _install_stub_lm_head_projection(monkeypatch, strict_calls)
    monkeypatch.setenv("RL_KERNEL_READBACK_DIR", str(tmp_path))
    seen: list = []
    integration = MegatronIntegration(
        IntegrationPlan.from_groups(["G4"]),
        rl_kernel_operators={"logp": _make_stub_logp_operator(seen)},
    )
    output_layer = _StubOutputLayer(vocab_size=3, hidden_size=4)
    original_forward = output_layer.forward
    batch = _batch(
        _identity(
            token_ids=((0, 1, 0, 1), (1, 0, 0, 0)),
            selected_token_ids=((1, 0, 1, 0), (0, 1, 0, 0)),
        )
    )

    scores, backend_id = _score_megatron(
        _StubReadbackGPT(output_layer, hidden_size=4),
        integration,
        tensors=batch.to_tensor_dict(),
        real_vocab_size=2,
        padded_vocab_size=3,
        temperature=1.0,
        score_dtype=torch.float32,
        logp_impl="rl_kernel",
        linear_ce_compat=True,
    )

    assert backend_id == "rlkernel.logp.stub.test"
    assert strict_calls == [((2, 4, 4), False)]
    assert output_layer.native_calls == 0
    assert output_layer.forward == original_forward
    assert torch.allclose(scores, _expected_active_logp_scores(batch, -math.log(2.0)), atol=1e-6)

    (request,) = seen
    context = request.context
    assert context.reuse_local_logits is True
    assert isinstance(request.logits, torch.Tensor)
    assert request.logits is context.local_logits
    # MegatronLogpOperator gates logits_materialized on request.logits while the
    # Vime provider gates it on reuse_local_logits or with_entropy; publishing
    # one tensor at both entry points keeps the provenance flags in agreement.
    operator_materialized = bool(
        context.reuse_local_logits and isinstance(request.logits, torch.Tensor)
    )
    provider_materialized = bool(context.reuse_local_logits or request.with_entropy)
    assert operator_materialized is True
    assert provider_materialized is True

    subpaths = integration.readback()["groups"]["G4"]["subpaths"]
    assert subpaths["lm_head"]["call_count"] == 1
    assert subpaths["selected_logp"]["call_count"] == 1
    assert subpaths["lm_head"]["actual_backend"] == "rlkernel.det_gemm.lm_head.v1"
    assert subpaths["selected_logp"]["actual_backend"] == "rlkernel.logp.stub.test"
    evidence = ReadbackCollector().collect(
        tmp_path,
        side=ScoreSide.TRAINING,
        selection=GroupSelection.from_groups(["G4"]),
        require_strict=True,
    )
    assert evidence.valid is True


def test_megatron_grouped_plan_without_g4_leaves_output_layer_native(monkeypatch):
    _stub_megatron_parallel_state(monkeypatch)
    strict_calls: list = []
    _install_stub_lm_head_projection(monkeypatch, strict_calls)
    integration = MegatronIntegration(IntegrationPlan.from_groups(["G1"]), rl_kernel_operators={})
    output_layer = _StubOutputLayer(vocab_size=3, hidden_size=4)
    original_forward = output_layer.forward
    batch = _batch(
        _identity(
            token_ids=((0, 1, 0, 1), (1, 0, 0, 0)),
            selected_token_ids=((1, 0, 1, 0), (0, 1, 0, 0)),
        )
    )

    # A grouped plan that disables G4 routes logp to the native side, and the
    # rl_kernel scoring path fails closed instead of silently reusing it.
    with pytest.raises(RuntimeError, match="unexpected native fallback"):
        _score_megatron(
            _StubReadbackGPT(output_layer, hidden_size=4),
            integration,
            tensors=batch.to_tensor_dict(),
            real_vocab_size=2,
            padded_vocab_size=3,
            temperature=1.0,
            score_dtype=torch.float32,
            logp_impl="rl_kernel",
            linear_ce_compat=True,
        )

    assert output_layer.native_calls == 1
    assert output_layer.forward_was_wrapped is False
    assert strict_calls == []
    assert output_layer.forward == original_forward
    g4 = integration.readback()["groups"]["G4"]
    assert g4["call_count"] == 0
    assert g4["subpaths"] == {}


@pytest.mark.parametrize(
    ("output_kwargs", "match"),
    [
        (
            {"weight": torch.full((3, 4), 7.0, dtype=torch.bfloat16)},
            "strict LM-head wrapper requires the resolved output weight",
        ),
        (
            {"runtime_gather_output": True},
            "strict LM-head wrapper does not support gathered output",
        ),
        (
            {"runtime_gather_output": "auto"},
            "strict LM-head wrapper requires a boolean gather override",
        ),
    ],
)
def test_megatron_grouped_g4_wrapper_fails_closed_and_restores_forward(
    monkeypatch, output_kwargs, match
):
    _stub_megatron_parallel_state(monkeypatch)
    strict_calls: list = []
    _install_stub_lm_head_projection(monkeypatch, strict_calls)
    integration = MegatronIntegration(IntegrationPlan.from_groups(["G4"]), rl_kernel_operators={})
    output_layer = _StubOutputLayer(vocab_size=3, hidden_size=4)
    original_forward = output_layer.forward
    batch = _batch(
        _identity(
            token_ids=((0, 1, 0, 1), (1, 0, 0, 0)),
            selected_token_ids=((1, 0, 1, 0), (0, 1, 0, 0)),
        )
    )

    with pytest.raises(RuntimeError, match=match):
        _score_megatron(
            _StubReadbackGPT(output_layer, hidden_size=4, **output_kwargs),
            integration,
            tensors=batch.to_tensor_dict(),
            real_vocab_size=2,
            padded_vocab_size=3,
            temperature=1.0,
            score_dtype=torch.float32,
            logp_impl="rl_kernel",
            linear_ce_compat=True,
        )

    assert strict_calls == []
    assert output_layer.native_calls == 0
    assert output_layer.forward == original_forward
    assert not output_layer._forward_pre_hooks


def test_resolve_make_vocab_size_divisible_by_matches_vocab_contract():
    qwen_contract = VocabContract.resolve(151936, tp_size=1, divisible_by=128)
    assert qwen_contract.padded_vocab_size == 152064
    div = resolve_make_vocab_size_divisible_by(qwen_contract, requested_divisible_by=128)
    assert math.ceil(151936 / div) * div == 152064

    small_contract = VocabContract(real_vocab_size=100, padded_vocab_size=128)
    assert resolve_make_vocab_size_divisible_by(small_contract, requested_divisible_by=128) == 128


def test_vllm_prompt_logp_hook_invokes_integration_and_fails_closed():
    class _FakeModel:
        def __init__(self) -> None:
            self.lm_head_weight = torch.zeros((4, 2), dtype=torch.bfloat16)

        def compute_logits(self, prompt_hidden_states: torch.Tensor) -> torch.Tensor:
            logits = torch.zeros((prompt_hidden_states.size(0), 3), dtype=torch.float32)
            publish_rollout_linear_logp_context(
                prompt_hidden_states,
                self.lm_head_weight,
                None,
                tp_group=None,
                vocab_start_index=0,
                global_vocab_size=4,
                real_vocab_size=3,
            )
            return logits

    class _FakeSampler:
        def __init__(self) -> None:
            self.seen_scaled_logits: list[torch.Tensor] = []

        def compute_logprobs(self, logits: torch.Tensor) -> torch.Tensor:
            self.seen_scaled_logits.append(logits.clone())
            return F.log_softmax(logits.float(), dim=-1)

        def gather_logprobs(
            self, logprobs: torch.Tensor, num_logprobs: int, token_ids: torch.Tensor
        ):
            del num_logprobs
            ids = token_ids.reshape(-1, 1).to(torch.long)
            vals = logprobs.gather(-1, ids)
            ranks = torch.ones_like(ids)
            return ids, vals, ranks, None

    class _FakeRunner:
        def __init__(self) -> None:
            self.num_prompt_logprobs = {"r0": 1, "r1": 1}
            self.model = _FakeModel()
            self.sampler = _FakeSampler()

        def _get_prompt_logprobs_dict(
            self, hidden_states: torch.Tensor, num_scheduled_tokens: dict[str, int]
        ):
            out = {}
            offset = 0
            for req_id, count in num_scheduled_tokens.items():
                logits = self.model.compute_logits(hidden_states[offset : offset + count])
                offset += count
                tgt = torch.arange(count, dtype=torch.long) % 3
                lp = self.sampler.compute_logprobs(logits)
                ids, vals, _ranks, _ = self.sampler.gather_logprobs(lp, 1, tgt)
                out[req_id] = (ids, vals)
            return out

    op_calls: list[tuple[torch.Tensor, float, int]] = []

    def _spy_logp_op(_sampler, logits, sampling_metadata, *, target_token_ids, rollout_context):
        op_calls.append(
            (
                target_token_ids.clone(),
                float(sampling_metadata.temperature),
                int(rollout_context.real_vocab_size),
            )
        )
        selected = torch.full(
            (target_token_ids.numel(),), -0.125, dtype=logits.dtype, device=logits.device
        )
        return SimpleNamespace(
            selected_logprobs=selected,
            backend_id="rlkernel.logp.test",
            provenance={"fallback": False, "runtime_platform": "cuda"},
        )

    _spy_logp_op.backend_id = "rlkernel.logp.test"
    _spy_logp_op.provenance = {"fallback": False, "runtime_platform": "cuda"}

    integ = VllmIntegration(
        _make_plan(logp_impl=Implementation.RL_KERNEL),
        rl_kernel_operators={"logp": _spy_logp_op},
    )
    runner = _FakeRunner()
    with install_prompt_logprobs_hook(
        integration=integ,
        logp_impl="rl_kernel",
        temperature=0.7,
        expected_active_tokens=4,
        runner_cls=_FakeRunner,
    ) as evidence:
        res = runner._get_prompt_logprobs_dict(
            torch.ones((6, 2), dtype=torch.bfloat16),
            {"r0": 4, "r1": 2},
        )

    assert len(op_calls) == 2
    assert op_calls[0][1] == pytest.approx(0.7)
    assert op_calls[0][2] == 3
    assert torch.allclose(res["r0"][1], torch.full((4, 1), -0.125))
    assert torch.allclose(res["r1"][1], torch.full((2, 1), -0.125))
    assert evidence["prompt_logp_route"] == "rlkernel.prompt_selected_logp"
    assert evidence["prompt_tokens_scored"] == 6
    assert evidence["expected_active_tokens"] == 4
    assert evidence["prompt_logp_calls"] == 2
    assert evidence["prompt_logp_backend"] == "rlkernel.logp.test"
    assert evidence["prompt_logp_fallback"] is False
    assert integ.readback()["operators"]["logp"]["call_count"] == 2

    # Native path must apply temperature scaling before compute_logprobs.
    native_integ = VllmIntegration(
        _make_plan(logp_impl=Implementation.PRODUCTION),
        rl_kernel_operators={},
    )
    native_runner = _FakeRunner()
    native_runner.model.compute_logits = lambda h: torch.ones((h.size(0), 3), dtype=torch.float32)
    with install_prompt_logprobs_hook(
        integration=native_integ,
        logp_impl="native",
        temperature=0.5,
        expected_active_tokens=4,
        runner_cls=_FakeRunner,
    ) as native_ev:
        native_runner._get_prompt_logprobs_dict(
            torch.ones((4, 2), dtype=torch.bfloat16),
            {"r0": 4},
        )
    assert torch.allclose(native_runner.sampler.seen_scaled_logits[0], torch.full((4, 3), 2.0))
    assert native_ev["prompt_logp_route"] == "vllm.prompt_logprobs.native"
    assert native_ev["prompt_logp_backend"] == "vllm.native"

    # Fail closed on missing method / bad signature.
    class _BrokenRunner:
        def _get_prompt_logprobs_dict(self):
            return {}

    with pytest.raises(RuntimeError, match="incompatible signature"):
        with install_prompt_logprobs_hook(
            integration=integ,
            logp_impl="rl_kernel",
            temperature=1.0,
            expected_active_tokens=1,
            runner_cls=_BrokenRunner,
        ):
            pass

    # Fail closed if compute_logits skips publishing RolloutLinearLogpContext.
    no_ctx_runner = _FakeRunner()
    no_ctx_runner.model.compute_logits = lambda h: torch.zeros((h.size(0), 3), dtype=torch.float32)
    with pytest.raises(RuntimeError, match="no matching hidden/LM-head context"):
        with install_prompt_logprobs_hook(
            integration=integ,
            logp_impl="rl_kernel",
            temperature=1.0,
            expected_active_tokens=2,
            runner_cls=_FakeRunner,
        ):
            no_ctx_runner._get_prompt_logprobs_dict(
                torch.ones((2, 2), dtype=torch.bfloat16),
                {"r0": 2},
            )


def test_vllm_post_load_vocab_verification_rejects_unpadded_tied_lm_head():
    manifest = _manifest(real_vocab_size=151936, padded_vocab_size=152064)
    fake_tied_llm = SimpleNamespace(
        apply_model=lambda _fn: [
            {
                "hf_vocab_size": 151936,
                "tie_word_embeddings": True,
                "is_tied": True,
                "lm_head_class": "VocabParallelEmbedding",
                "local_lm_head_rows": 151936,
                "local_embed_rows": 151936,
            }
        ]
    )
    info_native = verify_vllm_loaded_vocab(fake_tied_llm, manifest, logp_impl="native")
    assert info_native["actual_padded_vocab"] == 151936
    assert info_native["is_tied"] is True

    with pytest.raises(RuntimeError, match="padded lm_head rows > real_vocab_size"):
        verify_vllm_loaded_vocab(fake_tied_llm, manifest, logp_impl="rl_kernel")


def test_adversarial_batch_preflight_topology_and_tamper_rejections(tmp_path):
    # 1. Non-zero starting position_ids rejected for vLLM, accepted for Megatron.
    bad_pos_batch = _batch(_identity(position_ids=((50, 51, 52, 53), (50, 51, 0, 0))))
    with pytest.raises(ValueError, match="must equal 0..3"):
        validate_worker_batch_contract(
            bad_pos_batch, require_contiguous_zero_positions=True, require_causal_shift=True
        )
    validate_worker_batch_contract(
        bad_pos_batch, require_contiguous_zero_positions=False, require_causal_shift=False
    )

    # 2. Non-causal selected_token_ids rejected for vLLM, accepted for Megatron.
    non_causal_batch = _batch(_identity(selected_token_ids=((99, 30, 40, 41), (60, 61, 0, 0))))
    with pytest.raises(ValueError, match="causal next-token shift"):
        validate_worker_batch_contract(
            non_causal_batch, require_contiguous_zero_positions=True, require_causal_shift=True
        )
    validate_worker_batch_contract(
        non_causal_batch, require_contiguous_zero_positions=False, require_causal_shift=False
    )

    # 3. active_mask=True on padding rejected by both.
    pad_active_batch = _batch(
        _identity(active_mask=((False, True, True, True), (False, True, True, False)))
    )
    with pytest.raises(ValueError, match="attention_mask is False"):
        validate_worker_batch_contract(
            pad_active_batch, require_contiguous_zero_positions=False, require_causal_shift=False
        )

    # 4. Pre-launch rejection of cp>1, sequence_parallel=True, and small max_model_len.
    sel = GroupSelection.from_units({u: "native" for u in UNIT_IDS})
    case = AblationCase(case_id="native", selection=sel, category="native-baseline")
    vllm_scorer = VllmRolloutScorer(python_executable="/nonexistent", max_model_len=5)
    megatron_scorer = MegatronTrainingScorer(python_executable="/nonexistent")
    valid_batch = _batch(_identity())

    for bad_manifest in (_manifest(cp=2), _manifest(sequence_parallel=True)):
        ctx = ScoringContext(
            manifest=bad_manifest,
            case=case,
            attempt_dir=tmp_path / "att_bad",
            readback_dir=tmp_path / "rb_bad",
            runtime_env={},
        )
        with pytest.raises(AblationRunnerError):
            vllm_scorer.score(valid_batch, sel, context=ctx)
        with pytest.raises(AblationRunnerError):
            megatron_scorer.score(valid_batch, sel, context=ctx)

    ctx_len = ScoringContext(
        manifest=_manifest(),
        case=case,
        attempt_dir=tmp_path / "att_len",
        readback_dir=tmp_path / "rb_len",
        runtime_env={},
    )
    with pytest.raises(AblationRunnerError, match="max_model_len"):
        vllm_scorer.score(valid_batch, sel, context=ctx_len)

    # 5. Checkpoint weight tamper rejection.
    ckpt_dir, _store, dumped = _create_sealed_checkpoint(tmp_path)
    assert verify_checkpoint_weights(dumped.manifest)["verified"] is True
    (ckpt_dir / "model.safetensors").write_bytes(b"TAMPERED-weights-bytes-v2")
    with pytest.raises(FixedInputError):
        verify_checkpoint_weights(dumped.manifest)
    with pytest.raises(ValueError, match="cp=2"):
        validate_megatron_request(_manifest(cp=2))
    with pytest.raises(ValueError, match="tp_size == 1"):
        validate_megatron_request(_manifest(tp=4))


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
import os
from types import SimpleNamespace
import torch
import torch.nn.functional as F
from rl_engine.integrations.common.linear_logp import publish_rollout_linear_logp_context
from rl_engine.integrations.engines.rollout.vllm.adapter import VllmIntegration
from rl_engine.integrations.common.state import get_active_integration, set_active_integration
from rl_engine.runtime.plan import integration_plan_from_environment

class SamplingParams:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

class _FakeModel:
    def __init__(self, lm_rows):
        self.config = SimpleNamespace(vocab_size=151936, tie_word_embeddings=False)
        self.lm_head = SimpleNamespace(weight=torch.empty((lm_rows, 4)))
        self.model = SimpleNamespace(embed_tokens=SimpleNamespace(weight=torch.empty((151936, 4))))

    def compute_logits(self, prompt_hidden_states):
        logits = torch.zeros((prompt_hidden_states.size(0), 151936), dtype=torch.float32)
        publish_rollout_linear_logp_context(
            prompt_hidden_states,
            self.lm_head.weight,
            None,
            tp_group=None,
            vocab_start_index=0,
            global_vocab_size=int(self.lm_head.weight.size(0)),
            real_vocab_size=151936,
        )
        return logits

class _FakeSampler:
    def compute_logprobs(self, logits):
        return F.log_softmax(logits.float(), dim=-1)

    def gather_logprobs(self, logprobs, num_logprobs, token_ids):
        del num_logprobs
        ids = token_ids.reshape(-1, 1).to(torch.long)
        vals = logprobs.gather(-1, ids)
        ranks = torch.ones_like(ids)
        return ids, vals, ranks, None

class _FakeRunner:
    def __init__(self, lm_rows):
        self.num_prompt_logprobs = {}
        self.model = _FakeModel(lm_rows)
        self.sampler = _FakeSampler()

    def _get_prompt_logprobs_dict(self, hidden_states, num_scheduled_tokens):
        out = {}
        for req_id, req in self._requests.items():
            toks = req
            logits = self.model.compute_logits(hidden_states[: len(toks) - 1])
            tgt = torch.tensor(toks[1:], dtype=torch.long)
            lp = self.sampler.compute_logprobs(logits)
            ids, vals, _ranks, _ = self.sampler.gather_logprobs(lp, 1, tgt)
            pl = [None]
            for i in range(ids.size(0)):
                tok_id = int(ids[i, 0].item())
                pl.append({tok_id: SimpleNamespace(logprob=float(vals[i, 0].item()))})
            out[req_id] = pl
        return out

from vllm.v1.worker.gpu_model_runner import GPUModelRunner
GPUModelRunner.__init__ = _FakeRunner.__init__
GPUModelRunner._get_prompt_logprobs_dict = _FakeRunner._get_prompt_logprobs_dict

class LLM:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        plan = integration_plan_from_environment()
        is_logp_rk = plan.implementation_for("logp", "rollout").value == "rl_kernel"
        lm_rows = 152064 if is_logp_rk else 151936
        self._runner = GPUModelRunner(lm_rows)
        integ = get_active_integration("vllm")
        if integ is None:
            def _attn_ffn():
                return None
            _attn_ffn.backend_id = "rlkernel.fake"
            _attn_ffn.provenance = {"runtime_platform": "cuda", "fallback": False}

            def _logp_op(
                _sampler, logits, sampling_metadata, *, target_token_ids=None, rollout_context=None
            ):
                del sampling_metadata, rollout_context
                assert target_token_ids is not None
                selected = -0.25 * (target_token_ids.to(torch.float32) % 5 + 1)
                return SimpleNamespace(
                    selected_logprobs=selected,
                    backend_id="rlkernel.logp.fake",
                    provenance={"runtime_platform": "cuda", "fallback": False},
                )
            _logp_op.backend_id = "rlkernel.logp.fake"
            _logp_op.provenance = {"runtime_platform": "cuda", "fallback": False}

            integ = VllmIntegration(
                plan,
                rl_kernel_operators={
                    "attention": _attn_ffn,
                    "ffn": _attn_ffn,
                    "logp": _logp_op,
                },
            )
            set_active_integration("vllm", integ)
        for mod in ("attention", "ffn"):
            integ.record_installed_hook(mod, f"fake.vllm.{mod}")
            is_rk = plan.implementation_for(mod, "rollout").value == "rl_kernel"
            def _fn():
                return None
            _fn.backend_id = f"rlkernel.{mod}.fake" if is_rk else f"vllm.production.{mod}"
            _fn.provenance = {"runtime_platform": "cuda", "fallback": False}
            if is_rk:
                integ.install_operator(mod, _fn)
            integ.execute(mod, _fn)
        integ.record_installed_hook("logp", "fake.vllm.logp")
        if not is_logp_rk:
            def _native_lp():
                return None
            _native_lp.backend_id = "vllm.production.logp"
            _native_lp.provenance = {"runtime_platform": "cuda", "fallback": False}
            integ.execute("logp", _native_lp)

    def apply_model(self, fn):
        return [fn(self._runner.model)]

    def generate(self, prompts, sampling_params):
        del sampling_params
        self._runner.num_prompt_logprobs = {f"r{i}": 1 for i in range(len(prompts))}
        self._runner._requests = {f"r{i}": p.prompt_token_ids for i, p in enumerate(prompts)}
        outs = []
        for i, p in enumerate(prompts):
            req_id = f"r{i}"
            self._runner._requests = {req_id: p.prompt_token_ids}
            hidden = torch.ones((len(p.prompt_token_ids) - 1, 4), dtype=torch.bfloat16)
            sched = {req_id: len(p.prompt_token_ids) - 1}
            res = self._runner._get_prompt_logprobs_dict(hidden, sched)
            outs.append(SimpleNamespace(prompt_logprobs=res[req_id]))
        return outs
"""

_FAKE_GPU_RUNNER = """\
class GPUModelRunner:
    def __init__(self, lm_rows=151936):
        self.num_prompt_logprobs = {}

    def _get_prompt_logprobs_dict(self, hidden_states, num_scheduled_tokens):
        raise NotImplementedError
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
        "observed_selection": observe_worker_environment(os.environ),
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
    (mod_dir / "vllm" / "v1" / "worker").mkdir(parents=True)
    (mod_dir / "vllm" / "inputs.py").write_text(
        "class TokensPrompt:\n"
        "    def __init__(self, prompt_token_ids):\n"
        "        self.prompt_token_ids = list(prompt_token_ids)\n",
        encoding="utf-8",
    )
    (mod_dir / "vllm" / "v1" / "__init__.py").write_text("", encoding="utf-8")
    (mod_dir / "vllm" / "v1" / "worker" / "__init__.py").write_text("", encoding="utf-8")
    (mod_dir / "vllm" / "v1" / "worker" / "gpu_model_runner.py").write_text(
        _FAKE_GPU_RUNNER, encoding="utf-8"
    )
    (mod_dir / "vllm" / "__init__.py").write_text(_FAKE_VLLM_INIT, encoding="utf-8")

    fake_train_dir = tmp_path / "fake_train"
    fake_train_dir.mkdir(parents=True)
    (fake_train_dir / "fake_megatron_worker.py").write_text(_FAKE_MEGATRON_WORKER, encoding="utf-8")

    class _MockMegatronScorer(MegatronTrainingScorer):
        @property
        def worker_module(self) -> str:
            return "fake_megatron_worker"

    _ckpt_dir, store, dumped = _create_sealed_checkpoint(tmp_path)
    manifest = dumped.manifest
    batch = dumped.batch

    repo_root = str(Path(__file__).resolve().parents[3])
    rollout = VllmRolloutScorer(
        python_executable=sys.executable,
        require_strict_readback=True,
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
    rollout_meta = actual_strict["rollout"]["materialized"]["worker_metadata"]
    assert rollout_meta["prompt_logp_route"] == "rlkernel.prompt_selected_logp"
    assert rollout_meta["prompt_logp_evidence"]["prompt_logp_backend"] == "rlkernel.logp.fake"
    assert rollout_meta["checkpoint_verification"]["verified"] is True
    assert rollout_meta["vocab_verification"]["actual_padded_vocab"] == 152064
    assert actual_strict["unverified_strict"] is False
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
