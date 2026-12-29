# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Single-SM90 acceptance for the Megatron and vLLM operator boundaries."""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch
import torch.distributed as dist

PARITY_CASES = ((4, 872), (16, 872), (16, 873))
ROWS, HIDDEN, VOCAB = 4, 128, 256


def _fixed_inputs(rows=ROWS, seed=872):
    generator = torch.Generator().manual_seed(seed)

    def rand(*shape):
        return (torch.randn(shape, generator=generator) * 0.125).to("cuda", torch.bfloat16)

    return rand(rows, HIDDEN), rand(VOCAB, HIDDEN), rand


def _sampling_metadata(*, greedy=True, seed=0, tokens=None):
    from vllm.v1.sample.logits_processor import LogitsProcessors
    from vllm.v1.sample.metadata import SamplingMetadata

    rows = ROWS if tokens is None else tokens.numel()
    generators = (
        {}
        if greedy
        else {
            index: torch.Generator(device="cuda").manual_seed(seed + index) for index in range(rows)
        }
    )
    allowed_mask = None
    if tokens is not None:
        allowed_mask = torch.ones(rows, VOCAB, device=tokens.device, dtype=torch.bool)
        allowed_mask.scatter_(1, tokens[:, None], False)
    return SamplingMetadata(
        temperature=None if greedy else torch.ones(rows, device="cuda"),
        all_greedy=greedy,
        all_random=not greedy,
        top_p=None,
        top_k=None,
        generators=generators,
        max_num_logprobs=0,
        no_penalties=True,
        prompt_token_ids=None,
        frequency_penalties=torch.empty(0, device="cuda"),
        presence_penalties=torch.empty(0, device="cuda"),
        repetition_penalties=torch.empty(0, device="cuda"),
        output_token_ids=[[] for _ in range(rows)],
        allowed_token_ids_mask=allowed_mask,
        bad_words_token_ids={},
        logitsprocs=LogitsProcessors(),
    )


def _publish(hidden, weight, *, start=0):
    from rl_engine.integrations.common.linear_logp import publish_rollout_linear_logp_context

    publish_rollout_linear_logp_context(
        hidden,
        weight,
        None,
        tp_group=dist.group.WORLD,
        vocab_start_index=start,
        global_vocab_size=weight.size(0),
        real_vocab_size=weight.size(0),
    )


def _meg_request(hidden, weight, logits, tokens):
    return NS(
        target_ids=tokens,
        logits=logits,
        tensor_parallel_group=dist.group.WORLD,
        token_layout=NS(world_size=1, rank=0, layout="single"),
        context=NS(
            hidden=hidden,
            projection=NS(weight=weight, bias=None),
            vocab_partition=NS(local_start=0, padded_size=VOCAB, real_size=VOCAB),
            reuse_local_logits=True,
            local_logits=logits,
        ),
    )


def _lm_head_class(weight):
    class OutputProjection:
        gather_output = False
        skip_bias_add = False
        bias = None
        tp_group = dist.group.WORLD

        def __init__(self):
            self.weight = weight

        def forward(self, hidden, *args, **kwargs):
            return torch.nn.functional.linear(hidden, self.weight), None

    return OutputProjection


def _lm_head_embedding_class():
    class Embedding:
        def process_weights_after_loading(self, layer):
            return None

        def apply(self, layer, hidden, bias=None):
            return torch.nn.functional.linear(hidden, layer.weight, bias)

    return Embedding


def _baseline_main(worktree, output, rendezvous):
    import rl_engine
    from rl_engine.backends.extension import _C
    from rl_engine.integrations.engines.rollout.vllm.adapter import VllmIntegration
    from rl_engine.integrations.engines.train.megatron.adapter import MegatronIntegration
    from rl_engine.runtime.plan import IntegrationPlan

    assert Path(rl_engine.__file__).resolve().is_relative_to(worktree)
    assert _C is not None
    dist.init_process_group("nccl", init_method=f"file://{rendezvous}", rank=0, world_size=1)
    try:
        with torch.no_grad():
            plan = IntegrationPlan.from_case_ids(attention="R/R", ffn="R/R", logp="R/R")
            results = {}
            for rows, seed in PARITY_CASES:
                for framework, adapter in (
                    ("megatron", MegatronIntegration),
                    ("vllm", VllmIntegration),
                ):
                    for reference in (False, True):
                        with pytest.MonkeyPatch.context() as patch:
                            results[framework, rows, seed, reference] = _legacy_score(
                                framework,
                                adapter(plan, rl_kernel_operators={}),
                                rows,
                                seed,
                                patch,
                                reference_rope=reference,
                            )
            torch.save(results, output)
    finally:
        dist.destroy_process_group()


def _legacy_score(framework, integration, rows, seed, patch, *, reference_rope):
    hidden, weight, rand = _fixed_inputs(rows, seed)
    qkv, finish = _decoder_block(
        framework,
        {"G1", "G2", "G3", "G5"},
        integration,
        hidden,
        rand,
        patch,
        reference_rope=reference_rope,
    )
    return _exercise_logp(
        framework, integration, finish(*qkv), weight, patch, tokens=_fixed_tokens(rows)
    )[1]


def _bits(values):
    return values.detach().float().flatten().contiguous().cpu().view(torch.int32)


@pytest.fixture(scope="module")
def sm90_device():
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        pytest.skip("requires one visible NVIDIA SM90 GPU")
    if torch.version.hip is not None or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("requires NVIDIA SM90")
    pytest.importorskip("vllm")


@pytest.fixture(scope="module")
def sm90(sm90_device, tmp_path_factory):
    from rl_engine.backends.extension import _C

    if _C is None or not hasattr(_C, "linear_logp_local_bf16_forward"):
        pytest.skip("requires the SM90 RL-Kernel extension")
    if not dist.is_nccl_available():
        pytest.skip("requires NCCL")
    pytest.importorskip("megatron.core")
    run_dir = tmp_path_factory.mktemp("issue872-sm90")
    dist.init_process_group("nccl", init_method=f"file://{run_dir / 'nccl'}", rank=0, world_size=1)
    try:
        yield run_dir
    finally:
        dist.destroy_process_group()


@pytest.fixture(scope="module")
def independent_baseline(sm90):
    from rl_engine.backends.extension import _C

    repo = Path(__file__).resolve().parents[3]
    worktree = sm90 / "baseline"
    output = sm90 / "baseline.pt"

    def git(*args, cwd=repo):
        return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()

    target = os.getenv("RL_KERNEL_GROUP_BASELINE", "upstream/areal-dev")
    try:
        base = git("merge-base", "HEAD", target)
    except subprocess.CalledProcessError:
        pytest.skip("fetch areal-dev or set RL_KERNEL_GROUP_BASELINE to its local revision")
    assert base != git("rev-parse", "HEAD"), "parity requires an independent base revision"
    assert not git("diff", "--name-only", base, "HEAD", "--", "csrc", "build_tools")
    git("worktree", "add", "--detach", str(worktree), base)
    extension = worktree / "rl_engine" / Path(_C.__file__).name
    try:
        extension.symlink_to(Path(_C.__file__).resolve())
        assert git("rev-parse", "HEAD", cwd=worktree) == base
        assert git("status", "--porcelain", cwd=worktree) == ""
        env = dict(os.environ, PYTHONPATH=str(worktree), PYTHONDONTWRITEBYTECODE="1")
        env["RL_KERNEL_MODE"] = "strict"
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                str(worktree),
                str(output),
                str(sm90 / "baseline-nccl"),
            ],
            check=True,
            cwd=worktree,
            env=env,
            timeout=180,
        )
        assert git("status", "--porcelain", cwd=worktree) == ""
        return torch.load(output, weights_only=True)
    finally:
        extension.unlink(missing_ok=True)
        git("worktree", "remove", str(worktree))


class _MegatronLinear:
    input_is_parallel = True
    skip_bias_add = False
    tp_group = None
    bias = None

    def __init__(self, weight):
        self.weight = weight

    def _forward_impl(self, hidden, weight, **kwargs):
        return torch.nn.functional.linear(hidden, weight, kwargs.get("bias"))

    def forward(self, hidden):
        return self._forward_impl(hidden, self.weight), None


def _decoder_block(
    framework,
    selected,
    integration,
    hidden,
    rand,
    monkeypatch,
    *,
    reference_rope=False,
    partial_rope=False,
):
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.rotary_embedding import RotaryEmbedding

    from rl_engine.integrations.engines.rollout.vllm import operators as vops
    from rl_engine.integrations.engines.rollout.vllm import runtime as vrun
    from rl_engine.integrations.engines.train.megatron import operators as mops
    from rl_engine.integrations.engines.train.megatron import runtime as mrun

    grouped = getattr(integration.plan, "uses_group_routing", False)
    route = {"integration": integration} if grouped else {}
    collective = dict(route, deterministic_collectives="G5" in selected) if grouped else {}
    norm_gate = dict(collective, use_strict_norm="G1" in selected) if grouped else {}
    train = framework == "megatron"
    monkeypatch.setattr(vops, "_vllm_tp_coordinates", lambda: (1, 0, None))
    state = NS(
        get_context_parallel_world_size=lambda: 1,
        get_context_parallel_rank=lambda: 0,
        get_tensor_model_parallel_world_size=lambda: 1,
        get_tensor_model_parallel_rank=lambda: 0,
    )
    monkeypatch.setattr(mops, "_megatron_parallel_state", lambda: state)
    if grouped:
        monkeypatch.setattr(vrun, "_vllm_cp_world", lambda: 1)
        monkeypatch.setattr(vops, "_vllm_cp_world", lambda: 1)
        monkeypatch.setattr(mrun, "_cp_world_size", lambda: 1)
        monkeypatch.setattr(vrun, "_RLK_O_PROJ_COLLECTIVE_BACKEND", None)

    class Norm:
        has_weight = True
        variance_size_override = None
        variance_epsilon = eps = 1e-6
        weight = 1 + rand(HIDDEN)

        def forward(self, x):
            return torch.nn.functional.rms_norm(x, (HIDDEN,), self.weight, self.eps)

        def forward_native(self, x, residual=None):
            return self.forward(x)

    class Rotary(RotaryEmbedding):
        pass

    class LinearMethod:
        def apply(self, layer, x, bias=None):
            return torch.nn.functional.linear(x, layer.weight, bias)

    class RolloutRow:
        tp_size = 1
        quant_method = LinearMethod()

        def forward(self, x):
            return self.quant_method.apply(self, x), None

    class RolloutAttention:
        def __init__(self, qkv, output):
            self.qkv_proj = NS(weight=qkv, tp_size=1)
            self.o_proj = RolloutRow()
            self.o_proj.weight = output

    class MegatronLinear(_MegatronLinear):
        pass

    class TrainAttention:
        def __init__(self, qkv, output):
            self.linear_qkv = MegatronLinear(qkv)
            self.linear_proj = MegatronLinear(output)

    if train:
        if "G1" in selected:
            mrun._patch_strict_te_rms_norm(Norm, **route)
            attention_module = importlib.import_module("megatron.core.transformer.attention")
            if grouped:
                monkeypatch.setattr(
                    attention_module, "apply_rotary_pos_emb", attention_module.apply_rotary_pos_emb
                )
                mrun._patch_strict_rocm_rope(integration)
                delattr(attention_module, mrun._STRICT_ROCM_ROPE_PATCH_MARKER)
        if "G2" in selected:
            mrun._patch_strict_attention_projections(
                self_attention_cls=TrainAttention,
                column_linear_cls=MegatronLinear,
                row_linear_cls=MegatronLinear,
                **norm_gate,
            )
        model = TrainAttention(rand(3 * HIDDEN, HIDDEN), rand(HIDDEN, HIDDEN))
        norm = Norm().forward
        qkv_project = lambda x: model.linear_qkv.forward(x)[0]  # noqa: E731
        o_project = lambda x: model.linear_proj.forward(x)[0]  # noqa: E731
    else:
        if "G1" in selected or "G2" in selected:
            vrun._patch_qwen3_strict_model(
                rms_norm_cls=Norm,
                rotary_cls=Rotary,
                linear_method_cls=LinearMethod,
                attention_cls=RolloutAttention,
                row_parallel_cls=RolloutRow,
                **(dict(norm_gate, use_strict_projections="G2" in selected) if grouped else {}),
            )
        model = RolloutAttention(rand(3 * HIDDEN, HIDDEN), rand(HIDDEN, HIDDEN))
        norm = Norm().forward_cuda if "G1" in selected else Norm().forward_native
        qkv_project = lambda x: LinearMethod().apply(model.qkv_proj, x)  # noqa: E731
        o_project = lambda x: model.o_proj.forward(x)[0]  # noqa: E731

    rows = hidden.size(0)
    normalized = norm(hidden) if "G1" in selected else hidden
    qkv = qkv_project(normalized)
    query, key, value = (x.contiguous().reshape(rows, 1, HIDDEN) for x in qkv.chunk(3, dim=-1))
    if "G1" in selected:
        positions = torch.arange(rows, device="cuda")
        base = 10000.0
        dim = HIDDEN // 2 if partial_rope else HIDDEN
        if reference_rope:
            # Independent upstream kernel and legacy block, bypassing both
            # adapters. One head per token gives an unambiguous [S,D] oracle.
            from rl_engine.backends.cuda.rope import RoPESM90Op

            op = RoPESM90Op()
            query, key = (op(x[:, 0], positions, theta=base).unsqueeze(1) for x in (query, key))
        elif train:
            rotary_dim = torch.arange(0, dim, 2, device="cuda", dtype=torch.float32)
            angles = positions.float()[:, None] * (1.0 / (base ** (rotary_dim[None, :] / dim)))
            freqs = torch.cat((angles, angles), dim=-1)[:, None, None, :]
            config = NS(
                apply_rope_fusion=False, rotary_interleaved=False, multi_latent_attention=False
            )
            rope_group = NS(size=lambda: 1, rank=lambda: 0)
            query, key = (
                attention_module.apply_rotary_pos_emb(
                    x.unsqueeze(1), freqs, config, cp_group=rope_group
                ).squeeze(1)
                for x in (query, key)
            )
        else:
            with set_current_vllm_config(VllmConfig()):
                rope = Rotary(HIDDEN, dim, rows, base, True, torch.bfloat16).cuda()
            query, key = rope.forward_cuda(positions, query.flatten(1), key.flatten(1))
            query, key = query.unsqueeze(1), key.unsqueeze(1)

    def native(*_):
        raise AssertionError("native operator executed")

    if "G3" in selected:
        operator = mops.MegatronAttentionOperator() if train else vops.VllmAttentionOperator()
        integration.install_operator("attention", operator)
        integration.record_installed_hook("attention", f"{type(operator).__name__}.__call__")

    gate_up, down = rand(2 * HIDDEN, HIDDEN), rand(HIDDEN, HIDDEN)
    if "G2" in selected:
        if train:

            class MLP:
                config = NS(add_bias_linear=False, gated_linear_unit=True, sequence_parallel=False)
                linear_fc1 = NS(weight=gate_up)
                linear_fc2 = NS(weight=down)
                tp_group = None
                forward = native

            integration.install_operator("ffn", mops.MegatronFFNOperator(**norm_gate))
            mrun._patch_forward(MLP, integration=integration, module="ffn")
            integration.record_installed_hook("ffn", "MLP.forward")
            if grouped and "G5" in selected:
                integration.record_group_hook(mrun.G5, "ffn_collective", "MLP.forward")
            mlp = MLP()

            def ffn(x):
                return mlp.forward(x)[0]

        else:
            from vllm.model_executor.models import qwen2

            class MLP:
                gate_up_proj = NS(weight=gate_up)
                down_proj = NS(weight=down)
                forward = native

            monkeypatch.setattr(qwen2, "Qwen2MLP", MLP)
            vrun._patch_qwen_ffn(integration)
            ffn = MLP().forward

    def finish(q, k, v, *, zero_ffn=False):
        if "G3" in selected:
            if train:
                args = (NS(), q.unsqueeze(1), k.unsqueeze(1), v.unsqueeze(1), None)
            else:
                cache = torch.zeros((2, 1, 16, 1, HIDDEN), device=v.device, dtype=v.dtype)
                cache[0, 0, :rows] = k
                cache[1, 0, :rows] = v
                metadata = NS(
                    block_table=torch.tensor([[0]], device="cuda", dtype=torch.int32),
                    query_start_loc=torch.tensor([0, rows], device="cuda", dtype=torch.int32),
                    seq_lens=torch.tensor([rows], device="cuda", dtype=torch.int32),
                    num_actual_tokens=rows,
                    max_seq_len=rows,
                )
                impl = NS(head_size=HIDDEN, num_heads=1, num_kv_heads=1, scale=HIDDEN**-0.5)
                args = (impl, object(), q, k, v, cache, metadata)
            attn_output = integration.execute("attention", native, *args).reshape_as(hidden)
        else:
            attn_output = v.reshape_as(hidden)
        projected = o_project(attn_output)
        residual = hidden + projected
        ffn_input = norm(residual) if "G1" in selected else residual
        if "G2" not in selected:
            return ffn_input
        ffn_output = ffn(ffn_input)
        return residual + (torch.zeros_like(ffn_output) if zero_ffn else ffn_output)

    return (query, key, value), finish


def _fixed_tokens(rows):
    return torch.tensor([8, 72, 87, 200], device="cuda").repeat((rows + 3) // 4)[:rows]


def _unexpected_native(*_):
    raise AssertionError("native logp executed")


def _exercise_logp(framework, integration, hidden, weight, monkeypatch, *, tokens=None):
    from vllm.v1.sample.sampler import Sampler

    from rl_engine.integrations.common.linear_logp import LinearLogpWrapper
    from rl_engine.integrations.engines.rollout.vllm import operators as vops
    from rl_engine.integrations.engines.rollout.vllm import runtime as vrun
    from rl_engine.integrations.engines.train.megatron import operators as mops
    from rl_engine.integrations.engines.train.megatron import runtime as mrun
    from rl_engine.integrations.orchestrators.vime.providers.linear_logp_provider import (
        _provider_impl,
    )

    grouped = getattr(integration.plan, "uses_group_routing", False)
    g5 = not grouped or integration.plan.group_enabled("G5")
    route = {"integration": integration} if grouped else {}
    collective = dict(route, deterministic_collectives=g5) if grouped else {}
    linear_logp = {"deterministic_collectives": g5} if grouped else {}
    if grouped and g5:
        integration.record_group_hook(mrun.G5, "logp_collective", "vocab collective")
    integration.record_installed_hook("logp", f"{framework}.selected_logp")
    if framework == "megatron":
        output_cls = _lm_head_class(weight)
        mrun._patch_strict_logp_output_layer(output_cls, **collective)
        logits, _ = output_cls().forward(hidden)
        if tokens is None:
            tokens = logits.argmax(dim=1)
        operator = mops.MegatronLogpOperator(
            _provider_impl,
            linear_logp=LinearLogpWrapper(**linear_logp),
            **(dict(route, group_routing=True) if grouped else {}),
        )
        integration.install_operator("logp", operator)
        request = _meg_request(hidden, weight, logits, tokens)
        return tokens.cpu(), _bits(integration.execute("logp", _unexpected_native, request).logp)
    embedding_cls = _lm_head_embedding_class()
    vrun._patch_strict_lm_head_linear(linear_method_cls=embedding_cls, **route)
    layer = NS(weight=weight, **{vrun._STRICT_PROJECTION_MARKER: "lm_head"})
    logits = embedding_cls().apply(layer, hidden)
    if grouped:
        monkeypatch.setattr(vops, "_vllm_cp_world", lambda: 1)
    operator = vops.VllmLogpOperator(Sampler.forward, strict_linear_logp=True, **collective)
    _publish(hidden, weight)
    args = (Sampler(), logits, _sampling_metadata(tokens=tokens))
    if grouped:
        output = operator(*args)
    else:
        integration.install_operator("logp", operator)
        output = integration.execute("logp", Sampler.forward, *args)
    sampled_tokens = output.sampled_token_ids.flatten().long()
    if tokens is not None:
        torch.testing.assert_close(sampled_tokens, tokens, rtol=0, atol=0)
    return sampled_tokens.cpu(), _bits(output.logprobs_tensors.logprobs[:, 0])


def _prompt_score(integration, hidden, weight):
    """Exercise the Task 12 prompt hook with a single scheduled chunk."""
    from vllm.v1.sample.sampler import Sampler

    from rl_engine.integrations.engines.rollout.vllm import operators as vops
    from rl_engine.integrations.engines.rollout.vllm import runtime as vrun
    from rl_engine.validation.ablation.engines.vllm_worker import install_prompt_logprobs_hook

    embedding = _lm_head_embedding_class()
    vrun._patch_strict_lm_head_linear(linear_method_cls=embedding, integration=integration)
    layer = NS(weight=weight, **{vrun._STRICT_PROJECTION_MARKER: "lm_head"})
    integration.record_installed_hook("logp", "vllm.prompt_selected_logp")
    integration.install_operator(
        "logp",
        vops.VllmLogpOperator(
            Sampler.forward,
            strict_linear_logp=True,
            integration=integration,
            deterministic_collectives=False,
        ),
    )

    def compute_logits(x):
        logits = embedding().apply(layer, x)
        _publish(x, weight)
        return logits

    class Runner:
        num_prompt_logprobs = {"request": 0}
        model = NS(compute_logits=compute_logits)
        sampler = Sampler()

        def _get_prompt_logprobs_dict(self, x, scheduled):
            logits = self.model.compute_logits(x)
            logprobs = self.sampler.compute_logprobs(logits)
            return self.sampler.gather_logprobs(logprobs, 0, _fixed_tokens(scheduled["request"]))

    with install_prompt_logprobs_hook(
        integration=integration,
        logp_impl="rl_kernel",
        temperature=1.0,
        expected_active_tokens=ROWS,
        runner_cls=Runner,
    ) as evidence:
        Runner()._get_prompt_logprobs_dict(hidden, {"request": ROWS})
    return evidence


@pytest.mark.parametrize("framework", ["megatron", "vllm"])
@pytest.mark.parametrize(
    "case_id", ["only-G1", "dense-no-g5", "no-G5-no-G2", "no-G5-no-G3", "no-G5-no-G4"]
)
@torch.no_grad()
def test_task12_g1_strict_readback(
    sm90, tmp_path, monkeypatch, framework, case_id, record_property
):
    from rl_engine.integrations.common.runtime import FrameworkOperatorIntegration
    from rl_engine.runtime.plan import IntegrationPlan
    from rl_engine.validation.ablation.engines.worker_io import persist_integration_readback
    from rl_engine.validation.ablation.readback import ReadbackCollector
    from rl_engine.validation.ablation.selection import build_default_matrix
    from rl_engine.validation.cross_config.schema import ScoreSide

    cases = {case.case_id: case.selection for case in build_default_matrix(include_g5=False)}
    selection = cases[case_id]
    selected = set(selection.enabled_groups())
    side = ScoreSide.TRAINING if framework == "megatron" else ScoreSide.ROLLOUT
    plan = (
        IntegrationPlan.from_mode("relaxed", preset=selection.preset)
        if selection.preset
        else IntegrationPlan.from_groups(selected)
    )
    integration = FrameworkOperatorIntegration(
        framework=framework,
        target=side.value,
        plan=plan,
        rl_kernel_operators={},
    )
    hidden, weight, rand = _fixed_inputs()
    qkv, finish = _decoder_block(framework, selected, integration, hidden, rand, monkeypatch)
    output = finish(*qkv)
    prompt = None
    if "G4" in selected:
        if framework == "vllm":
            prompt = _prompt_score(integration, output, weight)
        else:
            _exercise_logp(framework, integration, output, weight, monkeypatch)
    integration.assert_groups_ready()
    _assert_sm90_rope(integration.readback(), framework)
    monkeypatch.setenv("RL_KERNEL_READBACK_DIR", str(tmp_path))
    assert persist_integration_readback(integration)
    (path,) = tmp_path.glob("*.json")
    persisted = json.loads(path.read_text())
    _assert_sm90_rope(persisted, framework)
    evidence = ReadbackCollector().collect(
        tmp_path,
        side=side,
        selection=selection,
        require_strict=True,
        prompt_logp_evidence=prompt,
        expected_active_tokens=ROWS,
    )
    assert evidence.valid and not evidence.fallback_detected and not evidence.deviated_from_preset
    record_property("readback_valid", evidence.valid)
    record_property("fallback_detected", evidence.fallback_detected)
    rope = persisted["groups"]["G1"]["subpaths"]["rope"]
    record_property("rope_backend", rope["actual_backend"])
    record_property("rope_calls", rope["call_count"])
    record_property("rope_subpath", json.dumps(rope, sort_keys=True))


@pytest.mark.parametrize("framework", ["megatron", "vllm"])
@pytest.mark.parametrize("group", ["G1", "G2", "G3", "G4"])
@torch.no_grad()
def test_independent_gpu_groups(sm90, monkeypatch, group, framework):
    from rl_engine.integrations.common.runtime import FrameworkOperatorIntegration
    from rl_engine.runtime.plan import IntegrationPlan

    plan = IntegrationPlan.from_groups(group)
    integration = FrameworkOperatorIntegration(
        framework=framework,
        target="training" if framework == "megatron" else "rollout",
        plan=plan,
        rl_kernel_operators={},
    )
    hidden, weight, rand = _fixed_inputs()
    qkv, finish = _decoder_block(framework, {group}, integration, hidden, rand, monkeypatch)
    assert finish(*qkv).shape == hidden.shape
    if group == "G4":
        _exercise_logp(framework, integration, hidden, weight, monkeypatch)
    integration.assert_groups_ready()
    payload = integration.readback()
    assert not payload["deviated_from_preset"]
    if group == "G1":
        _assert_sm90_rope(payload, framework)
    assert all(
        group == name or item["actual_backend"] == "unobserved"
        for name, item in payload["groups"].items()
    )


def _assert_sm90_rope(payload, framework):
    rope = payload["groups"]["G1"]["subpaths"]["rope"]
    assert rope["actual_backend"] == "rlkernel.rope.aligned.v1"
    assert rope["fallback"] is False and rope["fallback_reason"] is None
    hook = (
        "megatron.core.transformer.attention.apply_rotary_pos_emb"
        if framework == "megatron"
        else "vllm.RotaryEmbedding.forward_cuda"
    )
    assert rope["installed_hooks"] == [hook]
    assert rope["call_count"] == (2 if framework == "megatron" else 1)
    assert not payload["deviated_from_preset"]


@pytest.mark.parametrize("framework", ["megatron", "vllm"])
@torch.no_grad()
def test_strict_sm90_decoder(sm90, monkeypatch, framework):
    from rl_engine.integrations.common.runtime import FrameworkOperatorIntegration
    from rl_engine.runtime.plan import IntegrationPlan

    integration = FrameworkOperatorIntegration(
        framework=framework,
        target="training" if framework == "megatron" else "rollout",
        plan=IntegrationPlan.from_mode("strict"),
        rl_kernel_operators={},
    )
    hidden, weight, rand = _fixed_inputs()
    qkv, finish = _decoder_block(
        framework, {"G1", "G2", "G3", "G5"}, integration, hidden, rand, monkeypatch
    )
    _exercise_logp(framework, integration, finish(*qkv), weight, monkeypatch)
    integration.assert_strict_ready()
    _assert_sm90_rope(integration.readback(), framework)


@pytest.mark.parametrize("framework", ["megatron", "vllm"])
@torch.no_grad()
def test_cuda_strict_rejects_partial_rope(sm90, monkeypatch, framework):
    from rl_engine.integrations.common.runtime import FrameworkOperatorIntegration
    from rl_engine.runtime.plan import IntegrationPlan

    integration = FrameworkOperatorIntegration(
        framework=framework,
        target="training" if framework == "megatron" else "rollout",
        plan=IntegrationPlan.from_mode("strict"),
        rl_kernel_operators={},
    )
    hidden, _, rand = _fixed_inputs()
    with pytest.raises(RuntimeError, match="G1.rope strict route: CUDA RoPE"):
        _decoder_block(
            framework,
            {"G1", "G2", "G3", "G5"},
            integration,
            hidden,
            rand,
            monkeypatch,
            partial_rope=True,
        )
    rope = integration.readback()["groups"]["G1"]["subpaths"]["rope"]
    assert rope["fallback"] and rope["call_count"] == 0
    assert rope["actual_backend"] == "unobserved"
    with pytest.raises(RuntimeError, match="G1.rope"):
        integration.assert_groups_ready()


@pytest.mark.parametrize("framework", ["megatron", "vllm"])
@torch.no_grad()
def test_single_rank_g5_noop(sm90, monkeypatch, framework):
    from rl_engine.integrations.common.runtime import FrameworkOperatorIntegration
    from rl_engine.runtime.plan import IntegrationPlan

    integration = FrameworkOperatorIntegration(
        framework=framework,
        target="training" if framework == "megatron" else "rollout",
        plan=IntegrationPlan.from_groups("G2,G3,G4,G5"),
        rl_kernel_operators={},
    )
    hidden, weight, rand = _fixed_inputs()
    qkv, finish = _decoder_block(
        framework, {"G2", "G3", "G5"}, integration, hidden, rand, monkeypatch
    )
    _exercise_logp(framework, integration, finish(*qkv), weight, monkeypatch)
    integration.assert_groups_ready()
    g5 = integration.readback()["groups"]["G5"]
    assert (g5["actual_backend"], g5["call_count"], g5["tp_world"], g5["cp_world"]) == (
        "none",
        0,
        1,
        1,
    )
    assert not integration.readback()["deviated_from_preset"]


def _assert_bitwise(actual, expected):
    mismatches = int((actual != expected).sum())
    assert mismatches == 0, f"{mismatches} selected logp bit-pattern mismatches"


@pytest.mark.parametrize("packed", [False, True])
def test_sm90_gqa_rotations_and_gradients(sm90, packed):
    from rl_engine.integrations.common.rope import sm90_rope_operator
    from rl_engine.integrations.engines.rollout.vllm.runtime import _sm90_rotary_embedding
    from rl_engine.integrations.engines.train.megatron.runtime import _sm90_megatron_rope

    op = sm90_rope_operator()
    assert op is not None
    _, _, rand = _fixed_inputs()
    rotary = NS(head_size=HIDDEN, rotary_dim=HIDDEN, base=1_000_000.0)
    table_pos = torch.tensor([0, 1, 2, 3] if packed else [4, 7, 9, 13], device="cuda")
    positions = table_pos if not packed else table_pos[[0, 1, 2, 0, 1, 2, 3]]
    cu = torch.tensor([0, 3, 7], device="cuda", dtype=torch.int32) if packed else None
    inv = 1.0 / (rotary.base ** (torch.arange(0, HIDDEN, 2, device="cuda").float() / HIDDEN))
    angles = torch.outer(table_pos.float(), inv)
    freqs = angles.repeat(1, 2)[:, None, None, :]
    inputs = tuple(rand(positions.numel(), h * HIDDEN).requires_grad_() for h in (4, 2))
    outputs = _sm90_rotary_embedding(op, rotary, positions, *inputs)
    for value, rollout in zip(inputs, outputs, strict=True):
        x = value.view(value.size(0), -1, HIDDEN)
        train = _sm90_megatron_rope(op, x if packed else x.unsqueeze(1), freqs, cu, None)
        train = train.reshape_as(value)
        assert torch.equal(train, rollout)
        grad = rand(*value.shape)
        dx = torch.autograd.grad(train, value, grad)[0]
        ref_angles = torch.outer(positions.float(), inv)
        shape = (positions.numel(), 1, -1)
        cos, sin = ref_angles.cos().view(shape), ref_angles.sin().view(shape)
        left, right = grad.view_as(x).float().chunk(2, dim=-1)
        reference = torch.cat((left * cos + right * sin, right * cos - left * sin), dim=-1)
        torch.testing.assert_close(dx.float(), reference.reshape_as(dx), rtol=0.004, atol=1e-6)


@pytest.mark.parametrize("exact", [False, True])
@pytest.mark.parametrize("max_seqlen", [None, 4])
def test_sm90_packed_rope_clamps_masked_tail(sm90, exact, max_seqlen):
    from rl_engine.integrations.common.rope import sm90_rope_operator
    from rl_engine.integrations.engines.train.megatron.runtime import _sm90_megatron_rope

    op = sm90_rope_operator()
    _, _, rand = _fixed_inputs()
    x = rand(9, 2, HIDDEN)
    cu = torch.tensor([0, 3, 7], device="cuda", dtype=torch.int32)
    angles = rand(7 if exact else 4, HIDDEN // 2).float()
    freqs = angles.repeat(1, 2)[:, None, None, :]
    output = _sm90_megatron_rope(op, x, freqs, cu, None, max_seqlen=max_seqlen)
    positions = [0, 1, 2, 3, 4, 5, 6, 6, 6] if exact else [0, 1, 2, 0, 1, 2, 3, 3, 3]
    expected = op.forward_from_freqs(x.transpose(0, 1), angles[positions])
    assert torch.equal(output, expected.transpose(0, 1))


@pytest.mark.parametrize(("rows", "seed"), PARITY_CASES)
@torch.no_grad()
def test_legacy_native_rope_unchanged(sm90, independent_baseline, monkeypatch, rows, seed):
    from rl_engine.integrations.engines.rollout.vllm.adapter import VllmIntegration
    from rl_engine.integrations.engines.train.megatron.adapter import MegatronIntegration
    from rl_engine.runtime.plan import IntegrationPlan

    plan = IntegrationPlan.from_case_ids(attention="R/R", ffn="R/R", logp="R/R")
    for framework, adapter in (("megatron", MegatronIntegration), ("vllm", VllmIntegration)):
        with monkeypatch.context() as patch:
            result = _legacy_score(
                framework,
                adapter(plan, rl_kernel_operators={}),
                rows,
                seed,
                patch,
                reference_rope=False,
            )
            _assert_bitwise(result, independent_baseline[framework, rows, seed, False])


@pytest.mark.parametrize(("rows", "seed"), PARITY_CASES)
@torch.no_grad()
def test_chained_decoder_block_bitwise_parity(
    sm90, independent_baseline, monkeypatch, rows, seed, record_property
):
    from rl_engine.integrations.common.runtime import FrameworkOperatorIntegration
    from rl_engine.runtime.plan import IntegrationPlan

    megatron_logp = megatron_qkv = None
    for framework in ("megatron", "vllm"):
        with monkeypatch.context() as patch:
            integration = FrameworkOperatorIntegration(
                framework=framework,
                target="training" if framework == "megatron" else "rollout",
                plan=IntegrationPlan.from_mode("relaxed", preset="dense-no-g5"),
                rl_kernel_operators={},
            )
            hidden, weight, rand = _fixed_inputs(rows, seed)
            qkv, finish = _decoder_block(
                framework, {"G1", "G2", "G3"}, integration, hidden, rand, patch
            )
            score = partial(
                _exercise_logp,
                framework,
                integration,
                weight=weight,
                monkeypatch=patch,
                tokens=_fixed_tokens(rows),
            )

            _, logp = score(finish(*qkv))
            record_property(f"{framework}_logp_bits", ",".join(map(str, logp.tolist())))
            _assert_bitwise(logp, independent_baseline[framework, rows, seed, True])
            integration.assert_groups_ready()
            _assert_sm90_rope(integration.readback(), framework)
            if framework == "megatron":
                megatron_qkv, megatron_logp = qkv, logp
            else:
                record_property("sm90_rope_mismatches", int((logp != megatron_logp).sum()))
                _assert_bitwise(logp, megatron_logp)
                for actual, expected in zip(qkv, megatron_qkv, strict=True):
                    _assert_bitwise(_bits(actual), _bits(expected))
                with pytest.raises(AssertionError, match="bit-pattern mismatches"):
                    _assert_bitwise(score(finish(*qkv, zero_ffn=True))[1], megatron_logp)


@pytest.mark.parametrize("mode", ["strict", "relaxed"])
@pytest.mark.parametrize("stage", ["pre", "post"])
@torch.no_grad()
def test_real_vllm_sampler_fallback(sm90, monkeypatch, mode, stage):
    from vllm.v1.sample.sampler import Sampler

    from rl_engine.integrations.common.runtime import (
        FrameworkOperatorIntegration,
        UnsupportedGroupPath,
    )
    from rl_engine.integrations.engines.rollout.vllm.operators import VllmLogpOperator
    from rl_engine.runtime.plan import IntegrationPlan

    hidden, weight, rand = _fixed_inputs()
    logits = rand(ROWS, VOCAB)
    sampler = Sampler()
    plan = (
        IntegrationPlan.from_mode(mode) if mode == "strict" else IntegrationPlan.from_groups("G4")
    )
    for seed in range(32):
        integration = FrameworkOperatorIntegration(
            framework="vllm",
            target="rollout",
            plan=plan,
            rl_kernel_operators={},
        )
        native_metadata = _sampling_metadata(greedy=False, seed=seed)
        expected = sampler.forward(logits.clone(), native_metadata)
        native_results = []

        def native(*args, native_results=native_results, **kwargs):
            result = Sampler.forward(*args, **kwargs)
            native_results.append(result)
            return result

        operator = VllmLogpOperator(native, strict_linear_logp=True, integration=integration)

        def unsupported(*args, **kwargs):
            raise UnsupportedGroupPath("injected unsupported scorer contract")

        if stage == "post":
            monkeypatch.setattr(operator._linear_logp, "from_local_logits", unsupported)
        metadata = _sampling_metadata(greedy=False, seed=seed)
        _publish(hidden, weight, start=1 if stage == "pre" else 0)
        if mode == "strict":
            with pytest.raises(RuntimeError, match="rank-ordered TP shards|injected"):
                operator(sampler, logits.clone(), metadata)
            assert len(native_results) == (0 if stage == "pre" else 1)
        else:
            result = operator(sampler, logits.clone(), metadata)
            assert len(native_results) == 1 and result is native_results[0]
            assert torch.equal(result.sampled_token_ids, expected.sampled_token_ids)
            assert torch.equal(
                _bits(result.logprobs_tensors.logprobs), _bits(expected.logprobs_tensors.logprobs)
            )
            for index, generator in metadata.generators.items():
                assert torch.equal(
                    torch.rand(8, device="cuda", generator=generator),
                    torch.rand(8, device="cuda", generator=native_metadata.generators[index]),
                )
        readback = integration.readback()
        assert readback["groups"]["G4"]["subpaths"]["selected_logp"]["fallback"]
        assert readback["deviated_from_preset"] == (mode == "relaxed")


def test_inductor_fullgraph_strict_provenance_failure(sm90):
    from rl_engine.integrations.common.runtime import FrameworkOperatorIntegration
    from rl_engine.runtime.plan import IntegrationPlan

    def selected(x):
        return x.square()

    selected.provenance = {"fallback": True, "actual_backend": "vllm.production.attention"}
    integration = FrameworkOperatorIntegration(
        framework="vllm",
        target="rollout",
        plan=IntegrationPlan.from_mode("strict"),
        rl_kernel_operators={"attention": selected},
    )

    def forward(x):
        return integration.execute("attention", None, x) + 1

    compiled = torch.compile(forward, fullgraph=True, backend="inductor")
    with pytest.raises(RuntimeError, match="operator reported fallback to vllm.production"):
        compiled(torch.ones(ROWS, HIDDEN, device="cuda"))
    assert integration.readback()["groups"]["G3"]["subpaths"]["attention_core"]["fallback"]


@pytest.mark.parametrize("backend", ["eager", "inductor"])
@torch.no_grad()
def test_fullgraph_real_vllm_rmsnorm_relaxed_fallback(sm90_device, backend):
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.layernorm import RMSNorm

    from rl_engine.integrations.common.runtime import FrameworkOperatorIntegration
    from rl_engine.integrations.engines.rollout.vllm import runtime as vrun
    from rl_engine.runtime.plan import IntegrationPlan

    class Norm(RMSNorm):
        pass

    integration = FrameworkOperatorIntegration(
        framework="vllm",
        target="rollout",
        plan=IntegrationPlan.from_groups("G1"),
        rl_kernel_operators={},
    )
    vrun._patch_qwen3_strict_model(
        rms_norm_cls=Norm,
        linear_method_cls=NS(apply=None),
        attention_cls=type("Attention", (), {}),
        integration=integration,
        use_strict_projections=False,
        deterministic_collectives=False,
    )
    with set_current_vllm_config(VllmConfig()):
        norm = Norm(HIDDEN, has_weight=False, dtype=torch.bfloat16)
    hidden, _, _ = _fixed_inputs()
    expected = norm.forward_native(hidden)
    compiled = torch.compile(norm, fullgraph=True, backend=backend)
    for count in (1, 2):
        torch.testing.assert_close(compiled(hidden), expected)
        report = integration.readback()
        norm_report = report["groups"]["G1"]["subpaths"]["rmsnorm"]
        assert norm_report["call_count"] == count
        assert norm_report["fallback"] and report["deviated_from_preset"]
        assert norm_report["fallback_reason"] == "strict RMSNorm requires an affine weight"


def _install_vllm_g1(monkeypatch):
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.model_executor.layers.rotary_embedding import RotaryEmbedding

    from rl_engine.integrations.common import state
    from rl_engine.integrations.engines.rollout.vllm import memory
    from rl_engine.integrations.engines.rollout.vllm import runtime as vrun
    from rl_engine.runtime.plan import IntegrationPlan

    monkeypatch.setattr(state, "_ACTIVE", {})
    monkeypatch.setattr(vrun, "set_patch_attribute", partial(monkeypatch.setattr, raising=False))
    monkeypatch.setattr(memory, "set_patch_attribute", partial(monkeypatch.setattr, raising=False))
    integration = vrun.install_vllm_integration(IntegrationPlan.from_groups("G1"))
    # vLLM builds its modules under the target device, where the RoPE table is prepared.
    with set_current_vllm_config(VllmConfig()), torch.device("cuda"):
        norm = RMSNorm(HIDDEN, dtype=torch.bfloat16)
        rope = RotaryEmbedding(HIDDEN, HIDDEN, ROWS, 10000.0, True, torch.bfloat16)
    assert getattr(rope, vrun._SM90_ROPE_COS).shape == (ROWS, HIDDEN // 2)
    return integration, norm, rope


@torch.no_grad()
def test_vllm_dummy_and_capture_cannot_satisfy_g1(sm90, monkeypatch, tmp_path):
    from rl_engine.integrations.engines.rollout.vllm import runtime as vrun
    from rl_engine.validation.ablation.engines.worker_io import persist_integration_readback
    from rl_engine.validation.ablation.readback import ReadbackCollector
    from rl_engine.validation.ablation.selection import GroupSelection

    integration, norm, rope = _install_vllm_g1(monkeypatch)
    hidden, _, _ = _fixed_inputs()
    positions = torch.arange(ROWS, device="cuda")

    def forward():
        normalized = norm(hidden)
        return rope.forward_cuda(positions, normalized.clone(), normalized.clone())

    compiled = torch.compile(forward, backend="eager", fullgraph=True)
    graph = torch.cuda.CUDAGraph()

    def dummy(*, is_profile=False):
        if is_profile:
            forward()
            return compiled()
        with torch.cuda.graph(graph):
            output = compiled()
        graph.replay()
        return output

    runner = NS(_dummy_run=dummy)
    vrun._patch_ffn_dummy_run(NS(model_runner=runner))
    monkeypatch.setenv("RL_KERNEL_READBACK_DIR", str(tmp_path))
    integration.activate_persistence()

    def valid():
        assert persist_integration_readback(integration)
        (path,) = tmp_path.glob("*.json")
        assert (
            json.loads(path.read_text())["groups"]["G1"] == integration.readback()["groups"]["G1"]
        )
        return (
            ReadbackCollector()
            .collect(
                tmp_path,
                side="rollout",
                selection=GroupSelection.from_groups(["G1"]),
                require_strict=True,
                enforce=False,
            )
            .valid
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        runner._dummy_run(is_profile=True)
    torch.cuda.current_stream().wait_stream(stream)
    with pytest.raises(RuntimeError, match="G1.rope unobserved"):
        integration.assert_groups_ready()
    assert not valid()
    runner._dummy_run()
    assert integration.readback()["groups"]["G1"]["call_count"] == 0
    assert not valid()
    for count in (1, 2):
        graph.replay()
        integration.assert_groups_ready()
        assert valid()
        paths = integration.readback()["groups"]["G1"]["subpaths"]
        assert paths["rope"]["call_count"] == paths["rmsnorm"]["call_count"] == count


@torch.no_grad()
def test_fullgraph_installed_vllm_rmsnorm_records_success(sm90, monkeypatch):
    integration, norm, rope = _install_vllm_g1(monkeypatch)
    hidden, _, _ = _fixed_inputs()
    expected = torch.nn.functional.rms_norm(hidden, (HIDDEN,), norm.weight, norm.variance_epsilon)
    compiled = torch.compile(norm, fullgraph=True, backend="inductor")
    for count in (1, 2):
        torch.testing.assert_close(compiled(hidden), expected, rtol=0, atol=0)
        evidence = integration.readback()["groups"]["G1"]["subpaths"]["rmsnorm"]
        assert evidence["call_count"] == count
        assert evidence["actual_backend"] == "rlkernel.rms_norm.strict.v1"
    compiled_rope = torch.compile(rope.forward_cuda, fullgraph=True, backend="inductor")
    positions = torch.arange(ROWS, device="cuda")
    q, k = compiled_rope(positions, hidden.clone(), hidden.clone())
    assert torch.equal(q, k) and not torch.equal(q, hidden)
    _assert_sm90_rope(integration.readback(), "vllm")
    integration.assert_groups_ready()


@torch.no_grad()
def test_inductor_fullgraph_real_vllm_rmsnorm_strict_rejection(sm90_device):
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.layernorm import RMSNorm

    from rl_engine.integrations.common.runtime import FrameworkOperatorIntegration
    from rl_engine.integrations.engines.rollout.vllm import runtime as vrun
    from rl_engine.runtime.plan import IntegrationPlan

    class Norm(RMSNorm):
        pass

    integration = FrameworkOperatorIntegration(
        framework="vllm",
        target="rollout",
        plan=IntegrationPlan.from_mode("strict"),
        rl_kernel_operators={},
    )
    vrun._patch_qwen3_strict_model(
        rms_norm_cls=Norm,
        linear_method_cls=NS(apply=None),
        attention_cls=type("Attention", (), {}),
        integration=integration,
        use_strict_projections=False,
        deterministic_collectives=False,
    )
    with set_current_vllm_config(VllmConfig()):
        norm = Norm(HIDDEN, has_weight=False, dtype=torch.bfloat16)
    hidden, _, _ = _fixed_inputs()
    compiled = torch.compile(lambda x: norm(x) + 1, fullgraph=True, backend="inductor")
    reason = "strict RMSNorm requires an affine weight"
    with pytest.raises(RuntimeError, match=reason):
        compiled(hidden)
    evidence = integration.readback()["groups"]["G1"]["subpaths"]["rmsnorm"]
    assert evidence["fallback"] and evidence["fallback_reason"] == reason
    assert evidence["call_count"] == 0


@torch.no_grad()
def test_cuda_o_proj_stages_then_falls_back_to_native_row(sm90, monkeypatch):
    from unittest.mock import Mock

    from vllm.distributed import parallel_state

    from rl_engine.distributed.algorithms.collectives import DeterministicCollective
    from rl_engine.integrations.common.runtime import FrameworkOperatorIntegration
    from rl_engine.integrations.engines.rollout.vllm import runtime as vrun
    from rl_engine.runtime.plan import IntegrationPlan

    integration = FrameworkOperatorIntegration(
        framework="vllm",
        target="rollout",
        plan=IntegrationPlan.from_groups("G2,G5"),
        rl_kernel_operators={},
    )
    hidden, _, rand = _fixed_inputs()
    weight = rand(HIDDEN, HIDDEN)
    native_reduce = Mock(wraps=dist.all_reduce)

    class Method:
        def apply(self, layer, x, bias=None):
            return torch.nn.functional.linear(x, layer.weight, bias)

    class Row:
        # Model a TP row boundary with a real singleton CUDA collective on one SM90 GPU.
        input_is_parallel = reduce_results = return_bias = True
        tp_size = 2
        tp_rank = 0
        bias = None
        skip_bias_add = False
        quant_method = Method()

        def forward(self, x):
            result = self.quant_method.apply(self, x)
            native_reduce(result)
            return result, None

    class Attention:
        def __init__(self):
            self.qkv_proj = NS(weight=weight, tp_size=2)
            self.o_proj = Row()
            self.o_proj.weight = weight

    staged = Mock(wraps=vrun.deterministic_all_reduce_staged)
    monkeypatch.setattr(vrun, "deterministic_all_reduce_staged", staged)
    monkeypatch.setattr(vrun, "_vllm_cp_world", lambda: 1)
    monkeypatch.setattr(vrun, "_RLK_O_PROJ_COLLECTIVE_BACKEND", None)
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: NS(device_group=dist.group.WORLD))
    monkeypatch.setenv("RL_KERNEL_STRICT_CANONICAL_TP", "2")
    monkeypatch.setenv("RL_KERNEL_VLLM_CUDAGRAPH_MAX_CAPTURE_SIZE", str(ROWS))
    # Direct-output deterministic GEMM uses the no-split-K cuBLASLt contract.
    monkeypatch.setenv("RL_KERNEL_DET_GEMM_BACKEND", "cublaslt_nosplitk")
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":16:8")
    monkeypatch.setenv("CUBLASLT_WORKSPACE_SIZE", "1")

    collective = DeterministicCollective(dist.group.WORLD, max_size_bytes=65536)
    monkeypatch.setattr(vrun, "collective_for_group", lambda _: collective)
    try:
        vrun._patch_qwen3_strict_model(
            rms_norm_cls=NS(forward_native=None),
            linear_method_cls=Method,
            attention_cls=Attention,
            row_parallel_cls=Row,
            integration=integration,
            use_strict_norm=False,
        )
        row = Attention().o_proj
        assert row.forward(hidden)[0].shape == hidden.shape
        assert getattr(row, vrun._STRICT_DIRECT_STAGING_MARKER)
        torch.testing.assert_close(
            row.forward(hidden[0])[0], torch.nn.functional.linear(hidden[0], weight), rtol=0, atol=0
        )
        assert not getattr(row, vrun._STRICT_DIRECT_STAGING_MARKER)
        torch.cuda.synchronize()
        staged.assert_called_once()
        native_reduce.assert_called_once()
        report = integration.readback()
        assert report["deviated_from_preset"]
        assert report["groups"]["G2"]["subpaths"]["o_proj"]["fallback"]
        assert report["groups"]["G5"]["subpaths"]["o_proj_collective"]["fallback"]
    finally:
        collective.close()


if __name__ == "__main__":
    _baseline_main(*(Path(arg).resolve() for arg in sys.argv[1:]))
