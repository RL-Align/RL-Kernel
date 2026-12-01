# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Single-H200 acceptance for the Megatron and vLLM operator boundaries."""

from __future__ import annotations

import importlib
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch
import torch.distributed as dist

BASE = "63235765"
ROWS, HIDDEN, VOCAB = 4, 128, 256


def _fixed_inputs():
    generator = torch.Generator().manual_seed(872)

    def rand(*shape):
        return (torch.randn(shape, generator=generator) * 0.125).to("cuda", torch.bfloat16)

    return rand(ROWS, HIDDEN), rand(VOCAB, HIDDEN), rand


def _sampling_metadata(*, greedy=True, seed=0):
    from vllm.v1.sample.logits_processor import LogitsProcessors
    from vllm.v1.sample.metadata import SamplingMetadata

    generators = (
        {}
        if greedy
        else {
            index: torch.Generator(device="cuda").manual_seed(seed + index) for index in range(ROWS)
        }
    )
    return SamplingMetadata(
        temperature=None if greedy else torch.ones(ROWS, device="cuda"),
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
        output_token_ids=[[] for _ in range(ROWS)],
        allowed_token_ids_mask=None,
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
    from vllm.v1.sample.sampler import Sampler

    import rl_engine
    from rl_engine.backends.extension import _C
    from rl_engine.integrations.common.linear_logp import LinearLogpWrapper
    from rl_engine.integrations.engines.rollout.vllm.adapter import VllmIntegration
    from rl_engine.integrations.engines.rollout.vllm.operators import VllmLogpOperator
    from rl_engine.integrations.engines.rollout.vllm.runtime import (
        _STRICT_PROJECTION_MARKER,
        _patch_strict_lm_head_linear,
    )
    from rl_engine.integrations.engines.train.megatron.adapter import MegatronIntegration
    from rl_engine.integrations.engines.train.megatron.operators import MegatronLogpOperator
    from rl_engine.integrations.engines.train.megatron.runtime import (
        _patch_strict_logp_output_layer,
    )
    from rl_engine.integrations.orchestrators.vime.providers.linear_logp_provider import (
        _provider_impl,
    )
    from rl_engine.runtime.plan import IntegrationPlan

    assert Path(rl_engine.__file__).resolve().is_relative_to(worktree)
    assert _C is not None
    dist.init_process_group("nccl", init_method=f"file://{rendezvous}", rank=0, world_size=1)
    try:
        with torch.no_grad():
            hidden, weight, _ = _fixed_inputs()
            plan = IntegrationPlan.from_case_ids(attention="R/R", ffn="R/R", logp="R/R")
            train = MegatronIntegration(
                plan,
                rl_kernel_operators={
                    "logp": MegatronLogpOperator(_provider_impl, linear_logp=LinearLogpWrapper()),
                },
            )
            rollout = VllmIntegration(
                plan,
                rl_kernel_operators={
                    "logp": VllmLogpOperator(Sampler.forward, strict_linear_logp=True),
                },
            )
            output_cls = _lm_head_class(weight)
            _patch_strict_logp_output_layer(output_cls)
            meg_logits, _ = output_cls().forward(hidden)
            embedding_cls = _lm_head_embedding_class()
            _patch_strict_lm_head_linear(linear_method_cls=embedding_cls)
            layer = NS(weight=weight, **{_STRICT_PROJECTION_MARKER: "lm_head"})
            rollout_logits = embedding_cls().apply(layer, hidden)
            _publish(hidden, weight)
            sample = rollout.execute(
                "logp", Sampler.forward, Sampler(), rollout_logits, _sampling_metadata()
            )
            token_ids = sample.sampled_token_ids.flatten().long()
            training = train.execute(
                "logp", lambda *_: None, _meg_request(hidden, weight, meg_logits, token_ids)
            )
            torch.save(
                {
                    "tokens": token_ids.cpu(),
                    "megatron": _bits(training.logp),
                    "vllm": _bits(sample.logprobs_tensors.logprobs[:, 0]),
                },
                output,
            )
    finally:
        dist.destroy_process_group()


def _bits(values):
    return values.detach().float().flatten().contiguous().cpu().view(torch.int32)


@pytest.fixture(scope="module")
def h200(tmp_path_factory):
    from rl_engine.backends.extension import _C

    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    assert "H200" in torch.cuda.get_device_name()
    assert torch.cuda.get_device_capability() == (9, 0)
    assert _C is not None and hasattr(_C, "linear_logp_local_bf16_forward")
    run_dir = tmp_path_factory.mktemp("issue872-h200")
    assert run_dir.is_relative_to("/tmp")
    dist.init_process_group("nccl", init_method=f"file://{run_dir / 'nccl'}", rank=0, world_size=1)
    try:
        yield run_dir
    finally:
        dist.destroy_process_group()


@pytest.fixture(scope="module")
def independent_baseline(h200):
    from rl_engine.backends.extension import _C

    repo = Path(__file__).resolve().parents[3]
    worktree = h200 / "baseline"
    output = h200 / "baseline.pt"

    def git(*args, cwd=repo):
        return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()

    git("worktree", "add", "--detach", str(worktree), BASE)
    extension = worktree / "rl_engine" / Path(_C.__file__).name
    try:
        extension.symlink_to(Path(_C.__file__).resolve())
        assert git("rev-parse", "HEAD", cwd=worktree).startswith(BASE)
        assert git("status", "--porcelain", cwd=worktree) == ""
        env = dict(os.environ, PYTHONPATH=str(worktree), PYTHONDONTWRITEBYTECODE="1")
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                str(worktree),
                str(output),
                str(h200 / "baseline-nccl"),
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


class _MegatronAttention:
    def __init__(self, qkv, output):
        self.linear_qkv = _MegatronLinear(qkv)
        self.linear_proj = _MegatronLinear(output)


def _exercise_compute(framework, selected, integration, hidden, rand, monkeypatch):
    from rl_engine.integrations.engines.rollout.vllm import operators as vops
    from rl_engine.integrations.engines.rollout.vllm import runtime as vrun
    from rl_engine.integrations.engines.train.megatron import operators as mops
    from rl_engine.integrations.engines.train.megatron import runtime as mrun
    from rl_engine.runtime.groups import OperatorGroup

    g1, g2, g3, _, g5, _, _ = OperatorGroup
    train = framework == "megatron"
    monkeypatch.setattr(mrun, "_cp_world_size", lambda: 1)
    monkeypatch.setattr(vrun, "_vllm_cp_world", lambda: 1)
    monkeypatch.setattr(vops, "_vllm_cp_world", lambda: 1)
    monkeypatch.setattr(vops, "_vllm_tp_coordinates", lambda: (1, 0, None))
    state = NS(
        get_context_parallel_world_size=lambda: 1,
        get_context_parallel_rank=lambda: 0,
        get_tensor_model_parallel_world_size=lambda: 1,
        get_tensor_model_parallel_rank=lambda: 0,
    )
    monkeypatch.setattr(mops, "_megatron_parallel_state", lambda: state)

    class Norm:
        has_weight = True
        variance_size_override = None
        variance_epsilon = eps = 1e-6
        weight = torch.ones(HIDDEN, device="cuda", dtype=torch.bfloat16)

        def forward(self, x):
            return torch.nn.functional.rms_norm(x, (HIDDEN,), self.weight, self.eps)

        def forward_native(self, x, residual=None):
            return self.forward(x)

    class Rotary:
        is_neox_style = True

        def forward_cuda(self, pos, q, k):
            from vllm import _custom_ops as ops

            cos_sin = torch.cat(
                (
                    torch.ones(ROWS, HIDDEN // 2, device="cuda"),
                    torch.zeros(ROWS, HIDDEN // 2, device="cuda"),
                ),
                dim=-1,
            )
            ops.rotary_embedding(pos, q, k, HIDDEN, cos_sin.to(q.dtype), True)
            return q, k

    class LinearMethod:
        def apply(self, layer, x, bias=None):
            return torch.nn.functional.linear(x, layer.weight, bias)

    class RolloutRow:
        tp_size = 1

        def forward(self, x):
            return LinearMethod().apply(self, x), None

    class RolloutAttention:
        def __init__(self, qkv, output):
            self.qkv_proj = NS(weight=qkv, tp_size=1)
            self.o_proj = RolloutRow()
            self.o_proj.weight = output

    class TrainAttention(_MegatronAttention):
        pass

    class TrainNorm(Norm):
        pass

    if train and g1 in selected:
        mrun._patch_strict_te_rms_norm(TrainNorm, integration=integration)
        attention_module = importlib.import_module("megatron.core.transformer.attention")
        original = attention_module.apply_rotary_pos_emb
        monkeypatch.setattr(attention_module, "apply_rotary_pos_emb", original)
        mrun._patch_strict_rocm_rope(integration)
        config = NS(apply_rope_fusion=False, rotary_interleaved=False, multi_latent_attention=False)
        rope_group = NS(size=lambda: 1, rank=lambda: 0)
        try:
            attention_module.apply_rotary_pos_emb(
                hidden.reshape(ROWS, 1, 1, HIDDEN),
                rand(ROWS, 1, 1, HIDDEN).float(),
                config,
                cp_group=rope_group,
            )
        finally:
            delattr(attention_module, mrun._STRICT_ROCM_ROPE_PATCH_MARKER)
        assert TrainNorm().forward(hidden).shape == hidden.shape
    if train and g2 in selected:
        mrun._patch_strict_attention_projections(
            self_attention_cls=TrainAttention,
            column_linear_cls=_MegatronLinear,
            row_linear_cls=_MegatronLinear,
            integration=integration,
            use_strict_norm=g1 in selected,
            deterministic_collectives=g5 in selected,
        )
        model = TrainAttention(rand(3 * HIDDEN, HIDDEN), rand(HIDDEN, HIDDEN))
        assert model.linear_qkv.forward(hidden)[0].shape == (ROWS, 3 * HIDDEN)
        assert model.linear_proj.forward(hidden)[0].shape == hidden.shape
    if not train and (g1 in selected or g2 in selected):
        vrun._patch_qwen3_strict_model(
            rms_norm_cls=Norm,
            rotary_cls=Rotary,
            linear_method_cls=LinearMethod,
            attention_cls=RolloutAttention,
            row_parallel_cls=RolloutRow,
            integration=integration,
            use_strict_norm=g1 in selected,
            use_strict_projections=g2 in selected,
            deterministic_collectives=g5 in selected,
        )
        if g1 in selected:
            assert Norm().forward_cuda(hidden).shape == hidden.shape
            Rotary().forward_cuda(torch.arange(ROWS, device="cuda"), hidden.clone(), hidden.clone())
        if g2 in selected:
            model = RolloutAttention(rand(3 * HIDDEN, HIDDEN), rand(HIDDEN, HIDDEN))
            assert LinearMethod().apply(model.qkv_proj, hidden).shape == (ROWS, 3 * HIDDEN)
            assert model.o_proj.forward(hidden)[0].shape == hidden.shape
    if g2 in selected:
        gate_up, down = rand(2 * HIDDEN, HIDDEN), rand(HIDDEN, HIDDEN)
        if train:

            class MLP:
                config = NS(add_bias_linear=False, gated_linear_unit=True, sequence_parallel=False)
                linear_fc1 = NS(weight=gate_up)
                linear_fc2 = NS(weight=down)
                tp_group = None

                def forward(self, x):
                    raise AssertionError("native FFN executed")

            operator = mops.MegatronFFNOperator(
                use_strict_norm=g1 in selected,
                deterministic_collectives=g5 in selected,
                integration=integration,
            )
            integration.install_operator("ffn", operator)
            mrun._patch_forward(MLP, integration=integration, module="ffn")
            integration.record_installed_hook("ffn", "MLP.forward")
            if g5 in selected:
                integration.record_group_hook(g5, "ffn_collective", "MLP.forward")
            assert MLP().forward(hidden)[0].shape == hidden.shape
        else:
            from vllm.model_executor.models import qwen2

            class MLP:
                gate_up_proj = NS(weight=gate_up)
                down_proj = NS(weight=down)

                def forward(self, x):
                    raise AssertionError("native FFN executed")

            monkeypatch.setattr(qwen2, "Qwen2MLP", MLP)
            vrun._patch_qwen_ffn(integration)
            assert MLP().forward(hidden).shape == hidden.shape
    if g3 in selected:
        query = rand(ROWS, 1, HIDDEN)
        key = rand(ROWS, 1, HIDDEN)
        value = rand(ROWS, 1, HIDDEN)

        def native(*_):
            raise AssertionError("native attention executed")

        if train:
            operator = mops.MegatronAttentionOperator()
            args = (NS(), query.unsqueeze(1), key.unsqueeze(1), value.unsqueeze(1), None)
        else:
            operator = vops.VllmAttentionOperator()
            cache = rand(2, 1, 16, 1, HIDDEN)
            cache[0, 0, :ROWS] = key
            cache[1, 0, :ROWS] = value
            metadata = NS(
                block_table=torch.tensor([[0]], device="cuda", dtype=torch.int32),
                query_start_loc=torch.tensor([0, ROWS], device="cuda", dtype=torch.int32),
                seq_lens=torch.tensor([ROWS], device="cuda", dtype=torch.int32),
                num_actual_tokens=ROWS,
                max_seq_len=ROWS,
            )
            impl = NS(head_size=HIDDEN, num_heads=1, num_kv_heads=1, scale=HIDDEN**-0.5)
            args = (impl, object(), query, key, value, cache, metadata)
        integration.install_operator("attention", operator)
        integration.record_installed_hook("attention", f"{type(operator).__name__}.__call__")
        assert integration.execute("attention", native, *args).numel() == hidden.numel()


def _exercise_logp(framework, integration, hidden, weight, monkeypatch):
    from vllm.v1.sample.sampler import Sampler

    from rl_engine.integrations.common.linear_logp import LinearLogpWrapper
    from rl_engine.integrations.engines.rollout.vllm import operators as vops
    from rl_engine.integrations.engines.rollout.vllm import runtime as vrun
    from rl_engine.integrations.engines.train.megatron import operators as mops
    from rl_engine.integrations.engines.train.megatron import runtime as mrun
    from rl_engine.integrations.orchestrators.vime.providers.linear_logp_provider import (
        _provider_impl,
    )
    from rl_engine.runtime.groups import OperatorGroup

    g5 = integration.plan.group_enabled(OperatorGroup.G5)
    if g5:
        integration.record_group_hook(OperatorGroup.G5, "logp_collective", "vocab collective")
    integration.record_installed_hook("logp", f"{framework}.selected_logp")
    if framework == "megatron":
        output_cls = _lm_head_class(weight)
        mrun._patch_strict_logp_output_layer(
            output_cls,
            integration=integration,
            deterministic_collectives=g5,
        )
        logits, _ = output_cls().forward(hidden)
        tokens = logits.argmax(dim=1)
        operator = mops.MegatronLogpOperator(
            _provider_impl,
            linear_logp=LinearLogpWrapper(deterministic_collectives=g5),
            integration=integration,
            group_routing=True,
        )
        integration.install_operator("logp", operator)
        request = _meg_request(hidden, weight, logits, tokens)
        return tokens.cpu(), _bits(integration.execute("logp", None, request).logp)
    embedding_cls = _lm_head_embedding_class()
    vrun._patch_strict_lm_head_linear(linear_method_cls=embedding_cls, integration=integration)
    layer = NS(weight=weight, **{vrun._STRICT_PROJECTION_MARKER: "lm_head"})
    logits = embedding_cls().apply(layer, hidden)
    monkeypatch.setattr(vops, "_vllm_cp_world", lambda: 1)
    operator = vops.VllmLogpOperator(
        Sampler.forward,
        strict_linear_logp=True,
        deterministic_collectives=g5,
        integration=integration,
    )
    _publish(hidden, weight)
    output = operator(Sampler(), logits, _sampling_metadata())
    return output.sampled_token_ids.flatten().long().cpu(), _bits(
        output.logprobs_tensors.logprobs[:, 0]
    )


@pytest.mark.parametrize("framework", ["megatron", "vllm"])
@pytest.mark.parametrize("group", ["G1", "G2", "G3", "G4"])
@torch.no_grad()
def test_independent_gpu_groups(h200, monkeypatch, group, framework):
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
    _exercise_compute(
        framework, plan.group_plan.enabled_groups, integration, hidden, rand, monkeypatch
    )
    if group == "G4":
        _exercise_logp(framework, integration, hidden, weight, monkeypatch)
    integration.assert_groups_ready()
    payload = integration.readback()
    assert not payload["deviated_from_preset"]
    assert all(
        group == name or item["actual_backend"] == "unobserved"
        for name, item in payload["groups"].items()
    )


@torch.no_grad()
def test_four_way_legacy_bitwise_parity(h200, independent_baseline, monkeypatch):
    from rl_engine.integrations.common.runtime import FrameworkOperatorIntegration
    from rl_engine.runtime.plan import IntegrationPlan

    plan = IntegrationPlan.from_mode("strict")
    values = {
        "63235765 Megatron R/R": independent_baseline["megatron"],
        "63235765 vLLM R/R": independent_baseline["vllm"],
    }
    for framework in ("megatron", "vllm"):
        with monkeypatch.context() as patch:
            integration = FrameworkOperatorIntegration(
                framework=framework,
                target="training" if framework == "megatron" else "rollout",
                plan=plan,
                rl_kernel_operators={},
            )
            hidden, weight, rand = _fixed_inputs()
            _exercise_compute(
                framework, plan.group_plan.enabled_groups, integration, hidden, rand, patch
            )
            tokens, values[f"strict {framework}"] = _exercise_logp(
                framework, integration, hidden, weight, patch
            )
            torch.testing.assert_close(tokens, independent_baseline["tokens"], rtol=0, atol=0)
            integration.assert_groups_ready()
            g5 = integration.readback()["groups"]["G5"]
            assert (g5["actual_backend"], g5["call_count"], g5["tp_world"], g5["cp_world"]) == (
                "none",
                0,
                1,
                1,
            )
    mismatches = {
        name: int((value != independent_baseline["megatron"]).sum())
        for name, value in values.items()
    }
    assert mismatches == dict.fromkeys(values, 0), mismatches


@pytest.mark.parametrize("mode", ["strict", "relaxed"])
@pytest.mark.parametrize("stage", ["pre", "post"])
@torch.no_grad()
def test_real_vllm_sampler_fallback(h200, monkeypatch, mode, stage):
    import vllm
    from vllm.v1.sample.sampler import Sampler

    from rl_engine.integrations.common.runtime import (
        FrameworkOperatorIntegration,
        UnsupportedGroupPath,
    )
    from rl_engine.integrations.engines.rollout.vllm.operators import VllmLogpOperator
    from rl_engine.runtime.plan import IntegrationPlan

    assert vllm.__version__ == "0.33.0"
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


if __name__ == "__main__":
    _baseline_main(*(Path(arg).resolve() for arg in sys.argv[1:]))
