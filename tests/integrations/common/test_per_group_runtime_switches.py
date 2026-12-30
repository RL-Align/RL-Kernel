# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import importlib
import importlib.util
import sys
from dataclasses import dataclass
from types import ModuleType
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist

from rl_engine.integrations.common.runtime import (
    FrameworkOperatorIntegration,
    UnsupportedGroupPath,
    resolve_group_preflight,
)
from rl_engine.integrations.engines.rollout.vllm import operators as vops
from rl_engine.integrations.engines.rollout.vllm import runtime as vrun
from rl_engine.integrations.engines.train.megatron import operators as mops
from rl_engine.integrations.engines.train.megatron import runtime as mrun
from rl_engine.runtime.groups import OperatorGroup
from rl_engine.runtime.plan import IntegrationPlan

G1, G2, G3, G4, G5, _, _ = OperatorGroup


def _provide_vllm_stubs(monkeypatch):
    """CPU CI has no vLLM installation. Only supply the boundaries these tests replace."""
    if importlib.util.find_spec("vllm") is not None:
        return

    def module(name, **attrs):
        result = ModuleType(name)
        vars(result).update(attrs)
        monkeypatch.setitem(sys.modules, name, result)
        return result

    parallel = module("vllm.distributed.parallel_state", get_tp_group=lambda: None)
    distributed = module(
        "vllm.distributed",
        parallel_state=parallel,
        get_tp_group=parallel.get_tp_group,
        tensor_model_parallel_all_reduce=None,
    )
    module("vllm", distributed=distributed)
    qwen2 = module("vllm.model_executor.models.qwen2", Qwen2MLP=None)
    module("vllm.model_executor.models", qwen2=qwen2)
    module(
        "vllm.model_executor.layers.linear",
        UnquantizedLinearMethod=type("UnquantizedLinearMethod", (), {}),
    )


@pytest.fixture
def vllm_modules(monkeypatch):
    _provide_vllm_stubs(monkeypatch)


def _tp_worker(rank, target, rendezvous, framework, compiled):
    with pytest.MonkeyPatch.context() as patch:
        if framework == "vllm":
            _provide_vllm_stubs(patch)
        target(rank, rendezvous, framework, compiled)


def _integration(framework, plan, **operators):
    return FrameworkOperatorIntegration(
        framework=framework,
        target="training" if framework == "megatron" else "rollout",
        plan=plan,
        rl_kernel_operators=operators,
    )


def test_vllm_compile_cache_separates_groups_with_identical_legacy_cases(monkeypatch):
    def factors(groups):
        plan = IntegrationPlan.from_groups(groups)
        envs = NS(compile_factors=lambda: {"original": "kept"})
        monkeypatch.setitem(sys.modules, "vllm.envs", envs)
        vrun._patch_rollout_compile_factors(plan)
        return envs.compile_factors()["rl_kernel_rollout"]

    routes = [factors(groups) for groups in ("G2", "G1,G2", "G2,G5")]
    assert len({route[1] for route in routes}) == 1
    assert len(set(routes)) == 3
    assert factors("G5,G2") == factors("G2,G5")


def test_vllm_environment_uses_group_plan(monkeypatch):
    monkeypatch.delenv("VLLM_ATTENTION_BACKEND", raising=False)
    for name in (
        "RL_KERNEL_GROUPS",
        "RL_KERNEL_GROUP_MODE",
        "RL_KERNEL_GROUPS_VALIDATED",
        "RL_KERNEL_MODEL_FAMILY",
        "RL_KERNEL_PRESET",
        "RL_KERNEL_ATTENTION_CASE",
        "RL_KERNEL_FFN_CASE",
        "RL_KERNEL_LOGP_CASE",
        "RL_KERNEL_VLLM_INTEGRATION",
    ):
        monkeypatch.setenv(name, "")
    monkeypatch.delenv("RL_KERNEL_VLLM_REAL_VOCAB_SIZE", raising=False)
    monkeypatch.delenv("RL_KERNEL_VLLM_PADDED_VOCAB_SIZE", raising=False)
    vrun.configure_vllm_environment(IntegrationPlan.from_groups("G1"))
    assert "VLLM_ATTENTION_BACKEND" not in vrun.os.environ
    vrun.configure_vllm_environment(IntegrationPlan.from_groups("G3"))
    assert vrun.os.environ["VLLM_ATTENTION_BACKEND"] == "FLASH_ATTN"
    vrun.configure_vllm_environment(IntegrationPlan.from_groups("G1"))
    assert "VLLM_ATTENTION_BACKEND" not in vrun.os.environ
    with pytest.raises(RuntimeError, match="REAL_VOCAB_SIZE"):
        vrun.configure_vllm_environment(IntegrationPlan.from_groups("G4"))
    legacy = IntegrationPlan.from_case_ids(attention="P/R", ffn="R/P")
    vrun.configure_vllm_environment(legacy)
    assert vrun.plan_from_environment() == legacy
    assert legacy.uses_rl_kernel(G2, module="attention", target="rollout")
    assert not legacy.uses_rl_kernel(G2, module="ffn", target="rollout")


@pytest.mark.parametrize("selected", ["G1", "G2", "G3", "G4", "G2,G5", "G1,G2,G3,G4"])
def test_vllm_install_switches_and_worker_ipc(monkeypatch, vllm_modules, selected):
    import vllm.distributed

    from rl_engine.distributed.algorithms import collectives
    from rl_engine.integrations.engines.rollout.vllm import memory

    plan = IntegrationPlan.from_groups(selected)
    active = {}
    monkeypatch.setattr(vrun, "get_active_integration", active.get)
    monkeypatch.setattr(vrun, "set_active_integration", active.__setitem__)
    monkeypatch.setattr(torch.version, "hip", None)
    allocations = Mock()
    group = object()
    monkeypatch.setattr(
        vllm.distributed, "get_tp_group", lambda: NS(world_size=2, device_group=group)
    )
    monkeypatch.setattr(collectives, "collective_for_group", allocations)
    worker = NS(
        vllm_config=NS(
            parallel_config=NS(prefill_context_parallel_size=1),
            scheduler_config=NS(max_num_batched_tokens=8192),
            model_config=NS(get_hidden_size=lambda: 5120, dtype=torch.bfloat16),
        )
    )
    monkeypatch.setattr(
        memory, "patch_weight_pool", lambda *, prepare: prepare(worker) if prepare else None
    )
    for name in (
        "_allow_vllm_parameters_on_eager_fast_path",
        "_patch_worker_readback",
        "_patch_rollout_compile_factors",
        "_install_flash_attn_ops_compatibility",
        "_patch_rocm_weight_cache_refresh",
        "_patch_qwen3_layer_alignment_diagnostics",
        "_patch_tokens_api_top_logprobs",
        "_patch_qwen_lm_head_padding",
        "_patch_strict_lm_head_linear",
        "_patch_qwen_compute_logits",
        "_patch_sampler",
    ):
        monkeypatch.setattr(vrun, name, Mock())
    from rl_engine.integrations.engines.rollout.vllm import sampling_support

    monkeypatch.setattr(sampling_support, "install_capture", Mock())
    model = Mock()
    monkeypatch.setattr(vrun, "_patch_qwen3_strict_model", model)
    register = Mock(wraps=vrun._register_attention_backend)
    if plan.group_enabled(G3):
        register.side_effect = lambda *_: None
    monkeypatch.setattr(vrun, "_register_attention_backend", register)
    monkeypatch.setattr(vrun, "_patch_qwen_ffn", Mock())
    integration = vrun.install_vllm_integration(plan)
    assert vrun.install_vllm_integration(plan) is integration
    with pytest.raises(RuntimeError, match="another plan"):
        vrun.install_vllm_integration(IntegrationPlan.from_mode("off"))
    vrun._allow_vllm_parameters_on_eager_fast_path.assert_called_once_with()
    if plan.group_enabled(G5):
        allocations.assert_called_once_with(group, min_size_bytes=8192 * 5120 * 2)
    else:
        allocations.assert_not_called()
    assert vrun._patch_sampler.called == plan.group_enabled(G4)
    assert vrun._patch_strict_lm_head_linear.called == plan.group_enabled(G4)
    if plan.group_enabled(G1) or plan.group_enabled(G2):
        model.assert_called_once_with(
            integration=integration,
            use_strict_norm=plan.group_enabled(G1),
            use_strict_projections=plan.group_enabled(G2),
            deterministic_collectives=plan.group_enabled(G5),
        )
    else:
        model.assert_not_called()


@pytest.mark.parametrize("selected", ["G1", "G2", "G3", "G4", "G2,G5"])
def test_megatron_install_switches(monkeypatch, selected):
    plan = IntegrationPlan.from_groups(selected)
    from rl_engine.integrations.common import state

    monkeypatch.setattr(state, "_ACTIVE", {})
    monkeypatch.setitem(
        sys.modules, "megatron.core.transformer.attention", NS(SelfAttention=object)
    )
    for name in (
        "_patch_layer_alignment_diagnostics",
        "_patch_strict_rocm_rope",
        "_patch_strict_te_rms_norm",
        "_patch_strict_logp_output_layer",
        "_patch_strict_attention_projections",
        "_patch_fused_norm_with_native_linear",
    ):
        monkeypatch.setattr(mrun, name, Mock())

    class Attention:
        def forward(self, *args):
            return "native attention"

    class MLP:
        def forward(self, *args):
            return "native FFN"

    integration = mrun.install_megatron_integration(
        plan,
        attention_classes=[Attention],
        ffn_classes=[MLP],
    )
    assert hasattr(Attention, mrun._PATCH_MARKER) == plan.group_enabled(G3)
    assert hasattr(MLP, mrun._PATCH_MARKER) == plan.group_enabled(G2)
    assert mrun._patch_strict_rocm_rope.called == plan.group_enabled(G1)
    assert mrun._patch_strict_attention_projections.called == plan.group_enabled(G2)
    assert mrun._patch_strict_logp_output_layer.called == plan.group_enabled(G4)
    with pytest.raises(RuntimeError, match="another plan"):
        mrun.install_megatron_integration(IntegrationPlan.from_mode("off"))
    assert all(
        path["actual_backend"] == "unobserved" for path in integration.readback()["groups"].values()
    )


@pytest.mark.parametrize("deterministic", [False, True])
def test_megatron_tp2_projection(monkeypatch, deterministic):
    plan = IntegrationPlan.from_groups("G2,G5" if deterministic else "G2")
    integration = _integration("megatron", plan)
    group = object()
    monkeypatch.setattr(mrun, "_module_tp_group", lambda _: group)
    monkeypatch.setattr(mrun, "_tp_world_size", lambda _: 2)
    monkeypatch.setattr(mrun, "_cp_world_size", lambda: 1)
    monkeypatch.setenv("RL_KERNEL_STRICT_CANONICAL_TP", "2" if deterministic else "bad")
    counts = []

    def det_gemm(x, w):
        counts.append("gemm")
        return x @ w

    def fixed_reduce(x):
        counts.append("fixed reduce")
        return x * 2

    collective = NS(backend_id="fixed", all_reduce=fixed_reduce)
    fixed = Mock(return_value=collective)
    monkeypatch.setattr(mrun, "_fixed_tree_collective", fixed)

    def native(name, value, tp_group):
        assert tp_group is group
        if name == "reduce_from_tensor_model_parallel_region":
            counts.append("native reduce")
            return value * 2
        counts.append("native copy")
        return value

    monkeypatch.setattr(mrun, "_native_tp_mapping", native)

    class Linear:
        input_is_parallel = True
        weight = torch.eye(4)
        bias = None

        def _forward_impl(self, *_):
            raise AssertionError

        def forward(self, *_):
            raise AssertionError

    class Attention:
        def __init__(self):
            self.linear_qkv = Linear()
            self.linear_proj = Linear()

    mrun._patch_strict_attention_projections(
        self_attention_cls=Attention,
        column_linear_cls=Linear,
        row_linear_cls=Linear,
        det_gemm=det_gemm,
        integration=integration,
        use_strict_norm=False,
        deterministic_collectives=deterministic,
    )
    model = Attention()
    # Row projection reduces in forward and has an identity backward.
    x = torch.ones((2, 4), requires_grad=True)
    torch.testing.assert_close(model.linear_proj.forward(x)[0], x * 2)
    assert counts == ["gemm", "fixed reduce" if deterministic else "native reduce"]
    assert fixed.call_count == int(deterministic)
    readback = integration.readback()["groups"]["G5"]
    assert readback["call_count"] == int(deterministic)


@pytest.mark.parametrize("deterministic", [False, True])
def test_vllm_tp2_packed_ffn_skip_binding(monkeypatch, vllm_modules, deterministic):
    import vllm.distributed

    group = object()
    monkeypatch.setattr(vops, "_require_ffn_accelerator", lambda *_: "cuda")
    monkeypatch.setattr(vops, "_vllm_tp_coordinates", lambda: (2, 0, group))
    monkeypatch.setattr(vops, "_vllm_cp_world", lambda: 1)
    monkeypatch.setattr(vops, "det_gemm_backend_id", lambda: "test")
    native_sum = Mock(side_effect=lambda x: x * 2)
    monkeypatch.setattr(vllm.distributed, "tensor_model_parallel_all_reduce", native_sum)
    backend = NS(
        prepare_packed_inference=Mock(return_value=(7, 2)),
        packed_inference=Mock(side_effect=lambda x, *_a, **kw: x * kw["tp_world_size"]),
    )
    plan = IntegrationPlan.from_groups("G2,G5" if deterministic else "G2")
    integration = _integration("vllm", plan)
    operator = vops.VllmFFNOperator(
        NS(get=lambda *_a, **_kw: backend, provenance={}),
        deterministic_collectives=deterministic,
        integration=integration,
    )
    module = NS(gate_up_proj=NS(weight=torch.empty(8, 4)), down_proj=NS(weight=torch.empty(4, 4)))
    operator.bind_packed_inference(module)
    x = torch.ones(2, 4)
    torch.testing.assert_close(operator(module, x), 2 * x)
    assert native_sum.call_count == int(not deterministic)
    assert backend.prepare_packed_inference.call_count == int(deterministic)
    assert backend.packed_inference.call_args.kwargs["collective_handle"] == (
        7 if deterministic else 0
    )
    assert integration.readback()["groups"]["G5"]["call_count"] == int(deterministic)


@pytest.mark.parametrize("kind", ["reused", "recompute", "redistributed"])
@pytest.mark.parametrize("deterministic", [False, True])
def test_tp2_logp_collectives(monkeypatch, deterministic, kind):
    cuda = importlib.import_module("rl_engine.backends.cuda.logprob.linear_logp")
    reference = importlib.import_module("rl_engine.reference.logprob.linear_logp")
    gemm = importlib.import_module("rl_engine.ops.gemm.det_gemm")
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
    # Keep the tensor-only reference ordered merge while dispatching the same
    # CUDA-side collective branch as an actual device tensor.
    monkeypatch.setattr(torch.version, "hip", "mock")
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda **_: 2)
    monkeypatch.setattr(dist, "get_rank", lambda **_: 0)
    monkeypatch.setattr(mrun, "_tp_world_size", lambda _: 2)
    monkeypatch.delenv("RL_KERNEL_STRICT_CANONICAL_TP", raising=False)
    monkeypatch.delenv("RL_KERNEL_STRICT_CANONICAL_VOCAB_SIZE", raising=False)
    group = object()
    trace = []

    def peer(value):
        if value.ndim == 3:  # [LSE/target, summaries, tokens]
            value = value.clone()
            value[0] += 1
            value[1] = 0
        return value

    def fixed_gather(value, **_):
        trace.append("fixed gather")
        return torch.cat((value, peer(value)), dim=0)

    def native_gather(outputs, value, **_):
        trace.append("native gather")
        outputs[0].copy_(value)
        outputs[1].copy_(peer(value))

    gather = Mock(return_value=NS(all_gather=fixed_gather))
    monkeypatch.setattr(cuda, "collective_for_group", gather)
    monkeypatch.setattr(reference, "collective_for_group", gather)
    monkeypatch.setattr(dist, "all_gather", native_gather)
    monkeypatch.setattr(
        cuda,
        "_deterministic_tp_all_reduce_",
        lambda *_: trace.append("fixed reduce"),
    )
    monkeypatch.setattr(dist, "all_reduce", lambda *_a, **_k: trace.append("native reduce"))

    def linear(x, w):
        return x @ w.T

    for module in (cuda, gemm):
        monkeypatch.setattr(module, "det_gemm_linear", linear)
        monkeypatch.setattr(module, "det_gemm_linear_input_gradient", lambda go, w: go @ w)
        monkeypatch.setattr(module, "det_gemm_linear_weight_gradient", lambda x, go: go.T @ x)
    monkeypatch.setattr(mrun.canonical_cp, "current_layout", lambda: None)
    monkeypatch.setattr(mrun.canonical_cp, "weight_gradient", lambda x, go, *_a, **_k: go.T @ x)

    def local_summary(logits, target, start):
        z = logits.float()
        local = target - start
        present = (local >= 0) & (local < z.size(1))
        selected = z.gather(1, local.clamp(0, z.size(1) - 1).reshape(-1, 1)).flatten()
        return torch.where(present, selected, 0), torch.logsumexp(z, dim=1)

    def dlogits(logits, output, targets, grad, lse, start):
        output.copy_(1)

    monkeypatch.setattr(cuda, "_EXT_AVAILABLE", True)
    monkeypatch.setattr(
        cuda,
        "_C",
        NS(
            linear_logp_local_bf16_forward=local_summary,
            linear_logp_logits_bf16_to_dlogits=dlogits,
        ),
    )
    x = torch.ones((2, 4), dtype=torch.bfloat16, requires_grad=True)
    weight = torch.eye(4, dtype=torch.bfloat16, requires_grad=True)
    targets = torch.tensor([0, 1])
    kwargs = dict(
        vocab_start_index=0,
        global_vocab_size=8,
        real_vocab_size=8,
        tp_group=group,
        deterministic_collectives=deterministic,
    )
    if kind == "redistributed":
        monkeypatch.setenv("RL_KERNEL_STRICT_CANONICAL_VOCAB_SIZE", "12")
    if kind == "recompute":
        logp, _ = cuda.sm90_deterministic_linear_logp_tp(x, weight, targets, **kwargs)
    else:
        logits = mrun._DeterministicTPOutputProjection.apply(x, weight, None, group, deterministic)
        logp, _ = cuda.sm90_deterministic_logp_from_local_logits_tp(logits, targets, **kwargs)
    logp.sum().backward()
    mode = "fixed" if deterministic else "native"
    gather_count = 2 if kind == "redistributed" else 1
    assert trace == [f"{mode} gather"] * gather_count + [f"{mode} reduce"]
    assert gather.call_count == (gather_count if deterministic else 0)
    if kind != "redistributed":
        expected = -torch.log(torch.tensor(4.0)) - torch.logaddexp(
            torch.tensor(0.0), torch.tensor(1.0)
        )
        torch.testing.assert_close(logp, expected.expand(2), rtol=1e-6, atol=1e-6)
    assert x.grad is not None


@pytest.mark.parametrize("framework", ["megatron", "vllm"])
@pytest.mark.parametrize("strict", [False, True])
def test_biased_ffn_coupled_fallback(framework, strict):
    plan = IntegrationPlan.from_mode("strict") if strict else IntegrationPlan.from_groups("G2,G5")
    if framework == "megatron":
        operator = mops.MegatronFFNOperator()
        mlp = NS(config=NS(add_bias_linear=True))
    else:
        mlp = NS(gate_up_proj=NS(bias=torch.zeros(1)), down_proj=NS())
    integration = _integration(framework, plan)
    if framework == "vllm":
        operator = vops.VllmFFNOperator(integration=integration)
    integration.install_operator("ffn", operator)
    for subpath in ("qkv_proj", "o_proj", "ffn", "o_proj_collective", "ffn_collective"):
        group = G5 if subpath.endswith("_collective") else G2
        integration.record_group_hook(group, subpath, "hook")
        if not subpath.startswith("ffn"):
            integration.record_group_execution(group, subpath, "rlkernel.test")
    native = Mock()
    if strict:
        with pytest.raises(RuntimeError, match="requires bias-free"):
            integration.execute("ffn", native, mlp, torch.ones(2, 4))
        native.assert_not_called()
    else:
        assert integration.execute("ffn", native, mlp, torch.ones(2, 4)) is native.return_value
        native.assert_called_once()
        payload = integration.readback()
        assert payload["groups"]["G2"]["subpaths"]["ffn"]["fallback"]
        assert payload["groups"]["G5"]["subpaths"]["ffn_collective"]["fallback"]
        assert not payload["groups"]["G2"]["subpaths"]["o_proj"]["fallback"]
        assert not payload["groups"]["G5"]["subpaths"]["o_proj_collective"]["fallback"]
        assert payload["deviated_from_preset"]
        integration.assert_groups_ready()


def test_vime_group_provider_uses_real_callback_and_plan_precedence(monkeypatch):
    from rl_engine.integrations.common import state
    from rl_engine.integrations.orchestrators.vime.providers import linear_logp_provider

    def unsupported(request):
        raise UnsupportedGroupPath("incompatible structural inputs")

    integration = _integration("megatron", IntegrationPlan.from_groups("G4"), logp=unsupported)
    monkeypatch.setattr(state, "get_active_integration", lambda _: integration)
    monkeypatch.setenv("RL_KERNEL_LOGP_CASE", "P/P")
    callback = Mock()
    request = NS()
    assert linear_logp_provider.provider(request, native_fallback=callback) is callback.return_value
    callback.assert_called_once_with(request)
    with pytest.raises(RuntimeError, match="missing native callback"):
        linear_logp_provider.provider(request)


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("stage", ["pre", "post"])
def test_sampler_fallback_never_resamples(monkeypatch, strict, stage):
    plan = IntegrationPlan.from_mode("strict") if strict else IntegrationPlan.from_groups("G4")
    integration = _integration("vllm", plan)
    monkeypatch.setattr(vops, "_require_logp_accelerator", lambda *_: "cuda")
    monkeypatch.setattr(vops, "_vllm_tp_coordinates", lambda: (1, 0, None))
    logits = torch.ones((2, 4), dtype=torch.bfloat16)
    context = NS(
        hidden=torch.ones((2, 4)),
        lm_head_weight=torch.eye(4),
        tp_group=None,
        vocab_start_index=int(stage == "pre"),
        global_vocab_size=4,
        real_vocab_size=4,
    )
    monkeypatch.setattr(vops, "take_rollout_linear_logp_context", lambda: context)

    @dataclass
    class Sample:
        sampled_token_ids: torch.Tensor
        logprobs_tensors: object

    generator = torch.Generator().manual_seed(872)
    native_generator = torch.Generator().manual_seed(872)

    def sample(rng):
        selected = torch.randint(0, 4, (2, 1), generator=rng)
        return Sample(
            selected, NS(logprob_token_ids=selected, logprobs=torch.rand((2, 1), generator=rng))
        )

    outputs = []

    def native(*args, **kwargs):
        output = sample(generator)
        outputs.append(output)
        return output

    op = vops.VllmLogpOperator(native, strict_linear_logp=True, integration=integration)
    scorer = Mock(side_effect=UnsupportedGroupPath("unsupported after sampling"))
    monkeypatch.setattr(op._linear_logp, "from_local_logits", scorer)
    if strict:
        with pytest.raises(RuntimeError, match="strict route"):
            op(NS(), logits, NS())
        assert len(outputs) == (0 if stage == "pre" else 1)
    else:
        expected = sample(native_generator)
        result = op(NS(), logits, NS())
        assert result is outputs[0] and len(outputs) == 1
        assert torch.equal(result.sampled_token_ids, expected.sampled_token_ids)
        assert torch.equal(
            result.logprobs_tensors.logprobs.view(torch.int32),
            expected.logprobs_tensors.logprobs.view(torch.int32),
        )
        assert torch.equal(
            torch.rand(8, generator=generator), torch.rand(8, generator=native_generator)
        )
    assert scorer.call_count == int(stage == "post")
    payload = integration.readback()
    assert payload["deviated_from_preset"] == (not strict)
    assert payload["groups"]["G4"]["subpaths"]["selected_logp"]["fallback"]


@pytest.mark.parametrize("deterministic", [False, True])
def test_vllm_tp2_projection_routes_native_or_staged(monkeypatch, vllm_modules, deterministic):
    from vllm.distributed import parallel_state

    plan = IntegrationPlan.from_groups("G2,G5" if deterministic else "G2")
    integration = _integration("vllm", plan)
    monkeypatch.setattr(vrun, "_vllm_cp_world", lambda: 1)
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: NS(device_group=object()))
    monkeypatch.setenv("RL_KERNEL_STRICT_CANONICAL_TP", "2" if deterministic else "bad")
    monkeypatch.setenv("RL_KERNEL_VLLM_CUDAGRAPH_MAX_CAPTURE_SIZE", "2")
    monkeypatch.setattr(vrun, "_RLK_O_PROJ_COLLECTIVE_BACKEND", None)
    trace = []

    class Method:
        def apply(self, layer, x, bias=None):
            raise AssertionError("native GEMM executed")

    class Row:
        input_is_parallel = reduce_results = return_bias = True
        tp_size = 2
        tp_rank = 0
        bias = None
        skip_bias_add = False
        weight = torch.eye(4)
        quant_method = Method()

        def forward(self, x):
            local = self.quant_method.apply(self, x)
            trace.append("native reduce")
            return local * 2, None

    class Attention:
        def __init__(self):
            self.qkv_proj = NS(weight=torch.eye(4), tp_size=2)
            self.o_proj = Row()

    staging = Mock(return_value=None)
    collective = NS(
        direct_staging_view=staging,
        prepare_direct_staging_views=Mock(),
        _handle=9,
        backend_id="test",
    )
    allocate = Mock(return_value=collective)
    monkeypatch.setattr(vrun, "collective_for_group", allocate)

    def det_gemm(x, w, *, out=None):
        assert out is None
        trace.append("gemm")
        return x @ w.T

    def reduce(x, **kwargs):
        assert kwargs["collective_handle"] == 9
        trace.append("fixed reduce")
        x.mul_(2)

    monkeypatch.setattr(vrun, "deterministic_all_reduce_inplace", reduce)
    vrun._patch_qwen3_strict_model(
        rms_norm_cls=NS(forward_native=None),
        linear_method_cls=Method,
        attention_cls=Attention,
        row_parallel_cls=Row,
        det_gemm=NS(linear=det_gemm),
        integration=integration,
        use_strict_norm=False,
        deterministic_collectives=deterministic,
    )
    x = torch.ones(2, 4)
    torch.testing.assert_close(Attention().o_proj.forward(x)[0], 2 * x)
    assert trace == ["gemm", "fixed reduce" if deterministic else "native reduce"]
    assert allocate.call_count == staging.call_count == int(deterministic)
    assert integration.readback()["groups"]["G5"]["call_count"] == int(deterministic)


@pytest.mark.parametrize("deterministic", [False, True])
def test_megatron_tp2_ffn_forward_backward(monkeypatch, deterministic):
    backend = importlib.import_module("rl_engine.backends.cuda.ffn.ffn")
    group = object()
    trace = []
    monkeypatch.setattr(backend, "_validate_ffn_inputs", lambda *_: None)
    monkeypatch.setattr(backend, "_require_ffn_kernels", lambda **_: None)
    monkeypatch.setattr(backend, "det_gemm_backend", lambda: "test")
    monkeypatch.setattr(backend, "_linear_fwd", lambda x, w, **_: x @ w.T)
    monkeypatch.setattr(backend, "_linear_da", lambda dz, w, **_: dz @ w)
    monkeypatch.setattr(backend, "_linear_dw", lambda x, dz, **_: dz.T @ x)
    monkeypatch.setattr(dist, "get_world_size", lambda **_: 2)
    monkeypatch.setattr(backend, "_require_parallel_group", lambda obj, _: dist if obj else None)
    monkeypatch.setenv("RL_KERNEL_STRICT_CANONICAL_TP", "2" if deterministic else "bad")

    def sum_native(x, *, group):
        trace.append("native")
        x.mul_(2)

    def sum_fixed(x, *, out):
        trace.append("fixed")
        return out.copy_(2 * x)

    def swiglu(gate, up):
        return torch.nn.functional.silu(gate) * up

    def swiglu_backward(dz, gate, up):
        sigmoid = gate.sigmoid()
        return dz * (sigmoid * (1 + gate * (1 - sigmoid))) * up, dz * gate * sigmoid

    monkeypatch.setattr(backend, "_C", NS(swiglu_forward=swiglu, swiglu_backward=swiglu_backward))
    monkeypatch.setattr(dist, "all_reduce", sum_native)
    allocate = Mock(side_effect=lambda obj, **_: NS(all_reduce=sum_fixed) if obj else None)
    monkeypatch.setattr(backend, "_collective_for_group", allocate)
    x = torch.ones(2, 4, requires_grad=True)
    w = torch.eye(4)
    value = backend.qwen3_ffn(x, w, w, w, tp_group=group, deterministic_collectives=deterministic)
    torch.testing.assert_close(value, torch.full_like(value, 2 * torch.sigmoid(torch.tensor(1.0))))
    value.sum().backward()
    assert x.grad is not None
    assert trace == ["fixed" if deterministic else "native"] * 3
    assert allocate.call_count == (2 if deterministic else 0)


@pytest.mark.parametrize("selected", ["G1", "G2"])
@pytest.mark.parametrize("bias_kind", ["none", "empty", "add", "return"])
def test_megatron_fused_norm_and_projection_are_independent(monkeypatch, selected, bias_kind):
    integration = _integration("megatron", IntegrationPlan.from_groups(selected))
    native_rms = torch.nn.functional.rms_norm
    native_linear = torch.nn.functional.linear
    trace = []

    def rms(x, *args, **kwargs):
        trace.append("fused norm")
        return native_rms(x, *args, **kwargs)

    def linear(*args, **kwargs):
        trace.append("native linear")
        return native_linear(*args, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "rms_norm", rms)
    monkeypatch.setattr(torch.nn.functional, "linear", linear)
    monkeypatch.setattr(mrun, "_module_tp_group", lambda _: None)

    class Fused:
        layer_norm_weight = torch.ones(4, dtype=torch.bfloat16)
        normalization = "RMSNorm"
        eps = 1e-5
        weight = torch.eye(4, dtype=torch.bfloat16)
        bias = {"none": None, "empty": torch.empty(0)}.get(bias_kind, torch.arange(4.0))
        te_return_bias = bias_kind == "return"

        def forward(self, *_):
            raise AssertionError("fused norm and projection were not decoupled")

        def _forward_impl(self, *_):
            raise AssertionError("unused implementation")

    class Attention:
        def __init__(self):
            self.linear_qkv = Fused()
            self.linear_proj = Fused()

    def gemm(x, w):
        trace.append("deterministic linear")
        return x @ w

    if selected == "G1":
        mrun._patch_fused_norm_with_native_linear(integration, Attention, "linear_qkv")
    else:
        mrun._patch_strict_attention_projections(
            self_attention_cls=Attention,
            column_linear_cls=Fused,
            row_linear_cls=Fused,
            det_gemm=gemm,
            integration=integration,
            use_strict_norm=False,
            deterministic_collectives=False,
        )
    x = torch.ones(2, 4, dtype=torch.bfloat16)
    output, bias = Attention().linear_qkv.forward(x)
    expected = native_rms(x, (4,), Fused.layer_norm_weight, Fused.eps)
    if bias_kind == "add":
        expected = (expected + Fused.bias).to(x.dtype)
    torch.testing.assert_close(output, expected)
    if bias_kind == "return":
        torch.testing.assert_close(bias, Fused.bias.to(x.dtype))
    else:
        assert bias is None
    assert trace == [
        "fused norm",
        "native linear" if selected == "G1" else "deterministic linear",
    ]
    groups = integration.readback()["groups"]
    assert groups[selected]["call_count"] == 1
    assert groups["G2" if selected == "G1" else "G1"]["actual_backend"] == "unobserved"


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("compiled", [False, True])
def test_rejects_reported_strict_provenance_fallback(legacy, compiled):
    def selected(x):
        return x + 1

    selected.provenance = {"execution": {"fallback": True, "actual_backend": "native.test"}}
    plan = (
        IntegrationPlan.from_case_ids(attention="R/R")
        if legacy
        else IntegrationPlan.from_mode("strict")
    )
    integration = _integration("vllm", plan, attention=selected)

    def forward(x):
        return integration.execute("attention", torch.neg if legacy else None, x) * 2

    run = torch.compile(forward, fullgraph=True, backend="eager") if compiled else forward
    with pytest.raises(RuntimeError, match="operator reported fallback|route reported fallback"):
        run(torch.ones(2))
    report = integration.readback()
    if legacy:
        assert report["fallbacks"]
    else:
        evidence = report["groups"]["G3"]["subpaths"]["attention_core"]
        assert evidence["fallback_reason"] == "operator reported fallback to native.test"
        assert evidence["fallback"] and evidence["call_count"] == 0


@pytest.mark.parametrize("backend", ["eager", "inductor"])
def test_compiled_execution_records_every_call(backend):
    from rl_engine.reference.norm.rms_norm import strict_rms_norm

    integration = _integration("vllm", IntegrationPlan.from_groups("G1"))
    integration.record_group_hook(G1, "rmsnorm", "test.RMSNorm.forward")
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    weight = torch.ones(4)

    def forward(hidden):
        return integration.execute_group(
            G1,
            "rmsnorm",
            lambda: (strict_rms_norm(hidden, weight, eps=1e-6), hidden),
            None,
            backend="rlkernel.rms_norm.strict.v1",
        )[0]

    compiled = torch.compile(forward, fullgraph=True, backend=backend)
    for count, hidden in enumerate((x, -x), start=1):
        torch.testing.assert_close(compiled(hidden), strict_rms_norm(hidden, weight, eps=1e-6))
        norm = integration.readback()["groups"]["G1"]["subpaths"]["rmsnorm"]
        assert norm["call_count"] == count
        assert norm["actual_backend"] == "rlkernel.rms_norm.strict.v1"
    torch.testing.assert_close(forward(x), strict_rms_norm(x, weight, eps=1e-6))
    assert integration.readback()["groups"]["G1"]["subpaths"]["rmsnorm"]["call_count"] == 3
    integration.assert_groups_ready({G1: ("rmsnorm",)})


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("strict", [False, True])
def test_affine_less_rmsnorm_rejection_preserves_reason(compiled, strict):
    plan = IntegrationPlan.from_mode("strict") if strict else IntegrationPlan.from_groups("G1")
    integration = _integration("vllm", plan)

    class Norm:
        weight = None
        has_weight = False
        variance_size_override = None

        def forward_native(self, x, residual):
            raise AssertionError("native is unavailable")

    vrun._patch_qwen3_strict_model(
        rms_norm_cls=Norm,
        linear_method_cls=NS(apply=None),
        attention_cls=type("Attention", (), {}),
        integration=integration,
        use_strict_projections=False,
        deterministic_collectives=False,
    )
    norm = Norm()

    def forward(x):
        if strict:
            return norm.forward_cuda(x) + 1

        def reject():
            raise UnsupportedGroupPath("strict RMSNorm requires an affine weight")

        return integration.execute_group(G1, "rmsnorm", reject, None, backend="unused") + 1

    run = torch.compile(forward, fullgraph=True, backend="eager") if compiled else forward
    reason = "strict RMSNorm requires an affine weight"
    guard = "strict route" if strict else "missing native callback"
    with pytest.raises(RuntimeError, match=f"vllm G1.rmsnorm {guard}: {reason}"):
        run(torch.ones(1, 4))
    evidence = integration.readback()["groups"]["G1"]["subpaths"]["rmsnorm"]
    assert evidence["fallback"] and evidence["fallback_reason"] == reason
    assert evidence["call_count"] == 0


@pytest.mark.parametrize("tp_world", [1, 2])
def test_compiled_vllm_row_projection_records_collective(monkeypatch, vllm_modules, tp_world):
    from vllm.distributed import parallel_state

    integration = _integration("vllm", IntegrationPlan.from_groups("G2,G5"))
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(vrun, "_vllm_cp_world", lambda: 1)
    monkeypatch.setattr(vrun, "_RLK_O_PROJ_COLLECTIVE_BACKEND", None)
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: NS(device_group=object()))
    monkeypatch.setenv("RL_KERNEL_STRICT_CANONICAL_TP", str(tp_world))
    monkeypatch.setenv("RL_KERNEL_VLLM_CUDAGRAPH_MAX_CAPTURE_SIZE", "1")

    class Method:
        def apply(self, *_):
            raise AssertionError("native GEMM executed")

    class Row:
        input_is_parallel = reduce_results = True
        return_bias = skip_bias_add = False
        tp_size, tp_rank = tp_world, 0
        bias = None
        weight = torch.eye(4)
        quant_method = Method()

        def forward(self, x):
            assert self.tp_size == 1
            return self.quant_method.apply(self, x)

    class Attention:
        def __init__(self):
            self.qkv_proj = NS()
            self.o_proj = Row()

    collective = NS(
        _handle=3,
        backend_id="test_collective",
        prepare_direct_staging_views=Mock(),
        direct_staging_view=lambda *_a, **_kw: None,
    )
    monkeypatch.setattr(vrun, "collective_for_group", lambda _: collective)
    monkeypatch.setattr(
        vrun, "deterministic_all_reduce_inplace", lambda x, **_kwargs: x.mul_(tp_world)
    )
    vrun._patch_qwen3_strict_model(
        rms_norm_cls=NS(forward_native=None),
        linear_method_cls=Method,
        attention_cls=Attention,
        row_parallel_cls=Row,
        det_gemm=NS(linear=lambda x, weight, *, out: x @ weight.T),
        integration=integration,
        use_strict_norm=False,
    )

    compiled = torch.compile(Attention().o_proj.forward, fullgraph=True, backend="eager")
    for count in (1, 2):
        x = torch.ones(1, 4)
        torch.testing.assert_close(compiled(x), x * tp_world)
        evidence = integration.readback()["groups"]["G5"]["subpaths"]["o_proj_collective"]
        assert evidence["actual_backend"] == (
            "none" if tp_world == 1 else "rlkernel.test_collective"
        )
        assert evidence["call_count"] == (0 if tp_world == 1 else count)
        if tp_world == 1:
            assert evidence["tp_world"] == evidence["cp_world"] == 1


def test_compile_eager_records_relaxed_fallback_on_each_execution():
    integration = _integration("vllm", IntegrationPlan.from_groups("G1"))

    def forward(x):
        def selected():
            raise UnsupportedGroupPath("test native RMSNorm")

        return integration.execute_group(
            G1, "rmsnorm", selected, lambda: x + 1, backend="rlkernel.rms_norm.strict.v1"
        )

    compiled = torch.compile(forward, fullgraph=True, backend="eager")
    for count in (1, 2):
        torch.testing.assert_close(compiled(torch.tensor([count])), torch.tensor([count + 1]))
        report = integration.readback()
        norm = report["groups"]["G1"]["subpaths"]["rmsnorm"]
        assert norm["call_count"] == count
        assert norm["fallback"] and report["deviated_from_preset"]


def _gloo_megatron_preflight(rank, rendezvous, compiled):
    from datetime import timedelta

    from rl_engine.integrations.common.linear_logp import LinearLogpWrapper

    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=15)
    )
    try:

        def check(mode):
            group = dist.group.WORLD
            plan = (
                IntegrationPlan.from_mode("strict")
                if mode == "strict"
                else IntegrationPlan.from_groups("G4")
            )
            provider = Mock(side_effect=AssertionError("operator passed rejected preflight"))
            operator = mops.MegatronLogpOperator(
                provider, linear_logp=LinearLogpWrapper(), group_routing=True
            )
            integration = _integration("megatron", plan, logp=operator)
            request = NS(
                tensor_parallel_group=group,
                context=(
                    NS(
                        hidden=torch.ones(2, 4),
                        projection=NS(weight=torch.ones(8, 4)),
                        vocab_partition=NS(local_start=0, padded_size=16, real_size=16),
                    )
                    if rank == 0
                    else NS()
                ),
            )

            def native(_request, value):
                assert mode == "relaxed"
                return value + 1

            def forward(value):
                return integration.execute("logp", native, request, value)

            # The selected operator takes a structural request. The test input
            # makes the native path produce a tensor in the compiled graph.
            integration.install_operator("logp", lambda request, _: operator(request))
            run = torch.compile(forward, fullgraph=True, backend="eager") if compiled else forward
            with pytest.MonkeyPatch.context() as patch:
                if not compiled:
                    patch.setattr(torch.cuda, "is_initialized", lambda: True)
                    patch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
                reduce = dist.all_reduce

                def checked_reduce(tensor, *, op, group, reduce=reduce):
                    assert tensor.device.type == "cpu" and op == dist.ReduceOp.MAX
                    return reduce(tensor, op=op, group=group)

                consensus = Mock(side_effect=checked_reduce)
                patch.setattr(dist, "all_reduce", consensus)
                value = torch.ones(2, 4)
                if mode == "strict":
                    with pytest.raises(RuntimeError, match="missing structural context"):
                        run(value)
                    consensus.assert_called_once()
                else:
                    for _ in range(2):
                        assert torch.equal(run(value), value + 1)
                    assert consensus.call_count == (1 if compiled else 2)
            provider.assert_not_called()

        for mode in ("strict", "relaxed"):
            check(mode)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires the Gloo process-group backend")
def test_megatron_tp2_gloo_g4_preflight_with_no_tensors_on_one_rank(tmp_path, compiled):
    torch.multiprocessing.spawn(
        _gloo_megatron_preflight,
        args=((tmp_path / "gloo").as_uri(), compiled),
        nprocs=2,
        join=True,
    )


def test_group_preflight_skips_cuda_only_group_during_stream_capture(monkeypatch):
    monkeypatch.setattr(dist, "get_backend_config", lambda _group: "cuda:nccl")
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    reduce = Mock()
    monkeypatch.setattr(dist, "all_reduce", reduce)
    assert resolve_group_preflight("local rejection", None, 2) == "local rejection"
    assert resolve_group_preflight(None, None, 2) is None
    reduce.assert_not_called()


def _gloo_projection_preflight(rank, rendezvous, framework, compiled):
    from datetime import timedelta

    if framework == "vllm":
        from vllm.distributed import parallel_state

    timeout = timedelta(seconds=15)
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timeout
    )
    try:
        native_group = dist.new_group(backend="gloo", timeout=timeout)
        staged_group = dist.new_group(backend="gloo", timeout=timeout)
        assert native_group is not staged_group
        local = torch.full((1, 4), rank + 1.0)
        skewed = local if rank == 0 else local[0]
        expected = torch.full_like(local, 3.0)
        native_calls = []
        staged_calls = []
        gemm_calls = []
        unquantized_calls = []

        def reduce(x, group, calls):
            calls.append(group)
            output = x.reshape(1, 4)
            dist.all_reduce(output, group=group)
            return output.view_as(x)

        def staged(x):
            return reduce(x, staged_group, staged_calls)

        def gemm(x, weight, *, out=None):
            gemm_calls.append(rank)
            output = x @ weight.T
            return output if out is None else out.copy_(output)

        for strict in (False, True):

            class Linear:
                input_is_parallel = reduce_results = return_bias = True
                tp_size, tp_rank, tp_group = 2, rank, staged_group
                bias = None
                skip_bias_add = False
                weight = torch.eye(4)

                def apply(self, layer, x, bias=None):
                    unquantized_calls.append(rank)
                    return x @ layer.weight.T

                def _forward_impl(self, *_):
                    raise AssertionError("unused Megatron projection")

                def forward(self, x):
                    return (
                        reduce(self.quant_method.apply(self, x), native_group, native_calls),
                        None,
                    )

            class Attention:
                def __init__(self):
                    self.qkv_proj = self.linear_qkv = Linear()
                    self.o_proj = self.linear_proj = Linear()
                    self.o_proj.quant_method = self.linear_qkv.quant_method = Linear()

            plan = (
                IntegrationPlan.from_mode("strict")
                if strict
                else IntegrationPlan.from_groups("G2,G5")
            )
            integration = _integration(framework, plan)
            with pytest.MonkeyPatch.context() as patch:
                patch.setenv("RL_KERNEL_STRICT_CANONICAL_TP", "2")
                if framework == "vllm":
                    patch.setenv("RL_KERNEL_VLLM_CUDAGRAPH_MAX_CAPTURE_SIZE", "1")
                    patch.setattr(torch.version, "hip", None)
                    patch.setattr(vrun, "_vllm_cp_world", lambda: 1)
                    patch.setattr(
                        parallel_state,
                        "get_tp_group",
                        lambda: NS(device_group=staged_group, cpu_group=dist.group.WORLD),
                    )
                    collective = NS(
                        group=staged_group,
                        backend_id="test",
                        _handle=9,
                        prepare_direct_staging_views=Mock(),
                        direct_staging_view=lambda *_a, **_kw: torch.empty_like(local),
                    )
                    patch.setattr(vrun, "collective_for_group", Mock(return_value=collective))
                    patch.setattr(vrun, "deterministic_staging_reserve", lambda *_a, **_kw: None)
                    patch.setattr(
                        vrun, "deterministic_all_reduce_staged", lambda x, **_kw: staged(x)
                    )
                    vrun._patch_qwen3_strict_model(
                        rms_norm_cls=NS(forward_native=None),
                        linear_method_cls=Linear,
                        attention_cls=Attention,
                        row_parallel_cls=Linear,
                        det_gemm=NS(linear=gemm),
                        integration=integration,
                        use_strict_norm=False,
                    )
                    module = Attention()
                    projections = {"o_proj": module.o_proj}
                else:
                    mrun._patch_strict_attention_projections(
                        self_attention_cls=Attention,
                        column_linear_cls=Linear,
                        row_linear_cls=Linear,
                        det_gemm=NS(linear=gemm),
                        copy_to_tp=staged,
                        reduce_from_tp=staged,
                        integration=integration,
                        use_strict_norm=False,
                    )
                    module = Attention()
                    projections = {"o_proj": module.linear_proj, "qkv_proj": module.linear_qkv}

                for subpath, projection in projections.items():
                    gemm_calls.clear()
                    unquantized_calls.clear()
                    native_calls.clear()
                    staged_calls.clear()
                    if framework == "vllm":
                        reason = "projection requires matching hidden and weight dimensions"
                    elif subpath == "o_proj":
                        projection.input_is_parallel = rank == 0
                        reason = "strict Attention output projection requires TP-sharded input"
                    else:
                        projection.gather_output = rank == 1
                        reason = "strict Attention QKV does not support gathered column output"
                    run = projection.forward
                    if compiled:
                        run = torch.compile(run, fullgraph=True, backend="eager")
                    if strict:
                        with pytest.raises(RuntimeError, match=reason):
                            run(skewed)
                    else:
                        assert torch.equal(run(skewed)[0], expected.view_as(skewed))
                    assert not gemm_calls
                    assert unquantized_calls == ([] if strict else [rank])
                    assert native_calls == ([] if strict else [native_group])
                    assert not staged_calls
                    groups = integration.readback()["groups"]
                    readback = groups["G2"]["subpaths"][subpath]
                    assert readback["fallback"] and readback["fallback_reason"] == reason
                    assert readback["call_count"] == int(not strict)
                    if subpath == "o_proj" and not strict:
                        collective = groups["G5"]["subpaths"]["o_proj_collective"]
                        assert collective["fallback_reason"] == f"G2.o_proj: {reason}"
                    projection.input_is_parallel = True
                    projection.gather_output = False
                    # Each rank traces the symmetric case independently of the skewed trace.
                    if compiled:
                        torch._dynamo.reset()
                    assert torch.equal(run(local.clone())[0], expected)
                    assert gemm_calls == [rank]
                    assert staged_calls == [staged_group]
                    groups = integration.readback()["groups"]
                    assert groups["G2"]["subpaths"][subpath]["call_count"] == 1 + int(not strict)
                    if framework == "vllm":
                        collective = groups["G5"]["subpaths"]["o_proj_collective"]
                        assert collective["call_count"] == 1 + int(not strict)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("framework", ["vllm", "megatron"])
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires the Gloo process-group backend")
def test_tp2_projection_gloo_agrees_before_native_or_staged_collective(
    tmp_path, framework, compiled
):
    torch.multiprocessing.spawn(
        _tp_worker,
        args=(_gloo_projection_preflight, (tmp_path / "gloo").as_uri(), framework, compiled),
        nprocs=2,
        join=True,
    )


def _gloo_ffn_preflight(rank, rendezvous, framework, compiled):
    from datetime import timedelta

    if framework == "vllm":
        from vllm.distributed import parallel_state
        from vllm.model_executor.models import qwen2

    timeout = timedelta(seconds=15)
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timeout
    )
    try:
        native_group = dist.new_group(backend="gloo", timeout=timeout)
        packed_group = dist.new_group(backend="gloo", timeout=timeout)
        local = torch.full((1, 4), rank + 1.0)
        routes = []
        bindings = []

        def reduce(x, route, group):
            routes.append(route)
            output = x.clone()
            dist.all_reduce(output, group=group)
            return output

        def prepare(_gate_up, _down, *, tp_group):
            assert tp_group is packed_group
            dist.barrier(group=tp_group)
            bindings.append(rank)
            return 7, 2

        def packed(x, *_weights, collective_handle, tp_world_size):
            assert collective_handle == 7 and tp_world_size == 2
            return reduce(x, "packed", packed_group)

        def train_ffn(x, *_weights, tp_group, **_kwargs):
            return reduce(x, "packed", tp_group)

        bias_reason = (
            "deterministic Qwen FFN requires bias-free projections"
            if framework == "vllm"
            else "strict Qwen3 FFN requires bias-free projections"
        )

        if framework == "vllm":
            from vllm.model_executor.layers.linear import UnquantizedLinearMethod

            unquantized_method = UnquantizedLinearMethod()

            class QuantizedLinearMethod:
                pass

            quantized_method = QuantizedLinearMethod()
        else:
            unquantized_method = None
            quantized_method = None

        def check(
            scenario,
            *,
            invalid_down_weight=False,
            quantized_weight_shape=None,
            zero_centered_gamma=False,
        ):
            strict = scenario == "strict"
            skewed = scenario != "packed"
            invalid_at_init = rank == 1 and scenario in {"skew_at_init", "strict"}
            initial_bias = invalid_at_init and not (
                invalid_down_weight or quantized_weight_shape is not None or zero_centered_gamma
            )
            down_shape = (4,) if invalid_at_init and invalid_down_weight else (4, 4)
            quantized_at_init = invalid_at_init and quantized_weight_shape is not None
            reason = bias_reason
            if invalid_down_weight:
                reason = "down_proj.weight must be two-dimensional"
            elif quantized_weight_shape is not None:
                reason = "deterministic Qwen FFN requires unquantized weights"
            elif zero_centered_gamma:
                reason = "strict linear_fc1 does not support zero-centered gamma"
            routes.clear()
            bindings.clear()
            plan = (
                IntegrationPlan.from_mode("strict")
                if strict
                else IntegrationPlan.from_groups("G1,G2,G5" if zero_centered_gamma else "G2,G5")
            )
            integration = _integration(framework, plan)

            class MLP:
                def __init__(self):
                    gate_up_weight = (
                        torch.empty(quantized_weight_shape, dtype=torch.uint8)
                        if quantized_at_init and len(quantized_weight_shape) == 3
                        else torch.empty(8, 4)
                    )
                    down_weight = (
                        torch.empty(quantized_weight_shape, dtype=torch.uint8)
                        if quantized_at_init and len(quantized_weight_shape) == 2
                        else torch.empty(down_shape)
                    )
                    gate_up_method = (
                        quantized_method
                        if quantized_at_init and len(quantized_weight_shape) == 3
                        else unquantized_method
                    )
                    down_method = (
                        quantized_method
                        if quantized_at_init and len(quantized_weight_shape) == 2
                        else unquantized_method
                    )
                    self.gate_up_proj = self.linear_fc1 = NS(
                        weight=gate_up_weight, bias=None, quant_method=gate_up_method
                    )
                    self.down_proj = self.linear_fc2 = NS(
                        weight=down_weight,
                        bias=torch.zeros(4) if initial_bias else None,
                        quant_method=down_method,
                    )
                    self.config = NS(add_bias_linear=initial_bias, gated_linear_unit=True)
                    if zero_centered_gamma:
                        self.linear_fc1.layer_norm_weight = torch.zeros(4)
                        self.linear_fc1.normalization = "RMSNorm"
                        self.linear_fc1.zero_centered_gamma = not strict or rank == 1
                        self.linear_fc1.eps = 1e-6

                def forward(self, x, **_kwargs):
                    output = reduce(x, "native", native_group)
                    return output if framework == "vllm" else (output, None)

            with pytest.MonkeyPatch.context() as patch:
                if framework == "vllm":
                    backend = NS(prepare_packed_inference=prepare, packed_inference=packed)
                    handle = NS(get=lambda *_a, **_kw: backend, provenance={})
                    patch.setattr(qwen2, "Qwen2MLP", MLP)
                    patch.setattr(vops, "_vllm_cp_world", lambda: 1)
                    patch.setattr(vops, "_require_ffn_accelerator", lambda *_: "cuda")
                    patch.setattr(vops, "det_gemm_backend_id", lambda: "test")
                    patch.setattr(vrun, "_configure_strict_ffn_compilation", lambda: None)
                    patch.setattr(
                        vrun, "VllmFFNOperator", lambda **kw: vops.VllmFFNOperator(handle, **kw)
                    )
                    coordinator = NS(cpu_group=dist.group.WORLD, device_group=packed_group)
                    if scenario == "skew_at_call":
                        MLP.tp_group = coordinator
                    patch.setattr(
                        parallel_state,
                        "get_tp_group",
                        lambda: coordinator if scenario in {"packed", "skew_at_init"} else None,
                    )
                    vrun._patch_qwen_ffn(integration)
                else:
                    MLP.tp_group = packed_group
                    patch.setattr(mops, "_require_nvidia_cuda", lambda *_: None)
                    patch.setattr(mops, "det_gemm_backend_id", lambda: "test")
                    state = NS(
                        get_tensor_model_parallel_world_size=lambda: 2,
                        get_context_parallel_world_size=lambda: 1,
                    )
                    patch.setattr(mops, "_megatron_parallel_state", lambda: state)
                    handle = NS(get=lambda *_a, **_kw: train_ffn, provenance={})
                    integration.install_operator(
                        "ffn", mops.MegatronFFNOperator(handle, integration=integration)
                    )
                    mrun._patch_forward(MLP, integration=integration, module="ffn")

                module = MLP()
                if framework == "vllm":
                    assert bindings == ([rank] if scenario in {"packed", "skew_at_call"} else [])
                if scenario == "skew_at_call" and rank == 1:
                    if invalid_down_weight:
                        module.down_proj.weight = torch.empty(4)
                    else:
                        module.down_proj.bias = torch.zeros(4)
                        module.config.add_bias_linear = True

                def forward(x):
                    if framework == "megatron":
                        return module.forward(x, padding_mask=None)[0]
                    return module.forward(x)

                run = forward
                if compiled:
                    torch._dynamo.reset()
                    run = torch.compile(run, fullgraph=True, backend="eager")
                if invalid_down_weight:
                    expected_error = RuntimeError if compiled else ValueError
                    with pytest.raises(expected_error, match=reason):
                        run(local)
                    assert not routes
                    groups = integration.readback()["groups"]
                    ffn = groups["G2"]["subpaths"]["ffn"]
                    assert ffn["call_count"] == 0
                    assert ffn["fallback"] is False
                    return
                if strict:
                    with pytest.raises(RuntimeError, match=reason):
                        run(local)
                    assert not routes
                else:
                    expected = torch.full_like(local, 2.0 if zero_centered_gamma else 3.0)
                    torch.testing.assert_close(run(local), expected)
                    assert routes == (["native"] if skewed else ["packed"])

                groups = integration.readback()["groups"]
                ffn = groups["G2"]["subpaths"]["ffn"]
                assert ffn["fallback_reason"] == (reason if skewed else None)
                assert ffn["fallback"] is skewed
                assert ffn["call_count"] == int(not strict)
                if not strict:
                    collective = groups["G5"]["subpaths"]["ffn_collective"]
                    assert collective["fallback_reason"] == (
                        f"G2.ffn: {reason}" if skewed else None
                    )
                    assert collective["fallback"] is skewed
                    assert collective["call_count"] == 1
                if zero_centered_gamma:
                    rmsnorm = groups["G1"]["subpaths"].get("rmsnorm")
                    if strict:
                        assert rmsnorm is None
                    else:
                        assert rmsnorm["call_count"] == 1
                        assert rmsnorm["fallback"] is True
                        assert rmsnorm["fallback_reason"] == reason

        for scenario in ("packed", "skew_at_init", "skew_at_call", "strict"):
            check(scenario)
        if framework == "vllm":
            check("skew_at_init", invalid_down_weight=True)
            check("skew_at_call", invalid_down_weight=True)
            check("strict", invalid_down_weight=True)
            check("skew_at_init", quantized_weight_shape=(512, 4, 34))
            check("strict", quantized_weight_shape=(512, 4, 34))
            check("skew_at_init", quantized_weight_shape=(4, 4))
            check("strict", quantized_weight_shape=(4, 4))
        else:
            check("packed", zero_centered_gamma=True)
            check("strict", zero_centered_gamma=True)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("framework", ["vllm", "megatron"])
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires the Gloo process-group backend")
def test_tp2_ffn_gloo_agrees_before_native_or_packed_collective(tmp_path, framework, compiled):
    torch.multiprocessing.spawn(
        _tp_worker,
        args=(_gloo_ffn_preflight, (tmp_path / "gloo").as_uri(), framework, compiled),
        nprocs=2,
        join=True,
    )


@pytest.mark.parametrize("framework", ["megatron", "vllm"])
def test_relaxed_native_rope_fails_strict_collector(tmp_path, monkeypatch, framework):
    from rl_engine.validation.ablation.readback import ReadbackCollector, ReadbackVerificationError
    from rl_engine.validation.ablation.selection import GroupSelection
    from rl_engine.validation.cross_config.schema import ScoreSide

    integration = _integration(framework, IntegrationPlan.from_groups("G1"))
    integration.record_group_hook(G1, "rmsnorm", "norm.forward")
    integration.record_group_execution(G1, "rmsnorm", "rlkernel.rms_norm.strict.v1")
    integration.record_group_hook(G1, "rope", "rotary.forward")

    def unsupported():
        raise UnsupportedGroupPath("CUDA RoPE unsupported layout")

    integration.execute_group(
        G1, "rope", unsupported, lambda: torch.zeros(1), backend="rlkernel.rope.aligned.v1"
    )
    integration.assert_groups_ready()
    monkeypatch.setenv("RL_KERNEL_READBACK_DIR", str(tmp_path))
    integration._persist_readback()
    with pytest.raises(ReadbackVerificationError, match="fallback detected.*G1.rope"):
        ReadbackCollector().collect(
            tmp_path,
            side=ScoreSide(integration.target),
            selection=GroupSelection.from_groups(["G1"]),
            require_strict=True,
        )


def test_vllm_sm90_head_order_and_preflight(monkeypatch):
    monkeypatch.setattr(vrun, "require_sm90_rope", lambda op, x: op)
    rotary = NS(head_size=4, rotary_dim=4, base=500_000.0)
    q = torch.arange(48).reshape(3, 16).float()
    k = q[:, :8]
    positions = torch.tensor([[4, 1, 2]])
    op = Mock(side_effect=lambda x, pos, theta: x + pos[:, None])
    actual = vrun._sm90_rotary_embedding(op, rotary, positions, q, k)
    for value, output, call in zip((q, k), actual, op.call_args_list, strict=True):
        x, pos = call.args
        assert call.kwargs["theta"] == rotary.base
        assert torch.equal(x, value.view(3, -1, 4).transpose(0, 1))
        assert torch.equal(pos, positions.flatten())
        assert torch.equal(output, value + positions.T)
    for invalid in (k[:2], k[:, :5], k.double(), k.unsqueeze(1)):
        with pytest.raises(UnsupportedGroupPath):
            vrun._sm90_rotary_embedding(op, rotary, positions, q, invalid)
    assert op.call_count == 2


def test_vllm_sm90_uses_the_prepared_table_in_one_call(monkeypatch):
    monkeypatch.setattr(vrun, "require_sm90_rope", lambda op, x: op)
    cos, sin = torch.rand(8, 2), torch.rand(8, 2)
    rotary = torch.nn.Module()
    rotary.head_size, rotary.rotary_dim, rotary.base = 4, 4, 500_000.0
    rotary.max_position_embeddings = 8
    rotary.cos_sin_cache = Mock(spec=torch.Tensor, is_cuda=True, device=torch.device("cuda"))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (9, 0))
    vrun._prepare_sm90_rope_table(NS(position_table=lambda *_a, **_k: (cos, sin)), rotary)
    # vLLM saves and restores named_buffers() around sleep; a cast must not round the table.
    assert {vrun._SM90_ROPE_COS, vrun._SM90_ROPE_SIN} <= set(dict(rotary.named_buffers()))
    assert not rotary.state_dict()
    rotary.to(torch.bfloat16).to(torch.float32)
    q = torch.arange(48).reshape(3, 16).float()
    k = q[:, :8]
    positions = torch.tensor([[4, 1, 2]], dtype=torch.int32)
    op = Mock()
    op.rotate_pair.side_effect = lambda query, key, *_a, **_k: (query + 1, key + 2)
    actual = vrun._sm90_rotary_embedding(op, rotary, positions, q, k)
    assert torch.equal(actual[0], q + 1) and torch.equal(actual[1], k + 2)
    op.rotate_pair.assert_called_once()
    _, _, rows, *table = op.rotate_pair.call_args.args
    assert rows.dtype == torch.int64 and rows.tolist() == [4, 1, 2]
    assert table[0].dtype == table[1].dtype == torch.float32
    assert torch.equal(table[0], cos) and torch.equal(table[1], sin)
    # The FP32 views are reused, follow an in-place restore, and are renewed with the buffers.
    views = vrun._sm90_rope_table(rotary)
    assert vrun._sm90_rope_table(rotary) is views
    restored = cos + 1
    getattr(rotary, vrun._SM90_ROPE_COS).copy_(restored.view(torch.int32))
    assert torch.equal(views[0], restored)
    rotary._apply(torch.clone)
    renewed = vrun._sm90_rope_table(rotary)
    assert renewed is not views and torch.equal(renewed[0], restored)
    assert op.rotate_pair.call_args.kwargs == {"head_dim": 4}
    with pytest.raises(UnsupportedGroupPath):
        vrun._sm90_rotary_embedding(op, rotary, positions, q, k[:2])
    op.assert_not_called()


def _rotate_rows(x, positions, cos, sin, *, head_dim):
    heads = x.view(x.size(0), -1, head_dim)
    low, high = heads.chunk(2, dim=-1)
    c, s = cos[positions][:, None], sin[positions][:, None]
    return torch.cat((low * c - high * s, high * c + low * s), dim=-1).view_as(x)


@pytest.mark.parametrize("packed", [False, True])
def test_megatron_sm90_preserves_frequency_offsets_and_heads(monkeypatch, packed):
    monkeypatch.setattr(mrun, "require_sm90_rope", lambda op, x: op)
    angles = torch.arange(6).reshape(3, 2).float() + 10
    freqs = angles.repeat(1, 2)[:, None, None, :]
    x = torch.arange(72).reshape(3, 2, 3, 4).float()
    lengths = None
    expected = angles
    if packed:
        x = x.flatten(0, 1)
        lengths = torch.tensor([0, 1, 4, 6], dtype=torch.int32)
        expected = angles[[0, 0, 1, 2, 0, 1]]
    op = Mock()
    op.rotate.side_effect = _rotate_rows
    actual = mrun._sm90_megatron_rope(op, x, freqs, lengths, None)
    rows, positions, cos, sin = op.rotate.call_args.args
    assert rows.shape == (x.size(0), x[0].numel())
    assert torch.equal(cos[positions], expected.cos())
    assert torch.equal(sin[positions], expected.sin())
    reference = _rotate_rows(
        x.reshape(x.size(0), -1),
        torch.arange(x.size(0)),
        expected.cos(),
        expected.sin(),
        head_dim=4,
    )
    assert torch.equal(actual, reference.view_as(x))
    with pytest.raises(UnsupportedGroupPath):
        mrun._sm90_megatron_rope(op, x, freqs, lengths, None, inverse=True)
    with pytest.raises(UnsupportedGroupPath):
        mrun._sm90_megatron_rope(op, x, freqs[..., :2], lengths, None)
    assert op.rotate.call_count == 1


def test_megatron_sm90_rope_table_follows_the_layout(monkeypatch):
    build = Mock(side_effect=mrun._sm90_rope_table)
    monkeypatch.setattr(mrun, "_sm90_rope_table", build)
    tables = mrun._Sm90RopeTables()
    freqs = (torch.arange(8).reshape(4, 2).float() + 1).repeat(1, 2)[:, None, None, :]
    lengths = torch.tensor([0, 2, 6], dtype=torch.int32)

    def check(freqs, lengths, tokens, builds, max_len=None):
        actual = tables(freqs, lengths, tokens, max_len)
        fresh = build.side_effect(freqs, lengths, tokens, max_len)
        assert all(torch.equal(a, b) for a, b in zip(actual, fresh, strict=True))
        assert build.call_count == builds
        return actual

    first = check(freqs, lengths, 6, 1)
    # Q, K and a checkpointed layer's detached view share the table.
    assert check(freqs, lengths, 6, 1) is first
    assert check(freqs.detach(), lengths, 6, 1) is first
    # Equal values in other memory, another size or another limit do not.
    check(freqs.clone(), lengths, 6, 2)
    check(freqs, lengths, 7, 3)
    check(freqs, lengths, 7, 4, max_len=4)
    # In-place writes, also through a view, invalidate the entry.
    lengths[1] = 3
    check(freqs, lengths, 7, 5, max_len=4)
    freqs.detach().mul_(2)
    check(freqs, lengths, 7, 6, max_len=4)
    # A table made in inference mode must not reach a later backward.
    with torch.inference_mode():
        check(freqs, lengths, 6, 7)
    assert not any(value.is_inference() for value in check(freqs, lengths, 6, 8))


@pytest.mark.parametrize("strict", [False, True])
def test_megatron_cuda_rope_rejects_fusion(monkeypatch, strict):
    native = Mock(side_effect=lambda tensor, *_a, **_k: tensor + 1)
    attention = NS(__name__="attention", apply_rotary_pos_emb=native)
    monkeypatch.setitem(sys.modules, "megatron.core.transformer.attention", attention)
    monkeypatch.setattr(torch.version, "hip", None)
    plan = IntegrationPlan.from_mode("strict") if strict else IntegrationPlan.from_groups("G1")
    integration = _integration("megatron", plan)
    mrun._patch_strict_rocm_rope(integration)
    x = torch.zeros(2)
    config = NS(apply_rope_fusion=True)
    if strict:
        with pytest.raises(RuntimeError, match="apply_rope_fusion=False"):
            attention.apply_rotary_pos_emb(x, x, config)
    else:
        torch.testing.assert_close(attention.apply_rotary_pos_emb(x, x, config), x + 1)
    assert native.call_count == int(not strict)
    report = integration.readback()
    rope = report["groups"]["G1"]["subpaths"]["rope"]
    assert rope["fallback"] and rope["call_count"] == int(not strict)
    assert report["deviated_from_preset"] == (not strict)


@pytest.mark.parametrize("framework", ["megatron", "vllm"])
@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("compiled", [False, True])
def test_native_cuda_rope_never_reports_aligned(monkeypatch, framework, strict, compiled):
    monkeypatch.setattr(torch.version, "hip", None)
    plan = IntegrationPlan.from_mode("strict") if strict else IntegrationPlan.from_groups("G1")
    integration = _integration(framework, plan)

    # The input mutation makes it possible to count native executions in a full graph.
    def native(x, *args, **kwargs):
        return x.add_(1)

    if framework == "megatron":
        attention = NS(__name__="attention", apply_rotary_pos_emb=native)
        monkeypatch.setitem(sys.modules, "megatron.core.transformer.attention", attention)
        mrun._patch_strict_rocm_rope(integration)
        config = NS(apply_rope_fusion=False)

        def forward(x):
            return attention.apply_rotary_pos_emb(x, x, config) + 2

    else:

        class Rotary:
            is_neox_style = True

            def forward_cuda(self, positions, query, key):
                return native(query), key

        vrun._patch_qwen3_strict_model(
            rms_norm_cls=type("Norm", (), {"forward_native": None}),
            rotary_cls=Rotary,
            linear_method_cls=NS(apply=None),
            attention_cls=type("Attention", (), {}),
            integration=integration,
            use_strict_projections=False,
            deterministic_collectives=False,
        )
        rotary = Rotary()

        def forward(x):
            query, _ = rotary.forward_cuda(None, x, x)
            return query + 2

    run = torch.compile(forward, fullgraph=True, backend="eager") if compiled else forward
    x = torch.zeros(4)
    if strict:
        with pytest.raises(RuntimeError, match="G1.rope strict route: CUDA RoPE"):
            run(x)
        with pytest.raises(RuntimeError, match="G1.rope"):
            integration.assert_groups_ready()
    else:
        torch.testing.assert_close(run(x), torch.full_like(x, 3))
        integration.assert_groups_ready({G1: ["rope"]})
    torch.testing.assert_close(x, torch.full_like(x, int(not strict)))
    payload = integration.readback()
    rope = payload["groups"]["G1"]["subpaths"]["rope"]
    assert rope["actual_backend"] == ("unobserved" if strict else f"{framework}.production.rope")
    assert rope["call_count"] == int(not strict)
    assert rope["fallback"] and "CUDA RoPE" in rope["fallback_reason"]
    assert payload["deviated_from_preset"] == (not strict)


def test_megatron_install_failure_leaves_no_active_integration(monkeypatch):
    from rl_engine.integrations.common import state

    monkeypatch.setattr(state, "_ACTIVE", {})
    monkeypatch.setitem(sys.modules, "megatron.core.transformer.linear_cross_entropy", None)
    plan = IntegrationPlan.from_groups("G4")
    with pytest.raises(ModuleNotFoundError, match="linear_cross_entropy"):
        mrun.install_megatron_integration(plan, attention_classes=(), ffn_classes=())
    assert state.get_active_integration("megatron") is None
    installed = mrun.install_megatron_integration(
        IntegrationPlan.from_mode("off"), attention_classes=(), ffn_classes=()
    )
    assert state.get_active_integration("megatron") is installed


def test_megatron_install_rolls_back_earlier_hooks_and_can_retry(monkeypatch):
    from rl_engine.integrations.common import state

    class SelfAttention:
        pass

    class MLP:
        def forward(self, x):
            return x

    native = Mock()
    attention = NS(__name__="attention", SelfAttention=SelfAttention, apply_rotary_pos_emb=native)
    monkeypatch.setitem(sys.modules, "megatron.core.transformer.attention", attention)
    monkeypatch.setattr(state, "_ACTIVE", {})
    monkeypatch.setattr(torch.version, "hip", None)

    class Norm:
        def forward(self, x):
            return x

    original_norm = Norm.forward
    patch_norm = mrun._patch_strict_te_rms_norm
    monkeypatch.setattr(
        mrun, "_patch_strict_te_rms_norm", lambda **kwargs: patch_norm(Norm, **kwargs)
    )
    patch_projections = Mock(side_effect=RuntimeError("injected projection patch failure"))
    monkeypatch.setattr(mrun, "_patch_strict_attention_projections", patch_projections)
    original_mlp = MLP.__init__
    plan = IntegrationPlan.from_groups("G1,G2")
    with pytest.raises(RuntimeError, match="injected projection"):
        mrun.install_megatron_integration(plan, attention_classes=(), ffn_classes=(MLP,))
    assert state.get_active_integration("megatron") is None
    assert attention.apply_rotary_pos_emb is native
    assert not hasattr(attention, mrun._STRICT_ROCM_ROPE_PATCH_MARKER)
    assert Norm.forward is original_norm
    assert not hasattr(Norm, mrun._STRICT_TE_RMS_NORM_PATCH_MARKER)
    assert MLP.__init__ is original_mlp
    patch_projections.side_effect = None
    installed = mrun.install_megatron_integration(plan, attention_classes=(), ffn_classes=(MLP,))
    assert state.get_active_integration("megatron") is installed
    assert attention.apply_rotary_pos_emb is not native
    assert installed.readback()["groups"]["G1"]["installed_hooks"]


@pytest.mark.parametrize("rocm", [False, True])
def test_vllm_o_proj_falls_back_to_whole_row_forward(monkeypatch, vllm_modules, rocm):
    from vllm.distributed import parallel_state

    integration = _integration("vllm", IntegrationPlan.from_groups("G2,G5"))
    monkeypatch.setattr(torch.version, "hip", "6.3" if rocm else None)
    monkeypatch.setattr(vrun, "_vllm_cp_world", lambda: 1)
    monkeypatch.setattr(vrun, "_RLK_O_PROJ_COLLECTIVE_BACKEND", None)
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: NS(device_group=object()))
    monkeypatch.setenv("RL_KERNEL_STRICT_CANONICAL_TP", "2")
    monkeypatch.setenv("RL_KERNEL_VLLM_CUDAGRAPH_MAX_CAPTURE_SIZE", "2")
    calls = []

    class Method:
        def apply(self, layer, x, bias=None):
            calls.append("native GEMM")
            return x @ layer.weight.T

    class Row:
        input_is_parallel = reduce_results = return_bias = True
        tp_size = 2
        tp_rank = 0
        bias = None
        skip_bias_add = False
        weight = torch.eye(4)
        quant_method = Method()

        def forward(self, x):
            result = self.quant_method.apply(self, x)
            calls.append("native all-reduce")
            return result * 2, None

    class Attention:
        def __init__(self):
            self.qkv_proj = NS(weight=torch.eye(4), tp_size=2)
            self.o_proj = Row()

    staging = torch.empty(2, 4)
    collective = NS(
        direct_staging_view=Mock(return_value=staging),
        prepare_direct_staging_views=Mock(),
        _handle=9,
        backend_id="test",
    )
    monkeypatch.setattr(vrun, "collective_for_group", lambda _: collective)
    monkeypatch.setattr(vrun, "deterministic_staging_reserve", Mock())

    def staged_reduce(x, **kwargs):
        assert x.data_ptr() == staging.data_ptr()
        calls.append("staged all-reduce")
        return x * 2

    def project(x, w, *, out):
        calls.append("staged GEMM")
        assert out is staging
        return out.copy_(x @ w.T)

    monkeypatch.setattr(vrun, "deterministic_all_reduce_staged", staged_reduce)
    if rocm:
        rocm_gemm = importlib.import_module("rl_engine.backends.rocm.gemm.det_gemm")

        def fused(x, w, **kwargs):
            calls.append("fused GEMM and all-reduce")
            return (x @ w.T) * 2

        monkeypatch.setattr(rocm_gemm, "det_gemm_linear_all_reduce_inference", fused)
        register = Mock(return_value=30)
        monkeypatch.setattr(rocm_gemm, "register_det_gemm_all_reduce_staging", register)
        # Exercise the production import path with G2 + G5 but no G1.
        for module, attrs in (
            ("layernorm", NS(RMSNorm=NS(forward_native=None))),
            ("linear", NS(UnquantizedLinearMethod=Method, RowParallelLinear=Row)),
            ("rotary_embedding", NS(RotaryEmbedding=object)),
        ):
            monkeypatch.setitem(sys.modules, f"vllm.model_executor.layers.{module}", attrs)
        config = NS(
            model_config=NS(enforce_eager=False), compilation_config=NS(mode=1, cudagraph_mode=1)
        )
        monkeypatch.setitem(
            sys.modules,
            "vllm.config",
            NS(
                CompilationMode=NS(NONE=0),
                CUDAGraphMode=NS(NONE=0),
                get_current_vllm_config_or_none=lambda: config,
            ),
        )
    vrun._patch_qwen3_strict_model(
        rms_norm_cls=None if rocm else NS(forward_native=None),
        linear_method_cls=Method,
        attention_cls=Attention,
        row_parallel_cls=Row,
        det_gemm=NS(linear=project),
        integration=integration,
        use_strict_norm=False,
    )
    row = Attention().o_proj
    if rocm:
        register.assert_called_once_with(9, staging)
        assert getattr(row, vrun._STRICT_O_PROJ_COMPILED_COLLECTIVE_SLOT) == 30
        assert getattr(row, vrun._STRICT_O_PROJ_FUSED_ALL_REDUCE_MARKER)
    x = torch.ones(2, 4)
    torch.testing.assert_close(row.forward(x)[0], 2 * x)
    assert getattr(row, vrun._STRICT_DIRECT_STAGING_MARKER) is (not rocm)
    torch.testing.assert_close(row.forward(x[0])[0], 2 * x[0])
    assert not getattr(row, vrun._STRICT_DIRECT_STAGING_MARKER)
    strict_calls = ["fused GEMM and all-reduce"] if rocm else ["staged GEMM", "staged all-reduce"]
    assert calls == strict_calls + ["native GEMM", "native all-reduce"]
    report = integration.readback()
    assert report["deviated_from_preset"]
    for group, path in (("G2", "o_proj"), ("G5", "o_proj_collective")):
        item = report["groups"][group]["subpaths"][path]
        assert item["fallback"] and item["call_count"] == 2
        assert "matching hidden and weight dimensions" in item["fallback_reason"]


@pytest.mark.parametrize("strict", [False, True])
def test_vllm_alternate_o_proj_method_is_not_det_gemm(strict):
    plan = IntegrationPlan.from_mode("strict") if strict else IntegrationPlan.from_groups("G2")
    integration = _integration("vllm", plan)

    class Method:
        def apply(self, layer, x, bias=None):
            raise AssertionError("unexpected unquantized method")

    class Alternate(Method):
        def apply(self, layer, x, bias=None):
            return x + 4

    class Row:
        tp_size = 1
        weight = torch.eye(4)
        quant_method = Alternate()

        def forward(self, x):
            return self.quant_method.apply(self, x)

    class Attention:
        def __init__(self):
            self.qkv_proj = NS()
            self.o_proj = Row()

    vrun._patch_qwen3_strict_model(
        rms_norm_cls=NS(forward_native=None),
        linear_method_cls=Method,
        attention_cls=Attention,
        row_parallel_cls=Row,
        integration=integration,
        use_strict_norm=False,
        deterministic_collectives=False,
        det_gemm=Mock(),
    )
    x = torch.ones(2, 4)
    row = Attention().o_proj
    if strict:
        with pytest.raises(RuntimeError, match="patched unquantized"):
            row.forward(x)
    else:
        torch.testing.assert_close(row.forward(x), x + 4)
    evidence = integration.readback()["groups"]["G2"]["subpaths"]["o_proj"]
    assert evidence["fallback"] and evidence["call_count"] == int(not strict)
    assert evidence["actual_backend"] == ("unobserved" if strict else "vllm.production.o_proj")
