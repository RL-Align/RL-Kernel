# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import importlib
from dataclasses import dataclass
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist

from rl_engine.integrations.common.runtime import (
    FrameworkOperatorIntegration,
    UnsupportedGroupPath,
)
from rl_engine.integrations.engines.rollout.vllm import operators as vops
from rl_engine.integrations.engines.rollout.vllm import runtime as vrun
from rl_engine.integrations.engines.train.megatron import operators as mops
from rl_engine.integrations.engines.train.megatron import runtime as mrun
from rl_engine.runtime.groups import OperatorGroup
from rl_engine.runtime.plan import IntegrationPlan

G1, G2, G3, G4, G5, _, _ = OperatorGroup


def _integration(framework, plan, **operators):
    return FrameworkOperatorIntegration(
        framework=framework,
        target="training" if framework == "megatron" else "rollout",
        plan=plan,
        rl_kernel_operators=operators,
    )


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
def test_vllm_install_switches_and_worker_ipc(monkeypatch, selected):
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
    worker = NS(vllm_config=NS(parallel_config=NS(prefill_context_parallel_size=1)))
    monkeypatch.setattr(
        memory, "patch_weight_pool", lambda *, prepare: prepare(worker) if prepare else None
    )
    for name in (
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
    assert allocations.call_count == int(plan.group_enabled(G5))
    if plan.group_enabled(G5):
        allocations.assert_called_once_with(group)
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
    active = {}
    monkeypatch.setattr(mrun, "get_active_integration", active.get)
    monkeypatch.setattr(mrun, "set_active_integration", active.__setitem__)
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
def test_vllm_tp2_packed_ffn_skip_binding(monkeypatch, deterministic):
    import vllm.distributed

    group = object()
    monkeypatch.setattr(vops, "_require_nvidia_cuda", lambda *_: None)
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
    monkeypatch.setattr(vops, "_require_nvidia_cuda", lambda *_: None)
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
def test_vllm_tp2_projection_routes_native_or_staged(monkeypatch, deterministic):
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
def test_megatron_fused_norm_and_projection_are_independent(monkeypatch, selected):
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
        layer_norm_weight = torch.ones(4)
        normalization = "RMSNorm"
        eps = 1e-5
        weight = torch.eye(4)
        bias = None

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
    assert Attention().linear_qkv.forward(torch.ones(2, 4))[0].shape == (2, 4)
    assert trace == [
        "fused norm",
        "native linear" if selected == "G1" else "deterministic linear",
    ]
    groups = integration.readback()["groups"]
    assert groups[selected]["call_count"] == 1
    assert groups["G2" if selected == "G1" else "G1"]["actual_backend"] == "unobserved"
