# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from types import SimpleNamespace

import pytest
import torch

from rl_engine.integrations.common.state import clear_active_integration
from rl_engine.integrations.engines.train.megatron import runtime as megatron_runtime
from rl_engine.integrations.engines.train.megatron.runtime import (
    _patch_strict_attention_projections,
)
from rl_engine.runtime.plan import IntegrationPlan


@pytest.fixture(autouse=True)
def _clear_megatron_integration():
    clear_active_integration("megatron")
    yield
    clear_active_integration("megatron")


def _install_logp_only(monkeypatch, **kwargs):
    from rl_engine.integrations.engines.train.megatron import runtime

    patched = []

    def patch_logp():
        patched.append(True)
        return True

    monkeypatch.setattr(runtime, "_patch_strict_logp_output_layer", patch_logp)
    monkeypatch.setattr(runtime, "_patch_layer_alignment_diagnostics", lambda: None)
    integration = runtime.install_megatron_integration(
        IntegrationPlan.from_case_ids(logp="R/R"),
        attention_classes=(),
        ffn_classes=(),
        **kwargs,
    )
    return integration, patched


def test_strict_attention_runtime_core_does_not_pollute_state_dict():
    class CoreAttention(torch.nn.Module):
        def get_extra_state(self):
            return {"runtime": True}

    class ColumnLinear(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.eye(2))
            self.gather_output = False
            self.skip_bias_add = False
            self.bias = None
            self.allreduce_dgrad = True

        def _forward_impl(self, input, weight, *args, **kwargs):
            del args, kwargs
            return input @ weight.t()

    class RowLinear(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.eye(2))
            self.input_is_parallel = True
            self.skip_bias_add = False
            self.return_bias = False
            self.bias = None

        def _forward_impl(self, input, weight, *args, **kwargs):
            del args, kwargs
            return input @ weight.t()

    class SelfAttention(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear_qkv = ColumnLinear()
            self.linear_proj = RowLinear()
            self.core_attention = CoreAttention()

    _patch_strict_attention_projections(
        self_attention_cls=SelfAttention,
        column_linear_cls=ColumnLinear,
        row_linear_cls=RowLinear,
        det_gemm=lambda lhs, rhs: lhs @ rhs,
        copy_to_tp=lambda value: value,
        reduce_from_tp=lambda value: value,
    )

    attention = SelfAttention()

    assert attention.linear_proj.__rl_kernel_strict_attention_core__ is attention.core_attention
    assert not any("__rl_kernel_strict_attention_core__" in key for key in attention.state_dict())


def test_standalone_install_restores_an_inherited_forward_and_registry(tmp_path, monkeypatch):
    import pytest

    from rl_engine.integrations.common.state import clear_active_integration, get_active_integration
    from rl_engine.integrations.engines.train.megatron.runtime import install_megatron_integration
    from rl_engine.runtime.plan import IntegrationPlan

    class Base:
        def forward(self):
            return "native"

    class Inherited(Base):
        pass

    class MissingForward:
        pass

    clear_active_integration("megatron")
    monkeypatch.setenv("RL_KERNEL_READBACK_DIR", str(tmp_path))
    plan = IntegrationPlan.from_case_ids(attention="P/P", ffn="P/P", logp="P/P")
    try:
        with pytest.raises(AttributeError, match="forward"):
            install_megatron_integration(
                plan, attention_classes=(Inherited, MissingForward), ffn_classes=()
            )

        assert "forward" not in vars(Inherited)
        assert not hasattr(Inherited, "__rl_kernel_original_forward__")
        assert Inherited.forward is Base.forward
        assert get_active_integration("megatron") is None
        assert list(tmp_path.iterdir()) == []

        MissingForward.forward = Base.forward
        integration = install_megatron_integration(
            plan, attention_classes=(Inherited, MissingForward), ffn_classes=()
        )
        assert integration is get_active_integration("megatron")
        assert Inherited().forward() == "native"
    finally:
        clear_active_integration("megatron")


@pytest.mark.parametrize("projection", ["local", "fused-te", "unfused-te"])
@pytest.mark.parametrize(
    ("bias_kind", "return_bias"),
    [
        ("none", None),
        ("empty", None),
        ("empty", "te_return_bias"),
        ("nonempty", None),
        ("nonempty", "skip_bias_add"),
        ("nonempty", "te_return_bias"),
        ("nonempty", "return_bias"),
    ],
)
def test_strict_attention_projection_bias(monkeypatch, projection, bias_kind, return_bias):
    monkeypatch.setenv("RL_KERNEL_STRICT_CANONICAL_TP", "2")
    monkeypatch.setattr(megatron_runtime, "_tp_world_size", lambda group: group.size())
    monkeypatch.setattr(
        megatron_runtime, "_fused_rms_norm_input", lambda _module, value, _name: value * 2
    )
    group = SimpleNamespace(size=lambda: 2)
    reductions = []

    class Linear:
        def __init__(self, width):
            self.weight = torch.arange(width * 2, dtype=torch.bfloat16).reshape(width, 2)
            self.bias = {
                "none": None,
                "empty": torch.empty(0),
                "nonempty": torch.arange(1, width + 1, dtype=torch.float32),
            }[bias_kind]
            self.tp_group = group
            if projection == "local":
                self.input_is_parallel = True
            else:
                self.te_return_bias = False
            if return_bias:
                setattr(self, return_bias, True)

        def _forward_impl(self, *_args, **_kwargs):
            pytest.fail("strict projection must bypass native GEMM")

        def forward(self, *_args, **_kwargs):
            pytest.fail("strict projection must bypass native forward")

    class ColumnLinear(Linear):
        pass

    class RowLinear(Linear):
        pass

    class SelfAttention:
        def __init__(self):
            self.linear_qkv = ColumnLinear(3)
            self.linear_proj = RowLinear(4)
            if projection == "fused-te":
                self.linear_qkv.layer_norm_weight = torch.ones(2)

    def reduce_from_two_ranks(value):
        reductions.append(value.clone())
        return value * 2

    _patch_strict_attention_projections(
        self_attention_cls=SelfAttention,
        column_linear_cls=ColumnLinear,
        row_linear_cls=RowLinear,
        det_gemm=lambda lhs, rhs: lhs @ rhs,
        copy_to_tp=lambda value: value,
        reduce_from_tp=reduce_from_two_ranks,
    )
    attention = SelfAttention()
    hidden = torch.tensor([[1, 2], [2, 1]], dtype=torch.bfloat16)
    qkv = attention.linear_qkv
    proj = attention.linear_proj
    expected_qkv = (hidden * 2 if projection == "fused-te" else hidden) @ qkv.weight.T
    partial = hidden @ proj.weight.T
    expected_proj = partial * 2

    qkv_output, qkv_bias = qkv.forward(hidden)
    proj_output, proj_bias = proj.forward(hidden)

    assert len(reductions) == 1
    torch.testing.assert_close(reductions[0], partial)
    if bias_kind == "nonempty" and not return_bias:
        expected_qkv = (expected_qkv + qkv.bias).to(hidden.dtype)
        expected_proj = (expected_proj + proj.bias).to(hidden.dtype)
    torch.testing.assert_close(qkv_output, expected_qkv)
    torch.testing.assert_close(proj_output, expected_proj)
    if bias_kind == "nonempty" and return_bias:
        assert qkv_bias.dtype == qkv_output.dtype == torch.bfloat16
        assert proj_bias.dtype == proj_output.dtype == torch.bfloat16
        torch.testing.assert_close(qkv_bias, qkv.bias.to(qkv_output.dtype))
        torch.testing.assert_close(proj_bias, proj.bias.to(proj_output.dtype))
    else:
        assert qkv_bias is None
        assert proj_bias is None


@pytest.mark.parametrize("bias_kind", ["none", "empty", "nonempty"])
def test_strict_attention_row_forward_impl_preserves_bias(monkeypatch, bias_kind):
    monkeypatch.setenv("RL_KERNEL_STRICT_CANONICAL_TP", "2")
    monkeypatch.setattr(megatron_runtime, "_tp_world_size", lambda group: group.size())
    group = SimpleNamespace(size=lambda: 2)

    class Linear:
        def __init__(self, width):
            self.weight = torch.arange(width * 2, dtype=torch.bfloat16).reshape(width, 2)
            self.bias = {
                "none": None,
                "empty": torch.empty(0),
                "nonempty": torch.arange(1, width + 1, dtype=torch.float32),
            }[bias_kind]
            self.tp_group = group
            self.input_is_parallel = True

        def _forward_impl(self, *_args, **_kwargs):
            pytest.fail("strict projection must bypass native GEMM")

    class ColumnLinear(Linear):
        pass

    class RowLinear(Linear):
        pass

    class SelfAttention:
        def __init__(self):
            self.linear_qkv = ColumnLinear(3)
            self.linear_proj = RowLinear(4)

    _patch_strict_attention_projections(
        self_attention_cls=SelfAttention,
        column_linear_cls=ColumnLinear,
        row_linear_cls=RowLinear,
        det_gemm=lambda lhs, rhs: lhs @ rhs,
        copy_to_tp=lambda value: value,
        reduce_from_tp=lambda value: value,
    )
    proj = SelfAttention().linear_proj
    hidden = torch.tensor([[1, 2], [2, 1]], dtype=torch.bfloat16)
    expected = hidden @ proj.weight.T
    if bias_kind == "nonempty":
        expected = (expected + proj.bias).to(hidden.dtype)

    output = proj._forward_impl(hidden, proj.weight, bias=proj.bias)

    assert output.dtype == torch.bfloat16
    torch.testing.assert_close(output, expected)


def test_strict_logp_patch_is_skipped_when_megatron_lacks_the_module():
    """megatron-core 0.19 has no fused LM-head path, so there is nothing to patch.

    Strict installation must not die on the import: the strict logp route still runs
    through ``MegatronLogpOperator``.
    """
    import builtins

    from rl_engine.integrations.engines.train.megatron import runtime

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name.endswith("linear_cross_entropy"):
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return real_import(name, *args, **kwargs)

    builtins.__import__ = fake_import
    try:
        applied = runtime._patch_strict_logp_output_layer()
    finally:
        builtins.__import__ = real_import

    assert applied is False


def test_strict_logp_patch_reports_whether_it_applied():
    """With a class supplied, the patch applies and is idempotent."""
    from rl_engine.integrations.engines.train.megatron import runtime

    class FakeLinearCrossEntropy(torch.nn.Module):
        def forward(self, input_, weight=None, *args, **kwargs):  # noqa: ANN001, ANN201
            del args, kwargs
            return input_, weight

    assert runtime._patch_strict_logp_output_layer(FakeLinearCrossEntropy) is True
    assert runtime._patch_strict_logp_output_layer(FakeLinearCrossEntropy) is False


@pytest.mark.parametrize("empty_bias", [False, True])
def test_strict_tp_lm_head_logits_delegates_to_the_deterministic_projection(
    monkeypatch, empty_bias
):
    from rl_engine.integrations.engines.train.megatron import runtime

    calls = []

    def fake_apply(hidden, weight, bias, tp_group):
        calls.append((hidden, weight, bias, tp_group))
        return hidden

    monkeypatch.setattr(runtime._DeterministicTPOutputProjection, "apply", fake_apply)
    hidden = torch.randn(2, 3, 4)
    weight = torch.randn(8, 4)
    bias = torch.empty(0) if empty_bias else torch.randn(8)
    group = object()

    output = runtime.strict_tp_lm_head_logits(hidden, weight, bias, group)

    assert output is hidden
    assert calls == [(hidden, weight, None if empty_bias else bias, group)]


@pytest.mark.parametrize(
    ("hidden", "weight", "bias", "error"),
    (
        (torch.randn(4), torch.randn(8, 4), None, "hidden"),
        (torch.randn(2, 4), torch.randn(8), None, "weight"),
        (torch.randn(2, 5), torch.randn(8, 4), None, "width"),
        (torch.randn(2, 4), torch.randn(8, 4), torch.randn(7), "bias"),
    ),
)
def test_strict_tp_lm_head_logits_rejects_incompatible_shapes(hidden, weight, bias, error):
    from rl_engine.integrations.engines.train.megatron import runtime

    with pytest.raises(ValueError, match=error):
        runtime.strict_tp_lm_head_logits(hidden, weight, bias, None)


def test_install_without_logp_patch_records_no_logp_hook(monkeypatch):
    integration, patched = _install_logp_only(monkeypatch, patch_logp_output_layer=False)

    assert patched == []
    assert "logp" not in integration.readback()["installed_hooks"]


def test_install_without_logp_patch_records_an_explicit_hook(monkeypatch):
    integration, patched = _install_logp_only(
        monkeypatch,
        patch_logp_output_layer=False,
        hook_logp_id="areal.native.lm_head_logprobs",
    )

    assert patched == []
    assert integration.readback()["installed_hooks"]["logp"] == "areal.native.lm_head_logprobs"


def test_install_keeps_the_default_logp_patch_and_reinstalls_consistently(monkeypatch):
    from rl_engine.integrations.engines.train.megatron import runtime

    integration, patched = _install_logp_only(monkeypatch)

    assert patched == [True]
    assert integration.readback()["installed_hooks"]["logp"].endswith(
        "LinearCrossEntropyModule.forward"
    )

    again = runtime.install_megatron_integration(
        IntegrationPlan.from_case_ids(logp="R/R"),
        attention_classes=(),
        ffn_classes=(),
        patch_logp_output_layer=False,
    )

    assert again is integration
    assert patched == [True]


@pytest.mark.parametrize(
    ("reuse_local_logits", "logits", "expected"),
    (
        (True, torch.randn(3, 8), True),
        (False, torch.randn(3, 8), False),
        (True, None, False),
    ),
    ids=("reused-local-logits", "hidden-only", "reused-without-request-logits"),
)
def test_megatron_logp_operator_reports_logits_materialized(
    monkeypatch, reuse_local_logits, logits, expected
):
    from rl_engine.integrations.engines.train.megatron import operators

    request = SimpleNamespace(
        hidden=torch.randn(3, 4),
        logits=logits,
        context=SimpleNamespace(reuse_local_logits=reuse_local_logits),
    )

    def provider(_request, *, linear_logp):
        del linear_logp
        return SimpleNamespace(provenance={})

    monkeypatch.setattr(operators, "_require_nvidia_cuda", lambda *_args: None)
    operator = operators.MegatronLogpOperator(
        provider,
        linear_logp=SimpleNamespace(backend_id="fake", provenance={}),
    )

    operator(request)

    assert operator.provenance["logits_materialized"] is expected
