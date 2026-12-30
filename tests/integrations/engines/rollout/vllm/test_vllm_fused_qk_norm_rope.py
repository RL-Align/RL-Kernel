# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Routing of Qwen3's Q/K RMSNorm and RoPE to one kernel, with stand-ins for vLLM's classes."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from rl_engine.integrations.common.runtime import FrameworkOperatorIntegration
from rl_engine.integrations.engines.rollout.vllm import runtime as vrun
from rl_engine.runtime.groups import OperatorGroup
from rl_engine.runtime.plan import IntegrationPlan

G1 = OperatorGroup.G1
HEADS, KV_HEADS, DIM = 2, 1, 4


def _install(monkeypatch, *, matches=True, table=True, head_dim=DIM):
    """Patch fresh classes and return one attention module, the operator and the integration."""

    class RMSNorm:
        def __init__(self, eps):
            self.weight = torch.nn.Parameter(torch.ones(DIM))
            self.has_weight, self.variance_size_override = True, None
            self.variance_epsilon = eps

        def forward_native(self, x, residual=None):
            raise AssertionError("native norm executed")

        def forward_cuda(self, x, residual=None):
            raise AssertionError("unpatched norm executed")

        def __call__(self, x):
            return self._forward_method(x)

    class Rotary:
        def __init__(self):
            pass

        def forward_cuda(self, positions, query, key):
            raise AssertionError("native RoPE executed")

        def __call__(self, positions, query, key):
            return self._forward_method(positions, query, key)

    class Attention:
        head_dim, q_size, kv_size = DIM, HEADS * DIM, KV_HEADS * DIM

        def __init__(self):
            self.q_norm, self.k_norm, self.rotary_emb = RMSNorm(1e-6), RMSNorm(1e-5), Rotary()
            self.qkv_proj = Mock(side_effect=lambda x: (x, None))
            self.attn = Mock(side_effect=lambda q, k, v: q)
            self.o_proj = Mock(side_effect=lambda x: (x, None))

        def forward(self, positions, hidden_states):
            q, k, v = self.qkv_proj(hidden_states)[0].split(
                [self.q_size, self.kv_size, self.kv_size], dim=-1
            )
            q = self.q_norm(q.view(-1, HEADS, DIM)).view(q.shape)
            k = self.k_norm(k.view(-1, KV_HEADS, DIM)).view(k.shape)
            q, k = self.rotary_emb(positions, q, k)
            return self.o_proj(self.attn(q, k, v))[0]

    operator = Mock(norm_head_dim=head_dim)
    operator.norm_matches_torch.return_value = matches
    operator.normalize_and_rotate_pair.side_effect = lambda q, k, *_a, **_k: (q + 1, k + 2)

    def prepare(op, instance):
        if table:
            for name, value in ((vrun._SM90_ROPE_COS, 0.0), (vrun._SM90_ROPE_SIN, 1.0)):
                setattr(instance, name, torch.full((8, DIM // 2), value).view(torch.int32))

    separate = Mock(side_effect=lambda op, instance, positions, q, k: (q + 1, k + 2))
    monkeypatch.setattr(vrun, "sm90_rope_operator", lambda: operator)
    monkeypatch.setattr(vrun, "_prepare_sm90_rope_table", prepare)
    monkeypatch.setattr(vrun, "_sm90_rotary_embedding", separate)
    monkeypatch.setattr(vrun, "strict_rms_norm", lambda x, weight, eps: x)
    integration = FrameworkOperatorIntegration(
        framework="vllm",
        target="rollout",
        plan=IntegrationPlan.from_groups("G1"),
        rl_kernel_operators={},
    )
    vrun._patch_qwen3_strict_model(
        rms_norm_cls=RMSNorm,
        rotary_cls=Rotary,
        linear_method_cls=NS(apply=None),
        attention_cls=Attention,
        integration=integration,
        use_strict_projections=False,
        deterministic_collectives=False,
    )
    return Attention(), operator, separate, integration


def _inputs(tokens=3):
    hidden = torch.arange(tokens * (HEADS + 2 * KV_HEADS) * DIM).float()
    return torch.tensor([4, 1, 2][:tokens], dtype=torch.int32), hidden.view(tokens, -1)


def _calls(integration):
    subpaths = integration.readback()["groups"]["G1"]["subpaths"]
    return {name: subpaths[name]["call_count"] for name in ("rmsnorm", "rope")}


def test_qk_norm_and_rope_run_in_one_call(monkeypatch):
    attention, operator, separate, integration = _install(monkeypatch)
    positions, hidden = _inputs()
    output = attention.forward(positions, hidden)

    q, k, v = hidden.split([HEADS * DIM, KV_HEADS * DIM, KV_HEADS * DIM], dim=-1)
    assert torch.equal(output, q + 1)
    query, key, value = attention.attn.call_args.args
    assert torch.equal(query, q + 1) and torch.equal(key, k + 2) and torch.equal(value, v)
    operator.normalize_and_rotate_pair.assert_called_once()
    separate.assert_not_called()
    args = operator.normalize_and_rotate_pair.call_args
    assert torch.equal(args.args[0], q) and torch.equal(args.args[1], k)
    assert args.args[2] is attention.q_norm.weight and args.args[3] is attention.k_norm.weight
    assert args.args[4].dtype == torch.int64 and args.args[4].tolist() == [4, 1, 2]
    assert torch.equal(args.args[5], torch.zeros(8, DIM // 2))
    assert torch.equal(args.args[6], torch.ones(8, DIM // 2))
    assert args.kwargs == {"query_eps": 1e-6, "key_eps": 1e-5}
    subpaths = integration.readback()["groups"]["G1"]["subpaths"]
    assert subpaths["rmsnorm"]["actual_backend"] == "rlkernel.rms_norm.strict.v1"
    assert subpaths["rope"]["actual_backend"] == "rlkernel.qk_norm_rope.fused_sm90.v1"
    assert not subpaths["rmsnorm"]["fallback"] and not subpaths["rope"]["fallback"]
    assert _calls(integration) == {"rmsnorm": 1, "rope": 1}


@pytest.mark.parametrize("option", [{"matches": False}, {"table": False}, {"head_dim": 8}])
def test_unsupported_modules_keep_the_separate_strict_operators(monkeypatch, option):
    attention, operator, separate, integration = _install(monkeypatch, **option)
    positions, hidden = _inputs()
    assert torch.equal(attention.forward(positions, hidden), hidden[:, : HEADS * DIM] + 1)
    operator.normalize_and_rotate_pair.assert_not_called()
    separate.assert_called_once()
    assert _calls(integration) == {"rmsnorm": 2, "rope": 1}


@pytest.mark.parametrize("change", ["dtype", "key norm dtype", "fp64", "positions"])
def test_unsupported_calls_keep_the_separate_strict_operators(monkeypatch, change):
    attention, operator, separate, _ = _install(monkeypatch)
    positions, hidden = _inputs()
    if change == "dtype":
        hidden = hidden.bfloat16()
    elif change == "key norm dtype":
        attention.k_norm.weight = torch.nn.Parameter(torch.ones(DIM, dtype=torch.bfloat16))
    elif change == "fp64":
        hidden = hidden.double()
        for norm in (attention.q_norm, attention.k_norm):
            norm.weight = torch.nn.Parameter(torch.ones(DIM, dtype=torch.float64))
    else:
        positions = positions[None]
    attention.forward(positions, hidden)
    operator.normalize_and_rotate_pair.assert_not_called()
    separate.assert_called_once()


def test_a_replaced_norm_module_keeps_the_separate_operators(monkeypatch):
    attention, operator, _, _ = _install(monkeypatch)
    norm_cls, rotary_cls = type(attention.q_norm), type(attention.rotary_emb)
    assert vrun._sm90_qk_norm_rope_supported(operator, attention, norm_cls, rotary_cls)
    attention.k_norm.variance_size_override = 2
    assert not vrun._sm90_qk_norm_rope_supported(operator, attention, norm_cls, rotary_cls)
    attention.k_norm = type("OtherNorm", (norm_cls,), {})(1e-6)
    assert not vrun._sm90_qk_norm_rope_supported(operator, attention, norm_cls, rotary_cls)
    attention.k_norm = None
    assert not vrun._sm90_qk_norm_rope_supported(operator, attention, norm_cls, rotary_cls)


def test_an_extension_without_the_kernel_is_not_used(monkeypatch):
    from rl_engine.backends.cuda.rope import rope

    monkeypatch.setattr(rope, "_EXT_AVAILABLE", True)
    monkeypatch.setattr(
        rope, "_C", NS(rope_apply_sm90=None, rope_apply_token_major_sm90=None), raising=False
    )
    operator = rope.RoPESM90Op()
    assert operator.norm_matches_torch(torch.device("cpu"), torch.bfloat16) is False


def _rope_operator(monkeypatch):
    from rl_engine.backends.cuda.rope import rope

    monkeypatch.setattr(rope, "_EXT_AVAILABLE", True)
    kernels = ("rope_apply_sm90", "rope_apply_token_major_sm90", "qk_norm_rope_token_major_sm90")
    monkeypatch.setattr(rope, "_C", NS(**dict.fromkeys(kernels)), raising=False)
    return rope, rope.RoPESM90Op()


@pytest.mark.parametrize("matches", [True, False])
def test_the_bit_check_runs_once_per_device_and_dtype(monkeypatch, matches):
    rope, operator = _rope_operator(monkeypatch)
    compare = Mock(return_value=matches)
    warning = Mock()
    monkeypatch.setattr(rope.logger, "warning", warning)
    monkeypatch.setattr(operator, "_compare_with_torch_norm", compare)
    device = torch.device("cpu")
    for dtype in (torch.bfloat16, torch.bfloat16, torch.float32, torch.float16):
        assert operator.norm_matches_torch(device, dtype) is matches
    # FP32 is checked with the first dtype, for the last bit.
    checked = [call.args for call in compare.call_args_list]
    assert checked == [(device, d) for d in (torch.bfloat16, torch.float32, torch.float16)]
    assert warning.call_count == (0 if matches else 3)


@pytest.mark.parametrize("changed", [None, torch.bfloat16, torch.float16, torch.float32])
def test_the_bit_check_sees_a_change_of_one_dtype(monkeypatch, changed):
    rope, operator = _rope_operator(monkeypatch)
    monkeypatch.setattr(rope.logger, "warning", Mock())
    torch_norm = torch.nn.functional.rms_norm

    def fused(q, k, q_weight, k_weight, *_table, query_eps, key_eps):
        def norm(x, weight, eps):
            return torch_norm(x.view(len(x), -1, 128), (128,), weight, eps).view_as(x)

        return norm(q, q_weight, query_eps), norm(k, k_weight, key_eps)

    def other_version(x, shape, weight, eps):
        y = torch_norm(x, shape, weight, eps)
        return y * (1 + 2 * torch.finfo(x.dtype).eps) if x.dtype == changed else y

    # Without a GPU: the "kernel" is this PyTorch's norm, and rotation leaves the rows alone.
    monkeypatch.setattr(operator, "normalize_and_rotate_pair", fused)
    monkeypatch.setattr(operator, "rotate_pair", lambda q, k, *_a, **_k: (q, k))
    monkeypatch.setattr(torch.nn.functional, "rms_norm", other_version)
    cpu = torch.device("cpu")
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        expected = changed not in (dtype, torch.float32)
        assert operator.norm_matches_torch(cpu, dtype) is expected, (dtype, changed)


def test_the_fused_path_is_bound_to_the_dtype_that_was_checked(monkeypatch):
    attention, operator, separate, _ = _install(monkeypatch)
    positions, hidden = _inputs()
    assert operator.norm_matches_torch.call_args.args[1] is torch.float32
    # Norms and hidden states cast together agree with each other, but nobody checked BF16.
    for norm in (attention.q_norm, attention.k_norm):
        norm.weight = torch.nn.Parameter(torch.ones(DIM, dtype=torch.bfloat16))
    attention.forward(positions, hidden.bfloat16())
    operator.normalize_and_rotate_pair.assert_not_called()
    separate.assert_called_once()
