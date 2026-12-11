# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Megatron binding of the strict MoE layer (#872 task 25, P4), on fake Megatron modules."""

import sys
import types

import pytest
import torch

from rl_engine.backends.cuda.moe import grouped_expert_gemm as gg
from rl_engine.backends.cuda.moe import strict_moe as sm
from rl_engine.contracts.moe_hybrid import RouterSpec
from rl_engine.integrations.engines.train.megatron import moe as mg_moe

H, F, E, K = 64, 32, 8, 3
SPEC = RouterSpec(num_experts=E, top_k=K)


def _randn(*shape, seed, scale=1.0):
    gen = torch.Generator().manual_seed(seed)
    return (torch.randn(*shape, generator=gen) * scale).bfloat16()


def _bits(t):
    return t.detach().contiguous().view(torch.int16 if t.element_size() == 2 else torch.int32)


def _same(a, b):
    return a.shape == b.shape and torch.equal(_bits(a), _bits(b))


@pytest.fixture
def cpu_backend(monkeypatch):
    # CPU: torch's per-group fallback stands in for CUTLASS, and the router contract
    # (SM90 + cuBLASLt process env) is not checkable; this tests the wiring only.
    monkeypatch.setattr(gg, "_require_supported", lambda device: None)
    monkeypatch.setattr(sm, "_require_router_contract", lambda device: None)


def _config(**overrides):
    base = dict(
        num_moe_experts=E,
        moe_router_topk=K,
        moe_router_pre_softmax=False,
        moe_router_score_function="softmax",
        hidden_size=H,
        moe_ffn_hidden_size=F,
        gated_linear_unit=True,
        activation_func=torch.nn.functional.silu,
        glu_linear_offset=0.0,
        add_bias_linear=False,
        moe_aux_loss_coeff=0.0,
        moe_z_loss_coeff=None,
        tensor_model_parallel_size=1,
        expert_model_parallel_size=1,
        expert_tensor_parallel_size=1,
    )
    base.update(overrides)
    return types.SimpleNamespace(**base)


def _param(t):
    return torch.nn.Parameter(t.clone())


def _grouped_linear(weights, single=False):
    linear = torch.nn.Module()
    linear.num_gemms = len(weights)
    linear.single_grouped_weight = single
    if single:
        linear.weight = _param(torch.stack(weights))
    else:
        for i, w in enumerate(weights):
            setattr(linear, f"weight{i}", _param(w))
    return linear


def _weights(seed=0):
    w13 = [_randn(2 * F, H, seed=seed + 10 + e, scale=H**-0.5) for e in range(E)]
    w2 = [_randn(H, F, seed=seed + 100 + e, scale=F**-0.5) for e in range(E)]
    return w13, w2


def _te_grouped_experts(single=False, seed=0):
    w13, w2 = _weights(seed)
    experts = torch.nn.Module()
    experts.linear_fc1 = _grouped_linear(w13, single)
    experts.linear_fc2 = _grouped_linear(w2, single)
    return experts


def _sequential_experts(seed=0):
    w13, w2 = _weights(seed)
    experts = torch.nn.Module()
    experts.local_experts = torch.nn.ModuleList()
    for a, b in zip(w13, w2):
        mlp = torch.nn.Module()
        mlp.linear_fc1 = torch.nn.Module()
        mlp.linear_fc1.weight = _param(a)
        mlp.linear_fc1.bias = None
        mlp.linear_fc2 = torch.nn.Module()
        mlp.linear_fc2.weight = _param(b)
        mlp.linear_fc2.bias = None
        experts.local_experts.append(mlp)
    return experts


class _Group:
    def __init__(self, size=1):
        self._size = size

    def size(self):
        return self._size


def _layer(experts=None, config=None, **attrs):
    layer = torch.nn.Module()
    layer.config = config or _config()
    layer.router = torch.nn.Module()
    layer.router.weight = _param(_randn(E, H, seed=1, scale=H**-0.5))
    layer.router.bias = None
    layer.router.router_replay = None
    layer.experts = experts if experts is not None else _te_grouped_experts()
    layer.shared_experts = None
    layer.ep_group = _Group()
    layer.attn_tp_group = _Group()
    layer.num_local_experts = E
    for key, value in attrs.items():
        setattr(layer, key, value)
    return layer


def _stacked(layer):
    return mg_moe.expert_weights(layer.experts, E)


# ---------------------------------------------------------------- config and topology


def test_spec_follows_pre_softmax():
    assert mg_moe.spec_from_config(_config()) == RouterSpec(E, K, normalize_topk=True)
    assert mg_moe.spec_from_config(_config(moe_router_pre_softmax=True)) == RouterSpec(
        E, K, normalize_topk=False
    )


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"moe_router_score_function": "sigmoid"}, "score function"),
        ({"moe_router_num_groups": 4}, "moe_router_num_groups"),
        ({"moe_router_topk_scaling_factor": 2.5}, "scaling_factor"),
        ({"moe_router_enable_expert_bias": True}, "expert_bias"),
        ({"moe_input_jitter_eps": 0.01}, "jitter"),
        ({"moe_expert_capacity_factor": 1.25}, "capacity_factor"),
        ({"moe_aux_loss_coeff": 1e-3}, "aux_loss"),
        ({"moe_aux_loss_coeff": [0.0, 1e-3]}, "aux_loss"),
        ({"moe_z_loss_coeff": 1e-3}, "z_loss"),
        ({"moe_shared_expert_intermediate_size": 128}, "shared_expert"),
        ({"moe_latent_size": 32}, "latent"),
        ({"moe_mlp_glu_interleave_size": 32}, "interleave"),
        ({"activation_func_clamp_value": 7.0}, "clamp"),
        ({"glu_linear_offset": 1.0}, "glu_linear_offset"),
        ({"add_bias_linear": True}, "bias"),
        ({"gated_linear_unit": False}, "SwiGLU"),
        ({"fp8": "hybrid"}, "fp8"),
        ({"tensor_model_parallel_size": 2}, "tensor_model_parallel"),
        ({"expert_model_parallel_size": 4}, "expert_model_parallel"),
        ({"expert_tensor_parallel_size": 2}, "expert_tensor_parallel"),
    ],
)
def test_spec_refuses_unsupported_configs(overrides, match):
    with pytest.raises(RuntimeError, match=match):
        mg_moe.spec_from_config(_config(**overrides))


@pytest.mark.parametrize(
    "attrs, match",
    [
        ({"shared_experts": object()}, "shared experts"),
        ({"ep_group": _Group(2)}, "ep_group"),
        ({"attn_tp_group": _Group(2)}, "attn_tp_group"),
        ({"num_local_experts": E // 2}, "local experts"),
    ],
)
def test_bind_refuses_unsupported_topologies(attrs, match):
    with pytest.raises(RuntimeError, match=match):
        mg_moe.MegatronStrictMoeOperator().bind(_layer(**attrs))


def test_bind_refuses_router_bias_and_wrong_shapes():
    layer = _layer()
    layer.router.bias = _param(torch.zeros(E))
    with pytest.raises(RuntimeError, match="router bias"):
        mg_moe.MegatronStrictMoeOperator().bind(layer)
    with pytest.raises(RuntimeError, match="expected fc1"):
        mg_moe.MegatronStrictMoeOperator().bind(_layer(config=_config(moe_ffn_hidden_size=2 * F)))


# ---------------------------------------------------------------- weights


def test_every_expert_layout_gives_the_same_stacked_weights():
    a = mg_moe.expert_weights(_te_grouped_experts(single=False), E)
    b = mg_moe.expert_weights(_te_grouped_experts(single=True), E)
    c = mg_moe.expert_weights(_sequential_experts(), E)
    for got in (b, c):
        assert _same(got[0], a[0]) and _same(got[1], a[1])
    assert a[0].shape == (E, 2 * F, H) and a[1].shape == (E, H, F)


# ---------------------------------------------------------------- forward, backward, R3


@pytest.mark.parametrize("make_experts", [_te_grouped_experts, _sequential_experts])
def test_forward_is_the_shared_layer(cpu_backend, make_experts):
    layer = _layer(make_experts())
    operator = mg_moe.MegatronStrictMoeOperator()
    operator.bind(layer)
    hidden = _randn(5, 2, H, seed=3)  # Megatron's [S, B, H]
    got = operator(layer, hidden)
    w13, w2 = _stacked(layer)
    expected = sm.strict_moe_forward(hidden.view(-1, H), layer.router.weight, w13, w2, SPEC)
    assert got.shape == hidden.shape
    assert _same(got.view(-1, H), expected.hidden)
    assert operator.provenance["bound_layers"] == 1
    assert operator.provenance["expert_gemm"] == gg.GROUPED_GEMM_BACKEND_ID


@pytest.mark.parametrize("make_experts", [_te_grouped_experts, _sequential_experts])
def test_gradients_reach_router_and_every_expert(cpu_backend, make_experts):
    layer = _layer(make_experts())
    operator = mg_moe.MegatronStrictMoeOperator()
    operator.bind(layer)
    hidden = _randn(16, 1, H, seed=4).requires_grad_(True)
    operator(layer, hidden).float().square().sum().backward()
    assert hidden.grad is not None and torch.isfinite(hidden.grad.float()).all()
    assert layer.router.weight.grad is not None and layer.router.weight.grad.abs().sum() > 0
    params = [p for n, p in layer.experts.named_parameters()]
    assert params and all(p.grad is not None for p in params)


def _replay(action, target=None, backward=()):
    replay = types.SimpleNamespace(
        router_replay_action=types.SimpleNamespace(value=action),
        target_topk_idx=target,
        replay_backward_list=list(backward),
        recorded=None,
    )
    replay.record_indices = lambda ids: setattr(replay, "recorded", ids)
    return replay


def test_router_replay_forward_backward_and_record(cpu_backend):
    layer = _layer()
    operator = mg_moe.MegatronStrictMoeOperator()
    operator.bind(layer)
    hidden = _randn(6, 1, H, seed=5)
    w13, w2 = _stacked(layer)
    ids = torch.tensor([[(t + s) % E for s in range(K)] for t in range(6)])
    replayed = sm.strict_moe_forward(
        hidden.view(-1, H), layer.router.weight, w13, w2, SPEC, replay_ids=ids
    ).hidden

    layer.router.router_replay = _replay("replay_forward", target=ids)
    assert _same(operator(layer, hidden).view(-1, H), replayed)
    layer.router.router_replay = _replay("replay_backward", backward=[ids, ids.flip(0)])
    assert _same(operator(layer, hidden).view(-1, H), replayed)
    assert len(layer.router.router_replay.replay_backward_list) == 1  # popped in order
    assert operator.provenance["replayed_calls"] == {"miles": 0, "megatron": 2}

    layer.router.router_replay = _replay("record")
    own = operator(layer, hidden)
    expected = sm.strict_moe_forward(hidden.view(-1, H), layer.router.weight, w13, w2, SPEC)
    assert _same(own.view(-1, H), expected.hidden)
    assert torch.equal(layer.router.router_replay.recorded, expected.topk_ids)


def test_router_replay_without_ids_is_refused(cpu_backend):
    layer = _layer()
    operator = mg_moe.MegatronStrictMoeOperator()
    operator.bind(layer)
    layer.router.router_replay = _replay("replay_forward", target=None)
    with pytest.raises(RuntimeError, match="without target ids"):
        operator(layer, _randn(2, 1, H, seed=6))


class _FakeMilesManager:
    """The part of Miles' ``BaseReplayManager`` the binding uses, with its semantics."""

    def __init__(self, check=False):
        self.enabled = True
        self.stage = "fallthrough"
        self.enable_check_replay_result = check
        self.current = None
        self.checked = []

    def set_current(self, replay):
        self.current = replay

    def get_replay_indices(self, n_tokens, topk):
        if self.stage == "replay_forward":
            ids = self.current["entries"][self.current["forward"]]
            self.current["forward"] += 1
        elif self.stage == "replay_backward":
            ids = self.current["entries"][self.current["backward"]]
            self.current["backward"] += 1
        else:
            return None
        assert ids.shape == (n_tokens, topk)
        return ids

    def record_indices(self, ids):
        if self.stage == "record":
            self.current["entries"].append(ids.clone())

    @staticmethod
    def fill_replay_padding(ids, num_scores):
        invalid = (ids == -1).all(dim=-1)
        ar = torch.arange(ids.shape[1], dtype=ids.dtype) % num_scores
        return torch.where(invalid.unsqueeze(-1), ar, ids)

    def check_replay_indices(self, own, replayed):
        self.checked.append((own.clone(), replayed.clone()))


def _miles(monkeypatch, manager):
    module = types.ModuleType("miles.utils.replay_base")
    module.routing_replay_manager = manager
    monkeypatch.setitem(sys.modules, "miles.utils.replay_base", module)


def _stream():
    return {"entries": [], "forward": 0, "backward": 0}


def test_miles_manager_records_then_replays_forward_and_backward(cpu_backend, monkeypatch):
    manager = _FakeMilesManager()
    _miles(monkeypatch, manager)
    layer = _layer()
    layer.router.routing_replay = _stream()
    layer.router.is_mtp_layer = False
    operator = mg_moe.MegatronStrictMoeOperator()
    operator.bind(layer)
    hidden = _randn(6, 1, H, seed=5)
    w13, w2 = _stacked(layer)
    own = sm.strict_moe_forward(hidden.view(-1, H), layer.router.weight, w13, w2, SPEC)

    manager.stage = "record"
    assert _same(operator(layer, hidden).view(-1, H), own.hidden)
    assert torch.equal(layer.router.routing_replay["entries"][0], own.topk_ids)

    rolled = torch.roll(own.topk_ids, 1, 0)
    padded = rolled.clone()
    padded[2] = -1  # a padding row: Miles maps it to arange(K) % E
    filled = _FakeMilesManager.fill_replay_padding(padded, E)
    assert torch.equal(filled[2], torch.arange(K))
    layer.router.routing_replay["entries"] = [rolled, padded]
    for stage, ids in (("replay_forward", rolled), ("replay_forward", filled)):
        manager.stage = stage
        expected = sm.strict_moe_forward(
            hidden.view(-1, H), layer.router.weight, w13, w2, SPEC, replay_ids=ids
        ).hidden
        assert _same(operator(layer, hidden).view(-1, H), expected)
    manager.stage = "replay_backward"  # Miles' training stage: backward pops, in order
    replayed = sm.strict_moe_forward(
        hidden.view(-1, H), layer.router.weight, w13, w2, SPEC, replay_ids=rolled
    ).hidden
    assert _same(operator(layer, hidden).view(-1, H), replayed)
    assert layer.router.routing_replay["backward"] == 1

    manager.stage = "fallthrough"
    assert _same(operator(layer, hidden).view(-1, H), own.hidden)
    assert len(layer.router.routing_replay["entries"]) == 2  # nothing recorded
    assert operator.provenance["replayed_calls"] == {"miles": 3, "megatron": 0}
    assert operator.provenance["recorded_calls"] == {"miles": 1, "megatron": 0}


def test_miles_manager_takes_precedence_and_skips_mtp(cpu_backend, monkeypatch):
    manager = _FakeMilesManager()
    _miles(monkeypatch, manager)
    layer = _layer()
    operator = mg_moe.MegatronStrictMoeOperator()
    operator.bind(layer)
    hidden = _randn(4, 1, H, seed=8)
    ids = torch.tensor([[(t + s) % E for s in range(K)] for t in range(4)])
    layer.router.router_replay = _replay("replay_forward", target=ids)
    layer.router.is_mtp_layer = False
    with pytest.raises(RuntimeError, match="registered no replay stream"):
        operator(layer, hidden)
    layer.router.routing_replay = _stream()
    manager.stage = "replay_forward"
    layer.router.routing_replay["entries"] = [torch.roll(ids, 1, 0)]
    w13, w2 = _stacked(layer)
    expected = sm.strict_moe_forward(
        hidden.view(-1, H), layer.router.weight, w13, w2, SPEC, replay_ids=torch.roll(ids, 1, 0)
    ).hidden
    assert _same(operator(layer, hidden).view(-1, H), expected)  # Miles, not RouterReplay
    layer.router.is_mtp_layer = True  # MTP routers bypass Miles: RouterReplay applies
    expected = sm.strict_moe_forward(
        hidden.view(-1, H), layer.router.weight, w13, w2, SPEC, replay_ids=ids
    ).hidden
    assert _same(operator(layer, hidden).view(-1, H), expected)


def test_miles_check_compares_the_strict_route(cpu_backend, monkeypatch):
    manager = _FakeMilesManager(check=True)
    _miles(monkeypatch, manager)
    layer = _layer()
    layer.router.routing_replay = _stream()
    operator = mg_moe.MegatronStrictMoeOperator()
    operator.bind(layer)
    hidden = _randn(5, 1, H, seed=9)
    w13, w2 = _stacked(layer)
    own = sm.strict_moe_forward(hidden.view(-1, H), layer.router.weight, w13, w2, SPEC)
    raw = torch.roll(own.topk_ids, 1, 0)
    raw[0] = -1
    layer.router.routing_replay["entries"] = [raw]
    manager.stage = "replay_forward"
    operator(layer, hidden)
    ((checked_own, checked_raw),) = manager.checked
    assert torch.equal(checked_own, own.topk_ids) and torch.equal(checked_raw, raw)
    assert operator.provenance["checked_calls"] == 1


def test_real_miles_manager(cpu_backend, monkeypatch):
    replay_base = pytest.importorskip("miles.utils.replay_base")
    manager = replay_base.RoutingReplayManager()
    manager.enabled = True
    monkeypatch.setattr(replay_base, "routing_replay_manager", manager)
    layer = _layer()
    router = layer.router
    manager.register_to_module(router, "routing_replay")
    operator = mg_moe.MegatronStrictMoeOperator()
    operator.bind(layer)
    hidden = _randn(6, 1, H, seed=10)
    w13, w2 = _stacked(layer)
    own = sm.strict_moe_forward(hidden.view(-1, H), router.weight, w13, w2, SPEC)
    manager.stage = "record"
    operator(layer, hidden)
    assert torch.equal(router.routing_replay.top_indices_list[0].cpu(), own.topk_ids)
    manager.stage = "replay_forward"
    assert _same(operator(layer, hidden).view(-1, H), own.hidden)
    manager.stage = "replay_backward"
    assert _same(operator(layer, hidden).view(-1, H), own.hidden)
    assert router.routing_replay.forward_index == 1 and router.routing_replay.backward_index == 1


def test_patch_and_unpatch_moe_layer():
    moe_layer = pytest.importorskip("megatron.core.transformer.moe.moe_layer")
    cls = moe_layer.MoELayer
    init, forward = cls.__init__, cls.forward
    try:
        op = mg_moe.patch_megatron_moe_strict()
        assert mg_moe.patch_megatron_moe_strict() is op
        assert cls.forward is not forward and cls.__init__ is not init
    finally:
        mg_moe.unpatch_megatron_moe_strict()
    assert cls.forward is forward and cls.__init__ is init
