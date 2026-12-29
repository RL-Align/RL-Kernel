# SPDX-License-Identifier: Apache-2.0
"""INK-60: Miles routing replay (R3) with one stream per logical visit.

With Miles importable (its image) the tests drive its own replay manager and installer; on CI
they drive the abridged copy below. The model is a small stand-in for Miles' looped trainer
model: the same schedule, ``_run_layer`` and activation checkpoint, real top-8 of 128 routers.
"""

import sys
from contextlib import contextmanager
from types import ModuleType, SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from rl_engine.integrations.common import inkling2_routing_replay as R

HIDDEN, EXPERTS, TOP_K, VISITS = 16, 128, 8, 48


# ------------------------------------------------ abridged miles.utils.replay_base ---
class _Replay:
    def __init__(self, stream_idx):
        self.stream_idx, self.staged_forward_ids = stream_idx, None
        self.top_indices_list, self.forward_index, self.backward_index = [], 0, 0

    def record(self, ids):
        self.top_indices_list.append(ids.clone())

    def pop_forward(self):
        self.forward_index += 1
        return self.top_indices_list[self.forward_index - 1]

    def pop_backward(self):
        ids, self.top_indices_list[self.backward_index] = (
            self.top_indices_list[self.backward_index],
            None,
        )
        self.backward_index += 1
        return ids


class _Manager:
    def __init__(self):
        self.replays, self.current, self.enabled, self.stage = [], None, False, "fallthrough"

    def set_current(self, replay):
        self.current = replay

    def get_replay_indices(self, n_tokens, topk):
        if not self.enabled or self.stage not in ("replay_forward", "replay_backward"):
            return None
        if self.stage == "replay_backward":
            ids = self.current.pop_backward()
        else:
            ids = self.current.staged_forward_ids
        assert tuple(ids.shape) == (n_tokens, topk)
        return ids

    def record_indices(self, ids):
        if self.enabled and self.stage == "record":
            self.current.record(ids)

    def get_topk_fn(self, native, return_probs):
        def topk_fn(scores, topk, *args, **kwargs):
            ids = self.get_replay_indices(scores.shape[0], topk)
            if ids is None:
                ids = native(scores, topk, *args, **kwargs)
                self.record_indices(ids)
                return ids
            padding = (ids == -1).all(-1, keepdim=True)
            return torch.where(padding, torch.arange(topk, dtype=ids.dtype), ids)

        return topk_fn

    def register_to_module(self, module, name, stream_idx):
        replay = _Replay(stream_idx)
        self.replays.append(replay)
        setattr(module, name, replay)
        module.register_forward_pre_hook(lambda *a: self.set_current(replay))
        return replay


# -------------------------- abridged miles.backends.torchtitan_utils.routing_replay ---
def _stub_replay_module(manager):
    module = ModuleType("routing_replay")

    def _part_routers(part):
        raise AssertionError("Miles' own router walk sees 24 modules, not 48 visits")

    def install(model_parts):
        if not manager.enabled:
            return 0
        found = [module._part_routers(part) for part in model_parts]
        for part, routers in zip(model_parts, found, strict=True):
            replays = []
            for index, router in routers:
                select = router._select_experts
                topk = manager.get_topk_fn(
                    lambda s, k, bias, kw, select=select: select(s, bias, **kw), return_probs=False
                )
                router._select_experts = lambda s, bias=None, topk=topk, router=router, **kw: topk(
                    s, router.top_k, bias, kw
                )
                replays.append(manager.register_to_module(router, "routing_replay", index))
            inner = part.forward

            def forward(*args, inner=inner, replays=replays, **kwargs):
                if not manager.stage.startswith("replay"):
                    return inner(*args, **kwargs)
                with _stage(manager, "replay_forward"):
                    for replay in replays:
                        replay.staged_forward_ids = replay.pop_forward()
                    try:
                        return inner(*args, **kwargs)
                    finally:
                        for replay in replays:
                            replay.staged_forward_ids = None

            part.forward = forward
        return sum(map(len, found))

    module._part_routers, module.install = _part_routers, install
    return module


@contextmanager
def _stage(manager, name):
    previous, manager.stage = manager.stage, name
    try:
        yield
    finally:
        manager.stage = previous


def _register(replays, data, *, blocks):  # miles ... replay.data.register_replay_list_sequential
    for replay in replays:
        replay.record(data[0][:, replay.stream_idx])


# ------------------------------------------------------------------------ the model ---
class _Router(nn.Module):
    top_k = TOP_K

    def __init__(self):
        super().__init__()
        self.gate = nn.Linear(HIDDEN, EXPERTS, bias=False)

    def _select_experts(self, scores_TE, expert_bias_E=None, **router_kwargs):
        choice = scores_TE if expert_bias_E is None else scores_TE + expert_bias_E
        return choice.topk(self.top_k, dim=-1, sorted=True).indices


class _Block(nn.Module):
    def __init__(self, layer_id, strict):
        super().__init__()
        self.layer_id, self.strict = layer_id, strict
        self.feed_forward = nn.Module()
        self.feed_forward.router = _Router()
        self.experts = nn.Parameter(torch.randn(EXPERTS, HIDDEN))
        self.used: list[torch.Tensor] = []  # ids of every call, recomputes included

    def forward(self, blocks, partial, docs, messages=None):
        router = self.feed_forward.router
        scores = torch.sigmoid(router.gate(partial))
        if self.strict:
            ids = scores.detach().argsort(dim=-1, descending=True, stable=True)[:, :TOP_K]
            select = R.strict_selection(router)
            ids = ids if select is None else select(ids)
        else:
            ids = router._select_experts(scores, torch.zeros(EXPERTS))
        self.used.append(ids.clone())
        # dense product: indexing the experts would add their gradients in a random order on GPU
        weights = torch.zeros_like(scores).scatter(-1, ids, scores.gather(-1, ids))
        return blocks, partial + 0.1 * weights @ self.experts


class _Looped(nn.Module):
    """Schedule and ``_run_layer`` of Miles' ``Inkling2Model`` (no attention, no residual reads)."""

    core, num_passes = range(6, 18), 3

    def __init__(self, strict):
        super().__init__()
        self.layers = nn.ModuleDict({str(i): _Block(i, strict) for i in range(24)})
        self.loop_queries = nn.Module()
        self.strict, self.report = strict, None

    def _run_layer(self, layer, blocks, partial, docs, messages=None):
        if not torch.is_grad_enabled():
            return layer(blocks, partial, docs, messages)

        def run(partial_):
            return layer(blocks, partial_, docs, messages)[1]

        return blocks, checkpoint(run, partial, use_reentrant=False)

    def forward(self, x):
        layers, blocks = list(self.layers.values()), []
        for layer in layers[: self.core.start]:
            blocks, x = self._run_layer(layer, blocks, x, None)
        for index in range(self.num_passes):
            messages = None if index == 0 else (self.loop_queries, [], 0)
            for layer in layers[self.core.start : self.core.stop]:
                blocks, x = self._run_layer(layer, blocks, x, None, messages)
        for layer in layers[self.core.stop :]:
            blocks, x = self._run_layer(layer, blocks, x, None)
        self.report = R.finish_forward(self) if self.strict else None
        return x


@pytest.fixture
def miles(monkeypatch):
    """(manager, patched replay module), Miles' own when it is importable.

    Miles hands the replayed ids over on the accelerator, so there the model runs on it too.
    """
    device = None
    try:
        from miles.backends.torchtitan_utils import routing_replay as module
        from miles.backends.training_utils.replay.data import register_replay_list_sequential
        from miles.utils.replay_base import routing_replay_manager as manager

        register = register_replay_list_sequential
        for name in ("enabled", "stage", "enable_check_replay_result"):
            monkeypatch.setattr(manager, name, getattr(manager, name))
        monkeypatch.setattr(manager, "replays", [])
        device = "cuda" if torch.cuda.is_available() else None
    except ImportError:
        manager, register = _Manager(), _register
        module = _stub_replay_module(manager)
        base = ModuleType("miles.utils.replay_base")
        base.routing_replay_manager = manager
        for name in ("miles", "miles.utils"):
            monkeypatch.setitem(sys.modules, name, ModuleType(name))
        monkeypatch.setitem(sys.modules, base.__name__, base)
    monkeypatch.setattr(manager, "register_replay_list_func", register, raising=False)
    monkeypatch.setattr(module, "_part_routers", module._part_routers)
    monkeypatch.setattr(module, "install", module.install)
    monkeypatch.delenv(R.ROUTE_CHECK, raising=False)
    R._CHECKED.clear()
    R.patch_replay(module)
    manager.enabled = True
    torch.set_default_device(device)
    yield manager, module
    torch.set_default_device(None)


def _model(module, strict):
    torch.manual_seed(0)
    model = _Looped(strict)
    assert module.install([model]) == VISITS
    return model


def _routes(model, x):
    """``[tokens, 48, 8]`` int32 routes the model takes on its own, like a rollout returns them."""
    for block in model.layers.values():
        block.used.clear()
    with torch.no_grad():
        model(x)
    order = [*range(6), *(i for _ in range(3) for i in range(6, 18)), *range(18, 24)]
    calls = {i: iter(model.layers[str(i)].used) for i in range(24)}
    return torch.stack([next(calls[i]) for i in order], dim=1).int()


def _attach(manager, rows):
    for replay in manager.replays:
        replay.top_indices_list, replay.forward_index, replay.backward_index = [], 0, 0
    rows = rows.cpu()  # as in rollout data
    manager.register_replay_list_func(manager.replays, [rows], blocks=[(0, rows.shape[1])])


def _padded(rows, n=2):
    return torch.cat([rows[:-n], torch.full_like(rows[-n:], -1)])


def test_installs_one_stream_per_visit(miles):
    manager, module = miles
    model = _model(module, strict=False)
    assert [r.stream_idx for r in manager.replays] == list(range(VISITS))
    assert [v for v, _ in R.visit_routers(model)] == list(range(VISITS))  # idempotent
    names = [n for n, _ in model.named_modules()]
    assert not any("rlk" in n for n in names)  # checkpoint keys and module tree are unchanged
    routers = [block.feed_forward.router for block in model.layers.values()]
    assert [len(r.rlk_visits) for r in routers] == [1] * 6 + [3] * 12 + [1] * 6


@pytest.mark.parametrize("strict", [False, True])
def test_each_visit_replays_its_own_routes_and_so_does_the_recompute(miles, strict):
    manager, module = miles
    model = _model(module, strict)
    x = torch.randn(9, HIDDEN)
    # routes of another input: nothing but the replay can produce them
    rows = _routes(model, torch.randn(9, HIDDEN))
    assert not torch.equal(rows[:, 6], rows[:, 18])  # the passes of a core layer differ
    _attach(manager, rows)
    for block in model.layers.values():
        block.used.clear()
    with _stage(manager, "replay_backward"):
        model(x).sum().backward()
    for block in model.layers.values():
        i = block.layer_id
        visits = [i] if i < 6 else [i, i + 12, i + 24] if i < 18 else [i + 24]
        # forward in visit order, recompute (backward) in reverse
        for used, visit in zip(block.used, visits + visits[::-1], strict=True):
            assert torch.equal(used.int(), rows[:, visit]), (i, visit)
    assert [(r.forward_index, r.backward_index) for r in manager.replays] == [(1, 1)] * VISITS


def test_strict_replay_of_the_same_routes_changes_nothing(miles):
    manager, module = miles
    model = _model(module, strict=True)
    x = torch.randn(9, HIDDEN)
    want = model(x)  # replay installed, stage fallthrough: the trainer's own routes
    assert model.report is None
    want.sum().backward()
    want_grads = [p.grad.clone() for p in model.parameters()]
    model.zero_grad()
    _attach(manager, _padded(_routes(model, x)))
    with _stage(manager, "replay_backward"):
        got = model(x)
        assert model.report == {"visits": VISITS, "tokens": 7, "differing": 0}
        got.sum().backward()
    assert torch.equal(got, want)
    assert all(torch.equal(p.grad, g) for p, g in zip(model.parameters(), want_grads, strict=True))


@pytest.mark.parametrize("change", ["expert", "slot order"])
def test_strict_logprob_pass_fails_on_a_route_of_its_own_it_would_not_take(
    miles, monkeypatch, change
):
    manager, module = miles
    model = _model(module, strict=True)
    x = torch.randn(9, HIDDEN)
    rows = _routes(model, x)
    if change == "expert":
        unused = next(e for e in range(EXPERTS) if e not in rows[3, 47].tolist())
        rows[3, 47, 5] = unused
    else:
        rows[3, 47] = rows[3, 47].flip(0)
    _attach(manager, rows)
    with torch.no_grad(), _stage(manager, "replay_forward"):
        with pytest.raises(RuntimeError, match=r"differ from the strict trainer.*\{47: 1\}"):
            model(x)
    # a train pass may legitimately differ after an optimizer step: recorded only
    _attach(manager, rows)
    with _stage(manager, "replay_backward"):
        model(x)
    assert model.report == {"visits": VISITS, "tokens": 9, "differing": 1}
    monkeypatch.setenv(R.ROUTE_CHECK, "record")
    _attach(manager, rows)
    with torch.no_grad(), _stage(manager, "replay_forward"):
        model(x)
    assert model.report["differing"] == 1
    monkeypatch.setenv(R.ROUTE_CHECK, "off")
    with pytest.raises(ValueError, match="expected enforce or record"):
        R.route_check()


def test_strict_forward_that_ignores_a_stream_fails(miles):
    """Miles pops the streams before the forward, so its consumption guard would still pass."""
    manager, module = miles
    model = _model(module, strict=True)
    x = torch.randn(9, HIDDEN)
    _attach(manager, _routes(model, x))
    model.layers["10"].feed_forward.router.rlk_visits = None  # strict_selection -> no replay
    with torch.no_grad(), _stage(manager, "replay_forward"):
        with pytest.raises(RuntimeError, match="only 45 of 48 logical visits"):
            model(x)


def test_registration_refuses_rows_that_are_not_this_models_routes(miles):
    manager, module = miles
    model = _model(module, strict=True)
    rows = _routes(model, torch.randn(9, HIDDEN))
    for bad, message in [
        (torch.zeros_like(rows), "duplicate"),  # nothing captured
        (rows[:, :24], "48 logical visits"),  # physical layers only
        (torch.full_like(rows, -1), "no captured"),
        (rows.index_fill(1, torch.tensor([30]), 0), "duplicate"),  # one visit not captured
        (rows.index_fill(0, torch.tensor([4]), 0), "duplicate"),  # one token not captured
    ]:
        with pytest.raises(ValueError, match=message):
            _attach(manager, bad)


def test_miles_refuses_a_rollout_without_routes(miles):
    data = pytest.importorskip("miles.backends.training_utils.replay.data")  # real Miles only
    with pytest.raises(ValueError, match="rollout_routed_experts is required"):
        data.attach_replay_data(
            miles[0], args=None, data_iterator=None, num_microbatches=None, rollout_data={}
        )


def test_replay_off_leaves_the_model_alone(miles):
    manager, module = miles
    manager.enabled = False
    model = _Looped(strict=True)
    assert module.install([model]) == 0
    router = model.layers["6"].feed_forward.router
    assert R.strict_selection(router) is None and not hasattr(router, "rlk_visits")
    assert "_run_layer" not in vars(model) and "_select_experts" not in vars(router)
    model(torch.randn(3, HIDDEN))
    assert model.report is None


def test_other_models_keep_miles_own_router_walk(miles):
    _, module = miles
    calls = []
    fake = SimpleNamespace(
        _part_routers=lambda part: calls.append(part) or [], install=lambda parts: 0
    )
    R.patch_replay(fake)
    part = SimpleNamespace(loop_queries=None)
    assert fake._part_routers(part) == [] and calls == [part]


def test_num_layers_counts_visits_for_the_looped_model_only():
    module = SimpleNamespace(resolve_fsdp_num_layers=lambda c: c.text_config.num_hidden_layers)
    R.patch_arguments(module)
    loop = {"core_start": 6, "core_end": 18, "num_passes": 3}
    for extra, want in ({"loop_config": loop}, VISITS), ({"loop_config": None}, 24), ({}, 24):
        config = SimpleNamespace(text_config=SimpleNamespace(num_hidden_layers=24, **extra))
        assert module.resolve_fsdp_num_layers(config) == want


def test_route_with_replayed_ids_recomputes_the_weights_of_those_ids(monkeypatch):
    from rl_engine.models.inkling2.strict import ops

    monkeypatch.setattr(ops, "det_linear", lambda x, w, out_dtype: (x.float() @ w.float().T))
    torch.manual_seed(1)
    x, w, bias = torch.randn(5, HIDDEN), torch.randn(EXPERTS, HIDDEN), torch.randn(EXPERTS)
    w.requires_grad_()
    ids, weights = ops.route(x, w, bias, top_k=TOP_K, route_scale=8.0)
    same_ids, same = ops.route(x, w, bias, top_k=TOP_K, route_scale=8.0, select=lambda own: own)
    assert torch.equal(ids, same_ids) and torch.equal(weights, same)
    other = ids.flip(-1)
    got_ids, got = ops.route(x, w, bias, top_k=TOP_K, route_scale=8.0, select=lambda own: other)
    scores = torch.sigmoid(x @ w.T).gather(1, other)
    assert got_ids is other
    torch.testing.assert_close(got, scores / scores.sum(-1, keepdim=True) * 8.0)
    grads = [torch.autograd.grad(y.square().sum(), w)[0] for y in (weights, same)]
    assert torch.equal(*grads)
