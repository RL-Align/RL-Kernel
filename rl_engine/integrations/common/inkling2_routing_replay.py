# SPDX-License-Identifier: Apache-2.0
"""INK-25 / INK-60: Miles rollout routing replay (R3) for the looped Inkling 2 model.

Miles replays one stream per router module, keyed by the router's physical layer. The core
routers run once per pass, so one stream per module cannot hold their three selections. Here
every logical visit (0-47, execution order) of a router is a module of its own
(:class:`RouterVisit`), and Miles' installer sees 48 routers. Queues, staging, the recompute
cursor, the consumption guard and the ``--ci-test`` check stay Miles' own; the only switch is
Miles' ``--use-rollout-routing-replay``.

* Native trainer: the router's ``_select_experts`` asks the current visit, whose selection
  Miles replaced.
* Strict trainer: ``strict.ops.route`` hands its own selection to :func:`strict_selection`,
  which takes the replayed ids. Strict router inputs have the rollout's bits, so the two must
  be equal: every forward counts the tokens whose ids or slot order differ, and the
  old-logprob pass, which runs on the rollout's weights, fails on any. (A later optimizer
  step of the same rollout may differ legitimately, so train passes only record the count.)
  A replayed forward also fails unless every logical visit took its routes: Miles pops the
  streams before the forward, so its own guard cannot see a router that ignored them.
  Tokens without a rollout row (each sample's last one and the padding) keep the trainer's
  own selection, so R3 on and off give the same bits, gradients included.

The bootstrap (``titan_bootstrap/sitecustomize.py``) applies :func:`patch_replay` and
:func:`patch_arguments` when Miles imports the two modules. No Miles file is changed.
"""

from __future__ import annotations

import os
from functools import partial
from typing import Any, Callable

import torch
from torch import nn

from rl_engine.models.inkling2.routing_replay import check_route_rows, logical_visit

# enforce (default): the strict old-logprob pass fails on a route the trainer would not choose
# itself; record: only write the count (rollouts from older weights, e.g. asynchronous runs)
ROUTE_CHECK = "RL_KERNEL_INKLING2_ROUTE_CHECK"
_VISITS = "_rlk_router_visits"


def route_check(env=None) -> str:
    value = (os.environ if env is None else env).get(ROUTE_CHECK) or "enforce"
    if value not in ("enforce", "record"):
        raise ValueError(f"{ROUTE_CHECK}={value!r}; expected enforce or record")
    return value


def _manager():
    from miles.utils.replay_base import routing_replay_manager

    return routing_replay_manager


class RouterVisit(nn.Module):
    """One logical visit of a router, in the shape Miles' replay installer expects a router."""

    routing_replay: Any  # Miles' replay stream, set by its installer

    def __init__(self, router: Any, visit: int):
        super().__init__()
        self.visit = visit
        self.top_k = router.top_k
        self._select_experts = router._select_experts  # Miles wraps this instance attribute

    def forward(self, scores_TE, expert_bias_E=None, **router_kwargs):
        return self._select_experts(scores_TE, expert_bias_E, **router_kwargs)


class _LayerAtVisit:
    """A block bound to its logical visit; a checkpoint recompute calls it with the same one."""

    def __init__(self, layer: Any, visit: int):
        self.layer, self.visit, self.layer_id = layer, visit, layer.layer_id

    def __call__(self, *args):
        self.layer.feed_forward.router.rlk_visit = self.visit
        return self.layer(*args)


def is_looped(part: Any) -> bool:
    return getattr(part, "loop_queries", None) is not None


def visit_routers(part: Any) -> list[tuple[int, nn.Module]]:
    """``(logical visit, RouterVisit)`` of a looped Inkling 2 model, in visit order (idempotent)."""
    installed = getattr(part, _VISITS, None)
    if installed is not None:
        return installed
    core, num_passes = part.core, part.num_passes
    visit_of = partial(
        logical_visit, core_start=core.start, core_end=core.stop, num_passes=num_passes
    )
    routers: list[tuple[int, nn.Module]] = []
    for layer in part.layers.values():
        router = layer.feed_forward.router
        at = [
            visit_of(layer.layer_id, i) for i in range(num_passes if layer.layer_id in core else 1)
        ]
        visits = {visit: RouterVisit(router, visit) for visit in at}
        router.rlk_visits = visits  # a plain dict: not submodules, the module tree is unchanged
        router._select_experts = partial(_select_at_visit, router)
        routers += visits.items()

    run_layer = part._run_layer
    passes: dict[int, int] = {}

    def run_layer_at_visit(layer, blocks, partial_, docs, messages=None):
        # the first core pass carries no messages, every later one does
        layer_id = layer.layer_id
        passes[layer_id] = 0 if messages is None else passes[layer_id] + 1
        bound = _LayerAtVisit(layer, visit_of(layer_id, passes[layer_id]))
        return run_layer(bound, blocks, partial_, docs, messages)

    part._run_layer = run_layer_at_visit
    routers.sort(key=lambda pair: pair[0])
    setattr(part, _VISITS, routers)
    return routers


def _select_at_visit(router, scores_TE, expert_bias_E=None, **router_kwargs):
    return router.rlk_visits[router.rlk_visit](scores_TE, expert_bias_E, **router_kwargs)


# ----------------------------------------------------------------- strict ---

_CHECKED: dict[int, torch.Tensor] = {}  # the running forward's replayed visits: [tokens, differing]


def strict_selection(router) -> Callable[[torch.Tensor], torch.Tensor] | None:
    """``select`` for ``strict.ops.route`` at the router's current visit; None without R3."""
    visits = getattr(router, "rlk_visits", None)
    return None if visits is None else partial(_replayed, visits[router.rlk_visit])


def _replayed(visit: RouterVisit, own_TK: torch.Tensor) -> torch.Tensor:
    manager = _manager()
    manager.set_current(visit.routing_replay)
    replayed_TK = manager.get_replay_indices(*own_TK.shape)
    if replayed_TK is None:
        manager.record_indices(own_TK)
        return own_TK
    replayed_TK = replayed_TK.to(own_TK.dtype)
    has_row_T = (replayed_TK != -1).any(dim=-1)
    if manager.stage != "replay_backward":  # not again in a checkpoint recompute
        differs_T = (replayed_TK != own_TK).any(dim=-1) & has_row_T
        _CHECKED[visit.visit] = torch.stack([has_row_T.sum(), differs_T.sum()])
    return torch.where(has_row_T.unsqueeze(-1), replayed_TK, own_TK)


def finish_forward(part: Any) -> dict | None:
    """The route check of ``part``'s forward that just ran, for its readback line.

    None when the forward did not replay (R3 off, or a pass outside Miles' replay stages).
    """
    visits = getattr(part, _VISITS, None)
    checked = dict(_CHECKED)
    _CHECKED.clear()
    if visits is None or _manager().stage != "replay_forward":
        return None
    if sorted(checked) != [visit for visit, _ in visits]:
        raise RuntimeError(
            f"R3: only {len(checked)} of {len(visits)} logical visits took the rollout's routes"
        )
    counts = dict(zip(sorted(checked), torch.stack([checked[v] for v in sorted(checked)]).tolist()))
    differing = {visit: n for visit, (_, n) in counts.items() if n}
    report = {
        "visits": len(counts),
        "tokens": counts[0][0],
        "differing": sum(differing.values()),
    }
    if differing and not torch.is_grad_enabled() and route_check() == "enforce":
        raise RuntimeError(
            "R3: the rollout's routes differ from the strict trainer's own selection on the same "
            f"weights; differing tokens per logical visit: {differing}"
        )
    return report


# ---------------------------------------------------------------- patches ---


def patch_replay(module) -> None:
    """``miles.backends.torchtitan_utils.routing_replay``: visits as routers, checked rows."""
    native_routers, native_install = module._part_routers, module.install

    def part_routers(part):
        return visit_routers(part) if is_looped(part) else native_routers(part)

    def install(model_parts):
        count = native_install(model_parts)
        if count and any(is_looped(part) for part in model_parts):
            manager = _manager()
            manager.register_replay_list_func = _checked(manager.register_replay_list_func)
        return count

    module._part_routers = part_routers
    module.install = install


def _checked(register: Callable) -> Callable:
    def register_checked(replay_list, replay_data, *, blocks):
        for rows in replay_data:
            check_route_rows(rows)
        register(replay_list, replay_data, blocks=blocks)

    return register_checked


def patch_arguments(module) -> None:
    """``miles.utils.arguments``: ``args.num_layers`` counts the logical visits of a looped model.

    Without Megatron, Miles uses it only as the layer axis of the routed-experts payload.
    """
    native = module.resolve_fsdp_num_layers

    def resolve_fsdp_num_layers(hf_config):
        layers = native(hf_config)
        loop = getattr(getattr(hf_config, "text_config", None), "loop_config", None)
        if not loop:
            return layers
        return layers + (loop["num_passes"] - 1) * (loop["core_end"] - loop["core_start"])

    module.resolve_fsdp_num_layers = resolve_fsdp_num_layers
