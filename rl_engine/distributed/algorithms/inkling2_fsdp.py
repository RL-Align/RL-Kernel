# SPDX-License-Identifier: Apache-2.0
"""INK-35 / INK-21: deterministic gradient reduction for Inkling 2 under FSDP2 + EP.

Three independent pieces, installed on an already parallelized TorchTitan /
Miles model by :func:`install_deterministic_training`:

``dispatch``
    Every TorchTitan token dispatcher gets the slot-ordered FP32 backward of
    :func:`~rl_engine.distributed.algorithms.inkling2_ep.expand_token_rows`
    (forward bits unchanged).
``reduce_scatter``
    Every FSDP2 module reduces gradients through
    :class:`DeterministicReduceScatter`: the fixed balanced tree of
    ``DeterministicCollective`` (CUDA IPC, one host, when ``rl_engine._C`` is
    built) or the same tree over an ``all_to_all`` (NCCL, any topology). Both
    give the same bits, so a single-node B200 run and a two-node H100 run use
    one reduction order.
``shared_grad``
    INK-21. The core layers (``model.core``, L6-17) run ``num_passes`` (3)
    times per forward, and FSDP2 reduce-scatters and accumulates their
    gradient once per visit, in backward order. :class:`SharedWeightVisitFold`
    keeps each visit's reduced shard apart and folds them in FP32 in the
    declared visit order (``forward``: visit 0, 1, 2, the RFC contract;
    ``backward``: 2, 1, 0, which needs no extra memory and equals FSDP2's own
    accumulation), then accumulates micro-batches in arrival order.

All ranks must install the same pieces in the same order (installation runs
collectives on every FSDP process group).
"""

from __future__ import annotations

import json
import os
import re
import socket
import time
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from rl_engine.distributed.algorithms.inkling2_ep import (
    all_to_all_reduce_scatter,
    make_deterministic_dispatcher,
)
from rl_engine.distributed.algorithms.tensor_digest import combine_digests, tensor_digest

PIECES = ("dispatch", "reduce_scatter", "shared_grad")
DEFAULT_CHUNK_BYTES = 256 * 1024 * 1024
DEFAULT_IPC_BYTES = 64 * 1024 * 1024

try:  # torch >= 2.8
    from torch.distributed.fsdp._fully_shard._fsdp_api import ReduceScatter as _ReduceScatterBase
except ImportError:  # pragma: no cover - older torch has no custom-comm API
    _ReduceScatterBase = object  # type: ignore[assignment,misc]


def _fsdp_module_type():
    from torch.distributed.fsdp import FSDPModule

    return FSDPModule


def _ipc_available() -> bool:
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    try:
        from rl_engine import _C
    except ImportError:
        return False
    return hasattr(_C, "deterministic_collective_reduce_scatter")


def _is_sum(op) -> bool:
    try:
        return bool(op == dist.ReduceOp.SUM)
    except (TypeError, RuntimeError):
        return False


def _is_avg(op) -> bool:
    try:
        return bool(op == dist.ReduceOp.AVG)
    except (TypeError, RuntimeError):
        return False


class DeterministicReduceScatter(_ReduceScatterBase):  # type: ignore[misc,valid-type]
    """FSDP2 ``ReduceScatter`` comm with a fixed balanced-tree reduction order.

    ``mode``: ``auto`` (IPC on one host when ``_C`` is built, else
    all-to-all), ``ipc`` or ``all_to_all``. Groups must be registered with
    :meth:`prepare` (collective) before the first backward. Supports SUM and
    AVG (SUM, then one division); PREMUL_SUM is rejected, so callers set
    ``set_force_sum_reduction_for_comms(True)`` as Miles does.
    """

    def __init__(
        self,
        *,
        mode: str = "auto",
        ipc_bytes: int = DEFAULT_IPC_BYTES,
        chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    ) -> None:
        if mode not in ("auto", "ipc", "all_to_all"):
            raise ValueError("mode must be auto, ipc or all_to_all")
        self.mode = mode
        self.ipc_bytes = int(ipc_bytes)
        self.chunk_bytes = int(chunk_bytes)
        self._paths: dict[int, str] = {}
        self._collectives: dict[int, Any] = {}
        self.calls: Counter[str] = Counter()
        self.bytes: Counter[str] = Counter()

    # -- setup (collective) -------------------------------------------------
    def prepare(self, group) -> str:
        """Decide (collectively) and cache the path for ``group``; returns it."""
        key = id(group)
        if key in self._paths:
            return self._paths[key]
        world = dist.get_world_size(group)
        path = "all_to_all"
        if world == 1:
            path = "local"
        elif self.mode != "all_to_all":
            hosts: list[Any] = [None] * world
            dist.all_gather_object(hosts, (socket.gethostname(), _ipc_available()), group=group)
            one_host = len({host for host, _ in hosts}) == 1 and all(ok for _, ok in hosts)
            if one_host and world in (2, 4, 8):
                from rl_engine.distributed.algorithms.collectives import (
                    create_deterministic_collective,
                )

                self._collectives[key] = create_deterministic_collective(
                    group=group, max_size_bytes=self.ipc_bytes
                )
                path = "ipc"
            elif self.mode == "ipc":
                raise RuntimeError(
                    f"ipc reduce-scatter needs one host and rl_engine._C on every rank: {hosts}"
                )
        self._paths[key] = path
        return path

    # -- FSDP2 Comm API -----------------------------------------------------
    def allocate(self, size, *, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        return torch.empty(*size, dtype=dtype, device=device)

    def __call__(self, output_tensor, input_tensor, group, op, async_op: bool = False):
        if async_op:
            raise ValueError("deterministic reduce-scatter is stream-ordered, not async")
        average = _is_avg(op)
        if not (average or _is_sum(op)):
            raise ValueError(f"unsupported reduce op {op}; force SUM reduction for comms")
        path = self._paths.get(id(group))
        if path is None:
            raise RuntimeError("reduce-scatter group was not prepared")
        world = dist.get_world_size(group)
        if path == "ipc":
            self._ipc_reduce_scatter(output_tensor, input_tensor, self._collectives[id(group)])
        else:
            all_to_all_reduce_scatter(
                output_tensor, input_tensor, group, chunk_bytes=self.chunk_bytes
            )
        if average and world > 1:
            output_tensor.div_(world)
        self.calls[path] += 1
        self.bytes[path] += input_tensor.numel() * input_tensor.element_size()
        return None

    def _ipc_reduce_scatter(self, output, input, collective) -> None:
        world = collective.world_size
        shard = output.numel()
        slices = input.view(world, shard)
        flat_out = output.view(-1)
        step = max(1, min(shard, self.ipc_bytes // (world * input.element_size())))
        for start in range(0, shard, step):
            stop = min(shard, start + step)
            if (start, stop) == (0, shard):
                collective.reduce_scatter(input.view(-1), out=flat_out)
            else:
                send = slices[:, start:stop].contiguous().view(-1)
                collective.reduce_scatter(send, out=flat_out[start:stop])

    def summary(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "paths": sorted(set(self._paths.values())),
            "calls": dict(self.calls),
            "bytes": dict(self.bytes),
        }


@dataclass
class _VisitState:
    visits: int
    parts: list[torch.Tensor] = field(default_factory=list)
    total: torch.Tensor | None = None
    template: Any = None
    materialized: bool = False
    arrived: int = 0


class SharedWeightVisitFold:
    """INK-21: fold the per-visit reduced gradients of looped weights in a declared order.

    Installed through FSDP2's post-accumulate-grad hooks on the sharded
    parameters of the core-layer FSDP modules. Each visit's reduce-scatter
    output is taken out of ``param.grad`` (so FSDP2 never adds visits into
    each other), and when the micro-batch's last visit arrives the shards are
    folded in FP32 in ``order`` by
    :func:`rl_engine.models.inkling2.shared_weight_grad.accumulate_shared_weight_gradients`.
    Micro-batch totals are summed in arrival order; ``param.grad`` holds the
    running total between backward passes, so clipping and the optimizer see
    a normal gradient.
    """

    def __init__(self, *, visits: int, order: str = "forward") -> None:
        if visits < 1:
            raise ValueError("visits must be positive")
        if order not in ("forward", "backward"):
            raise ValueError("order must be forward or backward")
        self.visits = visits
        self.order = order
        self._states: dict[torch.nn.Parameter, _VisitState] = {}
        self._callback_queued = False
        self.folds = 0
        self.partial_folds = 0
        self.peak_held_bytes = 0
        self._held_bytes = 0

    def attach(self, module: torch.nn.Module) -> int:
        count = 0
        for param in _fsdp_params(module):
            if param in self._states or not param.requires_grad:
                continue
            self._states[param] = _VisitState(self.visits)
            param.register_post_accumulate_grad_hook(self._on_grad)
            count += 1
        module.register_forward_pre_hook(self._on_forward, prepend=True)
        return count

    # A new micro-batch: take back the running total so FSDP2 assigns fresh
    # per-visit gradients instead of adding into it.
    def _on_forward(self, module, args) -> None:
        for param in _fsdp_params(module):
            state = self._states.get(param)
            if state is None:
                continue
            grad = param.grad
            if grad is None:
                if state.materialized:  # optimizer zeroed the gradients: new step
                    state.total, state.materialized = None, False
                continue
            local = grad._local_tensor if hasattr(grad, "_local_tensor") else grad
            if not (state.materialized and state.total is not None and local is state.total):
                state.total = local
            state.template = grad
            state.materialized = False
            param.grad = None

    def _on_grad(self, param) -> None:
        state = self._states[param]
        grad = param.grad
        if grad is None:
            return
        state.template = grad
        local = grad._local_tensor if hasattr(grad, "_local_tensor") else grad
        param.grad = None
        if self.order == "backward":
            # running FP32 sum in arrival (= backward) order, as FSDP2's own `+=`
            state.parts = [local if not state.parts else state.parts[0] + local]
        else:
            state.parts.append(local)
            self._held_bytes += local.numel() * local.element_size()
            self.peak_held_bytes = max(self.peak_held_bytes, self._held_bytes)
        state.arrived += 1
        if state.arrived == state.visits:
            self._fold(state, partial=False)
        self._queue_finalize()

    def _fold(self, state: _VisitState, *, partial: bool) -> None:
        from rl_engine.models.inkling2.shared_weight_grad import accumulate_shared_weight_gradients

        parts = state.parts
        if self.order == "forward":
            # parts arrive in backward order (last visit first); visit v = n-1-i
            n = len(parts)
            by_visit = {n - 1 - i: part for i, part in enumerate(parts)}
            folded = accumulate_shared_weight_gradients(by_visit, visit_order=range(n))
            self._held_bytes -= sum(p.numel() * p.element_size() for p in parts)
        else:
            folded = parts[0]
        state.total = folded if state.total is None else state.total + folded
        state.parts = []
        state.arrived = 0
        self.folds += 1
        self.partial_folds += int(partial)

    def _queue_finalize(self) -> None:
        if self._callback_queued:
            return
        self._callback_queued = True
        torch.autograd.Variable._execution_engine.queue_callback(self._finalize)

    def _finalize(self) -> None:
        self._callback_queued = False
        for param, state in self._states.items():
            if state.parts:
                self._fold(state, partial=True)
            if state.total is None or state.materialized:
                continue
            template = state.template
            grad: torch.Tensor
            if hasattr(template, "_local_tensor"):
                from torch.distributed.tensor import DTensor

                grad = DTensor.from_local(
                    state.total,
                    template.device_mesh,
                    template.placements,
                    run_check=False,
                    shape=template.shape,
                    stride=template.stride(),
                )
            else:
                grad = state.total
            param.grad = grad
            state.materialized = True

    def summary(self) -> dict[str, Any]:
        return {
            "params": len(self._states),
            "visits": self.visits,
            "order": self.order,
            "folds": self.folds,
            "partial_folds": self.partial_folds,
            "peak_held_bytes": self.peak_held_bytes,
        }


def _fsdp_params(module: torch.nn.Module) -> Iterable[torch.nn.Parameter]:
    """The sharded parameters FSDP2 manages for ``module`` (its own state only)."""
    state = module._get_fsdp_state()  # type: ignore[operator]
    for group in state._fsdp_param_groups:
        for fsdp_param in group.fsdp_params:
            yield fsdp_param.sharded_param


_LAYER = re.compile(r"^layers\.(\d+)(?:\.|$)")


def _core_layers(model: torch.nn.Module, core: range | None) -> range:
    if core is not None:
        return core
    found = getattr(model, "core", None)
    if isinstance(found, range):
        return found
    raise ValueError("model has no `core` range; pass core=range(start, stop)")


def install_deterministic_training(
    model_parts: list[torch.nn.Module],
    *,
    pieces: Iterable[str] = PIECES,
    collective: str = "auto",
    visit_order: str = "forward",
    core: range | None = None,
    ipc_bytes: int = DEFAULT_IPC_BYTES,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
) -> dict[str, Any]:
    """Install the requested pieces on every model part; returns an install report."""
    pieces = tuple(pieces)
    unknown = set(pieces) - set(PIECES)
    if unknown:
        raise ValueError(f"unknown pieces {sorted(unknown)}; expected a subset of {PIECES}")
    fsdp_module = _fsdp_module_type()
    report: dict[str, Any] = {"pieces": list(pieces)}
    if "dispatch" in pieces:
        swapped: Counter[str] = Counter()
        for model in model_parts:
            for name, module in model.named_modules():
                if name.endswith("token_dispatcher") and make_deterministic_dispatcher(module):
                    swapped[type(module).__name__] += 1
        report["dispatch"] = dict(swapped)
    if "reduce_scatter" in pieces:
        comm = DeterministicReduceScatter(
            mode=collective, ipc_bytes=ipc_bytes, chunk_bytes=chunk_bytes
        )
        modules = 0
        for model in model_parts:
            for module in model.modules():
                if not isinstance(module, fsdp_module):
                    continue
                state = module._get_fsdp_state()
                module.set_force_sum_reduction_for_comms(True)
                # TorchTitan gives an EP block two param groups (dense params on
                # the dp mesh, experts on the edp mesh); the public
                # set_custom_reduce_scatter refuses that, but this comm is
                # prepared per process group, so it is set on every group.
                for group in state._fsdp_param_groups:
                    comm.prepare(group._reduce_scatter_process_group)
                    group._reduce_scatter_comm = comm
                modules += 1
        report["reduce_scatter"] = {"modules": modules, **comm.summary()}
        report["_comm"] = comm
    if "shared_grad" in pieces:
        folds = []
        for model in model_parts:
            layers = _core_layers(model, core)
            passes = int(getattr(model, "num_passes", 3))
            fold = SharedWeightVisitFold(visits=passes, order=visit_order)
            attached = 0
            for name, module in model.named_modules():
                match = _LAYER.match(name)
                if match and int(match.group(1)) in layers and isinstance(module, fsdp_module):
                    attached += fold.attach(module)
            folds.append(fold)
            report.setdefault("shared_grad", []).append(
                {"core": [layers.start, layers.stop], "params": attached, "order": visit_order}
            )
        report["_folds"] = folds
    return report


def public_report(report: dict[str, Any]) -> dict[str, Any]:
    """The JSON-safe part of an install report, with live counters."""
    out = {k: v for k, v in report.items() if not k.startswith("_")}
    if "_comm" in report:
        out["reduce_scatter"] = {**out["reduce_scatter"], **report["_comm"].summary()}
    if "_folds" in report:
        out["shared_grad_live"] = [fold.summary() for fold in report["_folds"]]
    return out


class StepDigestWriter:
    """Per-rank JSONL of gradient (before ``optimizer.step``) and parameter (after) digests.

    Digests are of each parameter's local shard (``tensor_digest``), so two
    runs compare rank by rank. A small leading sample of every local tensor
    is saved alongside (``.pt``), to size differences without full dumps.
    """

    def __init__(self, out_dir: str | os.PathLike, *, sample: int = 4096) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.sample = sample
        self.step = 0
        self._named: list[tuple[str, torch.nn.Parameter]] = []
        self._t0 = time.perf_counter()

    def attach(self, model_parts: list[torch.nn.Module], optimizers: list[Any]) -> None:
        for part, model in enumerate(model_parts):
            prefix = f"{part}." if len(model_parts) > 1 else ""
            self._named += [(prefix + n, p) for n, p in model.named_parameters()]
        if not optimizers:
            raise ValueError("no optimizers to attach to")
        # one record per training step even with several optimizers
        optimizers[0].register_step_pre_hook(lambda *_: self._record("grad"))
        optimizers[-1].register_step_post_hook(lambda *_: self._record("param"))

    @staticmethod
    def _local(t: torch.Tensor) -> torch.Tensor:
        return t._local_tensor if hasattr(t, "_local_tensor") else t

    @torch.no_grad()
    def _record(self, kind: str) -> None:
        if kind == "grad":
            self.step += 1
        start = time.perf_counter()
        digests: dict[str, str] = {}
        samples: dict[str, torch.Tensor] = {}
        for name, param in self._named:
            value = param.grad if kind == "grad" else param
            if value is None:
                continue
            local = self._local(value).detach()
            digests[name] = tensor_digest(local)
            samples[name] = local.reshape(-1)[: self.sample].float().cpu()
        line = {
            "step": self.step,
            "kind": kind,
            "rank": self.rank,
            "tensors": len(digests),
            "combined": combine_digests(digests) if digests else None,
            "seconds": round(time.perf_counter() - start, 3),
            "digests": digests,
        }
        with open(self.out_dir / f"rank{self.rank}.jsonl", "a") as f:
            f.write(json.dumps(line) + "\n")
        torch.save(samples, self.out_dir / f"rank{self.rank}-{kind}-step{self.step}.pt")
