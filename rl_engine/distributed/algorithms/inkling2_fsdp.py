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
    times per forward; by default autograd sums the three visits' gradients
    into the unsharded BF16 gradient before FSDP2's single reduce-scatter.
    :class:`SharedWeightVisitFold` keeps each visit's gradient apart and folds
    them in FP32 in a declared visit order, and FSDP2 reduce-scatters that FP32
    fold. Default ``backward`` (2, 1, 0, the arrival order): one FP32 running
    sum per parameter. ``forward`` (0, 1, 2, the RFC contract order) keeps the
    two later visits' BF16 gradients until the first visit's arrives.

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
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch.utils._pytree import tree_leaves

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


class _VisitAlias(torch.autograd.Function):
    """Identity on one visit's use of an unsharded parameter; its backward hands the
    visit's gradient to :class:`SharedWeightVisitFold` instead of autograd's sum."""

    @staticmethod
    def forward(ctx, weight, fold, fsdp_param):
        ctx.fold, ctx.fsdp_param = fold, fsdp_param
        return weight.view_as(weight)

    @staticmethod
    def backward(ctx, grad):
        ctx.fold._receive(ctx.fsdp_param, grad)
        return None, None, None


class SharedWeightVisitFold:
    """INK-21: per-visit gradients of looped weights, folded in FP32 in a declared visit order.

    FSDP2 reduce-scatters a module that runs several times per forward only
    once per backward; by then autograd has already summed the visits' gradients
    into the unsharded gradient, in the parameter dtype (BF16) and in arrival
    order. Here, while the core-layer FSDP module runs with gradients enabled,
    each of its unsharded parameters is replaced by a per-visit identity
    (:class:`_VisitAlias`); the alias backward keeps that visit's gradient
    apart. FSDP2 registers one post-backward per forward call and the last one
    (the first visit's) runs after every visit's gradient of that module; just
    before it, the gradients each parameter received are folded in FP32 and
    handed to FSDP2 as ``unsharded_accumulated_grad`` (reduce dtype), so its one
    reduce-scatter per micro-batch reduces the FP32 fold. Parameters may have
    fewer visits than the module (Inkling's message controllers run in passes 1
    and 2 only); each folds the visits it got. Order: ``backward`` (default;
    arrival order, last visit first, one FP32 running sum) or ``forward``
    (first visit first, via
    :func:`rl_engine.models.inkling2.shared_weight_grad.accumulate_shared_weight_gradients`;
    keeps the later visits' gradients until the fold). Micro-batches then
    accumulate in FSDP2's sharded gradient in arrival order.
    """

    def __init__(self, *, visits: int, order: str = "backward") -> None:
        if visits < 1:
            raise ValueError("visits must be positive")
        if order not in ("forward", "backward"):
            raise ValueError("order must be forward or backward")
        self.visits = visits
        self.order = order
        self._parts: dict[int, list[torch.Tensor]] = {}
        self._arrived: dict[int, int] = {}
        self._callback_queued = False
        self.params = 0
        self.folds = 0
        self.visit_histogram: Counter[int] = Counter()
        self.unflushed = 0
        self.inplace_wgrad_disabled = 0
        self.held_bytes = 0
        self.peak_held_bytes = 0

    def attach(self, module: torch.nn.Module) -> int:
        """Alias the parameters this FSDP module manages during its grad-enabled forwards."""
        state = module._get_fsdp_state()  # type: ignore[operator]
        groups = list(state._fsdp_param_groups)
        fsdp_params = [fp for g in groups for fp in g.fsdp_params if fp.sharded_param.requires_grad]
        calls = {"forward": 0}
        # TorchTitan Linear can add each visit's WGRAD into the leaf ``.grad`` in
        # place (GEMM epilogue, ``inplace_wgrad_accum``); that is the visit sum this
        # fold replaces, and it requires the leaf weight, so it is switched off on
        # the folded modules (the attribute is read on every forward).
        for sub in module.modules():
            if getattr(sub, "inplace_wgrad_accum", False) is True:
                setattr(sub, "inplace_wgrad_accum", False)
                self.inplace_wgrad_disabled += 1

        def in_backward() -> bool:
            return torch._C._current_graph_task_id() != -1

        def pre(_module, args, kwargs):
            if not torch.is_grad_enabled():
                return
            # FSDP2 registers a post-backward per forward call only for calls with
            # grad-requiring tensor inputs; a module without any (Inkling's
            # ResidualQuery returns its own parameter) is reduced once, from FSDP2's
            # final callback. Activation-checkpoint recompute is not a new visit.
            leaves = tree_leaves((args, kwargs))
            if not in_backward() and any(
                isinstance(t, torch.Tensor) and t.requires_grad for t in leaves
            ):
                calls["forward"] += 1
            for fp in fsdp_params:
                alias = _VisitAlias.apply(fp.unsharded_param, self, fp)
                _set_param(fp, alias)

        def post(_module, _args, _output):
            if not torch.is_grad_enabled():
                return
            for fp in fsdp_params:
                _set_param(fp, fp.unsharded_param)

        # after FSDP2's pre-forward (unshard), before its post-forward (reshard)
        module.register_forward_pre_hook(pre, with_kwargs=True)
        module.register_forward_hook(post, prepend=True)

        # FSDP2 runs one post-backward per forward call and param group (a
        # TorchTitan EP block has two groups); fold a group's parameters just
        # before its last one.
        pending = {"groups": 0}

        def wrap(group):
            native = group.post_backward
            members = [fp for fp in group.fsdp_params if fp.sharded_param.requires_grad]
            seen = {"n": 0}

            def post_backward(*args, **kwargs):
                seen["n"] += 1
                if seen["n"] >= calls["forward"]:
                    for fp in members:
                        if id(fp) in self._parts:
                            self._fold(fp)
                    seen["n"] = 0
                    pending["groups"] += 1
                    if pending["groups"] == len(groups):
                        calls["forward"] = pending["groups"] = 0
                return native(*args, **kwargs)

            group.post_backward = post_backward

        for group in groups:
            wrap(group)
        self.params += len(fsdp_params)
        return len(fsdp_params)

    @staticmethod
    def _nbytes(t: torch.Tensor) -> int:
        local = getattr(t, "_local_tensor", t)
        return local.numel() * local.element_size()

    def _receive(self, fsdp_param, grad: torch.Tensor) -> None:
        # ``grad`` is whatever autograd would have accumulated into the unsharded
        # parameter: a plain tensor, or a DTensor (TorchTitan SPMD parameters,
        # possibly Partial on the DP dims). Only elementwise ops are applied, so
        # DTensors fold locally and keep their placements.
        key = id(fsdp_param)
        parts = self._parts.setdefault(key, [])
        if self.order == "backward":
            if parts:
                parts[0].add_(grad)  # FP32 += BF16: exact promotion, one FP32 rounding
            else:
                parts.append(grad.float())
                self.held_bytes += self._nbytes(parts[0])
        else:
            parts.append(grad)
            self.held_bytes += self._nbytes(grad)
        self.peak_held_bytes = max(self.peak_held_bytes, self.held_bytes)
        self._arrived[key] = self._arrived.get(key, 0) + 1
        self._queue_check()

    def _fold(self, fsdp_param) -> None:
        from rl_engine.models.inkling2.shared_weight_grad import accumulate_shared_weight_gradients

        key = id(fsdp_param)
        parts = self._parts.pop(key)
        arrived = self._arrived.pop(key)
        if self.order == "forward":
            # gradients arrive in backward order: arrival i is the param's visit n - 1 - i
            # (FP32 inputs: the contract op returns the dtype of its first input)
            by_visit = {arrived - 1 - i: part.float() for i, part in enumerate(parts)}
            total = accumulate_shared_weight_gradients(by_visit, visit_order=range(arrived))
            self.held_bytes -= sum(self._nbytes(p) for p in parts)
        else:
            total = parts[0]
            self.held_bytes -= self._nbytes(total)
        reduce_dtype = fsdp_param.reduce_dtype or fsdp_param.param_dtype or total.dtype
        total = total.to(reduce_dtype)
        if fsdp_param.unsharded_accumulated_grad is None:
            fsdp_param.unsharded_accumulated_grad = total
        else:
            fsdp_param.unsharded_accumulated_grad += total
        self.folds += 1
        self.visit_histogram[arrived] += 1

    def _queue_check(self) -> None:
        if self._callback_queued:
            return
        self._callback_queued = True
        torch.autograd.Variable._execution_engine.queue_callback(self._end_of_backward)

    def _end_of_backward(self) -> None:
        self._callback_queued = False
        if self._parts:
            # Gradients arrived after FSDP2's last post-backward of their module:
            # they were not reduced. Fail closed.
            self.unflushed += len(self._parts)
            self._parts.clear()
            self._arrived.clear()
            self.held_bytes = 0
            raise RuntimeError(
                f"shared-weight visit fold: {self.unflushed} parameters missed the reduce"
            )

    def summary(self) -> dict[str, Any]:
        return {
            "params": self.params,
            "visits": self.visits,
            "order": self.order,
            "folds": self.folds,
            "visit_histogram": {str(k): v for k, v in sorted(self.visit_histogram.items())},
            "unflushed": self.unflushed,
            "inplace_wgrad_disabled": self.inplace_wgrad_disabled,
            "peak_held_bytes": self.peak_held_bytes,
        }


def _set_param(fsdp_param, value: torch.Tensor) -> None:
    info = fsdp_param._module_info
    info.module._parameters[info.param_name] = value
    for shared, name in zip(info.shared_modules, info.shared_param_names):
        shared._parameters[name] = value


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
    visit_order: str = "backward",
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
