# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Vidu S3 training replay provider (RFC #1015 row 41, ``training_replay_provider``).

The training-side forward for windowed replay, bound to the strict profile and the LoRA adapter
contract. It owns **no loss**: it returns the window velocities (with autograd history) together
with what a trainer needs to build any loss on them (chunk, step, ``t``, ``next_t``), and it
runs ``backward`` on a scalar the caller supplies. DMD, perceptual and reward terms stay outside.

* **Strict only.** The provider refuses a performance profile, an attention backend, GEMM, MoE or
  collective outside the ``strict_bf16`` allow-list (:mod:`rl_engine.models.vidu_s3.profile`) and
  a quantized or mislabelled checkpoint, before any forward runs.
* **Detached prefix.** A window ``[a, b]`` rebuilds the KV of chunks ``< a`` from the trace's
  committed latents under ``no_grad`` and commits every chunk with a detached KV
  (:func:`rl_engine.models.vidu_s3.streaming.replay`), so gradients reach the adapter only
  through the window's own forwards. The output counts the adapter calls made with and without
  autograd (``grad_calls`` / ``nograd_calls``): the first depends on the window length only, never
  on how long the prefix is.
* **One arithmetic for both sides.** Rollout and replay both run the same eager blocks; when an
  adapter is bound, every dense target runs the contract arithmetic
  ``y = bf16(x W^T + s ((x A^T) B^T))`` (:func:`rl_engine.models.vidu_s3.lora.lora_linear`), the
  base weights stay frozen, and the adapter ``A`` / ``B`` tensors are the only trainable leaves.
* **Fail closed.** The adapter is validated against the checkpoint key set; every target must be
  hit by a forward (a target no call site reaches is an error, not a silent skip); a LoRA target
  called with a bias, a different dtype or a requires-grad base weight raises; per-expert targets
  are refused here (row 20's grouped GEMM carries them).
* **One adapter version per stream.** The KV cache and the condition caches hold tensors computed
  under the adapter that was live when their chunk ran, and the sink chunks are never evicted, so a
  sync in the middle of a stream would mix two versions until the stream ends. :meth:`rollout`
  checks the live version around every chunk and raises. To go on after an update, start a new
  stream, or rebuild the KV under the new adapter from the committed latents, which is what
  :meth:`forward` does from any chunk.

Binding works through ``torch.nn.functional.linear``: the golden blocks call it at every dense
site, so a context manager that maps the identity of each frozen target weight to its adapter
pair covers them without touching the block code. The context is process-wide and not
thread-safe; the provider holds it only around a rollout or replay call. A kernel set that brings
its own ``linear`` / ``gelu_mlp`` / ``swiglu_mlp`` never reaches ``F.linear``, so those hooks are
wrapped instead: an adapted target goes to the same unmerged arithmetic, an MLP hook receives the
pairs as ``lora1`` / ``lora2``.

Nothing here reads or stores weights.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, get_args

import torch
import torch.nn.functional as F
from torch import Tensor

from rl_engine.models.vidu_s3 import profile as P
from rl_engine.models.vidu_s3 import streaming as S
from rl_engine.models.vidu_s3.lora import (
    Adapter,
    AdapterError,
    Gemm,
    lora_linear,
    lora_targets,
    validate_adapter,
)
from rl_engine.reference.vidu_s3.block import GOLDEN, Kernels

LinearFn = Callable[[Tensor, Tensor, Tensor, Tensor, float], Tensor]


class ProviderError(ValueError):
    """The provider was asked for something outside the strict replay contract."""


@dataclass(frozen=True)
class StepRecord:
    """One window evaluation: what a trainer needs to attach a loss to ``velocity``."""

    chunk: int
    step: int
    t: float
    next_t: float
    velocity: Tensor  # keeps its autograd history back to the adapter


@dataclass
class WindowOutput:
    window: tuple[int, int]
    records: list[StepRecord]
    ledger: Any  # streaming ledger of the replay (kept only with keep=True)
    adapter_version: int | None
    trace_version: int | None  # adapter version the rollout trace was generated under
    grad_calls: int  # adapter calls with autograd on (the window's forwards)
    nograd_calls: int  # adapter calls with autograd off (prefix rebuild)
    targets_hit: dict[str, int] = field(default_factory=dict)
    condition_stats: dict[str, int] = field(default_factory=dict)
    trace: list[S.ChunkTrace] = field(default_factory=list)  # window chunks as replayed

    @property
    def on_policy(self) -> bool:
        """The replay runs the adapter version that produced the trace (parity is expected)."""
        return self.adapter_version == self.trace_version

    def velocities(self) -> list[Tensor]:
        return [r.velocity for r in self.records]


class _Binding:
    """``F.linear`` replacement that routes frozen target weights through the adapter."""

    def __init__(self, routes: dict[int, tuple[str, Tensor, Tensor]], scale: float, fn: LinearFn):
        self.routes, self.scale, self.fn = routes, scale, fn
        self.hits: dict[str, int] = {}
        self.grad_calls = self.nograd_calls = 0
        self._orig = F.linear

    def __call__(self, x: Tensor, weight: Tensor, bias: Tensor | None = None) -> Tensor:
        return self._linear(self._orig, x, weight, bias)

    def _linear(self, base: Callable[..., Tensor], x: Tensor, weight: Tensor, bias: Any) -> Tensor:
        route = self._route(x, weight)
        if route is None:
            return base(x, weight, bias)
        key, a, b = route
        if bias is not None:
            raise ProviderError(f"{key}: a LoRA target is called with a bias")
        return self.fn(x, weight, a, b, self.scale)

    def _route(self, x: Tensor, weight: Tensor) -> tuple[str, Tensor, Tensor] | None:
        """The adapter pair of ``weight``, counted as one adapter call."""
        route = self.routes.get(id(weight))
        if route is None:
            return None
        key = route[0]
        if x.dtype != weight.dtype:
            raise ProviderError(f"{key}: input dtype {x.dtype} != weight dtype {weight.dtype}")
        self.hits[key] = self.hits.get(key, 0) + 1
        if torch.is_grad_enabled():
            self.grad_calls += 1
        else:
            self.nograd_calls += 1
        return route

    def bind(self, kernels: Kernels) -> Kernels:
        """``kernels`` with the adapter inside the dense hooks it brings (others unchanged)."""

        def mlp(hook: Callable[..., Tensor]) -> Callable[..., Tensor]:
            def call(x: Tensor, fc1: Tensor, fc2: Tensor) -> Tensor:
                from rl_engine.backends.cuda.vidu_s3.dense_mlp import LoRA

                pairs = {}
                for name, weight in (("lora1", fc1), ("lora2", fc2)):
                    route = self._route(x, weight)
                    if route is not None:
                        pairs[name] = LoRA(route[1], route[2], self.scale)
                return hook(x, fc1, fc2, **pairs)

            return call

        def linear(hook: Callable[..., Tensor]) -> Callable[..., Tensor]:
            return lambda x, weight, bias=None: self._linear(hook, x, weight, bias)

        return replace(
            kernels,
            linear=None if kernels.linear is None else linear(kernels.linear),
            gelu_mlp=None if kernels.gelu_mlp is None else mlp(kernels.gelu_mlp),
            swiglu_mlp=None if kernels.swiglu_mlp is None else mlp(kernels.swiglu_mlp),
        )


@contextlib.contextmanager
def _patched_linear(binding: _Binding) -> Iterator[None]:
    prev = F.linear
    F.linear = binding  # type: ignore[assignment]
    try:
        yield
    finally:
        F.linear = prev  # type: ignore[assignment]


def _default_linear(gemm: str) -> LinearFn:
    def fn(x: Tensor, w: Tensor, a: Tensor, b: Tensor, scale: float) -> Tensor:
        return lora_linear(x, w, a, b, scale, gemm)  # type: ignore[arg-type]

    return fn


def _trace_version(trace: Sequence[S.ChunkTrace], given: int | None) -> int | None:
    versions = {chunk.adapter_version for chunk in trace}
    if len(versions) > 1:
        raise ProviderError(f"the trace mixes adapter versions {sorted(versions, key=str)}")
    bound = versions.pop() if versions else None
    if bound is not None and given is not None and given != bound:
        raise ProviderError(f"trace_version {given}, but the trace is from version {bound}")
    return given if bound is None else bound


class ReplayProvider:
    """Rollout plus windowed training replay of one fixture under the strict profile.

    ``adapter=None`` replays the base weights (``fx`` is then made trainable the old way, for
    the row 14 parity gates); with an adapter the base is frozen and ``parameters()`` returns the
    adapter's ``A`` / ``B`` tensors.
    """

    def __init__(
        self,
        fx: S.AvatarFixture,
        inputs: Any,
        *,
        component: str,
        profile: str | None = None,
        adapter: Adapter | None = None,
        kernels: Kernels = GOLDEN,
        attention: Sequence[str] = ("eager",),
        gemm: str = "tc",
        linear_fn: LinearFn | None = None,
        version_source: Callable[[], int] | None = None,
    ):
        """``version_source`` reports the version the adapter tensors hold now, for tensors that
        someone else overwrites (rollout buffers); the default is ``adapter.version``."""
        sel = P.select_profile(component, profile)
        if not sel.profile.strict:
            raise ProviderError(f"{sel.profile.name}: replay training requires {P.STRICT}")
        P.require(sel.profile, attention=attention)  # checkpoint/gemm/moe/collectives default bf16
        if linear_fn is None and gemm not in get_args(Gemm):
            raise ProviderError(f"gemm must be one of {get_args(Gemm)}, got {gemm!r}")
        if fx.cfg.variant != component:
            raise ProviderError(f"fixture is {fx.cfg.variant!r}, component is {component!r}")
        self.fx, self.inputs, self.kernels = fx, inputs, kernels
        self.component, self.profile = component, sel.profile
        self.adapter = adapter
        self._fn = linear_fn or _default_linear(gemm)
        self._by_key: dict[str, Tensor] = {}
        self._trace_version: int | None = None
        self._version_source = version_source
        self.chunk_versions: list[int | None] = []  # of the last rollout, see _stamp
        if adapter is not None:
            self._check_adapter(adapter)
        else:
            self.fx = fx.trainable()

    # ------------------------------------------------------------------------ adapter
    def _check_adapter(self, adapter: Adapter) -> None:
        try:
            validate_adapter(self.fx.cfg, adapter)
        except AdapterError as e:
            raise ProviderError(f"adapter rejected: {e}") from e
        want = lora_targets(self.fx.cfg, adapter.layers, adapter.spec.kinds)
        if any(t.experts for t in want.values()):
            raise ProviderError("per-expert LoRA is carried by the grouped GEMM (row 20), not here")
        by_key: dict[str, Tensor] = {}
        for pos, layer in enumerate(self.fx.layer_ids):
            for name, w in self.fx.blocks[pos].items():
                by_key[f"vidu_blocks.{layer}.{name}"] = w
        missing = sorted(set(adapter.tensors) - set(by_key))
        if missing:
            raise ProviderError(f"fixture has no weight for adapter targets {missing[:3]}")
        for key in adapter.tensors:
            if by_key[key].requires_grad:
                raise ProviderError(f"{key}: the base weight must be frozen under an adapter")
            if any(t.device != by_key[key].device for t in adapter.tensors[key]):
                raise ProviderError(f"{key}: the adapter is not on the device of its base weight")
        self._by_key = by_key

    @property
    def trace_version(self) -> int | None:
        """Adapter version of the last :meth:`rollout` (``None`` before one ran, or if mixed)."""
        return self._trace_version

    @property
    def adapter_version(self) -> int | None:
        """The version the adapter tensors hold right now."""
        if self.adapter is None:
            return None
        return self.adapter.version if self._version_source is None else self._version_source()

    def _stamp(self, where: str, allow_mixed: bool) -> None:
        """Note the live version; refuse one that differs from the start of the stream."""
        now = self.adapter_version
        self.chunk_versions.append(now)
        if now != self.chunk_versions[0] and not allow_mixed:
            raise ProviderError(
                f"adapter version changed from {self.chunk_versions[0]} to {now} {where}: the "
                "cached KV belongs to the old version; start a new stream, or rebuild the KV from "
                "the committed latents"
            )

    def parameters(self) -> list[Tensor]:
        """Trainable leaves: the adapter's tensors, or the base weights without an adapter."""
        if self.adapter is not None:
            return self.adapter.parameters()
        return [t for w in self.fx.blocks for t in w.values() if t.requires_grad]

    def _binding(self) -> _Binding | None:
        if self.adapter is None:
            return None
        routes = {id(self._by_key[k]): (k, a, b) for k, (a, b) in self.adapter.tensors.items()}
        return _Binding(routes, self.adapter.spec.scale, self._fn)

    @contextlib.contextmanager
    def _bound(self) -> Iterator[tuple[_Binding | None, Kernels]]:
        binding = self._binding()
        if binding is None:
            yield None, self.kernels
            return
        with _patched_linear(binding):
            yield binding, binding.bind(self.kernels)

    def _require_all_hit(self, binding: _Binding | None) -> dict[str, int]:
        if binding is None:
            return {}
        unhit = sorted(set(self.adapter.tensors) - set(binding.hits))  # type: ignore[union-attr]
        if unhit:
            raise ProviderError(
                f"{len(unhit)} adapter target(s) never ran, e.g. {unhit[:3]}: "
                "a call site bypasses the binding"
            )
        return dict(binding.hits)

    # ------------------------------------------------------------------------ rollout / replay
    def rollout(
        self,
        *,
        label: str = "rollout",
        keep: bool = False,
        ledger: S.Ledger | None = None,
        before_chunk: Callable[[int], None] | None = None,
        allow_mixed: bool = False,
    ) -> S.RolloutResult:
        """No-grad generation under the current adapter version; ``trace`` feeds :meth:`forward`.

        An adapter version that changes during the stream raises. ``allow_mixed`` lets it pass for
        a test of the parity check; such a trace has no version, so no replay of it is on-policy.
        """
        self._trace_version = None
        self.chunk_versions = []
        self._stamp("at the start of the stream", allow_mixed)

        def on_chunk(chunk: int) -> None:
            if before_chunk is not None:
                before_chunk(chunk)
            self._stamp(f"before chunk {chunk}", allow_mixed)

        with self._bound() as (binding, kernels):
            result = S.rollout(
                self.fx,
                self.inputs,
                kernels=kernels,
                label=label,
                keep=keep,
                ledger=ledger,
                before_chunk=on_chunk,
            )
        self._stamp("during the last chunk", allow_mixed)
        self._require_all_hit(binding)
        if len(set(self.chunk_versions)) == 1:
            self._trace_version = self.chunk_versions[0]
        for done in result.trace:  # the version travels with the trace, not with the provider
            done.adapter_version = self._trace_version
        return result

    def forward(
        self,
        trace: Sequence[S.ChunkTrace],
        window: tuple[int, int],
        *,
        label: str = "replay",
        keep: bool = False,
        grad: bool = True,
        trace_version: int | None = None,
        ledger: S.Ledger | None = None,
    ) -> WindowOutput:
        """Replay body chunks ``[a, b]`` with a detached prefix; velocities carry autograd.

        The trace carries the adapter version that generated it. ``trace_version`` names it for a
        trace without one and must agree with it otherwise.
        """
        trace_version = _trace_version(trace, trace_version)
        with self._bound() as (binding, kernels):
            rp = S.replay(
                self.fx,
                self.inputs,
                trace,
                window,
                kernels=kernels,
                label=label,
                keep=keep,
                grad=grad,
                ledger=ledger,
            )
        hits = self._require_all_hit(binding)
        for done in rp.trace:  # so a replayed chunk can take its place in the rollout's trace
            done.adapter_version = self.adapter_version
        grad_calls = binding.grad_calls if binding else 0
        nograd_calls = binding.nograd_calls if binding else 0
        a, b = window
        ts = self.fx.cfg.numerics.timesteps
        order = [(c, s) for c in range(a, b + 1) for s in range(len(ts) - 1, 0, -1)]
        if len(order) != len(rp.velocities):
            raise ProviderError(
                f"{len(rp.velocities)} velocities for {len(order)} window evaluations"
            )
        records = [
            StepRecord(c, s, float(ts[s]), float(ts[s - 1]), v)
            for (c, s), v in zip(order, rp.velocities)
        ]
        return WindowOutput(
            (a, b),
            records,
            rp.ledger,
            self.adapter_version,
            trace_version,
            grad_calls,
            nograd_calls,
            hits,
            getattr(rp, "condition_stats", {}),
            rp.trace,
        )

    def backward(self, loss: Tensor) -> dict[str, Tensor | None]:
        """Backpropagate a caller-supplied scalar; returns the gradient of every trainable leaf."""
        if loss.ndim != 0 or not loss.requires_grad:
            raise ProviderError("loss must be a scalar tensor with autograd history")
        if not torch.isfinite(loss.detach()):
            raise ProviderError("loss is not finite")
        loss.backward()
        params = self.parameters()
        names = (
            [f"{k}.{n}" for k in self.adapter.tensors for n in ("A", "B")]
            if self.adapter is not None
            else [str(i) for i in range(len(params))]
        )
        return dict(zip(names, (p.grad for p in params)))


def unreached(grads: dict[str, Tensor | None]) -> list[str]:
    """Adapter tensors the loss does not reach (no gradient at all).

    A target that ran but has no path to the loss is not an error: the last block's audio
    outputs never feed the video velocity, and on Pro the caption stream is a condition cached
    before the window. Callers should know the set, so it is listed instead of zero-filled.
    """
    return sorted(k for k, g in grads.items() if g is None)
