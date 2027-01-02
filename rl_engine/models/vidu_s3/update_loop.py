# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Vidu S3 effective LoRA update and adapter sync loop (RFC #1015 row 44).

One training iteration on a single fixture, with the two sides a real run has:

* the **trainer** replays a window with the strict provider (row 41), backpropagates a loss the
  caller owns, and updates the adapter with an fp32 master copy (an update smaller than one
  BF16 step is kept, not rounded away; the adapter itself stays in its contract dtype);
* the **rollout engine** reads fixed buffers (:class:`rl_engine.models.vidu_s3.lora.RolloutAdapter`)
  that :meth:`UpdateLoop.step` overwrites in place after every update, so storage and pointers
  never change (a captured CUDA graph keeps replaying, row 39).

Every step verifies, and refuses to continue otherwise:

1. the engine buffers hold the trainer's adapter version (a stale engine is an error);
2. before the update, the replay equals the rollout bitwise on the window (on-policy parity);
3. no sync lands inside a stream: the engine reads the version of the buffers around every chunk
   and refuses a stream whose cached KV would mix two adapter versions;
4. the update is *effective*: some adapter element changed, and :meth:`verify_parity` after the
   sync shows the post-sync replay equal to a fresh rollout from the synced buffers.

The loop owns no loss and no optimizer policy beyond the master-copy rule: the caller passes
``loss_fn(WindowOutput) -> scalar`` and the optimizer factory. It reads and stores no weights.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from rl_engine.models.vidu_s3 import streaming as S
from rl_engine.models.vidu_s3.lora import Adapter, RolloutAdapter, SyncRecord
from rl_engine.models.vidu_s3.replay_provider import (
    LinearFn,
    ProviderError,
    ReplayProvider,
    WindowOutput,
)
from rl_engine.reference.vidu_s3.block import GOLDEN, Kernels

LossFn = Callable[[WindowOutput], Tensor]


class UpdateError(ProviderError):
    """The update loop would run off-policy, ineffective or out of sync."""


@dataclass(frozen=True)
class StepReport:
    version: int  # adapter version after the update
    loss: float
    parity_before: bool  # replay == rollout on the window before the update
    elements_changed: int  # adapter elements whose value changed
    elements_total: int
    sync: SyncRecord
    digest_changed: bool  # the rollout buffers' digest differs from before the update

    @property
    def effective(self) -> bool:
        return self.elements_changed > 0 and self.digest_changed


class UpdateLoop:
    """Trainer replay, optimizer step and rollout-buffer sync for one adapter."""

    def __init__(
        self,
        fx: S.AvatarFixture,
        inputs: Any,
        *,
        component: str,
        adapter: Adapter,
        optimizer: Callable[[Sequence[Tensor]], torch.optim.Optimizer],
        window: tuple[int, int],
        gemm: str = "tc",
        linear_fn: LinearFn | None = None,
        engine_kernels: Kernels = GOLDEN,
        trainer_kernels: Kernels = GOLDEN,
        attention: Sequence[str] = ("eager",),
    ):
        """``engine_kernels`` run the rollout and ``trainer_kernels`` the replay (a strict replay
        detaches the frozen KV segments inside attention, the rollout has nothing to detach);
        ``attention`` names their backend for the profile check."""
        self.window = window
        self.adapter = adapter
        self.rollout_adapter = RolloutAdapter(adapter)
        self.rollout_adapter.sync(adapter)
        self.trainer = ReplayProvider(
            fx,
            inputs,
            component=component,
            adapter=adapter,
            kernels=trainer_kernels,
            attention=attention,
            gemm=gemm,
            linear_fn=linear_fn,
        )
        self._engine_adapter = Adapter(
            adapter.spec, dict(self.rollout_adapter.buffers), adapter.version, adapter.layers
        )
        self.engine = ReplayProvider(
            fx,
            inputs,
            component=component,
            adapter=self._engine_adapter,
            kernels=engine_kernels,
            attention=attention,
            gemm=gemm,
            linear_fn=linear_fn,
            version_source=lambda: self.rollout_adapter.version,
        )
        params = adapter.parameters()
        self._masters = [p.detach().float().clone() for p in params]
        for m in self._masters:
            m.requires_grad_(False)
        self._opt = optimizer(self._masters)
        self._ro: S.RolloutResult | None = None

    # ------------------------------------------------------------------------ helpers
    def _check_synced(self) -> None:
        if self.rollout_adapter.version != self.adapter.version:
            raise UpdateError(
                f"rollout buffers hold version {self.rollout_adapter.version}, "
                f"trainer is at {self.adapter.version}"
            )
        self._engine_adapter.version = self.rollout_adapter.version

    def rollout(self, *, ledger: S.Ledger | None = None) -> S.RolloutResult:
        """Generate under the synced buffers (cached until the next update).

        ``ledger`` is used when this call generates; a cached rollout keeps the one it has.
        """
        self._check_synced()
        if self._ro is None:
            self._ro = self.engine.rollout(ledger=ledger)
        return self._ro

    def verify_parity(self) -> bool:
        """Replay on the trainer side equals a rollout from the synced buffers, bitwise."""
        ro = self.rollout()
        with torch.no_grad():
            out = self.trainer.forward(
                ro.trace, self.window, grad=False, trace_version=self.engine.trace_version
            )
        return bool(S.parity_report(ro.ledger, out.ledger, self.window)["pass"] and out.on_policy)

    # ------------------------------------------------------------------------ one update
    def step(self, loss_fn: LossFn) -> StepReport:
        ro = self.rollout()
        out = self.trainer.forward(ro.trace, self.window, trace_version=self.engine.trace_version)
        if not out.on_policy:
            raise UpdateError("replay is off-policy: the trace is not from the trainer's version")
        parity = bool(S.parity_report(ro.ledger, out.ledger, self.window)["pass"])
        if not parity:
            raise UpdateError("replay differs from the rollout before the update (parity broken)")
        loss = loss_fn(out)
        self.trainer.backward(loss)
        params = self.adapter.parameters()
        bad = sum(p.grad is not None and not bool(torch.isfinite(p.grad).all()) for p in params)
        if bad:  # a finite loss can still have a NaN or infinite gradient, e.g. sqrt at 0
            for p in params:
                p.grad = None
            raise UpdateError(f"{bad} adapter gradient(s) are not finite; nothing was updated")
        before = [p.detach().clone() for p in params]
        digest_before = self.rollout_adapter.digest()
        for p, m in zip(params, self._masters):
            if p.grad is None:  # target the loss does not reach: nothing to update
                continue
            m.grad = p.grad.detach().float()
        self._opt.step()
        self._opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            for p, m in zip(params, self._masters):
                p.copy_(m)
                p.grad = None
        changed = sum(int((p != b).sum()) for p, b in zip(params, before))
        total = sum(p.numel() for p in params)
        self.adapter.version += 1
        sync = self.rollout_adapter.sync(self.adapter)
        self._ro = None
        self._check_synced()
        return StepReport(
            self.adapter.version,
            float(loss.detach()),
            parity,
            changed,
            total,
            sync,
            sync.digest != digest_before,
        )
