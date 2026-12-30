# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 44 gate: effective LoRA updates, adapter sync, post-sync parity, N-step runs.

Tiny Avatar-Mini and Avatar-Pro fixtures (random weights, no checkpoint), the real contract
arithmetic (row 29 ``lora_linear``), a stand-in loss (a fixed random projection of the window
velocities; the loss is not part of the provider) and Adam on fp32 master copies. For ``N`` steps
(``ROW44_STEPS``, default 10; ``--quick`` runs 4) it checks:

* before every update the replay equals the rollout bitwise on the window;
* after every sync the replay equals a fresh rollout from the synced buffers, bitwise;
* every sync overwrites the rollout buffers in place (pointers never change);
* at least three updates are effective (adapter elements changed, buffer digest changed, replay
  output changed);
* the loss decreases and stays finite;
* a second run from the same initial adapter reproduces the losses and the final adapter bitwise;
* an engine that was not synced after an update is refused.

Usage: ``python benchmarks/vidu_s3/row44_update_sync_gate.py --out report.json [--quick]``
"""

from __future__ import annotations

import math
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import torch  # noqa: E402

from benchmarks.vidu_s3._gate import Gate, parse_args  # noqa: E402
from rl_engine.models.vidu_s3 import streaming as S  # noqa: E402
from rl_engine.models.vidu_s3.lora import LoRASpec, init_adapter  # noqa: E402
from rl_engine.models.vidu_s3.update_loop import UpdateError, UpdateLoop  # noqa: E402

DENSE = ("qkv", "proj", "mlp_fc1", "mlp_fc2")


def make(variant: str, chunks: int) -> UpdateLoop:
    cfg = S.tiny_config(variant, 2)
    fx = S.random_fixture(cfg, seed=1, device="cuda")
    inputs = S.random_inputs(cfg, chunks=chunks, seed=2, device="cuda")
    ad = init_adapter(cfg, range(2), LoRASpec(8, 16.0, kinds=DENSE), seed=3, device="cuda")  # B = 0
    return UpdateLoop(
        fx,
        inputs,
        component=variant,
        adapter=ad,
        optimizer=lambda ps: torch.optim.Adam(ps, lr=0.02),
        window=(2, chunks),
        gemm="tc",
    )


def loss_fn(out) -> torch.Tensor:
    return S.probe_loss(out.velocities())


def window_velocity(loop: UpdateLoop) -> torch.Tensor:
    ro = loop.rollout()
    out = loop.trainer.forward(
        ro.trace, loop.window, grad=False, trace_version=loop.engine.trace_version
    )
    return torch.cat([r.velocity.detach().float().flatten() for r in out.records])


def run(loop: UpdateLoop, steps: int):
    """Reports, post-sync parity and the window velocity before step 0 and after every step."""
    reps, post, vel = [], [], [window_velocity(loop)]
    ptrs = loop.rollout_adapter.pointers()
    stable = True
    for _ in range(steps):
        reps.append(loop.step(loss_fn))
        stable &= loop.rollout_adapter.pointers() == ptrs and reps[-1].sync.pointers_unchanged
        post.append(loop.verify_parity())
        vel.append(window_velocity(loop))
    return reps, post, vel, stable


def main() -> int:
    a = parse_args(__doc__ or "")
    g = Gate("vidu_s3.row44_update_sync (RFC #1015 row 44)")
    steps = 4 if a.quick else int(os.environ.get("ROW44_STEPS", "10"))
    chunks = 3
    for variant in ("avatar-mini", "avatar-pro"):
        tag = f"{variant}.n{steps}"
        t0 = time.time()
        with S.deterministic_algorithms():
            loop = make(variant, chunks)
            reps, post, vel, stable = run(loop, steps)
            final = loop.rollout_adapter.digest()
            effective = sum(
                r.effective and not torch.equal(before, after)
                for r, before, after in zip(reps, vel[:-1], vel[1:], strict=True)
            )
            losses = [r.loss for r in reps]
            g.flag(f"{tag}.parity_before_every_update", all(r.parity_before for r in reps))
            g.flag(f"{tag}.parity_after_every_sync", all(post))
            g.flag(f"{tag}.sync_in_place_pointers_stable", stable)
            g.flag(f"{tag}.at_least_three_effective_updates", effective >= 3, effective=effective)
            g.flag(
                f"{tag}.loss_finite_and_decreasing",
                all(math.isfinite(x) for x in losses) and losses[-1] < losses[0],
                first=losses[0],
                last=losses[-1],
            )
            g.flag(f"{tag}.versions_count_updates", reps[-1].version == steps)
            again = make(variant, chunks)
            reps2, _, _, _ = run(again, steps)
            g.flag(
                f"{tag}.repeat_run_bitwise",
                [r.loss for r in reps2] == losses and again.rollout_adapter.digest() == final,
            )
            stale = make(variant, chunks)
            stale.adapter.version += 1
            try:
                stale.step(loss_fn)
                refused = False
            except UpdateError:
                refused = True
            g.flag(f"{tag}.unsynced_engine_refused", refused)
        g.digests[f"{tag}.final_adapter"] = final
        g.note(f"{tag}: loss {losses[0]:.4f} -> {losses[-1]:.4f}; {time.time() - t0:.1f} s total")
    return g.finish(a.out)


if __name__ == "__main__":
    sys.exit(main())
