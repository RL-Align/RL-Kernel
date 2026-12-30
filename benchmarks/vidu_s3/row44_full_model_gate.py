# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 44 on a whole released backbone: LoRA updates, sync, parity, 10 / 100 steps.

``row44_update_sync_gate.py`` checks the update loop on tiny random fixtures. This gate runs the
same :class:`~rl_engine.models.vidu_s3.update_loop.UpdateLoop` on **all** blocks of a released BF16
backbone (``--variant avatar-mini | editing-mini | avatar-pro | editing-pro``), with an adapter on
every dense LoRA target (QKV, output projections, dense MLPs) and the strict attention (FA4,
Self-Replay in the trainer); ``--arm full`` puts every other operator on its strict kernel too
(``strict_kernels``, the adapter on the same TMA GEMM as the base weight). The session is the row
53 / 54 one: ten chunks, eviction, and for Avatar a prompt and a reference change. For ``--steps``
updates it checks:

* before every update the grad replay of the window equals the rollout bitwise;
* after every sync a replay under the trainer's adapter equals a fresh rollout from the synced
  buffers bitwise, and the buffers were overwritten in place;
* every update is effective: adapter elements, the buffer digest and the rolled-out window
  velocities all change;
* a replay under the updated adapter does **not** match the rollout of the previous version, so
  the parity check does see a missed sync;
* the loss is finite and falls: the mean of the last (up to) five steps is below the mean of the
  first five. Single steps are noisy, because a change of one BF16 step in the adapter already
  moves a few-step trajectory (at a learning rate of 2e-6 the loss still jumps by about 20%);
* the base weights keep their bytes and get no gradient;
* with ``--reference`` (a report of an earlier process), the common steps have the same losses and
  the same adapter bytes.

The loss is a stand-in with a reachable optimum: the mean squared error between the window
velocities and those of a hidden "teacher" adapter on the same noise. It is not a DMD or reward
loss. The conditioning inputs are seeded random tensors, so nothing here is about image quality.
Per-expert LoRA on the Pro MoE is not trained (the provider refuses it; row 20 carries it).

Pro blocks are spread over ``--gpus`` cards as in ``row54_full_pro_gate.py`` and the run keeps
autograd on one thread, because gradients that arrive from two cards are otherwise summed in
arrival order.

Usage: ``python benchmarks/vidu_s3/row44_full_model_gate.py --variant avatar-pro
--weights <root> --steps 10 --out report.json`` where ``<root>`` holds
``<variant>/backbone/bf16/``. ``--layers N`` is a smoke arm and never passes the gate.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import pathlib  # noqa: E402
import time  # noqa: E402
from collections.abc import Sequence  # noqa: E402
from functools import partial  # noqa: E402

import torch  # noqa: E402
from torch import Tensor  # noqa: E402

from benchmarks.vidu_s3._gate import Gate  # noqa: E402
from benchmarks.vidu_s3.row53_full_mini_gate import mini_fixture, session_for  # noqa: E402
from benchmarks.vidu_s3.row54_full_pro_gate import pro_fixture  # noqa: E402
from benchmarks.vidu_s3.streaming_replay_gate import kernels_for  # noqa: E402
from rl_engine.models.vidu_s3 import streaming as S  # noqa: E402
from rl_engine.models.vidu_s3.lora import Adapter, LoRASpec, init_adapter, lora_linear  # noqa: E402
from rl_engine.models.vidu_s3.replay_provider import (  # noqa: E402
    LinearFn,
    ReplayProvider,
    WindowOutput,
)
from rl_engine.models.vidu_s3.update_loop import LossFn, UpdateLoop  # noqa: E402

VARIANTS = ("avatar-mini", "editing-mini", "avatar-pro", "editing-pro")
ATTENTION = {"strict": ("fa4",), "full": ("fa4",), "golden": ("eager",)}
DENSE = ("qkv", "proj", "mlp_fc1", "mlp_fc2")


def load_fixture(
    root: pathlib.Path, variant: str, gpus: int, layers: int | None
) -> tuple[S.AvatarFixture, float]:
    if variant.endswith("pro"):
        return pro_fixture(root, gpus, layers, variant)  # type: ignore[arg-type]
    t0 = time.time()
    fx = mini_fixture(root, "cuda:0", layers, variant)  # type: ignore[arg-type]
    return fx, round(time.time() - t0, 1)


def full_linear_fn(arm: str) -> LinearFn | None:
    """The adapter GEMM of an arm: the full strict set uses the TMA kernel of its base GEMM."""
    return partial(lora_linear, gemm="tma") if arm == "full" else None


def placed_adapter(fx: S.AvatarFixture, spec: LoRASpec, *, seed: int, b_zero: bool) -> Adapter:
    """One adapter pair per dense target, on the card of its block."""
    where = fx.layer_devices or (fx.device,) * len(fx.layer_ids)
    return init_adapter(fx.cfg, fx.layer_ids, spec, seed=seed, layer_devices=where, b_zero=b_zero)


def teacher_velocities(
    fx: S.AvatarFixture,
    inputs: S.AvatarInputs | S.EditingInputs,
    window: tuple[int, int],
    spec: LoRASpec,
    *,
    arm: str,
    linear_fn: LinearFn | None = None,
) -> list[Tensor]:
    """Window velocities of a hidden adapter with nonzero ``B``: a target the student can reach."""
    teacher = ReplayProvider(
        fx,
        inputs,
        component=fx.cfg.variant,
        adapter=placed_adapter(fx, spec, seed=77, b_zero=False),
        kernels=kernels_for(arm, fx.cfg, replay=False),
        attention=ATTENTION[arm],
        linear_fn=linear_fn,
    )
    trace = teacher.rollout().trace
    return [v.detach().float() for v in teacher.forward(trace, window, grad=False).velocities()]


def distillation_loss(targets: Sequence[Tensor]) -> LossFn:
    def loss(out: WindowOutput) -> Tensor:
        got = out.velocities()
        if len(got) != len(targets):
            raise ValueError(f"{len(got)} velocities for {len(targets)} targets")
        terms = [(v.float() - t).square().mean() for v, t in zip(got, targets)]
        return torch.stack(terms).mean()

    return loss


def window_velocity_digests(ledger: S.Ledger, window: tuple[int, int]) -> list[str]:
    a, b = window
    return [e.digest for e in ledger.entries if e.key.name == "velocity" and a <= e.key.chunk <= b]


def base_checksums(fx: S.AvatarFixture) -> list[int]:
    """Integer sum of the raw bits of every BF16 base weight (cheap; any single change shows)."""
    return [
        int(t.view(torch.int16).long().sum())
        for w in fx.blocks
        for t in w.values()
        if t.dtype == torch.bfloat16
    ]


def loss_ends(losses: Sequence[float]) -> tuple[float, float]:
    """Mean loss of the first and of the last ``min(5, n // 2)`` steps."""
    k = max(1, min(5, len(losses) // 2))
    return sum(losses[:k]) / k, sum(losses[-k:]) / k


def compare_prefix(history: Sequence[dict], reference: Sequence[dict]) -> dict:
    """Losses and adapter digests of the steps two processes have in common."""
    n = min(len(history), len(reference))
    keys = ("loss", "adapter")
    first = next((k for k in range(n) if any(history[k][f] != reference[k][f] for f in keys)), None)
    return {"common_steps": n, "first_difference": first, "equal": n > 0 and first is None}


def run(
    g: Gate,
    fx: S.AvatarFixture,
    inputs: S.AvatarInputs | S.EditingInputs,
    window: tuple[int, int],
    *,
    steps: int,
    rank: int,
    lr: float,
    arm: str = "strict",
    linear_fn: LinearFn | None = None,
) -> list[dict]:
    """``steps`` updates with every per-step check; returns the per-step history."""
    tag = f"{fx.cfg.variant}.{len(fx.layer_ids)}L.n{steps}"
    spec = LoRASpec(rank, 2.0 * rank, kinds=DENSE)
    linear_fn = linear_fn or full_linear_fn(arm)
    targets = teacher_velocities(fx, inputs, window, spec, arm=arm, linear_fn=linear_fn)
    target_power = float(torch.stack([t.square().mean() for t in targets]).mean())
    loss_fn = distillation_loss(targets)
    base = base_checksums(fx)
    loop = UpdateLoop(
        fx,
        inputs,
        component=fx.cfg.variant,
        adapter=placed_adapter(fx, spec, seed=3, b_zero=True),
        optimizer=lambda ps: torch.optim.Adam(ps, lr=lr),
        window=window,
        linear_fn=linear_fn,
        engine_kernels=kernels_for(arm, fx.cfg, replay=False),
        trainer_kernels=kernels_for(arm, fx.cfg, replay=True),
        attention=ATTENTION[arm],
    )
    ptrs = loop.rollout_adapter.pointers()
    history: list[dict] = []
    stale: dict = {}
    for k in range(steps):
        before = loop.rollout()
        t0 = time.time()
        rep = loop.step(loss_fn)
        t1 = time.time()
        post = loop.verify_parity()
        t2 = time.time()
        if k == 0:  # the new adapter on the old trace: what a missed sync would look like
            out = loop.trainer.forward(before.trace, window, grad=False)
            stale = S.parity_report(before.ledger, out.ledger, window)
        now = window_velocity_digests(loop.rollout().ledger, window)
        history.append(
            {
                "loss": rep.loss,
                "adapter": rep.sync.digest,
                "parity_before": rep.parity_before,
                "parity_after": post,
                "in_place": rep.sync.pointers_unchanged and loop.rollout_adapter.pointers() == ptrs,
                "elements_changed": rep.elements_changed,
                "velocities_changed": sum(
                    x != y for x, y in zip(now, window_velocity_digests(before.ledger, window))
                ),
                "effective": rep.effective,
                "step_s": round(t1 - t0, 3),
                "rollout_and_check_s": round(t2 - t1, 3),
            }
        )
        if k < 3 or (k + 1) % 10 == 0:
            print(f"step {k + 1}: {history[-1]}", flush=True)
    entries = S.parity_report(loop.rollout().ledger, loop.rollout().ledger, window)
    g.flag(
        f"{tag}.replay_equals_rollout_before_every_update",
        all(h["parity_before"] for h in history),
        steps=len(history),
        entries_per_check=entries["compared_entries"],
    )
    g.flag(f"{tag}.replay_equals_rollout_after_every_sync", all(h["parity_after"] for h in history))
    g.flag(f"{tag}.sync_in_place", all(h["in_place"] for h in history))
    effective = sum(h["effective"] and h["velocities_changed"] > 0 for h in history)
    g.flag(
        f"{tag}.every_update_effective",
        effective == steps and effective >= 3,
        effective=effective,
        elements_total=rep.elements_total,
    )
    g.flag(f"{tag}.missed_sync_is_visible", not stale["pass"], first_drift=stale["first_drift"])
    losses = [h["loss"] for h in history]
    first, last = loss_ends(losses)
    g.flag(
        f"{tag}.loss_finite_and_falls",
        all(math.isfinite(x) for x in losses) and last < first,
        first_mean=first,
        last_mean=last,
        target_power=target_power,
    )
    g.flag(
        f"{tag}.base_weights_untouched",
        base == base_checksums(fx) and all(t.grad is None for w in fx.blocks for t in w.values()),
        tensors=len(base),
    )
    return history


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", choices=VARIANTS, required=True)
    ap.add_argument("--weights", required=True, help="root holding <variant>/backbone/bf16/")
    ap.add_argument("--out", required=True)
    ap.add_argument("--arm", choices=("strict", "full"), default="strict")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--window", type=int, nargs=2, default=None, help="default: the last one")
    ap.add_argument("--layers", type=int, default=None, help="smoke: first N blocks only")
    ap.add_argument("--gpus", type=int, default=None, help="cards for the Pro blocks")
    ap.add_argument("--reference", default=None, help="report of an earlier process to match")
    a = ap.parse_args()
    if a.steps < 3:
        ap.error("the gate needs at least 3 updates")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    g = Gate("vidu_s3.row44_full_model (RFC #1015 row 44)")
    fx, load_s = load_fixture(
        pathlib.Path(a.weights), a.variant, a.gpus or torch.cuda.device_count(), a.layers
    )
    full = len(fx.layer_ids) == fx.cfg.num_layers
    g.flag("full_model_loaded", full, layers=len(fx.layer_ids), total=fx.cfg.num_layers)
    with S.deterministic_algorithms(), torch.autograd.set_multithreading_enabled(False):
        _, inputs, windows = session_for(fx.cfg, None, "cuda:0")
        window = windows[-1] if a.window is None else (a.window[0], a.window[1])
        history = run(g, fx, inputs, window, steps=a.steps, rank=a.rank, lr=a.lr, arm=a.arm)
    if a.reference:
        ref = json.loads(pathlib.Path(a.reference).read_text(encoding="utf-8"))["history"]
        same = compare_prefix(history, ref)
        g.flag("same_as_other_process", same.pop("equal"), **same)
    step_s = sorted(h["step_s"] for h in history)[len(history) // 2]
    check_s = sorted(h["rollout_and_check_s"] for h in history)[len(history) // 2]
    g.note(f"median {step_s} s per replay + update + sync, {check_s} s per rollout + check")
    peak = [
        round(torch.cuda.max_memory_allocated(d) / 2**30, 1)
        for d in range(torch.cuda.device_count())
    ]
    code = g.finish(a.out)
    path = pathlib.Path(a.out)
    rep = json.loads(path.read_text(encoding="utf-8"))
    rep |= {
        "variant": a.variant,
        "arm": a.arm,
        "window": list(window),
        "rank": a.rank,
        "lr": a.lr,
        "load_seconds": load_s,
        "peak_memory_gib": peak,
        "history": history,
    }
    path.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return code


if __name__ == "__main__":
    sys.exit(main())
