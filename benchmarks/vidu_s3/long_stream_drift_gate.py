# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 45 gate: long-horizon streaming rollout vs windowed replay (CUDA only).

One streaming session of ``--chunks`` body chunks (default 104) runs per variant with the sink and
the rolling window cycling the whole time. Without ``--weights`` the fixtures are synthetic (Mini
at the released per-layer geometry, Pro tiny, 2 blocks each); with ``--weights <root>`` they are
all blocks of the released BF16 backbones under ``<root>/<variant>/backbone/bf16``, the Pro ones
spread over ``--gpus`` cards. The conditioning inputs are seeded random tensors in both cases.

Parts (``--parts``):

``base``
    The rollout runs the strict attention (FA4) and is tiled by replay windows (FA4 with
    Self-Replay, prefix KV recomputed from the committed latents, same noise draws). Every window
    chunk must equal the rollout bitwise, and the cache must hold what the eviction rule says.
``controls``
    Replays that must *differ*, or the metric could not see a drift: the key/value sequence
    reversed, eager attention instead of FA4, a cache window one chunk short. Each runs once over
    the whole stream, so its per-chunk drift shows how a small difference develops.
``rebuild``
    Updates. Avatar: two prompt and two reference updates, one of each at a window start and one
    inside a window; the conditions are rebuilt at exactly these chunks (Pro) or once per chunk
    (Mini), and a replay without the update leaves the stream at exactly that chunk. Editing: the
    conditions are computed once per session, before frame 0; another source frame acts from exactly
    its chunk on; a new caption or new references mean a session switch, which must rebuild
    just the condition KV that depend on the change, equal its own replay, and not accept KV of
    the old session.
``lora``
    The same stream under a nonzero adapter, then one adapter update with in-place sync: replay
    equals rollout over the whole stream before and after. A sync in the middle of a stream must be
    refused; if it is let through, replay must detect it. The tail of the old stream, continued
    under the new adapter with its KV rebuilt from the committed latents, must replay bitwise.

Usage::

    python benchmarks/vidu_s3/long_stream_drift_gate.py --out a.json [--weights <root>]
    python benchmarks/vidu_s3/long_stream_drift_gate.py --compare a.json b.json --out same.json

The second form checks that two processes produced the same bytes everywhere. ``--layers`` is a
smoke arm on released weights and never passes the gate.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import argparse  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import time  # noqa: E402
from collections.abc import Callable, Sequence  # noqa: E402
from dataclasses import dataclass, field, replace  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402

from benchmarks.vidu_s3._gate import Gate  # noqa: E402
from benchmarks.vidu_s3.row44_full_model_gate import (  # noqa: E402
    ATTENTION,
    DENSE,
    VARIANTS,
    base_checksums,
    load_fixture,
    placed_adapter,
)
from benchmarks.vidu_s3.streaming_replay_gate import kernels_for  # noqa: E402
from rl_engine.models.vidu_s3 import long_stream as L  # noqa: E402
from rl_engine.models.vidu_s3 import streaming as S  # noqa: E402
from rl_engine.models.vidu_s3.config import preset  # noqa: E402
from rl_engine.models.vidu_s3.joint_attention import readback  # noqa: E402
from rl_engine.models.vidu_s3.lora import Adapter, LoRASpec  # noqa: E402
from rl_engine.models.vidu_s3.replay_provider import (  # noqa: E402
    LinearFn,
    ProviderError,
    ReplayProvider,
)
from rl_engine.models.vidu_s3.update_loop import UpdateLoop  # noqa: E402
from rl_engine.reference.vidu_s3.block import Kernels  # noqa: E402

PARTS = ("base", "controls", "rebuild", "lora")
Window = tuple[int, int]


@dataclass
class Session:
    """One long session of one fixture and the results of its parts."""

    fx: S.AvatarFixture
    inputs: Any
    arm: str
    window: int
    windows: list[Window]
    prompt_at: tuple[int, ...] = ()
    reference_at: tuple[int, ...] = ()
    out: dict[str, Any] = field(default_factory=dict)
    digests: dict[str, str] = field(default_factory=dict)

    @property
    def tag(self) -> str:
        return f"{self.fx.cfg.variant}.{len(self.fx.layer_ids)}L.{self.arm}"

    @property
    def first(self) -> int:
        """First denoised chunk (Avatar chunk 0 is the clean head)."""
        return self.windows[0][0]

    @property
    def last(self) -> int:
        return self.inputs.num_chunks - 1

    def kernels(self, *, replay: bool) -> Kernels:
        return kernels_for(self.arm, self.fx.cfg, replay=replay)

    def timed(self, name: str, fn: Callable[[], Any]) -> Any:
        t0 = time.time()
        result = fn()
        self.out.setdefault("seconds", {})[name] = round(time.time() - t0, 1)
        return result


def update_chunks(chunks: int) -> tuple[tuple[int, int], tuple[int, int]]:
    """Prompt and reference update chunks; at 104 body chunks 30 / 73 and 49 / 90.

    With windows of 8, chunks 49 and 73 start a window and 30 and 90 are inside one.
    """
    f = chunks / 104
    return (round(30 * f), round(73 * f)), (round(49 * f), round(90 * f))


def make_session(
    fx: S.AvatarFixture,
    *,
    chunks: int,
    window: int,
    grid: tuple[int, int],
    seed: int,
    device: str,
    arm: str = "strict",
) -> Session:
    cfg = fx.cfg
    if not cfg.is_avatar:
        inputs = S.random_editing_inputs(cfg, chunks=chunks, grid=grid, seed=seed, device=device)
        return Session(fx, inputs, arm, window, L.tile_windows(chunks, window, first=0))
    prompt_at, reference_at = update_chunks(chunks)
    avatar = S.random_inputs(
        cfg,
        chunks=chunks,
        grid=grid,
        seed=seed,
        prompt_changes=prompt_at,
        reference_changes=reference_at,
        device=device,
    )
    windows = L.tile_windows(avatar.num_chunks, window)
    return Session(fx, avatar, arm, window, windows, prompt_at, reference_at)


def summarize(res: L.SweepResult) -> dict:
    return {
        "first_differing_chunk": res.first_differing_chunk,
        "max_abs": res.max_abs,
        "max_rel_l2": res.max_rel_l2,
        "max_latent_rel_l2": max(r["latent_rel_l2"] or 0.0 for r in res.per_chunk),
        "windows": len(res.windows),
        "windows_passed": sum(w["pass"] for w in res.windows),
        "chunks_compared": len(res.per_chunk),
        "chunks_bitwise_equal": sum(r["bitwise_equal"] for r in res.per_chunk),
        "entries_compared": sum(r["entries"] for r in res.per_chunk),
        "per_chunk": res.per_chunk,
    }


def brief(res: L.SweepResult) -> dict:
    return {k: v for k, v in summarize(res).items() if k != "per_chunk"}


# ----------------------------------------------------------------------------- base


def base(g: Gate, s: Session) -> tuple[S.RolloutResult, list[L.CondEvent]]:
    with L.probe_conditions() as events:
        ro = s.timed(
            "rollout",
            lambda: S.rollout(
                s.fx, s.inputs, kernels=s.kernels(replay=False), ledger=L.HostLedger()
            ),
        )
    s.digests["rollout"] = L.ledger_digest(ro.ledger)
    res = s.timed(
        "sweep",
        lambda: L.sweep(s.fx, s.inputs, ro, s.windows, lambda: s.kernels(replay=True), grad=False),
    )
    s.digests["sweep"] = res.replay_digest
    s.out["base"] = summarize(res)
    g.flag(f"{s.tag}.replay_equals_rollout_on_every_chunk", res.equal, **brief(res))
    n = s.fx.cfg.numerics
    kept, held = ro.cache.kept_chunks, ro.cache.past_frames
    g.flag(
        f"{s.tag}.rolling_window_follows_the_rule",
        ro.evicted == L.expected_evicted(s.fx.cfg, s.inputs.num_chunks) and held <= n.cache_frames,
        evicted=len(ro.evicted),
        kept_chunks=list(kept),
        frames_held=held,
        cache_frames=n.cache_frames,
    )
    return ro, events


# ----------------------------------------------------------------------------- controls


def controls(g: Gate, s: Session, ro: S.RolloutResult) -> None:
    """Whole-stream replays that must differ from the rollout."""
    cfg, whole = s.fx.cfg, [(s.first, s.last)]
    n = cfg.numerics
    strict = s.arm == "strict"
    reverse = (
        Kernels(joint_attention=L.reordered_fa4)
        if strict
        else Kernels(attention=L.reordered_attention)
    )
    arms: dict[str, tuple[Kernels, S.AvatarFixture]] = {
        "reversed_kv_order": (reverse, s.fx),
        "cache_window_one_chunk_short": (
            s.kernels(replay=True),
            L.with_cache_frames(s.fx, n.cache_frames - n.chunk_frames),
        ),
    }
    if strict:
        arms["eager_attention_instead_of_fa4"] = (kernels_for("golden", cfg, replay=True), s.fx)
    s.out["controls"] = {}
    for name, (kernels, fx) in arms.items():

        def run(k: Kernels = kernels, f: S.AvatarFixture = fx) -> L.SweepResult:
            return L.sweep(s.fx, s.inputs, ro, whole, lambda: k, replay_fx=f, grad=False)

        res = s.timed(name, run)
        s.digests[name] = res.replay_digest
        at = max(res.first_differing_chunk or 0, s.first)
        s.out["controls"][name] = summarize(res) | {
            "layer_drift": {"chunk": at, "rel_l2": L.layer_drift(res.last, at)}
        }
        ok = res.first_differing_chunk is not None and res.max_abs > 0
        info = brief(res)
        if name == "cache_window_one_chunk_short":
            # equal until the shorter cache drops a chunk the rollout still reads
            info["expected_first"] = L.cache_chunks(cfg)
            ok = ok and res.first_differing_chunk == info["expected_first"]
        g.flag(f"{s.tag}.control_differs.{name}", ok, **info)


# ----------------------------------------------------------------------------- rebuild


def first_effect(s: Session, ro: S.RolloutResult, other: Any, chunk: int) -> int | None:
    """First chunk of ``[chunk - 1, chunk]`` where a replay with inputs ``other`` differs."""
    window = [(max(chunk - 1, s.first), chunk)]
    res = L.sweep(
        s.fx,
        s.inputs,
        ro,
        window,
        lambda: s.kernels(replay=True),
        replay_inputs=other,
        grad=False,
    )
    return res.first_differing_chunk


def avatar_rebuild(g: Gate, s: Session, ro: S.RolloutResult, events: Sequence[L.CondEvent]) -> None:
    if s.fx.is_pro:
        for kind, at in (("caption", s.prompt_at), ("reference", s.reference_at)):
            want = [0, *at]
            got = L.rebuild_chunks(events, kind)
            g.flag(
                f"{s.tag}.{kind}_kv_rebuilt_only_at_updates",
                got == want and all(L.first_eval_only(events, kind, c) for c in want),
                rebuilt_at=got,
                expected=want,
            )
    else:
        got = L.computed_chunks(events, "conditions")
        g.flag(
            f"{s.tag}.conditions_computed_once_per_chunk",
            got == list(range(s.inputs.num_chunks)),
            computations=len(got),
        )
    effect = []
    for kind, at in (("prompt", s.prompt_at), ("reference", s.reference_at)):
        for c in at:
            first = first_effect(s, ro, L.without_update(s.inputs, kind, c), c)
            starts = any(c == a for a, _ in s.windows)
            effect.append(
                {"update": kind, "chunk": c, "starts_a_window": starts, "acts_from_chunk": first}
            )
    s.out["updates"] = effect
    g.flag(
        f"{s.tag}.every_update_acts_from_its_chunk",
        all(e["acts_from_chunk"] == e["chunk"] for e in effect),
        updates=effect,
    )


def editing_rebuild(
    g: Gate, s: Session, ro: S.RolloutResult, events: Sequence[L.CondEvent], switch_frames: int
) -> None:
    n = s.inputs.num_chunks
    got = L.computed_chunks(events, "conditions")
    g.flag(
        f"{s.tag}.conditions_prefilled_once_per_session",
        got == [-1],
        computed_at=got,
        frames=n,
    )
    if s.fx.is_pro:
        src = L.computed_chunks(events, "source")
        g.flag(
            f"{s.tag}.source_stream_computed_once_per_frame",
            src == list(range(n)),
            computations=len(src),
        )
    effect = []
    for c in update_chunks(n)[0]:
        other = L.with_source_frame(s.inputs, c, s.inputs.source[c - 1])
        effect.append({"source_frame": c, "acts_from_chunk": first_effect(s, ro, other, c)})
    g.flag(
        f"{s.tag}.another_source_frame_acts_from_its_chunk",
        all(e["acts_from_chunk"] == e["source_frame"] for e in effect),
        updates=effect,
    )

    # Session switch: the released server's only way to change the caption or the references.
    start = n - switch_frames
    fresh = S.random_editing_inputs(
        s.fx.cfg,
        chunks=1,
        grid=s.inputs.grid,
        seed=s.inputs.seed + 1,
        caption_tokens=len(s.inputs.caption),
        device=s.inputs.caption.device,
    )
    same = L.switch_session(s.inputs, start)
    k_ro, k_rp = s.kernels(replay=False), s.kernels(replay=True)
    plain = S.rollout(s.fx, same, kernels=k_ro, ledger=L.HostLedger())
    s.out["switches"] = {}
    for kind, changed in (("caption", fresh.caption), ("references", fresh.references)):
        inputs = L.switch_session(s.inputs, start, **{kind: changed})  # type: ignore[arg-type]
        with L.probe_conditions() as again:
            new = S.rollout(s.fx, inputs, kernels=k_ro, ledger=L.HostLedger())
        res = L.sweep(
            s.fx,
            inputs,
            new,
            L.tile_windows(switch_frames, s.window, first=0),
            lambda: k_rp,
            grad=False,
        )
        s.digests[f"switch.{kind}"] = L.ledger_digest(new.ledger)
        kv = L.condition_kv_differing(plain.ledger, new.ledger)
        # the reference stream reads the caption, so a new caption reaches its KV one block later
        want = {"ref_k": 0, "ref_v": 0}
        if kind == "caption":
            want = {"caption_k": 0, "caption_v": 0, "ref_k": 1, "ref_v": 1}
        moved = L.chunk_drift(plain.ledger, new.ledger, range(switch_frames))
        first = next((r["chunk"] for r in moved if not r["bitwise_equal"]), None)
        # the old session's latents under the new conditions: what carrying its KV over would mix
        carried = L.sweep(
            s.fx,
            s.inputs,
            ro,
            [(8, 8)],
            lambda: k_rp,
            replay_inputs=replace(s.inputs, caption=inputs.caption, references=inputs.references),
            grad=False,
        )
        info = {
            "frames": switch_frames,
            "prefills": len(L.computed_chunks(again, "conditions")),
            "condition_kv_changed_from_layer": kv,
            "first_frame_changed": first,
            "windows_passed": sum(w["pass"] for w in res.windows),
            "windows": len(res.windows),
            "old_session_kv_differs_from": carried.first_differing_chunk,
            "old_session_frame_0_kv_differs": any(
                r["chunk"] == 0 and not r["bitwise_equal"] for r in carried.prefix_kv
            ),
        }
        s.out["switches"][kind] = info
        g.flag(
            f"{s.tag}.switch_rebuilds_and_replays.{kind}",
            res.equal
            and info["prefills"] == 1
            and kv == want
            and first == 0
            and info["old_session_frame_0_kv_differs"],
            **info,
        )


# ----------------------------------------------------------------------------- lora


def clone_adapter(ad: Adapter) -> Adapter:
    pairs = {k: (a.detach().clone(), b.detach().clone()) for k, (a, b) in ad.tensors.items()}
    return Adapter(ad.spec, pairs, ad.version, ad.layers)


def lora(
    g: Gate,
    s: Session,
    plain: S.RolloutResult | None,
    *,
    rank: int,
    lr: float,
    before_window: int,
    grad_chunks: int,
    linear_fn: LinearFn | None = None,
) -> None:
    fx, variant = s.fx, s.fx.cfg.variant
    n, last = s.inputs.num_chunks, s.last
    out: dict[str, Any] = {"rank": rank, "lr": lr}
    s.out["lora"] = out
    weights = base_checksums(fx)
    adapter = placed_adapter(fx, LoRASpec(rank, 2.0 * rank, kinds=DENSE), seed=3, b_zero=False)
    loop = UpdateLoop(
        fx,
        s.inputs,
        component=variant,
        adapter=adapter,
        optimizer=lambda ps: torch.optim.Adam(ps, lr=lr),
        window=(last - grad_chunks + 1, last),
        linear_fn=linear_fn,
        engine_kernels=s.kernels(replay=False),
        trainer_kernels=s.kernels(replay=True),
        attention=ATTENTION[s.arm],
    )
    ptrs = loop.rollout_adapter.pointers()

    def sweep(provider: ReplayProvider, ro: Any, windows: Sequence[Window]) -> L.SweepResult:
        return L.sweep_with(
            ro, windows, lambda w, led: provider.forward(ro.trace, w, grad=False, ledger=led)
        )

    # 1. the whole stream under the nonzero adapter
    ro0 = s.timed("lora_v0_rollout", lambda: loop.rollout(ledger=L.HostLedger()))
    res = s.timed(
        "lora_v0_sweep",
        lambda: sweep(loop.trainer, ro0, L.tile_windows(n, before_window, first=s.first)),
    )
    s.digests |= {"lora.v0": L.ledger_digest(ro0.ledger), "lora.v0.sweep": res.replay_digest}
    out["v0"] = summarize(res)
    g.flag(f"{s.tag}.lora.replay_equals_rollout_before_update", res.equal, **brief(res))
    body = range(s.first, n)
    if plain is not None:
        rows = L.chunk_drift(plain.ledger, ro0.ledger, body)
        g.flag(
            f"{s.tag}.lora.adapter_changes_every_chunk",
            all(not r["bitwise_equal"] for r in rows),
            max_rel_l2=max(r["rel_l2"] for r in rows),
        )

    # 2. one optimizer step on the last window, synced into the engine buffers in place
    old = clone_adapter(adapter)
    rep = s.timed("lora_update", lambda: loop.step(lambda o: S.probe_loss(o.velocities())))
    g.flag(
        f"{s.tag}.lora.update_effective_and_synced_in_place",
        rep.effective
        and rep.parity_before
        and rep.sync.pointers_unchanged
        and loop.rollout_adapter.pointers() == ptrs,
        elements_changed=rep.elements_changed,
        elements_total=rep.elements_total,
        grad_window=list(loop.window),
    )
    s.digests["lora.v1.adapter"] = rep.sync.digest

    # 3. the whole stream again after the sync
    ro1 = s.timed("lora_v1_rollout", lambda: loop.rollout(ledger=L.HostLedger()))
    res = s.timed("lora_v1_sweep", lambda: sweep(loop.trainer, ro1, s.windows))
    s.digests |= {"lora.v1": L.ledger_digest(ro1.ledger), "lora.v1.sweep": res.replay_digest}
    out["v1"] = summarize(res)
    g.flag(f"{s.tag}.lora.replay_equals_rollout_after_sync", res.equal, **brief(res))
    rows = L.chunk_drift(ro0.ledger, ro1.ledger, body)
    out["update_effect"] = rows
    g.flag(
        f"{s.tag}.lora.update_changes_every_chunk",
        all(not r["bitwise_equal"] for r in rows),
        max_rel_l2=max(r["rel_l2"] for r in rows),
    )

    # 4. the same update in the middle of a stream: refused, or detected if it is let through
    at = n // 2
    s.timed("lora_mid_stream", lambda: mid_stream(g, s, loop, old, ro0, at, sweep))

    # 5. going on after the update: KV rebuilt from the committed latents, one version throughout
    def tail() -> L.SweepResult:
        ledger = L.HostLedger("continued")
        more = loop.engine.forward(ro0.trace, (at, last), grad=False, ledger=ledger)
        # the replay rebuilt the prefix KV under the new adapter: it is that version now
        prefix = [replace(c, adapter_version=more.adapter_version) for c in ro0.trace[:at]]
        stream = L.Stream(ledger, [*prefix, *more.trace])
        s.digests["lora.continued"] = L.ledger_digest(ledger)
        windows = [(a + at, b + at) for a, b in L.tile_windows(n - at, before_window, first=0)]
        return sweep(loop.trainer, stream, windows)

    res = s.timed("lora_continue_after_rebuild", tail)
    g.flag(f"{s.tag}.lora.rebuilt_stream_continues_bitwise", res.equal, start=at, **brief(res))
    g.flag(
        f"{s.tag}.lora.base_weights_untouched",
        weights == base_checksums(fx)
        and all(t.grad is None for w in fx.blocks for t in w.values()),
        tensors=len(weights),
    )


def mid_stream(
    g: Gate,
    s: Session,
    loop: UpdateLoop,
    old: Adapter,
    ro0: S.RolloutResult,
    at: int,
    sweep: Callable[[ReplayProvider, Any, Sequence[Window]], L.SweepResult],
) -> None:
    """Sync the new adapter into the engine buffers before chunk ``at`` of an old-adapter stream."""
    n, new = s.inputs.num_chunks, loop.adapter

    def stream(when: int, **kw: Any) -> S.RolloutResult:
        loop.rollout_adapter.sync(old)

        def swap(chunk: int) -> None:
            if chunk == when:
                loop.rollout_adapter.sync(new)

        return loop.engine.rollout(before_chunk=swap, **kw)

    early = L.cache_chunks(s.fx.cfg) + 1
    error = None
    try:
        stream(early)
    except ProviderError as e:
        error = str(e)
    g.flag(
        f"{s.tag}.lora.mid_stream_sync_is_refused",
        error is not None and f"before chunk {early}" in error,
        error=error,
    )

    mixed = stream(at, ledger=L.HostLedger("mixed"), allow_mixed=True)
    s.digests["lora.mixed"] = L.ledger_digest(mixed.ledger)
    before = L.chunk_drift(ro0.ledger, mixed.ledger, range(0, at + 1))
    left = next((r["chunk"] for r in before if not r["bitwise_equal"]), None)
    late = (n - min(s.window, n - at), n - 1)
    under_new = sweep(loop.trainer, mixed, [late])
    trainer_old = ReplayProvider(
        s.fx,
        s.inputs,
        component=s.fx.cfg.variant,
        adapter=old,
        kernels=s.kernels(replay=True),
        attention=ATTENTION[s.arm],
        linear_fn=loop.trainer._fn,
    )
    under_old = sweep(trainer_old, mixed, [(at - 3, at + 1)])
    info = {
        "sync_before_chunk": at,
        "stream_leaves_the_old_one_at": left,
        "new_version_replay": {
            "window": list(late),
            "first_differing_chunk": under_new.first_differing_chunk,
            "chunks_differing": sum(not r["bitwise_equal"] for r in under_new.per_chunk),
            "max_abs": under_new.max_abs,
            "max_rel_l2": under_new.max_rel_l2,
        },
        "old_version_replay": {
            "window": [at - 3, at + 1],
            "first_differing_chunk": under_old.first_differing_chunk,
        },
        "trace_version": loop.engine.trace_version,
    }
    s.out["lora"]["mid_stream"] = info
    g.flag(
        f"{s.tag}.lora.mixed_stream_is_detected",
        left == at
        and loop.engine.trace_version is None
        and under_new.first_differing_chunk is not None
        and under_new.first_differing_chunk <= 0  # the first chunk's KV, kept for good
        and all(not r["bitwise_equal"] for r in under_new.per_chunk)
        and under_old.first_differing_chunk == at,
        **info,
    )


# ----------------------------------------------------------------------------- driver


def run(
    g: Gate,
    s: Session,
    parts: Sequence[str],
    *,
    rank: int = 16,
    lr: float = 5e-5,
    before_window: int = 26,
    grad_chunks: int = 4,
    switch_frames: int = 16,
    linear_fn: LinearFn | None = None,
) -> None:
    """All requested parts of one session; ``base`` always runs, the others compare with it."""
    ro, events = base(g, s)
    if "controls" in parts:
        controls(g, s, ro)
    if "rebuild" in parts:
        if s.fx.cfg.is_avatar:
            s.timed("rebuild", lambda: avatar_rebuild(g, s, ro, events))
        else:
            s.timed("rebuild", lambda: editing_rebuild(g, s, ro, events, switch_frames))
    if "lora" in parts:
        lora(
            g,
            s,
            ro,
            rank=rank,
            lr=lr,
            before_window=before_window,
            grad_chunks=grad_chunks,
            linear_fn=linear_fn,
        )


def synthetic_fixture(variant: str, layers: int, device: str) -> S.AvatarFixture:
    """Mini at the released per-layer geometry, Pro at the tiny one (8 experts)."""
    if variant.endswith("pro"):
        cfg = S.tiny_config(variant, layers)
    else:
        cfg = preset(variant).with_layers(layers)  # type: ignore[arg-type]
    return S.random_fixture(cfg, seed=layers, device=device)


def compare(a: dict, b: dict) -> dict:
    """Digests of every stream and sweep of two reports; empty or different key sets fail."""
    da, db = a["stream_digests"], b["stream_digests"]
    differing = sorted(k for k in set(da) | set(db) if da.get(k) != db.get(k))
    same_source = a["variants"] == b["variants"] and a["chunks"] == b["chunks"]
    return {
        "compared": len(set(da) & set(db)),
        "differing": differing,
        "same_source": same_source,
        "pass": bool(da) and not differing and same_source,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--compare", nargs=2, default=None, help="two reports of separate processes")
    ap.add_argument("--weights", default=None, help="root holding <variant>/backbone/bf16/")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--parts", default=",".join(PARTS))
    ap.add_argument("--arms", default=None, help="strict,golden (default: strict, both synthetic)")
    ap.add_argument("--chunks", type=int, default=104, help="body chunks (Avatar head excluded)")
    ap.add_argument("--window", type=int, default=8, help="replay window size in chunks")
    ap.add_argument("--before-window", type=int, default=26, help="window before the LoRA update")
    ap.add_argument("--grid", type=int, nargs=2, default=(3, 4))
    ap.add_argument("--layers", type=int, default=None, help="blocks (synthetic: 2; real: smoke)")
    ap.add_argument("--gpus", type=int, default=None, help="cards for the released Pro blocks")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--seed", type=int, default=45)
    args = ap.parse_args()
    path = pathlib.Path(args.out)
    if args.compare:
        a, b = (json.loads(pathlib.Path(p).read_text(encoding="utf-8")) for p in args.compare)
        same = compare(a, b)
        path.write_text(json.dumps(same, indent=2), encoding="utf-8")
        print(json.dumps(same))
        return 0 if same["pass"] else 1
    parts, variants = args.parts.split(","), args.variants.split(",")
    if set(parts) - set(PARTS) or set(variants) - set(VARIANTS):
        ap.error(f"parts are {PARTS}, variants are {VARIANTS}")
    arms = (args.arms or ("strict" if args.weights else "strict,golden")).split(",")
    if set(arms) - {"strict", "golden"}:
        ap.error("arms are strict and golden")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    g = Gate("vidu_s3.long_stream_drift (RFC #1015 row 45)")
    g.flag("at_least_100_chunks", args.chunks >= 100, chunks=args.chunks)
    rep: dict[str, Any] = {
        "variants": variants,
        "chunks": args.chunks,
        "weights": "released bf16" if args.weights else "synthetic",
        "inputs": "seeded random conditioning tensors",
        "grid": list(args.grid),
        "strict": readback() if "strict" in arms else None,
        "sessions": {},
        "stream_digests": {},
        "peak_memory_gib": {},
    }
    with S.deterministic_algorithms(), torch.autograd.set_multithreading_enabled(False):
        for variant in variants:
            for d in range(torch.cuda.device_count()):
                torch.cuda.reset_peak_memory_stats(d)
            if args.weights:
                gpus = args.gpus or torch.cuda.device_count()
                fx, load_s = load_fixture(pathlib.Path(args.weights), variant, gpus, args.layers)
                full = len(fx.layer_ids) == fx.cfg.num_layers
                g.flag(f"{variant}.full_model_loaded", full, layers=len(fx.layer_ids))
                g.note(f"{variant}: loaded in {load_s} s")
            else:
                fx = synthetic_fixture(variant, args.layers or 2, "cuda:0")
            for arm in arms:
                s = make_session(
                    fx,
                    chunks=args.chunks,
                    window=args.window,
                    grid=tuple(args.grid),  # type: ignore[arg-type]
                    seed=args.seed,
                    device="cuda:0",
                    arm=arm,
                )
                run(g, s, parts, rank=args.rank, lr=args.lr, before_window=args.before_window)
                rep["sessions"][s.tag] = s.out
                rep["stream_digests"] |= {f"{s.tag}.{k}": v for k, v in s.digests.items()}
                g.note(f"{s.tag}: seconds {s.out['seconds']}")
            rep["peak_memory_gib"][variant] = [
                round(torch.cuda.max_memory_allocated(d) / 2**30, 1)
                for d in range(torch.cuda.device_count())
            ]
            del fx, s
            torch.cuda.empty_cache()
    code = g.finish(args.out)
    path.write_text(
        json.dumps(json.loads(path.read_text(encoding="utf-8")) | rep, indent=1), encoding="utf-8"
    )
    return code


if __name__ == "__main__":
    sys.exit(main())
