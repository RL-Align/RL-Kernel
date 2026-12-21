# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 45 gate: long-horizon streaming rollout vs windowed replay.

Standalone, one JSON report, CUDA only. A synthetic-weight Avatar session of
``--chunks`` body chunks (default 104, so 105 with the head) runs with the sink
and the rolling window cycling the whole time, with prompt and reference
updates along the way. The stream is tiled by replay windows (prefix KV
recomputed from the committed latents, same noise draws); every window chunk is
compared with the rollout:

* per chunk: entries compared / differing, max abs, relative L2; the first
  chunk whose bytes differ (strict expectation: none);
* ``strict`` arm: FA4 joint attention in the rollout, FA4 Self-Replay in the
  replay; ``golden`` arm: the eager golden in both. Both must be bitwise equal;
* sensitivity arms (must *differ*, or the metric could not see a drift; the gate
  fails if one is equal, see ``report_only_all_differ``): replay
  with another fp32 summation order, with a cache window one chunk shorter, and
  (strict only) replay on the eager golden attention instead of FA4;
* cache rebuild checks (Pro: caption / reference lookups per chunk; both
  variants: replay from a fresh session at the update chunk equals the rollout,
  and the update changes the stream from that chunk on);
* a digest over every rollout and replay ledger, compared by the launcher across
  two separate processes.

Usage: ``python benchmarks/vidu_s3/long_stream_drift_gate.py --out report.json``
"""

from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import platform  # noqa: E402
import time  # noqa: E402
from dataclasses import replace  # noqa: E402

import torch  # noqa: E402

from rl_engine.models.vidu_s3 import long_stream as L  # noqa: E402
from rl_engine.models.vidu_s3 import streaming as S  # noqa: E402
from rl_engine.models.vidu_s3.config import ViduS3Config, preset  # noqa: E402
from rl_engine.models.vidu_s3.joint_attention import JointAttention, readback  # noqa: E402
from rl_engine.reference.vidu_s3.block import GOLDEN, Kernels  # noqa: E402
from rl_engine.validation.models.vidu_s3_trajectory import tensor_digest  # noqa: E402


def update_chunks(chunks: int) -> tuple[tuple[int, int], tuple[int, int]]:
    """Prompt and reference update chunks (30 / 71 and 50 / 90 at 104 body chunks)."""
    f = chunks / 104
    return (round(30 * f), round(71 * f)), (round(50 * f), round(90 * f))


def replay_kernels(cfg: ViduS3Config, backend: str) -> Kernels:
    return Kernels(
        joint_attention=JointAttention.for_numerics(cfg.numerics, backend=backend, self_replay=True)
    )


def rollout_kernels(cfg: ViduS3Config, arm: str) -> Kernels:
    if arm == "golden":
        return GOLDEN
    return Kernels(joint_attention=JointAttention.for_numerics(cfg.numerics, backend="fa4"))


def summarize(res: L.SweepResult) -> dict:
    return {
        "first_differing_chunk": res.first_differing_chunk,
        "max_abs": res.max_abs,
        "max_rel_l2": res.max_rel_l2,
        "windows": len(res.windows),
        "windows_passed": sum(w["pass"] for w in res.windows),
        "chunks_compared": len(res.per_chunk),
        "chunks_bitwise_equal": sum(r["bitwise_equal"] for r in res.per_chunk),
        "entries_compared": sum(r["entries"] for r in res.per_chunk),
        "replay_digest": res.replay_digest,
    }


def run_fixture(name: str, fx: S.AvatarFixture, args, device: str) -> dict:
    cfg = fx.cfg
    inputs = S.random_inputs(
        cfg,
        chunks=args.chunks,
        grid=tuple(args.grid),
        seed=args.seed,
        prompt_changes=update_chunks(args.chunks)[0],
        reference_changes=update_chunks(args.chunks)[1],
        device=device,
    )
    windows = L.tile_windows(inputs.num_chunks, args.window)
    out: dict = {
        "fixture": name,
        "variant": cfg.variant,
        "hidden_size": cfg.hidden_size,
        "layers": cfg.num_layers,
        "body_chunks": args.chunks,
        "grid": list(args.grid),
        "cache_frames": cfg.numerics.cache_frames,
        "sink_frames": cfg.numerics.sink_frames,
        "prompt_updates": list(update_chunks(args.chunks)[0]),
        "reference_updates": list(update_chunks(args.chunks)[1]),
        "windows": [list(w) for w in windows],
        "arms": {},
    }
    digests: list[str] = []
    for arm in args.arms:
        t0 = time.time()
        ro = S.rollout(fx, inputs, kernels=rollout_kernels(cfg, arm), keep=True)
        want_evicted = L.expected_evicted(cfg, inputs.num_chunks)
        digests.append(L.ledger_digest(ro.ledger))
        t1 = time.time()
        backend = "fa4" if arm == "strict" else "golden"
        strict_res = L.sweep(fx, inputs, ro, windows, lambda: replay_kernels(cfg, backend))
        digests.append(strict_res.replay_digest)
        rep: dict = {
            "rollout_digest": digests[-2],
            "rollout_seconds": round(t1 - t0, 1),
            "replay_seconds": round(time.time() - t1, 1),
            "evicted_count": len(ro.evicted),
            "evicted_matches_rule": ro.evicted == want_evicted,
            "final_latent_digest": tensor_digest(ro.latents[-1]),
            "strict_equal": summarize(strict_res),
            "per_chunk": strict_res.per_chunk,
            "worst_prefix_kv": max(strict_res.prefix_kv, key=lambda r: r["max_abs"], default=None),
        }
        rep["pass"] = (
            strict_res.first_differing_chunk is None
            and all(w["pass"] for w in strict_res.windows)
            and rep["evicted_matches_rule"]
        )
        # report-only arms: every one must differ from the rollout
        sens: dict = {}
        arms = {
            "reordered_fp32_accumulation": dict(
                make_kernels=lambda: Kernels(attention=L.reordered_attention), grad=False
            ),
            "cache_window_one_chunk_short": dict(
                make_kernels=lambda: replay_kernels(cfg, backend),
                replay_fx=L.with_cache_frames(
                    fx, cfg.numerics.cache_frames - cfg.numerics.chunk_frames
                ),
                grad=False,
            ),
        }
        if arm == "strict":
            arms["eager_attention_instead_of_fa4"] = dict(
                make_kernels=lambda: replay_kernels(cfg, "golden"), grad=False
            )
        for sname, kw in arms.items():
            make_kernels = kw.pop("make_kernels")  # type: ignore[misc]
            res = L.sweep(fx, inputs, ro, windows, make_kernels, **kw)  # type: ignore[arg-type]
            digests.append(res.replay_digest)
            sens[sname] = {
                **summarize(res),
                "differs": res.first_differing_chunk is not None,
                "max_per_chunk_rel_l2": max((r["rel_l2"] for r in res.per_chunk), default=0.0),
            }
        rep["report_only_arms"] = sens
        rep["report_only_all_differ"] = all(v["differs"] for v in sens.values())
        out["arms"][arm] = rep
        print(
            name,
            arm,
            "PASS" if rep["pass"] else "FAIL",
            "first_differing_chunk:",
            strict_res.first_differing_chunk,
            "sensitive:",
            rep["report_only_all_differ"],
            flush=True,
        )
    out["cache_rebuild"] = cache_rebuild(fx, inputs, args, digests)
    out["digest"] = hashlib.sha256("".join(digests).encode()).hexdigest()
    out["pass"] = all(a["pass"] for a in out["arms"].values()) and out["cache_rebuild"]["pass"]
    return out


def cache_rebuild(fx: S.AvatarFixture, inputs: S.AvatarInputs, args, digests: list[str]) -> dict:
    """Condition-cache lookups and fresh-session equality around each update chunk."""
    cfg = fx.cfg
    prompt_at, reference_at = update_chunks(args.chunks)
    out: dict = {}
    kernels = rollout_kernels(cfg, args.backend_arm)
    with L.probe_conditions() as events:
        ro = S.rollout(fx, inputs, kernels=kernels, keep=True)
    digests.append(L.ledger_digest(ro.ledger))
    if cfg.is_pro:
        out["caption_rebuilt_at"] = L.rebuild_chunks(events, "caption")
        out["reference_rebuilt_at"] = L.rebuild_chunks(events, "reference")
        out["caption_expected"] = [0, *prompt_at]
        out["reference_expected"] = [0, *reference_at]
        out["rebuild_on_first_eval_only"] = all(
            L.first_eval_only(events, "caption", c) for c in (0, *prompt_at)
        ) and all(L.first_eval_only(events, "reference", c) for c in (0, *reference_at))
        cache_ok = (
            out["caption_rebuilt_at"] == out["caption_expected"]
            and out["reference_rebuilt_at"] == out["reference_expected"]
            and out["rebuild_on_first_eval_only"]
        )
    else:
        out["note"] = (
            "Avatar Mini has no condition cache: caption/audio/references are recomputed per chunk"
        )
        cache_ok = True
    fresh = []
    for kind, chunk in [("prompt", prompt_at[0]), ("prompt", prompt_at[1])] + [
        ("reference", reference_at[0]),
        ("reference", reference_at[1]),
    ]:
        span = (chunk, min(chunk + 6, inputs.num_chunks - 1))
        rp = S.replay(
            fx.trainable(),
            inputs,
            ro.trace,
            span,
            kernels=replay_kernels(cfg, args.backend),
            keep=True,
        )
        digests.append(L.ledger_digest(rp.ledger))
        report = S.parity_report(ro.ledger, rp.ledger, span)
        # without the update the stream is the same before the chunk and differs from it
        if kind == "prompt":
            prompts = list(inputs.prompts)
            prompts[chunk] = None
            counter = replace(inputs, prompts=tuple(prompts))
        else:
            refs = list(inputs.references)
            before = refs[chunk - 1]
            for i in range(chunk, len(refs)):
                if refs[i] is inputs.references[chunk]:
                    refs[i] = before
            counter = replace(inputs, references=tuple(refs))
        alt = S.rollout(fx, counter, kernels=kernels, keep=True)
        rows = L.chunk_drift(ro.ledger, alt.ledger, range(1, inputs.num_chunks))
        first_effect = next((r["chunk"] for r in rows if not r["bitwise_equal"]), None)
        fresh.append(
            {
                "update": kind,
                "chunk": chunk,
                "window": list(span),
                "fresh_session_equal": report["pass"],
                "first_drift": report["first_drift"],
                "without_update_first_differing_chunk": first_effect,
                "update_takes_effect_at_chunk": first_effect == chunk,
            }
        )
    out["fresh_session_checks"] = fresh
    out["pass"] = cache_ok and all(
        f["fresh_session_equal"] and f["update_takes_effect_at_chunk"] for f in fresh
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunks", type=int, default=104, help="body chunks (head excluded)")
    ap.add_argument("--window", type=int, default=8, help="replay window size in chunks")
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--grid", type=int, nargs=2, default=(2, 3))
    ap.add_argument("--seed", type=int, default=45)
    ap.add_argument("--arms", default="strict,golden")
    ap.add_argument("--device", default="cuda", help="cpu only for the golden arm smoke run")
    ap.add_argument("--fixtures", default="avatar-mini-released,avatar-pro-tiny")
    args = ap.parse_args()
    args.arms = args.arms.split(",")
    args.backend = "fa4" if "strict" in args.arms else "golden"
    args.backend_arm = "strict" if "strict" in args.arms else "golden"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = args.device
    cuda = dev.startswith("cuda")
    report: dict = {
        "gate": "vidu_s3.long_stream_drift (RFC #1015 row 45)",
        "device": torch.cuda.get_device_name() if cuda else "cpu",
        "capability": list(torch.cuda.get_device_capability()) if cuda else None,
        "torch": torch.__version__,
        "python": platform.python_version(),
        "deterministic_algorithms": True,
        "strict": readback() if "strict" in args.arms else None,
        "weights": "synthetic (random_block_weights); no released tensor is read",
        "fixtures": [],
    }
    t0 = time.time()
    with S.deterministic_algorithms():
        for name in args.fixtures.split(","):
            if name == "avatar-mini-released":
                cfg = preset("avatar-mini").with_layers(args.layers)
            elif name == "avatar-pro-tiny":
                cfg = S.tiny_config("avatar-pro", args.layers)
            else:
                raise SystemExit(f"unknown fixture {name}")
            fx = S.random_fixture(cfg, seed=args.layers, device=dev)
            report["fixtures"].append(run_fixture(name, fx, args, dev))
            del fx
            if cuda:
                torch.cuda.empty_cache()
    report["seconds"] = round(time.time() - t0, 1)
    report["report_only_all_differ"] = all(
        a["report_only_all_differ"] for f in report["fixtures"] for a in f["arms"].values()
    )
    report["pass"] = report["report_only_all_differ"] and all(f["pass"] for f in report["fixtures"])
    report["digest"] = hashlib.sha256(
        "".join(f["digest"] for f in report["fixtures"]).encode()
    ).hexdigest()
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True)
    print(
        json.dumps(
            {
                "pass": report["pass"],
                "report_only_all_differ": report["report_only_all_differ"],
                "digest": report["digest"],
                "seconds": report["seconds"],
            }
        )
    )


if __name__ == "__main__":
    main()
