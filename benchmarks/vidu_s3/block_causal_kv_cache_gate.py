# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 13 gate: block-causal chunk KV cache rules on the device.

Standalone (B200 and H100), one JSON report:

* ``eviction``: kept chunks and history frames after every commit, 24 chunks,
  per variant (Pro frame rule, Mini / Editing chunk rule) and the frame rule ==
  chunk rule cross-check;
* ``commit``: the commit step of every chunk (head t=0, sink-clean chunk t=0
  re-run, others the t=.75 evaluation) read back from a device rollout, and the
  committed latent each one exported;
* ``reuse``: caption and reference KV reused from the cache give the same
  bytes as recomputing them (Pro block, every timestep), and the rollout drops
  them on a prompt change / new references object;
* ``history``: a rollout whose history is rebuilt from scratch (prefix
  recompute from the committed latents, compacted positions) reproduces the
  streaming cache's KV bytes for every kept chunk and layer.

Usage: ``python benchmarks/vidu_s3/block_causal_kv_cache_gate.py --out report.json``
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

import torch

from rl_engine.models.vidu_s3 import streaming as S
from rl_engine.models.vidu_s3.config import NUMERICS
from rl_engine.models.vidu_s3.joint_attention import JointAttention
from rl_engine.models.vidu_s3.kv_cache import BlockCausalKVCache
from rl_engine.reference.vidu_s3.block import Kernels, pro_avatar_block


def eviction_tables(chunks: int = 24) -> dict:
    out = {}
    for variant, layout in (
        ("avatar-pro", "avatar-pro"),
        ("avatar-mini", "avatar-mini"),
        ("editing-pro", "editing"),
        ("editing-mini", "editing"),
    ):
        n = NUMERICS[variant]
        c = BlockCausalKVCache(n, 1, layout)  # type: ignore[arg-type]
        rows = []
        for i in range(chunks):
            t = torch.zeros(1, 1, 128)
            kv = (t, t) if layout == "editing" else (t, t, t, t)
            c.commit([kv], audio_tokens=1, commit_step=c.commit_step(i))
            rows.append({"chunk": i, "kept": list(c.kept_chunks), "frames": c.past_frames})
        ok = all(r["frames"] <= n.cache_frames for r in rows) and all(
            r["kept"][: c.sink_chunks if layout != "editing" else n.sink_frames]
            == list(range(c.sink_chunks if layout != "editing" else n.sink_frames))
            for r in rows[n.sink_frames :]
        )
        out[variant] = {"rows": rows, "evicted": c.evicted, "pass": ok}
    out["frame_rule_equals_chunk_rule"] = (
        out["avatar-pro"]["evicted"] == out["avatar-mini"]["evicted"]
    )
    return out


def reuse_check(device: str) -> dict:
    cfg = S.tiny_config("avatar-pro", 3)
    fx = S.random_fixture(cfg, seed=3, device=device)
    inputs = S.random_inputs(cfg, chunks=1, device=device)
    s = S._Session(fx, inputs, Kernels(), S.Ledger("probe"), record_layers=False)
    w, tables = fx.blocks[0], fx.tables[0]
    x = torch.randn(18, cfg.hidden_size, device=device).to(torch.bfloat16)
    audio, refs_obj = inputs.audio[1], inputs.references[1]
    assert refs_obj is not None
    refs = s._ref_tokens(refs_obj)
    caption = inputs.prompts[0]
    pos = S.avatar_positions(
        cfg,
        frames=3,
        grid=inputs.grid,
        past_frames=0,
        past_audio=0,
        audio_tokens=len(audio),
        reference_grids=refs_obj.grids,
        device=device,
    )
    ok = []
    for step in range(len(cfg.numerics.timesteps)):
        a = pro_avatar_block(cfg, w, 0, tables, x, audio, refs, caption, step, pos, ())
        b = pro_avatar_block(
            cfg,
            w,
            0,
            tables,
            x,
            audio,
            refs,
            None,
            step,
            pos._replace(references=None),
            (),
            caption_kv=a.caption_kv,
            reference_kv=a.reference_kv,
        )
        ok.append(torch.equal(a.video, b.video) and torch.equal(a.audio, b.audio))
    return {"pro_caption_reference_reuse_bitwise_per_step": ok, "pass": all(ok)}


def commit_and_history(device: str, strict: bool) -> dict:
    out = {}
    for variant in ("avatar-pro", "avatar-mini"):
        cfg = S.tiny_config(variant, 2)
        fx = S.random_fixture(cfg, seed=1, device=device)
        inputs = S.random_inputs(
            cfg, chunks=9, prompt_changes=(4,), reference_changes=(7,), device=device
        )
        k = (
            Kernels(joint_attention=JointAttention.for_numerics(cfg.numerics, backend="fa4"))
            if strict
            else Kernels()
        )
        ro = S.rollout(fx, inputs, kernels=k, keep=True, record_layers=False)
        # rebuild every chunk's committed KV from the committed latents alone
        rebuilt = S.Ledger("rebuild")
        with torch.no_grad():
            s = S._Session(fx, inputs, k, rebuilt, record_layers=False)
            for tr in ro.trace:
                s.recompute_prefix_chunk(tr)
        keys = [e.key for e in ro.ledger.entries if e.key.stream == "kv"]
        # the rebuild draws no noise: compare KV digests only
        kv_only = S.Ledger(ro.ledger.label, entries=ro.ledger.entries)
        report = S.gate_report(kv_only, rebuilt, keys=keys)
        out[variant] = {
            "commit_steps": [t.commit_step for t in ro.trace],
            "expected_commit_steps": [0, 0] + [1] * (inputs.num_chunks - 2),
            "evicted": ro.evicted,
            "kept": list(s.cache.kept_chunks),
            "history_frames": s.cache.past_frames,
            "kv_rebuild": report,
        }
        out[variant]["pass"] = (
            report["pass"]
            and out[variant]["commit_steps"] == out[variant]["expected_commit_steps"]
            and ro.evicted == [2, 3, 4]
            and s.cache.evicted == ro.evicted
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-strict", action="store_true")
    args = ap.parse_args()
    device = "cuda"
    t0 = time.time()
    report: dict = {
        "gate": "vidu_s3.block_causal_kv_cache (RFC #1015 row 13)",
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "eviction": eviction_tables(),
        "reuse": reuse_check(device),
        "golden": commit_and_history(device, strict=False),
    }
    if not args.no_strict:
        report["strict"] = commit_and_history(device, strict=True)
    report["seconds"] = round(time.time() - t0, 1)
    parts = [report["eviction"][v]["pass"] for v in NUMERICS] + [
        report["eviction"]["frame_rule_equals_chunk_rule"],
        report["reuse"]["pass"],
    ]
    for arm in ("golden", "strict"):
        if arm in report:
            parts += [report[arm][v]["pass"] for v in ("avatar-pro", "avatar-mini")]
    report["pass"] = all(parts)
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True)
    print(json.dumps({"pass": report["pass"], "seconds": report["seconds"]}))


if __name__ == "__main__":
    main()
