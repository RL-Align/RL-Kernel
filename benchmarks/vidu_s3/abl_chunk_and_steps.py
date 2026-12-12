# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 50 ablation ``abl_chunk_and_steps``: chunk length and denoising-step table.

usage: python benchmarks/vidu_s3/abl_chunk_and_steps.py --out row50.json
           [--quick] [--device cuda|cpu]

Released settings: Avatar chunk 3 frames with the 3-step table ``[0, .75, .953125, 1]``;
Editing chunk 1 with the 2-step table ``[0, .75, 1]``. Every arm denoises the same frames
from the same per-frame noise stream (``_ablation_stream``) on the 2-layer tiny Avatar
fixtures (Pro and Mini, golden eager kernels, random weights shared by all arms).

* ``step_table``: released Avatar 3-step, the Editing 2-step table, 1-step ``[0, 1]``,
  uniform 4 / 6 / 8-step tables. Drift of the final latent from the released Avatar table
  and from the 8-step table (the finest one, a stand-in for the continuous-time limit of
  the random-weight flow); first-evaluation velocities (t = 1) must be identical across
  tables, which is also reported. The Euler step sizes and the committed step of every
  table are listed. The noise ledger of every arm is compared with the released one: the
  draws must be identical (the table only changes how the noise is integrated);
* ``chunk_length``: chunk in {1, 2, 3, 4, 6} frames with sink = head + one chunk and
  cache = head + six chunks (3 gives the released 4 / 19), 24 body frames. Drift of the
  whole body latent and per frame from chunk 3.

The trajectory comparison reuses the row 26 ledger (``Ledger`` entries of every velocity and
latent plus the noise draws).

Acceptance: deterministic output (repeat runs give one digest), not a bitwise gate.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))


from benchmarks.vidu_s3 import _ablation as A  # noqa: E402
from benchmarks.vidu_s3 import _ablation_stream as AS  # noqa: E402
from rl_engine.models.vidu_s3 import streaming as S  # noqa: E402
from rl_engine.validation.models.vidu_s3_trajectory import noise_drift  # noqa: E402

VARIANTS = ("avatar-pro", "avatar-mini")
AVATAR_3 = (0.0, 0.75, 0.953125, 1.0)
EDITING_2 = (0.0, 0.75, 1.0)
CHUNKS = (1, 2, 3, 4, 6)


def uniform(n: int) -> tuple[float, ...]:
    return tuple(i / n for i in range(n + 1))


TABLES = {
    "avatar_3step": AVATAR_3,
    "editing_2step": EDITING_2,
    "one_step": (0.0, 1.0),
    "uniform_4": uniform(4),
    "uniform_6": uniform(6),
    "uniform_8": uniform(8),
}

NOT_CLAIMED = [
    "Tiny random-weight fixtures with golden eager kernels: drift sizes show sensitivity of the "
    "numerics, not video quality; no claim that a table or chunk length is better or worse.",
    "Few-step tables are the released ones only because the released weights were distilled for "
    "them; random weights have no such tuning, so 'drift from the 8-step table' is a "
    "discretisation-error proxy, not a quality metric.",
    "The Editing table is run through the Avatar fixtures (there is no strict Editing forward): "
    "it tests the 2-step table, not Editing's conditioning or its 1 / 7 cache.",
    "Chunk length changes the audio / noise slicing and the cache geometry together; sink and "
    "cache are scaled with the chunk (head + one chunk, head + six chunks), other scalings "
    "were not run.",
    "Free-running drift compounds through the KV cache; per-chunk numbers are not independent.",
]

DEVICE = "cpu"


def _arm(variant: str, table: tuple[float, ...] | None, chunk: int, si_cache: dict, n_frames: int):
    sink, cache = AS.geometry_for_chunk(chunk)
    cfg = AS.make_cfg(variant, 2, sink=sink, cache=cache, chunk=chunk, timesteps=table)
    fx = S.random_fixture(cfg, seed=2, device=DEVICE)
    if chunk not in si_cache:
        si_cache[chunk] = AS.make_inputs(
            cfg, body_frames=n_frames, chunk=chunk, seed=1, device=DEVICE
        )
    return cfg, fx, si_cache[chunk]


def step_tables(variant: str, quick: bool) -> dict:
    n_frames = 12 if quick else 24
    cache: dict = {}
    results = {}
    for name, table in TABLES.items():
        cfg, fx, si = _arm(variant, table, 3, cache, n_frames)
        results[name] = AS.stream(fx, si)
    ref, fine = results["avatar_3step"], results["uniform_8"]
    out: dict = {}
    for name, res in results.items():
        table = TABLES[name]
        nchunks = len(res.latents) - 1
        vel = [
            A.rel_l2(AS.first_velocity(res, c), AS.first_velocity(ref, c))
            for c in range(1, nchunks + 1)
        ]
        lat_ref = [A.rel_l2(res.latents[c], ref.latents[c]) for c in range(1, nchunks + 1)]
        lat_fine = [A.rel_l2(res.latents[c], fine.latents[c]) for c in range(1, nchunks + 1)]
        out[name] = {
            "timesteps": list(table),
            "euler_dt": [table[s - 1] - table[s] for s in range(len(table) - 1, 0, -1)],
            "evaluations_per_chunk": len(table) - 1,
            "committed_step_input_t": table[1],
            "first_velocity_identical_to_released_table": all(v == 0 for v in vel[:1]),
            "first_chunk_velocity_rel_l2": vel[0],
            "noise_draws_identical_to_released": noise_drift(ref.ledger, res.ledger) is None,
            "latent_rel_l2_vs_released_table": {
                "first_chunk": lat_ref[0],
                "final_chunk": lat_ref[-1],
                "mean": sum(lat_ref) / len(lat_ref),
            },
            "latent_rel_l2_vs_uniform_8": {
                "first_chunk": lat_fine[0],
                "final_chunk": lat_fine[-1],
                "mean": sum(lat_fine) / len(lat_fine),
            },
            "per_chunk_latent_rel_l2_vs_uniform_8": lat_fine,
            "evicted_chunks": res.evicted,
        }
    return out


def chunk_lengths(variant: str, quick: bool) -> dict:
    n_frames = 12 if quick else 24
    chunks = (1, 3, 4) if quick else CHUNKS
    cache: dict = {}
    runs = {}
    for c in chunks:
        cfg, fx, si = _arm(variant, None, c, cache, n_frames)
        runs[c] = (cfg, AS.stream(fx, si))
    ref = runs[3][1].body_latent()
    h, w = 2, 3
    out = {}
    for c, (cfg, res) in runs.items():
        body = res.body_latent()
        per_frame = [
            A.rel_l2(body[f * h * w : (f + 1) * h * w], ref[f * h * w : (f + 1) * h * w])
            for f in range(n_frames)
        ]
        out[f"chunk={c}"] = {
            "sink": cfg.numerics.sink_frames,
            "cache": cfg.numerics.cache_frames,
            "body_chunks": len(res.latents) - 1,
            "evicted_chunks": res.evicted,
            "latent_rel_l2_vs_chunk3": A.rel_l2(body, ref),
            "max_abs_vs_chunk3": A.max_abs(body, ref),
            "first_frame_rel_l2": per_frame[0],
            "last_frame_rel_l2": per_frame[-1],
            "per_frame_rel_l2": per_frame,
        }
    return out


def measure(args) -> dict:
    global DEVICE
    DEVICE = args.device
    res: dict = {
        "released": {
            "avatar": {"chunk": 3, "table": list(AVATAR_3)},
            "editing": {"chunk": 1, "table": list(EDITING_2)},
        }
    }
    res["step_table"] = {v: step_tables(v, args.quick) for v in VARIANTS}
    res["chunk_length"] = {v: chunk_lengths(v, args.quick) for v in VARIANTS}
    return res


def tables(res: dict) -> str:
    lines = []
    for v, sec in res["step_table"].items():
        rows = [
            [
                k,
                d["evaluations_per_chunk"],
                d["first_chunk_velocity_rel_l2"],
                d["latent_rel_l2_vs_released_table"]["mean"],
                d["latent_rel_l2_vs_uniform_8"]["mean"],
                d["latent_rel_l2_vs_uniform_8"]["final_chunk"],
                d["noise_draws_identical_to_released"],
            ]
            for k, d in sec.items()
        ]
        lines.append(
            f"\n### {v}: step table (24 frames, chunk 3)\n"
            + A.md_table(
                [
                    "table",
                    "evals",
                    "chunk1 vel relL2",
                    "latent relL2 vs 3-step (mean)",
                    "vs 8-step (mean)",
                    "vs 8-step (last)",
                    "same noise",
                ],
                rows,
            )
        )
    for v, sec in res["chunk_length"].items():
        rows = [
            [
                k,
                d["sink"],
                d["cache"],
                d["body_chunks"],
                d["latent_rel_l2_vs_chunk3"],
                d["first_frame_rel_l2"],
                d["last_frame_rel_l2"],
            ]
            for k, d in sec.items()
        ]
        lines.append(
            f"\n### {v}: chunk length vs chunk 3\n"
            + A.md_table(
                [
                    "arm",
                    "sink",
                    "cache",
                    "chunks",
                    "body relL2",
                    "frame0 relL2",
                    "last frame relL2",
                ],
                rows,
            )
        )
    return "\n".join(lines)


def main() -> int:
    args = A.base_parser(__doc__).parse_args()
    return A.run(
        50,
        "abl_chunk_and_steps",
        lambda: measure(args),
        args=args,
        not_claimed=NOT_CLAIMED,
        tables=tables,
    )


if __name__ == "__main__":
    raise SystemExit(main())
