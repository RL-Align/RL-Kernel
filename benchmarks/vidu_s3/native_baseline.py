# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 40: native engine baseline, the released offline CLI plus a recorder.

Runs the released ``shengshu-ai/Vidu-S3`` offline CLI (``engine.apps.offline_inference``)
unchanged on four GPUs and records, around it, what the RFC asks for:

* **native trajectories**: one ledger entry per backbone chunk output, per refiner window
  output, per decoded frame window, plus the conditioning tensors that feed the backbone
  (source latent, audio, captions). Entries are ``sha256`` of the tensor bytes plus dtype /
  shape (the row 26 ledger, ``rl_engine.validation.models.vidu_s3_trajectory``). Digests of
  real-weight outputs stay in ``<run>/private/`` and are never collected.
* **latency per chunk**: ``torch.cuda.synchronize``-bracketed wall time of every
  ``model.infer`` call (backbone chunk, refiner window) and of every VAE decode window, per rank.
* **versioned logs**: upstream code revision (fail closed), export manifests, library
  versions, GPU class and compute capability, the attention path the released code takes on
  this GPU, the exact CLI arguments, and the upstream per-run report.

The upstream source is **not** copied, patched on disk or imported by the repo's tests: the
recorder wraps three names in ``engine.apps.validate_transformers`` at run time. The upstream
checkout and the model root are read-only inputs given on the command line.

Subcommands::

    native_baseline.py run     --upstream U --model-root M --out RUN [--repeat N]
                               -- <offline CLI args>
    native_baseline.py compare RUN_A RUN_B --out compare.json
    native_baseline.py worker  -- <validate_transformers args>        (internal, under torchrun)

``run`` needs the upstream environment (CPython 3.14, torch 2.11.0+cu130, the pinned
SageAttention and FlashAttention wheels); it imports only the standard library and, in the
worker, ``torch``. ``compare`` and the summary code are pure Python.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

SCHEMA = "vidu_s3.native_baseline.v1"
UPSTREAM_CODE_REVISION = "8bbc0e7fa769264212d85b4ab2eb1d3572b6bf85"
UPSTREAM_WEIGHTS_REVISION = "7c4b7ba85b3d9fad8e88eb46010ab4bd595ecaf6"
HERE = Path(__file__).resolve()
REPO = HERE.parents[2]
WARMUP_CALLS = 2
WORLD = 4  # the released offline CLI hard-requires exactly four ranks
# video per backbone chunk at the released 24 fps: 12 frames (Avatar), 4 frames (Editing)
CHUNK_SECONDS = {"avatar": 12 / 24, "editing": 4 / 24}


# ---------------------------------------------------------------------------------------------
# pure helpers (CPU-testable)
# ---------------------------------------------------------------------------------------------
def percentile(values: list[float], q: float) -> float:
    """Linear-interpolated percentile, ``q`` in [0, 100]."""
    if not values:
        raise ValueError("percentile of an empty list")
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q / 100.0
    lo, hi = math.floor(pos), math.ceil(pos)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def latency_summary(seconds: list[float]) -> dict[str, float | int]:
    """Summary of a per-call latency series (all in seconds)."""
    if not seconds:
        return {"count": 0}
    return {
        "count": len(seconds),
        "mean": sum(seconds) / len(seconds),
        "p50": percentile(seconds, 50),
        "p90": percentile(seconds, 90),
        "p99": percentile(seconds, 99),
        "max": max(seconds),
        "min": min(seconds),
        "total": sum(seconds),
    }


def per_chunk_max_over_ranks(rank_series: list[list[float]]) -> list[float]:
    """The step is done when the slowest rank is done: element-wise max over ranks."""
    if not rank_series:
        return []
    n = len(rank_series[0])
    if any(len(s) != n for s in rank_series):
        raise ValueError(
            "ranks recorded a different number of calls: " + str([len(s) for s in rank_series])
        )
    return [max(s[i] for s in rank_series) for i in range(n)]


def entry_key(e: dict[str, Any]) -> tuple:
    k = e["key"]
    return (k["chunk"], k["step"], k["layer"], k["stream"], k["name"])


def compare_ledgers(a: list[dict[str, Any]], b: list[dict[str, Any]]) -> dict[str, Any]:
    """Entry-by-entry comparison of two ledgers (lists of ``Entry`` dicts); order = ``a``.

    Two empty ledgers are not equal: a run that recorded nothing must not pass.
    """
    index_b: dict[tuple, dict[str, Any]] = {}
    for e in b:
        key = entry_key(e)
        if key in index_b:
            raise ValueError(f"duplicate ledger key {key}")
        index_b[key] = e
    seen: set[tuple] = set()
    compared = equal = 0
    first_drift: dict[str, Any] | None = None
    by_name: dict[str, list[int]] = {}
    for e in a:
        key = entry_key(e)
        if key in seen:
            raise ValueError(f"duplicate ledger key {key}")
        seen.add(key)
        other = index_b.get(key)
        compared += 1
        counts = by_name.setdefault(key[4], [0, 0])
        counts[0] += 1
        if other is None:
            reason = "missing in candidate"
        elif (e["dtype"], list(e["shape"])) != (other["dtype"], list(other["shape"])):
            reason = "layout differs"
        elif e["digest"] != other["digest"]:
            reason = "bytes differ"
        else:
            equal += 1
            counts[1] += 1
            continue
        if first_drift is None:
            first_drift = {
                "chunk": key[0],
                "step": key[1],
                "layer": key[2],
                "stream": key[3],
                "name": key[4],
                "reason": reason,
            }
    extra = [k for k in index_b if k not in seen]
    return {
        "compared": compared,
        "equal": equal,
        "extra_in_candidate": len(extra),
        "first_drift": first_drift,
        "by_name": {n: {"compared": c, "equal": q} for n, (c, q) in sorted(by_name.items())},
        "bitwise_equal": compared > 0 and first_drift is None and not extra,
    }


def attention_path(capability: tuple[int, int]) -> str:
    """Which attention kernel the released code takes (engine/transformer/modules/attention.py)."""
    if capability == (9, 0):
        return "sageattn_qk_int8_pv_fp8_cuda_sm90"
    if capability in ((8, 9), (12, 0), (12, 1)):
        return "sageattn_qk_int8_pv_fp8_cuda"
    if capability in ((10, 0), (10, 3)):
        return "flash_attn_func (BF16, causal=False)"
    return "unsupported"


def merge_consistency(ranks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per engine call, the worst RL-Kernel vs native attention distance over ranks."""
    merged: dict[tuple[str, int], dict[str, Any]] = {}
    for r in ranks:
        for row in r["arm"]["attention"]["per_engine_call"]:
            if "max_abs" not in row:
                continue
            m = merged.setdefault(
                (row["role"], row["index"]),
                {
                    "role": row["role"],
                    "index": row["index"],
                    "calls": 0,
                    "max_abs": 0.0,
                    "max_rel_l2": 0.0,
                    "mean_rel_l2": 0.0,
                    "mean_equal_fraction": 1.0,
                },
            )
            m["calls"] += row["calls"]
            m["max_abs"] = max(m["max_abs"], row["max_abs"])
            m["max_rel_l2"] = max(m["max_rel_l2"], row["max_rel_l2"])
            m["mean_rel_l2"] = max(m["mean_rel_l2"], row["mean_rel_l2"])
            m["mean_equal_fraction"] = min(m["mean_equal_fraction"], row["mean_equal_fraction"])
    return [merged[k] for k in sorted(merged)]


def summarize_strict(ranks: list[dict[str, Any]]) -> dict[str, Any]:
    """Call counts, distances, operator times and the audit of the row 55 strict arm."""
    mod = _load_file("_vs3_strict_arm", HERE.parent / "native_strict_arm.py")
    audits = [r["audit"] for r in ranks if r.get("audit")]
    return {
        "mode": ranks[0]["mode"],
        "calls_per_rank": [r["calls"] for r in ranks],
        "kernels": ranks[0]["kernels"],
        "distances": mod.merge_distances(ranks),
        "operator_ms": mod.merge_operator_ms(ranks, WARMUP_CALLS),
        "audit": {
            "ranks": len(audits),
            "outside_sites": audits[0]["outside_sites"] if audits else {},
            "not_allowed": sorted({n for a in audits for n in a["not_allowed"]}),
        },
    }


def summarize_run(run: Path) -> dict[str, Any]:
    """Public report of one finished run directory (no digests, no paths)."""
    ranks = [json.loads((run / f"chunk_log-rank{r}.json").read_text()) for r in range(WORLD)]
    out: dict[str, Any] = {"schema": SCHEMA, "ranks": WORLD}
    meta = json.loads((run / "private" / "run_meta.json").read_text())
    out["config"] = meta["config"]
    out["env"] = ranks[0]["env"]
    series: dict[str, list[list[float]]] = {}
    for role in ("backbone", "refiner", "decode"):
        series[role] = [[c["seconds"] for c in r["calls"] if c["role"] == role] for r in ranks]
    lat: dict[str, Any] = {}
    for role, rank_series in series.items():
        # a role that only some ranks recorded fails in per_chunk_max_over_ranks
        if not any(rank_series):
            continue
        step = per_chunk_max_over_ranks(rank_series)
        lat[role] = {
            "per_call_seconds": step,
            "all": latency_summary(step),
            "after_first": latency_summary(step[1:]),
            # chunks 0-1 carry prefill, kernel JIT and cuDNN / cuBLAS warm-up;
            # the steady rate is from chunk 2
            "steady": latency_summary(step[WARMUP_CALLS:]),
            "per_rank_total_seconds": [sum(s) for s in rank_series],
        }
    out["latency"] = lat
    chunk_seconds = CHUNK_SECONDS[meta["config"]["task"]]
    if "backbone" in lat and lat["backbone"]["steady"].get("count"):
        p50 = lat["backbone"]["steady"]["p50"]
        out["realtime"] = {
            "chunk_seconds_of_video": chunk_seconds,
            "backbone_p50_seconds": p50,
            "backbone_p50_over_chunk": p50 / chunk_seconds,
            "backbone_keeps_up": p50 <= chunk_seconds,
            "note": (
                "backbone only, four-way context parallel in the offline harness; "
                "refiner and decode are not overlapped here"
            ),
        }
    arm = ranks[0].get("arm", {"name": "native", "shadow": False, "patched": [], "attention": None})
    out["arm"] = {
        "name": arm["name"],
        "backend": arm.get("backend", "native"),
        "shadow": arm["shadow"],
        "patched": arm["patched"],
    }
    if arm.get("strict"):
        out["arm"]["strict"] = summarize_strict([r["arm"]["strict"] for r in ranks])
    if arm.get("attention"):
        out["arm"]["attention_calls_per_rank"] = [
            r["arm"]["attention"]["calls"] for r in ranks if r.get("arm", {}).get("attention")
        ]
        if arm["shadow"]:
            out["arm"]["consistency"] = merge_consistency(ranks)
    out["outputs"] = ranks[0]["outputs"]
    out["finite"] = all(r["all_finite"] for r in ranks)
    up = json.loads((run / "private" / "upstream_report.json").read_text())
    out["upstream"] = {
        "status": up["status"],
        "seconds_after_process_group_init": up["seconds_after_process_group_init"],
        "stages": [
            {k: s[k] for k in ("name", "seconds", "peak_allocated_bytes", "peak_reserved_bytes")}
            for s in up["ranks"][0]["stages"]
        ],
        "libraries": up["ranks"][0]["libraries"],
        "checkpoints": [
            {
                "role": role,
                "kind": c.get("kind"),
                "task": c.get("task"),
                "gemm_backend": c.get("gemm_backend"),
                "quantization": c.get("quantization"),
                "source_header_sha256": c.get("source_header_sha256"),
                "tensors": c.get("tensors"),
                "shards": len(c.get("shards", [])),
            }
            for role, c in up["checkpoints"].items()
        ],
        "media": {
            "streams": up["media"]["probe"]["streams"],
            "format": {k: v for k, v in up["media"]["probe"]["format"].items() if k != "filename"},
            "generated_frame_mean_abs_delta": up["media"]["generated_frame_mean_abs_delta"],
        },
    }
    return out


# ---------------------------------------------------------------------------------------------
# worker (runs inside torchrun, on every rank)
# ---------------------------------------------------------------------------------------------
def _load_file(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_ledger_module():
    return _load_file(
        "_vs3_trajectory", REPO / "rl_engine" / "validation" / "models" / "vidu_s3_trajectory.py"
    )


class _Strict:
    """The row 55 strict arm of one rank (or, with ``native``, the same call sites timed)."""

    def __init__(self, arm: str, shadow: bool, profile: bool) -> None:
        import site
        from types import SimpleNamespace

        from engine.transformer.models import dense_backbone, moe_backbone
        from engine.transformer.modules import dense, layers, moe

        self.mod = _load_file("_vs3_strict_arm", HERE.parent / "native_strict_arm.py")
        self.engine = SimpleNamespace(
            dense=dense,
            moe=moe,
            layers=layers,
            dense_backbone=dense_backbone,
            moe_backbone=moe_backbone,
        )
        self.is_strict = arm == "strict"
        if self.is_strict:
            # FA4 needs packages the engine's environment lacks. addsitedir appends, so
            # nothing the engine already has is shadowed.
            if overlay := os.environ.get("VS3_OVERLAY"):
                site.addsitedir(overlay)
            sys.path.append(str(REPO))
        mode = "shadow" if shadow else ("strict" if self.is_strict else "native")
        self.arm = self.mod.Arm(mode=mode, timed=profile)
        self.audit = self.mod.Audit(self.arm) if shadow else None
        self.eager_editing = shadow or profile

    def install(self, model) -> list[str]:
        moe = any(isinstance(m, self.engine.moe.MoE) for m in model.modules())
        kernels = self.mod.rl_engine_kernels(moe=moe) if self.is_strict else None
        if self.eager_editing:
            self.mod.disable_editing_graph(self.engine.dense_backbone)
            self.mod.disable_editing_graph(self.engine.moe_backbone)
        return self.mod.install(model, self.engine, self.arm, kernels)

    def audited(self, role: str):
        on = self.audit is not None and role == "backbone"
        return self.audit if on else contextlib.nullcontext()

    def report(self) -> dict[str, Any]:
        kernels = None
        if self.is_strict:
            from rl_engine.backends.cuda.vidu_s3 import dense_mlp
            from rl_engine.models.vidu_s3.joint_attention import readback

            kernels = {"attention": readback(), **dense_mlp.contract("tma")}
        return {
            **self.arm.report(),
            "kernels": kernels,
            "audit": None if self.audit is None else self.audit.report(),
        }


def _strict_setup(arm: str, shadow: bool, profile: bool) -> _Strict | None:
    if arm == "strict" or (arm == "native" and profile):
        return _Strict(arm, shadow, profile)
    return None


def worker(vt_args: list[str]) -> None:
    import torch
    import torch.distributed as dist

    upstream = Path(os.environ["VS3_UPSTREAM"]).resolve()
    sys.path.insert(0, str(upstream))
    os.chdir(upstream)
    private = Path(os.environ["VS3_PRIVATE"])
    traj = _load_ledger_module()
    ledger = traj.Ledger(label=os.environ.get("VS3_LABEL", "native"))
    calls: list[dict[str, Any]] = []
    counters: dict[str, int] = {}
    finite = {"ok": True}

    from engine.apps import validate_transformers as vt
    from engine.video_vae.wvae.wvae_processor import WVAEProcessor

    arm = os.environ.get("VS3_ARM", "native")
    shadow = os.environ.get("VS3_SHADOW") == "1"
    keep_dir = Path(os.environ["VS3_KEEP_DIR"]) if os.environ.get("VS3_KEEP_DIR") else None
    backend_name = "none"
    arm_stats = None
    arm_patched: list[str] = []
    if arm == "rlkernel":
        # RFC #1015 row 55: RL-Kernel golden attention at the engine's attention call sites
        from engine.transformer.modules import dense as _dense
        from engine.transformer.modules import moe as _moe

        arm_mod = _load_file("_vs3_arm", HERE.parent / "native_rlkernel_arm.py")
        ops_mod = _load_file("_vs3_ops", REPO / "rl_engine" / "reference" / "vidu_s3" / "ops.py")
        torch.backends.cuda.matmul.allow_tf32 = False  # the arm states fp32 score and softmax math
        arm_stats = arm_mod.ArmStats()
        backend_name = os.environ.get("VS3_BACKEND", "golden")
        if backend_name not in arm_mod.BACKENDS:
            raise SystemExit(f"unknown attention backend {backend_name!r}")
        backend = ops_mod.attention if backend_name == "golden" else arm_mod.sage_ref_attention
        arm_patched = arm_mod.install([_dense, _moe], backend, arm_stats, shadow=shadow)
    elif arm not in ("native", "strict"):
        raise SystemExit(f"unknown arm {arm!r}")
    strict = _strict_setup(arm, shadow, os.environ.get("VS3_PROFILE") == "1")

    def sync() -> None:
        torch.cuda.synchronize()

    def record(t, *, chunk: int, stream: str, name: str) -> None:
        if not bool(torch.isfinite(t.float()).all().item()):
            finite["ok"] = False
        ledger.record(t, chunk=chunk, stream=stream, name=name)

    class Timed:
        """Proxy: time and ledger ``infer``; everything else passes through."""

        def __init__(self, model, role: str):
            self._m, self._role = model, role

        def infer(self, request):
            i = counters.get(self._role, 0)
            counters[self._role] = i + 1
            if arm_stats is not None:
                arm_stats.current = (self._role, i)
            if strict is not None:
                strict.arm.current = (self._role, i)
            sync()
            t0 = time.perf_counter()
            with strict.audited(self._role) if strict is not None else contextlib.nullcontext():
                out = self._m.infer(request)
            sync()
            dt = time.perf_counter() - t0
            calls.append({"role": self._role, "index": i, "seconds": dt})
            record(out.video_latent, chunk=i, stream="video", name=f"{self._role}_latent")
            if keep_dir is not None and int(os.environ.get("RANK", "0")) == 0:
                torch.save(out.video_latent.detach().cpu(), keep_dir / f"{self._role}_{i}.pt")
            return out

        def __getattr__(self, name):
            return getattr(self._m, name)

    orig_build = vt.build_vidu_s3_model

    def build(options, task):
        model, role = orig_build(options, task=task), options.get("role", "backbone")
        if strict is not None and role == "backbone":
            arm_patched.extend(strict.install(model))
        return Timed(model, role)

    vt.build_vidu_s3_model = build

    orig_gen = vt.generate_low_res

    def generate_low_res(args, data, device, report):
        # conditioning that feeds the backbone: lets a replay prove it started from the same inputs
        for key in ("source_latent", "hr_reference", "audio_ref", "speech_cond"):
            val = data.get(key)
            if isinstance(val, torch.Tensor):
                record(val, chunk=-1, stream="cond", name=key)
        for i, cap in enumerate(data["captions"]):
            record(cap["hidden"], chunk=i, stream="caption", name="hidden")
            record(cap["mask"], chunk=i, stream="caption", name="mask")
        return orig_gen(args, data, device, report)

    vt.generate_low_res = generate_low_res

    orig_decode = WVAEProcessor.streaming_decode_chunk

    def decode(self, *a, **k):
        i = counters.get("decode", 0)
        counters["decode"] = i + 1
        sync()
        t0 = time.perf_counter()
        frames = orig_decode(self, *a, **k)
        sync()
        calls.append({"role": "decode", "index": i, "seconds": time.perf_counter() - t0})
        record(frames, chunk=i, stream="pixels", name="decoded_frames")
        if keep_dir is not None and int(os.environ.get("RANK", "0")) == 0:
            torch.save(frames.detach().cpu(), keep_dir / f"decode_{i}.pt")
        return frames

    WVAEProcessor.streaming_decode_chunk = decode

    sys.argv = ["validate_transformers", *vt_args]
    try:
        vt.main()
    finally:
        rank = int(os.environ.get("RANK", "0"))
        cap = torch.cuda.get_device_capability()
        outputs: dict[str, dict[str, Any]] = {role: {"calls": counters[role]} for role in counters}
        for e in ledger.entries:
            if e.key.name in ("backbone_latent", "refiner_latent", "decoded_frames"):
                outputs.setdefault(e.key.name, {"dtype": e.dtype, "shape": list(e.shape)})
        import importlib.metadata as md

        def ver(name: str) -> str:
            try:
                return md.version(name)
            except md.PackageNotFoundError:
                return "missing"

        (Path(os.environ["VS3_RUN"]) / f"chunk_log-rank{rank}.json").write_text(
            json.dumps(
                {
                    "rank": rank,
                    "calls": calls,
                    "all_finite": finite["ok"],
                    "outputs": outputs,
                    "arm": {
                        "name": arm,
                        "backend": backend_name if arm == "rlkernel" else "native",
                        "shadow": shadow,
                        "patched": arm_patched,
                        "attention": None if arm_stats is None else arm_stats.report(),
                        "strict": None if strict is None else strict.report(),
                    },
                    "env": {
                        "torch": torch.__version__,
                        "cuda": torch.version.cuda,
                        "gpu": torch.cuda.get_device_name(),
                        "capability": list(cap),
                        "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
                        "attention_path": {
                            "native": attention_path(cap),
                            "rlkernel": "rl_engine golden attention (fp32 math, non-causal)",
                            "strict": "rl_engine strict FlashAttention-4 (BF16, non-causal)",
                        }[arm],
                        **{
                            n: ver(n)
                            for n in (
                                "triton",
                                "sageattention",
                                "flash-attn",
                                "transformers",
                                "safetensors",
                            )
                        },
                    },
                },
                indent=1,
            )
            + "\n"
        )
        (private / f"ledger-rank{rank}.json").write_text(json.dumps(ledger.to_json()) + "\n")
        if dist.is_initialized():
            pass  # upstream main() destroys the group itself


# ---------------------------------------------------------------------------------------------
# launcher
# ---------------------------------------------------------------------------------------------
class _Captured(Exception):
    pass


def released_command(upstream: Path, cli_args: list[str]) -> list[str]:
    """Run the released ``offline_inference.main`` up to its ``os.execv``; return that command."""
    sys.path.insert(0, str(upstream))
    os.chdir(upstream)
    from engine.apps import offline_inference as oi

    captured: dict[str, list[str]] = {}

    def fake_execv(path, argv):
        captured["argv"] = [str(v) for v in argv]
        raise _Captured

    real = os.execv
    os.execv = fake_execv
    sys.argv = ["offline_inference", *cli_args]
    try:
        try:
            oi.main()
        except _Captured:
            pass
    finally:
        os.execv = real
    if "argv" not in captured:
        raise SystemExit("offline CLI returned without launching (check-only / download-only?)")
    return captured["argv"]


def upstream_revision(upstream: Path) -> str:
    return subprocess.check_output(
        ["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True
    ).strip()


def run(args: argparse.Namespace, cli_args: list[str]) -> int:
    if args.repeat < 1:
        print(f"--repeat must be at least 1, got {args.repeat}", file=sys.stderr)
        return 2
    upstream = Path(args.upstream).resolve()
    rev = upstream_revision(upstream)
    if rev != UPSTREAM_CODE_REVISION:
        print(f"upstream is at {rev}, expected {UPSTREAM_CODE_REVISION}", file=sys.stderr)
        return 5
    model_root = Path(args.model_root).resolve()
    run_dir = Path(args.out).resolve()
    if run_dir.exists():
        print(f"{run_dir} exists", file=sys.stderr)
        return 4
    task = cli_args[0] if cli_args and cli_args[0] in ("avatar", "editing") else None
    if task is None:
        print("first CLI argument must be avatar or editing", file=sys.stderr)
        return 2
    private = run_dir / "private"
    private.mkdir(parents=True)
    exit_code = 0
    for rep in range(args.repeat):
        sub = run_dir / f"rep{rep}"
        (sub / "private").mkdir(parents=True)
        cli = [
            *cli_args,
            "--model-root",
            str(model_root),
            "--output",
            str(sub / "private" / "out.mp4"),
        ]
        # Re-run the released CLI parser for every repeat so its argument handling is the real one.
        cmd = _spawn_command(upstream, cli)
        if args.backbone_gemm_backend:
            cmd += ["--backbone-gemm-backend", args.backbone_gemm_backend]
        keep = sub / "private" / "latents"
        if args.keep_latents:
            keep.mkdir(parents=True)
        env = dict(
            os.environ,
            VS3_UPSTREAM=str(upstream),
            VS3_PRIVATE=str(sub / "private"),
            VS3_RUN=str(sub),
            VS3_LABEL=f"{args.arm}-rep{rep}",
            VS3_ARM=args.arm,
            VS3_SHADOW="1" if args.shadow else "0",
            VS3_PROFILE="1" if args.profile else "0",
            VS3_OVERLAY=str(Path(args.overlay).resolve()) if args.overlay else "",
            VS3_BACKEND=args.backend,
            **({"VS3_KEEP_DIR": str(keep)} if args.keep_latents else {}),
            PYTHONPATH=str(upstream),
        )
        meta = {
            "config": {
                "task": task,
                "variant": _flag(cli_args, "--variant", "pro"),
                "duration": _flag(cli_args, "--duration", None),
                "seed": spawned_seed(cmd),
                "arm": args.arm,
                "backend": args.backend,
                "shadow": args.shadow,
                "profile": args.profile,
                "backbone_gemm_backend": args.backbone_gemm_backend or "released default",
                "repeat_index": rep,
                "repeat": args.repeat,
                "upstream_code_revision": rev,
                # the pin this recorder was written for; model_root is not hashed here
                # (the engine's source_header_sha256 per checkpoint is in the report)
                "pinned_weights_revision": UPSTREAM_WEIGHTS_REVISION,
                "released_cli_args": redact_args(cli_args),
                "inputs": "official bundled example" if _uses_example(cli_args) else "custom",
            }
        }
        (sub / "private" / "run_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
        t0 = time.time()
        print(f"[native_baseline] rep {rep}: {' '.join(cmd[:8])} ...", flush=True)
        rc = subprocess.call(cmd, env=env, cwd=str(upstream))
        print(f"[native_baseline] rep {rep}: rc={rc} wall={time.time() - t0:.1f}s", flush=True)
        if rc != 0:
            exit_code = rc
            break
        up = sub / "private" / "out.json"
        (sub / "private" / "upstream_report.json").write_bytes(up.read_bytes())
        report = summarize_run(sub)
        (sub / "native_report.json").write_text(json.dumps(report, indent=1) + "\n")
    if exit_code == 0 and args.repeat > 1:
        cmp = compare_repeats(run_dir, args.repeat)
        (run_dir / "repeat_compare.json").write_text(json.dumps(cmp, indent=1) + "\n")
        print("[native_baseline] repeat bitwise_equal:", cmp["bitwise_equal"], flush=True)
        if not cmp["bitwise_equal"]:
            exit_code = 1
    return exit_code


def spawned_seed(cmd: list[str]) -> int | None:
    """Seed of the command the released CLI builds (that CLI fixes it; it has no seed flag)."""
    seed = _flag(cmd, "--seed", None)
    return None if seed is None else int(seed)


def _flag(args: list[str], name: str, default):
    """Value of ``--name value`` or ``--name=value`` (the last one wins, as in argparse)."""
    value = default
    for i, a in enumerate(args):
        if a == name and i + 1 < len(args):
            value = args[i + 1]
        elif a.startswith(name + "="):
            value = a[len(name) + 1 :]
    return value


def redact_args(cli_args: list[str]) -> list[str]:
    """The CLI arguments with every path value replaced, flags kept."""
    out = []
    for a in cli_args:
        flag, eq, value = a.partition("=")
        if a.startswith("--") and eq:
            out.append(f"{flag}=<path>" if "/" in value else a)
        else:
            out.append("<path>" if "/" in a else a)
    return out


def _uses_example(cli_args: list[str]) -> bool:
    custom = (
        "--image",
        "--audio",
        "--video",
        "--prompt",
        "--prompt-file",
        "--reference-image",
        "--reference-timeline",
    )
    return not any(a in cli_args for a in custom)


def _spawn_command(upstream: Path, cli: list[str]) -> list[str]:
    """Released CLI command with the validate_transformers module swapped for this recorder."""
    helper = subprocess.run(
        [sys.executable, str(HERE), "_command", "--upstream", str(upstream), "--", *cli],
        capture_output=True,
        text=True,
        cwd=str(upstream),
    )
    if helper.returncode != 0:
        sys.stderr.write(helper.stdout + helper.stderr)
        raise SystemExit(helper.returncode)
    cmd = json.loads(helper.stdout.strip().splitlines()[-1])
    i = cmd.index("engine.apps.validate_transformers")
    return [*cmd[: i - 1], str(HERE), "worker", "--", *cmd[i + 1 :]]


def compare_runs(a: Path, b: Path) -> dict[str, Any]:
    result: dict[str, Any] = {"schema": SCHEMA + ".compare", "per_rank": []}
    equal = True
    for r in range(WORLD):
        la = json.loads((a / "private" / f"ledger-rank{r}.json").read_text())
        lb = json.loads((b / "private" / f"ledger-rank{r}.json").read_text())
        cmp = compare_ledgers(la["entries"], lb["entries"])
        result["per_rank"].append({"rank": r, **cmp})
        equal &= cmp["bitwise_equal"]
    result["bitwise_equal"] = equal
    return result


def compare_repeats(run_dir: Path, repeat: int) -> dict[str, Any]:
    """Compare every later repeat with ``rep0``.

    The per-rank detail is that of the first repeat that differs, else of the last one.
    """
    if repeat < 2:
        raise ValueError(f"need at least two repeats to compare, got {repeat}")
    runs = [compare_runs(run_dir / "rep0", run_dir / f"rep{i}") for i in range(1, repeat)]
    equal = [c["bitwise_equal"] for c in runs]
    shown = equal.index(False) if False in equal else len(runs) - 1
    return {
        **runs[shown],
        "detail_of_repeat": shown + 1,
        "equal_to_rep0": {f"rep{i}": e for i, e in enumerate(equal, 1)},
        "bitwise_equal": all(equal),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--upstream", required=True)
    p.add_argument("--model-root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument(
        "--arm",
        choices=("native", "rlkernel", "strict"),
        default="native",
        help="rlkernel: RL-Kernel golden attention at the engine's attention call sites; "
        "strict: the full strict kernel set in the BF16 backbone (row 55)",
    )
    p.add_argument(
        "--backend",
        choices=("golden", "sage_ref"),
        default="golden",
        help="rlkernel arm attention: golden (BF16 in, fp32 math) or sage_ref (row 23 quantisers)",
    )
    p.add_argument(
        "--keep-latents",
        action="store_true",
        help="save rank 0 backbone / refiner latents and decoded frames under private/latents",
    )
    p.add_argument(
        "--shadow",
        action="store_true",
        help="rlkernel and strict arms: also run the native kernel and record the distance",
    )
    p.add_argument(
        "--profile",
        action="store_true",
        help="native and strict arms: CUDA-event time per operator family (adds overhead)",
    )
    p.add_argument(
        "--backbone-gemm-backend",
        choices=("bf16",),
        help="the backbone export under --model-root is BF16 (the released CLI has no such "
        "flag; its worker does)",
    )
    p.add_argument("--overlay", help="site directory with the packages FA4 needs (strict arm)")
    p = sub.add_parser("compare")
    p.add_argument("run_a")
    p.add_argument("run_b")
    p.add_argument("--out", required=True)
    sub.add_parser("worker")
    p = sub.add_parser("_command")
    p.add_argument("--upstream", required=True)
    argv = sys.argv[1:]
    rest: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, rest = argv[:i], argv[i + 1 :]
    args = parser.parse_args(argv)
    if args.cmd == "worker":
        worker(rest)
        return 0
    if args.cmd == "_command":
        print(json.dumps(released_command(Path(args.upstream).resolve(), rest)))
        return 0
    if args.cmd == "compare":
        report = compare_runs(Path(args.run_a), Path(args.run_b))
        Path(args.out).write_text(json.dumps(report, indent=1) + "\n")
        print(json.dumps({"bitwise_equal": report["bitwise_equal"]}))
        return 0 if report["bitwise_equal"] else 1
    if args.shadow and args.arm == "native":
        parser.error("--shadow needs --arm rlkernel or strict")
    if args.profile and args.arm == "rlkernel":
        parser.error("--profile needs --arm native or strict")
    if args.arm == "strict" and args.backbone_gemm_backend != "bf16":
        parser.error("--arm strict needs --backbone-gemm-backend bf16")
    if args.backend != "golden" and args.arm != "rlkernel":
        parser.error("--backend needs --arm rlkernel")
    return run(args, rest)


if __name__ == "__main__":
    raise SystemExit(main())
