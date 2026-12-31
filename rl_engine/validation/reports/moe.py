# SPDX-License-Identifier: Apache-2.0
"""Revision-linked evidence for single-node Qwen3.6 MoE operator runs."""

import json
import math
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import torch

from rl_engine.models.qwen3_moe import spec

PROJECTIONS = {
    "router": (spec.HIDDEN_SIZE, spec.NUM_EXPERTS),
    "gate_up": (spec.HIDDEN_SIZE, 2 * spec.MOE_INTERMEDIATE_SIZE),
    "down": (spec.MOE_INTERMEDIATE_SIZE, spec.HIDDEN_SIZE),
}


def load_config(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or set(config) != {"seed", "tokens", "warmup", "iterations"}:
        raise ValueError("expected seed, tokens, warmup and iterations")
    for key in ("seed", "warmup", "iterations"):
        if type(config[key]) is not int or config[key] < (1 if key == "iterations" else 0):
            raise ValueError(f"invalid {key}")
    tokens = config["tokens"]
    if (
        not isinstance(tokens, list)
        or not tokens
        or any(type(n) is not int or n <= 0 for n in tokens)
        or len(set(tokens)) != len(tokens)
    ):
        raise ValueError("tokens must be unique positive integers")
    if config["seed"] >= 2**64:
        raise ValueError("invalid seed")
    return config


def run_metadata(config: dict, device: str, ranks: int, command: list[str]) -> dict:
    """Resolve HEAD before starting workers so failures retain the same provenance."""
    root = Path(__file__).resolve().parents[3]

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root, text=True).strip()

    return {
        "schema": "qwen3_moe.projections.v1",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "revision": git("rev-parse", "HEAD"),
        "dirty": bool(git("status", "--porcelain")),
        "command": command,
        "model": spec.MODEL_ID,
        "weights": {
            "source": "synthetic",
            "distribution": "randint(-1, 2) / 8",
            "seed": config["seed"],
            "dtype": "bfloat16",
        },
        "software": {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "platform": platform.platform(),
            "torch_threads": torch.get_num_threads(),
        },
        "device": device,
        "topology": {
            "nodes": 1,
            "world_size": ranks,
            "mode": "independent replicas",
            "tp": 1,
            "cp": 1,
            "ep": 1,
        },
        "config": config,
        "projections": {name: {"in": k, "out": n} for name, (k, n) in PROJECTIONS.items()},
        "untested": [
            "checkpoint inference",
            "backward",
            "top-k routing",
            "grouped expert GEMM",
            "expert dispatch and combine",
            "TP/CP/EP communication",
            "multi-node",
            "training and rollout",
        ],
    }


def assemble_report(metadata: dict, results: list[dict]) -> dict:
    """Never silently replace a missing rank, duplicate rank or partial case matrix."""
    world = metadata["topology"]["world_size"]
    if type(world) is not int or world < 1:
        raise ValueError("invalid world size")
    expected = {(op, n) for op in PROJECTIONS for n in metadata["config"]["tokens"]}
    by_rank = {}
    digests = {}
    errors = []
    for row in results:
        rank = row["rank"]
        if type(rank) is not int or not 0 <= rank < world or rank in by_rank:
            errors.append(f"unexpected or duplicate rank {rank}")
            continue
        by_rank[rank] = row
        if row.get("error"):
            errors.append(f"rank {rank}: {row['error']}")
            continue
        expected_device = "cpu" if metadata["device"] == "cpu" else f"npu:{rank}"
        if row.get("device") != expected_device or not row.get("backend") or not row.get("chip"):
            errors.append(f"missing or inconsistent device evidence on rank {rank}")
        cases = row.get("cases", [])
        if len(cases) != len(expected) or {(c["operator"], c["tokens"]) for c in cases} != expected:
            errors.append(f"incomplete case matrix on rank {rank}")
        for case in cases:
            key = (case["operator"], case["tokens"])
            digest = case.get("output_sha256")
            if not digest or digests.setdefault(key, digest) != digest:
                errors.append(f"missing or inconsistent replica output on rank {rank}: {key}")
            elapsed = case.get("mean_ms")
            if case.get("accuracy_mismatches") != 0 or case.get("bit_mismatches") != 0:
                errors.append(f"rank {rank}: {case['operator']} tokens={case['tokens']} failed")
            elif type(elapsed) not in (float, int) or not math.isfinite(elapsed) or elapsed <= 0:
                errors.append(f"invalid timing on rank {rank}")
    missing = sorted(set(range(world)) - by_rank.keys())
    if missing:
        errors.append(f"missing ranks: {missing}")
    untested = list(metadata["untested"])
    if metadata["device"] == "cpu":
        untested.append("Ascend NPU")
    if world == 1:
        untested.append("multiple replicas")
    return {
        **metadata,
        "untested": untested,
        "ranks": [by_rank[r] for r in sorted(by_rank)],
        "errors": errors,
        "passed": not errors,
    }
