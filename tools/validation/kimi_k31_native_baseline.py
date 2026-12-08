"""Launch the pinned native K3.1 recipe; no implicit download or GPU allocation."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

MODEL = "moonshotai/Kimi-K3.1-Pro"
MODEL_REV = "80aff651e9b2d2f5b9f70f92a0a7a77054418e16"
MILES_REV = "e48b55133a96758c4c3de47a21c4aa14882faa47"
LAUNCHER = "scripts.run_kimi_k31_w4a16_lora_32xh200"
SHA = re.compile(r"[0-9a-f]{40}")
SAFE = re.compile(r"[A-Za-z0-9_./-]+")


def checked_path(value):
    path = Path(value).expanduser().resolve()
    if not SAFE.fullmatch(str(path)):
        raise ValueError(f"Unsafe path for upstream shell launcher: {path}")
    return path


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def revision(path):
    if subprocess.check_output(
        ["git", "-C", str(path), "status", "--porcelain"], text=True
    ).strip():
        raise ValueError(f"Dirty source checkout: {path}")
    return subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
    ).strip()


def build_plan(args):
    if (not SAFE.fullmatch(args.run_id) or "/" in args.run_id
            or args.run_id.startswith("-") or args.run_id in (".", "..")):
        raise ValueError("run-id must be a single safe path component")
    if args.steps < 2:
        raise ValueError("Require >=2 rollouts to observe a post-update rollout")
    if not 0 <= args.seed < 2**31:
        raise ValueError("seed out of range")
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", args.image_digest):
        raise ValueError("Provide the immutable image digest (not a mutable tag)")
    for rev in (args.megatron_revision, args.sglang_revision):
        if not SHA.fullmatch(rev):
            raise ValueError("Engine revisions must be full commit SHAs")
    checkpoint, data, save = map(
        checked_path, (args.checkpoint, args.data_dir, args.save_dir)
    )
    command = [
        sys.executable, "-m", LAUNCHER, "train",
        "--hf-checkpoint", str(checkpoint), "--data-dir", str(data),
        "--save-dir", str(save), "--run-id", args.run_id,
        "--num-rollout", str(args.steps), "--num-gpus-per-node", "8",
        "--megatron-path", str(checked_path(args.megatron_dir)),
        "--sglang-path", str(checked_path(args.sglang_dir)),
        "--extra-args=--seed " + str(args.seed),
    ]
    return {
        "schema": "kimi-k31.native-plan.v1",
        "arm": "native",
        "run_id": args.run_id,
        "model": MODEL, "model_revision": MODEL_REV, "miles_revision": MILES_REV,
        "megatron_revision": args.megatron_revision,
        "sglang_revision": args.sglang_revision,
        "image_digest_declared": args.image_digest,
        "topology": {
            "gpu": "H200", "nodes": 4, "gpus_per_node": 8,
            "actor": {"tp": 4, "pp": 4, "cp": 2, "ep": 8},
            "rollout": {"tp": 32, "ep": 32, "attention_dp": 4},
        },
        "workload": {
            "algorithm": "score_centering", "steps": args.steps, "seed": args.seed,
            "prompts": 32, "samples_per_prompt": 16, "response_limit": 3072,
            "lora_rank": 32, "lora_alpha": 64,
            "precision": "W4A16", "reuse_rollout_logprobs": True,
        },
        "argv": command,
        "cwd": str(checked_path(args.miles_dir)),
        "env": {"MILES_SCRIPT_EXTERNAL_RAY": "1"},
    }


def require_cluster_resources(nodes, cluster_resources):
    gpu_counts = [
        node["Resources"]["GPU"] for node in nodes
        if node["Alive"] and node["Resources"].get("GPU", 0)
    ]
    if gpu_counts != [8] * 4:
        raise ValueError("Full recipe requires four live 8-GPU nodes")
    if cluster_resources.get("GPU") != 32:
        raise ValueError("Expected exactly 32 GPUs")


def preflight(args, plan, output):
    for path, expected in (
        (args.miles_dir, MILES_REV),
        (args.megatron_dir, args.megatron_revision),
        (args.sglang_dir, args.sglang_revision),
    ):
        if revision(checked_path(path)) != expected:
            raise ValueError(f"Source revision mismatch: {path}")
    dataset = checked_path(args.data_dir) / "dapo-math-17k/dapo-math-17k.jsonl"
    plan["dataset_sha256"] = digest(dataset)
    # Item 01 owns the official manifest. Do not launch until it is integrated.
    subprocess.run([
        sys.executable, "-m", "rl_engine.models.kimi_k31.checkpoint_identity",
        "--checkpoint-dir", str(checked_path(args.checkpoint)),
        "--mode", "full", "--repo-id", MODEL, "--commit-sha", MODEL_REV,
        "--out", str(output / "checkpoint.json"),
    ], check=True)
    # Verify the connected Ray cluster before starting the expensive job.
    import ray
    ray.init(address="auto")
    try:
        require_cluster_resources(ray.nodes(), ray.cluster_resources())
    finally:
        ray.shutdown()
    if not args.confirm_h200_cluster:
        raise ValueError("Confirm H200 SKU, fabric, image and host capacity on all nodes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("miles-dir", "megatron-dir", "sglang-dir", "checkpoint",
                 "data-dir", "save-dir", "output", "run-id", "image-digest",
                 "megatron-revision", "sglang-revision"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--confirm-h200-cluster", action="store_true")
    args = parser.parse_args()
    plan = build_plan(args)
    if not args.execute:
        print(json.dumps(plan, indent=2))
        return 0
    if not args.confirm_h200_cluster:
        parser.error("--execute requires --confirm-h200-cluster")
    output = checked_path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    preflight(args, plan, output)
    (output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith("RL_KERNEL_")}
    env.update(plan["env"])
    with (output / "native.log").open("w") as log:
        result = subprocess.run(plan["argv"], cwd=plan["cwd"], env=env,
                                stdout=log, stderr=subprocess.STDOUT, check=False)
    (output / "exit.json").write_text(json.dumps({
        "returncode": result.returncode,
        "acceptance": "pending_independent_update_and_rollout_evidence",
    }, indent=2) + "\n")
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
