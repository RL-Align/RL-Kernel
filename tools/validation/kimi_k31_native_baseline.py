"""Launch the pinned native K3.1 recipe; no implicit download or GPU allocation.

RFC #924 row 03. The launcher, plan schema and preflight come from #986 / #991 (Flink-ddd);
this revision adds the image pin, the B200 run, observation-only evidence switches, a reusable
checkpoint report and the post-update probe hook. The Miles algorithm, loss, parallel layout and
rollout settings are the upstream 32xH200 recipe's, unchanged.
"""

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
LAUNCHER = "scripts.run_kimi_k31_w4a16_lora_32xh200"
RECIPE_HARDWARE = "H200"
# The image the Miles W4A16 recipe was published with (radixark/miles:kimi-k31): manifest list and
# its amd64 manifest. Inside it Miles is the recipe commit of Miles #4667 and SGLang the matching
# K3.1 rollout commit (the parent of sgl-project/sglang#55171).
IMAGE = "radixark/miles:kimi-k31"
IMAGE_DIGEST = "sha256:7b640c2b5ff9744db63c97e3415120edb28fe32a397bda46478dc6228e5b3962"
IMAGE_AMD64_DIGEST = "sha256:4a3295266f102ad956ce2c0462875c5566700b6172ca4cb2e3205e86ec29e1b7"
# pin "image": everything as the image ships it. pin "pr4667": Miles #4667 after its 12-04 fixes
# (the commit #991 pinned; item 39 ran it on top of the same image).
PINS = {
    "image": {
        "miles": "921999cc037adad1eb8f7d10216e7aa8ae52e95b",
        "sglang": "35708f76dfb720f831f7028ddb68250b6caa8f12",
    },
    "pr4667": {
        "miles": "e48b55133a96758c4c3de47a21c4aa14882faa47",
        "sglang": "35708f76dfb720f831f7028ddb68250b6caa8f12",
    },
}
MILES_REV = PINS["image"]["miles"]
GPU_SKUS = ("H200", "B200")
NODES = 4
GPUS_PER_NODE = 8
# Switches that only record evidence: an adapter save after every update (the recipe saves every
# 5 rollouts and after the last) and Miles' own rollout dump. Neither changes what is trained.
OBSERVATION_ONLY = ("--save-interval", "--save-debug-rollout-data")
MANIFEST_DIGEST = "28ba3c02780a72d305f4c9fa0c2290ac74b8a80832438f98481e23ddc2bc621b"
SHARDS = 96
SHA = re.compile(r"[0-9a-f]{40}")
# Miles builds parts of its downstream command as shell text. Keep paths conservative
# rather than assuming argv-list safety propagates into the upstream launcher.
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
        ["git", "-C", str(path), "status", "--porcelain", "--untracked-files=no"], text=True
    ).strip():
        raise ValueError(f"Dirty source checkout: {path}")
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def build_plan(args):
    if (
        not SAFE.fullmatch(args.run_id)
        or "/" in args.run_id
        or args.run_id.startswith("-")
        or args.run_id in (".", "..")
    ):
        raise ValueError("run-id must be a single safe path component")
    if args.steps < 2:
        raise ValueError("Require >=2 rollouts to observe a post-update rollout")
    if not 0 <= args.seed < 2**31:
        raise ValueError("seed out of range")
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", args.image_digest):
        raise ValueError("Provide the immutable image digest (not a mutable tag)")
    pin = getattr(args, "pin", "image")
    if pin not in PINS:
        raise ValueError(f"Unknown pin {pin!r}")
    if pin == "image" and args.image_digest != IMAGE_DIGEST:
        raise ValueError("pin 'image' runs only in the published recipe image")
    for rev in (args.megatron_revision, args.sglang_revision):
        if not SHA.fullmatch(rev):
            raise ValueError("Engine revisions must be full commit SHAs")
    if args.sglang_revision != PINS[pin]["sglang"]:
        raise ValueError("SGLang revision differs from the pinned image")
    sku = getattr(args, "gpu_sku", RECIPE_HARDWARE)
    if sku not in GPU_SKUS:
        raise ValueError(f"GPU SKU must be one of {GPU_SKUS}")
    checkpoint, data, save = map(checked_path, (args.checkpoint, args.data_dir, args.save_dir))
    evidence = getattr(args, "evidence_dir", None)
    command = [
        sys.executable,
        "-m",
        LAUNCHER,
        "train",
        "--hf-checkpoint",
        str(checkpoint),
        "--data-dir",
        str(data),
        "--save-dir",
        str(save),
        "--run-id",
        args.run_id,
        "--num-rollout",
        str(args.steps),
        "--num-gpus-per-node",
        str(GPUS_PER_NODE),
        "--megatron-path",
        str(checked_path(args.megatron_dir)),
        "--sglang-path",
        str(checked_path(args.sglang_dir)),
        "--extra-args=--seed " + str(args.seed),
    ]
    extra_env = getattr(args, "extra_env_vars", "") or ""
    if extra_env:
        # the recipe's own switch for site settings such as the NIC names
        if not re.fullmatch(r"(?:[A-Z][A-Z0-9_]*=[A-Za-z0-9_.,:/-]+ ?)+", extra_env):
            raise ValueError("extra-env-vars must be space-separated KEY=value pairs")
        command[-1:-1] = ["--extra-env-vars", extra_env.strip()]
    observation = {}
    if evidence is not None:
        dump = checked_path(evidence) / "rollout_data"
        observation = {
            "--save-interval": "1",
            "--save-debug-rollout-data": f"{dump}/{{rollout_id}}.pt",
        }
        for flag, value in observation.items():
            command[-1:-1] = [flag, value]
    return {
        "schema": "kimi-k31.native-plan.v2",
        "arm": "native",
        "run_id": args.run_id,
        "model": MODEL,
        "model_revision": MODEL_REV,
        "pin": pin,
        "miles_revision": PINS[pin]["miles"],
        "megatron_revision": args.megatron_revision,
        "sglang_revision": args.sglang_revision,
        "image": IMAGE,
        "image_digest_declared": args.image_digest,
        "topology": {
            "gpu": RECIPE_HARDWARE,
            "gpu_actual": sku,
            "nodes": NODES,
            "gpus_per_node": GPUS_PER_NODE,
            "actor": {"tp": 4, "pp": 4, "cp": 2, "ep": 8},
            "rollout": {"tp": 32, "ep": 32, "attention_dp": 4},
        },
        "workload": {
            "algorithm": "score_centering",
            "steps": args.steps,
            "seed": args.seed,
            "prompts": 32,
            "samples_per_prompt": 16,
            "response_limit": 3072,
            "lora_rank": 32,
            "lora_alpha": 64,
            "precision": "W4A16",
            "reuse_rollout_logprobs": True,
        },
        "observation_only": observation,
        "site_env": extra_env.strip(),
        "argv": command,
        "cwd": str(checked_path(args.miles_dir)),
        "env": {"MILES_SCRIPT_EXTERNAL_RAY": "1"},
    }


def require_cluster_resources(nodes, cluster_resources, available_resources=None):
    """Validate both cluster shape and unreserved GPU capacity before a paid run."""
    gpu_counts = [
        node["Resources"]["GPU"]
        for node in nodes
        if node["Alive"] and node["Resources"].get("GPU", 0)
    ]
    if sorted(gpu_counts) != [GPUS_PER_NODE] * NODES:
        raise ValueError("Full recipe requires four live 8-GPU nodes")
    expected = NODES * GPUS_PER_NODE
    if cluster_resources.get("GPU") != expected:
        raise ValueError(f"Expected exactly {expected} GPUs")
    if available_resources is not None and available_resources.get("GPU", 0) < expected:
        raise ValueError("Insufficient unreserved GPUs for the full recipe")


def require_gpu_names(names, sku):
    """Every GPU the job sees must be the SKU the ledger states (``nvidia-smi`` names)."""
    if len(names) != NODES * GPUS_PER_NODE or any(sku not in name for name in names):
        raise ValueError(f"Expected {NODES * GPUS_PER_NODE} {sku} GPUs, got {sorted(set(names))} x{len(names)}")


def pinned_shard_sizes():
    """Shard name -> byte size from #953's packaged manifest."""
    manifest = (
        Path(__file__).resolve().parents[2] / "rl_engine/models/kimi_k31/checkpoint_manifest.json"
    )
    shards = json.loads(manifest.read_text())["shards"]
    return {s["path"]: int(s["size_bytes"]) for s in shards}


def check_checkpoint_report(report, checkpoint, sizes):
    """Accept an earlier #953 ``--mode full`` report for this directory instead of re-hashing.

    The report must byte-verify every shard of the pinned manifest, and every shard must still be
    there at the manifest's size; anything else means: run the full check again.
    """
    if report.get("mode") != "full" or report.get("manifest_digest") != MANIFEST_DIGEST:
        raise ValueError("Checkpoint report is not a full check of the pinned manifest")
    if not (report.get("all_shards_verified_locally") and report.get("shard_digests_verified")):
        raise ValueError("Checkpoint report does not verify every shard")
    if report.get("verified_shards_count") != SHARDS or report.get("unverified_shards_count"):
        raise ValueError(f"Checkpoint report must cover {SHARDS}/{SHARDS} shards")
    if sorted(report.get("verified_shards", [])) != sorted(sizes) or len(sizes) != SHARDS:
        raise ValueError("Checkpoint report lists other shards than the pinned manifest")
    for name, size in sizes.items():
        path = Path(checkpoint) / name
        if not path.is_file() or path.stat().st_size != size:
            raise ValueError(f"Shard missing or resized since the report: {name}")


def preflight(args, plan, output):
    # Fail before hashing the 1.56 TB checkpoint or starting Ray.
    if not args.confirm_cluster:
        raise ValueError("Confirm GPU SKU, fabric, image and host capacity on all nodes")
    for path, expected in (
        (args.miles_dir, plan["miles_revision"]),
        (args.megatron_dir, args.megatron_revision),
        (args.sglang_dir, args.sglang_revision),
    ):
        if revision(checked_path(path)) != expected:
            raise ValueError(f"Source revision mismatch: {path}")
    dataset = checked_path(args.data_dir) / "dapo-math-17k/dapo-math-17k.jsonl"
    plan["dataset_sha256"] = digest(dataset)
    checkpoint = checked_path(args.checkpoint)
    if args.checkpoint_report:
        report = json.loads(Path(args.checkpoint_report).read_text())
        check_checkpoint_report(report, checkpoint, pinned_shard_sizes())
        (output / "checkpoint.json").write_text(json.dumps(report, indent=2) + "\n")
        plan["checkpoint_check"] = "reused_full_report"
    else:
        # Item 01 (#953) owns the official manifest.
        subprocess.run(
            [
                sys.executable,
                "-m",
                "rl_engine.models.kimi_k31.checkpoint_identity",
                "--checkpoint-dir",
                str(checkpoint),
                "--mode",
                "full",
                "--repo-id",
                MODEL,
                "--commit-sha",
                MODEL_REV,
                "--out",
                str(output / "checkpoint.json"),
            ],
            check=True,
        )
        plan["checkpoint_check"] = "full"
    if args.gpu_names:
        names = [x.strip() for x in Path(args.gpu_names).read_text().splitlines() if x.strip()]
        require_gpu_names(names, plan["topology"]["gpu_actual"])
    # Verify the connected Ray cluster before starting the expensive job.
    import ray

    ray.init(address="auto")
    try:
        require_cluster_resources(ray.nodes(), ray.cluster_resources(), ray.available_resources())
    finally:
        ray.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "miles-dir",
        "megatron-dir",
        "sglang-dir",
        "checkpoint",
        "data-dir",
        "save-dir",
        "output",
        "run-id",
        "megatron-revision",
    ):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--image-digest", default=IMAGE_DIGEST)
    parser.add_argument("--sglang-revision", default=PINS["image"]["sglang"])
    parser.add_argument("--pin", choices=sorted(PINS), default="image")
    parser.add_argument("--gpu-sku", choices=GPU_SKUS, default=RECIPE_HARDWARE)
    parser.add_argument("--gpu-names", help="file with one nvidia-smi GPU name per line")
    parser.add_argument("--checkpoint-report", help="reuse a #953 --mode full report")
    parser.add_argument(
        "--extra-env-vars",
        default="",
        help="the recipe's --extra-env-vars (site settings, e.g. NIC names)",
    )
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--confirm-cluster", "--confirm-h200-cluster", dest="confirm_cluster", action="store_true"
    )
    args = parser.parse_args()
    args.evidence_dir = args.output
    plan = build_plan(args)
    if not args.execute:
        print(json.dumps(plan, indent=2))
        return 0
    if not args.confirm_cluster:
        parser.error("--execute requires --confirm-cluster")
    output = checked_path(args.output)
    # the job may have written identity.json / gpu.txt already; a second launch is refused
    output.mkdir(parents=True, exist_ok=True)
    if (output / "plan.json").exists():
        raise SystemExit(f"{output} already holds a run; use a new output path")
    # Persist intent even if the source, checkpoint or GPU preflight fails.
    (output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    preflight(args, plan, output)
    (output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith("RL_KERNEL_")}
    env.update(plan["env"])
    with (output / "native.log").open("w") as log:
        result = subprocess.run(
            plan["argv"],
            cwd=plan["cwd"],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    (output / "exit.json").write_text(
        json.dumps(
            {
                "returncode": result.returncode,
                "acceptance": "see evidence.json (tools.validation.kimi_k31_native_evidence)",
            },
            indent=2,
        )
        + "\n"
    )
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
