# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Submit one append-only VIME × RL-Kernel experiment arm to Ray."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Arm:
    group: str
    framework_use_rollout_logprobs: bool
    attention_case: str
    ffn_case: str
    logp_case: str
    description: str


ARMS = {
    "native": Arm("native", False, "P/P", "P/P", "P/P", "native VIME baseline"),
    "G10": Arm("G10", True, "P/P", "P/P", "P/P", "VIME framework-level consistency only"),
    "consistency": Arm("consistency", False, "R/R", "R/R", "R/R", "RL-Kernel operator consistency"),
    "G11": Arm(
        "G11",
        True,
        "R/R",
        "R/R",
        "R/R",
        "framework-level and operator-level consistency",
    ),
    # Short operator-attribution matrix. Framework logp reuse stays disabled so
    # that only Attention, FFN, and selected-token logp change across M000-M111.
    "M000": Arm("M000", False, "P/P", "P/P", "P/P", "all production"),
    "M100": Arm("M100", False, "R/R", "P/P", "P/P", "RL-Kernel attention"),
    "M010": Arm("M010", False, "P/P", "R/R", "P/P", "RL-Kernel FFN"),
    "M001": Arm("M001", False, "P/P", "P/P", "R/R", "RL-Kernel logp"),
    "M110": Arm("M110", False, "R/R", "R/R", "P/P", "RL-Kernel attention and FFN"),
    "M101": Arm("M101", False, "R/R", "P/P", "R/R", "RL-Kernel attention and logp"),
    "M011": Arm("M011", False, "P/P", "R/R", "R/R", "RL-Kernel FFN and logp"),
    "M111": Arm("M111", False, "R/R", "R/R", "R/R", "all RL-Kernel operators"),
}
# User-facing names for the two operator comparison arms. The legacy G00/G01
# spellings remain accepted so historical manifests and audit scripts continue
# to work, but new runs are recorded with the descriptive mode name.
LEGACY_GROUP_ALIASES = {"G00": "native", "G01": "consistency"}

TOPOLOGY = {
    "gpus": 8,
    "actor_gpus": 8,
    "rollout_gpus": 8,
    "tp": 4,
    "cp": 2,
    "pp": 1,
    "colocate": True,
    "offload_train": False,
    "offload_rollout": True,
    "rollout_tp": 4,
    "rollout_cp": 1,
    "rollout_gpus_per_engine": 4,
    "rollout_engines": 2,
}


def data_parallel_size(world_size: Any, tp: Any, cp: Any, pp: Any) -> int | None:
    if any(type(size) is not int or size <= 0 for size in (world_size, tp, cp, pp)):
        return None
    replicas, remainder = divmod(world_size, tp * cp * pp)
    return replicas if replicas > 0 and remainder == 0 else None


def _rollout_topology(
    rollout_tp_size: int,
    rollout_cp_size: int,
    *,
    tensor_parallel_size: int = 4,
    context_parallel_size: int = 2,
    rollout_layout: str = "regular",
) -> dict[str, int | bool | str]:
    if rollout_layout not in {"regular", "1p1d"}:
        raise ValueError(f"unsupported rollout layout: {rollout_layout}")
    if rollout_layout == "1p1d" and (
        tensor_parallel_size,
        context_parallel_size,
        rollout_tp_size,
        rollout_cp_size,
    ) != (4, 2, 4, 1):
        raise ValueError("1p1d requires training TP4/CP2 and rollout TP4/CP1 on eight GPUs")
    if tensor_parallel_size <= 0:
        raise ValueError("--tp-size must be positive")
    if context_parallel_size <= 0:
        raise ValueError("--cp-size must be positive")
    if rollout_tp_size <= 0:
        raise ValueError("--rollout-tp-size must be positive")
    if rollout_cp_size <= 0:
        raise ValueError("--rollout-cp-size must be positive")
    rollout_gpus = int(TOPOLOGY["rollout_gpus"])
    actor_gpus = int(TOPOLOGY["actor_gpus"])
    dp_size = data_parallel_size(
        actor_gpus, tensor_parallel_size, context_parallel_size, TOPOLOGY["pp"]
    )
    if dp_size != 1:
        raise ValueError(
            "--tp-size * --cp-size must equal the configured colocated actor GPU count "
            f"({tensor_parallel_size * context_parallel_size} != {actor_gpus})"
        )
    for size, label in ((32, "attention heads"), (8, "query groups"), (152064, "vocabulary")):
        if size % tensor_parallel_size:
            raise ValueError(f"--tp-size must divide Qwen3-8B {label} ({size})")
    gpus_per_engine = rollout_tp_size * rollout_cp_size
    if rollout_gpus % gpus_per_engine:
        raise ValueError(
            "--rollout-tp-size * --rollout-cp-size must divide the configured "
            f"rollout GPU count ({gpus_per_engine} does not divide {rollout_gpus})"
        )
    topology: dict[str, int | bool | str] = dict(TOPOLOGY)
    topology["offload_train"] = tensor_parallel_size == 1 and rollout_tp_size == 1
    topology["tp"] = tensor_parallel_size
    topology["cp"] = context_parallel_size
    topology["dp"] = dp_size
    topology["rollout_tp"] = rollout_tp_size
    topology["rollout_cp"] = rollout_cp_size
    topology["rollout_gpus_per_engine"] = gpus_per_engine
    topology["rollout_engines"] = rollout_gpus // gpus_per_engine
    topology["rollout_layout"] = rollout_layout
    is_reference = (
        tensor_parallel_size,
        context_parallel_size,
        rollout_tp_size,
        rollout_cp_size,
    ) == (4, 2, 4, 1)
    topology["evidence_level"] = (
        "reference" if is_reference and rollout_layout == "regular" else "experimental"
    )
    return topology


# CP2/P2P requires Transformer Engine's fused attention on this topology.
# Pinning the choice keeps the production arms independent of host-specific
# backend auto-selection.
MEGATRON_ATTENTION_BACKEND = "fused"
RUN_MANIFEST_SCHEMA = "rlkernel.vime_qwen3_8b_tp4_cp2_200.run.v1"
RL_KERNEL_LINEAR_LOGP_PROVIDER = (
    "rl_engine.integrations.orchestrators.vime.providers.linear_logp_provider.provider"
)
RL_KERNEL_MISMATCH_METRICS_HOOK = (
    "rl_engine.integrations.orchestrators.vime.experiments.rocm_attention.tis_me"
    "trics.metrics_only_tis"
)

MODEL_ARGS = (
    "--swiglu",
    "--num-layers",
    "36",
    "--hidden-size",
    "4096",
    "--ffn-hidden-size",
    "12288",
    "--num-attention-heads",
    "32",
    "--group-query-attention",
    "--num-query-groups",
    "8",
    "--use-rotary-position-embeddings",
    "--disable-bias-linear",
    "--normalization",
    "RMSNorm",
    "--norm-epsilon",
    "1e-6",
    "--rotary-base",
    "1000000",
    "--vocab-size",
    "151936",
    "--kv-channels",
    "128",
    "--qk-layernorm",
    "--untie-embeddings-and-output-weights",
)


def _max_engine_decode_batch(
    rollout_batch_size: int,
    n_samples_per_prompt: int,
    router_policy: str,
    rollout_engines: int,
    rollout_layout: str = "regular",
) -> int:
    """Largest decode batch one vLLM engine can hold under the active router.

    In 1P1D all requests reach the only Decode engine. For regular engines,
    round_robin guarantees an even split; cache_aware and random do not.
    """

    concurrency = rollout_batch_size * n_samples_per_prompt
    if rollout_layout == "1p1d":
        return concurrency
    if router_policy == "round_robin" and rollout_engines > 1:
        return -(-concurrency // rollout_engines)  # ceil
    return concurrency


def _linear_logp_provider_args(arm: Arm) -> tuple[str, ...]:
    """Install the RL-Kernel provider only on a training-side R route."""

    training_side, _rollout_side = arm.logp_case.split("/", 1)
    if training_side == "P":
        return ()
    if training_side == "R":
        return (
            "--linear-logp-provider",
            RL_KERNEL_LINEAR_LOGP_PROVIDER,
            "--linear-logp-provider-mode",
            "strict",
        )
    raise ValueError(f"unsupported training logp route: {arm.logp_case!r}")


def _mismatch_metrics_args() -> tuple[str, ...]:
    return (
        "--get-mismatch-metrics",
        "--custom-tis-function-path",
        RL_KERNEL_MISMATCH_METRICS_HOOK,
    )


def _path(value: str | None, label: str) -> Path:
    if not value:
        raise ValueError(f"{label} is required (argument or environment variable)")
    path = Path(value).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"{label} does not exist: {path}")
    return path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _revision(path: Path) -> str:
    return subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _repository_state(path: Path) -> dict[str, Any]:
    status = subprocess.run(
        ["git", "-C", str(path), "status", "--porcelain=v1", "--untracked-files=all"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    tracked_diff = subprocess.run(
        ["git", "-C", str(path), "diff", "--binary", "HEAD"],
        check=True,
        capture_output=True,
    ).stdout
    return {
        "revision": _revision(path),
        "dirty": bool(status),
        "status": status,
        "tracked_diff_sha256": hashlib.sha256(tracked_diff).hexdigest(),
    }


def _gpu_inventory() -> list[dict[str, str]]:
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    inventory = []
    for line in result.stdout.splitlines():
        index, name, memory, driver = (field.strip() for field in line.split(",", 3))
        inventory.append({"index": index, "name": name, "memory_mib": memory, "driver": driver})
    return inventory


def _default_run_id(group: str, num_rollout: int, seed: int) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{group.lower()}-n{num_rollout}-s{seed}-{stamp}"


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _submit_ray_job(
    command: list[str], *, wait: bool, run_dir: Path, ray_address: str | None = None
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    if ray_address is not None:
        env["RAY_API_SERVER_ADDRESS"] = ray_address
    if not wait:
        return subprocess.run(command, capture_output=True, text=True, env=env)

    output: list[str] = []
    with (run_dir / "run.log").open("w", encoding="utf-8") as log_file:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )
        if process.stdout is None:
            raise RuntimeError("Ray submission did not expose its output stream")
        for line in process.stdout:
            print(line, end="", flush=True)
            log_file.write(line)
            log_file.flush()
            output.append(line)
        returncode = process.wait()
    return subprocess.CompletedProcess(command, returncode, "".join(output), "")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=tuple(ARMS) + tuple(LEGACY_GROUP_ALIASES), required=True)
    parser.add_argument("--num-rollout", type=int, required=True)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--rollout-seed", type=int, default=42)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--rl-kernel-root", default=os.environ.get("RL_KERNEL_ROOT"))
    parser.add_argument("--vime-root", default=os.environ.get("VIME_ROOT"))
    parser.add_argument("--megatron-root", default=os.environ.get("MEGATRON_ROOT"))
    parser.add_argument("--model-root", default=os.environ.get("MODEL_ROOT"))
    parser.add_argument("--ref-load", default=os.environ.get("TORCH_DIST_ROOT"))
    parser.add_argument("--prompt-data", default=os.environ.get("PROMPT_DATA"))
    parser.add_argument("--python", default=os.environ.get("RL_KERNEL_REAL_PYTHON", sys.executable))
    parser.add_argument("--ray-bin", default=os.environ.get("RAY_BIN"))
    parser.add_argument(
        "--ray-address",
        default=os.environ.get("RAY_API_SERVER_ADDRESS", "http://127.0.0.1:8265"),
    )
    parser.add_argument("--rollout-batch-size", type=int, default=1)
    parser.add_argument("--n-samples-per-prompt", type=int, default=8)
    parser.add_argument("--global-batch-size", type=int, default=8)
    parser.add_argument("--tp-size", type=int, default=4)
    parser.add_argument("--cp-size", type=int, default=2)
    parser.add_argument(
        "--rollout-tp-size",
        type=int,
        default=4,
        help=(
            "vLLM rollout tensor-parallel size. The runner derives "
            "--rollout-num-gpus-per-engine, router engine count, and per-engine "
            "CUDA Graph capture sizes from this value."
        ),
    )
    parser.add_argument(
        "--rollout-cp-size",
        type=int,
        default=1,
        help=(
            "vLLM rollout prefill context-parallel size. The runner combines "
            "this with --rollout-tp-size when deriving GPUs per engine and "
            "router engine count."
        ),
    )
    parser.add_argument("--rollout-temperature", type=float, default=1.0)
    parser.add_argument(
        "--pd",
        action="store_true",
        help="use one TP4 prefill and one TP4 decode engine on eight H100s",
    )
    parser.add_argument("--rollout-top-p", type=float, default=1.0)
    parser.add_argument("--rollout-top-k", type=int, default=-1)
    parser.add_argument("--lr", type=float, default=5e-7)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--require-updates", action="store_true")
    parser.add_argument(
        "--use-kl-loss",
        action="store_true",
        help="Load the reference checkpoint and add a KL term to the policy loss.",
    )
    parser.add_argument(
        "--kl-loss-coef",
        type=float,
        default=0.0,
        help="Reference-model KL loss coefficient; requires --use-kl-loss.",
    )
    parser.add_argument("--max-response-len", type=int, default=7168)
    parser.add_argument("--max-tokens-per-gpu", type=int, default=4096)
    parser.add_argument("--vllm-gpu-memory-utilization", type=float, default=None)
    parser.add_argument(
        "--router-policy",
        choices=("round_robin", "random", "cache_aware"),
        default="round_robin",
        help=(
            "vLLM router policy. cache_aware pins every sample of one prompt to "
            "a single engine, which idles the other engine when the concurrent "
            "request count stays below router_balance_abs_threshold."
        ),
    )
    parser.add_argument("--extra-pythonpath", action="append", default=[])
    parser.add_argument("--ld-library-path", default=os.environ.get("LD_LIBRARY_PATH", ""))
    parser.add_argument("--wait", action="store_true", help="stream logs until the Ray job exits")
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="permit development runs from dirty repository states",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="write the manifest without submitting"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.rollout_layout = "1p1d" if args.pd else "regular"
    args.group = LEGACY_GROUP_ALIASES.get(args.group, args.group)
    if args.num_rollout <= 0:
        raise ValueError("--num-rollout must be positive")
    if not math.isfinite(args.rollout_temperature) or args.rollout_temperature < 0.0:
        raise ValueError("--rollout-temperature must be finite and nonnegative")
    if not 0.0 < args.rollout_top_p <= 1.0:
        raise ValueError("--rollout-top-p must be in (0, 1]")
    if args.rollout_top_k != -1 and not 1 <= args.rollout_top_k <= 151936:
        raise ValueError("--rollout-top-k must be -1 or in [1, real vocabulary size]")
    if not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("--lr must be finite and positive")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        raise ValueError("--weight-decay must be finite and nonnegative")
    if not math.isfinite(args.kl_loss_coef) or args.kl_loss_coef < 0:
        raise ValueError("--kl-loss-coef must be finite and nonnegative")
    # VIME passes this value to vLLM ParallelConfig.prefill_context_parallel_size.
    # Decode remains ordinary TP; PCP is used for prefill only.
    if args.require_updates and args.num_rollout < 2:
        raise ValueError("--require-updates needs at least two rollouts to check weight resync")
    trajectories_per_rollout = args.rollout_batch_size * args.n_samples_per_prompt
    if args.global_batch_size != trajectories_per_rollout:
        raise ValueError(
            "--global-batch-size must equal --rollout-batch-size * "
            "--n-samples-per-prompt for an exact per-step comparison "
            f"({args.global_batch_size} != {trajectories_per_rollout})"
        )
    if args.use_kl_loss != (args.kl_loss_coef > 0.0):
        raise ValueError(
            "--use-kl-loss requires a positive --kl-loss-coef, and a positive "
            "coefficient requires --use-kl-loss"
        )
    arm = ARMS[args.group]
    topology = _rollout_topology(
        args.rollout_tp_size,
        args.rollout_cp_size,
        tensor_parallel_size=args.tp_size,
        context_parallel_size=args.cp_size,
        rollout_layout=args.rollout_layout,
    )
    vllm_gpu_memory_utilization = (
        float(args.vllm_gpu_memory_utilization)
        if args.vllm_gpu_memory_utilization is not None
        else (
            0.25
            if args.rollout_layout == "1p1d"
            else 0.2 if int(topology["tp"]) == 1 and int(topology["rollout_tp"]) != 1 else 0.4
        )
    )
    if not 0.0 < vllm_gpu_memory_utilization < 1.0:
        raise ValueError("--vllm-gpu-memory-utilization must be between 0 and 1")

    script_dir = Path(__file__).resolve().parent
    rl_kernel_root = _path(args.rl_kernel_root, "RL-Kernel root")
    vime_root = _path(args.vime_root, "VIME root")
    megatron_root = _path(args.megatron_root, "Megatron root")
    model_root = _path(args.model_root, "HF model root")
    ref_load = _path(args.ref_load, "Megatron torch-dist checkpoint")
    prompt_data = _path(args.prompt_data, "prompt data")
    python = _path(args.python, "Python executable")
    ray_bin = _path(args.ray_bin or str(python.parent / "ray"), "Ray executable")
    entrypoint = _path(
        str(script_dir / "aligned_python_entrypoint.sh"), "aligned Python entrypoint"
    )
    pd_config = (
        rl_kernel_root / "examples/vime_qwen3_8b_tp4_cp2_200/vllm_1p1d.yaml"
        if args.rollout_layout == "1p1d"
        else None
    )
    if pd_config is not None and not pd_config.is_file():
        raise FileNotFoundError(f"1p1d vLLM config is missing: {pd_config}")
    repository_state = {
        "rl_kernel": _repository_state(rl_kernel_root),
        "vime": _repository_state(vime_root),
        "megatron": _repository_state(megatron_root),
    }
    dirty_repositories = [name for name, state in repository_state.items() if state["dirty"]]
    if dirty_repositories and not args.allow_dirty:
        raise RuntimeError(
            "refusing a non-reproducible run from dirty repositories: "
            + ", ".join(dirty_repositories)
            + "; commit the changes or pass --allow-dirty for a development run"
        )

    run_id = args.run_id or _default_run_id(args.group, args.num_rollout, args.seed)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", run_id):
        raise ValueError("--run-id may contain only letters, digits, dot, underscore, and dash")
    run_dir = args.output_root.expanduser().resolve() / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    pythonpath = [
        str(rl_kernel_root / "examples"),
        str(rl_kernel_root),
        str(vime_root),
        str(megatron_root),
    ]
    pythonpath.extend(str(Path(item).expanduser().resolve()) for item in args.extra_pythonpath)
    if os.environ.get("PYTHONPATH"):
        pythonpath.extend(item for item in os.environ["PYTHONPATH"].split(os.pathsep) if item)

    max_engine_decode_batch = _max_engine_decode_batch(
        args.rollout_batch_size,
        args.n_samples_per_prompt,
        args.router_policy,
        int(topology["rollout_engines"]),
        args.rollout_layout,
    )
    canonical_tp = int(TOPOLOGY["gpus"])
    vocab_alignment = 128 * canonical_tp
    canonical_vocab_size = ((152064 + vocab_alignment - 1) // vocab_alignment) * vocab_alignment
    env_vars = {
        "RL_KERNEL_ROOT": str(rl_kernel_root),
        "RL_KERNEL_REAL_PYTHON": str(python),
        "PYTHONPATH": os.pathsep.join(dict.fromkeys(pythonpath)),
        "LD_LIBRARY_PATH": args.ld_library_path,
        "PYTHONUNBUFFERED": "1",
        "RAY_DEDUP_LOGS": "0",
        "PYTHONHASHSEED": str(args.seed),
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "NCCL_ALGO": "Ring",
        "NVTE_ALLOW_NONDETERMINISTIC_ALGO": "0",
        "CUBLAS_WORKSPACE_CONFIG": ":16:8",
        "CUBLASLT_WORKSPACE_SIZE": "1",
        "VLLM_BATCH_INVARIANT": "1",
        "RL_KERNEL_VLLM_INTEGRATION": "1",
        "RL_KERNEL_CUDA_ONLY": "1",
        "VIME_RL_KERNEL_STRICT": "1",
        "RL_KERNEL_COMPLETE_SAMPLING_SUPPORT": "1",
        "RL_KERNEL_ATTENTION_CASE": arm.attention_case,
        "RL_KERNEL_FFN_CASE": arm.ffn_case,
        "RL_KERNEL_LOGP_CASE": arm.logp_case,
        # A fixed virtual TP/vocabulary layout keeps reduction boundaries
        # unchanged when physical training or rollout parallelism changes.
        "RL_KERNEL_STRICT_CANONICAL_TP": str(canonical_tp),
        "RL_KERNEL_STRICT_CANONICAL_VOCAB_SIZE": str(canonical_vocab_size),
        "RL_KERNEL_READBACK_DIR": str(run_dir / "readbacks"),
        "RL_KERNEL_MISMATCH_SIDECAR_DIR": str(run_dir / "mismatch-sidecars"),
        "RL_KERNEL_WEIGHT_AUDIT_DIR": str(run_dir / "weight-audit"),
        "RL_KERNEL_VLLM_REAL_VOCAB_SIZE": "151936",
        "RL_KERNEL_VLLM_PADDED_VOCAB_SIZE": str(canonical_vocab_size),
        "RL_KERNEL_VLLM_TEMPERATURE": str(args.rollout_temperature),
        "RL_KERNEL_VLLM_CUDAGRAPH_MAX_CAPTURE_SIZE": str(max_engine_decode_batch),
        "RL_KERNEL_SEED": str(args.seed),
        "RL_KERNEL_ROLLOUT_SEED": str(args.rollout_seed),
        "RL_KERNEL_CANONICAL_CP_GRAD": (
            "1"
            if all(case == "R/R" for case in (arm.attention_case, arm.ffn_case, arm.logp_case))
            else "0"
        ),
        "RL_KERNEL_RUN_ID": run_id,
    }
    if os.environ.get("CUDNN_FRONTEND_CUDART_LIB_NAME"):
        env_vars["CUDNN_FRONTEND_CUDART_LIB_NAME"] = os.environ["CUDNN_FRONTEND_CUDART_LIB_NAME"]

    train_command = [
        str(entrypoint),
        "train.py",
        "--train-backend",
        "megatron",
        "--actor-num-nodes",
        "1",
        "--actor-num-gpus-per-node",
        str(topology["actor_gpus"]),
        "--rollout-num-gpus",
        str(topology["rollout_gpus"]),
        "--colocate",
        "--offload-train" if topology["offload_train"] else "--no-offload-train",
        "--offload-rollout",
        *MODEL_ARGS,
        "--hf-checkpoint",
        str(model_root),
        "--ref-load",
        str(ref_load),
        "--load",
        str(run_dir / "initial-load"),
        "--prompt-data",
        str(prompt_data),
        "--input-key",
        "prompt",
        "--label-key",
        "label",
        "--apply-chat-template",
        "--rollout-shuffle",
        "--rm-type",
        "deepscaler",
        "--advantage-estimator",
        "grpo",
        "--num-rollout",
        str(args.num_rollout),
        "--rollout-batch-size",
        str(args.rollout_batch_size),
        "--n-samples-per-prompt",
        str(args.n_samples_per_prompt),
        "--rollout-max-response-len",
        str(args.max_response_len),
        "--rollout-temperature",
        str(args.rollout_temperature),
        "--rollout-top-p",
        str(args.rollout_top_p),
        "--rollout-top-k",
        str(args.rollout_top_k),
        "--optimizer",
        "adam",
        "--lr",
        str(args.lr),
        "--lr-decay-style",
        "constant",
        "--weight-decay",
        str(args.weight_decay),
        "--adam-beta1",
        "0.9",
        "--adam-beta2",
        "0.98",
        "--entropy-coef",
        "0",
        "--global-batch-size",
        str(args.global_batch_size),
        "--balance-data",
        "--tensor-model-parallel-size",
        str(topology["tp"]),
        "--make-vocab-size-divisible-by",
        str(128 * canonical_tp // int(topology["tp"])),
        "--context-parallel-size",
        str(topology["cp"]),
        "--cp-comm-type",
        "p2p",
        "--pipeline-model-parallel-size",
        "1",
        "--expert-model-parallel-size",
        "1",
        "--expert-tensor-parallel-size",
        "1",
        "--use-dynamic-batch-size",
        "--max-tokens-per-gpu",
        str(args.max_tokens_per_gpu),
        "--recompute-granularity",
        "full",
        "--recompute-method",
        "uniform",
        "--recompute-num-layers",
        "1",
        "--custom-megatron-init-path",
        "rl_engine.integrations.engines.train.megatron.runtime.initialize_from_environment",
        "--save-debug-train-data",
        str(run_dir / "train-data" / "{rollout_id}.rank{rank}.pt"),
        "--update-weight-mode",
        "full",
        "--update-weight-transport",
        "disk",
        "--update-weight-disk-dir",
        str(run_dir / "weight-updates"),
        *_linear_logp_provider_args(arm),
        "--no-save-optim",
        "--attention-dropout",
        "0.0",
        "--hidden-dropout",
        "0.0",
        "--transformer-impl",
        "transformer_engine",
        "--no-persist-layer-norm",
        "--no-gradient-accumulation-fusion",
        "--no-rope-fusion",
        "--attention-softmax-in-fp32",
        "--attention-backend",
        MEGATRON_ATTENTION_BACKEND,
        "--router-policy",
        args.router_policy,
        "--rollout-num-gpus-per-engine",
        str(topology["rollout_gpus_per_engine"]),
        "--vllm-prefill-context-parallel-size",
        str(topology["rollout_cp"]),
        "--vllm-gpu-memory-utilization",
        str(vllm_gpu_memory_utilization),
        "--vllm-logprobs-mode",
        "processed_logprobs",
        *_mismatch_metrics_args(),
    ]
    if pd_config is not None:
        train_command.extend(["--vllm-config", str(pd_config)])
    if arm.framework_use_rollout_logprobs:
        train_command.append("--use-rollout-logprobs")
    if args.require_updates:
        train_command.extend(
            [
                "--custom-update-weight-post-write-path",
                "vime_qwen3_8b_tp4_cp2_200.weight_audit.record_weight_update",
            ]
        )
    if args.use_kl_loss:
        train_command.extend(["--use-kl-loss", "--kl-loss-coef", str(args.kl_loss_coef)])
    if {arm.attention_case, arm.ffn_case, arm.logp_case} == {"R/R"}:
        train_command.extend(
            [
                "--ci-test",
                "--ci-disable-kl-checker",
                "--ci-train-rollout-logprob-abs-diff-threshold",
                "0",
            ]
        )
    submission_id = f"vime200-{run_id}"
    runtime_env = {"env_vars": env_vars}
    ray_command = [
        str(ray_bin),
        "job",
        "submit",
        f"--address={args.ray_address}",
        "--submission-id",
        submission_id,
        "--runtime-env-json",
        json.dumps(runtime_env, separators=(",", ":")),
        "--metadata-json",
        json.dumps({"group": args.group, "run_id": run_id}),
        "--working-dir",
        str(vime_root),
    ]
    if not args.wait:
        ray_command.append("--no-wait")
    ray_command.extend(["--", *train_command])

    manifest = {
        "schema_version": RUN_MANIFEST_SCHEMA,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "planned" if args.dry_run else "submitting",
        "run_id": run_id,
        "submission_id": submission_id,
        "arm": asdict(arm),
        "num_rollout": args.num_rollout,
        "seed": args.seed,
        "rollout_seed": args.rollout_seed,
        "topology": topology,
        "batching": {
            "rollout_batch_size": args.rollout_batch_size,
            "n_samples_per_prompt": args.n_samples_per_prompt,
            "global_batch_size": args.global_batch_size,
            "max_response_len": args.max_response_len,
            "max_tokens_per_gpu": args.max_tokens_per_gpu,
        },
        "sampling": {
            "temperature": args.rollout_temperature,
            "top_p": args.rollout_top_p,
            "top_k": args.rollout_top_k,
            "support": "complete_recomputed",
        },
        "algorithm": {
            "optimizer": {"name": "adam", "lr": args.lr, "weight_decay": args.weight_decay},
            "require_updates": args.require_updates,
            "advantage_estimator": "grpo",
            "reward_model": "deepscaler",
            "reference_model": {
                "enabled": args.use_kl_loss,
                "mode": "kl_loss" if args.use_kl_loss else None,
                "distribution": "full_vocabulary_temperature_scaled",
                "coefficient": args.kl_loss_coef,
            },
        },
        "snapshotting": {
            "train_data_every_step": True,
            "template": str(run_dir / "train-data" / "{rollout_id}.rank{rank}.pt"),
            "full_model_checkpoint_every_step": False,
        },
        "rollout_routing": {
            "layout": args.rollout_layout,
            "vllm_config": str(pd_config) if pd_config is not None else None,
            "vllm_config_sha256": _sha256(pd_config) if pd_config is not None else None,
            "server_groups": (
                [
                    {"worker_type": role, "num_gpus": 4, "num_gpus_per_engine": 4}
                    for role in ("prefill", "decode")
                ]
                if pd_config is not None
                else None
            ),
            "router_policy": args.router_policy,
            "engine_count": topology["rollout_engines"],
            "tensor_parallel_size": topology["rollout_tp"],
            "prefill_context_parallel_size": topology["rollout_cp"],
        },
        "training_memory": {
            "recompute_granularity": "full",
            "recompute_method": "uniform",
            "recompute_num_layers": 1,
        },
        "vllm_execution": {
            "cudagraph_required": True,
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "capture_sizes": list(range(1, max_engine_decode_batch + 1)),
            "enforce_eager": False,
            "gpu_memory_utilization": vllm_gpu_memory_utilization,
        },
        "paths": {
            "run_dir": str(run_dir),
            "rl_kernel_root": str(rl_kernel_root),
            "vime_root": str(vime_root),
            "megatron_root": str(megatron_root),
            "model_root": str(model_root),
            "ref_load": str(ref_load),
            "prompt_data": str(prompt_data),
        },
        "revisions": {name: state["revision"] for name, state in repository_state.items()},
        "repository_state": repository_state,
        "prompt_data_sha256": _sha256(prompt_data),
        "gpu_inventory": _gpu_inventory(),
        "runtime_env": runtime_env,
        "train_command": train_command,
        "ray_command": ray_command,
    }
    manifest_path = run_dir / "manifest.json"
    _write_json(manifest_path, manifest)

    if args.dry_run:
        print(
            json.dumps(
                {
                    "status": "planned",
                    "run_dir": str(run_dir),
                    "manifest": str(manifest_path),
                }
            )
        )
        return 0

    result = _submit_ray_job(
        ray_command, wait=args.wait, run_dir=run_dir, ray_address=args.ray_address
    )
    if args.wait:
        status_result = subprocess.run(
            [
                str(ray_bin),
                "job",
                "status",
                f"--address={args.ray_address}",
                submission_id,
            ],
            capture_output=True,
            text=True,
            env={**os.environ, "RAY_API_SERVER_ADDRESS": args.ray_address},
        )
        status_text = status_result.stdout
        if status_result.stderr:
            status_text += "\n" if status_text and not status_text.endswith("\n") else ""
            status_text += status_result.stderr
        (run_dir / "ray-status.txt").write_text(status_text, encoding="utf-8")
    manifest["submission"] = {
        "returncode": result.returncode,
        "stdout": result.stdout,
        "stderr": result.stderr,
    }
    manifest["status"] = "submitted" if result.returncode == 0 else "submission_failed"
    _write_json(manifest_path, manifest)
    if not args.wait:
        print(result.stdout, end="")
        print(result.stderr, end="", file=sys.stderr)
    print(
        json.dumps(
            {
                "status": manifest["status"],
                "submission_id": submission_id,
                "run_dir": str(run_dir),
            }
        )
    )
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
