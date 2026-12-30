# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""End-to-end CUDA BF16 acceptance harness for Qwen4-35B-A3B (QW4-61).

Implements the provenance, paired A/B matching, raw teacher-forced parity, and
performance summary checks required by RFC #923 section 7, plus a real 40-layer
BF16 vLLM rollout probe comparing ``kv_cache_dtype="nvfp4"`` (``BF16_KV_FP4``)
against ``kv_cache_dtype="auto"`` (``BF16_KV_FP4_OFF``) without MXFP4/MXFP8
expert quantization.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from rl_engine.contracts.profiles.precision.qwen4 import Endpoint, PrecisionPair, Profile
from rl_engine.integrations.qwen4.verl_veomni.kv_fp4 import DEFAULT_KV_RECIPE_ID
from rl_engine.models.qwen4.spec import (
    CONFIG_SHA256,
    MODEL_ID,
    REVISIONS,
    TOKENIZER_SHA256,
    validate_architecture,
)
from rl_engine.validation.models.qwen4_strict_logp_gate import (
    LayerTraceRecord,
    WeightVersionMeta,
    evaluate_qwen4_strict_logp_gate,
)

DEFAULT_PROMPTS: tuple[str, ...] = (
    "Explain in two concise sentences why bitwise train-rollout consistency stabilizes GRPO.",
    "Solve step by step: if 3x + 7 = 22, what is x^2 - 4?",
    "Write a Python one-liner that returns unique sorted integers from a list.",
    "Summarize the difference between Gated DeltaNet recurrent state and paged KV cache.",
)

PINNED_VERL_REVISION = "73b8661"
THROUGHPUT_PLANNING_THRESHOLD = 0.90


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _pkg_version(name: str) -> str | None:
    try:
        mod = importlib.import_module(name)
    except Exception:
        return None
    return str(getattr(mod, "__version__", "unknown"))


def _nvidia_driver_version() -> str | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
            timeout=5,
        )
        lines = [line.strip() for line in out.splitlines() if line.strip()]
        return lines[0] if lines else None
    except Exception:
        return None


@dataclass(frozen=True)
class ProvenanceRecord:
    """Pinned software, hardware, checkpoint, and topology identity for a QW4-61 run."""

    model_id: str
    checkpoint_dir: str
    config_sha256: str
    tokenizer_sha256: str
    config_matches_qw4_01: bool
    tokenizer_matches_qw4_01: bool
    pinned_revisions: dict[str, str]
    gpu_name: str
    gpu_count: int
    sm_capability: str
    driver_version: str | None
    cuda_version: str | None
    python_version: str
    versions: dict[str, str | None]
    topology: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def collect_provenance(
    checkpoint_dir: str | Path,
    *,
    fsdp_size: int = 1,
    ep_size: int = 1,
    sp_size: int = 1,
    ple_parallel_size: int = 1,
    rollout_tp_size: int = 1,
    verify_qw4_01: bool = True,
) -> ProvenanceRecord:
    """Verify Qwen4-35B-A3B checkpoint metadata and record runtime provenance."""
    ckpt = Path(checkpoint_dir)
    cfg_path = ckpt / "config.json"
    tok_path = ckpt / "tokenizer_config.json"
    cfg_sha = _sha256_file(cfg_path)
    tok_sha = _sha256_file(tok_path)
    cfg_ok = cfg_sha == CONFIG_SHA256
    tok_ok = tok_sha == TOKENIZER_SHA256
    if verify_qw4_01:
        if not cfg_ok:
            raise ValueError(f"config.json SHA-256 mismatch: {cfg_sha} != {CONFIG_SHA256}")
        if not tok_ok:
            raise ValueError(
                f"tokenizer_config.json SHA-256 mismatch: {tok_sha} != {TOKENIZER_SHA256}"
            )
        validate_architecture(
            json.loads(cfg_path.read_text()),
            json.loads(tok_path.read_text()),
            trust_remote_code=True,
        )

    gpu_name = "cpu"
    gpu_count = 0
    sm_cap = "none"
    if torch.cuda.is_available():
        gpu_count = torch.cuda.device_count()
        gpu_name = torch.cuda.get_device_name(0)
        major, minor = torch.cuda.get_device_capability(0)
        sm_cap = f"sm_{major}{minor}"

    versions = {
        pkg: _pkg_version(pkg)
        for pkg in (
            "torch",
            "triton",
            "vllm",
            "transformers",
            "safetensors",
            "flashinfer",
            "verl",
            "veomni",
            "fla",
        )
    }
    return ProvenanceRecord(
        model_id=MODEL_ID,
        checkpoint_dir=str(ckpt),
        config_sha256=cfg_sha,
        tokenizer_sha256=tok_sha,
        config_matches_qw4_01=cfg_ok,
        tokenizer_matches_qw4_01=tok_ok,
        pinned_revisions={**REVISIONS, "verl": PINNED_VERL_REVISION},
        gpu_name=gpu_name,
        gpu_count=gpu_count,
        sm_capability=sm_cap,
        driver_version=_nvidia_driver_version(),
        cuda_version=torch.version.cuda,
        python_version=sys.version.split()[0],
        versions=versions,
        topology={
            "fsdp_size": fsdp_size,
            "ep_size": ep_size,
            "sp_size": sp_size,
            "ple_parallel_size": ple_parallel_size,
            "rollout_tp_size": rollout_tp_size,
            "gpu_model": gpu_name,
        },
    )


@dataclass(frozen=True)
class MatchSpec:
    """Configuration snapshot for one arm (Path A or Path B) of a paired GRPO run."""

    arm_name: str
    model_engine: str
    checkpoint_sha256: str
    grpo_config: dict[str, Any]
    parallelism: dict[str, int]
    prompt_set_sha256: str
    sampling: dict[str, Any]
    precision: PrecisionPair
    rollout_correction_enabled: bool = False
    r3_replay_enabled: bool = True
    qsa_replay_enabled: bool = True


def _dict_diff(left: Mapping[str, Any], right: Mapping[str, Any], prefix: str) -> list[str]:
    diffs: list[str] = []
    for key in sorted(set(left) | set(right)):
        if key not in left:
            diffs.append(f"{prefix}.{key}: missing in Path A")
        elif key not in right:
            diffs.append(f"{prefix}.{key}: missing in Path B")
        elif left[key] != right[key]:
            diffs.append(f"{prefix}.{key}: A={left[key]!r} vs B={right[key]!r}")
    return diffs


def validate_ab_pair(
    path_a: MatchSpec,
    path_b: MatchSpec,
    *,
    require_release_profile: bool = True,
) -> dict[str, Any]:
    """Validate that Path A (veomni) and Path B (rlkernel) are fairly matched."""
    errors: list[str] = []
    if path_a.model_engine != "veomni":
        errors.append(f"Path A model_engine must be 'veomni', got {path_a.model_engine!r}")
    if path_b.model_engine != "rlkernel":
        errors.append(f"Path B model_engine must be 'rlkernel', got {path_b.model_engine!r}")
    if path_a.checkpoint_sha256 != path_b.checkpoint_sha256:
        errors.append(
            f"checkpoint_sha256 mismatch: A={path_a.checkpoint_sha256} vs "
            f"B={path_b.checkpoint_sha256}"
        )
    if path_a.prompt_set_sha256 != path_b.prompt_set_sha256:
        errors.append(
            f"prompt_set_sha256 mismatch: A={path_a.prompt_set_sha256} vs "
            f"B={path_b.prompt_set_sha256}"
        )
    errors.extend(_dict_diff(path_a.grpo_config, path_b.grpo_config, "grpo_config"))
    errors.extend(_dict_diff(path_a.parallelism, path_b.parallelism, "parallelism"))
    errors.extend(_dict_diff(path_a.sampling, path_b.sampling, "sampling"))
    if path_a.r3_replay_enabled != path_b.r3_replay_enabled:
        errors.append(
            f"r3_replay_enabled mismatch: A={path_a.r3_replay_enabled} vs "
            f"B={path_b.r3_replay_enabled}"
        )
    if path_a.qsa_replay_enabled != path_b.qsa_replay_enabled:
        errors.append(
            f"qsa_replay_enabled mismatch: A={path_a.qsa_replay_enabled} vs "
            f"B={path_b.qsa_replay_enabled}"
        )
    if path_a.rollout_correction_enabled or path_b.rollout_correction_enabled:
        errors.append("rollout correction must be disabled on both arms of the strict gate")

    for label, spec in (("Path A", path_a), ("Path B", path_b)):
        pair = spec.precision
        if pair.backend != "cuda":
            errors.append(f"{label} requires CUDA backend for QW4-61, got {pair.backend!r}")
        if pair.policy.comparison_only:
            errors.append(
                f"{label} precision profile {pair.profile.value} is comparison_only "
                f"(differences={pair.differences()}, low={pair.low_precision_axes()})"
            )
        if require_release_profile and pair.profile != Profile.BF16_KV_FP4:
            errors.append(f"{label} requires release profile BF16_KV_FP4, got {pair.profile.value}")

    if path_a.precision != path_b.precision:
        errors.append(f"precision mismatch: A={path_a.precision} vs B={path_b.precision}")

    if errors:
        raise ValueError("Invalid QW4-61 A/B pair:\n- " + "\n- ".join(errors))

    return {
        "valid": True,
        "profile": path_b.precision.profile.value,
        "profile_id": path_b.precision.profile_id,
        "release_gate": path_b.precision.policy.release_gate,
        "diagnostic_only": path_b.precision.policy.diagnostic_only,
    }


@dataclass(frozen=True)
class TeacherForcedParityReport:
    """Raw selected-token logprob parity between two endpoints (no IS/centering)."""

    total_tokens: int
    bit_mismatch_count: int
    mismatch_rate: float
    all_finite: bool
    max_abs_diff: float
    mean_abs_diff: float
    k3_kl: float
    strict_pass: bool
    rollout_correction_applied: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_teacher_forced_parity(
    actor_logprobs: torch.Tensor,
    rollout_logprobs: torch.Tensor,
    *,
    rollout_correction_applied: bool = False,
) -> TeacherForcedParityReport:
    """Compare raw FP32 selected-token logprobs bitwise across identical tokens."""
    a = actor_logprobs.detach().to(dtype=torch.float32).reshape(-1).cpu()
    b = rollout_logprobs.detach().to(dtype=torch.float32).reshape(-1).cpu()
    if a.shape != b.shape:
        raise ValueError(f"logprob shape mismatch: actor={tuple(a.shape)} rollout={tuple(b.shape)}")
    total = int(a.numel())
    if total == 0:
        raise ValueError("cannot evaluate parity on zero tokens")
    all_finite = bool(torch.isfinite(a).all() and torch.isfinite(b).all())
    bit_mismatch = int((a.view(torch.int32) != b.view(torch.int32)).sum().item())
    if all_finite:
        diff = (a - b).abs()
        max_abs = float(diff.max().item())
        mean_abs = float(diff.mean().item())
        # k3 KL estimator in float64 (matching qwen4_strict_logp_gate):
        # E[exp(log_a - log_b) - 1 - (log_a - log_b)]
        delta = a.double() - b.double()
        k3 = (
            float("inf")
            if float(delta.max().item()) > 700.0
            else float((torch.exp(delta) - 1.0 - delta).mean().item())
        )
    else:
        max_abs = float("nan")
        mean_abs = float("nan")
        k3 = float("nan")
    strict_pass = all_finite and bit_mismatch == 0 and not rollout_correction_applied
    return TeacherForcedParityReport(
        total_tokens=total,
        bit_mismatch_count=bit_mismatch,
        mismatch_rate=bit_mismatch / float(total),
        all_finite=all_finite,
        max_abs_diff=max_abs,
        mean_abs_diff=mean_abs,
        k3_kl=k3,
        strict_pass=strict_pass,
        rollout_correction_applied=rollout_correction_applied,
    )


@dataclass(frozen=True)
class StepPerfMetrics:
    """Timing, throughput, and peak memory summary for one GRPO step."""

    step: int
    step_time_s: float
    gen_time_s: float
    recompute_time_s: float
    update_time_s: float
    sync_time_s: float
    total_tokens: int
    peak_mem_gib: float


def summarize_ab_perf(
    path_a_steps: Sequence[StepPerfMetrics],
    path_b_steps: Sequence[StepPerfMetrics],
) -> dict[str, Any]:
    """Summarize paired Path A vs Path B throughput, step time, and peak memory."""
    if not path_a_steps or not path_b_steps:
        raise ValueError("both path_a_steps and path_b_steps must be non-empty")
    if len(path_a_steps) != len(path_b_steps):
        raise ValueError(
            f"paired comparison requires equal step counts: "
            f"A={len(path_a_steps)} vs B={len(path_b_steps)}"
        )

    def _agg(steps: Sequence[StepPerfMetrics]) -> dict[str, float]:
        n = float(len(steps))
        total_s = sum(s.step_time_s for s in steps)
        total_tok = sum(s.total_tokens for s in steps)
        return {
            "steps": len(steps),
            "mean_step_time_s": total_s / n,
            "mean_gen_time_s": sum(s.gen_time_s for s in steps) / n,
            "mean_recompute_time_s": sum(s.recompute_time_s for s in steps) / n,
            "mean_update_time_s": sum(s.update_time_s for s in steps) / n,
            "mean_sync_time_s": sum(s.sync_time_s for s in steps) / n,
            "throughput_tok_per_s": total_tok / max(1e-9, total_s),
            "max_peak_mem_gib": max(s.peak_mem_gib for s in steps),
        }

    a = _agg(path_a_steps)
    b = _agg(path_b_steps)
    ratio = b["throughput_tok_per_s"] / max(1e-9, a["throughput_tok_per_s"])
    return {
        "path_a": a,
        "path_b": b,
        "path_b_vs_a_throughput_ratio": ratio,
        "meets_90pct_planning_threshold": ratio >= THROUGHPUT_PLANNING_THRESHOLD,
        "threshold": THROUGHPUT_PLANNING_THRESHOLD,
    }


def evaluate_strict_gate_with_qw4_53(
    *,
    rollout_logprobs: torch.Tensor,
    actor_logprobs: torch.Tensor,
    weight_version: WeightVersionMeta | Mapping[str, Any],
    active_mask: torch.Tensor | None = None,
    rollout_traces: Sequence[LayerTraceRecord | Mapping[str, Any]] = (),
    actor_traces: Sequence[LayerTraceRecord | Mapping[str, Any]] = (),
    precision_pair: PrecisionPair | Mapping[str, Any] | None = None,
    require_release_profile: bool = False,
    require_traces: bool = True,
) -> dict[str, Any]:
    """Delegate strict bitwise logprob gating to merged QW4-53 (#1136)."""
    return evaluate_qwen4_strict_logp_gate(
        rollout_logprobs=rollout_logprobs,
        actor_logprobs=actor_logprobs,
        weight_version=weight_version,
        active_mask=active_mask,
        rollout_traces=rollout_traces,
        actor_traces=actor_traces,
        precision_pair=precision_pair,
        require_release_profile=require_release_profile,
        require_traces=require_traces,
    )


def compare_with_qw4_65(
    native: Mapping[str, Any],
    rlk: Mapping[str, Any],
    *,
    warmup: int = 0,
    repeat_native: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Delegate paired GRPO perf comparison to merged QW4-65 (#1120)."""
    from benchmarks.e2e.qwen4_perf import compare

    return compare(native, rlk, warmup=warmup, repeat_native=repeat_native)


def _extract_prompt_logprobs(output: Any) -> tuple[list[int], list[float]]:
    """Extract per-token chosen prompt token IDs and logprobs (skipping position 0)."""
    plps = output.prompt_logprobs or []
    token_ids = output.prompt_token_ids or []
    scored_ids: list[int] = []
    vals: list[float] = []
    for pos in range(1, len(token_ids)):
        if pos >= len(plps) or plps[pos] is None:
            raise ValueError(f"missing prompt_logprobs entry at position {pos}")
        entry = plps[pos]
        tok_id = token_ids[pos]
        if tok_id not in entry:
            raise ValueError(f"missing chosen token {tok_id} in prompt_logprobs[{pos}]")
        scored_ids.append(int(tok_id))
        vals.append(float(entry[tok_id].logprob))
    return scored_ids, vals


def _run_single_vllm_kv_probe(
    checkpoint_dir: str,
    prompts: Sequence[str],
    *,
    tp_size: int,
    kv_cache_dtype: str,
    max_model_len: int,
    gpu_memory_utilization: float,
) -> dict[str, Any]:
    """Launch one real 40-layer BF16 vLLM instance and collect teacher-forced logprobs."""
    import gc

    from vllm import LLM, SamplingParams

    t0 = time.perf_counter()
    llm = LLM(
        model=checkpoint_dir,
        dtype="bfloat16",
        quantization=None,
        kv_cache_dtype=kv_cache_dtype,
        tensor_parallel_size=tp_size,
        max_model_len=max_model_len,
        max_num_seqs=4,
        gpu_memory_utilization=gpu_memory_utilization,
        trust_remote_code=True,
        enforce_eager=True,
        enable_prefix_caching=False,
        disable_log_stats=False,
    )
    load_s = time.perf_counter() - t0

    params = SamplingParams(
        temperature=0.0,
        max_tokens=1,
        prompt_logprobs=1,
    )
    t1 = time.perf_counter()
    outputs = llm.generate(list(prompts), params)
    gen_s = time.perf_counter() - t1

    per_prompt_ids: list[list[int]] = []
    per_prompt_lps: list[list[float]] = []
    prompt_tokens = 0
    for out in outputs:
        prompt_tokens += len(out.prompt_token_ids or [])
        ids, lps = _extract_prompt_logprobs(out)
        per_prompt_ids.append(ids)
        per_prompt_lps.append(lps)

    # Query nvidia-smi for real multi-process worker VRAM footprint.
    used_mib: list[int] = []
    try:
        smi = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        )
        used_mib = [int(x.strip()) for x in smi.splitlines() if x.strip()]
    except Exception:
        used_mib = []

    flat_lps = [v for row in per_prompt_lps for v in row]
    result = {
        "kv_cache_dtype": kv_cache_dtype,
        "load_time_s": round(load_s, 3),
        "gen_time_s": round(gen_s, 3),
        "prompt_tokens": prompt_tokens,
        "prompt_tok_per_s": round(prompt_tokens / max(1e-9, gen_s), 2),
        "num_logprob_tokens": len(flat_lps),
        "all_finite": all(math.isfinite(v) for v in flat_lps),
        "gpu_memory_used_mib_snapshot": used_mib,
        "prompt_token_ids": per_prompt_ids,
        "prompt_logprobs": per_prompt_lps,
    }

    # Tear down workers cleanly before loading the next KV profile.
    del llm
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    time.sleep(2.0)
    return result


def run_vllm_rollout_probe(
    checkpoint_dir: str,
    *,
    tp_size: int,
    kv_cache_dtypes: Sequence[str],
    max_model_len: int,
    gpu_memory_utilization: float,
    out_json: str | Path,
) -> dict[str, Any]:
    """Run 40-layer BF16 vLLM teacher-forced probe across KV cache modes."""
    prov = collect_provenance(
        checkpoint_dir,
        rollout_tp_size=tp_size,
        verify_qw4_01=True,
    )
    prompt_hash = hashlib.sha256("\n".join(DEFAULT_PROMPTS).encode("utf-8")).hexdigest()

    # Run each KV dtype in an isolated subprocess so vLLM frees all TP GPU memory reliably.
    runs: dict[str, dict[str, Any]] = {}
    out_path = Path(out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for kv_dtype in kv_cache_dtypes:
        sub_json = out_path.with_name(f"{out_path.stem}.{kv_dtype}.json")
        cmd = [
            sys.executable,
            __file__,
            "--mode",
            "vllm-single-kv",
            "--checkpoint",
            checkpoint_dir,
            "--tp-size",
            str(tp_size),
            "--kv-cache-dtype",
            kv_dtype,
            "--max-model-len",
            str(max_model_len),
            "--gpu-memory-utilization",
            str(gpu_memory_utilization),
            "--out-json",
            str(sub_json),
        ]
        subprocess.run(cmd, check=True)
        runs[kv_dtype] = json.loads(sub_json.read_text())

    comparisons: dict[str, Any] = {}
    if "nvfp4" in runs and "auto" in runs:
        auto_ids = runs["auto"]["prompt_token_ids"]
        nvfp4_ids = runs["nvfp4"]["prompt_token_ids"]
        if nvfp4_ids != auto_ids:
            raise ValueError("nvfp4 token alignment differs from auto run")
        auto_lens = [len(row) for row in runs["auto"]["prompt_logprobs"]]
        nvfp4_lens = [len(row) for row in runs["nvfp4"]["prompt_logprobs"]]
        if nvfp4_lens != auto_lens:
            raise ValueError(
                f"per-prompt logprob length mismatch: nvfp4={nvfp4_lens} vs auto={auto_lens}"
            )
        lp_nvfp4 = torch.tensor(
            [v for row in runs["nvfp4"]["prompt_logprobs"] for v in row], dtype=torch.float32
        )
        lp_auto = torch.tensor(
            [v for row in runs["auto"]["prompt_logprobs"] for v in row], dtype=torch.float32
        )
        comparisons["nvfp4_vs_auto"] = evaluate_teacher_forced_parity(
            lp_auto, lp_nvfp4, rollout_correction_applied=False
        ).to_dict()

    # Strip full per-token arrays from top-level summary artifact for compactness.
    compact_runs = {
        k: {rk: rv for rk, rv in v.items() if rk not in ("prompt_logprobs", "prompt_token_ids")}
        for k, v in runs.items()
    }
    report = {
        "work_item": "QW4-61",
        "stage": "rollout_probe_40l_bf16",
        "provenance": prov.to_dict(),
        "prompt_set_sha256": prompt_hash,
        "num_prompts": len(DEFAULT_PROMPTS),
        "quantization": None,
        "dtype": "bfloat16",
        "tp_size": tp_size,
        "max_model_len": max_model_len,
        "gpu_memory_utilization": gpu_memory_utilization,
        "runs": compact_runs,
        "comparisons": comparisons,
    }
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    return report


def _make_sample_endpoint(sha256: str, *, kv_fp4: bool) -> Endpoint:
    return Endpoint(
        kv_fp4=kv_fp4,
        kv_recipe_id=DEFAULT_KV_RECIPE_ID if kv_fp4 else None,
        gdn_state_dtype="float32",
        qsa_indexer_dtype="bfloat16",
        ple_storage_dtype="bfloat16",
        ple_frozen=True,
        checkpoint_format="bf16",
        weight_sha256=sha256,
    )


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="QW4-61 CUDA BF16 E2E acceptance harness")
    ap.add_argument(
        "--mode",
        choices=("preflight", "vllm-rollout-probe", "vllm-single-kv", "evaluate-ab"),
        required=True,
    )
    ap.add_argument("--checkpoint", default="/aic-efs/aic-infer/models/vlm/Qwen4-35B-A3B")
    ap.add_argument("--fsdp-size", type=int, default=1)
    ap.add_argument("--ep-size", type=int, default=1)
    ap.add_argument("--sp-size", type=int, default=1)
    ap.add_argument("--ple-parallel-size", type=int, default=1)
    ap.add_argument("--tp-size", type=int, default=2)
    ap.add_argument("--kv-cache-dtype", default="nvfp4")
    ap.add_argument("--kv-cache-dtypes", default="nvfp4,auto")
    ap.add_argument("--max-model-len", type=int, default=2048)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.55)
    ap.add_argument("--out-json", default="/data3/cuigeng/tmp/qw4_61_runs/result.json")
    ap.add_argument("--path-a-json")
    ap.add_argument("--path-b-json")
    args = ap.parse_args(argv)

    if args.mode == "preflight":
        prov = collect_provenance(
            args.checkpoint,
            fsdp_size=args.fsdp_size,
            ep_size=args.ep_size,
            sp_size=args.sp_size,
            ple_parallel_size=args.ple_parallel_size,
            rollout_tp_size=args.tp_size,
            verify_qw4_01=True,
        )
        print(json.dumps(prov.to_dict(), indent=2))
        return 0

    if args.mode == "vllm-single-kv":
        res = _run_single_vllm_kv_probe(
            args.checkpoint,
            DEFAULT_PROMPTS,
            tp_size=args.tp_size,
            kv_cache_dtype=args.kv_cache_dtype,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
        )
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, indent=2) + "\n")
        return 0

    if args.mode == "vllm-rollout-probe":
        kv_list = [x.strip() for x in args.kv_cache_dtypes.split(",") if x.strip()]
        report = run_vllm_rollout_probe(
            args.checkpoint,
            tp_size=args.tp_size,
            kv_cache_dtypes=kv_list,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            out_json=args.out_json,
        )
        print(json.dumps(report, indent=2))
        return 0

    if args.mode == "evaluate-ab":
        if not args.path_a_json or not args.path_b_json:
            raise SystemExit("--path-a-json and --path-b-json are required for evaluate-ab")
        data_a = json.loads(Path(args.path_a_json).read_text())
        data_b = json.loads(Path(args.path_b_json).read_text())
        steps_a = [StepPerfMetrics(**s) for s in data_a["steps"]]
        steps_b = [StepPerfMetrics(**s) for s in data_b["steps"]]
        summary = summarize_ab_perf(steps_a, steps_b)
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
