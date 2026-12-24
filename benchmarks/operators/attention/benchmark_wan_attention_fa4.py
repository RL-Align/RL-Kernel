# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Wan 2.1/2.2 strict FA4 attention benchmark and H20 qualification.

``--qualify`` is the single mandatory GPU qualification command for RFC #1352
row 12.  It checks the 32,760-token matrix (accuracy against the query-chunked
FP32 reference, forward/backward exact repeats, alone-vs-batch equality) and
reports ``forward`` and ``forward+backward`` latency/peak memory using the
RFC timing protocol.  Any failure exits nonzero and is recorded in the JSON
report.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Keep the default RL-Kernel logger on stderr so ``--json`` stdout stays parseable.
os.environ.setdefault("RL_KERNEL_LOG_STREAM", "stderr")

from rl_engine.backends.cuda.model_specific.wan.fa4_attention import (  # noqa: E402
    WanAttentionFA4,
)
from rl_engine.validation.operators.wan_attention_fa4 import (  # noqa: E402
    CHUNK_SIZE,
    PARITY_SHAPES,
    QUALIFY_SHAPES,
    WanAttentionInputs,
    WanAttentionReferenceResult,
    WanAttentionShape,
    bits_equal,
    check_reference_rms,
    chunked_fp32_attention_reference,
    chunked_reference_parity,
    compare_attention_results,
    make_wan_inputs,
    ws1_contract_provenance,
)


def _result_mapping(result: WanAttentionReferenceResult) -> dict[str, torch.Tensor]:
    return {"out": result.out, "dq": result.dq, "dk": result.dk, "dv": result.dv}


def _results_bits_equal(
    actual: WanAttentionReferenceResult,
    expected: WanAttentionReferenceResult,
) -> bool:
    return all(
        bits_equal(actual_map, expected_map)
        for actual_map, expected_map in zip(
            _result_mapping(actual).values(),
            _result_mapping(expected).values(),
            strict=True,
        )
    )


def _run_candidate(
    wrapper: WanAttentionFA4,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    grad_out: torch.Tensor,
    *,
    with_lse: bool = False,
) -> tuple[WanAttentionReferenceResult, torch.Tensor | None]:
    q_leaf = q.detach().requires_grad_(True)
    k_leaf = k.detach().requires_grad_(True)
    v_leaf = v.detach().requires_grad_(True)
    with torch.enable_grad():
        if with_lse:
            result = wrapper.forward_with_lse(q_leaf, k_leaf, v_leaf)
            out = result.out
            lse = result.lse
        else:
            out = wrapper(q_leaf, k_leaf, v_leaf)
            lse = None
        dq, dk, dv = torch.autograd.grad(out, (q_leaf, k_leaf, v_leaf), grad_out)
    return (
        WanAttentionReferenceResult(
            out=out.detach(),
            dq=dq.detach(),
            dk=dk.detach(),
            dv=dv.detach(),
        ),
        lse,
    )


def _run_forward_only(
    wrapper: WanAttentionFA4,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> torch.Tensor:
    with torch.no_grad():
        return wrapper(q, k, v)


def _lse_report(
    lse: torch.Tensor | None,
    *,
    batch: int,
    heads: int,
    q_tokens: int,
) -> dict[str, Any]:
    if lse is None:
        return {"present": False, "passed": False}
    expected_shape = (batch, heads, q_tokens)
    shape_ok = tuple(lse.shape) == expected_shape
    dtype_ok = lse.dtype is torch.float32
    finite_ok = bool(torch.isfinite(lse).all().item())
    return {
        "present": True,
        "shape": list(lse.shape),
        "expected_shape": list(expected_shape),
        "dtype": str(lse.dtype),
        "finite": finite_ok,
        "requires_grad": bool(lse.requires_grad),
        "passed": bool(shape_ok and dtype_ok and finite_ok and not lse.requires_grad),
    }


def _environment_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_value(["rev-parse", "HEAD"]),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "hip": torch.version.hip,
        "ws1_contract": ws1_contract_provenance(),
        "driver": _command(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]
        ),
        "nvidia_smi": {
            "list": _command(["nvidia-smi", "-L"]),
            "query": _command(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total,driver_version",
                    "--format=csv,noheader",
                ]
            ),
        },
    }
    if torch.cuda.is_available():
        device_index = torch.cuda.current_device()
        properties = torch.cuda.get_device_properties(device_index)
        free_bytes, total_bytes = torch.cuda.mem_get_info(device_index)
        info["device"] = {
            "index": device_index,
            "name": torch.cuda.get_device_name(device_index),
            "count": torch.cuda.device_count(),
            "capability": list(torch.cuda.get_device_capability(device_index)),
            "total_memory_bytes": properties.total_memory,
            "mem_get_info_free_bytes": free_bytes,
            "mem_get_info_total_bytes": total_bytes,
        }
    else:
        info["device"] = {"name": "cuda_unavailable", "count": 0}
    return info


def _command(argv: list[str]) -> str:
    try:
        return subprocess.check_output(
            argv,
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=15,
        ).strip()
    except (FileNotFoundError, OSError, subprocess.SubprocessError) as exc:
        return f"unavailable: {type(exc).__name__}: {exc}"


def _git_value(args: list[str]) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), *args],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=15,
        ).strip()
    except (FileNotFoundError, OSError, subprocess.SubprocessError) as exc:
        return f"unavailable: {type(exc).__name__}: {exc}"


def _synchronize_and_cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _timing_block(
    wrapper: WanAttentionFA4,
    inputs: WanAttentionInputs,
    mode: str,
    *,
    timed: int,
) -> dict[str, Any]:
    requires_grad = mode != "fwd_only"
    q = inputs.q.detach().requires_grad_(requires_grad)
    k = inputs.k.detach().requires_grad_(requires_grad)
    v = inputs.v.detach().requires_grad_(requires_grad)
    grad_out = inputs.grad_out if requires_grad else None

    def run_once(q=q, k=k, v=v, grad_out=grad_out) -> torch.Tensor:
        if mode == "fwd_only":
            with torch.no_grad():
                return wrapper(q, k, v)
        q.grad = None
        k.grad = None
        v.grad = None
        out = wrapper(q, k, v)
        out.backward(grad_out)
        return out

    _synchronize_and_cleanup()
    baseline_allocated = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    out = None
    for _ in range(timed):
        out = run_once()
    end.record()
    torch.cuda.synchronize()
    elapsed_ms = start.elapsed_time(end)
    peak_allocated = torch.cuda.max_memory_allocated()
    peak_reserved = torch.cuda.max_memory_reserved()
    if mode == "fwd_bwd":
        q.grad = None
        k.grad = None
        v.grad = None
    del out
    del q, k, v, grad_out
    _synchronize_and_cleanup()
    return {
        "mean_ms": elapsed_ms / timed,
        "timed": timed,
        "baseline_allocated_bytes": baseline_allocated,
        "peak_allocated_bytes": peak_allocated,
        "peak_reserved_bytes": peak_reserved,
    }


def _measure_timing_and_memory(
    wrapper: WanAttentionFA4,
    inputs: WanAttentionInputs,
    *,
    warmup: int,
    timed: int,
    rounds: int,
) -> dict[str, Any]:
    # Warm up both modes explicitly so both FA4 kernels have compiled before
    # any timed or peak-memory block.
    warm_q = inputs.q.detach().requires_grad_(True)
    warm_k = inputs.k.detach().requires_grad_(True)
    warm_v = inputs.v.detach().requires_grad_(True)
    for _ in range(warmup):
        with torch.no_grad():
            warm_out = wrapper(inputs.q, inputs.k, inputs.v)
        del warm_out
        warm_q.grad = None
        warm_k.grad = None
        warm_v.grad = None
        warm_out = wrapper(warm_q, warm_k, warm_v)
        warm_out.backward(inputs.grad_out)
        del warm_out
    warm_q.grad = None
    warm_k.grad = None
    warm_v.grad = None
    del warm_q, warm_k, warm_v
    _synchronize_and_cleanup()

    blocks: dict[str, list[dict[str, Any]]] = {"fwd_only": [], "fwd_bwd": []}
    round_orders: list[list[str]] = []
    for round_index in range(rounds):
        order = (
            ["fwd_only", "fwd_bwd"]
            if round_index % 2 == 0
            else ["fwd_bwd", "fwd_only"]
        )
        round_orders.append(order)
        for mode in order:
            blocks[mode].append(
                _timing_block(wrapper, inputs, mode, timed=timed)
            )

    fwd_ms_rounds = [block["mean_ms"] for block in blocks["fwd_only"]]
    fwd_bwd_ms_rounds = [block["mean_ms"] for block in blocks["fwd_bwd"]]
    return {
        "warmup": warmup,
        "timed": timed,
        "rounds": rounds,
        "round_orders": round_orders,
        "fwd_ms": statistics.median(fwd_ms_rounds),
        "fwd_ms_rounds": fwd_ms_rounds,
        "fwd_bwd_ms": statistics.median(fwd_bwd_ms_rounds),
        "fwd_bwd_ms_rounds": fwd_bwd_ms_rounds,
        "peak_mem_allocated_bytes": {
            "fwd": max(block["peak_allocated_bytes"] for block in blocks["fwd_only"]),
            "fwd_bwd": max(block["peak_allocated_bytes"] for block in blocks["fwd_bwd"]),
        },
        "peak_mem_reserved_bytes": {
            "fwd": max(block["peak_reserved_bytes"] for block in blocks["fwd_only"]),
            "fwd_bwd": max(block["peak_reserved_bytes"] for block in blocks["fwd_bwd"]),
        },
        "baseline_allocated_bytes": {
            "fwd": blocks["fwd_only"][0]["baseline_allocated_bytes"],
            "fwd_bwd": blocks["fwd_bwd"][0]["baseline_allocated_bytes"],
        },
        "peak_mem_allocated_bytes_rounds": {
            "fwd": [block["peak_allocated_bytes"] for block in blocks["fwd_only"]],
            "fwd_bwd": [block["peak_allocated_bytes"] for block in blocks["fwd_bwd"]],
        },
        "peak_mem_reserved_bytes_rounds": {
            "fwd": [block["peak_reserved_bytes"] for block in blocks["fwd_only"]],
            "fwd_bwd": [block["peak_reserved_bytes"] for block in blocks["fwd_bwd"]],
        },
        "timing_object": "WanAttentionFA4 wrapper call (validation + provenance included)",
    }


def _run_repeats(
    wrapper: WanAttentionFA4,
    fresh_wrapper: WanAttentionFA4,
    inputs: WanAttentionInputs,
) -> dict[str, Any]:
    out_a = _run_forward_only(wrapper, inputs.q, inputs.k, inputs.v)
    out_b = _run_forward_only(wrapper, inputs.q, inputs.k, inputs.v)
    out_new = _run_forward_only(fresh_wrapper, inputs.q, inputs.k, inputs.v)
    forward_only_same = bits_equal(out_a, out_b)
    forward_only_new = bits_equal(out_a, out_new)
    del out_b, out_new

    lse_a = wrapper.forward_with_lse(inputs.q, inputs.k, inputs.v).lse
    lse_b = fresh_wrapper.forward_with_lse(inputs.q, inputs.k, inputs.v).lse
    lse_repeat = bits_equal(lse_a, lse_b)
    del lse_a, lse_b

    result_a, _ = _run_candidate(
        wrapper, inputs.q, inputs.k, inputs.v, inputs.grad_out
    )
    result_b, _ = _run_candidate(
        wrapper, inputs.q, inputs.k, inputs.v, inputs.grad_out
    )
    backward_same = _results_bits_equal(result_a, result_b)
    del result_b
    result_new, _ = _run_candidate(
        fresh_wrapper, inputs.q, inputs.k, inputs.v, inputs.grad_out
    )
    backward_new = _results_bits_equal(result_a, result_new)
    forward_only_vs_grad = bits_equal(out_a, result_a.out)
    del result_a, result_new, out_a
    return {
        "forward_only_same_instance_equal": forward_only_same,
        "forward_only_new_instance_equal": forward_only_new,
        "forward_only_vs_grad_out_equal": forward_only_vs_grad,
        "forward_backward_same_instance_equal": backward_same,
        "forward_backward_new_instance_equal": backward_new,
        "lse_repeat_equal": lse_repeat,
        "repeat_equal": bool(
            forward_only_same
            and forward_only_new
            and forward_only_vs_grad
            and backward_same
            and backward_new
        ),
        "instances": "same_instance_and_new_instance",
    }


def _run_batch_equality(
    wrapper: WanAttentionFA4,
    shape: WanAttentionShape,
    *,
    chunk_size: int,
) -> dict[str, Any]:
    batch_shape = WanAttentionShape(
        shape.kind,
        shape.heads,
        shape.q_tokens,
        shape.kv_tokens,
        batch=2,
    )
    batch_inputs = make_wan_inputs(batch_shape, device="cuda", chunk_size=chunk_size)
    if shape.kind == "cross":
        # Cross-attention text values are commonly shared; copy sample 0 text
        # into independent batch rows to cover equal-value, independent-storage.
        batch_inputs.k[1:2].copy_(batch_inputs.k[0:1])
        batch_inputs.v[1:2].copy_(batch_inputs.v[0:1])
    base_q = batch_inputs.q[0:1].contiguous()
    base_k = batch_inputs.k[0:1].contiguous()
    base_v = batch_inputs.v[0:1].contiguous()
    base_grad = batch_inputs.grad_out[0:1].contiguous()
    alone0, _ = _run_candidate(wrapper, base_q, base_k, base_v, base_grad)
    del base_q, base_k, base_v, base_grad
    last_q = batch_inputs.q[1:2].contiguous()
    last_k = batch_inputs.k[1:2].contiguous()
    last_v = batch_inputs.v[1:2].contiguous()
    last_grad = batch_inputs.grad_out[1:2].contiguous()
    alone1, _ = _run_candidate(wrapper, last_q, last_k, last_v, last_grad)
    del last_q, last_k, last_v, last_grad

    batch_result, _ = _run_candidate(
        wrapper,
        batch_inputs.q,
        batch_inputs.k,
        batch_inputs.v,
        batch_inputs.grad_out,
    )
    checks = {
        "sample0_out": bits_equal(batch_result.out[0:1], alone0.out),
        "sample0_dq": bits_equal(batch_result.dq[0:1], alone0.dq),
        "sample0_dk": bits_equal(batch_result.dk[0:1], alone0.dk),
        "sample0_dv": bits_equal(batch_result.dv[0:1], alone0.dv),
        "sample1_out": bits_equal(batch_result.out[1:2], alone1.out),
        "sample1_dq": bits_equal(batch_result.dq[1:2], alone1.dq),
        "sample1_dk": bits_equal(batch_result.dk[1:2], alone1.dk),
        "sample1_dv": bits_equal(batch_result.dv[1:2], alone1.dv),
    }
    del batch_result

    permutation = torch.tensor([1, 0], device="cuda", dtype=torch.long)
    shuffled_q = batch_inputs.q.index_select(0, permutation)
    shuffled_k = batch_inputs.k.index_select(0, permutation)
    shuffled_v = batch_inputs.v.index_select(0, permutation)
    shuffled_grad = batch_inputs.grad_out.index_select(0, permutation)
    shuffled_result, _ = _run_candidate(
        wrapper, shuffled_q, shuffled_k, shuffled_v, shuffled_grad
    )
    checks.update(
        {
            "shuffled_sample1_at0_out": bits_equal(shuffled_result.out[0:1], alone1.out),
            "shuffled_sample1_at0_dq": bits_equal(shuffled_result.dq[0:1], alone1.dq),
            "shuffled_sample1_at0_dk": bits_equal(shuffled_result.dk[0:1], alone1.dk),
            "shuffled_sample1_at0_dv": bits_equal(shuffled_result.dv[0:1], alone1.dv),
            "shuffled_sample0_at1_out": bits_equal(shuffled_result.out[1:2], alone0.out),
            "shuffled_sample0_at1_dq": bits_equal(shuffled_result.dq[1:2], alone0.dq),
            "shuffled_sample0_at1_dk": bits_equal(shuffled_result.dk[1:2], alone0.dk),
            "shuffled_sample0_at1_dv": bits_equal(shuffled_result.dv[1:2], alone0.dv),
        }
    )
    del (
        shuffled_result,
        shuffled_q,
        shuffled_k,
        shuffled_v,
        shuffled_grad,
        alone0,
        alone1,
        batch_inputs,
    )
    return {
        "batch_size": 2,
        "permutation": [1, 0],
        "checks": checks,
        "batch_equal": all(checks.values()),
    }


def _qualify_shape(
    wrapper: WanAttentionFA4,
    shape: WanAttentionShape,
    *,
    warmup: int,
    timed: int,
    rounds: int,
    chunk_size: int,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "shape": shape.to_dict(),
        "label": shape.label,
        "accuracy_pass": False,
        "repeat_equal": False,
        "batch_equal": False,
        "passed": False,
    }
    inputs = make_wan_inputs(shape, device="cuda", chunk_size=chunk_size)
    entry["input"] = {
        "seed": inputs.seed,
        "scales": inputs.scales,
        "calibration_iterations": inputs.calibration_iterations,
        "calibration_estimated_rms": inputs.calibration_estimated_rms,
    }
    try:
        _synchronize_and_cleanup()
        reference_baseline_allocated = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        reference = chunked_fp32_attention_reference(
            inputs.q,
            inputs.k,
            inputs.v,
            inputs.grad_out,
            chunk_size=chunk_size,
        )
        torch.cuda.synchronize()
        reference_peak_allocated = torch.cuda.max_memory_allocated()
        reference_peak_reserved = torch.cuda.max_memory_reserved()
        rms_report = check_reference_rms(
            reference,
            label=shape.label,
            raise_on_error=False,
        )
        candidate, lse = _run_candidate(
            wrapper, inputs.q, inputs.k, inputs.v, inputs.grad_out, with_lse=True
        )
        lse_report = _lse_report(
            lse,
            batch=shape.batch,
            heads=shape.heads,
            q_tokens=shape.q_tokens,
        )
        del lse
        comparison = compare_attention_results(candidate, reference, dtype=torch.bfloat16)
        accuracy_passed = bool(
            comparison["passed"] and rms_report["passed"] and lse_report["passed"]
        )
        entry["accuracy_pass"] = accuracy_passed
        entry["accuracy"] = {
            "passed": accuracy_passed,
            "comparisons": comparison["comparisons"],
            "reference_rms": rms_report,
            "lse": lse_report,
            "chunk_size": chunk_size,
            "reference_baseline_allocated_bytes": reference_baseline_allocated,
            "reference_peak_allocated_bytes": reference_peak_allocated,
            "reference_peak_reserved_bytes": reference_peak_reserved,
        }
        del candidate, reference, comparison
        _synchronize_and_cleanup()

        fresh_wrapper = WanAttentionFA4()
        entry["repeat"] = _run_repeats(wrapper, fresh_wrapper, inputs)
        entry["repeat_equal"] = bool(entry["repeat"]["repeat_equal"])
        del fresh_wrapper
        _synchronize_and_cleanup()

        entry["batch"] = _run_batch_equality(wrapper, shape, chunk_size=chunk_size)
        entry["batch_equal"] = bool(entry["batch"]["batch_equal"])
        _synchronize_and_cleanup()

        timing = _measure_timing_and_memory(
            wrapper,
            inputs,
            warmup=warmup,
            timed=timed,
            rounds=rounds,
        )
        entry.update(timing)
        entry["passed"] = bool(
            accuracy_passed
            and entry["repeat_equal"]
            and entry["batch_equal"]
        )
    except Exception as exc:  # noqa: BLE001 - record shape failure in evidence
        entry["error"] = f"{type(exc).__name__}: {exc}"
        entry["passed"] = False
        _synchronize_and_cleanup()
    finally:
        del inputs
        _synchronize_and_cleanup()
    return entry


def _write_report(
    report: dict[str, Any],
    *,
    json_output: bool,
    output: str | None,
) -> None:
    encoded = json.dumps(report, indent=2, sort_keys=True)
    if output:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(encoded + "\n", encoding="utf-8")
    if json_output:
        print(encoded)
    else:
        _print_table(report)


def _print_table(report: dict[str, Any]) -> None:
    environment = report.get("environment", {})
    device = environment.get("device", {})
    print(f"status: {report.get('status')}")
    print(f"git_commit: {environment.get('git_commit')}")
    print(f"device: {device.get('name')} (count={device.get('count')})")
    print(f"torch: {environment.get('torch')} cuda={environment.get('cuda')}")
    print(
        "fa4: "
        f"{report.get('fa_api_source')} version={report.get('fa_package_version')}"
    )
    if "chunked_reference_parity" in report:
        print(f"chunked_reference_parity: {report['chunked_reference_parity'].get('passed')}")
    header = (
        f"{'shape':<34} {'acc':>5} {'repeat':>7} {'batch':>6} "
        f"{'fwd_ms':>10} {'fwd+bwd_ms':>12} {'peak_fwd_MB':>12} {'peak_bwd_MB':>12}"
    )
    print(header)
    print("-" * len(header))
    for entry in report.get("shapes", []):
        shape = entry.get("shape", {})
        label = (
            f"{shape.get('kind')}-h{shape.get('heads')}-q{shape.get('sq')}"
            f"-kv{shape.get('skv')}-b{shape.get('batch')}"
        )
        accuracy = entry.get("accuracy", {})
        peak = entry.get("peak_mem_allocated_bytes", {})
        fwd_peak = peak.get("fwd", 0) / (1024 * 1024) if peak else 0.0
        bwd_peak = peak.get("fwd_bwd", 0) / (1024 * 1024) if peak else 0.0
        print(
            f"{label:<34} {str(entry.get('accuracy_pass', accuracy.get('passed'))):>5} "
            f"{str(entry.get('repeat_equal', entry.get('repeat', {}).get('repeat_equal'))):>7} "
            f"{str(entry.get('batch_equal', entry.get('batch', {}).get('batch_equal'))):>6} "
            f"{entry.get('fwd_ms', float('nan')):>10.3f} "
            f"{entry.get('fwd_bwd_ms', float('nan')):>12.3f} "
            f"{fwd_peak:>12.1f} {bwd_peak:>12.1f}"
        )
        if entry.get("error"):
            print(f"  error: {entry['error']}")
    for error in report.get("errors", []):
        print(f"error: {error}")


def _attach_environment_aliases(
    report: dict[str, Any], environment: dict[str, Any]
) -> None:
    for key in (
        "timestamp",
        "git_commit",
        "device",
        "driver",
        "torch",
        "cuda",
        "python",
    ):
        report[key] = environment.get(key)


def _qualify(args: argparse.Namespace, report: dict[str, Any]) -> int:
    report["environment"] = _environment_info()
    _attach_environment_aliases(report, report["environment"])
    if not torch.cuda.is_available():
        report["errors"] = ["CUDA is unavailable; Wan FA4 qualification requires CUDA"]
        report["status"] = "failed"
        report["qualification_passed"] = False
        _write_report(report, json_output=args.json, output=args.output)
        return 1
    try:
        wrapper = WanAttentionFA4()
        readback = wrapper.readback()
    except Exception as exc:  # noqa: BLE001 - fail closed with evidence
        report["errors"] = [
            f"strict FA4 core unavailable: {type(exc).__name__}: {exc}"
        ]
        report["status"] = "failed"
        report["qualification_passed"] = False
        _write_report(report, json_output=args.json, output=args.output)
        return 1
    report["fa_api_source"] = readback.get("fa_api_source")
    report["fa_package_version"] = readback.get("fa_package_version")
    report["readback"] = readback
    report["protocol"] = {
        "warmup": args.warmup,
        "timed": args.timed,
        "rounds": args.rounds,
        "round_orders": "alternating fwd_only/fwd_bwd per round",
        "timing": "torch.cuda.Event around each timed block, explicit synchronize",
        "memory": (
            "torch.cuda.reset_peak_memory_stats + max_memory_allocated/reserved "
            "reset independently before every fwd_only and fwd_bwd block"
        ),
        "chunk_size": args.chunk_size,
        "timing_object": "WanAttentionFA4 wrapper call",
    }

    parity = chunked_reference_parity(
        device="cuda",
        heads=12,
        shapes=PARITY_SHAPES,
        chunk_size=args.chunk_size,
    )
    report["chunked_reference_parity"] = parity
    _synchronize_and_cleanup()

    entries = []
    for shape in QUALIFY_SHAPES:
        entries.append(
            _qualify_shape(
                wrapper,
                shape,
                warmup=args.warmup,
                timed=args.timed,
                rounds=args.rounds,
                chunk_size=args.chunk_size,
            )
        )
    report["shapes"] = entries
    passed = bool(
        parity.get("passed")
        and len(entries) == len(QUALIFY_SHAPES)
        and all(entry.get("passed") for entry in entries)
    )
    report["qualification_passed"] = passed
    report["status"] = "qualified" if passed else "failed"
    _write_report(report, json_output=args.json, output=args.output)
    return 0 if passed else 1


def _benchmark(args: argparse.Namespace, report: dict[str, Any]) -> int:
    report["environment"] = _environment_info()
    _attach_environment_aliases(report, report["environment"])
    if not torch.cuda.is_available():
        report["errors"] = ["CUDA is unavailable; Wan FA4 benchmark requires CUDA"]
        report["status"] = "failed"
        _write_report(report, json_output=args.json, output=args.output)
        return 1
    try:
        wrapper = WanAttentionFA4()
        readback = wrapper.readback()
    except Exception as exc:  # noqa: BLE001
        report["errors"] = [f"strict FA4 core unavailable: {type(exc).__name__}: {exc}"]
        report["status"] = "failed"
        _write_report(report, json_output=args.json, output=args.output)
        return 1
    report["fa_api_source"] = readback.get("fa_api_source")
    report["fa_package_version"] = readback.get("fa_package_version")
    entries = []
    for shape in QUALIFY_SHAPES:
        inputs = make_wan_inputs(shape, device="cuda", chunk_size=args.chunk_size)
        entry = {"shape": shape.to_dict(), "label": shape.label}
        try:
            entry.update(
                _measure_timing_and_memory(
                    wrapper,
                    inputs,
                    warmup=args.warmup,
                    timed=args.timed,
                    rounds=args.rounds,
                )
            )
        except Exception as exc:  # noqa: BLE001
            entry["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            del inputs
            _synchronize_and_cleanup()
        entries.append(entry)
    report["shapes"] = entries
    report["status"] = "benchmark"
    _write_report(report, json_output=args.json, output=args.output)
    return 0 if all("error" not in entry for entry in entries) else 1


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--qualify",
        action="store_true",
        help="run 32,760 accuracy, exact repeats, batch equality, and timing/memory",
    )
    parser.add_argument("--json", action="store_true", help="emit JSON report to stdout")
    parser.add_argument("--output", type=str, default=None, help="write JSON report to this path")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--timed", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args(argv)
    if args.timed < 1:
        parser.error("--timed must be at least 1")
    if args.rounds < 1:
        parser.error("--rounds must be at least 1")
    if args.warmup < 0:
        parser.error("--warmup must be non-negative")
    if args.chunk_size < 1:
        parser.error("--chunk-size must be positive")
    if not args.device.startswith("cuda"):
        parser.error("--device must be a CUDA device")
    return args


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if torch.cuda.is_available():
        requested = torch.device(args.device)
        if requested.index is not None:
            torch.cuda.set_device(requested)
    report: dict[str, Any] = {
        "schema": "wan-attention-fa4-qualification-v1",
        "shape_matrix": [shape.to_dict() for shape in QUALIFY_SHAPES],
    }
    if args.qualify:
        return _qualify(args, report)
    return _benchmark(args, report)


if __name__ == "__main__":
    raise SystemExit(main())
