# SPDX-License-Identifier: Apache-2.0
"""Single-Hopper qualification of RFC 923 §5.1 at the pinned Qwen4 geometry."""
# Loop-local measurement callbacks are consumed synchronously before advancing the fixture.
# ruff: noqa: B023

from __future__ import annotations

import math
import statistics
from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from . import reuse_evidence
from .reuse_evidence import EXPECTED_OUTPUT_DTYPES, Case, CaseKey

STATUSES = reuse_evidence.STATUSES
case_key = reuse_evidence.case_key
validate_case = reuse_evidence.validate_case
_SM90_GEMM = "rlkernel.det_gemm.sm90.v1"
_LT_GEMM = "rlkernel.det_gemm.cublaslt_nosplitk.v1"
SEED = 92308
H, V, INTERMEDIATE = 2048, 248320, 512
BF16 = torch.bfloat16
GEOMETRY = {
    "hidden_size": H,
    "vocab_size": V,
    "num_hidden_layers": 40,
    "rms_norm_eps": 1e-6,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "qsa_q_gate_out_dim": 8192,
    "qsa_q_gate_kv_out_dim": 9216,
    "qsa_q_gate_kv_idx_out_dim": 9856,
    "indexer_n_heads": 4,
    "indexer_kv_heads": 1,
    "indexer_head_dim": 128,
    "indexer_budget": 2048,
    "indexer_compress_ratio": 4,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4,
    "gdn_qkv_out_dim": 8192,
    "gdn_qkvz_out_dim": 12288,
    "gdn_ba_out_dim": 64,
    "hc_count": 4,
    "hc_hidden_size": 8192,
    "hc_lowrank": 256,
    "hc_down_inject_pad_size": 12,
    "hc_down_inject_padded_out_dim": 272,
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "moe_intermediate_size": INTERMEDIATE,
    "shared_expert_intermediate_size": INTERMEDIATE,
    "ple_embed_dim": H,
    "ple_kv_out_dim": 10240,
    "vision_hidden_size": 1152,
    "vision_num_heads": 16,
    "vision_intermediate_size": 4304,
    "vision_out_hidden_size": H,
    "vision_spatial_merge_size": 2,
    "vision_merged_hidden_size": 4608,
}
PROJECTION_MAP: tuple[dict[str, Any], ...] = (
    {
        "component": "QSA",
        "entry_point": "self_attn.q_proj",
        "logical_shape": (H, 8192),
        "fused_shapes": ((H, 9216), (H, 9856)),
        "qualified_in": "gemm",
    },
    {
        "component": "QSA",
        "entry_point": "self_attn.k_proj / v_proj",
        "logical_shape": (H, 512),
        "fused_shapes": ((H, 9216), (H, 9856)),
        "qualified_in": "gemm",
    },
    {
        "component": "QSA",
        "entry_point": "self_attn.indexer.index_qk_proj",
        "logical_shape": (H, 640),
        "fused_shapes": ((H, 9856),),
        "qualified_in": "gemm",
    },
    {
        "component": "QSA",
        "entry_point": "self_attn.o_proj",
        "logical_shape": (4096, H),
        "fused_shapes": (),
        "qualified_in": "gemm",
    },
    {
        "component": "GDN",
        "entry_point": "linear_attn.in_proj_qkv",
        "logical_shape": (H, 8192),
        "fused_shapes": ((H, 12288),),
        "qualified_in": "gemm",
    },
    {
        "component": "GDN",
        "entry_point": "linear_attn.in_proj_z",
        "logical_shape": (H, 4096),
        "fused_shapes": ((H, 12288),),
        "qualified_in": "gemm",
    },
    {
        "component": "GDN",
        "entry_point": "linear_attn.in_proj_a / in_proj_b",
        "logical_shape": (H, 32),
        "fused_shapes": ((H, 64),),
        "qualified_in": "gemm",
    },
    {
        "component": "GDN",
        "entry_point": "linear_attn.out_proj",
        "logical_shape": (4096, H),
        "fused_shapes": (),
        "qualified_in": "gemm",
    },
    {
        "component": "Hyper-Connections (4-stream)",
        "entry_point": "gated_residual.input_mix_weight_down",
        "logical_shape": (8192, 256),
        "fused_shapes": ((8192, 272),),
        "qualified_in": "gemm",
    },
    {
        "component": "Hyper-Connections (4-stream)",
        "entry_point": "gated_residual.input_mix_weight_up",
        "logical_shape": (256, 8192),
        "fused_shapes": (),
        "qualified_in": "gemm",
    },
    {
        "component": "Hyper-Connections (4-stream)",
        "entry_point": "gated_residual.block_inject_weight",
        "logical_shape": (8192, 4),
        "fused_shapes": ((8192, 272),),
        "qualified_in": "gemm",
    },
    {
        "component": "PLE (layer 2)",
        "entry_point": "ple.key_proj",
        "logical_shape": (H, 8192),
        "fused_shapes": ((H, 10240),),
        "qualified_in": "gemm",
    },
    {
        "component": "PLE (layer 2)",
        "entry_point": "ple.value_proj",
        "logical_shape": (H, H),
        "fused_shapes": ((H, 10240),),
        "qualified_in": "gemm",
    },
    {
        "component": "MoE Router",
        "entry_point": "mlp.gate",
        "logical_shape": (H, 256),
        "fused_shapes": (),
        "qualified_in": "gemm",
    },
    {
        "component": "Shared Expert",
        "entry_point": "mlp.shared_expert.gate_proj / up_proj",
        "logical_shape": (H, 512),
        "fused_shapes": ((H, 1024),),
        "qualified_in": "shared_expert",
    },
    {
        "component": "MoE / Shared Expert",
        "entry_point": "mlp.shared_expert.down_proj / experts.down_proj",
        "logical_shape": (512, H),
        "fused_shapes": (),
        "qualified_in": "gemm",
    },
    {
        "component": "Shared Expert",
        "entry_point": "mlp.shared_expert_gate",
        "logical_shape": (H, 1),
        "fused_shapes": (),
        "qualified_in": "shared_expert",
    },
    {
        "component": "LM Head",
        "entry_point": "lm_head",
        "logical_shape": (H, V),
        "fused_shapes": (),
        "qualified_in": "lm_head",
    },
    {
        "component": "Vision ViT-27",
        "entry_point": "visual.blocks.*.attn.qkv",
        "logical_shape": (1152, 3456),
        "fused_shapes": (),
        "qualified_in": "gemm",
    },
    {
        "component": "Vision ViT-27",
        "entry_point": "visual.blocks.*.attn.proj",
        "logical_shape": (1152, 1152),
        "fused_shapes": (),
        "qualified_in": "gemm",
    },
    {
        "component": "Vision ViT-27",
        "entry_point": "visual.blocks.*.mlp.linear_fc1",
        "logical_shape": (1152, 4304),
        "fused_shapes": (),
        "qualified_in": "gemm",
    },
    {
        "component": "Vision ViT-27",
        "entry_point": "visual.blocks.*.mlp.linear_fc2",
        "logical_shape": (4304, 1152),
        "fused_shapes": (),
        "qualified_in": "gemm",
    },
    {
        "component": "Vision Merger",
        "entry_point": "visual.merger.linear_fc1",
        "logical_shape": (4608, 4608),
        "fused_shapes": (),
        "qualified_in": "gemm",
    },
    {
        "component": "Vision Merger",
        "entry_point": "visual.merger.linear_fc2",
        "logical_shape": (4608, H),
        "fused_shapes": (),
        "qualified_in": "gemm",
    },
)
PROJECTIONS = (
    (H, 32),
    (H, 64),
    (H, 256),
    (H, 512),
    (H, 640),
    (H, H),
    (H, 4096),
    (H, 8192),
    (H, 9216),
    (H, 9856),
    (H, 10240),
    (H, 12288),
    (4096, H),
    (512, H),
    (8192, 256),
    (256, 8192),
    (8192, 4),
    (8192, 272),
    (1152, 1152),
    (1152, 3456),
    (1152, 4304),
    (4304, 1152),
    (4608, 4608),
    (4608, H),
)
GEMM_ROWS = (1, 7, 16, 64, 128, 512, 2048)
FAMILIES = (
    "embedding",
    "lm_head",
    "logprob",
    "rmsnorm",
    "gemm",
    "activation",
    "shared_expert",
    "route_plan",
    "stable_topk",
    "attention",
)
COVERAGE: list[dict[str, Any]] = [
    {"row": row, "capability": family, "disposition": "direct_cuda", "owner": "QW4-08"}
    for row, family in zip((*range(1, 10), 11), FAMILIES, strict=True)
] + [
    {
        "row": 10,
        "capability": "collectives and CP",
        "disposition": "out_of_scope_single_gpu",
        "owner": "multi-GPU TP/EP/CP integration",
    },
    {"row": 12, "capability": "GDN golden", "disposition": "reference_only", "owner": "QW4-14–19"},
    {
        "row": 13,
        "capability": "GRPO, ratio/KL, packing, sampling",
        "disposition": "local_smoke",
        "owner": "QW4-08 smoke; QW4-49/55 recipe",
    },
    {
        "row": 14,
        "capability": "vLLM rollout adapter",
        "disposition": "integration",
        "owner": "QW4-48",
    },
    {
        "row": 15,
        "capability": "verl backend and model plugin",
        "disposition": "integration_template",
        "owner": "QW4-07/48/50",
    },
    {
        "row": 16,
        "capability": "provenance and ablation",
        "disposition": "schema_consumed",
        "owner": "QW4-02",
    },
]
COVERAGE.sort(key=lambda row: row["row"])


def rand(*shape: int, scale: float = 1.0, dtype: torch.dtype = BF16) -> Tensor:
    return (torch.randn(shape, device="cuda", dtype=torch.float32) * scale).to(dtype)


def folded_weight(offset: Tensor) -> Tensor:
    return (1 + offset.float()).to(BF16)


def _launches(op: Callable[[], Any]) -> list[str]:
    from torch.profiler import ProfilerActivity, profile

    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
        op()
        torch.cuda.synchronize()
    names = sorted(
        {
            e.name
            for e in trace.events()
            if e.device_type == torch.autograd.DeviceType.CUDA
            and not e.name.startswith(("[CUDA", "Memcpy", "Memset"))
        }
    )
    if not names:
        raise RuntimeError("torch.profiler collected no CUDA kernel events")
    return names


def _latency_and_peak(op: Callable[[], Any]) -> tuple[float, int]:
    """Measure median event time and peak live PyTorch bytes above the warmed baseline."""
    op()
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    samples = []
    for _ in range(3):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        op()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return statistics.median(samples), torch.cuda.max_memory_allocated() - baseline


def _tuple(x):
    return x if isinstance(x, tuple) else (x,)


def _raw_bytes(t: Tensor) -> Tensor:
    return t.detach().contiguous().reshape(-1).view(torch.uint8)


def bitwise_equal(a: Tensor, b: Tensor) -> bool:
    """True bitwise equality: checks dtype, shape, and raw bytes (+0.0 != -0.0)."""
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    return torch.equal(_raw_bytes(a), _raw_bytes(b))


def _difference(actual: Tensor, expected: Tensor) -> Case:
    if actual.shape != expected.shape:
        raise ValueError(f"Comparison shapes differ: {actual.shape} and {expected.shape}")
    same_dtype = actual.dtype == expected.dtype
    byte_eq = bitwise_equal(actual, expected)
    diff = (actual.float() - expected.float()).abs()
    if same_dtype:
        elem_bytes = actual.element_size()
        byte_diff = _raw_bytes(actual).view(-1, elem_bytes) != _raw_bytes(expected).view(
            -1, elem_bytes
        )
        differing = int(byte_diff.any(dim=-1).sum().item())
    else:
        differing = int(torch.count_nonzero(diff).item())
    return dict(
        elements=diff.numel(),
        differing=differing,
        fraction=differing / diff.numel(),
        max_abs=diff.max().item(),
        actual_dtype=str(actual.dtype),
        expected_dtype=str(expected.dtype),
        byte_equal=byte_eq,
    )


def _record_gap(case: Case, prop: str, expected: Any, observed: Any, reproducer: str) -> None:
    case["status"] = "qualified_with_gap"
    if case["gap_details"] is None:
        case["gap_details"] = dict(
            property=prop, expected=expected, observed=observed, reproducer=reproducer
        )
        return
    details = case["gap_details"]
    if (
        details["property"] == prop
        and isinstance(details["observed"], dict)
        and isinstance(observed, dict)
    ):
        details["observed"].update(observed)
        details["reproducer"] = reproducer
    else:
        details.setdefault("additional_gaps", []).append(
            dict(property=prop, expected=expected, observed=observed, reproducer=reproducer)
        )


def _repeat_row(row, size):
    assert len(row) == 1
    return row.expand(size, *row.shape[1:]).contiguous()


def _check_singleton_batches(case, originals, batched, fixture, allow_gap):
    del allow_gap
    layout = (
        f" For {fixture}, repeat the singleton row inputs and upstream gradient to "
        "16, 32 and 128 rows and compare row 0 to the singleton."
    )
    case["layout_check"] += layout
    checks = {}
    for size in (16, 32, 128):
        checks[str(size)] = {
            name: _difference(row[:1], originals[name]) for name, row in batched(size).items()
        }
        for name, metrics in checks[str(size)].items():
            if not metrics["byte_equal"]:
                case["batch_invariance"][name] = False
                _record_gap(
                    case,
                    "batch_invariance",
                    "raw_bytes_equal",
                    {f"{fixture} {name} at batch {size}": metrics},
                    case["layout_check"],
                )
    if case["gap_details"] and case["gap_details"]["property"] == "batch_invariance":
        case["gap_details"]["reproducer"] = case["layout_check"]
    case.setdefault("singleton_batches", {})[fixture] = checks


_DTYPE_BY_NAME: dict[str, torch.dtype] = {
    "torch.bfloat16": torch.bfloat16,
    "torch.float32": torch.float32,
    "torch.float64": torch.float64,
    "torch.int32": torch.int32,
    "torch.int64": torch.int64,
}


def accuracy(
    got: Tensor,
    expected: Tensor,
    reference: str,
    tolerance: float,
    *,
    expected_dtype: torch.dtype | None = None,
) -> Case:
    """Relative L2 and absolute peak error over every element, enforcing expected output dtype."""
    if got.shape != expected.shape:
        raise ValueError(f"Reference shape {expected.shape} differs from {got.shape}")
    delta2 = energy = peak = 0.0
    for a, b in zip(
        got.detach().reshape(-1).split(1 << 22),
        expected.detach().reshape(-1).split(1 << 22),
        strict=True,
    ):
        diff = a.double() - b.double()
        delta2 += diff.square().sum().item()
        energy += b.double().square().sum().item()
        peak = max(peak, diff.abs().max().item())
    denom = max(energy, 1e-60)
    rel_l2 = math.sqrt(delta2 / denom)
    if not math.isfinite(energy) or not math.isfinite(rel_l2):
        raise ValueError(f"Non-finite reference or relative error for {reference}")
    dtype_ok = expected_dtype is None or got.dtype == expected_dtype
    if not dtype_ok:
        within = False
    elif tolerance == 0:
        if got.dtype == expected.dtype:
            within = bitwise_equal(got, expected)
        elif (
            expected_dtype is not None
            and got.dtype == expected_dtype
            and got.is_floating_point()
            and expected.dtype == torch.float64
        ):
            within = torch.equal(got.double(), expected) and bitwise_equal(
                got, expected.to(expected_dtype)
            )
        else:
            within = False
    else:
        within = rel_l2 <= tolerance
    result = dict(
        reference=reference,
        output_dtype=str(got.dtype),
        reference_dtype=str(expected.dtype),
        relative_l2=rel_l2,
        relative_l2_limit=tolerance,
        within_tolerance=within,
        max_abs=peak,
    )
    if tolerance == 0:
        result["exact_match"] = within
    if expected_dtype is not None:
        result["expected_output_dtype"] = str(expected_dtype)
    return result


class Audit:
    def __init__(self, family: str):
        self.family = family
        self.cases: list[Case] = []

    def case(self, op: str, shape: Case, direction: str, profile: str) -> Case:
        return dict(
            family=self.family,
            operator=op,
            shape=shape,
            direction=direction,
            profile=profile,
            seed=SEED,
            status="passed",
            execution_ok=True,
            accuracy_vs_fp64=None,
            batch_invariance=None,
            repeatability=None,
            permutation_invariance=None,
            model_semantics_match=None,
            gating_properties=[],
            informational_properties=[],
            pending_properties={},
            reported_backend_id=op,
            actual_kernel_launch=None,
            latency=None,
            peak_extra_bytes=None,
            gap_details=None,
        )

    def measure(
        self,
        op,
        shape,
        direction,
        profile,
        strict,
        native,
        expected,
        variant,
        *,
        outputs=("out",),
        reference="independent PyTorch FP64",
        tolerance=0.012,
        allow_bi_gap=False,
        required_kernel=None,
        isolated_row=None,
        singleton_batch=None,
        check_permutation=False,
        layout="Prepend the first row and reverse the original rows; restore output order.",
    ):
        case = self.case(op, shape, direction, profile)
        case["gating_properties"] = [
            "execution_ok",
            "accuracy_vs_fp64",
            "repeatability",
            "batch_invariance",
            "model_semantics_match",
        ]
        got = _tuple(strict())
        expected_dtypes = EXPECTED_OUTPUT_DTYPES.get((self.family, op, profile, direction), {})
        case["accuracy_vs_fp64"] = {
            name: accuracy(
                a,
                b,
                reference,
                tolerance,
                expected_dtype=_DTYPE_BY_NAME.get(expected_dtypes.get(name, "")),
            )
            for name, a, b in zip(outputs, got, _tuple(expected), strict=True)
        }
        acc_failures = {
            name: m for name, m in case["accuracy_vs_fp64"].items() if not m["within_tolerance"]
        }
        if acc_failures:
            _record_gap(
                case,
                "accuracy_vs_fp64",
                f"within tolerance ({tolerance})",
                acc_failures,
                f"Compare {op} {direction} against {reference} (seed={SEED}).",
            )
        repeated = _tuple(strict())
        repeat_diffs = {
            name: _difference(b, a)
            for name, a, b in zip(outputs, got, repeated, strict=True)
            if not bitwise_equal(a, b)
        }
        case["model_semantics_match"] = True
        case["repeatability"] = not repeat_diffs
        if repeat_diffs:
            _record_gap(
                case,
                "repeatability",
                "raw_bytes_equal",
                repeat_diffs,
                f"Run {op} {direction} twice with identical inputs (seed={SEED}).",
            )
        del repeated
        other = _tuple(variant())
        bi = {name: bitwise_equal(a, b) for name, a, b in zip(outputs, got, other, strict=True)}
        if check_permutation:
            case["permutation_invariance"] = all(bi.values())
            case["gating_properties"].append("permutation_invariance")
        failures: Case = {
            n: (
                (a.float() - b.float()).abs().max().item()
                if a.dtype == b.dtype
                else _difference(b, a)
            )
            for n, a, b in zip(outputs, got, other, strict=True)
            if not bi[n]
        }
        case["layout_check"] = layout
        if isolated_row is not None:
            index, singleton = isolated_row
            originals = dict(zip(outputs, got, strict=True))
            singles = singleton()
            if not isinstance(singles, dict):
                singles = dict(zip(outputs, _tuple(singles), strict=True))
            differences = {}
            for name, single in singles.items():
                original = originals[name][index : index + 1]
                differences[name] = _difference(single, original)
                if not differences[name]["byte_equal"]:
                    bi[name] = False
                    failures[f"isolated row {index} {name}"] = differences[name]
            case["isolated_row"] = dict(
                index=index,
                byte_equal=all(m["byte_equal"] for m in differences.values()),
                outputs=differences,
            )
            case["layout_check"] += (
                f" Run row {index} of the seeded fixture alone, slicing its row inputs and any "
                "upstream gradient together. Compare with the matching original batch row."
            )
        case["batch_invariance"] = bi
        if not all(bi.values()):
            _record_gap(
                case,
                "batch_invariance",
                "raw_bytes_equal",
                failures,
                case["layout_check"],
            )
        if singleton_batch is not None:
            _check_singleton_batches(
                case, dict(zip(outputs, got, strict=True)), singleton_batch, "seeded", allow_bi_gap
            )
        del got, other
        names = _launches(strict)
        if required_kernel and not any(required_kernel in name for name in names):
            raise RuntimeError(f"Missing {required_kernel} launch in {names}")
        if op == _LT_GEMM and any("splitk" in name.lower() for name in names):
            raise RuntimeError(f"Unexpected split-K launch for {shape} {direction}: {names}")
        case["actual_kernel_launch"] = names
        strict_ms, strict_peak = _latency_and_peak(strict)
        native_ms, native_peak = _latency_and_peak(native)
        case["peak_extra_bytes"] = dict(strict=strict_peak, native=native_peak)
        case["latency"] = dict(
            strict_ms=strict_ms,
            native_ms=native_ms,
            ratio=strict_ms / native_ms,
            method="CUDA events, median of 3 after 1 warmup",
        )
        self.cases.append(case)
        return case

    def reject(
        self,
        op,
        shape,
        profile,
        call,
        exception,
        substring,
        control,
        *,
        status="fail_closed_unsupported",
        direction="forward",
        control_op=None,
        control_direction="forward",
    ):
        try:
            call()
            torch.cuda.synchronize()
        except exception as exc:
            if substring not in str(exc):
                raise RuntimeError(f"Unexpected rejection from {op}") from exc
            detail = dict(
                exception_type=type(exc).__name__, message=str(exc), passing_control=control
            )
        else:
            raise AssertionError(f"{op} unexpectedly accepted {shape}")
        if control_op:
            detail.update(control_operator=control_op, control_direction=control_direction)
        case = self.case(op, shape, direction, profile)
        if status == "passed":
            gating = ["expected_rejection", "passing_control"]
        elif status == "missing_binding":
            gating = ["binding_present", "passing_control"]
        else:
            gating = ["execution_ok", "fail_closed_rejection", "passing_control"]
        case.update(
            execution_ok=False,
            status=status,
            rejection=detail,
            model_semantics_match=status == "passed",
            gating_properties=gating,
        )
        self.cases.append(case)
        return case


def _gemm(audit):
    from rl_engine.backends.cuda.gemm.det_gemm import (
        DetGemmOp,
        det_gemm_backend_id,
        det_gemm_linear,
        det_gemm_linear_input_gradient,
        det_gemm_linear_weight_gradient,
    )
    from rl_engine.ops.gemm.canonical_linear import canonical_linear_fp32

    backend = det_gemm_backend_id()
    for k, n in PROJECTIONS:
        w = rand(n, k, scale=k**-0.5)
        for m in GEMM_ROWS:
            x, dy = rand(m, k), rand(m, n, scale=n**-0.5)
            shape = dict(M=m, N=n, K=k)

            mid = m // 2
            kernel = None
            if backend.endswith(".sm90.v1"):
                if k == H and n in (32, 64, 9216, 9856, 10240, 12288):
                    kernel = "det_gemm_naive" if n == 32 else "det_gemm_sm90_kernel"
                elif (k, n) in ((8192, 4), (8192, 272)):
                    kernel = "det_gemm_naive"
            audit.measure(
                backend,
                shape,
                "forward",
                "BF16 linear",
                lambda: det_gemm_linear(x, w),
                lambda: F.linear(x, w),
                x.double() @ w.double().T,
                lambda: det_gemm_linear(_expand(x), w)[1:].flip((0,)),
                isolated_row=(mid, lambda: det_gemm_linear(x[mid : mid + 1], w)),
                required_kernel=kernel,
                allow_bi_gap="cublaslt" in backend,
            )
            audit.measure(
                backend,
                shape,
                "dX",
                "BF16 linear",
                lambda: det_gemm_linear_input_gradient(dy, w),
                lambda: dy @ w,
                dy.double() @ w.double(),
                lambda: det_gemm_linear_input_gradient(_expand(dy), w)[1:].flip((0,)),
                isolated_row=(mid, lambda: det_gemm_linear_input_gradient(dy[mid : mid + 1], w)),
                singleton_batch=(
                    (lambda size: {"out": det_gemm_linear_input_gradient(_repeat_row(dy, size), w)})
                    if m == 1
                    else None
                ),
                allow_bi_gap="cublaslt" in backend,
            )
            case = audit.measure(
                backend,
                shape,
                "dW",
                "BF16 linear",
                lambda: det_gemm_linear_weight_gradient(x, dy),
                lambda: dy.T @ x,
                dy.double().T @ x.double(),
                lambda: det_gemm_linear_weight_gradient(
                    torch.cat((x, x[:1])), torch.cat((dy, torch.zeros_like(dy[:1])))
                ),
                allow_bi_gap=True,
                layout="Append the first input row with zero upstream gradient.",
            )
            case["permutation_invariance"] = bitwise_equal(
                det_gemm_linear_weight_gradient(x, dy),
                det_gemm_linear_weight_gradient(x.flip((0,)), dy.flip((0,))),
            )
            case["informational_properties"].append("permutation_invariance")
            if backend.endswith(".sm90.v1") and (m, k, n) == (16, H, 9216):
                direct = DetGemmOp()
                audit.measure(
                    type(direct).__name__,
                    shape,
                    "forward",
                    "BF16 linear passing control",
                    lambda: direct.linear(x, w),
                    lambda: F.linear(x, w),
                    x.double() @ w.double().T,
                    lambda: direct.linear(_expand(x), w)[1:].flip((0,)),
                    required_kernel="det_gemm_sm90_kernel",
                )
                _canonical(
                    audit,
                    canonical_linear_fp32,
                    shape,
                    x,
                    w,
                    dy.float(),
                    lambda x, w: F.linear(x.float(), w.float()),
                    F.linear,
                    family="cuda",
                    parameter_id="qsa",
                    missing_rowwise=("forward", type(direct).__name__, "forward"),
                )


def _expand(rows):
    """Insert one distractor, then reverse; undo with [1:].flip(0)."""
    return torch.cat((rows[:1], rows.flip((0,))))


def _vjp(op, args, indices, dy):
    leaves = [a.detach().requires_grad_(i in indices) for i, a in enumerate(args)]
    output = op(*leaves)
    inputs = [leaves[i] for i in indices]

    def backward():
        return torch.autograd.grad(output, inputs, dy, retain_graph=True)

    return backward


def _differentiable(
    audit,
    name,
    shape,
    profile,
    strict,
    native,
    golden,
    args,
    row_args,
    gradients,
    dy,
    *,
    tolerance=0.012,
    allow_dx_gap=False,
    allow_dw_gap=False,
    required=None,
):
    """Hold upstream contributions fixed for parameter VJPs, reverse rows for token VJPs."""
    expanded = tuple(_expand(x) if i in row_args else x for i, x in enumerate(args))
    fp64 = tuple(x.double() if x.is_floating_point() else x for x in args)
    isolate = shape.get("T", 0) > 1
    if isolate:
        # Keep the exact row's inputs (including labels) and upstream contribution together.
        single = tuple(x[1:2] if i in row_args else x for i, x in enumerate(args))
    forward_case = audit.measure(
        name,
        shape,
        "forward",
        profile,
        lambda: strict(*args),
        lambda: native(*args),
        golden(*fp64),
        lambda: strict(*expanded)[1:].flip((0,)),
        isolated_row=(1, lambda: strict(*single)) if isolate else None,
        tolerance=tolerance,
        required_kernel=(required or {}).get("forward"),
    )
    cases = {"forward": forward_case}
    for direction, indices, names in gradients:
        token_local = all(i in row_args for i in indices)
        if token_local:
            backward = _vjp(strict, expanded, indices, _expand(dy))

            def variant():
                return tuple(v[1:].flip((0,)) for v in backward())

        else:
            assert all(i not in row_args for i in indices)
            padded = tuple(
                torch.cat((x, x[:1])) if i in row_args else x for i, x in enumerate(args)
            )
            variant = _vjp(strict, padded, indices, torch.cat((dy, torch.zeros_like(dy[:1]))))

        def singleton_batch(size):
            batch = tuple(_repeat_row(x, size) if i in row_args else x for i, x in enumerate(args))
            grads = _vjp(strict, batch, indices, _repeat_row(dy, size))()
            return dict(zip(names, grads, strict=True))

        grad_case = audit.measure(
            name,
            shape,
            direction,
            profile,
            _vjp(strict, args, indices, dy),
            _vjp(native, args, indices, dy),
            _vjp(golden, fp64, indices, dy.double())(),
            variant,
            outputs=names,
            tolerance=tolerance,
            required_kernel=(required or {}).get(direction),
            layout=(
                "Prepend the first row, reverse the contributors and invert the permutation."
                if token_local
                else "Append the first input row with zero upstream gradient."
            ),
            allow_bi_gap=(allow_dx_gap and token_local) or (allow_dw_gap and not token_local),
            singleton_batch=singleton_batch if token_local and shape.get("T") == 1 else None,
            isolated_row=(
                (1, lambda: _vjp(strict, single, indices, dy[1:2])())
                if token_local and isolate
                else None
            ),
        )
        cases[direction] = grad_case
        if not token_local:
            permuted = tuple(x.flip((0,)) if i in row_args else x for i, x in enumerate(args))
            ordered = _vjp(strict, args, indices, dy)()
            shuffled = _vjp(strict, permuted, indices, dy.flip((0,)))()
            grad_case["permutation_invariance"] = all(
                bitwise_equal(a, b) for a, b in zip(ordered, shuffled, strict=True)
            )
            grad_case["informational_properties"].append("permutation_invariance")
    return cases


def _canonical(audit, entry, shape, x, w, dy, native, golden, *, missing_rowwise=None, **kwargs):
    """Measure one keyed CUDA graph per invocation, including its session-owned weight VJP."""
    from rl_engine.ops.autograd.canonical_backward import canonical_backward_session

    name = f"{entry.__module__}:{entry.__name__}"
    positions = torch.arange(len(x), device=x.device)
    keys = torch.stack((torch.zeros_like(positions), positions), dim=1)
    embedding = not x.is_floating_point()
    order = positions[[0, 2, 1]] if embedding else positions.flip((0,))
    indices = [1] if embedding else [0, 1]
    outputs = ("dW",) if embedding else ("dX", "dW")
    x64 = x if embedding else x.double()
    profile = "logical-key CUDA session"

    def run(rows, logical_keys, grad=None):
        with canonical_backward_session() as session:

            def op(a, b):
                return entry(a, b, logical_keys=logical_keys, **kwargs)

            if grad is None:
                return op(rows, w)
            result = _vjp(op, (rows, w), indices, grad)()
            session.validate_complete()
            return result

    def reject_missing_binding(call):
        direction, control_op, control_direction = missing_rowwise
        message = "module 'rl_engine._C' has no attribute 'det_gemm_rowwise_fwd_fp32'"
        case = audit.reject(
            name,
            shape,
            profile,
            call,
            AttributeError,
            message,
            shape,
            status="missing_binding",
            direction=direction,
            control_op=control_op,
            control_direction=control_direction,
        )
        rejection = case["rejection"]
        assert rejection["message"] == message
        rejection["cause"] = (
            "det_gemm_rowwise_fwd_fp32 is defined in "
            "csrc/cuda/embedding/embedding_lm_head_sm90.cu "
            "and has no Python binding in csrc/bindings/ops.cpp."
        )

    if missing_rowwise and missing_rowwise[0] == "forward":
        reject_missing_binding(lambda: run(x, keys))
        return

    padded_x = torch.cat((x[:1], x[order]))
    padded_keys = torch.cat((torch.full_like(keys[:1], -1), keys[order]))
    padded_dy = torch.cat((torch.zeros_like(dy[:1]), dy[order]))
    inverse = order.argsort()
    layout = "Reorder rows with their logical keys and prepend an inactive key with zero gradient."
    audit.measure(
        name,
        shape,
        "forward",
        profile,
        lambda: run(x, keys),
        lambda: native(x, w),
        golden(x64, w.double()),
        lambda: run(padded_x, padded_keys)[1:][inverse],
        isolated_row=(1, lambda: run(x[1:2], keys[1:2])),
        tolerance=0 if embedding else 0.012,
        layout=layout,
    )

    if missing_rowwise:
        reject_missing_binding(lambda: run(x, keys, dy))
        return

    def variant():
        grads = run(padded_x, padded_keys, padded_dy)
        return grads if embedding else (grads[0][1:][inverse], grads[1])

    case = audit.measure(
        name,
        shape,
        "dW" if embedding else "backward",
        profile,
        lambda: run(x, keys, dy),
        lambda: _vjp(native, (x, w), indices, dy)(),
        _vjp(golden, (x64, w.double()), indices, dy.double())(),
        variant,
        outputs=outputs,
        isolated_row=(
            (1, lambda: {"dX": run(x[1:2], keys[1:2], dy[1:2])[0]}) if not embedding else None
        ),
        tolerance=0 if embedding else 0.012,
        layout=layout,
    )
    case["latency"]["scope"] = "forward and backward, fresh graph for each sample"
    original = run(x, keys, dy)[-1]
    permuted = run(x[order], keys[order], dy[order])[-1]
    case["permutation_invariance"] = bitwise_equal(original, permuted)
    case["gating_properties"].append("permutation_invariance")
    assert case["permutation_invariance"], (name, shape)
    if embedding:
        case["duplicate_id_permutation"] = dict(
            upstream=dy[:, 0].tolist(),
            logical_positions=positions.tolist(),
            reordered_positions=order.tolist(),
            observed=[original[0, 0].item(), permuted[0, 0].item()],
        )


def _record_duplicate_gradients(
    case: Case, original: Tensor, reordered: Tensor, upstream: Tensor
) -> None:
    """Record both measured orders. The arrival-order BF16 fold is only a diagnostic."""
    baseline = torch.zeros_like(original)
    for contribution in upstream:
        baseline[0].add_(contribution)
    case["baseline_accuracy"] = {
        "dW": accuracy(original, baseline, "BF16 arrival-order left fold", 0, expected_dtype=BF16)
    }
    same = bitwise_equal(original, reordered)
    observed = [original[0, 0].item(), reordered[0, 0].item()]
    case["duplicate_id_permutation"] = dict(upstream=upstream[:, 0].tolist(), observed=observed)
    case["permutation_invariance"] = same
    case["gating_properties"].append("permutation_invariance")
    case["model_semantics_match"] = same and case["accuracy_vs_fp64"]["dW"]["within_tolerance"]
    if not same:
        _record_gap(
            case,
            "permutation_invariance",
            upstream[:, 0].double().sum().item(),
            observed.copy(),
            "Repeat ID 0 and swap the last two upstream gradients.",
        )


def _embedding(audit):
    from rl_engine.backends.cuda.embedding.embedding import SM90EmbeddingOp
    from rl_engine.ops.embedding.canonical_embedding import canonical_embedding

    op = SM90EmbeddingOp()
    name = type(op).__name__
    w = rand(V, H)
    for t in (1, 7, 16, 128, 512):
        ids = torch.randperm(V, device="cuda")[:t]
        dy = rand(t, H)
        _differentiable(
            audit,
            name,
            dict(T=t, V=V, H=H),
            "BF16 lookup",
            op,
            F.embedding,
            F.embedding,
            (ids, w),
            {0},
            [("dW", [1], ["dW"])],
            dy,
            tolerance=0,
        )
    audit.reject(
        name,
        dict(T=1, V=V, H=H, id=V),
        "invalid token ID",
        lambda: op(ids.new_tensor([V]), w),
        RuntimeError,
        "token ids must be in",
        dict(T=1, V=V, H=H),
        status="passed",
    )
    ids = torch.zeros(3, device="cuda", dtype=torch.long)
    dy = w.new_tensor(reuse_evidence.DUPLICATE_UPSTREAM)[:, None].expand(3, H).contiguous()
    backward = _vjp(op, (ids, w), [1], dy)
    padded = _vjp(
        op, (torch.cat((ids, ids[:1])), w), [1], torch.cat((dy, torch.zeros_like(dy[:1])))
    )
    expected = torch.zeros_like(w, dtype=torch.float64)
    expected[0] = dy.double().sum(0)
    case = audit.measure(
        name,
        dict(T=3, V=V, H=H),
        "dW",
        "three duplicate token IDs",
        backward,
        _vjp(F.embedding, (ids, w), [1], dy),
        expected,
        padded,
        outputs=("dW",),
        layout="Append the same ID with zero upstream gradient.",
        reference="FP64 sum of three contributions",
        tolerance=0,
    )
    del expected
    reordered = _vjp(op, (ids, w), [1], dy[[0, 2, 1]])()[0]
    _record_duplicate_gradients(case, backward()[0], reordered, dy)
    del reordered
    _canonical(
        audit,
        canonical_embedding,
        case["shape"],
        ids,
        w,
        dy,
        F.embedding,
        F.embedding,
        forward_op=op,
        family="cuda",
    )


def _lm_head(audit):
    from rl_engine.backends.cuda.embedding.lm_head import SM90LMHeadOp
    from rl_engine.ops.embedding.canonical_lm_head import canonical_cuda_lm_head_fp32

    op = SM90LMHeadOp()
    w = rand(V, H, scale=H**-0.5)
    for t in (1, 4, 16, 64):
        _differentiable(
            audit,
            type(op).__name__,
            dict(T=t, V=V, H=H),
            "untied BF16",
            op,
            F.linear,
            F.linear,
            (rand(t, H), w),
            {0},
            [("dX", [0], ["dX"]), ("dW", [1], ["dW"])],
            rand(t, V, scale=V**-0.5),
            allow_dw_gap=True,
            required={"dX": "det_gemm_naive"},
        )
    _canonical(
        audit,
        canonical_cuda_lm_head_fp32,
        dict(T=16, V=V, H=H),
        rand(16, H),
        w,
        rand(16, V, scale=V**-0.5, dtype=torch.float32),
        lambda x, w: F.linear(x.float(), w.float()),
        F.linear,
        missing_rowwise=("backward", type(op).__name__, "dX"),
    )


def _activation(audit):
    from rl_engine.backends.cuda.activation.swiglu import SiLUCudaOp, SwiGLUCudaOp

    for t in (1, 16, 256, 2048):
        for op, width, count in ((SiLUCudaOp(), 256, 1), (SwiGLUCudaOp(), 512, 2)):
            args = tuple(rand(t, width) for _ in range(count))

            def native(x, up=None):
                return F.silu(x) if up is None else F.silu(x) * up

            _differentiable(
                audit,
                type(op).__name__,
                dict(T=t, D=width),
                "BF16",
                op,
                native,
                native,
                args,
                set(range(count)),
                [("backward", list(range(count)), ["dX"] if count == 1 else ["dGate", "dUp"])],
                rand(t, width),
            )


def _rmsnorm(audit):
    from rl_engine.backends.cuda.norm.rmsnorm import RMSNormCudaOp
    from rl_engine.ops.norm.canonical_rmsnorm import canonical_cuda_rmsnorm

    op = RMSNormCudaOp()
    for d in (2048, 256, 128):
        offset = rand(d, scale=0.1)
        for t in (1, 16, 256, 2048):
            x, dy = rand(t, d), rand(t, d)
            for profile, weight in (
                ("standard weight", offset),
                ("BF16 pre-folded 1+w", folded_weight(offset)),
                ("FP32 effective 1+w", 1 + offset.float()),
            ):

                def golden(x, w):
                    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * w

                def native(x, w):
                    return F.rms_norm(x.float(), (x.shape[-1],), w.float(), eps=1e-6).to(x.dtype)

                cases = _differentiable(
                    audit,
                    type(op).__name__,
                    dict(T=t, D=d, eps=1e-6),
                    profile,
                    op,
                    native,
                    golden,
                    (x, weight),
                    {0},
                    [("dX", [0], ["dX"]), ("dW", [1], ["dW"])],
                    dy,
                )
                if profile.startswith("BF16"):

                    parameter = offset.detach().requires_grad_()
                    rows = x.detach().requires_grad_()

                    def evaluate(effective):
                        y = op(rows, effective)
                        dx, dw, deffective = torch.autograd.grad(
                            y, (rows, parameter, effective), dy
                        )
                        return {"forward": y.detach(), "dX": dx, "dW": dw}, deffective

                    folded, folded_dw = evaluate(folded_weight(parameter))
                    full, full_dw = evaluate(1 + parameter.float())
                    for direction, case in cases.items():
                        actual, expected = folded[direction], full[direction]
                        metrics = _difference(actual, expected)
                        if direction == "forward":
                            # Both outputs use the same sign at each coordinate.
                            metrics["max_bf16_ulps"] = (
                                (actual.view(torch.int16).int() - expected.view(torch.int16).int())
                                .abs()
                                .max()
                                .item()
                            )
                        if direction == "dW":
                            metrics["effective_weight_gradient"] = dict(
                                **_difference(folded_dw, full_dw),
                                equal_after_bf16_cast=bitwise_equal(folded_dw, full_dw.to(BF16)),
                            )
                        case["fp32_1_plus_w"] = metrics
                        case["model_semantics_match"] = metrics["byte_equal"]
                        if not case["model_semantics_match"]:
                            case.update(
                                status="qualified_with_gap",
                                gap_details=dict(
                                    property="FP32 effective 1+w",
                                    expected="equal returned values",
                                    observed=metrics,
                                    reproducer=f"Compare {direction} from the same CUDA op with "
                                    "BF16 pre-folded and FP32 effective weights, fixing x and dY.",
                                ),
                            )
                if (t, d) == (16, H) and profile == "FP32 effective 1+w":
                    _canonical(
                        audit,
                        canonical_cuda_rmsnorm,
                        dict(T=t, D=d, eps=1e-6),
                        x,
                        weight,
                        dy,
                        native,
                        golden,
                        eps=1e-6,
                        parameter_id="norm",
                    )

    # 4-stream HC/PLE grouped RMSNorm fixture: [T, 4, 2048] with distinct per-stream weights.
    hc_count = GEOMETRY["hc_count"]
    stream_scales = torch.tensor([0.25, 0.75, 1.5, 3.0], device="cuda", dtype=torch.float32)
    weight_shifts = torch.tensor([-0.2, 0.05, 0.25, 0.5], device="cuda", dtype=torch.float32)
    w_hc = (
        (
            torch.randn((hc_count, H), device="cuda", dtype=torch.float32) * 0.1
            + weight_shifts[:, None]
        )
        .to(BF16)
        .flatten()
    )

    def grouped_strict(x_flat, w_flat):
        streams = x_flat.unflatten(-1, (hc_count, H))
        weights = (1 + w_flat.float()).unflatten(-1, (hc_count, H))
        return torch.stack(
            [op(streams[:, s].contiguous(), weights[s].contiguous()) for s in range(hc_count)],
            dim=-2,
        ).flatten(-2)

    def grouped_native(x_flat, w_flat):
        streams = x_flat.float().unflatten(-1, (hc_count, H))
        normed = streams * torch.rsqrt(streams.square().mean(-1, keepdim=True) + 1e-6)
        return (normed.flatten(-2) * (1 + w_flat.float())).to(x_flat.dtype)

    def grouped_golden(x_flat, w_flat):
        streams = x_flat.unflatten(-1, (hc_count, H))
        normed = streams * torch.rsqrt(streams.square().mean(-1, keepdim=True) + 1e-6)
        return normed.flatten(-2) * (1 + w_flat)

    for t_hc in (1, 16, 256, 2048):
        x_hc = (
            (
                torch.randn((t_hc, hc_count, H), device="cuda", dtype=torch.float32)
                * stream_scales[None, :, None]
            )
            .to(BF16)
            .flatten(-2)
        )
        dy_hc = rand(t_hc, hc_count * H)
        hc_cases = _differentiable(
            audit,
            type(op).__name__,
            dict(T=t_hc, hc_count=hc_count, group_size=H, D=hc_count * H, eps=1e-6),
            "4-stream HC/PLE grouped FP32 1+w",
            grouped_strict,
            grouped_native,
            grouped_golden,
            (x_hc, w_hc),
            {0},
            [("dX", [0], ["dX"]), ("dW", [1], ["dW"])],
            dy_hc,
        )
        if t_hc == 16:
            with torch.no_grad():
                ref_hc = grouped_native(x_hc, w_hc)
                per_stream_out = grouped_strict(x_hc, w_hc)
                shared_w_out = op(x_hc.reshape(-1, H).contiguous(), 1 + w_hc[:H].float()).reshape(
                    t_hc, hc_count * H
                )
                flat_width_out = op(x_hc, 1 + w_hc.float())
                hc_cases["forward"]["grouped_semantics_controls"] = {
                    "per_stream_vs_model_ref": _difference(per_stream_out, ref_hc),
                    "shared_stream0_weight_error": _difference(shared_w_out, ref_hc),
                    "flat_8192_norm_error": _difference(flat_width_out, ref_hc),
                }


def _selected(z, ids):
    return z.log_softmax(-1).gather(1, ids.clamp_min(0)[:, None]).flatten().masked_fill(ids < 0, 0)


def _vocab_parallel(audit, z, ids):
    from rl_engine.backends.cuda.logprob.vocab_parallel_logp import CudaVocabParallelLogprobOp
    from rl_engine.backends.extension import _C
    from rl_engine.contracts.operators.logprob import (
        LogprobContract,
        LogprobDType,
        LogprobRole,
        MaskSpec,
        ReductionSpec,
        ShardingSpec,
    )
    from rl_engine.reference.logprob.vocab_parallel_logp import _merge_tile_partials

    op = CudaVocabParallelLogprobOp()

    def apply(z, ids):
        contract = LogprobContract(
            LogprobRole.TRAIN,
            LogprobDType.BF16,
            MaskSpec(len(ids), (True,) * len(ids)),
            ShardingSpec(0, 1, ((0, V),), V, V),
            ReductionSpec(),
        )
        return op.apply(z, ids, contract=contract, num_vocab_tiles=64)

    def native(z, ids):
        return _selected(z, ids), z.logsumexp(-1)

    case = audit.measure(
        op.backend_id,
        dict(T=len(ids), V=V, num_vocab_tiles=64),
        "forward",
        "BF16 / TP1",
        lambda: apply(z, ids),
        lambda: native(z.float(), ids),
        native(z.double(), ids),
        lambda: tuple(x[1:].flip((0,)) for x in apply(_expand(z), _expand(ids))),
        outputs=("lp", "lse"),
        isolated_row=(1, lambda: apply(z[1:2], ids[1:2])) if len(ids) > 1 else None,
        tolerance=1e-6,
    )
    lp, lse = apply(z, ids)
    simulations = {}
    tp_failures: Case = {}
    for tp in (2, 4, 8):
        maxima, sums = [], []
        target = torch.zeros_like(lp)
        for rank, shard in enumerate(z.chunk(tp, 1)):
            start = rank * (V // tp)
            local = ids - start
            m, s = _C.deterministic_logp_tile_stats(shard.contiguous(), start, V, 64 // tp)
            maxima.append(m)
            sums.append(s)
            selected = shard.gather(1, local.clamp(0, V // tp - 1)[:, None]).flatten()
            target += torch.where((local >= 0) & (local < V // tp), selected, 0).float()
        merged = _merge_tile_partials(torch.cat(maxima, 1), torch.cat(sums, 1))
        lse_diff = _difference(merged, lse)
        lp_diff = _difference(target - merged, lp)
        simulations[str(tp)] = {
            "lse_equal": lse_diff["byte_equal"],
            "lp_equal": lp_diff["byte_equal"],
            "lse_diff": lse_diff,
            "lp_diff": lp_diff,
        }
        if not (lse_diff["byte_equal"] and lp_diff["byte_equal"]):
            tp_failures[str(tp)] = {"lse": lse_diff, "lp": lp_diff}
    case["single_device_tp_simulation"] = simulations
    case["gating_properties"].append("single_device_tp_simulation")
    if tp_failures:
        _record_gap(
            case,
            "single_device_tp_simulation",
            "raw_bytes_equal",
            tp_failures,
            "Compare TP2/TP4/TP8 tile-merged LSE and selected logprob against TP1.",
        )

    # Both returned tensors contribute independently to the logits VJP.
    def combined(z, ids):
        lp, lse = apply(z, ids)
        return lp + 0.5 * lse

    def ref(z, ids):
        lp, lse = native(z, ids)
        return lp + 0.5 * lse

    def eager(z, ids):
        return ref(z.float(), ids)

    dy = torch.ones_like(lp)
    other = _vjp(combined, (_expand(z), _expand(ids)), [0], _expand(dy))
    audit.measure(
        op.backend_id,
        case["shape"],
        "dlogits",
        "dLP=1, dLSE=0.5",
        _vjp(combined, (z, ids), [0], dy),
        _vjp(eager, (z, ids), [0], dy),
        _vjp(ref, (z.double(), ids), [0], dy.double())(),
        lambda: other()[0][1:].flip((0,)),
        outputs=("dlogits",),
        isolated_row=(
            (1, lambda: _vjp(combined, (z[1:2], ids[1:2]), [0], dy[1:2])())
            if len(ids) > 1
            else None
        ),
        tolerance=0.002,
        required_kernel="deterministic_logp_backward",
    )


def _logprob(audit):
    from rl_engine.backends.cuda.logprob.batch_invariant_logp import BatchInvariantLogpSM90Op
    from rl_engine.backends.cuda.logprob.linear_logp import (
        FusedLinearLogpSM90Op,
        sm90_deterministic_linear_logp,
    )
    from rl_engine.backends.cuda.logprob.logp import DeterministicLogpCUDAOp

    w = rand(V, H, scale=H**-0.5)
    fused = FusedLinearLogpSM90Op()
    for t in (1, 8, 32, 128):
        ids = torch.randint(V, (t,), device="cuda")
        z = rand(t, V)
        for op in (BatchInvariantLogpSM90Op(), DeterministicLogpCUDAOp()):
            target = ids.clone()
            if isinstance(op, BatchInvariantLogpSM90Op) and t > 1:
                target[-1] = -100
            logits = z if isinstance(op, BatchInvariantLogpSM90Op) else z.float()

            def native(z, ids):
                return _selected(z.float(), ids)

            _differentiable(
                audit,
                type(op).__name__,
                dict(T=t, V=V),
                str(logits.dtype),
                op,
                native,
                _selected,
                (logits, target),
                {0, 1},
                [("dlogits", [0], ["dlogits"])],
                rand(t, dtype=torch.float32),
                tolerance=0.002 if logits.dtype == BF16 else 1e-6,
                required=(
                    {"dlogits": "_batch_invariant_logp_bwd_kernel"}
                    if isinstance(op, BatchInvariantLogpSM90Op)
                    else None
                ),
            )
            if isinstance(op, BatchInvariantLogpSM90Op) and t > 1:
                assert op(logits, target)[-1].item() == 0
                masked_grad = _vjp(
                    op, (logits, target), [0], torch.ones_like(target, dtype=torch.float32)
                )()
                assert torch.count_nonzero(masked_grad[0][-1]).item() == 0
        _vocab_parallel(audit, z, ids)
        x = rand(t, H)

        def linear_native(x, w, ids):
            return _selected(F.linear(x, w).float(), ids)

        def golden(x, w, ids):
            return _selected(F.linear(x, w), ids)

        def frozen(x, w, ids):
            return sm90_deterministic_linear_logp(x, w, ids)[0]

        dy = rand(t, dtype=torch.float32)
        for linear, name in (
            (fused, type(fused).__name__),
            (frozen, "sm90_deterministic_linear_logp"),
        ):
            cases = _differentiable(
                audit,
                name,
                dict(T=t, V=V, H=H),
                "selected labels",
                linear,
                linear_native,
                golden,
                (x, w, ids),
                {0, 2},
                [("dX", [0], ["dX"]), ("dW", [1], ["dW"])],
                dy,
                required=(
                    {
                        "forward": "fused_linear_logp_sm90_kernel",
                        "dX": "fused_linear_logp_backward_dlogits",
                    }
                    if linear is fused
                    else None
                ),
                allow_dx_gap=True,
                allow_dw_gap=True,
            )
            if t == 1:

                def boundary_target(size):
                    args = (_repeat_row(x, size), w, ids.new_zeros(size))
                    return {"dX": _vjp(linear, args, [0], dy.new_ones(size))()[0]}

                _check_singleton_batches(
                    cases["dX"], boundary_target(1), boundary_target, "target_id=0, dLP=1", True
                )
        if t == 1:
            audit.reject(
                type(fused).__name__,
                dict(T=1, V=V, H=H, label=-100),
                "ignore_index",
                lambda: fused(x, w, torch.full_like(ids, -100)),
                ValueError,
                "target_ids out of range",
                dict(T=1, V=V, H=H),
            )


def _shared_expert(audit):
    from rl_engine.backends.cuda.activation.swiglu import SwiGLUCudaOp
    from rl_engine.backends.cuda.gemm.det_gemm import det_gemm_linear as linear
    from rl_engine.backends.cuda.gemm.det_gemm import det_gemm_linear_input_gradient as dx
    from rl_engine.backends.cuda.gemm.det_gemm import det_gemm_linear_weight_gradient as dw
    from rl_engine.backends.extension import _C

    w1, w2, wg = (
        rand(2 * INTERMEDIATE, H, scale=H**-0.5),
        rand(H, INTERMEDIATE, scale=INTERMEDIATE**-0.5),
        rand(1, H, scale=H**-0.5),
    )
    name, profile = "fused_shared_expert_fc1_swiglu", "BF16 P5 + FC2 + independent sigmoid gate"

    def forward(x):
        h = _C.fused_shared_expert_fc1_swiglu(x, w1)
        mlp = linear(h, w2)
        gate = linear(x, wg).float().sigmoid()
        return (mlp.float() * gate).to(BF16), h, mlp, gate

    def eager(x, w1, w2, wg):
        g, u = F.linear(x, w1).chunk(2, -1)
        return F.linear(F.silu(g) * u, w2), F.linear(x, wg).sigmoid()

    def backward(x, dy):
        _, h, mlp, gate = forward(x)
        activation = SwiGLUCudaOp()

        def run():
            # FC1 fusion only saved h. Recompute the packed preactivations for the VJP.
            g, u = linear(x, w1).detach().requires_grad_().chunk(2, -1)
            act = activation(g, u)
            dg = ((dy.float() * mlp.float()).sum(-1, keepdim=True) * gate * (1 - gate)).to(BF16)
            dm = (dy.float() * gate).to(BF16)
            dgu = torch.autograd.grad(act, (g, u), dx(dm, w2))
            packed = torch.cat(dgu, -1)
            a, b = dx(packed, w1), dx(dg, wg)
            return a + b, a, b, dw(x, packed), dw(h, dm), dw(x, dg)

        return run

    for t in (1, 16, 128, 1024):
        x, dy = rand(t, H), rand(t, H)
        g, u = _C.det_gemm_fwd_rhs_transposed(x, w1).float().chunk(2, -1)
        p5 = (g * torch.sigmoid(g) * u).to(BF16)

        def reference(args):
            mlp, gate = eager(*args)
            return mlp * gate

        args = (x, w1, w2, wg)
        fp64 = tuple(a.double().requires_grad_() for a in args)
        shape = dict(T=t, H=H, I=INTERMEDIATE)
        case = audit.measure(
            name,
            shape,
            "forward",
            profile,
            lambda: forward(x)[0],
            lambda: reference(args),
            reference(fp64),
            lambda: forward(_expand(x))[0][1:].flip((0,)),
            isolated_row=(1, lambda: forward(x[1:2])[0]) if t > 1 else None,
            tolerance=0.025,
            required_kernel="fused_shared_expert_sm90",
        )
        p5_diff = _difference(forward(x)[1], p5)
        case["unfused_p5_byte_equal"] = p5_diff["byte_equal"]
        case["unfused_p5_diff"] = p5_diff
        case["gating_properties"].append("unfused_p5_byte_equal")
        if not p5_diff["byte_equal"]:
            _record_gap(
                case,
                "unfused_p5_byte_equal",
                "raw_bytes_equal",
                p5_diff,
                "Compare fused_shared_expert_fc1_swiglu output against unfused P5 "
                "FP32 SwiGLU epilogue rounded once to BF16.",
            )

        def eager_backward(args, dy):
            leaves = tuple(a.detach().requires_grad_() for a in args)
            m, g = eager(*leaves)

            def run():
                dm, dw1, dw2 = torch.autograd.grad(m, leaves[:3], dy * g, retain_graph=True)
                dg, dwg = torch.autograd.grad(
                    g, (leaves[0], leaves[3]), (dy * m).sum(-1, keepdim=True), retain_graph=True
                )
                return dm + dg, dm, dg, dw1, dw2, dwg

            return run

        padded = backward(torch.cat((x, x[:1])), torch.cat((dy, torch.zeros_like(dy[:1]))))

        def variant():
            total, mlp, gate, *weights = padded()
            return total[:-1], mlp[:-1], gate[:-1], *weights

        def singleton_batch(size):
            dx = backward(_repeat_row(x, size), _repeat_row(dy, size))()[:3]
            return dict(zip(("dX", "dX_mlp", "dX_gate"), dx, strict=True))

        def isolated_gradients():
            dx = backward(x[1:2], dy[1:2])()[:3]
            return dict(zip(("dX", "dX_mlp", "dX_gate"), dx, strict=True))

        case = audit.measure(
            name,
            shape,
            "composed backward",
            profile,
            backward(x, dy),
            eager_backward(args, dy),
            eager_backward(fp64, dy.double())(),
            variant,
            singleton_batch=singleton_batch if t == 1 else None,
            isolated_row=(1, isolated_gradients) if t > 1 else None,
            outputs=("dX", "dX_mlp", "dX_gate", "dW_fc1", "dW_fc2", "dW_gate"),
            tolerance=0.03,
            layout="Append the first input row with zero upstream gradient.",
            allow_bi_gap=True,
        )
        ordered = backward(x, dy)()
        reversed_grads = backward(x.flip((0,)), dy.flip((0,)))()
        case["permutation_invariance"] = {
            key: bitwise_equal(a, b)
            for key, a, b in zip(
                ("dW_fc1", "dW_fc2", "dW_gate"), ordered[3:], reversed_grads[3:], strict=True
            )
        }
        case["informational_properties"].append("permutation_invariance")


def _route_plan(audit):
    from rl_engine.kernels.ops.cuda.moe.route_plan import (
        build_plan_cuda,
        combine_cuda,
        dispatch_backward_cuda,
        slot_sum_cuda,
    )
    from rl_engine.kernels.ops.pytorch.moe.route_plan import build_plan, dispatch, slot_sum

    t = 16
    ids = torch.randint(255, (t, 6), dtype=torch.int32, device="cuda")
    weights = rand(t, 6, dtype=torch.float32)
    x, shared, residual = rand(t, H), rand(t, H), rand(t, H)
    shape = dict(T=t, E=256, top_k=6, H=H)

    def fields(plan):
        return plan.perm, plan.inv, plan.expert_offsets

    def extended_plan():
        p = build_plan_cuda(torch.cat((ids, torch.full_like(ids[:1], 255))), 256)
        offs = p.expert_offsets.clone()
        offs[-1] -= 6
        return p.perm[:-6], p.inv[:-1], offs

    audit.measure(
        "build_plan_cuda",
        shape,
        "forward",
        "control",
        lambda: fields(build_plan_cuda(ids, 256)),
        lambda: fields(build_plan(ids, 256)),
        fields(build_plan(ids, 256)),
        extended_plan,
        outputs=("perm", "inv", "expert_offsets"),
        tolerance=0,
        layout="Append a token assigned exclusively to expert 255; strip its six final slots.",
        reference="build_plan stable integer sort",
    )
    audit.reject(
        "build_plan_cuda",
        dict(T=t, E=256, top_k=8, H=H),
        "Qwen4",
        lambda: build_plan_cuda(ids.new_zeros(t, 8), 256),
        ValueError,
        "ids must be [T, 6]",
        shape,
    )

    def routed(ids, x, weights):
        p = build_plan_cuda(ids, 256)
        rows, scales, slots = dispatch(x, weights, p)
        assert bitwise_equal(slots.long(), p.perm)
        return (rows.float() * scales[:, None]).to(BF16), p

    rows, p = routed(ids, x, weights)
    single_rows, single_plan = routed(ids[1:2], x[1:2], weights[1:2])
    alt, pa = routed(_expand(ids), _expand(x), _expand(weights))
    padded_x, padded_w = torch.cat((x, x[:1])), torch.cat((weights, weights[:1]))
    padded_plan = build_plan_cuda(torch.cat((ids, torch.full_like(ids[:1], 255))), 256)

    def golden_dispatch():
        slots = torch.argsort(ids.flatten(), stable=True)
        return x[slots // 6], weights.flatten()[slots], slots.to(torch.int32)

    audit.measure(
        "dispatch",
        shape,
        "forward",
        "top_k=6 exact gather",
        lambda: dispatch(x, weights, p),
        golden_dispatch,
        golden_dispatch(),
        lambda: tuple(a[:-6] for a in dispatch(padded_x, padded_w, padded_plan)),
        outputs=("rows", "weights", "slots"),
        reference="PyTorch stable expert sort and gather",
        tolerance=0,
        layout="Append one token whose slots all sort last (expert 255).",
    )
    summed = ((weights.double()[:, :, None] * x.double()[:, None]).to(BF16).double()).sum(1)
    for name, fn, s, r, dtype in (
        ("slot_sum_cuda", slot_sum_cuda, None, None, BF16),
        ("combine_cuda", combine_cuda, shared, residual, BF16),
        ("dispatch_backward_cuda", dispatch_backward_cuda, shared, None, torch.float32),
    ):

        def call(rows, p, s, r):
            if name == "dispatch_backward_cuda":
                return fn(rows, p, s)
            return fn(rows, p, s, r)

        expected = summed + (0 if s is None else s.double()) + (0 if r is None else r.double())
        audit.measure(
            name,
            shape,
            "backward" if name == "dispatch_backward_cuda" else "forward",
            "top_k=6 control",
            lambda: call(rows, p, s, r),
            lambda: slot_sum(rows, p, s, r, dtype),
            expected,
            lambda: call(
                alt, pa, None if s is None else _expand(s), None if r is None else _expand(r)
            )[1:].flip((0,)),
            isolated_row=(
                1,
                lambda: call(
                    single_rows,
                    single_plan,
                    None if s is None else s[1:2],
                    None if r is None else r[1:2],
                ),
            ),
            check_permutation=True,
            tolerance=0.002 if dtype == BF16 else 1e-6,
        )


def _stable_topk(audit):
    from rl_engine.contracts.operators.qsa_block_select import QSABlockSelectContract
    from rl_engine.kernels.ops.cuda.topk.stable_topk import StableTopkCudaOp
    from rl_engine.kernels.ops.pytorch.topk.stable_topk import stable_topk_per_row
    from rl_engine.ops.attention.qsa_block_select import qsa_select_blocks

    op = StableTopkCudaOp()
    for width, k in [(w, 512) for w in (128, 512, 513, 1024, 4096, 8192)] + [(256, 8)]:
        logits = rand(3, width, dtype=torch.float32)
        logits[0].fill_(1)
        logits[1, 5:8] = logits.new_tensor([float("nan"), float("inf"), -float("inf")])
        starts = torch.tensor([0, 4, 9], device="cuda", dtype=torch.int32)
        ends = starts.new_tensor([width, width - 2, 9])
        args = (logits, starts, ends)
        case = audit.measure(
            type(op).__name__,
            dict(T=3, cols=width, top_k=k),
            "forward",
            "MoE router" if k == 8 else "QSA blocks",
            lambda: op(*args, k),
            lambda: stable_topk_per_row(*args, k),
            stable_topk_per_row(*args, k),
            lambda: op(*map(_expand, args), k)[1:].flip((0,)),
            isolated_row=(1, lambda: op(*(a[1:2] for a in args), k)),
            check_permutation=True,
            reference="stable_topk_per_row ordered_bits(score) desc, local_index desc",
            tolerance=0,
        )
        actual = op(*args, k)
        ids = actual[0].tolist()
        expected = list(range(width - 1, max(-1, width - k - 1), -1)) + [-1] * max(0, k - width)
        if ids != expected or not (actual[2] == -1).all():
            raise RuntimeError(f"Invalid stable top-{k} order or padding at width {width}")
        if k == 8:
            case["moe_tie_ids"] = ids
            case["model_semantics_match"] = ids == list(range(k))
            if not case["model_semantics_match"]:
                _record_gap(
                    case,
                    "smaller expert ID first",
                    list(range(k)),
                    ids,
                    f"{width} equal FP32 router scores, k={k}",
                )
        else:
            # The first row ties at every column. Exercise the actual QW4-23 producer
            # at a position where all blocks are complete, including the 513-way cutoff.
            contract = QSABlockSelectContract(
                block_topk=k, compress_ratio=GEOMETRY["indexer_compress_ratio"]
            )
            position = width * contract.compress_ratio - 1
            selected = qsa_select_blocks(
                logits[:1], starts.new_tensor([position]), contract=contract
            )
            ids = selected[0].tolist()
            matches = bitwise_equal(selected, actual[:1])
            case["qsa_producer"] = {"ordered_ids": ids, "matches_stable_topk": matches}
            case["gating_properties"].append("qsa_producer")
            case["model_semantics_match"] = matches and ids == expected
            if not case["model_semantics_match"]:
                _record_gap(
                    case,
                    "qsa_producer",
                    expected,
                    case["qsa_producer"],
                    f"Select {k} from {width} equal scores at position {position}.",
                )


def _attention(audit):
    from rl_engine.backends.cuda.attention.deterministic_attn import DeterministicAttentionOp

    op = DeterministicAttentionOp()
    control = dict(B=2, S=8, Hq=16, Hkv=2, D=128, causal=True)
    for d, kv, causal in ((72, 16, False), (256, 2, True), (128, 2, True)):
        args = (rand(2, 16, 8, d), rand(2, kv, 8, d), rand(2, kv, 8, d))
        if d != 128:
            audit.reject(
                op.backend_id,
                dict(B=2, S=8, Hq=16, Hkv=kv, D=d, causal=causal),
                "ViT" if d == 72 else "MTP",
                lambda: op(*args, causal=causal),
                ValueError,
                "head dim D must be 128",
                control,
            )
            continue

        def eager(q, k, v):
            return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)

        _differentiable(
            audit,
            op.backend_id,
            control,
            "causal GQA control",
            op,
            eager,
            eager,
            args,
            {0, 1, 2},
            [("backward", [0, 1, 2], ["dQ", "dK", "dV"])],
            rand(2, 16, 8, d),
        )


def local_smoke() -> Case:
    from rl_engine.ops.sampling.policy import sampling_keep_mask
    from rl_engine.reference.loss.grpo_loss import NativeGRPOLossOp
    from rl_engine.reference.loss.ratio_kl import NativeRatioKLOp
    from rl_engine.reference.packing.pack import NativePackOp

    torch.manual_seed(SEED)
    ids = torch.tensor([[1, V - 1], [5, 0]])
    mask = torch.tensor([[True, True], [True, False]])
    pack = NativePackOp()
    packed, cu = pack(ids, mask)
    if cu.tolist() != [0, 2, 3] or not torch.equal(pack.unpack(packed, mask), ids):
        raise RuntimeError("Invalid packed offsets or round trip")
    logits = torch.randn(2, 2, V)
    old = logits.log_softmax(-1).gather(-1, ids[:, :, None]).squeeze(-1)
    ratio, kl = NativeRatioKLOp()(logits, logits, ids, mask, old)
    # The two logits tensors are identical. Keep these checks active under python -O.
    torch.testing.assert_close(ratio, torch.ones_like(old), atol=0, rtol=0)
    torch.testing.assert_close(kl, torch.zeros_like(old), atol=0, rtol=0)
    loss, policy, penalty = NativeGRPOLossOp()(
        logits, logits, ids, old, torch.tensor([1.0, -1.0]), mask, samples_per_prompt=2, beta=0.1
    )
    torch.testing.assert_close(loss, loss.new_tensor(-1 / 3))
    if not torch.equal(loss, policy) or penalty.item() != 0:
        raise RuntimeError("GRPO loss differs from the policy loss with zero KL")
    values = logits.view(-1, V)
    top_k, top_p = 20, 0.95
    keep = sampling_keep_mask(values, top_k=top_k, top_p=top_p)
    counts = keep.sum(-1)
    if not ((counts > 0) & (counts <= top_k)).all():
        raise RuntimeError("Invalid number of retained sampling candidates")
    sample = torch.multinomial(values.masked_fill(~keep, -torch.inf).softmax(-1), 1)
    if not keep.gather(1, sample).all():
        raise RuntimeError("Sampled a token outside the keep mask")
    return {
        "NativePackOp": cu.tolist(),
        "NativeRatioKLOp": {"ratio": ratio[0, 0].item(), "KL": kl[0, 0].item()},
        "NativeGRPOLossOp": loss.item(),
        "sampling_keep_mask + multinomial": {
            "top_k": top_k,
            "top_p": top_p,
            "sample": sample.flatten().tolist(),
        },
    }


RUNNERS = dict(
    embedding=_embedding,
    lm_head=_lm_head,
    logprob=_logprob,
    rmsnorm=_rmsnorm,
    gemm=_gemm,
    activation=_activation,
    shared_expert=_shared_expert,
    route_plan=_route_plan,
    stable_topk=_stable_topk,
    attention=_attention,
)


def expected_case_keys() -> set[CaseKey]:
    """Exact catalog of all 1,250 required Hopper qualification case keys."""
    keys: set[CaseKey] = set()

    def add(family: str, op: str, profile: str, direction: str, shape: dict[str, Any]) -> None:
        keys.add((family, op, profile, direction, tuple(sorted(shape.items()))))

    # 1. embedding (14)
    for t in (1, 7, 16, 128, 512):
        for way in ("forward", "dW"):
            add("embedding", "SM90EmbeddingOp", "BF16 lookup", way, dict(T=t, V=V, H=H))
    add("embedding", "SM90EmbeddingOp", "invalid token ID", "forward", dict(T=1, V=V, H=H, id=V))
    add("embedding", "SM90EmbeddingOp", "three duplicate token IDs", "dW", dict(T=3, V=V, H=H))
    for way in ("forward", "dW"):
        add(
            "embedding",
            "rl_engine.ops.embedding.canonical_embedding:canonical_embedding",
            "logical-key CUDA session",
            way,
            dict(T=3, V=V, H=H),
        )

    # 2. lm_head (14)
    for t in (1, 4, 16, 64):
        for way in ("forward", "dX", "dW"):
            add("lm_head", "SM90LMHeadOp", "untied BF16", way, dict(T=t, V=V, H=H))
    for way in ("forward", "backward"):
        add(
            "lm_head",
            "rl_engine.ops.embedding.canonical_lm_head:canonical_cuda_lm_head_fp32",
            "logical-key CUDA session",
            way,
            dict(T=16, V=V, H=H),
        )

    # 3. logprob (49)
    for t in (1, 8, 32, 128):
        for way in ("forward", "dlogits"):
            add("logprob", "BatchInvariantLogpSM90Op", "torch.bfloat16", way, dict(T=t, V=V))
            add("logprob", "DeterministicLogpCUDAOp", "torch.float32", way, dict(T=t, V=V))
        add(
            "logprob",
            "cuda-vocab-parallel-logp-ws2",
            "BF16 / TP1",
            "forward",
            dict(T=t, V=V, num_vocab_tiles=64),
        )
        add(
            "logprob",
            "cuda-vocab-parallel-logp-ws2",
            "dLP=1, dLSE=0.5",
            "dlogits",
            dict(T=t, V=V, num_vocab_tiles=64),
        )
        for op in ("FusedLinearLogpSM90Op", "sm90_deterministic_linear_logp"):
            for way in ("forward", "dX", "dW"):
                add("logprob", op, "selected labels", way, dict(T=t, V=V, H=H))
    add(
        "logprob",
        "FusedLinearLogpSM90Op",
        "ignore_index",
        "forward",
        dict(T=1, V=V, H=H, label=-100),
    )

    # 4. rmsnorm (122)
    for d in (2048, 256, 128):
        for t in (1, 16, 256, 2048):
            for profile in ("standard weight", "BF16 pre-folded 1+w", "FP32 effective 1+w"):
                for way in ("forward", "dX", "dW"):
                    add("rmsnorm", "RMSNormCudaOp", profile, way, dict(T=t, D=d, eps=1e-6))
    for way in ("forward", "backward"):
        add(
            "rmsnorm",
            "rl_engine.ops.norm.canonical_rmsnorm:canonical_cuda_rmsnorm",
            "logical-key CUDA session",
            way,
            dict(T=16, D=H, eps=1e-6),
        )
    for t in (1, 16, 256, 2048):
        for way in ("forward", "dX", "dW"):
            add(
                "rmsnorm",
                "RMSNormCudaOp",
                "4-stream HC/PLE grouped FP32 1+w",
                way,
                dict(T=t, hc_count=4, group_size=H, D=4 * H, eps=1e-6),
            )

    # 5. gemm (506 sm90 + 504 cublaslt_nosplitk = 1010)
    for op in (_SM90_GEMM, _LT_GEMM):
        for k, n in PROJECTIONS:
            for m in GEMM_ROWS:
                for way in ("forward", "dX", "dW"):
                    add("gemm", op, "BF16 linear", way, dict(M=m, N=n, K=k))
    add(
        "gemm",
        "DetGemmOp",
        "BF16 linear passing control",
        "forward",
        dict(M=16, N=9216, K=H),
    )
    add(
        "gemm",
        "rl_engine.ops.gemm.canonical_linear:canonical_linear_fp32",
        "logical-key CUDA session",
        "forward",
        dict(M=16, N=9216, K=H),
    )

    # 6. activation (16)
    for t in (1, 16, 256, 2048):
        for op, width in (("SiLUCudaOp", 256), ("SwiGLUCudaOp", 512)):
            for way in ("forward", "backward"):
                add("activation", op, "BF16", way, dict(T=t, D=width))

    # 7. shared_expert (8)
    for t in (1, 16, 128, 1024):
        for way in ("forward", "composed backward"):
            add(
                "shared_expert",
                "fused_shared_expert_fc1_swiglu",
                "BF16 P5 + FC2 + independent sigmoid gate",
                way,
                dict(T=t, H=H, I=INTERMEDIATE),
            )

    # 8. route_plan (6)
    control_rp = dict(T=16, E=256, top_k=6, H=H)
    add("route_plan", "build_plan_cuda", "control", "forward", control_rp)
    add("route_plan", "build_plan_cuda", "Qwen4", "forward", dict(T=16, E=256, top_k=8, H=H))
    add("route_plan", "dispatch", "top_k=6 exact gather", "forward", control_rp)
    add("route_plan", "slot_sum_cuda", "top_k=6 control", "forward", control_rp)
    add("route_plan", "combine_cuda", "top_k=6 control", "forward", control_rp)
    add("route_plan", "dispatch_backward_cuda", "top_k=6 control", "backward", control_rp)

    # 9. stable_topk (7)
    for width in (128, 512, 513, 1024, 4096, 8192):
        add(
            "stable_topk",
            "StableTopkCudaOp",
            "QSA blocks",
            "forward",
            dict(T=3, cols=width, top_k=512),
        )
    add("stable_topk", "StableTopkCudaOp", "MoE router", "forward", dict(T=3, cols=256, top_k=8))

    # 10. attention (4)
    attn_op = "rlkernel.cuda.deterministic_attention"
    add("attention", attn_op, "ViT", "forward", dict(B=2, S=8, Hq=16, Hkv=16, D=72, causal=False))
    add("attention", attn_op, "MTP", "forward", dict(B=2, S=8, Hq=16, Hkv=2, D=256, causal=True))
    for way in ("forward", "backward"):
        add(
            "attention",
            attn_op,
            "causal GQA control",
            way,
            dict(B=2, S=8, Hq=16, Hkv=2, D=128, causal=True),
        )
    return keys


def evaluate_release_gate(
    cases: list[Case], *, expected_keys: set[CaseKey] | None = None
) -> dict[str, Any]:
    """Check every expected key, including the control rows referenced by rejected cases."""
    return reuse_evidence.evaluate_release_gate(
        cases, expected_case_keys() if expected_keys is None else expected_keys
    )


def _expected_family_keys(family: str) -> set[CaseKey]:
    """Select the worker's contract independently of the observations it returns."""
    keys = {key for key in expected_case_keys() if key[0] == family}
    if family != "gemm":
        return keys

    from rl_engine.backends.cuda.gemm.det_gemm import det_gemm_backend_id

    backend = det_gemm_backend_id()
    if backend == _LT_GEMM:
        return {key for key in keys if key[1] == _LT_GEMM}
    if backend == _SM90_GEMM:
        # The SM90 worker also runs the direct linear control and the canonical probe.
        return {key for key in keys if key[1] != _LT_GEMM}
    raise RuntimeError(f"Unknown qualification backend: {backend}")


def qualify(family: str) -> list[Case]:
    if (
        torch.version.hip is not None
        or not torch.cuda.is_available()
        or (torch.cuda.get_device_capability() != (9, 0))
    ):
        raise RuntimeError("QW4-08 requires a CUDA SM90 device")
    torch.manual_seed(SEED)
    audit = Audit(family)
    expected = _expected_family_keys(family)
    RUNNERS[family](audit)
    gate = evaluate_release_gate(audit.cases, expected_keys=expected)
    if not gate["collection_complete"]:
        raise RuntimeError(
            f"{family}: incomplete matrix or invalid evidence "
            f"(missing={gate['missing_case_count']}, duplicate={gate['duplicate_case_count']}, "
            f"unexpected={gate['unexpected_case_count']}, invalid={gate['invalid_case_count']}, "
            f"first error={gate['invalid_cases'][:1]})"
        )
    return audit.cases
