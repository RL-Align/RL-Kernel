# SPDX-License-Identifier: Apache-2.0
"""Validate QW4-08 measurements and their cross-case controls without a GPU."""

from __future__ import annotations

import math
from typing import Any

STATUSES = ("passed", "qualified_with_gap", "fail_closed_unsupported", "missing_binding")
Case = dict[str, Any]
DUPLICATE_UPSTREAM = (256, 1, -256)


CaseKey = tuple[str, str, str, str, tuple[tuple[str, Any], ...]]


def case_key(case: Case) -> CaseKey:
    return (
        case["family"],
        case["operator"],
        case["profile"],
        case["direction"],
        tuple(sorted(case["shape"].items())),
    )


EXPECTED_OUTPUT_DTYPES: dict[tuple[str, str, str, str], dict[str, str]] = {
    ("activation", "SiLUCudaOp", "BF16", "backward"): {"dX": "torch.bfloat16"},
    ("activation", "SiLUCudaOp", "BF16", "forward"): {"out": "torch.bfloat16"},
    ("activation", "SwiGLUCudaOp", "BF16", "backward"): {
        "dGate": "torch.bfloat16",
        "dUp": "torch.bfloat16",
    },
    ("activation", "SwiGLUCudaOp", "BF16", "forward"): {"out": "torch.bfloat16"},
    (
        "attention",
        "rlkernel.cuda.deterministic_attention",
        "causal GQA control",
        "backward",
    ): {"dK": "torch.bfloat16", "dQ": "torch.bfloat16", "dV": "torch.bfloat16"},
    (
        "attention",
        "rlkernel.cuda.deterministic_attention",
        "causal GQA control",
        "forward",
    ): {"out": "torch.bfloat16"},
    ("embedding", "SM90EmbeddingOp", "BF16 lookup", "dW"): {"dW": "torch.bfloat16"},
    ("embedding", "SM90EmbeddingOp", "BF16 lookup", "forward"): {"out": "torch.bfloat16"},
    ("embedding", "SM90EmbeddingOp", "three duplicate token IDs", "dW"): {"dW": "torch.bfloat16"},
    (
        "embedding",
        "rl_engine.ops.embedding.canonical_embedding:canonical_embedding",
        "logical-key CUDA session",
        "dW",
    ): {"dW": "torch.bfloat16"},
    (
        "embedding",
        "rl_engine.ops.embedding.canonical_embedding:canonical_embedding",
        "logical-key CUDA session",
        "forward",
    ): {"out": "torch.bfloat16"},
    ("gemm", "DetGemmOp", "BF16 linear passing control", "forward"): {"out": "torch.bfloat16"},
    ("gemm", "rlkernel.det_gemm.cublaslt_nosplitk.v1", "BF16 linear", "dW"): {
        "out": "torch.bfloat16"
    },
    ("gemm", "rlkernel.det_gemm.cublaslt_nosplitk.v1", "BF16 linear", "dX"): {
        "out": "torch.bfloat16"
    },
    ("gemm", "rlkernel.det_gemm.cublaslt_nosplitk.v1", "BF16 linear", "forward"): {
        "out": "torch.bfloat16"
    },
    ("gemm", "rlkernel.det_gemm.sm90.v1", "BF16 linear", "dW"): {"out": "torch.bfloat16"},
    ("gemm", "rlkernel.det_gemm.sm90.v1", "BF16 linear", "dX"): {"out": "torch.bfloat16"},
    ("gemm", "rlkernel.det_gemm.sm90.v1", "BF16 linear", "forward"): {"out": "torch.bfloat16"},
    ("lm_head", "SM90LMHeadOp", "untied BF16", "dW"): {"dW": "torch.bfloat16"},
    ("lm_head", "SM90LMHeadOp", "untied BF16", "dX"): {"dX": "torch.bfloat16"},
    ("lm_head", "SM90LMHeadOp", "untied BF16", "forward"): {"out": "torch.bfloat16"},
    (
        "lm_head",
        "rl_engine.ops.embedding.canonical_lm_head:canonical_cuda_lm_head_fp32",
        "logical-key CUDA session",
        "forward",
    ): {"out": "torch.float32"},
    ("logprob", "BatchInvariantLogpSM90Op", "torch.bfloat16", "dlogits"): {
        "dlogits": "torch.bfloat16"
    },
    ("logprob", "BatchInvariantLogpSM90Op", "torch.bfloat16", "forward"): {"out": "torch.float32"},
    ("logprob", "DeterministicLogpCUDAOp", "torch.float32", "dlogits"): {
        "dlogits": "torch.float32"
    },
    ("logprob", "DeterministicLogpCUDAOp", "torch.float32", "forward"): {"out": "torch.float32"},
    ("logprob", "FusedLinearLogpSM90Op", "selected labels", "dW"): {"dW": "torch.bfloat16"},
    ("logprob", "FusedLinearLogpSM90Op", "selected labels", "dX"): {"dX": "torch.bfloat16"},
    ("logprob", "FusedLinearLogpSM90Op", "selected labels", "forward"): {"out": "torch.float32"},
    ("logprob", "cuda-vocab-parallel-logp-ws2", "BF16 / TP1", "forward"): {
        "lp": "torch.float32",
        "lse": "torch.float32",
    },
    ("logprob", "cuda-vocab-parallel-logp-ws2", "dLP=1, dLSE=0.5", "dlogits"): {
        "dlogits": "torch.bfloat16"
    },
    ("logprob", "sm90_deterministic_linear_logp", "selected labels", "dW"): {
        "dW": "torch.bfloat16"
    },
    ("logprob", "sm90_deterministic_linear_logp", "selected labels", "dX"): {
        "dX": "torch.bfloat16"
    },
    ("logprob", "sm90_deterministic_linear_logp", "selected labels", "forward"): {
        "out": "torch.float32"
    },
    ("rmsnorm", "RMSNormCudaOp", "4-stream HC/PLE grouped FP32 1+w", "dW"): {
        "dW": "torch.bfloat16"
    },
    ("rmsnorm", "RMSNormCudaOp", "4-stream HC/PLE grouped FP32 1+w", "dX"): {
        "dX": "torch.bfloat16"
    },
    ("rmsnorm", "RMSNormCudaOp", "4-stream HC/PLE grouped FP32 1+w", "forward"): {
        "out": "torch.bfloat16"
    },
    ("rmsnorm", "RMSNormCudaOp", "BF16 pre-folded 1+w", "dW"): {"dW": "torch.bfloat16"},
    ("rmsnorm", "RMSNormCudaOp", "BF16 pre-folded 1+w", "dX"): {"dX": "torch.bfloat16"},
    ("rmsnorm", "RMSNormCudaOp", "BF16 pre-folded 1+w", "forward"): {"out": "torch.bfloat16"},
    ("rmsnorm", "RMSNormCudaOp", "FP32 effective 1+w", "dW"): {"dW": "torch.float32"},
    ("rmsnorm", "RMSNormCudaOp", "FP32 effective 1+w", "dX"): {"dX": "torch.bfloat16"},
    ("rmsnorm", "RMSNormCudaOp", "FP32 effective 1+w", "forward"): {"out": "torch.bfloat16"},
    ("rmsnorm", "RMSNormCudaOp", "standard weight", "dW"): {"dW": "torch.bfloat16"},
    ("rmsnorm", "RMSNormCudaOp", "standard weight", "dX"): {"dX": "torch.bfloat16"},
    ("rmsnorm", "RMSNormCudaOp", "standard weight", "forward"): {"out": "torch.bfloat16"},
    (
        "rmsnorm",
        "rl_engine.ops.norm.canonical_rmsnorm:canonical_cuda_rmsnorm",
        "logical-key CUDA session",
        "backward",
    ): {"dW": "torch.float32", "dX": "torch.bfloat16"},
    (
        "rmsnorm",
        "rl_engine.ops.norm.canonical_rmsnorm:canonical_cuda_rmsnorm",
        "logical-key CUDA session",
        "forward",
    ): {"out": "torch.bfloat16"},
    ("route_plan", "build_plan_cuda", "control", "forward"): {
        "expert_offsets": "torch.int32",
        "inv": "torch.int64",
        "perm": "torch.int64",
    },
    ("route_plan", "combine_cuda", "top_k=6 control", "forward"): {"out": "torch.bfloat16"},
    ("route_plan", "dispatch", "top_k=6 exact gather", "forward"): {
        "rows": "torch.bfloat16",
        "slots": "torch.int32",
        "weights": "torch.float32",
    },
    ("route_plan", "dispatch_backward_cuda", "top_k=6 control", "backward"): {
        "out": "torch.float32"
    },
    ("route_plan", "slot_sum_cuda", "top_k=6 control", "forward"): {"out": "torch.bfloat16"},
    (
        "shared_expert",
        "fused_shared_expert_fc1_swiglu",
        "BF16 P5 + FC2 + independent sigmoid gate",
        "composed backward",
    ): {
        "dW_fc1": "torch.bfloat16",
        "dW_fc2": "torch.bfloat16",
        "dW_gate": "torch.bfloat16",
        "dX": "torch.bfloat16",
        "dX_gate": "torch.bfloat16",
        "dX_mlp": "torch.bfloat16",
    },
    (
        "shared_expert",
        "fused_shared_expert_fc1_swiglu",
        "BF16 P5 + FC2 + independent sigmoid gate",
        "forward",
    ): {"out": "torch.bfloat16"},
    ("stable_topk", "StableTopkCudaOp", "MoE router", "forward"): {"out": "torch.int32"},
    ("stable_topk", "StableTopkCudaOp", "QSA blocks", "forward"): {"out": "torch.int32"},
}


def _required_evidence_fields(case: Case) -> list[str]:
    """Per-profile and per-shape required auxiliary evidence fields on executable cases."""
    if not case.get("execution_ok"):
        return []
    family = case["family"]
    op = case["operator"]
    profile = case["profile"]
    direction = case["direction"]
    shape = case["shape"]
    req: list[str] = []
    if family == "gemm" and op.startswith("rlkernel.det_gemm."):
        if direction in {"forward", "dX"}:
            req.append("isolated_row")
        if direction == "dX" and shape.get("M") == 1:
            req.append("singleton_batches")
    elif family == "rmsnorm":
        if profile == "BF16 pre-folded 1+w":
            req.append("fp32_1_plus_w")
        if (
            profile == "4-stream HC/PLE grouped FP32 1+w"
            and direction == "forward"
            and shape.get("T") == 16
        ):
            req.append("grouped_semantics_controls")
        if op.startswith("rl_engine.ops.") or direction in {"forward", "dX"}:
            if shape.get("T", 0) > 1:
                req.append("isolated_row")
            elif direction == "dX" and shape.get("T") == 1:
                req.append("singleton_batches")
    elif family == "logprob":
        if op == "cuda-vocab-parallel-logp-ws2" and direction == "forward":
            req.append("single_device_tp_simulation")
        if direction in {"forward", "dlogits", "dX"} and shape.get("T", 0) > 1:
            req.append("isolated_row")
        if (
            op != "cuda-vocab-parallel-logp-ws2"
            and direction in {"dlogits", "dX"}
            and shape.get("T") == 1
        ):
            req.append("singleton_batches")
    elif family in {"embedding", "lm_head", "activation", "shared_expert"}:
        if (
            direction in {"forward", "dX", "backward", "composed backward"}
            and shape.get("T", 0) > 1
        ):
            req.append("isolated_row")
        if (
            not op.startswith("rl_engine.ops.")
            and direction in {"dX", "backward", "composed backward"}
            and shape.get("T") == 1
        ):
            req.append("singleton_batches")
        if family == "shared_expert" and direction == "forward":
            req.extend(("unfused_p5_byte_equal", "unfused_p5_diff"))
        if family == "embedding" and op.startswith("rl_engine.ops.") and direction == "dW":
            req.append("duplicate_id_permutation")
    elif family == "route_plan":
        if op in {"slot_sum_cuda", "combine_cuda", "dispatch_backward_cuda"}:
            req.append("isolated_row")
    elif family == "stable_topk":
        req.append("isolated_row")
        if profile == "QSA blocks":
            req.append("qsa_producer")
        elif profile == "MoE router":
            req.append("moe_tie_ids")
    return req


def _required_singleton_fixtures(case: Case) -> set[str]:
    if "singleton_batches" not in _required_evidence_fields(case):
        return set()
    if (
        case["family"] == "logprob"
        and case["operator"] in {"FusedLinearLogpSM90Op", "sm90_deterministic_linear_logp"}
        and case["direction"] == "dX"
        and case["shape"].get("T") == 1
    ):
        return {"seeded", "target_id=0, dLP=1"}
    return {"seeded"}


def _required_token_outputs(case: Case) -> set[str]:
    if case["family"] == "shared_expert" and case["direction"] == "composed backward":
        return {"dX", "dX_mlp", "dX_gate"}
    if case["family"] == "rmsnorm" and case["operator"].startswith("rl_engine.ops."):
        if case["direction"] == "backward":
            return {"dX"}
    expected_dtypes = EXPECTED_OUTPUT_DTYPES.get(
        (case["family"], case["operator"], case["profile"], case["direction"])
    )
    if expected_dtypes is not None:
        return set(expected_dtypes)
    return set((case.get("batch_invariance") or {}).keys())


_BASE_GATES = {
    "execution_ok",
    "accuracy_vs_fp64",
    "batch_invariance",
    "repeatability",
    "model_semantics_match",
}


class _InvalidEvidence(AssertionError):
    """An inconsistent or incomplete measurement, distinct from an observed gap."""

    def __init__(self, message: str, reason: str = "invalid_case_evidence"):
        super().__init__(message)
        self.reason = reason


def _require(ok: bool, field: str, reason: str = "invalid_case_evidence") -> None:
    # Release decisions must be identical with and without python -O.
    if not ok:
        raise _InvalidEvidence(field, reason)


def _number(x: Any) -> bool:
    return type(x) in (float, int) and math.isfinite(x) and x >= 0


def _tolerance(case: Case) -> float:
    family, op, direction = case["family"], case["operator"], case["direction"]
    if family in {"embedding", "stable_topk"} or op in {"build_plan_cuda", "dispatch"}:
        return 0.0
    if family == "shared_expert":
        return 0.025 if direction == "forward" else 0.03
    if op == "cuda-vocab-parallel-logp-ws2":
        return 1e-6 if direction == "forward" else 0.002
    if op in {"DeterministicLogpCUDAOp", "dispatch_backward_cuda"}:
        return 1e-6
    if op in {"BatchInvariantLogpSM90Op", "slot_sum_cuda", "combine_cuda"}:
        return 0.002
    return 0.012


def _check_accuracy(case: Case, dtypes: dict[str, str]) -> bool:
    measurements = case["accuracy_vs_fp64"]
    _require(bool(measurements) and measurements.keys() == dtypes.keys(), "accuracy outputs")
    limit = _tolerance(case)
    passed = True
    for name, dtype in dtypes.items():
        metric = measurements[name]
        _require(metric["output_dtype"] == metric["expected_output_dtype"] == dtype, name)
        exact = case["family"] == "stable_topk" or case["operator"] in {
            "build_plan_cuda",
            "dispatch",
        }
        _require(
            metric["reference_dtype"] == (dtype if exact else "torch.float64"), "reference dtype"
        )
        _require(isinstance(metric["reference"], str) and bool(metric["reference"]), "reference")
        _require(
            _number(metric["relative_l2_limit"]) and metric["relative_l2_limit"] == limit, "limit"
        )
        error = metric["relative_l2"]
        _require(_number(error) and _number(metric["max_abs"]), "non-finite or negative error")
        within = error <= limit
        if limit == 0:
            # Numerical equality alone cannot distinguish the two signed zeros.
            _require(type(metric["exact_match"]) is bool, "exact_match")
            within = within and metric["max_abs"] == 0 and metric["exact_match"]
        _require(metric["within_tolerance"] is within, "stale tolerance flag")
        passed &= within
    return passed


def _equal(diff: Case, dtype: str) -> bool:
    n, changed = diff["elements"], diff["differing"]
    _require(
        type(n) is int and n > 0 and type(changed) is int and 0 <= changed <= n, "difference count"
    )
    _require(
        diff["expected_dtype"] == dtype and isinstance(diff["actual_dtype"], str),
        "comparison dtype",
    )
    same = changed == 0 and diff["actual_dtype"] == dtype
    _require(diff["byte_equal"] is same, "inconsistent byte comparison")
    _require(_number(diff["max_abs"]) and (not same or diff["max_abs"] == 0), "max_abs")
    _require(diff["fraction"] == changed / n, "difference fraction")
    return same


def _check_rows(case: Case, required: list[str], dtypes: dict[str, str]) -> bool:
    outputs = _required_token_outputs(case)
    results = case["batch_invariance"]
    _require(
        results.keys() == dtypes.keys() and all(type(x) is bool for x in results.values()),
        "batch outputs",
    )
    passed = all(results.values())

    def compare(probe: Case) -> bool:
        _require(
            isinstance(probe, dict) and probe.keys() == outputs,
            "row outputs",
            "missing_required_evidence",
        )
        matches = {k: _equal(probe[k], dtypes[k]) for k in outputs}
        _require(all(matches[k] or not results[k] for k in outputs), "stale batch invariance")
        return all(matches.values())

    if "isolated_row" in required or case.get("isolated_row") is not None:
        row = case["isolated_row"]
        matched = compare(row["outputs"])
        _require(row["byte_equal"] is matched, "isolated row")
        passed &= matched
    if "singleton_batches" in required:
        batches = case["singleton_batches"]
        _require(
            batches.keys() == _required_singleton_fixtures(case),
            "fixtures",
            "missing_required_evidence",
        )
        for measures in batches.values():
            _require(
                isinstance(measures, dict) and measures.keys() == {"16", "32", "128"},
                "singleton batch sizes",
                "missing_required_evidence",
            )
            for values in measures.values():
                passed &= compare(values)
    return passed


def _check_duplicate_gradients(case: Case) -> bool:
    """Cross-check the direct embedding fixture, including the original Hopper reports."""
    same = case["permutation_invariance"]
    metric = case["accuracy_vs_fp64"]["dW"]
    matched = same and metric["within_tolerance"]
    _require(case["model_semantics_match"] is matched, "duplicate ID semantics")
    target = math.fsum(DUPLICATE_UPSTREAM)
    details = case["gap_details"] or {}
    gaps = [details, *details.get("additional_gaps", [])]
    mismatch = [g for g in gaps if g.get("property") == "permutation_invariance"]
    _require(len(mismatch) == int(not same), "duplicate ID gap count")

    if "duplicate_id_permutation" in case:
        probe = case["duplicate_id_permutation"]
        _require(probe["upstream"] == list(DUPLICATE_UPSTREAM), "duplicate contributions")
        observed = probe["observed"]
    else:
        # Earlier reports only kept the pair in the gap. They cannot substantiate a pass.
        _require(bool(mismatch), "missing duplicate ID measurements")
        observed = mismatch[0]["observed"]
        _require(
            isinstance(observed, list) and len(observed) == 2 and observed[1] == target,
            "duplicate ID reordered control",
        )
    _require(
        isinstance(observed, list)
        and len(observed) == 2
        and all(type(v) in (int, float) and math.isfinite(v) for v in observed)
        and abs(observed[0] - target) <= metric["max_abs"],
        "duplicate ID measurements",
    )
    if same:
        _require(float(observed[0]).hex() == float(observed[1]).hex(), "duplicate ID order")
    else:
        _require(
            mismatch[0]["expected"] == target and mismatch[0]["observed"] == observed,
            "duplicate ID gap details",
        )
    return matched


def _check_controls(case: Case, required: list[str]) -> bool:
    passed = True
    if case["family"] == "embedding" and case["profile"] == "three duplicate token IDs":
        passed &= _check_duplicate_gradients(case)
    if "single_device_tp_simulation" in required:
        shards = case["single_device_tp_simulation"]
        _require(shards.keys() == {"2", "4", "8"}, "TP sizes")
        for result in shards.values():
            for key in ("lp", "lse"):
                equal = _equal(result[f"{key}_diff"], "torch.float32")
                _require(result[f"{key}_equal"] is equal, "TP comparison")
                passed &= equal
    if "unfused_p5_byte_equal" in required:
        equal = _equal(case["unfused_p5_diff"], "torch.bfloat16")
        _require(case["unfused_p5_byte_equal"] is equal, "P5 comparison")
        passed &= equal
    if "fp32_1_plus_w" in required:
        folded = case["fp32_1_plus_w"]
        equal = _equal(folded, "torch.bfloat16")
        _require(case["model_semantics_match"] is equal, "folded weight comparison")
        passed &= equal
        if case["direction"] == "dW":
            gradient = folded["effective_weight_gradient"]
            _equal(gradient, "torch.float32")
            _require(gradient["equal_after_bf16_cast"] is True, "effective gradient cast")
    if "grouped_semantics_controls" in required:
        controls = case["grouped_semantics_controls"]
        for name in (
            "per_stream_vs_model_ref",
            "shared_stream0_weight_error",
            "flat_8192_norm_error",
        ):
            diff = controls[name]
            _require(diff["elements"] == case["shape"]["T"] * case["shape"]["D"], "group size")
            _require(diff["actual_dtype"] == "torch.bfloat16", "grouped control dtype")
            _require(_equal(diff, "torch.bfloat16") == (name == "per_stream_vs_model_ref"), name)
    if "duplicate_id_permutation" in required:
        control = case["duplicate_id_permutation"]
        _require(
            control["logical_positions"] == [0, 1, 2]
            and control["reordered_positions"] == [0, 2, 1],
            "logical keys",
        )
        _require(
            control["upstream"] == list(DUPLICATE_UPSTREAM)
            and control["observed"] == [math.fsum(DUPLICATE_UPSTREAM)] * 2,
            "duplicate ID control",
        )
    if "moe_tie_ids" in required:
        k = case["shape"]["top_k"]
        width = case["shape"]["cols"]
        ids = case["moe_tie_ids"]
        _require(k == 8 and width == 256, "MoE routing geometry")
        _require(isinstance(ids, list) and all(type(i) is int for i in ids), "MoE expert IDs")
        _require(ids == list(range(width - 1, width - k - 1, -1)), "stable top-k order")
        _require(case["model_semantics_match"] is (ids == list(range(k))), "MoE tie order")
    if "qsa_producer" in required:
        producer = case["qsa_producer"]
        width = case["shape"]["cols"]
        k = case["shape"]["top_k"]
        _require(k == 512 and width > 0, "QSA selection geometry")
        ids = producer["ordered_ids"]
        _require(isinstance(ids, list) and all(type(i) is int for i in ids), "QSA block IDs")
        expected = list(range(width - 1, max(-1, width - k - 1), -1)) + [-1] * max(0, k - width)
        equal = ids == expected and producer["matches_stable_topk"] is True
        _require(type(producer["matches_stable_topk"]) is bool, "QSA selector agreement")
        _require(case["model_semantics_match"] is equal, "QSA tie order")
        passed &= equal
    return passed


def _check_properties(case: Case) -> bool:
    """Determine the mandatory checks from the operator, never from its report flags."""
    gates = _BASE_GATES.copy()
    info: set[str] = set()
    family, op, direction = case["family"], case["operator"], case["direction"]
    if (
        family == "stable_topk"
        or op in {"slot_sum_cuda", "combine_cuda", "dispatch_backward_cuda"}
        or case["profile"] == "three duplicate token IDs"
        or (op.startswith("rl_engine.ops.") and direction in {"dW", "backward"})
    ):
        gates.add("permutation_invariance")
    elif direction in {"dW", "composed backward"}:
        info.add("permutation_invariance")
    if op == "cuda-vocab-parallel-logp-ws2" and direction == "forward":
        gates.add("single_device_tp_simulation")
    if family == "shared_expert" and direction == "forward":
        gates.add("unfused_p5_byte_equal")
    if case["profile"] == "QSA blocks":
        gates.add("qsa_producer")
    for field, required in (("gating_properties", gates), ("informational_properties", info)):
        values = case[field]
        _require(
            isinstance(values, list) and len(values) == len(required) and set(values) == required,
            field,
        )
    permutation = case["permutation_invariance"]
    if direction == "composed backward":
        _require(
            permutation.keys() == {"dW_fc1", "dW_fc2", "dW_gate"}
            and all(type(x) is bool for x in permutation.values()),
            "weight permutation",
        )
    elif "permutation_invariance" in gates | info:
        _require(type(permutation) is bool, "permutation_invariance")
    else:
        _require(permutation is None, "unexpected permutation claim")
    return "permutation_invariance" not in gates or permutation is True


def _check_rejection(case: Case) -> CaseKey:
    """Only the out-of-range token probe qualifies by rejecting its input."""
    family, op, profile, direction, _ = case_key(case)
    shape = dict(case["shape"])
    control_op, control_direction = op, "forward"
    status, exc = "fail_closed_unsupported", "ValueError"
    gates = {"execution_ok", "fail_closed_rejection", "passing_control"}
    if family == "embedding" and profile == "invalid token ID":
        status, exc = "passed", "RuntimeError"
        gates = {"expected_rejection", "passing_control"}
        control_profile = "BF16 lookup"
        token = shape.pop("id")
        msg = f"embedding_sm90 token ids must be in [0, {shape['V'] - 1}], got [{token}, {token}]"
    elif family == "logprob" and profile == "ignore_index":
        control_profile = "selected labels"
        label = shape.pop("label")
        msg = (
            f"target_ids out of range: expected [0, {shape['V'] - 1}], got [{label}, {label}]. "
            "Mask or filter padding / ignore-index values (e.g. -100) before this op."
        )
    elif family == "route_plan" and profile == "Qwen4":
        control_profile, msg = "control", "ids must be [T, 6]"
        shape["top_k"] = 6
    elif family == "attention" and profile in {"ViT", "MTP"}:
        control_profile = "causal GQA control"
        msg = f"head dim D must be 128, got {shape['D']}"
        shape.update(D=128, Hkv=2, causal=True)
    elif profile == "logical-key CUDA session" and (family, direction) in {
        ("lm_head", "backward"),
        ("gemm", "forward"),
    }:
        status, exc = "missing_binding", "AttributeError"
        gates = {"binding_present", "passing_control"}
        msg = "module 'rl_engine._C' has no attribute 'det_gemm_rowwise_fwd_fp32'"
        if family == "lm_head":
            control_op, control_profile, control_direction = "SM90LMHeadOp", "untied BF16", "dX"
        else:
            control_op, control_profile = "DetGemmOp", "BF16 linear passing control"
    else:
        raise _InvalidEvidence("unexpected rejection")
    _require(
        case["status"] == status and case["model_semantics_match"] is (status == "passed"),
        "rejection status",
    )
    _require(
        isinstance(case["gating_properties"], list)
        and set(case["gating_properties"]) == gates
        and len(case["gating_properties"]) == len(gates),
        "rejection properties",
    )
    _require(case["informational_properties"] == [], "unexpected rejection metadata")
    for key in (
        "actual_kernel_launch",
        "latency",
        "accuracy_vs_fp64",
        "repeatability",
        "batch_invariance",
        "permutation_invariance",
        "gap_details",
    ):
        _require(case[key] is None, key)
    rejection = case["rejection"]
    _require(
        rejection["exception_type"] == exc and rejection["message"] == msg,
        "exception",
    )
    _require(
        rejection["passing_control"] == shape
        and rejection.get("control_operator", op) == control_op
        and rejection.get("control_direction", "forward") == control_direction,
        "rejection control",
    )
    return (family, control_op, control_profile, control_direction, tuple(sorted(shape.items())))


def _check_case(case: Case) -> CaseKey | None:
    _require(case["status"] in STATUSES and type(case["execution_ok"]) is bool, "status")
    _require(case["reported_backend_id"] == case["operator"], "backend")
    pending = case["pending_properties"]
    _require(
        isinstance(pending, dict)
        and all(isinstance(k, str) and isinstance(v, str) and v for k, v in pending.items())
        and set(pending).isdisjoint(case["gating_properties"])
        and set(pending).isdisjoint(case["informational_properties"]),
        "unresolved properties",
    )
    if not case["execution_ok"]:
        return _check_rejection(case)
    _require(
        case["status"] in {"passed", "qualified_with_gap"} and "rejection" not in case,
        "execution status",
    )
    dtypes = EXPECTED_OUTPUT_DTYPES.get(case_key(case)[:4])
    if dtypes is None:
        raise _InvalidEvidence("no executable output contract")
    launches = case["actual_kernel_launch"]
    _require(
        isinstance(launches, list)
        and bool(launches)
        and all(isinstance(s, str) and bool(s.strip()) for s in launches),
        "CUDA launches",
    )
    if case["operator"] == "rlkernel.det_gemm.cublaslt_nosplitk.v1":
        _require(
            not any("splitk" in name.lower() for name in launches), "unexpected split-K launch"
        )
    latency = case["latency"]
    for field in ("strict_ms", "native_ms", "ratio"):
        _require(_number(latency[field]) and latency[field] > 0, field)
    _require(
        math.isclose(latency["ratio"], latency["strict_ms"] / latency["native_ms"]), "latency ratio"
    )
    _require(type(case["repeatability"]) is bool, "repeatability")
    _require(
        type(case["model_semantics_match"]) is bool,
        "model semantics",
        "unconfirmed_model_semantics",
    )
    required = _required_evidence_fields(case)
    for key in required:
        _require(case.get(key) is not None, key, "missing_required_evidence")
    passed = _check_properties(case)
    passed &= _check_accuracy(case, dtypes)
    passed &= _check_rows(case, required, dtypes)
    passed &= _check_controls(case, required)
    passed &= case["repeatability"] and case["model_semantics_match"]
    gap = case["gap_details"]
    if passed:
        _require(case["status"] == "passed" and gap is None, "inconsistent pass")
    else:
        _require(
            case["status"] == "qualified_with_gap", "failed gating property", "inconsistent_status"
        )
        _require(
            isinstance(gap, dict)
            and {"property", "expected", "observed", "reproducer"} <= gap.keys()
            and bool(gap["property"])
            and bool(gap["reproducer"]),
            "gap description",
        )
    return None


def validate_case(case: Case) -> None:
    """Validate a single measurement. Cross-case control references are resolved by the gate."""
    try:
        _check_case(case)
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError) as exc:
        raise _InvalidEvidence(f"malformed case evidence: {exc}") from exc


def evaluate_release_gate(cases: list[Case], expected: set[CaseKey]) -> dict[str, Any]:
    """Formal release gate: checks required case completeness, duplicates, and gating evidence."""
    entry_map: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    shape_buckets: dict[tuple[str, str, str, str], dict[str, list[str]]] = {}

    def ensure_entry(key: tuple[str, str, str, str]) -> dict[str, Any]:
        return entry_map.setdefault(
            key,
            {
                "family": key[0],
                "operator": key[1],
                "profile": key[2],
                "direction": key[3],
                "status_counts": {},
                "pending_properties": {},
                "releasable": True,
                "blocking_reasons": [],
            },
        )

    def block(key: tuple[str, str, str, str], shape: dict[str, Any], reasons: list[str]) -> None:
        entry = ensure_entry(key)
        if reasons:
            entry["releasable"] = False
            for reason in reasons:
                if reason not in entry["blocking_reasons"]:
                    entry["blocking_reasons"].append(reason)
        if key[0] == "gemm" and "K" in shape and "N" in shape:
            proj = f"{shape['K']}->{shape['N']}"
            proj_reasons = shape_buckets.setdefault(key, {}).setdefault(proj, [])
            for reason in reasons:
                if reason not in proj_reasons:
                    proj_reasons.append(reason)

    seen_counts: dict[CaseKey, int] = {}
    verified: set[CaseKey] = set()
    controls: list[tuple[int, CaseKey, CaseKey]] = []
    invalid_cases: list[dict[str, Any]] = []
    for index, case in enumerate(cases):
        try:
            ckey = case_key(case)
            if not all(isinstance(s, str) for s in ckey[:4]) or not all(
                isinstance(k, str)
                and type(v) is (bool if k == "causal" else float if k == "eps" else int)
                for k, v in ckey[4]
            ):
                raise ValueError("invalid identity")
        except (AttributeError, KeyError, TypeError, ValueError):
            invalid_cases.append({"index": index, "reason": "invalid case identity"})
            continue
        seen_counts[ckey] = seen_counts.get(ckey, 0) + 1
        ekey = ckey[:4]
        entry = ensure_entry(ekey)
        status = case.get("status")
        if status not in STATUSES:
            status = "unknown"
        entry["status_counts"][status] = entry["status_counts"].get(status, 0) + 1
        reasons = [] if status == "passed" else [status]
        pending = case.get("pending_properties")
        if isinstance(pending, dict) and pending:
            entry["pending_properties"].update(pending)
            reasons.append("pending_model_semantics")
        try:
            control = _check_case(case)
        except (
            _InvalidEvidence,
            AttributeError,
            KeyError,
            TypeError,
            ValueError,
            OverflowError,
        ) as exc:
            invalid_cases.append({"index": index, "reason": str(exc)})
            reasons.append("invalid_case_evidence")
            if isinstance(exc, _InvalidEvidence):
                reasons.append(exc.reason)
            if status == "passed":
                reasons.append("inconsistent_status")
        else:
            if control is not None:
                controls.append((index, ckey, control))
            elif not reasons and ckey in expected:
                verified.add(ckey)
        block(ekey, case["shape"], reasons)

    # Resolve references after all rows have been checked, independently of report order.
    for index, rejected, control in controls:
        if control not in verified or seen_counts[control] != 1:
            invalid_cases.append({"index": index, "reason": "missing passing control"})
            block(rejected[:4], dict(rejected[4]), ["missing_passing_control"])

    seen_keys = set(seen_counts)
    missing_keys = sorted(expected - seen_keys)
    duplicate_keys = sorted(k for k, count in seen_counts.items() if count > 1)
    unexpected_keys = sorted(seen_keys - expected)

    for ckey in missing_keys:
        block(ckey[:4], dict(ckey[4]), ["missing_required_case"])
    for ckey in duplicate_keys:
        block(ckey[:4], dict(ckey[4]), ["duplicate_case"])
    for ckey in unexpected_keys:
        block(ckey[:4], dict(ckey[4]), ["unexpected_case"])

    entries = []
    for key, entry in entry_map.items():
        if key in shape_buckets:
            projs = shape_buckets[key]
            entry["releasable_shapes"] = sorted(p for p, reasons in projs.items() if not reasons)
            entry["blocked_shapes"] = {
                p: sorted(reasons) for p, reasons in sorted(projs.items()) if reasons
            }
        entries.append(entry)

    missing_binding_entries = [e for e in entries if "missing_binding" in e["blocking_reasons"]]
    pending_semantics_entries = [
        e for e in entries if "pending_model_semantics" in e["blocking_reasons"]
    ]
    blocked_entries = [e for e in entries if not e["releasable"]]
    collection_complete = (
        bool(cases)
        and bool(expected)
        and not missing_keys
        and not duplicate_keys
        and not unexpected_keys
        and not invalid_cases
    )
    return {
        "collection_complete": collection_complete,
        "all_entries_releasable": collection_complete and len(blocked_entries) == 0,
        "expected_case_count": len(expected),
        "observed_case_count": len(cases),
        "missing_case_count": len(missing_keys),
        "duplicate_case_count": len(duplicate_keys),
        "unexpected_case_count": len(unexpected_keys),
        "invalid_case_count": len(invalid_cases),
        "invalid_cases": invalid_cases,
        "missing_binding_blocks_release": len(missing_binding_entries) > 0,
        "missing_binding_entries": [
            {
                "family": e["family"],
                "operator": e["operator"],
                "profile": e["profile"],
                "direction": e["direction"],
            }
            for e in missing_binding_entries
        ],
        "pending_semantics_entries": [
            {
                "family": e["family"],
                "operator": e["operator"],
                "profile": e["profile"],
                "direction": e["direction"],
                "pending_properties": e["pending_properties"],
            }
            for e in pending_semantics_entries
        ],
        "blocked_entry_count": len(blocked_entries),
        "releasable_entry_count": len(entries) - len(blocked_entries),
        "total_entry_count": len(entries),
        "entries": entries,
    }
