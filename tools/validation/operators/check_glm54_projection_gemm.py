#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""GLM-5.4 projection GEMM qualification harness (RFC #1388 work item 13).

The only required GPU qualification command for work item 13.  It qualifies the
six GLM-5.4 projections (Q-A, Q-B, KV-A, KV-B, O, LM) at the pinned dimensions
on a 1x H20 96GB / SM90 host, covering forward outputs and input gradients,
row-wise raw-bit invariance, tiling / split policy, the LM real/padded vocab
special cases, fail-closed negative controls, and a structured JSON evidence
record.  CUDA is first; ROCm is reported as pending.

Inputs and gold selection live in
``rl_engine.validation.operators.glm54_projection``.  The harness is split into
a pure plan builder and a runtime adapter so the CPU test suite can exercise
matrix generation, JSON schema, failure propagation, comparator negative
controls, M ladders, split combinations, and ``--quick`` marking with a fake
runtime and no GPU.

Example:
    RL_KERNEL_DET_GEMM_BACKEND=sm90 python \
      tools/validation/operators/check_glm54_projection_gemm.py \
      --device cuda --candidate both \
      --output reports/experiments/glm54-projection-gemm/h20_qualification.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import pathlib
import platform
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl_engine.contracts.numerical import (  # noqa: E402
    BackendProvenance,
    ContractResolveError,
    load_contract,
    resolve_tolerance,
    validate_backend_provenance,
)
from rl_engine.validation.common.batch_invariance import (  # noqa: E402
    DISTINCT_ROWS,
    RowwiseCase,
    bits_equal,
    differing_after_chunk_reorder_pad,
    differing_after_restride,
    differing_between_runs,
    differing_in_batch,
    differing_with_special_values,
)
from rl_engine.validation.operators import glm54_projection as glm  # noqa: E402

SCHEMA_VERSION = "glm54-projection-gemm-qualification-v1"
GOLD_CHUNK_ROWS = 64
REASON_NON_TREE_SPLIT = (
    "non-tree path: no BF16 tree partial-sum composability; covered by A4 row "
    "invariance, T4 output-column split and differing_between_runs"
)


# --------------------------------------------------------------------------- #
# Runtime adapter
# --------------------------------------------------------------------------- #


def _no_runtime() -> torch.Tensor:
    raise RuntimeError("runtime operation is unavailable for this candidate")


@dataclass
class Glm54Runtime:
    """Narrow runtime surface consumed by the qualification harness."""

    name: str
    backend_profile: str
    det_gemm_backend_id: str | None
    kernel_id: str
    forward: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
    input_gradient: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
    det_gemm_path: Callable[[str, int, int], dict[str, Any]]
    lm_head_forward: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None
    lm_head_forward_fp32: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None
    lm_head_forward_fp32_prepared: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = (
        None
    )
    lm_head_input_gradient: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None
    lm_head_path: Callable[[str, int, int], dict[str, Any]] | None = None
    triton_variant: Callable[..., torch.Tensor] | None = None
    triton_fused_eligible: Callable[..., bool] | None = None
    triton_explicit_row_chunks: Callable[..., torch.Tensor] | None = None
    triton_leaf_checks: Callable[..., list[dict[str, Any]]] | None = None
    notes: tuple[str, ...] = ()


def _require_callable(runtime: Glm54Runtime, attribute: str) -> Callable[..., Any]:
    value = getattr(runtime, attribute)
    if value is None:
        raise RuntimeError(f"runtime {runtime.name!r} does not provide {attribute}")
    return value


def _make_cuda_runtime(backend_record: Mapping[str, Any], contract: Mapping[str, Any]):
    from rl_engine.backends.cuda.embedding.lm_head import SM90LMHeadOp
    from rl_engine.backends.cuda.gemm.det_gemm import (
        det_gemm_linear,
        det_gemm_linear_input_gradient,
    )
    from rl_engine.backends.extension import _C

    backend_id = str(backend_record["det_gemm_backend_id"])
    lm_head_op = SM90LMHeadOp()
    provenance = BackendProvenance(
        backend_profile="cuda_bf16",
        requested_backend="cuda",
        actual_backend="cuda",
        execution_dtype="bfloat16",
        accumulation_dtype="float32",
        output_dtype="bfloat16",
        reference_dtype="float32",
        candidate_tf32_enabled=False,
        reference_tf32_enabled=False,
    )
    validate_backend_provenance(contract, provenance)

    def det_gemm_path(operation: str, k_red: int, n_out: int) -> dict[str, Any]:
        path = glm.cuda_det_gemm_path_id(
            k_red,
            n_out,
            operation=operation,
            backend_id=backend_id,
        )
        if path == glm.PATH_C_NAIVE_TREE:
            kernel_id = "rl_engine._C.det_gemm_fwd:naive_scalar_element_midpoint_tree"
        elif path == glm.PATH_C_CUBLASLT:
            kernel_id = "torch.mm:cublaslt_nosplitk"
        else:
            kernel_id = backend_id
        return {
            "path_id": path,
            "det_gemm_backend_id": backend_id,
            "kernel_id": kernel_id,
            "actual_backend": "cuda",
            "requested_backend_env": backend_record.get("requested_backend_env"),
        }

    def lm_head_path(entry_point: str, vocab: int, hidden: int) -> dict[str, Any]:
        path = glm.lm_head_op_path_id(
            "cuda",
            entry_point,
            vocab=vocab,
            hidden=hidden,
            cuda_backend_id=backend_id,
        )
        if entry_point == "lm_head":
            kernel_id = "rl_engine._C.lm_head_sm90_forward"
        elif path == glm.PATH_C_NAIVE_TREE:
            kernel_id = "rl_engine._C.det_gemm_fwd:naive_scalar_element_midpoint_tree"
        else:
            kernel_id = "rl_engine._C.det_gemm_fwd"
        return {
            "path_id": path,
            "det_gemm_backend_id": backend_id,
            "kernel_id": kernel_id,
            "actual_backend": "cuda",
        }

    def lm_head_input_gradient(dy: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        grad_2d = dy.reshape(-1, weight.size(0)).contiguous()
        weight_c = weight.contiguous()
        if grad_2d.dtype != torch.bfloat16:
            grad_2d = grad_2d.to(torch.bfloat16)
        if weight_c.dtype != torch.bfloat16:
            weight_c = weight_c.to(torch.bfloat16)
        return _C.det_gemm_fwd(grad_2d, weight_c)

    runtime = Glm54Runtime(
        name="cuda",
        backend_profile="cuda_bf16",
        det_gemm_backend_id=backend_id,
        kernel_id=backend_id,
        forward=lambda x, weight: det_gemm_linear(x, weight),
        input_gradient=lambda dy, weight: det_gemm_linear_input_gradient(dy, weight),
        det_gemm_path=det_gemm_path,
        lm_head_forward=lambda hidden, weight: lm_head_op.forward(hidden, weight),
        lm_head_input_gradient=lm_head_input_gradient,
        lm_head_path=lm_head_path,
        notes=(
            f"resolved det_gemm backend id: {backend_id}",
            "SM90LMHeadOp.backward calls _C.det_gemm_fwd directly",
        ),
    )
    return runtime, provenance


def _make_triton_runtime(contract: Mapping[str, Any]):
    import triton

    from rl_engine.backends.shared.triton.embedding.lm_head import TritonLMHeadOp
    from rl_engine.backends.shared.triton.gemm import det_gemm as triton_det_gemm
    from rl_engine.backends.shared.triton.gemm.det_gemm_fused import fused_tree_gemm_eligible

    if not getattr(triton_det_gemm, "_TRITON_AVAILABLE", False):
        raise RuntimeError("Triton is unavailable")
    triton_fp32_kernel_id = "rl_engine.backends.shared.triton.gemm.det_gemm._triton_gemm_fp32"
    lm_head_op = TritonLMHeadOp()
    provenance = BackendProvenance(
        backend_profile="triton_cuda_bf16",
        requested_backend="triton",
        actual_backend="triton",
        execution_dtype="bfloat16",
        accumulation_dtype="float32",
        output_dtype="bfloat16",
        reference_dtype="float32",
        candidate_tf32_enabled=False,
        reference_tf32_enabled=False,
    )
    validate_backend_provenance(contract, provenance)

    def det_gemm_path(operation: str, k_red: int, n_out: int) -> dict[str, Any]:
        if operation not in ("forward", "dx"):
            raise ValueError(f"unsupported operation {operation!r}")
        del k_red, n_out
        return {
            "path_id": glm.PATH_T_TREE,
            "det_gemm_backend_id": None,
            "kernel_id": glm.TRITON_TREE_KERNEL_ID,
            "actual_backend": "triton",
        }

    def lm_head_path(entry_point: str, vocab: int, hidden: int) -> dict[str, Any]:
        path = glm.lm_head_op_path_id(
            "triton",
            entry_point,
            vocab=vocab,
            hidden=hidden,
        )
        if entry_point == "lm_head":
            kernel_id = glm.TRITON_TREE_KERNEL_ID
        else:
            kernel_id = triton_fp32_kernel_id
        return {
            "path_id": path,
            "det_gemm_backend_id": None,
            "kernel_id": kernel_id,
            "actual_backend": "triton",
        }

    def forward(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return triton_det_gemm._triton_tree_gemm(x, weight.t().contiguous())

    def input_gradient(dy: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return triton_det_gemm._triton_tree_gemm(dy, weight)

    def lm_head_input_gradient(dy: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        grad_2d = dy.reshape(-1, weight.size(0)).contiguous()
        weight_c = weight.contiguous()
        if grad_2d.dtype != torch.bfloat16:
            grad_2d = grad_2d.to(torch.bfloat16)
        if weight_c.dtype != torch.bfloat16:
            weight_c = weight_c.to(torch.bfloat16)
        return triton_det_gemm._triton_gemm(
            grad_2d,
            weight_c,
            output_dtype=torch.float32,
        ).to(torch.bfloat16)

    def _variant_operands(
        entry_point: str,
        operation: str,
        rows: torch.Tensor,
        weight: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if entry_point == "det_gemm" and operation == "forward":
            return rows, weight.t().contiguous()
        if entry_point == "det_gemm" and operation == "dx":
            return rows, weight
        if entry_point == "lm_head" and operation == "forward":
            flat = rows.reshape(-1, rows.size(-1)).contiguous()
            return flat, weight.t().contiguous()
        raise ValueError(f"unsupported triton variant {entry_point}/{operation}")

    def triton_variant(
        entry_point: str,
        operation: str,
        rows: torch.Tensor,
        weight: torch.Tensor,
        *,
        fused: bool | None,
        fused_dot: bool | None,
    ) -> torch.Tensor:
        a, b = _variant_operands(entry_point, operation, rows, weight)
        result = triton_det_gemm._triton_tree_gemm(a, b, fused=fused, fused_dot=fused_dot)
        if entry_point == "lm_head" and operation == "forward":
            return result.reshape(*rows.shape[:-1], weight.size(0))
        return result

    def triton_fused_eligible(
        entry_point: str,
        operation: str,
        rows: torch.Tensor,
        weight: torch.Tensor,
        *,
        use_dot: bool | None,
    ) -> bool:
        a, b = _variant_operands(entry_point, operation, rows, weight)
        return bool(fused_tree_gemm_eligible(a, b, use_dot=use_dot))

    def triton_explicit_row_chunks(
        rows: torch.Tensor,
        weight: torch.Tensor,
        rows_per_chunk: int,
    ) -> torch.Tensor:
        if rows.dim() != 2:
            raise ValueError("T3 chunking expects a 2D forward input")
        b = weight.t().contiguous()
        chunks = [
            triton_det_gemm._triton_tree_gemm(
                rows[start : start + rows_per_chunk].contiguous(),
                b,
            )
            for start in range(0, rows.size(0), rows_per_chunk)
        ]
        return torch.cat(chunks, dim=0)

    def triton_leaf_checks(
        k_size: int,
        configs: Sequence[Sequence[Any]],
        shapes: Sequence[Sequence[int]],
        seed: int = 123,
    ) -> list[dict[str, Any]]:
        return _run_triton_leaf_checks(
            triton_det_gemm,
            triton,
            k_size=k_size,
            configs=configs,
            shapes=shapes,
            seed=seed,
        )

    runtime = Glm54Runtime(
        name="triton",
        backend_profile="triton_cuda_bf16",
        det_gemm_backend_id=None,
        kernel_id=glm.TRITON_TREE_KERNEL_ID,
        forward=forward,
        input_gradient=input_gradient,
        det_gemm_path=det_gemm_path,
        lm_head_forward=lambda hidden, weight: lm_head_op.forward(hidden, weight),
        lm_head_forward_fp32=lambda hidden, weight: lm_head_op.forward_fp32(hidden, weight),
        lm_head_forward_fp32_prepared=lambda hidden, weight_t: lm_head_op.forward_fp32_prepared(
            hidden, weight_t
        ),
        lm_head_input_gradient=lm_head_input_gradient,
        lm_head_path=lm_head_path,
        triton_variant=triton_variant,
        triton_fused_eligible=triton_fused_eligible,
        triton_explicit_row_chunks=triton_explicit_row_chunks,
        triton_leaf_checks=triton_leaf_checks,
        notes=("T-LMHEAD-FP32 / T-LMHEAD-BWD-FP32 use the FP32 GEMM, not BF16 tree",),
    )
    return runtime, provenance


def _triton_leaf_shape_results(
    triton_det_gemm: Any,
    triton: Any,
    *,
    k_size: int,
    m_size: int,
    n_size: int,
    configs: Sequence[Sequence[Any]],
    device: torch.device,
    seed: int = 123,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    default_config = triton_det_gemm._DEFAULT_TREE_LEAF_CONFIG
    block = 256
    leaf_k = 32
    generator = torch.Generator(device=device)
    generator.manual_seed(seed + k_size + m_size * 131 + n_size)
    a = torch.randn((m_size, k_size), generator=generator, device=device, dtype=torch.float32)
    a = a.to(torch.bfloat16)
    b = torch.randn((k_size, n_size), generator=generator, device=device, dtype=torch.float32)
    b = b.to(torch.bfloat16)
    plan = triton_det_gemm._device_tree_plan(k_size, device)

    def leaf_workspace(config: Any) -> torch.Tensor:
        workspace = torch.zeros(
            (plan.host.node_count, m_size, n_size),
            dtype=torch.bfloat16,
            device=device,
        )
        tiles_m = triton.cdiv(m_size, config.block_m)
        tiles_n = triton.cdiv(n_size, config.block_n)
        grid = (
            (tiles_n, tiles_m, len(plan.host.leaf_nodes))
            if config.n_fastest
            else (len(plan.host.leaf_nodes), tiles_m, tiles_n)
        )
        triton_det_gemm._det_gemm_tree_leaf_kernel[grid](
            a,
            b,
            workspace,
            plan.leaf_starts,
            plan.leaf_lengths,
            plan.leaf_nodes,
            M=m_size,
            N=n_size,
            K=k_size,
            stride_am=a.stride(0),
            stride_ak=a.stride(1),
            stride_bk=b.stride(0),
            stride_bn=b.stride(1),
            BLOCK_M=config.block_m,
            BLOCK_N=config.block_n,
            BLOCK_K=leaf_k,
            N_FASTEST=config.n_fastest,
            num_warps=config.num_warps,
        )
        return workspace

    def reduce_workspace(workspace: torch.Tensor) -> torch.Tensor:
        for operations, (lower, upper, output) in zip(
            plan.host.reduction_levels,
            plan.reduction_levels,
            strict=True,
        ):
            grid = (len(operations), triton.cdiv(m_size * n_size, block))
            triton_det_gemm._det_gemm_tree_reduce_kernel[grid](
                workspace,
                lower,
                upper,
                output,
                M=m_size,
                N=n_size,
                BLOCK=block,
            )
        out = torch.empty((m_size, n_size), dtype=torch.bfloat16, device=device)
        triton_det_gemm._copy_tree_root_kernel[(triton.cdiv(out.numel(), block),)](
            workspace,
            out,
            plan.host.root,
            out.numel(),
            BLOCK=block,
        )
        return out

    default_ws = leaf_workspace(default_config)
    default_leaves = default_ws.index_select(0, plan.leaf_nodes.to(torch.int64))
    default_out = reduce_workspace(default_ws.clone())
    legacy_out = triton_det_gemm._triton_tree_gemm(a, b, fused=False)
    legacy_equal = bits_equal(default_out, legacy_out)
    for config_tuple in configs:
        config = triton_det_gemm._TreeLeafConfig(*config_tuple)
        workspace = leaf_workspace(config)
        leaves = workspace.index_select(0, plan.leaf_nodes.to(torch.int64))
        workspace_stats = glm.compare_raw_bits(leaves, default_leaves)
        output = reduce_workspace(workspace)
        output_stats = glm.compare_raw_bits(output, default_out)
        results.append(
            {
                "k": k_size,
                "m": m_size,
                "n": n_size,
                "config": list(config_tuple),
                "default_config": list(dataclasses.astuple(default_config)),
                "workspace_equal": bool(workspace_stats["equal"]),
                "workspace_mismatch_count": workspace_stats["mismatch_count"],
                "workspace_max_abs_diff": workspace_stats["max_abs_diff"],
                "output_equal": bool(output_stats["equal"]),
                "output_mismatch_count": output_stats["mismatch_count"],
                "output_max_abs_diff": output_stats["max_abs_diff"],
                "legacy_equal": legacy_equal,
            }
        )
    return results


def _run_triton_leaf_checks(
    triton_det_gemm: Any,
    triton: Any,
    *,
    k_size: int,
    configs: Sequence[Sequence[Any]],
    shapes: Sequence[Sequence[int]],
    seed: int = 123,
) -> list[dict[str, Any]]:
    """T2: compare leaf workspaces and full tree outputs across leaf configs."""

    device = torch.device("cuda")
    results: list[dict[str, Any]] = []
    for m_size, n_size in shapes:
        results.extend(
            _triton_leaf_shape_results(
                triton_det_gemm,
                triton,
                k_size=k_size,
                m_size=int(m_size),
                n_size=int(n_size),
                configs=configs,
                device=device,
                seed=seed,
            )
        )
    return results


# --------------------------------------------------------------------------- #
# Qualification plan (pure)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class AccuracyCase:
    candidate: str
    projection: str
    entry_point: str
    operation: str
    m: int
    seed: int
    padded_vocab: bool = False


@dataclass(frozen=True)
class InvarianceCase:
    candidate: str
    projection: str
    entry_point: str
    operation: str
    check: str
    m: int
    seed: int
    params: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TilingCase:
    kind: str
    candidate: str
    projection: str | None
    operation: str | None
    entry_point: str | None
    m: int
    params: Mapping[str, Any] = field(default_factory=dict)
    applicable: bool = True
    reason: str = ""
    seed: int = 123


@dataclass(frozen=True)
class QualificationPlan:
    seed: int
    quick: bool
    accuracy: tuple[AccuracyCase, ...]
    invariance: tuple[InvarianceCase, ...]
    tiling: tuple[TilingCase, ...]


def _quick_accuracy_m(values: Sequence[int], quick: bool) -> tuple[int, ...]:
    if not quick:
        return tuple(values)
    if 1 in values and 8 in values:
        return (1, 8)
    return tuple(values[:2])


def _quick_decode_m(quick: bool, fallback: Sequence[int]) -> tuple[int, ...]:
    if not quick:
        return tuple(fallback)
    return (1, 2, 8) if 8 in fallback else tuple(fallback[:2])


def build_accuracy_cases(
    projections: Sequence[glm.Glm54Projection] = glm.GLM54_PROJECTIONS,
    *,
    seed: int = 123,
    quick: bool = False,
) -> tuple[AccuracyCase, ...]:
    cases: list[AccuracyCase] = []
    p1_p5 = projections[:5]
    p1_p5_m = _quick_accuracy_m(glm.ACCURACY_M_P1_P5, quick)
    for candidate in ("cuda", "triton"):
        for projection in p1_p5:
            for operation in ("forward", "dx"):
                for m in p1_p5_m:
                    cases.append(
                        AccuracyCase(candidate, projection.name, "det_gemm", operation, m, seed)
                    )
                    if not quick and m in glm.BOUNDARY_M:
                        cases.append(
                            AccuracyCase(
                                candidate,
                                projection.name,
                                "det_gemm",
                                operation,
                                m,
                                glm.BOUNDARY_SECOND_SEED,
                            )
                        )

    cuda_fwd_m = _quick_accuracy_m(glm.ACCURACY_M_P6_CUDA_FWD, quick)
    cuda_dx_m = _quick_accuracy_m(glm.ACCURACY_M_P6_CUDA_DX, quick)
    for padded in (False, True):
        for m in cuda_fwd_m:
            cases.append(AccuracyCase("cuda", "lm_head", "det_gemm", "forward", m, seed, padded))
        for m in cuda_dx_m:
            cases.append(AccuracyCase("cuda", "lm_head", "det_gemm", "dx", m, seed, padded))

    triton_p6_m = _quick_accuracy_m(glm.ACCURACY_M_P6_TRITON, quick)
    for operation in ("forward", "dx"):
        for padded in (False, True):
            for m in triton_p6_m:
                cases.append(
                    AccuracyCase("triton", "lm_head", "det_gemm", operation, m, seed, padded)
                )

    sm90_lm_m = _quick_accuracy_m(glm.ACCURACY_M_LMHEAD_SM90, quick)
    for entry, operation in (("lm_head", "forward"), ("lm_head_dx", "dx")):
        for padded in (False, True):
            for m in sm90_lm_m:
                cases.append(AccuracyCase("cuda", "lm_head", entry, operation, m, seed, padded))

    triton_bf16_m = _quick_accuracy_m(glm.ACCURACY_M_TRITON_LMHEAD_BF16, quick)
    for padded in (False, True):
        for m in triton_bf16_m:
            cases.append(AccuracyCase("triton", "lm_head", "lm_head", "forward", m, seed, padded))

    triton_fp32_m = _quick_accuracy_m(glm.ACCURACY_M_TRITON_LMHEAD_FP32, quick)
    for entry in ("lm_head_fp32", "lm_head_fp32_prepared"):
        for padded in (False, True):
            for m in triton_fp32_m:
                cases.append(AccuracyCase("triton", "lm_head", entry, "forward", m, seed, padded))

    triton_dx_m = _quick_accuracy_m(glm.ACCURACY_M_TRITON_LMHEAD_DX, quick)
    for padded in (False, True):
        for m in triton_dx_m:
            cases.append(AccuracyCase("triton", "lm_head", "lm_head_dx", "dx", m, seed, padded))
    return tuple(cases)


def _add_invariance(
    cases: list[InvarianceCase],
    candidate: str,
    projection: str,
    entry_point: str,
    operation: str,
    check: str,
    m_values: Sequence[int],
    seed: int,
    params: Mapping[str, Any] | None = None,
) -> None:
    for m in m_values:
        cases.append(
            InvarianceCase(
                candidate,
                projection,
                entry_point,
                operation,
                check,
                m,
                seed,
                dict(params or {}),
            )
        )


def _add_rowwise_checks(
    cases: list[InvarianceCase],
    *,
    candidate: str,
    projection: str,
    entry_point: str,
    operation: str,
    row_m: Sequence[int],
    chunk_m: Sequence[int],
    restride_m: Sequence[int],
    seed: int,
) -> None:
    _add_invariance(
        cases, candidate, projection, entry_point, operation, "row_in_batch", row_m, seed
    )
    _add_invariance(
        cases, candidate, projection, entry_point, operation, "chunk_reorder_pad", chunk_m, seed
    )
    _add_invariance(
        cases, candidate, projection, entry_point, operation, "restride", restride_m, seed
    )
    _add_invariance(
        cases, candidate, projection, entry_point, operation, "between_runs", restride_m, seed
    )


def build_invariance_cases(
    projections: Sequence[glm.Glm54Projection] = glm.GLM54_PROJECTIONS,
    *,
    seed: int = 123,
    quick: bool = False,
) -> tuple[InvarianceCase, ...]:
    cases: list[InvarianceCase] = []
    p1_p5 = projections[:5]
    quick_chunk = (8,)
    quick_restride = (8,)

    for candidate in ("cuda", "triton"):
        for projection in p1_p5:
            for operation in ("forward", "dx"):
                _add_rowwise_checks(
                    cases,
                    candidate=candidate,
                    projection=projection.name,
                    entry_point="det_gemm",
                    operation=operation,
                    row_m=_quick_decode_m(quick, glm.ROW_INVARIANCE_M_P1_P5),
                    chunk_m=quick_chunk if quick else glm.CHUNK_REORDER_M_P1_P5,
                    restride_m=quick_restride if quick else glm.RESTRIDE_REPEAT_M,
                    seed=seed,
                )

    cuda_p6_fwd_row_m = _quick_decode_m(quick, glm.ROW_INVARIANCE_M_P6_CUDA_FWD)
    cuda_p6_dx_row_m = _quick_decode_m(quick, glm.ROW_INVARIANCE_M_P6_CUDA_DX)
    _add_rowwise_checks(
        cases,
        candidate="cuda",
        projection="lm_head",
        entry_point="det_gemm",
        operation="forward",
        row_m=cuda_p6_fwd_row_m,
        chunk_m=quick_chunk if quick else glm.CHUNK_REORDER_M_P6_CUDA_FWD,
        restride_m=quick_restride if quick else glm.RESTRIDE_REPEAT_M,
        seed=seed,
    )
    _add_rowwise_checks(
        cases,
        candidate="cuda",
        projection="lm_head",
        entry_point="det_gemm",
        operation="dx",
        row_m=cuda_p6_dx_row_m,
        chunk_m=quick_chunk if quick else glm.CHUNK_REORDER_M_P6_CUDA_DX,
        restride_m=quick_restride if quick else glm.RESTRIDE_REPEAT_M,
        seed=seed,
    )

    triton_row_m = _quick_decode_m(quick, glm.ROW_INVARIANCE_M_TRITON)
    for operation in ("forward", "dx"):
        _add_rowwise_checks(
            cases,
            candidate="triton",
            projection="lm_head",
            entry_point="det_gemm",
            operation=operation,
            row_m=triton_row_m,
            chunk_m=quick_chunk if quick else glm.CHUNK_REORDER_M_TRITON,
            restride_m=quick_restride if quick else glm.RESTRIDE_REPEAT_M,
            seed=seed,
        )

    sm90_lm_row_m = _quick_decode_m(quick, glm.ROW_INVARIANCE_M_LM_SM90)
    for entry, operation in (("lm_head", "forward"), ("lm_head_dx", "dx")):
        _add_rowwise_checks(
            cases,
            candidate="cuda",
            projection="lm_head",
            entry_point=entry,
            operation=operation,
            row_m=sm90_lm_row_m,
            chunk_m=quick_chunk if quick else glm.CHUNK_REORDER_M_LM_HEAD,
            restride_m=quick_restride if quick else glm.RESTRIDE_REPEAT_M,
            seed=seed,
        )

    for entry, operation in (
        ("lm_head", "forward"),
        ("lm_head_fp32", "forward"),
        ("lm_head_fp32_prepared", "forward"),
        ("lm_head_dx", "dx"),
    ):
        _add_rowwise_checks(
            cases,
            candidate="triton",
            projection="lm_head",
            entry_point=entry,
            operation=operation,
            row_m=triton_row_m,
            chunk_m=quick_chunk if quick else glm.CHUNK_REORDER_M_TRITON,
            restride_m=quick_restride if quick else glm.RESTRIDE_REPEAT_M,
            seed=seed,
        )

    for candidate in ("cuda", "triton"):
        for operation in ("forward", "dx"):
            cases.append(
                InvarianceCase(
                    candidate,
                    "special_synthetic",
                    "det_gemm",
                    operation,
                    "special_values",
                    glm.SPECIAL_VALUES_M,
                    seed,
                    {"k": glm.SPECIAL_VALUES_K, "n": glm.SPECIAL_VALUES_N},
                )
            )

    lm_m = (1,) if quick else glm.T4_M_LM_HEAD
    forward_entries = (
        ("cuda", "det_gemm"),
        ("cuda", "lm_head"),
        ("triton", "det_gemm"),
        ("triton", "lm_head"),
        ("triton", "lm_head_fp32"),
        ("triton", "lm_head_fp32_prepared"),
    )
    for candidate, entry in forward_entries:
        for m in lm_m:
            _add_invariance(
                cases,
                candidate,
                "lm_head",
                entry,
                "forward",
                "lm_real_vs_padded",
                (m,),
                seed,
            )
            _add_invariance(
                cases,
                candidate,
                "lm_head",
                entry,
                "forward",
                "lm_padding_perturbation",
                (m,),
                seed,
            )
    for padded in (False, True):
        for m in lm_m:
            _add_invariance(
                cases,
                "triton",
                "lm_head",
                "lm_head_fp32_prepared",
                "forward",
                "lm_prepared_matches",
                (m,),
                seed,
                {"padded_vocab": padded},
            )

    if not quick:
        for projection in p1_p5:
            for operation in ("forward", "dx"):
                cases.append(
                    InvarianceCase(
                        "cuda",
                        projection.name,
                        "det_gemm",
                        operation,
                        "row_in_batch",
                        63,
                        seed,
                        {"stage": "T6", "note": "non-128-multiple M"},
                    )
                )
        cases.append(
            InvarianceCase(
                "cuda",
                "lm_head",
                "det_gemm",
                "forward",
                "row_in_batch",
                63,
                seed,
                {"stage": "T6", "note": "non-128-multiple M on SM90"},
            )
        )
    return tuple(cases)


def _t5_reason_for_forward(projection: glm.Glm54Projection, tp: int) -> str:
    leaves = projection.k // 32
    return (
        f"C-SM90-TREE K-split tp={tp}: K={projection.k} has {leaves} 32-wide leaves; "
        f"partial K={projection.k // tp} does not stay on the SM90 leaf-space path "
        "(path switch to C-NAIVE-TREE), excluded"
    )


def _t5_reason_for_dx(projection: glm.Glm54Projection, tp: int) -> str:
    leaves = projection.n // 32
    return (
        f"C-SM90-TREE dX N-split tp={tp}: reduction N={projection.n} has {leaves} "
        f"32-wide leaves not divisible by {tp}; partial path switch excluded"
    )


def _t5_reason_for_naive(vocab: int, tp: int) -> str:
    partial_k = vocab // tp
    return (
        f"C-NAIVE-TREE LM dX tp={tp}: partial reduction K={partial_k} <= 32768, "
        "K%32=0 and output N=6144%64=0 -> switches to C-SM90-TREE leaf-space; "
        "TP8 excluded (no public naive override)"
    )


def build_tiling_cases(
    projections: Sequence[glm.Glm54Projection] = glm.GLM54_PROJECTIONS,
    *,
    quick: bool = False,
) -> tuple[TilingCase, ...]:
    cases: list[TilingCase] = []
    p1_p5 = projections[:5]
    lm_head = projections[5]
    quick_m = (1,)
    t1_p1_p5_m = quick_m if quick else glm.T1_M_P1_P5
    t1_p6_m = quick_m if quick else glm.T1_M_P6_LM
    t4_m_p1_p5 = quick_m if quick else glm.T4_M_P1_P5
    t4_m_lm = quick_m if quick else glm.T4_M_LM_HEAD
    t5_m_p1_p5 = quick_m if quick else glm.T5_M_FORWARD_P1_P5
    t5_m_p6 = quick_m if quick else glm.T5_M_FORWARD_P6
    t5_m_dx_other = quick_m if quick else glm.T5_M_DX_OTHER
    t5_m_dx_naive = quick_m if quick else glm.T5_M_DX_LM_NAIVE
    t5_tps = (2,) if quick else glm.T5_TP_SIZES

    # T1 - Triton legacy vs fused leaf-group schedule (T-TREE only).
    for projection in p1_p5:
        for operation in ("forward", "dx"):
            for m in t1_p1_p5_m:
                cases.append(
                    TilingCase(
                        "T1",
                        "triton",
                        projection.name,
                        operation,
                        "det_gemm",
                        m,
                        {"variants": ("fused_auto", "fused_scalar"), "negative": "fused_dot"},
                    )
                )
    for operation in ("forward", "dx"):
        for m in t1_p6_m:
            cases.append(
                TilingCase(
                    "T1",
                    "triton",
                    "lm_head",
                    operation,
                    "det_gemm",
                    m,
                    {"variants": ("fused_auto", "fused_scalar"), "negative": "fused_dot"},
                )
            )
    for m in t1_p6_m:
        cases.append(
            TilingCase(
                "T1",
                "triton",
                "lm_head",
                "forward",
                "lm_head",
                m,
                {
                    "variants": ("fused_auto", "fused_scalar"),
                    "negative": "fused_dot",
                    "entry_note": "TritonLMHeadOp.forward BF16 uses _triton_tree_gemm",
                },
            )
        )

    # T2 - Triton leaf tile configuration matrix.
    t2_ks = (512, 576, 6144) if quick else glm.T2_LEAF_K_SET
    t2_shapes = (glm.T2_REGULAR_M_N,) if quick else (glm.T2_REGULAR_M_N, glm.T2_RAGGED_M_N)
    for k_size in t2_ks:
        cases.append(
            TilingCase(
                "T2",
                "triton",
                None,
                "forward",
                "det_gemm",
                glm.T2_REGULAR_M_N[0],
                {
                    "k": k_size,
                    "leaf_configs": glm.T2_LEAF_CONFIGS,
                    "shapes": t2_shapes,
                },
            )
        )

    # T3 - workspace-driven row chunking.
    if not quick:
        cases.append(
            TilingCase(
                "T3",
                "triton",
                "lm_head",
                "forward",
                "det_gemm",
                glm.T3_LM_M,
                {
                    "rows_per_chunk": glm.triton_rows_per_chunk(6144, 154880),
                    "workspace_triggered": True,
                },
            )
        )
    cases.append(
        TilingCase(
            "T3",
            "triton",
            "o_proj",
            "forward",
            "det_gemm",
            glm.T3_O_M,
            {
                "rows_per_chunk": glm.triton_rows_per_chunk(16384, 6144),
                "workspace_triggered": True,
            },
        )
    )

    # T4 - output-column splits (forward N and LM dX hidden columns).
    for candidate in ("cuda", "triton"):
        for projection in p1_p5:
            for m in t4_m_p1_p5:
                cases.append(
                    TilingCase(
                        "T4",
                        candidate,
                        projection.name,
                        "forward",
                        "det_gemm",
                        m,
                        {
                            "split_kind": "forward_output_columns",
                            "parts": glm.T4_FORWARD_N_SPLIT_PARTS,
                            "padded_vocab": False,
                        },
                    )
                )
        p6_m = t4_m_p1_p5 if candidate == "cuda" else t4_m_lm
        for padded in (False, True):
            for m in p6_m:
                cases.append(
                    TilingCase(
                        "T4",
                        candidate,
                        "lm_head",
                        "forward",
                        "det_gemm",
                        m,
                        {
                            "split_kind": "forward_output_columns",
                            "parts": glm.T4_FORWARD_N_SPLIT_PARTS,
                            "padded_vocab": padded,
                        },
                    )
                )

    for padded in (False, True):
        for m in t4_m_lm:
            cases.append(
                TilingCase(
                    "T4",
                    "cuda",
                    "lm_head",
                    "forward",
                    "lm_head",
                    m,
                    {
                        "split_kind": "forward_output_columns",
                        "parts": glm.T4_FORWARD_N_SPLIT_PARTS,
                        "padded_vocab": padded,
                    },
                )
            )
        for entry in ("lm_head", "lm_head_fp32", "lm_head_fp32_prepared"):
            for m in t4_m_lm:
                cases.append(
                    TilingCase(
                        "T4",
                        "triton",
                        "lm_head",
                        "forward",
                        entry,
                        m,
                        {
                            "split_kind": "forward_output_columns",
                            "parts": glm.T4_FORWARD_N_SPLIT_PARTS,
                            "padded_vocab": padded,
                        },
                    )
                )

    for m in t4_m_lm:
        cases.append(
            TilingCase(
                "T4",
                "cuda",
                "lm_head",
                "dx",
                "det_gemm",
                m,
                {
                    "split_kind": "dx_hidden_columns",
                    "parts": glm.T4_DX_HIDDEN_SPLIT_PARTS,
                    "padded_vocab": False,
                },
            )
        )
        cases.append(
            TilingCase(
                "T4",
                "triton",
                "lm_head",
                "dx",
                "lm_head_dx",
                m,
                {
                    "split_kind": "dx_hidden_columns",
                    "parts": glm.T4_DX_HIDDEN_SPLIT_PARTS,
                    "padded_vocab": False,
                },
            )
        )

    # T5 - K / reduction split policy on tree paths.
    for projection in projections:
        m_values = t5_m_p1_p5 if projection.name != "lm_head" else t5_m_p6
        for tp in t5_tps:
            applicable = glm.sm90_forward_split_applicable(projection.k, projection.n, tp)
            if applicable:
                for m in m_values:
                    cases.append(
                        TilingCase(
                            "T5",
                            "cuda",
                            projection.name,
                            "forward",
                            "det_gemm",
                            m,
                            {"tp": tp, "split_kind": "forward_k"},
                        )
                    )
            else:
                cases.append(
                    TilingCase(
                        "T5",
                        "cuda",
                        projection.name,
                        "forward",
                        "det_gemm",
                        0,
                        {"tp": tp, "split_kind": "forward_k"},
                        applicable=False,
                        reason=_t5_reason_for_forward(projection, tp),
                    )
                )

    for projection in p1_p5:
        for tp in t5_tps:
            applicable = glm.sm90_dx_split_applicable(projection.n, projection.k, tp)
            if applicable:
                for m in t5_m_dx_other:
                    cases.append(
                        TilingCase(
                            "T5",
                            "cuda",
                            projection.name,
                            "dx",
                            "det_gemm",
                            m,
                            {"tp": tp, "split_kind": "dx_n"},
                        )
                    )
            else:
                cases.append(
                    TilingCase(
                        "T5",
                        "cuda",
                        projection.name,
                        "dx",
                        "det_gemm",
                        0,
                        {"tp": tp, "split_kind": "dx_n"},
                        applicable=False,
                        reason=_t5_reason_for_dx(projection, tp),
                    )
                )

    for padded in (False, True):
        vocab = glm.GLM54_PADDED_VOCAB if padded else lm_head.n
        for tp in t5_tps:
            applicable = glm.naive_dx_split_applicable(vocab, lm_head.k, tp)
            if applicable:
                for m in t5_m_dx_naive:
                    cases.append(
                        TilingCase(
                            "T5",
                            "cuda",
                            "lm_head",
                            "dx",
                            "det_gemm",
                            m,
                            {
                                "tp": tp,
                                "split_kind": "dx_n",
                                "padded_vocab": padded,
                                "vocab": vocab,
                            },
                        )
                    )
            else:
                cases.append(
                    TilingCase(
                        "T5",
                        "cuda",
                        "lm_head",
                        "dx",
                        "det_gemm",
                        0,
                        {
                            "tp": tp,
                            "split_kind": "dx_n",
                            "padded_vocab": padded,
                            "vocab": vocab,
                        },
                        applicable=False,
                        reason=_t5_reason_for_naive(vocab, tp),
                    )
                )

    for projection in projections:
        m_values = t5_m_p1_p5 if projection.name != "lm_head" else t5_m_p6
        for tp in t5_tps:
            if glm.triton_tree_split_applicable(projection.k, tp):
                for m in m_values:
                    cases.append(
                        TilingCase(
                            "T5",
                            "triton",
                            projection.name,
                            "forward",
                            "det_gemm",
                            m,
                            {"tp": tp, "split_kind": "forward_k"},
                        )
                    )
            else:
                cases.append(
                    TilingCase(
                        "T5",
                        "triton",
                        projection.name,
                        "forward",
                        "det_gemm",
                        0,
                        {"tp": tp, "split_kind": "forward_k"},
                        applicable=False,
                        reason=f"element tree K={projection.k} not divisible by tp={tp}",
                    )
                )

    for tp in t5_tps:
        if glm.triton_tree_split_applicable(lm_head.k, tp):
            for m in t5_m_p6:
                cases.append(
                    TilingCase(
                        "T5",
                        "triton",
                        "lm_head",
                        "forward",
                        "lm_head",
                        m,
                        {"tp": tp, "split_kind": "forward_k", "entry_note": "TritonLMHeadOp"},
                    )
                )
        else:
            cases.append(
                TilingCase(
                    "T5",
                    "triton",
                    "lm_head",
                    "forward",
                    "lm_head",
                    0,
                    {"tp": tp, "split_kind": "forward_k"},
                    applicable=False,
                    reason=f"element tree K={lm_head.k} not divisible by tp={tp}",
                )
            )

    for projection in projections:
        for tp in t5_tps:
            if glm.triton_tree_split_applicable(projection.n, tp):
                for m in t5_m_dx_other:
                    cases.append(
                        TilingCase(
                            "T5",
                            "triton",
                            projection.name,
                            "dx",
                            "det_gemm",
                            m,
                            {"tp": tp, "split_kind": "dx_n"},
                        )
                    )
            else:
                cases.append(
                    TilingCase(
                        "T5",
                        "triton",
                        projection.name,
                        "dx",
                        "det_gemm",
                        0,
                        {"tp": tp, "split_kind": "dx_n"},
                        applicable=False,
                        reason=f"element tree N={projection.n} not divisible by tp={tp}",
                    )
                )

    # T5 merge-order negative controls (preconstructed partials).
    cases.append(
        TilingCase(
            "T5_negative",
            "cuda",
            "q_a",
            "forward",
            "det_gemm",
            1,
            {"path_id": glm.PATH_C_SM90_TREE, "shape": [1, 2048]},
        )
    )
    cases.append(
        TilingCase(
            "T5_negative",
            "cuda",
            "lm_head",
            "dx",
            "det_gemm",
            1,
            {"path_id": glm.PATH_C_NAIVE_TREE, "shape": [1, 6144]},
        )
    )
    cases.append(
        TilingCase(
            "T5_negative",
            "triton",
            "q_a",
            "forward",
            "det_gemm",
            1,
            {"path_id": glm.PATH_T_TREE, "shape": [1, 2048]},
        )
    )

    # T6 - unaligned contiguous weight views on the CUDA SM90 path.
    t6_projections = p1_p5[:1] if quick else projections
    for projection in t6_projections:
        cases.append(
            TilingCase(
                "T6",
                "cuda",
                projection.name,
                "forward",
                "det_gemm",
                1,
                {"check": "unaligned_weight_view"},
            )
        )
    return tuple(cases)


def build_qualification_plan(
    projections: Sequence[glm.Glm54Projection] = glm.GLM54_PROJECTIONS,
    *,
    seed: int = 123,
    quick: bool = False,
) -> QualificationPlan:
    return QualificationPlan(
        seed=seed,
        quick=quick,
        accuracy=build_accuracy_cases(projections, seed=seed, quick=quick),
        invariance=build_invariance_cases(projections, seed=seed, quick=quick),
        tiling=tuple(
            dataclasses.replace(case, seed=seed)
            for case in build_tiling_cases(projections, quick=quick)
        ),
    )


# --------------------------------------------------------------------------- #
# Preflight / environment
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class DeviceProbe:
    requested_device: str
    is_rocm: bool
    available: bool
    capability: tuple[int, int] | None
    name: str | None
    count: int


def collect_device_probe(device_arg: str) -> DeviceProbe:
    is_rocm = getattr(torch.version, "hip", None) is not None
    if device_arg != "cuda":
        return DeviceProbe(device_arg, is_rocm, False, None, None, 0)
    available = bool(torch.cuda.is_available())
    if not available:
        return DeviceProbe(device_arg, is_rocm, False, None, None, int(torch.cuda.device_count()))
    try:
        capability = tuple(int(v) for v in torch.cuda.get_device_capability(0))
        name = str(torch.cuda.get_device_name(0))
        count = int(torch.cuda.device_count())
    except Exception:
        capability = None
        name = None
        count = 0
    return DeviceProbe(device_arg, is_rocm, True, capability, name, count)


def collect_extension_info() -> dict[str, Any]:
    try:
        from rl_engine.backends.extension import _C, _EXT_AVAILABLE
    except Exception as exc:  # pragma: no cover - defensive
        return {
            "extension_available": False,
            "symbols": [],
            "det_gemm_sm90_compiled": False,
            "error": f"{type(exc).__name__}: {exc}",
        }
    module_path = None
    try:
        import rl_engine

        module_path = str(getattr(rl_engine, "__file__", "")) or None
    except Exception:
        module_path = None
    symbols = []
    if _EXT_AVAILABLE and _C is not None:
        for name in (
            "det_gemm_fwd",
            "det_gemm_fwd_rhs_transposed",
            "det_gemm_db_transposed",
            "det_gemm_sm90_compiled",
            "lm_head_sm90_forward",
            "lm_head_sm90_forward_fp32",
        ):
            if hasattr(_C, name):
                symbols.append(name)
    sm90_compiled = False
    if _EXT_AVAILABLE and _C is not None:
        marker = getattr(_C, "det_gemm_sm90_compiled", None)
        if callable(marker):
            try:
                sm90_compiled = bool(marker())
            except Exception:
                sm90_compiled = False
    return {
        "extension_available": bool(_EXT_AVAILABLE and _C is not None),
        "symbols": symbols,
        "det_gemm_sm90_compiled": sm90_compiled,
        "module_path": module_path,
        "error": None,
    }


def collect_triton_info() -> dict[str, Any]:
    try:
        import triton

        from rl_engine.backends.shared.triton.gemm import det_gemm as triton_det_gemm

        available = bool(getattr(triton_det_gemm, "_TRITON_AVAILABLE", False))
        version = getattr(triton, "__version__", None)
        return {"available": available, "version": version, "error": None}
    except Exception as exc:
        return {"available": False, "version": None, "error": f"{type(exc).__name__}: {exc}"}


def validate_preflight(
    *,
    args: argparse.Namespace,
    environ: Mapping[str, str],
    device_probe: DeviceProbe,
    backend_record: Mapping[str, Any],
    extension_info: Mapping[str, Any],
    triton_info: Mapping[str, Any],
    contract: Mapping[str, Any],
) -> dict[str, Any]:
    failures: list[str] = []
    pending: list[dict[str, Any]] = []
    tolerance_resolutions: dict[str, Any] = {}
    if args.candidate not in ("cuda", "triton", "both"):
        failures.append(f"--candidate must be 'cuda', 'triton' or 'both', got {args.candidate!r}")
        selected: list[str] = []
    else:
        selected = ["cuda", "triton"] if args.candidate == "both" else [args.candidate]
    if not selected:
        failures.append("no candidate profile selected; refusing to report empty success")

    if args.device != "cuda":
        failures.append(
            f"--device {args.device!r} is not supported; this harness requires CUDA "
            "(no CPU fallback)"
        )
    if device_probe.is_rocm:
        failures.append("ROCm PyTorch build detected; CUDA-first harness requires a CUDA build")
    if args.device == "cuda" and not device_probe.available:
        failures.append("CUDA is unavailable; refusing CPU fallback")
    if device_probe.available:
        if device_probe.capability is None or device_probe.capability[0] != 9:
            failures.append(
                f"requires Hopper SM90 (compute capability major 9), got {device_probe.capability}"
            )

    profiles = []
    if "cuda" in selected:
        profiles.append("cuda_bf16")
    if "triton" in selected:
        profiles.append("triton_cuda_bf16")
    for profile in profiles:
        for judgment, op_class, dtype in (
            ("forward_accuracy", "reduction", "bfloat16"),
            ("forward_accuracy", "reduction", "float32"),
            ("gradient_accuracy", "reduction", "bfloat16"),
            ("forward_invariance", "reduction", "bfloat16"),
            ("gradient_invariance", "reduction", "bfloat16"),
        ):
            key = f"{profile}:{judgment}:{op_class}:{dtype}"
            try:
                spec = resolve_tolerance(
                    contract,
                    judgment=judgment,
                    op_class=op_class,
                    dtype=dtype,
                    backend_profile=profile,
                )
                tolerance_resolutions[key] = spec.to_dict()
                if judgment in ("forward_invariance", "gradient_invariance"):
                    if spec.mode != "bitwise" or spec.atol != 0.0 or spec.rtol != 0.0:
                        failures.append(f"contract invariance cell {key} is not bitwise (0, 0)")
            except ContractResolveError as exc:
                failures.append(f"contract resolution failed for {key}: {exc}")

    for failure in glm.validate_projection_dimensions():
        failures.append(f"dimension table: {failure}")

    if backend_record.get("error"):
        failures.append(f"det_gemm backend selection failed: {backend_record['error']}")
    backend_id = backend_record.get("det_gemm_backend_id")
    cublaslt_mode = backend_id == glm.CUBLASLT_BACKEND_ID
    if "cuda" in selected:
        if backend_id == glm.CUBLASLT_BACKEND_ID:
            if not glm.cublaslt_startup_contract_ready(environ):
                failures.append(
                    "cublaslt_nosplitk requires CUBLAS_WORKSPACE_CONFIG=:16:8 and "
                    "CUBLASLT_WORKSPACE_SIZE=1 from process start"
                )
            if args.candidate != "cuda":
                failures.append(
                    "cublaslt_nosplitk qualification must run with --candidate cuda in its "
                    "own subprocess (do not mix with the SM90/triton main evidence)"
                )
            required_symbols = {
                "det_gemm_fwd",
                "det_gemm_fwd_rhs_transposed",
                "det_gemm_db_transposed",
                "lm_head_sm90_forward",
            }
            missing = sorted(required_symbols.difference(extension_info.get("symbols", ())))
            if not extension_info.get("extension_available") or missing:
                detail = (
                    "compiled extension unavailable"
                    if not extension_info.get("extension_available")
                    else f"missing symbols {missing}"
                )
                failures.append(
                    f"CUDA LM head/T7 qualification requires the extension; {detail}; "
                    "refusing fallback"
                )
        elif backend_id == glm.SM90_BACKEND_ID:
            required_symbols = {
                "det_gemm_fwd",
                "det_gemm_fwd_rhs_transposed",
                "det_gemm_db_transposed",
                "det_gemm_sm90_compiled",
                "lm_head_sm90_forward",
            }
            missing = sorted(required_symbols.difference(extension_info.get("symbols", ())))
            if not extension_info.get("extension_available"):
                failures.append(
                    "strict RL-Kernel SM90 GEMM requested but the compiled extension is "
                    "unavailable; refusing naive or cuBLAS fallback"
                )
            elif missing:
                failures.append(
                    f"extension missing required SM90 symbols {missing}; refusing fallback"
                )
            elif not extension_info.get("det_gemm_sm90_compiled"):
                failures.append(
                    "extension was built without KERNEL_ALIGN_DET_GEMM_SM90=1 "
                    "(det_gemm_sm90_compiled() is false); refusing naive fallback"
                )
        else:
            failures.append(f"unexpected det_gemm backend id {backend_id!r}")

    if "triton" in selected and not triton_info.get("available"):
        failures.append(
            "Triton profile requested but Triton is unavailable; refusing silent fallback"
        )

    pending.append(
        {
            "item": "ROCm gfx942/gfx950",
            "status": "not_run",
            "reason": "CUDA-first scope; ROCm qualification is a separate stage/PR",
        }
    )
    if not cublaslt_mode:
        pending.append(
            {
                "item": "C-CUBLASLT optional T7",
                "status": "not_run",
                "reason": (
                    "optional second strict backend; run in a subprocess with "
                    "CUBLAS_WORKSPACE_CONFIG=:16:8 CUBLASLT_WORKSPACE_SIZE=1 "
                    "RL_KERNEL_DET_GEMM_BACKEND=cublaslt_nosplitk --candidate cuda"
                ),
            }
        )
    if "triton" not in selected:
        pending.append(
            {
                "item": "triton_cuda_bf16 profile",
                "status": "not_run",
                "reason": "--candidate cuda selected",
            }
        )
    if "cuda" not in selected:
        pending.append(
            {
                "item": "cuda_bf16 profile",
                "status": "not_run",
                "reason": "--candidate triton selected",
            }
        )
    pending.append(
        {
            "item": "SM90LMHeadOp.forward_fp32",
            "status": "not_run",
            "reason": "optional diagnostic only; not a GLM execution path",
        }
    )
    pending.extend(
        [
            {
                "item": "R1/R3 same-path tree gold and WS1 tolerance interpretation",
                "status": "pending_confirmation",
                "reason": (
                    "implemented per frozen design section 2.4 (same-topology gold + contract "
                    "tolerances + FP32 diagnostics + bits_equal); owner confirmation pending"
                ),
            },
            {
                "item": "R2 LM dX CUDA naive element-midpoint fallback",
                "status": "pending_confirmation",
                "reason": (
                    "K=154880/155648 exceeds SM90 K-tree budget; qualified on naive fallback "
                    "gold, SM90 fast path not claimed; acceptance pending"
                ),
            },
            {
                "item": "R5 padded vocab 155648 / row 04 fixture reconciliation",
                "status": "pending_confirmation",
                "reason": (
                    "real 154880 and projection shapes pinned; row 04 design checked read-only "
                    "without a fixture artifact; padded 155648 pending row 04/28 confirmation"
                ),
            },
            {
                "item": "R11 input distribution",
                "status": "pending_confirmation",
                "reason": (
                    "x~N(0,1), W~N(0,0.02), dY~N(0,1) BF16 synthetic inputs used; reconcile "
                    "with 04 fixture if it specifies a different distribution"
                ),
            },
        ]
    )
    return {
        "ok": not failures,
        "failures": failures,
        "pending": pending,
        "tolerance_resolutions": tolerance_resolutions,
        "cublaslt_mode": cublaslt_mode,
        "selected_candidates": selected,
    }


def _run_command(command: Sequence[str], *, timeout: float = 10.0) -> str | None:
    try:
        completed = subprocess.run(
            list(command),
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except Exception:
        return None
    if completed.returncode != 0:
        return None
    output = (completed.stdout or completed.stderr).strip()
    return output or None


def _git_commit() -> str | None:
    return _run_command(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"])


def _extension_build_flags(environ: Mapping[str, str]) -> dict[str, Any]:
    names = (
        "KERNEL_ALIGN_DET_GEMM_SM90",
        "KERNEL_ALIGN_FORCE_SM90",
        "KERNEL_ALIGN_MOE_SM90",
        "KERNEL_ALIGN_FORCE_ASCEND",
        "KERNEL_ALIGN_USE_FAST_MATH",
        "TORCH_CUDA_ARCH_LIST",
        "RL_KERNEL_EXTRA_CUDA_ARCHS",
    )
    return {name: environ.get(name) for name in names}


def collect_environment(
    *,
    args: argparse.Namespace,
    environ: Mapping[str, str],
    device_probe: DeviceProbe,
    backend_record: Mapping[str, Any],
    extension_info: Mapping[str, Any],
    triton_info: Mapping[str, Any],
    contract: Mapping[str, Any],
) -> dict[str, Any]:
    gpu_name = None
    compute_capability = None
    driver_version = None
    nvcc_version = None
    if device_probe.available:
        try:
            gpu_name = str(torch.cuda.get_device_name(0))
            compute_capability = list(torch.cuda.get_device_capability(0))
        except Exception:
            gpu_name = device_probe.name
            compute_capability = list(device_probe.capability) if device_probe.capability else None
        driver_version = _run_command(
            [
                "nvidia-smi",
                "--query-gpu=driver_version",
                "--format=csv,noheader",
            ]
        )
        nvcc_raw = _run_command(["nvcc", "--version"])
        nvcc_version = nvcc_raw.splitlines()[-1].strip() if nvcc_raw else None
    try:
        precision = torch.get_float32_matmul_precision()
    except Exception:  # pragma: no cover
        precision = None
    return {
        "gpu_name": gpu_name,
        "gpu_count": device_probe.count,
        "compute_capability": compute_capability,
        "driver_version": driver_version,
        "nvcc_version": nvcc_version,
        "cuda_runtime": getattr(torch.version, "cuda", None),
        "torch_version": torch.__version__,
        "triton_version": triton_info.get("version"),
        "python_version": platform.python_version(),
        "extension_available": extension_info.get("extension_available"),
        "extension_module_path": extension_info.get("module_path"),
        "det_gemm_sm90_compiled": extension_info.get("det_gemm_sm90_compiled"),
        "torch_cuda_arch_list": environ.get("TORCH_CUDA_ARCH_LIST"),
        "det_gemm_backend_id": backend_record.get("det_gemm_backend_id"),
        "det_gemm_route": environ.get("RL_KERNEL_DET_GEMM_BACKEND"),
        "extension_build_flags": _extension_build_flags(environ),
        "cublas_workspace_config": environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "cublaslt_workspace_size": environ.get("CUBLASLT_WORKSPACE_SIZE"),
        "rl_kernel_mode": environ.get("RL_KERNEL_MODE"),
        "allow_tf32_candidate": bool(torch.backends.cuda.matmul.allow_tf32),
        "allow_tf32_reference": False,
        "float32_matmul_precision": precision,
        "seed": int(args.seed),
        "backend_requested_env": backend_record.get("requested_backend_env"),
        "backend_error": backend_record.get("error"),
        "tolerance_contract_version": contract.get("version"),
        "git_commit": _git_commit(),
        "extension_build_commit": environ.get("RL_KERNEL_BUILD_COMMIT") or _git_commit(),
        "work_item": glm.WORK_ITEM,
        "dimension_source": glm.GLM54_DIMENSION_SOURCE,
        "hw_role": "1x NVIDIA H20 96GB SM90 (CUDA first; ROCm next)",
        "input_distribution": dict(glm.GLM54_INPUT_DISTRIBUTION),
        "dimension_reconciliation": dict(glm.GLM54_ROW04_RECONCILIATION),
        "confirmations": [dict(item) for item in glm.DESIGN_CONFIRMATIONS],
    }


# --------------------------------------------------------------------------- #
# Shared execution helpers
# --------------------------------------------------------------------------- #


def _projection_for_case(
    name: str,
    params: Mapping[str, Any],
    projections_by_name: Mapping[str, glm.Glm54Projection],
) -> glm.Glm54Projection:
    if name in projections_by_name:
        return projections_by_name[name]
    if name == "special_synthetic":
        return glm.Glm54Projection(
            name="special_synthetic",
            k=int(params.get("k", glm.SPECIAL_VALUES_K)),
            n=int(params.get("n", glm.SPECIAL_VALUES_N)),
            lora_target=False,
            frozen=False,
            notes="small synthetic shape for special-value row isolation",
        )
    raise ValueError(f"unknown projection {name!r}")


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _expected_output_dtype(entry_point: str) -> torch.dtype:
    if entry_point in ("lm_head_fp32", "lm_head_fp32_prepared"):
        return torch.float32
    return torch.bfloat16


def _path_extra(path_info: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "path": path_info.get("path_id"),
        "kernel_id": path_info.get("kernel_id"),
        "det_gemm_backend_id": path_info.get("det_gemm_backend_id"),
    }


def _set_torch_peak_memory(device_type: str) -> float | None:
    if device_type == "cuda" and torch.cuda.is_available():
        return float(torch.cuda.max_memory_allocated())
    return None


def _reset_torch_peak_memory(device_type: str) -> None:
    if device_type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def _compute_gold(
    gold_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    full_vocab: bool,
    chunk_rows: int,
) -> torch.Tensor:
    if not full_vocab or a.size(0) <= chunk_rows:
        return gold_fn(a, b)
    chunks = [
        gold_fn(a[start : start + chunk_rows], b) for start in range(0, a.size(0), chunk_rows)
    ]
    return torch.cat(chunks, dim=0)


def _gold_rhs(spec: glm.GoldSpec, weight: torch.Tensor, operation: str) -> torch.Tensor:
    if operation == "forward":
        rhs = weight.t()
    else:
        rhs = weight
    if spec.materialize_rhs:
        rhs = rhs.contiguous()
    return rhs


def _forward_by_entry(
    runtime: Glm54Runtime,
    entry_point: str,
    hidden: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    if entry_point == "det_gemm":
        return runtime.forward(hidden, weight)
    if entry_point == "lm_head":
        return _require_callable(runtime, "lm_head_forward")(hidden, weight)
    if entry_point == "lm_head_fp32":
        return _require_callable(runtime, "lm_head_forward_fp32")(hidden, weight)
    if entry_point == "lm_head_fp32_prepared":
        weight_t = weight.t().contiguous()
        return _require_callable(runtime, "lm_head_forward_fp32_prepared")(hidden, weight_t)
    raise ValueError(f"unsupported forward entry point {entry_point!r}")


def _validate_padded_forward_output(
    candidate: torch.Tensor,
    inputs: glm.Glm54Inputs,
    projection: glm.Glm54Projection,
    *,
    padded_vocab: bool,
    extra_checks: dict[str, Any],
    extra_failures: list[str],
) -> torch.Tensor:
    if not padded_vocab:
        return candidate
    expected = (int(inputs.x.shape[0]), int(inputs.weight.shape[0]))
    actual = tuple(candidate.shape)
    shape_ok = actual == expected
    extra_checks["candidate_output_shape_matches_weight_rows"] = shape_ok
    if not shape_ok:
        extra_checks["padding_columns_zero"] = False
        extra_failures.append(f"padded forward output shape {actual} != expected {expected}")
        return candidate
    candidate_comparison = candidate[:, : projection.n]
    padding_columns = candidate[:, projection.n :]
    padding_zero = bool(padding_columns.numel() > 0 and (padding_columns.float() == 0).all().item())
    extra_checks["padding_columns_zero"] = padding_zero
    if not padding_zero:
        extra_failures.append("padding columns are not zero for zero padding rows")
    return candidate_comparison


def _validate_dx_output_shape(
    candidate: torch.Tensor,
    inputs: glm.Glm54Inputs,
    *,
    extra_checks: dict[str, Any],
    extra_failures: list[str],
) -> None:
    expected = (int(inputs.x.shape[0]), int(inputs.weight.shape[1]))
    actual = tuple(candidate.shape)
    shape_ok = actual == expected
    extra_checks["candidate_output_shape_matches_weight_cols"] = shape_ok
    if not shape_ok:
        extra_failures.append(f"dX output shape {actual} != expected {expected}")


def _invariance_shape_error(
    output: torch.Tensor,
    inputs: glm.Glm54Inputs,
    label: str,
) -> str | None:
    expected = (int(inputs.x.shape[0]), int(inputs.weight.shape[0]))
    actual = tuple(output.shape)
    if actual == expected:
        return None
    return f"{label} output shape {actual} != expected {expected}"


def _invariance_stats_for_pairs(
    pairs: Sequence[tuple[torch.Tensor, torch.Tensor]],
    row_maps: Sequence[Sequence[int] | None] | None = None,
) -> dict[str, Any]:
    total_n = 0
    mismatch_count = 0
    weighted_abs = 0.0
    max_abs = 0.0
    first = None
    for pair_index, (actual, expected) in enumerate(pairs):
        stats = glm.compare_raw_bits(actual, expected)
        total_n += stats["N"]
        mismatch_count += int(stats["mismatch_count"])
        if stats["N"] > 0:
            weighted_abs += stats["mean_abs_diff"] * stats["N"]
            max_abs = max(max_abs, stats["max_abs_diff"])
        if first is None and not stats["equal"]:
            candidate_first = stats["first_mismatch_row_col"]
            if (
                row_maps is not None
                and pair_index < len(row_maps)
                and row_maps[pair_index] is not None
                and candidate_first is not None
                and len(candidate_first) >= 2
            ):
                mapping = row_maps[pair_index]
                relative_row = int(candidate_first[0])
                logical_row = (
                    int(mapping[relative_row]) if relative_row < len(mapping) else relative_row
                )
                first = [logical_row, int(candidate_first[1])]
            else:
                first = candidate_first
    return {
        "N": total_n,
        "mismatch_count": mismatch_count,
        "mean_abs_diff": weighted_abs / total_n if total_n else 0.0,
        "max_abs_diff": max_abs,
        "first_mismatch_row_col": first,
    }


def _diagnostics_in_batch(
    recorded: Sequence[Sequence[torch.Tensor]],
    output_names: Sequence[str],
    m: int,
    seed: int,
) -> dict[str, Any]:
    p = min(m, DISTINCT_ROWS)
    if len(recorded) != p + 1:
        return {"N": 0, "mismatch_count": 0, "mean_abs_diff": 0.0, "max_abs_diff": 0.0}
    order = torch.randperm(m, generator=torch.Generator().manual_seed(seed + 1 + m))
    assignment = order % p
    pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
    row_maps: list[list[int] | None] = []
    for output_index in range(len(output_names)):
        batch_output = recorded[p][output_index]
        for j in range(p):
            positions = torch.nonzero(assignment == j, as_tuple=False).reshape(-1)
            if positions.numel() == 0:
                continue
            position_list = [int(value) for value in positions.tolist()]
            positions = positions.to(batch_output.device)
            actual = batch_output.index_select(0, positions)
            reference = recorded[j][output_index]
            expected = reference.expand_as(actual)
            pairs.append((actual, expected))
            row_maps.append(position_list)
    return _invariance_stats_for_pairs(pairs, row_maps)


def _diagnostics_chunk(
    recorded: Sequence[Sequence[torch.Tensor]],
    output_names: Sequence[str],
    m: int,
    seed: int,
) -> dict[str, Any]:
    if len(recorded) != 6:
        return {"N": 0, "mismatch_count": 0, "mean_abs_diff": 0.0, "max_abs_diff": 0.0}
    full, first, second, reordered, zero_padded, random_padded = recorded
    perm = torch.randperm(m, generator=torch.Generator().manual_seed(seed))
    perm_list = [int(value) for value in perm.tolist()]
    pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
    row_maps: list[list[int] | None] = []
    for output_index in range(len(output_names)):
        full_out = full[output_index]
        chunked = torch.cat([first[output_index], second[output_index]], dim=0)
        pairs.append((chunked, full_out))
        row_maps.append(None)
        pairs.append((reordered[output_index], full_out.index_select(0, perm.to(full_out.device))))
        row_maps.append(perm_list)
        pairs.append((zero_padded[output_index][:m], full_out))
        row_maps.append(None)
        pairs.append((random_padded[output_index][:m], full_out))
        row_maps.append(None)
    return _invariance_stats_for_pairs(pairs, row_maps)


def _diagnostics_pair(
    recorded: Sequence[Sequence[torch.Tensor]],
    output_names: Sequence[str],
) -> dict[str, Any]:
    if len(recorded) < 2:
        return {"N": 0, "mismatch_count": 0, "mean_abs_diff": 0.0, "max_abs_diff": 0.0}
    pairs = [(recorded[1][index], recorded[0][index]) for index in range(len(output_names))]
    return _invariance_stats_for_pairs(pairs)


def _diagnostics_special(
    recorded: Sequence[Sequence[torch.Tensor]],
    output_names: Sequence[str],
    m: int,
) -> dict[str, Any]:
    if len(recorded) < 2:
        return {"N": 0, "mismatch_count": 0, "mean_abs_diff": 0.0, "max_abs_diff": 0.0}
    clean, special = recorded[0], recorded[1]
    positions = [
        round(i * (m - 1) / (len(glm_special_values()) - 1))
        for i in range(len(glm_special_values()))
    ]
    others = torch.ones(m, dtype=torch.bool)
    others[positions] = False
    other_positions = [index for index in range(m) if index not in positions]
    pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
    row_maps: list[list[int] | None] = []
    for index in range(len(output_names)):
        pairs.append(
            (
                special[index][others.to(special[index].device)],
                clean[index][others.to(clean[index].device)],
            )
        )
        row_maps.append(other_positions)
    for special_index, pos in enumerate(positions):
        alone = recorded[2 + special_index] if len(recorded) > 2 + special_index else None
        if alone is None:
            continue
        for index in range(len(output_names)):
            pairs.append((special[index][pos : pos + 1], alone[index]))
            row_maps.append([pos])
    return _invariance_stats_for_pairs(pairs, row_maps)


def glm_special_values() -> tuple[tuple[str, float], ...]:
    from rl_engine.validation.common.batch_invariance import SPECIAL_VALUES

    return SPECIAL_VALUES


def _recording_case(case: RowwiseCase) -> tuple[RowwiseCase, list[list[torch.Tensor]]]:
    recorded: list[list[torch.Tensor]] = []

    def run(rows: list[torch.Tensor]) -> list[torch.Tensor]:
        outputs = [output.detach() for output in case.run(rows)]
        recorded.append(outputs)
        return outputs

    wrapped = RowwiseCase(case.name, case.output_names, run, case.make_rows)
    return wrapped, recorded


# --------------------------------------------------------------------------- #
# Accuracy execution
# --------------------------------------------------------------------------- #


def _execute_accuracy_cases(
    plan: QualificationPlan,
    runtimes: Mapping[str, Glm54Runtime],
    projections_by_name: Mapping[str, glm.Glm54Projection],
    *,
    contract: Mapping[str, Any],
    device: torch.device,
    arch_key: str | None,
    gold_chunk_rows: int,
    failures: list[str],
    lmemory: dict[str, float | None],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    accuracy_rows: list[dict[str, Any]] = []
    lm_head_rows: list[dict[str, Any]] = []
    for case in plan.accuracy:
        runtime = runtimes.get(case.candidate)
        if runtime is None:
            continue
        projection = _projection_for_case(case.projection, {}, projections_by_name)
        inputs = glm.make_glm54_inputs(
            projection,
            case.m,
            seed=case.seed,
            device=device,
            padded_vocab=case.padded_vocab,
        )
        assert inputs.dy is not None
        start_time = time.perf_counter()
        _synchronize(device)
        extra_checks: dict[str, Any] = {}
        extra_failures: list[str] = []
        padded_vocab = case.padded_vocab
        real_weight = inputs.weight[: projection.n].contiguous() if padded_vocab else inputs.weight
        candidate_comparison: torch.Tensor
        gold: torch.Tensor
        if case.entry_point == "det_gemm":
            if case.operation == "forward":
                output_width = inputs.weight.shape[0]
                path_info = runtime.det_gemm_path("forward", projection.k, output_width)
                candidate = runtime.forward(inputs.x, inputs.weight)
                spec = glm.tree_gold_for_path(str(path_info["path_id"]), operation="forward")
                a_ref = inputs.x
                b_ref = _gold_rhs(spec, real_weight, "forward")
                gold = _compute_gold(
                    spec.fn,
                    a_ref,
                    b_ref,
                    full_vocab=projection.name == "lm_head",
                    chunk_rows=gold_chunk_rows,
                )
                candidate_comparison = _validate_padded_forward_output(
                    candidate,
                    inputs,
                    projection,
                    padded_vocab=padded_vocab,
                    extra_checks=extra_checks,
                    extra_failures=extra_failures,
                )
                diagnostic = glm.fp32_diagnostic(
                    candidate_comparison,
                    a_ref,
                    real_weight.t().contiguous(),
                    chunk_rows=gold_chunk_rows if projection.name == "lm_head" else None,
                )
            else:
                path_info = runtime.det_gemm_path(
                    "dx",
                    inputs.weight.shape[0],
                    inputs.weight.shape[1],
                )
                candidate = runtime.input_gradient(inputs.dy, inputs.weight)
                _validate_dx_output_shape(
                    candidate,
                    inputs,
                    extra_checks=extra_checks,
                    extra_failures=extra_failures,
                )
                spec = glm.tree_gold_for_path(str(path_info["path_id"]), operation="dx")
                a_ref = inputs.dy
                b_ref = _gold_rhs(spec, inputs.weight, "dx")
                gold = _compute_gold(
                    spec.fn,
                    a_ref,
                    b_ref,
                    full_vocab=projection.name == "lm_head",
                    chunk_rows=gold_chunk_rows,
                )
                candidate_comparison = candidate
                diagnostic = glm.fp32_diagnostic(
                    candidate,
                    a_ref,
                    inputs.weight.contiguous(),
                    chunk_rows=gold_chunk_rows if projection.name == "lm_head" else None,
                )
        else:
            vocab = inputs.weight.shape[0]
            if case.entry_point == "lm_head":
                path_info = _require_callable(runtime, "lm_head_path")(
                    "lm_head", vocab, projection.k
                )
                candidate = _require_callable(runtime, "lm_head_forward")(inputs.x, inputs.weight)
                spec = glm.tree_gold_for_path(str(path_info["path_id"]), operation="forward")
                a_ref = inputs.x
                b_ref = _gold_rhs(spec, real_weight, "forward")
                gold = _compute_gold(
                    spec.fn,
                    a_ref,
                    b_ref,
                    full_vocab=True,
                    chunk_rows=gold_chunk_rows,
                )
                candidate_comparison = _validate_padded_forward_output(
                    candidate,
                    inputs,
                    projection,
                    padded_vocab=padded_vocab,
                    extra_checks=extra_checks,
                    extra_failures=extra_failures,
                )
                diagnostic = glm.fp32_diagnostic(
                    candidate_comparison,
                    a_ref,
                    real_weight.t().contiguous(),
                    chunk_rows=gold_chunk_rows,
                )
            elif case.entry_point in ("lm_head_fp32", "lm_head_fp32_prepared"):
                path_info = _require_callable(runtime, "lm_head_path")(
                    case.entry_point, vocab, projection.k
                )
                if case.entry_point == "lm_head_fp32":
                    candidate = _require_callable(runtime, "lm_head_forward_fp32")(
                        inputs.x, inputs.weight
                    )
                else:
                    weight_t = inputs.weight.t().contiguous()
                    candidate = _require_callable(runtime, "lm_head_forward_fp32_prepared")(
                        inputs.x, weight_t
                    )
                    unprepared = _require_callable(runtime, "lm_head_forward_fp32")(
                        inputs.x, inputs.weight
                    )
                    prepared_matches = bits_equal(candidate, unprepared)
                    extra_checks["prepared_matches_unprepared"] = prepared_matches
                    if not prepared_matches:
                        extra_failures.append(
                            "forward_fp32_prepared output differs in raw bits from forward_fp32"
                        )
                spec = glm.tree_gold_for_path(str(path_info["path_id"]), operation="forward")
                a_ref = inputs.x
                b_ref = _gold_rhs(spec, real_weight, "forward")
                gold = _compute_gold(
                    spec.fn,
                    a_ref,
                    b_ref,
                    full_vocab=True,
                    chunk_rows=gold_chunk_rows,
                )
                candidate_comparison = _validate_padded_forward_output(
                    candidate,
                    inputs,
                    projection,
                    padded_vocab=padded_vocab,
                    extra_checks=extra_checks,
                    extra_failures=extra_failures,
                )
                diagnostic = glm.fp32_diagnostic(
                    candidate_comparison,
                    a_ref,
                    real_weight.t().contiguous(),
                    chunk_rows=gold_chunk_rows,
                )
            elif case.entry_point == "lm_head_dx":
                path_info = _require_callable(runtime, "lm_head_path")(
                    "lm_head_dx", vocab, projection.k
                )
                candidate = _require_callable(runtime, "lm_head_input_gradient")(
                    inputs.dy, inputs.weight
                )
                _validate_dx_output_shape(
                    candidate,
                    inputs,
                    extra_checks=extra_checks,
                    extra_failures=extra_failures,
                )
                spec = glm.tree_gold_for_path(str(path_info["path_id"]), operation="dx")
                a_ref = inputs.dy
                b_ref = _gold_rhs(spec, inputs.weight, "dx")
                gold = _compute_gold(
                    spec.fn,
                    a_ref,
                    b_ref,
                    full_vocab=True,
                    chunk_rows=gold_chunk_rows,
                )
                candidate_comparison = candidate
                diagnostic = glm.fp32_diagnostic(
                    candidate,
                    a_ref,
                    inputs.weight.contiguous(),
                    chunk_rows=gold_chunk_rows,
                )
            else:
                raise ValueError(f"unsupported accuracy entry point {case.entry_point!r}")

        _synchronize(device)
        wall_seconds = time.perf_counter() - start_time
        expected_dtype = _expected_output_dtype(case.entry_point)
        dtype_ok = candidate_comparison.dtype == expected_dtype
        extra_checks["candidate_dtype_matches_contract"] = dtype_ok
        if not dtype_ok:
            extra_failures.append(
                f"output dtype {candidate_comparison.dtype} != expected {expected_dtype}"
            )
        extra = {
            "projection": projection.name,
            "candidate": case.candidate,
            "backend": case.candidate,
            "entry_point": case.entry_point,
            "operation": case.operation,
            "M": case.m,
            "m": case.m,
            "seed": case.seed,
            "padded_vocab": padded_vocab,
            "vocab_mode": "padded" if padded_vocab else "real",
            "real_vocab": projection.n,
            "vocab_width": inputs.weight.shape[0],
            "weight_rows": inputs.weight.shape[0],
            "k": projection.k,
            "n": projection.n,
            "candidate_dtype": str(candidate_comparison.dtype),
            "expected_candidate_dtype": str(expected_dtype),
            "output_columns_compared": candidate_comparison.shape[-1],
            "backend_profile": runtime.backend_profile,
            "actual_backend": runtime.name,
            "gold_chunk_rows": gold_chunk_rows if projection.name == "lm_head" else None,
            "gold_chunk_calls": (
                max(1, (case.m + gold_chunk_rows - 1) // gold_chunk_rows)
                if projection.name == "lm_head"
                else 1
            ),
            "fp32_diagnostic": diagnostic,
            "wall_seconds": wall_seconds,
            **_path_extra(path_info),
        }
        extra.update(extra_checks)
        row = glm.compare_accuracy(
            candidate_comparison,
            gold,
            judgment=spec.judgment,
            tolerance_dtype=spec.tolerance_dtype,
            gold_name=spec.gold_name,
            gold_arithmetic_role=spec.arithmetic_role,
            contract=contract,
            backend_profile=runtime.backend_profile,
            arch_key=arch_key,
            extra=extra,
        )
        if extra_checks:
            row["extra_checks_passed"] = all(
                bool(value) for value in extra_checks.values() if isinstance(value, bool)
            )
        row["passed"] = bool(row["passed"]) and not extra_failures
        if extra_failures and not row["message"]:
            row["message"] = "; ".join(extra_failures)
        elif extra_failures:
            row["message"] = f"{row['message']}; {'; '.join(extra_failures)}"
        accuracy_rows.append(row)
        if projection.name == "lm_head":
            lm_head_rows.append(dict(row))
        if not row["passed"]:
            failures.append(
                f"accuracy failed: candidate={case.candidate} projection={projection.name} "
                f"entry={case.entry_point} op={case.operation} M={case.m} seed={case.seed} "
                f"padded={padded_vocab} path={row.get('path')} "
                f"max_abs={row.get('max_abs')} max_rel={row.get('max_rel')} "
                f"{row.get('message', '')}"
            )
    lmemory["accuracy"] = _set_torch_peak_memory(device.type)
    return accuracy_rows, lm_head_rows


# --------------------------------------------------------------------------- #
# Invariance execution
# --------------------------------------------------------------------------- #


def _build_rowwise_case(
    runtime: Glm54Runtime,
    case: InvarianceCase,
    projection: glm.Glm54Projection,
    *,
    inputs: glm.Glm54Inputs,
    device: torch.device,
) -> RowwiseCase:
    output_name = f"{case.projection}_{case.entry_point}_{case.operation}"
    weight = inputs.weight
    if case.entry_point == "det_gemm" and case.operation == "forward":
        width = projection.k
    elif case.entry_point == "det_gemm" and case.operation == "dx":
        width = projection.n
    elif case.entry_point in ("lm_head", "lm_head_fp32", "lm_head_fp32_prepared"):
        width = projection.k
    elif case.entry_point == "lm_head_dx":
        width = projection.n
    else:
        raise ValueError(f"unsupported invariance entry {case.entry_point!r}")

    if case.entry_point == "det_gemm" and case.operation == "forward":
        run_fn = lambda rows: [runtime.forward(rows[0], weight)]  # noqa: E731
    elif case.entry_point == "det_gemm" and case.operation == "dx":
        run_fn = lambda rows: [runtime.input_gradient(rows[0], weight)]  # noqa: E731
    elif case.entry_point == "lm_head":
        op = _require_callable(runtime, "lm_head_forward")
        run_fn = lambda rows: [op(rows[0], weight)]  # noqa: E731
    elif case.entry_point == "lm_head_fp32":
        op = _require_callable(runtime, "lm_head_forward_fp32")
        run_fn = lambda rows: [op(rows[0], weight)]  # noqa: E731
    elif case.entry_point == "lm_head_fp32_prepared":
        op = _require_callable(runtime, "lm_head_forward_fp32_prepared")
        weight_t = weight.t().contiguous()
        run_fn = lambda rows: [op(rows[0], weight_t)]  # noqa: E731
    elif case.entry_point == "lm_head_dx":
        op = _require_callable(runtime, "lm_head_input_gradient")
        run_fn = lambda rows: [op(rows[0], weight)]  # noqa: E731
    else:  # pragma: no cover - guarded above
        raise ValueError(case.entry_point)

    def make_rows(m: int, seed: int) -> list[torch.Tensor]:
        return [glm.make_glm54_rows(m, width, seed=seed, device=device)]

    return RowwiseCase(output_name, (output_name,), run_fn, make_rows)


def _execute_invariance_cases(
    plan: QualificationPlan,
    runtimes: Mapping[str, Glm54Runtime],
    projections_by_name: Mapping[str, glm.Glm54Projection],
    *,
    device: torch.device,
    failures: list[str],
    lmemory: dict[str, float | None],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for case in plan.invariance:
        runtime = runtimes.get(case.candidate)
        if runtime is None:
            continue
        if case.check in ("lm_real_vs_padded", "lm_padding_perturbation", "lm_prepared_matches"):
            row = _execute_lm_invariance_case(
                runtime,
                case,
                projections_by_name,
                device=device,
                failures=failures,
            )
            rows.append(row)
            continue
        projection = _projection_for_case(case.projection, case.params, projections_by_name)
        inputs = glm.make_glm54_inputs(
            projection,
            case.m,
            seed=case.seed,
            device=device,
            padded_vocab=case.params.get("padded_vocab", False),
        )
        case_obj = _build_rowwise_case(runtime, case, projection, inputs=inputs, device=device)
        recording_case, recorded = _recording_case(case_obj)
        if case.check == "row_in_batch":
            differing = differing_in_batch(recording_case, case.m, seed=case.seed)
        elif case.check == "chunk_reorder_pad":
            differing = differing_after_chunk_reorder_pad(recording_case, case.m, seed=case.seed)
        elif case.check == "restride":
            differing = differing_after_restride(recording_case, case.m, seed=case.seed)
        elif case.check == "between_runs":
            differing = differing_between_runs(recording_case, case.m, seed=case.seed)
        elif case.check == "special_values":
            differing = differing_with_special_values(
                recording_case, case.m, seed=case.seed, inputs=(0,)
            )
        else:
            raise ValueError(f"unknown invariance check {case.check!r}")

        if differing:
            if case.check == "row_in_batch":
                stats = _diagnostics_in_batch(recorded, case_obj.output_names, case.m, case.seed)
            elif case.check == "chunk_reorder_pad":
                stats = _diagnostics_chunk(recorded, case_obj.output_names, case.m, case.seed)
            elif case.check in ("restride", "between_runs"):
                stats = _diagnostics_pair(recorded, case_obj.output_names)
            else:
                stats = _diagnostics_special(recorded, case_obj.output_names, case.m)
        else:
            stats = {"N": 0, "mismatch_count": 0, "mean_abs_diff": 0.0, "max_abs_diff": 0.0}
        reference_outputs = recorded[0] if recorded else []
        if case.check == "row_in_batch" and recorded:
            reference_outputs = recorded[-1]
        n_elements = sum(int(tensor.numel()) for tensor in reference_outputs)

        if case.entry_point == "det_gemm":
            if case.operation == "forward":
                path_info = runtime.det_gemm_path("forward", projection.k, inputs.weight.shape[0])
            else:
                path_info = runtime.det_gemm_path(
                    "dx", inputs.weight.shape[0], inputs.weight.shape[1]
                )
        else:
            if case.entry_point in ("lm_head", "lm_head_fp32", "lm_head_fp32_prepared"):
                path_info = _require_callable(runtime, "lm_head_path")(
                    case.entry_point, inputs.weight.shape[0], projection.k
                )
            else:
                path_info = _require_callable(runtime, "lm_head_path")(
                    "lm_head_dx", inputs.weight.shape[0], projection.k
                )
        extra = {
            "projection": projection.name,
            "candidate": case.candidate,
            "backend": case.candidate,
            "entry_point": case.entry_point,
            "operation": case.operation,
            "check": case.check,
            "backend_profile": runtime.backend_profile,
            "actual_backend": runtime.name,
            **_path_extra(path_info),
        }
        extra.update(case.params)
        row = glm.make_helper_invariance_row(
            variant=f"A4-{case.check}-{case.projection}-{case.entry_point}-{case.operation}",
            m=case.m,
            seed=case.seed,
            category=str(case.params.get("stage", "A4")),
            differing_names=differing,
            n_elements=n_elements,
            mismatch_count=int(stats.get("mismatch_count", 0)),
            mean_abs_diff=float(stats.get("mean_abs_diff", 0.0)),
            max_abs_diff=float(stats.get("max_abs_diff", 0.0)),
            first_mismatch_row_col=stats.get("first_mismatch_row_col"),
            extra=extra,
        )
        rows.append(row)
        if not row["passed"]:
            failures.append(
                f"invariance failed: candidate={case.candidate} projection={projection.name} "
                f"entry={case.entry_point} op={case.operation} check={case.check} M={case.m} "
                f"mismatches={row['mismatch_names']} mismatch_count={row['mismatch_count']}"
            )
    lmemory["invariance"] = _set_torch_peak_memory(device.type)
    return rows


def _execute_lm_invariance_case(
    runtime: Glm54Runtime,
    case: InvarianceCase,
    projections_by_name: Mapping[str, glm.Glm54Projection],
    *,
    device: torch.device,
    failures: list[str],
) -> dict[str, Any]:
    projection = _projection_for_case(case.projection, case.params, projections_by_name)
    enforced = True
    if case.check == "lm_prepared_matches":
        padded = bool(case.params.get("padded_vocab", False))
        inputs = glm.make_glm54_inputs(
            projection, case.m, seed=case.seed, device=device, padded_vocab=padded
        )
        weight_t = inputs.weight.t().contiguous()
        prepared = _require_callable(runtime, "lm_head_forward_fp32_prepared")(inputs.x, weight_t)
        plain = _require_callable(runtime, "lm_head_forward_fp32")(inputs.x, inputs.weight)
        row = glm.compare_invariance_tensors(
            prepared,
            plain,
            variant=f"A6-prepared-matches-{case.candidate}-padded{padded}",
            m=case.m,
            seed=case.seed,
            category="A6",
            extra={
                "projection": "lm_head",
                "candidate": case.candidate,
                "backend": case.candidate,
                "entry_point": "lm_head_fp32_prepared",
                "operation": "forward",
                "padded_vocab": padded,
                "enforced": True,
                "backend_profile": runtime.backend_profile,
                "actual_backend": runtime.name,
            },
        )
    elif case.check == "lm_real_vs_padded":
        real_inputs = glm.make_glm54_inputs(
            projection, case.m, seed=case.seed, device=device, padded_vocab=False
        )
        padded_inputs = glm.make_glm54_inputs(
            projection, case.m, seed=case.seed, device=device, padded_vocab=True
        )
        if case.entry_point == "det_gemm":
            pad_path = runtime.det_gemm_path("forward", projection.k, padded_inputs.weight.shape[0])
        else:
            pad_path = _require_callable(runtime, "lm_head_path")(
                case.entry_point, padded_inputs.weight.shape[0], projection.k
            )
        real_out = _forward_by_entry(runtime, case.entry_point, real_inputs.x, real_inputs.weight)
        padded_out = _forward_by_entry(
            runtime, case.entry_point, padded_inputs.x, padded_inputs.weight
        )
        real_shape_error = _invariance_shape_error(real_out, real_inputs, "real")
        padded_shape_error = _invariance_shape_error(padded_out, padded_inputs, "padded")
        shape_errors = [
            error for error in (real_shape_error, padded_shape_error) if error is not None
        ]
        enforced = not (
            runtime.name == "cuda" and runtime.det_gemm_backend_id == glm.CUBLASLT_BACKEND_ID
        )
        row = glm.compare_invariance_tensors(
            padded_out[:, : projection.n] if padded_shape_error is None else padded_out,
            real_out,
            variant=f"A6-real-vs-padded-{case.candidate}-{case.entry_point}",
            m=case.m,
            seed=case.seed,
            category="A6",
            extra={
                "projection": "lm_head",
                "candidate": case.candidate,
                "backend": case.candidate,
                "entry_point": case.entry_point,
                "operation": "forward",
                "padded_vocab": True,
                "real_vocab": projection.n,
                "padded_vocab_width": padded_inputs.weight.shape[0],
                "candidate_output_shape_matches_weight_rows": not shape_errors,
                "real_output_shape": list(real_out.shape),
                "padded_output_shape": list(padded_out.shape),
                "enforced": enforced,
                "backend_profile": runtime.backend_profile,
                "actual_backend": runtime.name,
                **_path_extra(pad_path),
            },
        )
        if shape_errors:
            row["passed"] = False
            row["shape_gate_error"] = "; ".join(shape_errors)
        if not row["passed"] and not enforced:
            row["limitation"] = (
                "C-CUBLASLT may select a different algorithm when vocab width changes from "
                "real to padded; recorded as a backend limitation, not a tree conclusion"
            )
    elif case.check == "lm_padding_perturbation":
        padded_inputs = glm.make_glm54_inputs(
            projection, case.m, seed=case.seed, device=device, padded_vocab=True
        )
        base_out = _forward_by_entry(
            runtime, case.entry_point, padded_inputs.x, padded_inputs.weight
        )
        perturbed_weight = padded_inputs.weight.clone()
        pad_rows = perturbed_weight.shape[0] - projection.n
        if pad_rows > 0:
            random_padding = glm.make_glm54_rows(
                pad_rows,
                projection.k,
                seed=case.seed + 977,
                device=device,
                scale=glm.GLM54_WEIGHT_INIT_RANGE,
            )
            perturbed_weight[projection.n :].copy_(random_padding)
        perturbed_out = _forward_by_entry(
            runtime, case.entry_point, padded_inputs.x, perturbed_weight
        )
        base_shape_error = _invariance_shape_error(base_out, padded_inputs, "base")
        perturbed_shape_error = _invariance_shape_error(perturbed_out, padded_inputs, "perturbed")
        shape_errors = [
            error for error in (base_shape_error, perturbed_shape_error) if error is not None
        ]
        row = glm.compare_invariance_tensors(
            perturbed_out[:, : projection.n] if perturbed_shape_error is None else perturbed_out,
            base_out[:, : projection.n] if base_shape_error is None else base_out,
            variant=f"A6-padding-rows-perturbed-{case.candidate}-{case.entry_point}",
            m=case.m,
            seed=case.seed,
            category="A6",
            extra={
                "projection": "lm_head",
                "candidate": case.candidate,
                "backend": case.candidate,
                "entry_point": case.entry_point,
                "operation": "forward",
                "padded_vocab": True,
                "padding_rows": pad_rows,
                "padding_rows_modified": True,
                "candidate_output_shape_matches_weight_rows": not shape_errors,
                "base_output_shape": list(base_out.shape),
                "perturbed_output_shape": list(perturbed_out.shape),
                "enforced": True,
                "backend_profile": runtime.backend_profile,
                "actual_backend": runtime.name,
            },
        )
        if shape_errors:
            row["passed"] = False
            row["shape_gate_error"] = "; ".join(shape_errors)
    else:
        raise ValueError(f"unknown LM invariance check {case.check!r}")
    if not row["passed"] and enforced:
        shape_detail = row.get("shape_gate_error")
        suffix = f" shape_gate_error={shape_detail}" if shape_detail else ""
        failures.append(
            f"LM invariance failed: candidate={case.candidate} entry={case.entry_point} "
            f"check={case.check} M={case.m} mismatch_count={row['mismatch_count']}{suffix}"
        )
    return row


# --------------------------------------------------------------------------- #
# Tiling / split execution
# --------------------------------------------------------------------------- #


def _check_path_same(
    full_path: str,
    shard_info: Mapping[str, Any],
    *,
    shard_label: str,
    failures: list[str],
    context: str,
) -> dict[str, Any]:
    shard_path = str(shard_info.get("path_id"))
    matched = shard_path == full_path
    record = {
        "shard": shard_label,
        "expected_path": full_path,
        "actual_path": shard_path,
        "det_gemm_backend_id": shard_info.get("det_gemm_backend_id"),
        "kernel_id": shard_info.get("kernel_id"),
        "matched": matched,
    }
    if not matched:
        failures.append(
            f"path switch in {context}: {shard_label} expected {full_path} got {shard_path}"
        )
    return record


def _path_switch_row(
    *,
    variant: str,
    category: str,
    m: int,
    seed: int,
    n_elements: int,
    path_checks_key: str,
    path_checks: Sequence[Mapping[str, Any]],
    unmatched: int,
    extra: Mapping[str, Any],
) -> dict[str, Any]:
    """Record a path-switch failure without asserting cross-path raw-bit equality."""

    row: dict[str, Any] = {
        "variant": variant,
        "category": category,
        "M": int(m),
        "m": int(m),
        "seed": int(seed),
        "N": int(n_elements),
        "mismatches": max(1, int(unmatched)),
        "mismatch_count": 0,
        "mean_abs_diff": 0.0,
        "max_abs_diff": 0.0,
        "first_mismatch_row_col": None,
        "mismatch_names": [],
        "path_switch": True,
        "skipped_raw_bit_compare": True,
        "passed": False,
        path_checks_key: [dict(check) for check in path_checks],
    }
    row.update(extra)
    return row


def _execute_tiling_cases(
    plan: QualificationPlan,
    runtimes: Mapping[str, Glm54Runtime],
    projections_by_name: Mapping[str, glm.Glm54Projection],
    *,
    device: torch.device,
    failures: list[str],
    negative_controls: list[dict[str, Any]],
    not_applicable: list[dict[str, Any]],
    lmemory: dict[str, float | None],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for case in plan.tiling:
        runtime = runtimes.get(case.candidate)
        if not case.applicable:
            not_applicable.append(
                {
                    "kind": case.kind,
                    "candidate": case.candidate,
                    "projection": case.projection,
                    "operation": case.operation,
                    "entry_point": case.entry_point,
                    "params": dict(case.params),
                    "reason": case.reason,
                }
            )
            continue
        if runtime is None:
            continue
        if case.kind in ("T1", "T2", "T3"):
            if runtime.name != "triton" or runtime.triton_variant is None:
                continue
        if (
            case.kind == "T5"
            and runtime.name == "cuda"
            and runtime.det_gemm_backend_id == glm.CUBLASLT_BACKEND_ID
        ):
            # static_not_applicable records the single C-CUBLASLT non-tree exclusion.
            continue
        if case.kind == "T1":
            rows.extend(
                _execute_t1(
                    runtime,
                    case,
                    projections_by_name,
                    device=device,
                    failures=failures,
                    negative_controls=negative_controls,
                )
            )
        elif case.kind == "T2":
            rows.extend(_execute_t2(runtime, case, device=device, failures=failures))
        elif case.kind == "T3":
            rows.extend(
                _execute_t3(runtime, case, projections_by_name, device=device, failures=failures)
            )
        elif case.kind == "T4":
            rows.extend(
                _execute_t4(runtime, case, projections_by_name, device=device, failures=failures)
            )
        elif case.kind == "T5":
            rows.extend(
                _execute_t5(
                    runtime,
                    case,
                    projections_by_name,
                    device=device,
                    failures=failures,
                    not_applicable=not_applicable,
                )
            )
        elif case.kind == "T5_negative":
            negative_controls.append(_execute_t5_negative(case, failures=failures, device=device))
        elif case.kind == "T6":
            rows.extend(
                _execute_t6(
                    runtime,
                    case,
                    projections_by_name,
                    device=device,
                    failures=failures,
                    not_applicable=not_applicable,
                )
            )
        else:
            raise ValueError(f"unknown tiling case kind {case.kind!r}")
    lmemory["tiling"] = _set_torch_peak_memory(device.type)
    return rows


def _execute_t1(
    runtime: Glm54Runtime,
    case: TilingCase,
    projections_by_name: Mapping[str, glm.Glm54Projection],
    *,
    device: torch.device,
    failures: list[str],
    negative_controls: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    projection = _projection_for_case(str(case.projection), {}, projections_by_name)
    inputs = glm.make_glm54_inputs(projection, case.m, seed=plan_seed(case), device=device)
    assert inputs.dy is not None
    rows_in = inputs.x if case.operation == "forward" else inputs.dy
    variant = _require_callable(runtime, "triton_variant")
    legacy = variant(
        case.entry_point, case.operation, rows_in, inputs.weight, fused=False, fused_dot=False
    )
    results: list[dict[str, Any]] = []
    for label, fused, fused_dot in (
        ("fused_auto", True, None),
        ("fused_scalar", True, False),
    ):
        candidate = variant(
            case.entry_point,
            case.operation,
            rows_in,
            inputs.weight,
            fused=fused,
            fused_dot=fused_dot,
        )
        extra = {
            "projection": projection.name,
            "candidate": case.candidate,
            "backend": case.candidate,
            "entry_point": case.entry_point,
            "operation": case.operation,
            "variant_label": label,
            "fused": fused,
            "fused_dot": fused_dot,
            "path": glm.PATH_T_TREE,
            "kernel_id": glm.TRITON_TREE_KERNEL_ID,
            "actual_backend": "triton",
            "backend_profile": runtime.backend_profile,
            "reference": "fused=False legacy tree",
            "entry_note": case.params.get("entry_note", ""),
            "direct_tree_gemm_entry": case.entry_point == "lm_head",
        }
        eligible: bool | None = None
        if runtime.triton_fused_eligible is not None:
            try:
                eligible = bool(
                    runtime.triton_fused_eligible(
                        case.entry_point,
                        case.operation,
                        rows_in,
                        inputs.weight,
                        use_dot=fused_dot,
                    )
                )
                extra["fused_eligible"] = eligible
            except Exception as exc:
                extra["fused_eligible_error"] = f"{type(exc).__name__}: {exc}"
        if label == "fused_auto":
            extra["auto_falls_back_to_legacy"] = eligible is not True
            extra["effective_schedule"] = "fused_auto" if eligible is True else "legacy"
        else:
            extra["effective_schedule"] = (
                "fused_scalar" if eligible is True else "legacy_or_unverified"
            )
        row = glm.compare_invariance_tensors(
            candidate,
            legacy,
            variant=f"T1-{label}-{projection.name}-{case.entry_point}-{case.operation}",
            m=case.m,
            seed=plan_seed(case),
            category="T1",
            extra=extra,
        )
        fused_positive_failed = label == "fused_scalar" and eligible is not True
        if fused_positive_failed:
            row["passed"] = False
            row["message"] = (
                "fused_scalar positive did not verify a real fused schedule "
                f"(fused_eligible={eligible!r})"
            )
            failures.append(
                f"T1 fused_scalar not eligible: {case.candidate} {projection.name} "
                f"{case.entry_point} {case.operation} M={case.m} fused_eligible={eligible!r}"
            )
        results.append(row)
        if not row["passed"] and not fused_positive_failed:
            failures.append(
                f"T1 failed: {case.candidate} {projection.name} {case.entry_point} "
                f"{case.operation} M={case.m} variant={label} "
                f"mismatch_count={row['mismatch_count']}"
            )
    try:
        _ = variant(
            case.entry_point,
            case.operation,
            rows_in,
            inputs.weight,
            fused=True,
            fused_dot=True,
        )
        rejected = False
        detail = "fused_dot=True did not raise on SM90"
    except RuntimeError as exc:
        rejected = "SM12x" in str(exc)
        detail = f"{type(exc).__name__}: {exc}"
    except Exception as exc:  # noqa: BLE001 - recorded as a rejected control
        rejected = True
        detail = f"{type(exc).__name__}: {exc}"
    negative_controls.append(
        {
            "name": (
                f"T1-fused-dot-rejected-{projection.name}-{case.entry_point}-"
                f"{case.operation}-M{case.m}"
            ),
            "expected": "RuntimeError on SM90 for fused_dot=True",
            "passed": rejected,
            "detail": detail,
        }
    )
    if not rejected:
        failures.append("T1 negative control failed: fused_dot=True was not rejected on SM90")
    return results


def plan_seed(case: AccuracyCase | InvarianceCase | TilingCase) -> int:
    seed = getattr(case, "seed", None)
    if seed is not None:
        return int(seed)
    return 123


def _execute_t2(
    runtime: Glm54Runtime,
    case: TilingCase,
    *,
    device: torch.device,
    failures: list[str],
) -> list[dict[str, Any]]:
    del device
    k_size = int(case.params["k"])
    results = _require_callable(runtime, "triton_leaf_checks")(
        k_size=k_size,
        configs=case.params["leaf_configs"],
        shapes=case.params["shapes"],
        seed=plan_seed(case),
    )
    rows: list[dict[str, Any]] = []
    for result in results:
        workspace_ok = bool(result.get("workspace_equal"))
        output_ok = bool(result.get("output_equal"))
        legacy_ok = bool(result.get("legacy_equal", True))
        mismatch_count = int(result.get("workspace_mismatch_count", 0)) + int(
            result.get("output_mismatch_count", 0)
        )
        max_diff = max(
            float(result.get("workspace_max_abs_diff", 0.0)),
            float(result.get("output_max_abs_diff", 0.0)),
        )
        n_elements = int(result["m"]) * int(result["n"])
        passed = bool(
            workspace_ok and output_ok and legacy_ok and mismatch_count == 0 and n_elements > 0
        )
        row = {
            "variant": (f"T2-leaf-config-k{k_size}-{result['m']}x{result['n']}-{result['config']}"),
            "category": "T2",
            "M": int(result["m"]),
            "m": int(result["m"]),
            "N": n_elements,
            "seed": plan_seed(case),
            "mismatches": 0 if passed else 1,
            "mismatch_count": mismatch_count,
            "mean_abs_diff": 0.0 if passed else max_diff,
            "max_abs_diff": max_diff,
            "first_mismatch_row_col": None,
            "workspace_equal": workspace_ok,
            "output_equal": output_ok,
            "workspace_mismatch_count": int(result.get("workspace_mismatch_count", 0)),
            "output_mismatch_count": int(result.get("output_mismatch_count", 0)),
            "legacy_equal": legacy_ok,
            "config": list(result["config"]),
            "default_config": list(result["default_config"]),
            "k": k_size,
            "shape": [int(result["m"]), int(result["n"])],
            "path": glm.PATH_T_TREE,
            "actual_backend": "triton",
            "kernel_id": glm.TRITON_TREE_KERNEL_ID,
            "passed": passed,
        }
        rows.append(row)
        if not passed:
            failures.append(
                f"T2 failed: k={k_size} shape={result['m']}x{result['n']} "
                f"config={result['config']} workspace_equal={workspace_ok} "
                f"output_equal={output_ok} legacy_equal={legacy_ok}"
            )
    return rows


def _execute_t3(
    runtime: Glm54Runtime,
    case: TilingCase,
    projections_by_name: Mapping[str, glm.Glm54Projection],
    *,
    device: torch.device,
    failures: list[str],
) -> list[dict[str, Any]]:
    projection = _projection_for_case(str(case.projection), {}, projections_by_name)
    inputs = glm.make_glm54_inputs(projection, case.m, seed=plan_seed(case), device=device)
    default_out = runtime.forward(inputs.x, inputs.weight)
    rows_per_chunk = int(case.params["rows_per_chunk"])
    explicit_out = _require_callable(runtime, "triton_explicit_row_chunks")(
        inputs.x,
        inputs.weight,
        rows_per_chunk,
    )
    extra = {
        "projection": projection.name,
        "candidate": case.candidate,
        "backend": case.candidate,
        "entry_point": case.entry_point,
        "operation": "forward",
        "rows_per_chunk": rows_per_chunk,
        "workspace_triggered": bool(case.params.get("workspace_triggered")),
        "path": glm.PATH_T_TREE,
        "actual_backend": "triton",
        "kernel_id": glm.TRITON_TREE_KERNEL_ID,
        "backend_profile": runtime.backend_profile,
    }
    row = glm.compare_invariance_tensors(
        explicit_out,
        default_out,
        variant=f"T3-workspace-chunk-{projection.name}",
        m=case.m,
        seed=plan_seed(case),
        category="T3",
        extra=extra,
    )
    if not row["passed"]:
        failures.append(
            f"T3 failed: {projection.name} M={case.m} rows_per_chunk={rows_per_chunk} "
            f"mismatch_count={row['mismatch_count']}"
        )
    return [row]


def _execute_t4(
    runtime: Glm54Runtime,
    case: TilingCase,
    projections_by_name: Mapping[str, glm.Glm54Projection],
    *,
    device: torch.device,
    failures: list[str],
) -> list[dict[str, Any]]:
    projection = _projection_for_case(str(case.projection), {}, projections_by_name)
    padded = bool(case.params.get("padded_vocab", False))
    inputs = glm.make_glm54_inputs(
        projection, case.m, seed=plan_seed(case), device=device, padded_vocab=padded
    )
    assert inputs.dy is not None
    split_kind = str(case.params["split_kind"])
    parts_values = tuple(int(part) for part in case.params["parts"])
    rows: list[dict[str, Any]] = []
    if split_kind == "forward_output_columns":
        if case.entry_point == "det_gemm":
            full = runtime.forward(inputs.x, inputs.weight)
            full_info = runtime.det_gemm_path("forward", projection.k, inputs.weight.shape[0])
            weight_for_split = inputs.weight

            def call_shard(shard_weight: torch.Tensor) -> torch.Tensor:
                return runtime.forward(inputs.x, shard_weight)

            def shard_path(width: int) -> dict[str, Any]:
                return runtime.det_gemm_path("forward", projection.k, width)

        elif case.entry_point in ("lm_head", "lm_head_fp32", "lm_head_fp32_prepared"):
            full = _forward_by_entry(runtime, case.entry_point, inputs.x, inputs.weight)
            full_info = _require_callable(runtime, "lm_head_path")(
                case.entry_point, inputs.weight.shape[0], projection.k
            )
            weight_for_split = inputs.weight
            lm_entry: str | None = None
            if case.entry_point == "lm_head":
                lm_entry = "lm_head"
            elif case.entry_point == "lm_head_fp32":
                lm_entry = "lm_head_fp32"
            else:
                lm_entry = "lm_head_fp32_prepared"
            if lm_entry == "lm_head":
                shard_op = _require_callable(runtime, "lm_head_forward")
            elif lm_entry == "lm_head_fp32":
                shard_op = _require_callable(runtime, "lm_head_forward_fp32")
            else:
                shard_op = _require_callable(runtime, "lm_head_forward_fp32_prepared")

            def call_shard(shard_weight: torch.Tensor) -> torch.Tensor:
                return shard_op(inputs.x, shard_weight)

            def shard_path(width: int) -> dict[str, Any]:
                return _require_callable(runtime, "lm_head_path")(
                    case.entry_point, width, projection.k
                )

        else:
            raise ValueError(f"unsupported T4 forward entry {case.entry_point!r}")
        full_path = str(full_info["path_id"])
        enforced = full_path != glm.PATH_C_CUBLASLT
        output_width = inputs.weight.shape[0]
        prepared_weight_t = (
            inputs.weight.t().contiguous() if case.entry_point == "lm_head_fp32_prepared" else None
        )
        for parts in parts_values:
            lengths = glm.aligned_split_lengths(output_width, parts)
            ranges = glm.split_ranges(lengths)
            shard_outputs = []
            shard_records = []
            for index, (start, stop) in enumerate(ranges):
                info = shard_path(stop - start)
                record = _check_path_same(
                    full_path,
                    info,
                    shard_label=f"shard{index}[{start}:{stop}]",
                    failures=failures if enforced else [],
                    context=f"T4 {projection.name} {case.entry_point} forward",
                )
                shard_records.append(record)
                if not record["matched"]:
                    continue
                if case.entry_point == "lm_head_fp32_prepared":
                    assert prepared_weight_t is not None
                    shard_weight = prepared_weight_t[:, start:stop].contiguous()
                    shard_output = _require_callable(runtime, "lm_head_forward_fp32_prepared")(
                        inputs.x, shard_weight
                    )
                else:
                    shard_weight = weight_for_split[start:stop].contiguous()
                    shard_output = call_shard(shard_weight)
                shard_outputs.append(shard_output)
            variant = (
                f"T4-forward-Nsplit-parts{parts}-{projection.name}-{case.entry_point}"
                f"{'-padded' if padded else ''}"
            )
            extra = {
                "projection": projection.name,
                "candidate": case.candidate,
                "backend": case.candidate,
                "entry_point": case.entry_point,
                "operation": "forward",
                "split_kind": split_kind,
                "parts": parts,
                "shard_lengths": list(lengths),
                "shard_path_checks": shard_records,
                "padded_vocab": padded,
                "output_width": output_width,
                "enforced": enforced,
                "path": full_path,
                "kernel_id": full_info.get("kernel_id"),
                "det_gemm_backend_id": full_info.get("det_gemm_backend_id"),
                "actual_backend": runtime.name,
                "backend_profile": runtime.backend_profile,
            }
            unmatched = sum(1 for check in shard_records if not check["matched"])
            if unmatched:
                row = _path_switch_row(
                    variant=variant,
                    category="T4",
                    m=case.m,
                    seed=plan_seed(case),
                    n_elements=int(full.numel()),
                    path_checks_key="shard_path_checks",
                    path_checks=shard_records,
                    unmatched=unmatched,
                    extra=extra,
                )
                row["unmatched_shards"] = [
                    check["shard"] for check in shard_records if not check["matched"]
                ]
                row["mismatch_names"] = list(row["unmatched_shards"])
                if not enforced:
                    row["limitation"] = (
                        "C-CUBLASLT path switch; raw-bit equality skipped per T7 limitation"
                    )
                rows.append(row)
                continue
            extra["path_switch"] = False
            extra["skipped_raw_bit_compare"] = False
            combined = torch.cat(shard_outputs, dim=-1)
            row = glm.compare_invariance_tensors(
                combined,
                full,
                variant=variant,
                m=case.m,
                seed=plan_seed(case),
                category="T4",
                extra=extra,
            )
            if not row["passed"] and not enforced:
                row["limitation"] = (
                    "C-CUBLASLT selected a different algorithm for a different N; recorded "
                    "as a backend limitation, not a tree conclusion"
                )
            rows.append(row)
            if not row["passed"] and enforced:
                failures.append(
                    f"T4 forward column split failed: {case.candidate} {projection.name} "
                    f"{case.entry_point} parts={parts} M={case.m} padded={padded} "
                    f"mismatch_count={row['mismatch_count']}"
                )
    elif split_kind == "dx_hidden_columns":
        if case.entry_point == "det_gemm":
            full = runtime.input_gradient(inputs.dy, inputs.weight)
            full_info = runtime.det_gemm_path("dx", inputs.weight.shape[0], inputs.weight.shape[1])

            def call_shard(shard_weight: torch.Tensor) -> torch.Tensor:
                return runtime.input_gradient(inputs.dy, shard_weight)

            def shard_path(width: int) -> dict[str, Any]:
                return runtime.det_gemm_path("dx", inputs.weight.shape[0], width)

        elif case.entry_point == "lm_head_dx":
            full = _require_callable(runtime, "lm_head_input_gradient")(inputs.dy, inputs.weight)
            full_info = _require_callable(runtime, "lm_head_path")(
                "lm_head_dx", inputs.weight.shape[0], projection.k
            )
            dx_op = _require_callable(runtime, "lm_head_input_gradient")

            def call_shard(shard_weight: torch.Tensor) -> torch.Tensor:
                return dx_op(inputs.dy, shard_weight)

            def shard_path(width: int) -> dict[str, Any]:
                return _require_callable(runtime, "lm_head_path")(
                    "lm_head_dx", inputs.weight.shape[0], width
                )

        else:
            raise ValueError(f"unsupported T4 dx entry {case.entry_point!r}")
        full_path = str(full_info["path_id"])
        enforced = full_path != glm.PATH_C_CUBLASLT
        hidden_width = inputs.weight.shape[1]
        for parts in parts_values:
            lengths = glm.aligned_split_lengths(hidden_width, parts)
            ranges = glm.split_ranges(lengths)
            shard_outputs = []
            shard_records = []
            for index, (start, stop) in enumerate(ranges):
                info = shard_path(stop - start)
                record = _check_path_same(
                    full_path,
                    info,
                    shard_label=f"shard{index}[{start}:{stop}]",
                    failures=failures if enforced else [],
                    context=f"T4 {projection.name} {case.entry_point} dx",
                )
                shard_records.append(record)
                if not record["matched"]:
                    continue
                shard_weight = inputs.weight[:, start:stop].contiguous()
                shard_outputs.append(call_shard(shard_weight))
            variant = f"T4-dx-hidden-columns-parts{parts}-{case.entry_point}"
            extra = {
                "projection": projection.name,
                "candidate": case.candidate,
                "backend": case.candidate,
                "entry_point": case.entry_point,
                "operation": "dx",
                "split_kind": split_kind,
                "parts": parts,
                "shard_lengths": list(lengths),
                "shard_path_checks": shard_records,
                "hidden_width": hidden_width,
                "enforced": enforced,
                "path": full_path,
                "kernel_id": full_info.get("kernel_id"),
                "det_gemm_backend_id": full_info.get("det_gemm_backend_id"),
                "actual_backend": runtime.name,
                "backend_profile": runtime.backend_profile,
            }
            unmatched = sum(1 for check in shard_records if not check["matched"])
            if unmatched:
                row = _path_switch_row(
                    variant=variant,
                    category="T4",
                    m=case.m,
                    seed=plan_seed(case),
                    n_elements=int(full.numel()),
                    path_checks_key="shard_path_checks",
                    path_checks=shard_records,
                    unmatched=unmatched,
                    extra=extra,
                )
                row["unmatched_shards"] = [
                    check["shard"] for check in shard_records if not check["matched"]
                ]
                row["mismatch_names"] = list(row["unmatched_shards"])
                if not enforced:
                    row["limitation"] = (
                        "C-CUBLASLT path switch; raw-bit equality skipped per T7 limitation"
                    )
                rows.append(row)
                continue
            extra["path_switch"] = False
            extra["skipped_raw_bit_compare"] = False
            combined = torch.cat(shard_outputs, dim=-1)
            row = glm.compare_invariance_tensors(
                combined,
                full,
                variant=variant,
                m=case.m,
                seed=plan_seed(case),
                category="T4",
                extra=extra,
            )
            if not row["passed"] and not enforced:
                row["limitation"] = (
                    "C-CUBLASLT selected a different algorithm for different hidden columns; "
                    "recorded as a backend limitation, not a tree conclusion"
                )
            rows.append(row)
            if not row["passed"] and enforced:
                failures.append(
                    f"T4 dx hidden column split failed: {case.candidate} {case.entry_point} "
                    f"parts={parts} M={case.m} mismatch_count={row['mismatch_count']}"
                )
    else:
        raise ValueError(f"unknown T4 split kind {split_kind!r}")
    return rows


def _execute_t5(
    runtime: Glm54Runtime,
    case: TilingCase,
    projections_by_name: Mapping[str, glm.Glm54Projection],
    *,
    device: torch.device,
    failures: list[str],
    not_applicable: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    projection = _projection_for_case(str(case.projection), {}, projections_by_name)
    padded = bool(case.params.get("padded_vocab", False))
    tp = int(case.params["tp"])
    split_kind = str(case.params["split_kind"])
    inputs = glm.make_glm54_inputs(
        projection, case.m, seed=plan_seed(case), device=device, padded_vocab=padded
    )
    assert inputs.dy is not None
    rows: list[dict[str, Any]] = []
    if split_kind == "forward_k":
        k_red = inputs.weight.shape[1]
        n_out = inputs.weight.shape[0]
        if case.entry_point == "det_gemm":
            full_info = runtime.det_gemm_path("forward", k_red, n_out)
            full_out = runtime.forward(inputs.x, inputs.weight)

            def call_partial(x_shard: torch.Tensor, w_shard: torch.Tensor) -> torch.Tensor:
                return runtime.forward(x_shard, w_shard)

            def partial_path(k_shard: int) -> dict[str, Any]:
                return runtime.det_gemm_path("forward", k_shard, n_out)

        elif case.entry_point == "lm_head":
            full_info = _require_callable(runtime, "lm_head_path")("lm_head", n_out, k_red)
            lm_op = _require_callable(runtime, "lm_head_forward")
            full_out = lm_op(inputs.x, inputs.weight)

            def call_partial(x_shard: torch.Tensor, w_shard: torch.Tensor) -> torch.Tensor:
                return lm_op(x_shard, w_shard)

            def partial_path(k_shard: int) -> dict[str, Any]:
                return _require_callable(runtime, "lm_head_path")("lm_head", n_out, k_shard)

        else:
            raise ValueError(f"unsupported T5 forward entry {case.entry_point!r}")
        full_path = str(full_info["path_id"])
        if full_path not in (glm.PATH_C_SM90_TREE, glm.PATH_T_TREE):
            not_applicable.append(
                {
                    "kind": "T5",
                    "candidate": case.candidate,
                    "projection": projection.name,
                    "operation": "forward",
                    "entry_point": case.entry_point,
                    "tp": tp,
                    "reason": f"full path {full_path} is not a tree path",
                }
            )
            return rows
        lengths = glm.equal_split_lengths(k_red, tp)
        ranges = glm.split_ranges(lengths)
        partial_outputs = []
        partial_paths = []
        for index, (start, stop) in enumerate(ranges):
            record = _check_path_same(
                full_path,
                partial_path(stop - start),
                shard_label=f"partial{index}[{start}:{stop}]",
                failures=failures,
                context=f"T5 {projection.name} {case.entry_point} forward K split",
            )
            partial_paths.append(record)
            if not record["matched"]:
                continue
            x_shard = inputs.x[:, start:stop].contiguous()
            weight_shard = inputs.weight[:, start:stop].contiguous()
            partial_outputs.append(call_partial(x_shard, weight_shard))
        variant = (
            f"T5-Ksplit-tp{tp}-{projection.name}-{case.entry_point}-forward"
            f"{'-padded' if padded else ''}"
        )
        extra = {
            "projection": projection.name,
            "candidate": case.candidate,
            "backend": case.candidate,
            "entry_point": case.entry_point,
            "operation": "forward",
            "split_kind": split_kind,
            "tp": tp,
            "shard_lengths": list(lengths),
            "partial_path_checks": partial_paths,
            "merge_order": "balanced_tree",
            "path": full_path,
            "kernel_id": full_info.get("kernel_id"),
            "det_gemm_backend_id": full_info.get("det_gemm_backend_id"),
            "actual_backend": runtime.name,
            "backend_profile": runtime.backend_profile,
            "padded_vocab": padded,
        }
        unmatched = sum(1 for check in partial_paths if not check["matched"])
        if unmatched:
            row = _path_switch_row(
                variant=variant,
                category="T5",
                m=case.m,
                seed=plan_seed(case),
                n_elements=int(full_out.numel()),
                path_checks_key="partial_path_checks",
                path_checks=partial_paths,
                unmatched=unmatched,
                extra=extra,
            )
            row["unmatched_partials"] = [
                check["shard"] for check in partial_paths if not check["matched"]
            ]
            row["mismatch_names"] = list(row["unmatched_partials"])
            rows.append(row)
            return rows
        extra["path_switch"] = False
        extra["skipped_raw_bit_compare"] = False
        combined = glm.balanced_tree_sum(partial_outputs)
        row = glm.compare_invariance_tensors(
            combined,
            full_out,
            variant=variant,
            m=case.m,
            seed=plan_seed(case),
            category="T5",
            extra=extra,
        )
        rows.append(row)
        if not row["passed"]:
            failures.append(
                f"T5 forward K split failed: {case.candidate} {projection.name} "
                f"entry={case.entry_point} tp={tp} M={case.m} padded={padded} "
                f"mismatch_count={row['mismatch_count']}"
            )
    elif split_kind == "dx_n":
        k_red = inputs.weight.shape[0]
        output_width = inputs.weight.shape[1]
        full_info = runtime.det_gemm_path("dx", k_red, output_width)
        full_path = str(full_info["path_id"])
        if full_path not in (glm.PATH_C_SM90_TREE, glm.PATH_C_NAIVE_TREE, glm.PATH_T_TREE):
            not_applicable.append(
                {
                    "kind": "T5",
                    "candidate": case.candidate,
                    "projection": projection.name,
                    "operation": "dx",
                    "entry_point": case.entry_point,
                    "tp": tp,
                    "reason": f"full path {full_path} is not a tree path",
                }
            )
            return rows
        full_out = runtime.input_gradient(inputs.dy, inputs.weight)
        lengths = glm.equal_split_lengths(k_red, tp)
        ranges = glm.split_ranges(lengths)
        partial_outputs = []
        partial_paths = []
        for index, (start, stop) in enumerate(ranges):
            record = _check_path_same(
                full_path,
                runtime.det_gemm_path("dx", stop - start, output_width),
                shard_label=f"partial{index}[{start}:{stop}]",
                failures=failures,
                context=f"T5 {projection.name} dx N split",
            )
            partial_paths.append(record)
            if not record["matched"]:
                continue
            dy_shard = inputs.dy[:, start:stop].contiguous()
            weight_shard = inputs.weight[start:stop, :].contiguous()
            partial_outputs.append(runtime.input_gradient(dy_shard, weight_shard))
        variant = f"T5-Nsplit-tp{tp}-{projection.name}-dx{'-padded' if padded else ''}"
        extra = {
            "projection": projection.name,
            "candidate": case.candidate,
            "backend": case.candidate,
            "entry_point": case.entry_point,
            "operation": "dx",
            "split_kind": split_kind,
            "tp": tp,
            "shard_lengths": list(lengths),
            "partial_path_checks": partial_paths,
            "merge_order": "balanced_tree",
            "padded_vocab": padded,
            "path": full_path,
            "kernel_id": full_info.get("kernel_id"),
            "det_gemm_backend_id": full_info.get("det_gemm_backend_id"),
            "actual_backend": runtime.name,
            "backend_profile": runtime.backend_profile,
        }
        unmatched = sum(1 for check in partial_paths if not check["matched"])
        if unmatched:
            row = _path_switch_row(
                variant=variant,
                category="T5",
                m=case.m,
                seed=plan_seed(case),
                n_elements=int(full_out.numel()),
                path_checks_key="partial_path_checks",
                path_checks=partial_paths,
                unmatched=unmatched,
                extra=extra,
            )
            row["unmatched_partials"] = [
                check["shard"] for check in partial_paths if not check["matched"]
            ]
            row["mismatch_names"] = list(row["unmatched_partials"])
            rows.append(row)
            return rows
        extra["path_switch"] = False
        extra["skipped_raw_bit_compare"] = False
        combined = glm.balanced_tree_sum(partial_outputs)
        row = glm.compare_invariance_tensors(
            combined,
            full_out,
            variant=variant,
            m=case.m,
            seed=plan_seed(case),
            category="T5",
            extra=extra,
        )
        rows.append(row)
        if not row["passed"]:
            failures.append(
                f"T5 dX N split failed: {case.candidate} {projection.name} tp={tp} "
                f"M={case.m} padded={padded} mismatch_count={row['mismatch_count']}"
            )
    else:
        raise ValueError(f"unknown T5 split kind {split_kind!r}")
    return rows


def _execute_t5_negative(
    case: TilingCase,
    *,
    failures: list[str],
    device: torch.device,
) -> dict[str, Any]:
    shape = tuple(int(v) for v in case.params["shape"])
    partials = glm.left_fold_negative_partials(shape, device=device)
    balanced = glm.balanced_tree_sum(partials)
    folded = glm.left_fold_sum(partials)
    comparator_row = glm.compare_invariance_tensors(
        folded,
        balanced,
        variant=f"T5-left-fold-negative-{case.params['path_id']}",
        m=case.m,
        seed=plan_seed(case),
        category="T5-negative",
        extra={"path": case.params["path_id"], "shape": list(shape)},
    )
    mismatch_observed = not bits_equal(folded, balanced)
    passed = bool(mismatch_observed and not comparator_row["passed"])
    record = {
        "name": f"T5-left-fold-negative-{case.params['path_id']}",
        "expected": "raw-bit mismatch between balanced tree and 8-way left-fold partial merge",
        "passed": passed,
        "observed_mismatch": mismatch_observed,
        "comparator_flagged_mismatch": not comparator_row["passed"],
        "mismatch_count": comparator_row["mismatch_count"],
        "max_abs_diff": comparator_row["max_abs_diff"],
        "path_id": case.params["path_id"],
        "shape": list(shape),
        "note": (
            "preconstructed partials exercise merge-order negative control even for paths "
            "whose topology supports only TP2 (two-part balanced == left-fold)"
        ),
    }
    if not passed:
        failures.append(
            f"T5 negative control failed for {case.params['path_id']}: "
            "left-fold matched balanced tree or comparator missed mismatch"
        )
    return record


def _execute_t6(
    runtime: Glm54Runtime,
    case: TilingCase,
    projections_by_name: Mapping[str, glm.Glm54Projection],
    *,
    device: torch.device,
    failures: list[str],
    not_applicable: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    check = str(case.params.get("check"))
    if check != "unaligned_weight_view":
        raise ValueError(f"unknown T6 check {check!r}")
    if runtime.name != "cuda" or runtime.det_gemm_backend_id != glm.SM90_BACKEND_ID:
        not_applicable.append(
            {
                "kind": "T6",
                "candidate": case.candidate,
                "projection": case.projection,
                "reason": "T6 unaligned weight view check is specific to C-SM90-TREE",
            }
        )
        return []
    projection = _projection_for_case(str(case.projection), {}, projections_by_name)
    inputs = glm.make_glm54_inputs(projection, case.m, seed=plan_seed(case), device=device)
    aligned_out = runtime.forward(inputs.x, inputs.weight)
    n_rows, k = inputs.weight.shape
    storage = torch.empty(n_rows * k + 1, dtype=torch.bfloat16, device=device)
    unaligned = storage[1:].view(n_rows, k)
    unaligned.copy_(inputs.weight)
    nontrivial_unaligned = int(unaligned.data_ptr() % 16) != 0
    if not nontrivial_unaligned:
        failures.append(
            f"T6 unaligned weight view for {projection.name} is unexpectedly 16B aligned"
        )
    unaligned_out = runtime.forward(inputs.x, unaligned)
    info = runtime.det_gemm_path("forward", projection.k, projection.n)
    extra = {
        "projection": projection.name,
        "candidate": case.candidate,
        "backend": case.candidate,
        "entry_point": case.entry_point,
        "operation": "forward",
        "check": check,
        "aligned_data_ptr_mod16": int(inputs.weight.data_ptr() % 16),
        "unaligned_data_ptr_mod16": int(unaligned.data_ptr() % 16),
        "unaligned_is_contiguous": bool(unaligned.is_contiguous()),
        "unaligned_view_nontrivial": nontrivial_unaligned,
        "path": info.get("path_id"),
        "kernel_id": info.get("kernel_id"),
        "det_gemm_backend_id": info.get("det_gemm_backend_id"),
        "actual_backend": runtime.name,
        "backend_profile": runtime.backend_profile,
    }
    row = glm.compare_invariance_tensors(
        unaligned_out,
        aligned_out,
        variant=f"T6-unaligned-weight-view-{projection.name}",
        m=case.m,
        seed=plan_seed(case),
        category="T6",
        extra=extra,
    )
    row["passed"] = bool(row["passed"]) and nontrivial_unaligned
    if not row["passed"]:
        failures.append(
            f"T6 unaligned weight view failed: {projection.name} "
            f"mismatch_count={row['mismatch_count']}"
        )
    return [row]


# --------------------------------------------------------------------------- #
# Path assertions and negative controls
# --------------------------------------------------------------------------- #


def _design_expected_det_gemm_path(
    candidate: str,
    backend_id: str | None,
    projection: glm.Glm54Projection,
    operation: str,
    padded_vocab: bool = False,
) -> str:
    del padded_vocab
    if candidate == "triton":
        return glm.PATH_T_TREE
    if backend_id == glm.CUBLASLT_BACKEND_ID:
        return glm.PATH_C_CUBLASLT
    if operation == "forward":
        return glm.PATH_C_SM90_TREE
    if projection.name == "lm_head":
        return glm.PATH_C_NAIVE_TREE
    return glm.PATH_C_SM90_TREE


def _design_expected_lm_head_path(
    candidate: str,
    entry_point: str,
    backend_id: str | None,
) -> str:
    del backend_id
    if candidate == "triton":
        mapping = {
            "lm_head": glm.PATH_T_TREE,
            "lm_head_fp32": glm.PATH_T_LMHEAD_FP32,
            "lm_head_fp32_prepared": glm.PATH_T_LMHEAD_FP32,
            "lm_head_dx": glm.PATH_T_LMHEAD_BWD_FP32,
        }
        if entry_point in mapping:
            return mapping[entry_point]
    elif candidate == "cuda":
        if entry_point == "lm_head":
            return glm.PATH_C_LMHEAD_BLOCK
        if entry_point == "lm_head_dx":
            return glm.PATH_C_NAIVE_TREE
    raise ValueError(f"unsupported LM head path: {candidate}/{entry_point}")


def run_path_assertions(
    runtimes: Mapping[str, Glm54Runtime],
    projections: Sequence[glm.Glm54Projection],
    *,
    sm90_compiled: bool | None,
    failures: list[str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    lm_head = projections[5]
    for runtime in runtimes.values():
        for projection in projections:
            for operation in ("forward", "dx"):
                padded_values = (False,)
                if projection.name == "lm_head":
                    padded_values = (False, True)
                for padded in padded_values:
                    vocab_width = glm.GLM54_PADDED_VOCAB if padded else projection.n
                    if operation == "forward":
                        k_red, n_out = projection.k, vocab_width
                    else:
                        k_red, n_out = vocab_width, projection.k
                    info = runtime.det_gemm_path(operation, k_red, n_out)
                    expected = _design_expected_det_gemm_path(
                        runtime.name,
                        runtime.det_gemm_backend_id,
                        projection,
                        operation,
                        padded,
                    )
                    actual = str(info.get("path_id"))
                    matched = actual == expected
                    row = {
                        "kind": "det_gemm",
                        "candidate": runtime.name,
                        "projection": projection.name,
                        "operation": operation,
                        "padded_vocab": padded,
                        "k_red": k_red,
                        "n_out": n_out,
                        "expected_path": expected,
                        "actual_path": actual,
                        "matched": matched,
                        "det_gemm_backend_id": info.get("det_gemm_backend_id"),
                        "kernel_id": info.get("kernel_id"),
                        "sm90_compiled": sm90_compiled,
                        "notes": "",
                    }
                    if projection.name == "lm_head" and operation == "dx":
                        row["notes"] = (
                            "LM dX reduction K=154880/155648 exceeds the SM90 K-tree "
                            "budget -> CUDA naive scalar element-midpoint fallback"
                            if runtime.name == "cuda"
                            and runtime.det_gemm_backend_id == glm.SM90_BACKEND_ID
                            else ""
                        )
                    rows.append(row)
                    if not matched:
                        failures.append(
                            f"path assertion failed: {runtime.name} {projection.name} "
                            f"{operation} padded={padded} expected={expected} actual={actual}"
                        )
        for entry_point, operation in (
            ("lm_head", "forward"),
            ("lm_head_dx", "dx"),
            ("lm_head_fp32", "forward"),
            ("lm_head_fp32_prepared", "forward"),
        ):
            if runtime.lm_head_path is None:
                continue
            if runtime.name == "cuda" and entry_point in (
                "lm_head_fp32",
                "lm_head_fp32_prepared",
            ):
                continue
            for padded in (False, True):
                vocab_width = glm.GLM54_PADDED_VOCAB if padded else lm_head.n
                info = runtime.lm_head_path(entry_point, vocab_width, lm_head.k)
                expected = _design_expected_lm_head_path(
                    runtime.name,
                    entry_point,
                    runtime.det_gemm_backend_id,
                )
                actual = str(info.get("path_id"))
                matched = actual == expected
                if operation == "dx":
                    k_red, n_out = vocab_width, lm_head.k
                else:
                    k_red, n_out = lm_head.k, vocab_width
                row = {
                    "kind": "lm_head_op",
                    "candidate": runtime.name,
                    "projection": "lm_head",
                    "operation": operation,
                    "entry_point": entry_point,
                    "padded_vocab": padded,
                    "k_red": k_red,
                    "n_out": n_out,
                    "expected_path": expected,
                    "actual_path": actual,
                    "matched": matched,
                    "det_gemm_backend_id": info.get("det_gemm_backend_id"),
                    "kernel_id": info.get("kernel_id"),
                    "sm90_compiled": sm90_compiled,
                    "notes": (
                        "SM90LMHeadOp.backward calls _C.det_gemm_fwd directly"
                        if entry_point == "lm_head_dx" and runtime.name == "cuda"
                        else ""
                    ),
                }
                rows.append(row)
                if not matched:
                    failures.append(
                        f"LM head path assertion failed: {runtime.name} {entry_point} "
                        f"padded={padded} expected={expected} actual={actual}"
                    )
    return rows


def run_negative_controls(
    runtimes: Mapping[str, Glm54Runtime],
    *,
    device: torch.device,
    contract: Mapping[str, Any],
    backend_record: Mapping[str, Any],
    args: argparse.Namespace,
    failures: list[str],
) -> list[dict[str, Any]]:
    controls: list[dict[str, Any]] = []

    def record(name: str, passed: bool, detail: str, **extra: Any) -> None:
        row = {"name": name, "passed": bool(passed), "detail": detail}
        row.update(extra)
        controls.append(row)
        if not passed:
            failures.append(f"negative control failed: {name}: {detail}")

    # Comparator negative controls: raw bits and tolerance.
    value = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.bfloat16)
    flipped = value.clone()
    flipped.view(torch.int16)[0, 0] += 1
    record(
        "comparator_bits_equal_single_bit",
        not bits_equal(value, flipped),
        "one BF16 bit flip must be unequal",
    )
    zero = torch.zeros(2, dtype=torch.bfloat16)
    record(
        "comparator_bits_equal_signed_zero",
        not bits_equal(zero, -zero),
        "+0.0 and -0.0 must differ",
    )
    nan = torch.full((2,), float("nan"), dtype=torch.bfloat16)
    nan_bits = torch.tensor([0x7FC1, 0x7FC2], dtype=torch.uint16).view(torch.bfloat16)
    record(
        "comparator_bits_equal_nan_payload",
        bits_equal(nan, nan.clone()) and not bits_equal(nan, nan_bits),
        "identical NaN payloads compare equal; different payloads must differ",
    )
    exact = glm.compare_accuracy(
        value,
        value,
        judgment="forward_accuracy",
        tolerance_dtype="bfloat16",
        gold_name="control",
        gold_arithmetic_role="control",
        contract=contract,
    )
    perturbed = value + 1.0
    failed = glm.compare_accuracy(
        perturbed,
        value,
        judgment="forward_accuracy",
        tolerance_dtype="bfloat16",
        gold_name="control",
        gold_arithmetic_role="control",
        contract=contract,
    )
    empty = torch.empty(0, 2, dtype=torch.bfloat16)
    empty_row = glm.compare_accuracy(
        empty,
        empty,
        judgment="forward_accuracy",
        tolerance_dtype="bfloat16",
        gold_name="control",
        gold_arithmetic_role="control",
        contract=contract,
    )
    record(
        "comparator_tolerance_controls",
        bool(exact["passed"] and not failed["passed"] and not empty_row["passed"]),
        "exact passes, beyond-tolerance perturbation fails, N=0 fails",
        exact_passed=exact["passed"],
        perturbed_passed=failed["passed"],
        empty_passed=empty_row["passed"],
    )
    from rl_engine.contracts.numerical import resolve_tolerance

    tol_spec = resolve_tolerance(
        contract,
        judgment="forward_accuracy",
        op_class="reduction",
        dtype="bfloat16",
    )
    gold_one = torch.tensor([[1.0]], dtype=torch.bfloat16)
    gold_bits = gold_one.view(torch.int16).clone()
    one_ulp = (gold_bits + 1).view(torch.bfloat16)
    ulp = float((one_ulp - gold_one).float().item())
    threshold = float(tol_spec.atol + tol_spec.rtol * 1.0)
    above_steps = int(threshold // ulp) + 1
    within_steps = max(0, above_steps - 1)
    above_one = (gold_bits + above_steps).view(torch.bfloat16)
    within_one = (gold_bits + within_steps).view(torch.bfloat16)
    above_row = glm.compare_accuracy(
        above_one,
        gold_one,
        judgment="forward_accuracy",
        tolerance_dtype="bfloat16",
        gold_name="control",
        gold_arithmetic_role="control",
        contract=contract,
    )
    within_row = glm.compare_accuracy(
        within_one,
        gold_one,
        judgment="forward_accuracy",
        tolerance_dtype="bfloat16",
        gold_name="control",
        gold_arithmetic_role="control",
        contract=contract,
    )
    ulp_row = glm.compare_accuracy(
        one_ulp,
        gold_one,
        judgment="forward_accuracy",
        tolerance_dtype="bfloat16",
        gold_name="control",
        gold_arithmetic_role="control",
        contract=contract,
    )
    record(
        "comparator_tolerance_threshold_boundary",
        bool(
            not above_row["passed"]
            and within_row["passed"]
            and ulp_row["passed"]
            and not bits_equal(one_ulp, gold_one)
        ),
        (
            "perturbation just above contract tolerance fails; just within tolerance and "
            "single BF16 ULP pass tolerance while differing in raw bits"
        ),
        threshold=threshold,
        ulp=ulp,
        above_steps=above_steps,
        within_steps=within_steps,
        above_passed=above_row["passed"],
        within_passed=within_row["passed"],
        single_ulp_tolerance_passed=ulp_row["passed"],
        single_ulp_raw_bits_equal=bits_equal(one_ulp, gold_one),
    )

    # Backend env / fail-closed controls.
    with _temporary_env({"RL_KERNEL_DET_GEMM_BACKEND": "splitk"}):
        try:
            from rl_engine.backends.cuda.gemm.det_gemm import det_gemm_backend_id

            det_gemm_backend_id()
            splitk_rejected = False
            splitk_detail = "invalid backend env did not raise"
        except RuntimeError as exc:
            splitk_rejected = True
            splitk_detail = f"RuntimeError: {exc}"
    record(
        "backend_env_invalid_monkeypatch",
        splitk_rejected,
        splitk_detail,
        expected="RuntimeError for RL_KERNEL_DET_GEMM_BACKEND=splitk",
    )
    record(
        "unknown_backend_path_helper",
        _expect_raises(
            lambda: glm.cuda_det_gemm_path_id(64, 64, operation="forward", backend_id="splitk")
        ),
        "cuda_det_gemm_path_id rejects unknown backend id",
    )

    for runtime in runtimes.values():
        try:
            x_view = glm.make_glm54_rows(2, 64, seed=123, device=device)
            weight_base = glm.make_glm54_rows(64, 64, seed=124, device=device)
            buffer = torch.zeros((64, 128), dtype=torch.bfloat16, device=device)
            weight_view = buffer[:, :64]
            weight_view.copy_(weight_base)
            contig_out = runtime.forward(x_view, weight_base)
            view_out = runtime.forward(x_view, weight_view)
            raw_equal = bits_equal(contig_out, view_out)
            enforced = not (
                runtime.name == "cuda" and runtime.det_gemm_backend_id == glm.CUBLASLT_BACKEND_ID
            )
            if raw_equal or enforced:
                record(
                    f"noncontiguous_weight_raw_equal_{runtime.name}",
                    raw_equal,
                    "non-contiguous weight view matches contiguous weight raw bits",
                    enforced=enforced,
                )
            else:
                controls.append(
                    {
                        "name": f"noncontiguous_weight_raw_equal_{runtime.name}",
                        "passed": True,
                        "raw_bits_equal": False,
                        "enforced": False,
                        "limitation": (
                            "C-CUBLASLT may select a different algorithm for a "
                            "non-contiguous B layout"
                        ),
                        "detail": "recorded as C-CUBLASLT limitation",
                    }
                )
        except Exception as exc:
            record(
                f"noncontiguous_weight_raw_equal_{runtime.name}",
                False,
                f"{type(exc).__name__}: {exc}",
            )

    cuda_runtime = runtimes.get("cuda")
    if cuda_runtime is not None and device.type == "cuda" and torch.cuda.is_available():
        backend_id = cuda_runtime.det_gemm_backend_id
        if backend_id == glm.SM90_BACKEND_ID:
            x = torch.zeros((2, 64), dtype=torch.bfloat16, device=device)
            weight = torch.zeros((64, 64), dtype=torch.bfloat16, device=device)
            with _temporary_env(
                {
                    "RL_KERNEL_DET_GEMM_BACKEND": "cublaslt_nosplitk",
                    "CUBLAS_WORKSPACE_CONFIG": None,
                    "CUBLASLT_WORKSPACE_SIZE": None,
                }
            ):
                try:
                    from rl_engine.backends.cuda.gemm.det_gemm import det_gemm_linear

                    det_gemm_linear(x, weight)
                    cublas_env_rejected = False
                    cublas_env_detail = "missing startup env did not raise"
                except RuntimeError as exc:
                    cublas_env_rejected = "CUBLAS_WORKSPACE_CONFIG" in str(exc) or (
                        "CUBLASLT_WORKSPACE_SIZE" in str(exc)
                    )
                    cublas_env_detail = f"RuntimeError: {exc}"
            record(
                "cublaslt_missing_startup_env",
                cublas_env_rejected,
                cublas_env_detail,
                expected="RuntimeError requiring CUBLAS_WORKSPACE_CONFIG/CUBLASLT_WORKSPACE_SIZE",
            )
            from rl_engine.backends.cuda.gemm.det_gemm import det_gemm_linear

            out_buffer = torch.empty((2, 64), dtype=torch.bfloat16, device=device)
            try:
                det_gemm_linear(x, weight, out=out_buffer)
                out_rejected = False
                out_detail = "det_gemm_linear(out=...) did not raise on SM90"
            except RuntimeError as exc:
                out_rejected = True
                out_detail = f"RuntimeError: {exc}"
            record(
                "det_gemm_linear_out_rejected_sm90",
                out_rejected,
                out_detail,
                expected="RuntimeError: direct out requires cublaslt_nosplitk",
            )
            # Empty M=0 must return the empty shape without launching.
            empty_x = torch.empty((0, 64), dtype=torch.bfloat16, device=device)
            try:
                empty_out = det_gemm_linear(empty_x, weight)
                _synchronize(device)
                empty_ok = tuple(empty_out.shape) == (0, 64) and empty_out.dtype == torch.bfloat16
                empty_detail = f"shape={tuple(empty_out.shape)}"
            except Exception as exc:
                empty_ok = False
                empty_detail = f"{type(exc).__name__}: {exc}"
            record("cuda_empty_m_det_gemm", empty_ok, empty_detail)
            # Shape mismatch rejection.
            bad_weight = torch.zeros((64, 65), dtype=torch.bfloat16, device=device)
            try:
                det_gemm_linear(x, bad_weight)
                shape_rejected = False
                shape_detail = "K mismatch did not raise"
            except RuntimeError as exc:
                shape_rejected = True
                shape_detail = f"RuntimeError: {exc}"
            record("det_gemm_linear_k_mismatch", shape_rejected, shape_detail)
            # DetGemmOp dtype rejection.
            try:
                from rl_engine.backends.cuda.gemm.det_gemm import DetGemmOp

                op = DetGemmOp()
                x_fp32 = torch.zeros((2, 64), dtype=torch.float32, device=device)
                w_fp32 = torch.zeros((64, 64), dtype=torch.float32, device=device)
                try:
                    op(x_fp32, w_fp32)
                    dtype_rejected = False
                    dtype_detail = "DetGemmOp accepted fp32"
                except (AssertionError, TypeError, RuntimeError) as exc:
                    dtype_rejected = True
                    dtype_detail = f"{type(exc).__name__}: {exc}"
            except Exception as exc:
                dtype_rejected = False
                dtype_detail = f"DetGemmOp init failed: {type(exc).__name__}: {exc}"
            record("det_gemm_op_fp32_dtype_rejected", dtype_rejected, dtype_detail)
            # SM90LMHeadOp empty M and non-Hopper rejection is covered by CPU tests.
            from rl_engine.backends.cuda.embedding.lm_head import SM90LMHeadOp

            try:
                lm_op = SM90LMHeadOp()
                empty_hidden = torch.empty((0, 64), dtype=torch.bfloat16, device=device)
                lm_weight = torch.zeros((64, 64), dtype=torch.bfloat16, device=device)
                empty_logits = lm_op.forward(empty_hidden, lm_weight)
                _synchronize(device)
                lm_empty_ok = tuple(empty_logits.shape) == (0, 64)
                lm_empty_detail = f"shape={tuple(empty_logits.shape)}"
            except Exception as exc:
                lm_empty_ok = False
                lm_empty_detail = f"{type(exc).__name__}: {exc}"
            record("sm90_lm_head_empty_m", lm_empty_ok, lm_empty_detail)

            from rl_engine.backends.cuda.gemm.det_gemm import (
                DetGemmOp,
                det_gemm_linear_input_gradient,
            )

            op = DetGemmOp()
            dtype_ok = []
            for dtype in (torch.float32, torch.float16):
                x_d = torch.zeros((2, 64), dtype=dtype, device=device)
                w_d = torch.zeros((64, 64), dtype=dtype, device=device)
                dtype_ok.append(
                    _expect_raises(
                        lambda x_d=x_d, w_d=w_d: op(x_d, w_d),
                        (AssertionError, TypeError, RuntimeError),
                    )
                )
                dtype_ok.append(
                    _expect_raises(
                        lambda x_d=x_d, w_d=w_d: det_gemm_linear(x_d, w_d),
                        (AssertionError, TypeError, RuntimeError),
                    )
                )
            record(
                "det_gemm_linear_and_op_dtype_rejected",
                all(dtype_ok),
                "det_gemm_linear and DetGemmOp reject fp32/fp16 inputs",
            )
            x_cpu_bf16 = torch.zeros((2, 64), dtype=torch.bfloat16)
            record(
                "det_gemm_linear_cpu_cuda_mixed_rejected",
                _expect_raises(lambda: det_gemm_linear(x_cpu_bf16, weight), RuntimeError),
                "det_gemm_linear rejects CPU/CUDA mixed inputs",
            )
            bad_dy = torch.zeros((2, 63), dtype=torch.bfloat16, device=device)
            record(
                "det_gemm_input_gradient_dy_shape_mismatch",
                _expect_raises(
                    lambda: det_gemm_linear_input_gradient(bad_dy, weight), RuntimeError
                ),
                "det_gemm_linear_input_gradient rejects mismatched dY shape",
            )
            empty_dy = torch.empty((0, 64), dtype=torch.bfloat16, device=device)
            try:
                empty_grad = det_gemm_linear_input_gradient(empty_dy, weight)
                _synchronize(device)
                empty_grad_ok = tuple(empty_grad.shape) == (0, 64)
                empty_grad_detail = f"shape={tuple(empty_grad.shape)}"
            except Exception as exc:
                empty_grad_ok = False
                empty_grad_detail = f"{type(exc).__name__}: {exc}"
            record("det_gemm_empty_input_gradient", empty_grad_ok, empty_grad_detail)
            zero_dy = torch.zeros((2, 64), dtype=torch.bfloat16, device=device)
            ones_weight = torch.ones((64, 64), dtype=torch.bfloat16, device=device)
            try:
                zero_grad = det_gemm_linear_input_gradient(zero_dy, ones_weight)
                zero_grad_ok = tuple(zero_grad.shape) == (2, 64) and bool(
                    (zero_grad.float() == 0).all().item()
                )
                zero_grad_detail = f"shape={tuple(zero_grad.shape)}"
            except Exception as exc:
                zero_grad_ok = False
                zero_grad_detail = f"{type(exc).__name__}: {exc}"
            record("det_gemm_zero_input_gradient", zero_grad_ok, zero_grad_detail)

            from rl_engine.backends.cuda.embedding.lm_head import SM90LMHeadOp

            lm_weight_small = torch.zeros((64, 64), dtype=torch.bfloat16, device=device)
            lm_op_small = SM90LMHeadOp()
            hidden_cpu = torch.zeros((2, 64), dtype=torch.bfloat16)
            record(
                "sm90_lm_head_cpu_cuda_mixed_rejected",
                _expect_raises(
                    lambda: lm_op_small.forward(hidden_cpu, lm_weight_small), RuntimeError
                ),
                "SM90LMHeadOp rejects CPU/CUDA mixed inputs",
            )
            try:
                hidden_req = torch.zeros(
                    (2, 64), dtype=torch.bfloat16, device=device, requires_grad=True
                )
                logits_req = lm_op_small.forward(hidden_req, lm_weight_small)
                bad_grad = torch.zeros((2, 63), dtype=torch.bfloat16, device=device)
                dy_rejected = _expect_raises(
                    lambda: torch.autograd.grad(logits_req, hidden_req, bad_grad),
                    RuntimeError,
                )
                record(
                    "sm90_lm_head_dy_shape_mismatch",
                    dy_rejected,
                    "SM90LMHeadOp.backward rejects dY vocab shape mismatch",
                )
                hidden_zero = torch.zeros(
                    (2, 64), dtype=torch.bfloat16, device=device, requires_grad=True
                )
                logits_zero = lm_op_small.forward(hidden_zero, lm_weight_small)
                grad_zero = torch.autograd.grad(
                    logits_zero, hidden_zero, torch.zeros_like(logits_zero)
                )[0]
                zero_ok = tuple(grad_zero.shape) == (2, 64) and bool(
                    (grad_zero.float() == 0).all().item()
                )
                record(
                    "sm90_lm_head_zero_gradient",
                    zero_ok,
                    "zero upstream gradient yields zero hidden gradient "
                    f"shape={tuple(grad_zero.shape)}",
                )
                hidden_empty = torch.empty(
                    (0, 64), dtype=torch.bfloat16, device=device, requires_grad=True
                )
                logits_empty = lm_op_small.forward(hidden_empty, lm_weight_small)
                grad_empty = torch.autograd.grad(
                    logits_empty, hidden_empty, torch.zeros_like(logits_empty)
                )[0]
                empty_ok = tuple(grad_empty.shape) == (0, 64)
                record(
                    "sm90_lm_head_empty_gradient",
                    empty_ok,
                    f"empty upstream gradient preserves empty shape={tuple(grad_empty.shape)}",
                )
            except Exception as exc:
                record(
                    "sm90_lm_head_backward_edges",
                    False,
                    f"{type(exc).__name__}: {exc}",
                )
        else:
            # CUBLASLT mode: direct out must be inference-only.
            try:
                from rl_engine.backends.cuda.gemm.det_gemm import DetGemmOp

                op = DetGemmOp()
                x_req = torch.zeros(
                    (2, 64), dtype=torch.bfloat16, device=device, requires_grad=True
                )
                weight = torch.zeros((64, 64), dtype=torch.bfloat16, device=device)
                out_buffer = torch.empty((2, 64), dtype=torch.bfloat16, device=device)
                try:
                    op.linear(x_req, weight, out=out_buffer)
                    cublas_out_rejected = False
                    cublas_out_detail = "cublaslt direct out accepted requires_grad input"
                except RuntimeError as exc:
                    cublas_out_rejected = True
                    cublas_out_detail = f"RuntimeError: {exc}"
            except Exception as exc:
                cublas_out_rejected = False
                cublas_out_detail = f"{type(exc).__name__}: {exc}"
            record(
                "cublaslt_direct_out_inference_only",
                cublas_out_rejected,
                cublas_out_detail,
            )
            x = torch.zeros((2, 64), dtype=torch.bfloat16, device=device)
            weight = torch.zeros((64, 64), dtype=torch.bfloat16, device=device)
            empty_x = torch.empty((0, 64), dtype=torch.bfloat16, device=device)
            from rl_engine.backends.cuda.gemm.det_gemm import det_gemm_linear

            try:
                empty_out = det_gemm_linear(empty_x, weight)
                empty_ok = tuple(empty_out.shape) == (0, 64)
                empty_detail = f"shape={tuple(empty_out.shape)}"
            except Exception as exc:
                empty_ok = False
                empty_detail = f"{type(exc).__name__}: {exc}"
            record("cuda_empty_m_det_gemm", empty_ok, empty_detail)
            bad_weight = torch.zeros((64, 65), dtype=torch.bfloat16, device=device)
            record(
                "det_gemm_linear_k_mismatch",
                _expect_raises(lambda: det_gemm_linear(x, bad_weight)),
                "cublaslt torch.mm rejects K mismatch",
            )

    triton_runtime = runtimes.get("triton")
    if triton_runtime is not None and device.type == "cuda" and torch.cuda.is_available():
        from rl_engine.backends.shared.triton.embedding.lm_head import TritonLMHeadOp
        from rl_engine.backends.shared.triton.gemm import det_gemm as triton_det_gemm
        from rl_engine.backends.shared.triton.gemm.det_gemm import TritonDetGemmOp

        triton_op = TritonDetGemmOp()
        dtype_rejections: list[bool] = []
        for dtype in (torch.float32, torch.float16):
            x_d = torch.zeros((2, 64), dtype=dtype, device=device)
            w_d = torch.zeros((64, 64), dtype=dtype, device=device)
            dtype_rejections.append(
                _expect_raises(
                    lambda x_d=x_d, w_d=w_d: triton_op(x_d, w_d),
                    (AssertionError, TypeError, ValueError, RuntimeError),
                )
            )
            dtype_rejections.append(
                _expect_raises(
                    lambda x_d=x_d, w_d=w_d: triton_det_gemm._triton_tree_gemm(x_d, w_d),
                    (TypeError, ValueError, AssertionError, RuntimeError),
                )
            )
            dtype_rejections.append(
                _expect_raises(
                    lambda x_d=x_d, w_d=w_d: triton_runtime.forward(x_d, w_d),
                    (TypeError, ValueError, AssertionError, RuntimeError),
                )
            )
        record(
            "triton_det_gemm_dtype_rejected",
            all(dtype_rejections),
            "TritonDetGemmOp and Triton tree reject fp32/fp16 inputs",
        )
        a_bf16 = torch.zeros((2, 64), dtype=torch.bfloat16, device=device)
        b_kmismatch = torch.zeros((65, 64), dtype=torch.bfloat16, device=device)
        record(
            "triton_det_gemm_k_mismatch",
            _expect_raises(lambda: triton_det_gemm._triton_tree_gemm(a_bf16, b_kmismatch)),
            "Triton tree rejects K mismatch",
        )
        b_cuda = torch.zeros((64, 64), dtype=torch.bfloat16, device=device)
        a_cpu = torch.zeros((2, 64), dtype=torch.bfloat16)
        record(
            "triton_det_gemm_device_mismatch",
            _expect_raises(lambda: triton_det_gemm._triton_tree_gemm(a_cpu, b_cuda)),
            "Triton tree rejects CPU/CUDA mix",
        )
        # Triton empty shapes: record observed behavior only, no new promise.
        empty_x = torch.empty((0, 64), dtype=torch.bfloat16, device=device)
        weight = torch.zeros((64, 64), dtype=torch.bfloat16, device=device)
        try:
            empty_out = triton_runtime.forward(empty_x, weight)
            observed = f"returned shape={tuple(empty_out.shape)} dtype={empty_out.dtype}"
        except Exception as exc:
            observed = f"raised {type(exc).__name__}: {exc}"
        controls.append(
            {
                "name": "triton_empty_shape_observed",
                "passed": True,
                "observe_only": True,
                "detail": observed,
            }
        )
        lm_op = TritonLMHeadOp()
        hidden_fp32 = torch.zeros((2, 64), dtype=torch.float32)
        weight_fp32 = torch.zeros((64, 64), dtype=torch.float32)
        dtype_rows = []
        for method_name in ("forward", "forward_fp32"):
            method = getattr(lm_op, method_name)
            dtype_rows.append(_expect_raises(lambda m=method: m(hidden_fp32, weight_fp32)))
        dtype_rows.append(
            _expect_raises(lambda: lm_op.forward_fp32_prepared(hidden_fp32, weight_fp32.t()))
        )
        record(
            "triton_lm_head_dtype_rejected",
            all(dtype_rows),
            "forward/forward_fp32/forward_fp32_prepared reject non-BF16 inputs",
        )
        zero_dy = torch.zeros((2, 64), dtype=torch.bfloat16, device=device)
        ones_weight = torch.ones((64, 64), dtype=torch.bfloat16, device=device)
        try:
            zero_grad = triton_runtime.input_gradient(zero_dy, ones_weight)
            zero_ok = tuple(zero_grad.shape) == (2, 64) and bool(
                (zero_grad.float() == 0).all().item()
            )
            zero_detail = f"shape={tuple(zero_grad.shape)}"
        except Exception as exc:
            zero_ok = False
            zero_detail = f"{type(exc).__name__}: {exc}"
        record("triton_zero_input_gradient", zero_ok, zero_detail)

    # TritonLMHeadOp prepared-weight contract checks are CPU-safe and always run.
    from rl_engine.backends.shared.triton.embedding.lm_head import TritonLMHeadOp

    lm_op = TritonLMHeadOp()
    hidden_bf16 = torch.zeros((2, 4), dtype=torch.bfloat16)
    weight_t = torch.zeros((4, 5), dtype=torch.bfloat16)
    noncontig = torch.zeros((5, 4), dtype=torch.bfloat16).t()
    record(
        "triton_prepared_noncontiguous_rejected",
        _expect_raises(
            lambda: lm_op.forward_fp32_prepared(hidden_bf16, noncontig),
            (ValueError, RuntimeError),
        ),
        "non-contiguous prepared weight rejected",
    )
    bad_shape_weight = torch.zeros((5, 6), dtype=torch.bfloat16)
    record(
        "triton_prepared_shape_mismatch_rejected",
        _expect_raises(
            lambda: lm_op.forward_fp32_prepared(hidden_bf16, bad_shape_weight),
            (ValueError, RuntimeError),
        ),
        "shape-mismatched prepared weight rejected",
    )
    hidden_fp16 = torch.zeros((2, 4), dtype=torch.float16)
    weight_fp16 = torch.zeros((5, 4), dtype=torch.float16)
    record(
        "triton_lm_head_fp16_dtype_rejected",
        _expect_raises(lambda: lm_op.forward(hidden_fp16, weight_fp16), TypeError)
        and _expect_raises(lambda: lm_op.forward_fp32(hidden_fp16, weight_fp16), TypeError)
        and _expect_raises(
            lambda: lm_op.forward_fp32_prepared(hidden_fp16, weight_fp16.t()), TypeError
        ),
        "TritonLMHeadOp rejects fp16 inputs",
    )
    hidden_req = torch.zeros((2, 4), dtype=torch.bfloat16, requires_grad=True)
    record(
        "triton_prepared_requires_grad_rejected",
        _expect_raises(
            lambda: lm_op.forward_fp32_prepared(hidden_req, weight_t),
            (RuntimeError, ValueError),
        ),
        "prepared LM head is inference-only",
    )
    weight_req = weight_t.clone().requires_grad_(True)
    record(
        "triton_prepared_weight_requires_grad_rejected",
        _expect_raises(
            lambda: lm_op.forward_fp32_prepared(hidden_bf16, weight_req),
            (RuntimeError, ValueError),
        ),
        "prepared LM head rejects weight_t with gradients",
    )
    del args, backend_record
    return controls


def _expect_raises(
    fn: Callable[[], Any],
    exc_types: type[BaseException] | tuple[type[BaseException], ...] = Exception,
) -> bool:
    try:
        fn()
    except exc_types:
        return True
    return False


@contextmanager
def _temporary_env(updates: Mapping[str, str | None]):
    previous = {key: os.environ.get(key) for key in updates}
    try:
        for key, value in updates.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def static_not_applicable(
    runtimes: Mapping[str, Glm54Runtime],
    *,
    quick: bool,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if "cuda" in runtimes:
        rows.append(
            {
                "kind": "T5",
                "candidate": "cuda",
                "path_hint": glm.PATH_C_LMHEAD_BLOCK,
                "entry_point": "lm_head",
                "operation": "forward",
                "reason": REASON_NON_TREE_SPLIT,
            }
        )
        if runtimes["cuda"].det_gemm_backend_id == glm.CUBLASLT_BACKEND_ID:
            rows.append(
                {
                    "kind": "T5",
                    "candidate": "cuda",
                    "path_hint": glm.PATH_C_CUBLASLT,
                    "entry_point": "det_gemm",
                    "operation": "forward/dx",
                    "reason": REASON_NON_TREE_SPLIT,
                }
            )
    if "triton" in runtimes:
        rows.append(
            {
                "kind": "T5",
                "candidate": "triton",
                "path_hint": glm.PATH_T_LMHEAD_FP32,
                "entry_point": "lm_head_fp32/prepared",
                "operation": "forward",
                "reason": REASON_NON_TREE_SPLIT,
            }
        )
        rows.append(
            {
                "kind": "T5",
                "candidate": "triton",
                "path_hint": glm.PATH_T_LMHEAD_BWD_FP32,
                "entry_point": "lm_head_dx",
                "operation": "dx",
                "reason": REASON_NON_TREE_SPLIT,
            }
        )
    return rows


# --------------------------------------------------------------------------- #
# Report assembly and CLI
# --------------------------------------------------------------------------- #


def _write_report(path: str | None, report: Mapping[str, Any]) -> None:
    if path is None:
        return
    output = pathlib.Path(path)
    if output.parent and str(output.parent) not in ("", "."):
        output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")


def _print_summary(report: Mapping[str, Any], path: str | None) -> None:
    print(
        f"schema={report.get('schema_version')} quick={report.get('quick')} "
        f"overall_passed={report.get('overall_passed')} "
        f"failures={len(report.get('failures', []))} "
        f"accuracy={len(report.get('accuracy', []))} "
        f"invariance={len(report.get('invariance', []))} "
        f"lm_head={len(report.get('lm_head', []))} "
        f"negative_controls={len(report.get('negative_controls', []))}"
    )
    for failure in report.get("failures", [])[:20]:
        print(f"FAIL: {failure}")
    if len(report.get("failures", [])) > 20:
        print(f"... {len(report['failures']) - 20} more failures in JSON")
    if path:
        print(f"wrote {path}")


def _execution_device(device_probe: DeviceProbe) -> torch.device:
    del device_probe
    return torch.device("cuda")


def run_qualification(
    args: argparse.Namespace,
    *,
    environ: Mapping[str, str] | None = None,
) -> tuple[dict[str, Any], int]:
    environ = os.environ if environ is None else environ
    device_probe = collect_device_probe(args.device)
    backend_record = glm.det_gemm_backend_record()
    extension_info = collect_extension_info()
    triton_info = collect_triton_info()
    contract = load_contract()
    preflight = validate_preflight(
        args=args,
        environ=environ,
        device_probe=device_probe,
        backend_record=backend_record,
        extension_info=extension_info,
        triton_info=triton_info,
        contract=contract,
    )
    torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = False
    try:
        torch.set_float32_matmul_precision("highest")
    except Exception:
        pass
    environment = collect_environment(
        args=args,
        environ=environ,
        device_probe=device_probe,
        backend_record=backend_record,
        extension_info=extension_info,
        triton_info=triton_info,
        contract=contract,
    )
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "work_item": glm.WORK_ITEM,
        "git_commit": _git_commit(),
        "dimension_source": glm.GLM54_DIMENSION_SOURCE,
        "hw_role": "1x NVIDIA H20 96GB SM90 (CUDA first; ROCm next)",
        "quick": bool(args.quick),
        "seed": int(args.seed),
        "candidate_selection": args.candidate,
        "device": str(device_probe.requested_device),
        "environment": environment,
        "det_gemm_backend_id": backend_record.get("det_gemm_backend_id"),
        "input_distribution": dict(glm.GLM54_INPUT_DISTRIBUTION),
        "dimension_reconciliation": dict(glm.GLM54_ROW04_RECONCILIATION),
        "confirmations": [dict(item) for item in glm.DESIGN_CONFIRMATIONS],
        "lm_head_grid_limits": {
            "real_vocab": {
                "vocab": glm.GLM54_VOCAB,
                "max_m_int32_grid": (2**31 - 1) // glm.GLM54_VOCAB,
            },
            "padded_vocab": {
                "vocab": glm.GLM54_PADDED_VOCAB,
                "max_m_int32_grid": (2**31 - 1) // glm.GLM54_PADDED_VOCAB,
            },
        },
        "tolerance_resolutions": preflight["tolerance_resolutions"],
        "dimension_failures": [
            failure for failure in preflight["failures"] if failure.startswith("dimension table:")
        ],
        "backend_provenance": [],
        "accuracy": [],
        "invariance": [],
        "lm_head": [],
        "negative_controls": [],
        "path_assertions": [],
        "not_applicable": [],
        "pending": list(preflight["pending"]),
        "notes": [],
        "memory_peaks": {},
        "failures": list(preflight["failures"]),
        "overall_passed": False,
    }
    if not preflight["ok"]:
        report["overall_passed"] = False
        _write_report(args.output, report)
        _print_summary(report, args.output)
        return report, 1

    device = _execution_device(device_probe)
    arch_key = (
        f"sm{device_probe.capability[0]}{device_probe.capability[1]}"
        if device_probe.capability
        else None
    )
    failures = list(report["failures"])
    accuracy_rows: list[dict[str, Any]] = []
    invariance_rows: list[dict[str, Any]] = []
    tiling_rows: list[dict[str, Any]] = []
    lm_head_rows: list[dict[str, Any]] = []
    path_rows: list[dict[str, Any]] = []
    negative_controls: list[dict[str, Any]] = []
    not_applicable: list[dict[str, Any]] = []
    lmemory: dict[str, float | None] = {}
    selected_candidates = list(preflight["selected_candidates"])
    if not selected_candidates:
        failures.append("no candidate profile selected; refusing to report empty success")
    else:
        try:
            runtimes: dict[str, Glm54Runtime] = {}
            if "cuda" in selected_candidates:
                cuda_runtime, cuda_provenance = _make_cuda_runtime(backend_record, contract)
                runtimes["cuda"] = cuda_runtime
                report["backend_provenance"].append(cuda_provenance.to_dict())
            if "triton" in selected_candidates:
                triton_runtime, triton_provenance = _make_triton_runtime(contract)
                runtimes["triton"] = triton_runtime
                report["backend_provenance"].append(triton_provenance.to_dict())

            plan = build_qualification_plan(seed=args.seed, quick=args.quick)
            projections_by_name = dict(glm.GLM54_PROJECTIONS_BY_NAME)
            _reset_torch_peak_memory(device.type)
            with glm.strict_fp32_context(device.type):
                accuracy_rows, lm_head_rows = _execute_accuracy_cases(
                    plan,
                    runtimes,
                    projections_by_name,
                    contract=contract,
                    device=device,
                    arch_key=arch_key,
                    gold_chunk_rows=GOLD_CHUNK_ROWS,
                    failures=failures,
                    lmemory=lmemory,
                )
                invariance_rows = _execute_invariance_cases(
                    plan,
                    runtimes,
                    projections_by_name,
                    device=device,
                    failures=failures,
                    lmemory=lmemory,
                )
                tiling_rows = _execute_tiling_cases(
                    plan,
                    runtimes,
                    projections_by_name,
                    device=device,
                    failures=failures,
                    negative_controls=negative_controls,
                    not_applicable=not_applicable,
                    lmemory=lmemory,
                )
                path_rows = run_path_assertions(
                    runtimes,
                    glm.GLM54_PROJECTIONS,
                    sm90_compiled=extension_info.get("det_gemm_sm90_compiled"),
                    failures=failures,
                )
                negative_controls.extend(
                    run_negative_controls(
                        runtimes,
                        device=device,
                        contract=contract,
                        backend_record=backend_record,
                        args=args,
                        failures=failures,
                    )
                )
                not_applicable.extend(static_not_applicable(runtimes, quick=args.quick))
        except Exception as exc:  # fail closed with a recorded failure
            failures.append(f"harness setup/runtime error: {type(exc).__name__}: {exc}")
    invariance_rows.extend(tiling_rows)
    report["accuracy"] = accuracy_rows
    report["invariance"] = invariance_rows
    report["lm_head"] = lm_head_rows
    report["negative_controls"] = negative_controls
    report["path_assertions"] = path_rows
    report["not_applicable"] = not_applicable
    report["memory_peaks"] = lmemory
    report["failures"] = failures
    report["overall_passed"] = not failures
    report["notes"] = [
        "LM dX reduction K=154880 (real) / 155648 (padded) exceeds the SM90 K-tree "
        "budget (K/32 > 1024); C-SM90-TREE is not claimed for LM dX and the naive "
        "element-midpoint path is qualified separately.",
        "Triton and SM90 tree topologies are not assumed bitwise equal on non-power-of-two K.",
        "C-CUBLASLT K/reduction split positives are not applicable (non-tree).",
        "Design section 5 R1-R12 assumptions remain pending confirmation (see confirmations); "
        "R5 padded vocab 155648 and row 04 fixture reconciliation are not confirmed by this run.",
    ]
    if args.quick:
        report["notes"].append("--quick is for local debugging only and is not PR evidence.")
    _write_report(args.output, report)
    _print_summary(report, args.output)
    return report, 0 if report["overall_passed"] else 1


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=("Qualify GLM-5.4 projection GEMMs (RFC #1388 work item 13) on CUDA SM90.")
    )
    parser.add_argument("--device", default="cuda", help="CUDA device (no CPU fallback).")
    parser.add_argument(
        "--candidate",
        choices=("cuda", "triton", "both"),
        default="both",
        help="Candidate profile(s) to qualify.",
    )
    parser.add_argument("--output", default=None, help="Optional JSON evidence output path.")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Local debugging subset only; never valid as PR evidence.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    _, exit_code = run_qualification(args)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
