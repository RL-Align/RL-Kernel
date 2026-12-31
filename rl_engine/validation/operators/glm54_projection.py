# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""GLM-5.4 projection GEMM qualification constants, inputs, and gold selection.

RFC #1388 work item 13 (WS1 P1, CUDA first / ROCm next).  The six GLM-5.4
projections are pinned from RFC #1388 section 2 and the Miles snapshot
``96842d30a508c2afd5846a1f8bc94f969e3c0eac`` (``scripts/models/glm5.4-754B.py``);
the shapes were reconciled against RFC #1388 row 04 ``capacity_and_fixture``
(q_a ``[2048, 6144]``, q_b ``[16384, 2048]``, kv_a ``[576, 6144]``,
kv_b ``[28672, 512]``, o_proj ``[6144, 16384]``, lm_head ``[154880, 6144]``,
hidden 6144, vocab 154880).  Padded vocab 155648 remains the value from row 28's
existing description and is tracked as a pending confirmation (design section 5
R5).

This module is intentionally importable on a CPU-only host: it only imports
``torch`` and the lightweight reference modules.
"""

from __future__ import annotations

import functools
import os
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable

import torch

from rl_engine.validation.common.batch_invariance import bits_equal

# --------------------------------------------------------------------------- #
# Pinned GLM-5.4 dimensions and projection table
# --------------------------------------------------------------------------- #

GLM54_HIDDEN = 6144
GLM54_HEADS = 64
GLM54_Q_LORA_RANK = 2048
GLM54_KV_LORA_RANK = 512
GLM54_QK_HEAD_DIM = 192
GLM54_QK_ROPE_DIM = 64
GLM54_V_HEAD_DIM = 256
GLM54_VOCAB = 154_880
GLM54_PADDED_VOCAB = 155_648
GLM54_LORA_RANK = 16
GLM54_LORA_ALPHA = 32

GLM54_WEIGHT_INIT_RANGE = 0.02
GLM54_DIMENSION_SOURCE = (
    "Miles snapshot 96842d30a508c2afd5846a1f8bc94f969e3c0eac "
    "scripts/models/glm5.4-754B.py + RFC #1388 section 2 (pinned frozen design); "
    "row 04 capacity_and_fixture reconciliation and padded vocab 155648 remain "
    "pending confirmation (R5)"
)
WORK_ITEM = "rfc1388-13"

# Path IDs from the frozen design section 2.4.
PATH_C_SM90_TREE = "C-SM90-TREE"
PATH_C_NAIVE_TREE = "C-NAIVE-TREE"
PATH_T_TREE = "T-TREE"
PATH_C_LMHEAD_BLOCK = "C-LMHEAD-BLOCK"
PATH_T_LMHEAD_FP32 = "T-LMHEAD-FP32"
PATH_T_LMHEAD_BWD_FP32 = "T-LMHEAD-BWD-FP32"
PATH_C_CUBLASLT = "C-CUBLASLT"
ALL_PATH_IDS = (
    PATH_C_SM90_TREE,
    PATH_C_NAIVE_TREE,
    PATH_T_TREE,
    PATH_C_LMHEAD_BLOCK,
    PATH_T_LMHEAD_FP32,
    PATH_T_LMHEAD_BWD_FP32,
    PATH_C_CUBLASLT,
)

SM90_BACKEND_ID = "rlkernel.det_gemm.sm90.v1"
CUBLASLT_BACKEND_ID = "rlkernel.det_gemm.cublaslt_nosplitk.v1"
TRITON_TREE_KERNEL_ID = "rl_engine.backends.shared.triton.gemm.det_gemm._triton_gemm"


@dataclass(frozen=True)
class Glm54Projection:
    """One pinned GLM-5.4 projection contract.

    ``k`` is the input width (forward reduction dimension); ``n`` is the
    output width (weight rows / real vocab for ``lm_head``).  Weights use the
    native HF/Megatron ``[N, K]`` layout with no bias.  ``dx`` has shape
    ``[M, K]`` and reduces over the output width ``N``.
    """

    name: str
    k: int
    n: int
    lora_target: bool
    frozen: bool
    notes: str
    padded_vocab: bool = False
    bias: bool = False
    padded_n: int | None = None

    @property
    def weight_shape(self) -> tuple[int, int]:
        return (self.n, self.k)

    def input_shape(self, m: int) -> tuple[int, int]:
        return (m, self.k)

    def output_shape(self, m: int, *, padded_vocab: bool = False) -> tuple[int, int]:
        return (m, self.padded_output_width() if padded_vocab else self.n)

    def dx_shape(self, m: int) -> tuple[int, int]:
        return (m, self.k)

    def padded_output_width(self) -> int:
        if not self.padded_vocab:
            raise ValueError(f"projection {self.name!r} has no padded vocab variant")
        if self.padded_n is not None:
            return self.padded_n
        return GLM54_PADDED_VOCAB


GLM54_PROJECTIONS: tuple[Glm54Projection, ...] = (
    Glm54Projection(
        name="q_a",
        k=GLM54_HIDDEN,
        n=GLM54_Q_LORA_RANK,
        lora_target=True,
        frozen=False,
        notes="P1 Q-A linear_q_down_proj / q_a_proj [2048, 6144]",
    ),
    Glm54Projection(
        name="q_b",
        k=GLM54_Q_LORA_RANK,
        n=GLM54_HEADS * (GLM54_QK_HEAD_DIM + GLM54_QK_ROPE_DIM),
        lora_target=True,
        frozen=False,
        notes="P2 Q-B linear_q_up_proj / q_b_proj [16384, 2048]; 64*(192+64)",
    ),
    Glm54Projection(
        name="kv_a",
        k=GLM54_HIDDEN,
        n=GLM54_KV_LORA_RANK + GLM54_QK_ROPE_DIM,
        lora_target=True,
        frozen=False,
        notes="P3 KV-A linear_kv_down_proj / kv_a_proj_with_mqa [576, 6144]; 512+64",
    ),
    Glm54Projection(
        name="kv_b",
        k=GLM54_KV_LORA_RANK,
        n=GLM54_HEADS * (GLM54_QK_HEAD_DIM + GLM54_V_HEAD_DIM),
        lora_target=False,
        frozen=True,
        notes="P4 KV-B linear_kv_up_proj / kv_b_proj [28672, 512]; 64*(192+256)",
    ),
    Glm54Projection(
        name="o_proj",
        k=GLM54_HEADS * GLM54_V_HEAD_DIM,
        n=GLM54_HIDDEN,
        lora_target=True,
        frozen=False,
        notes="P5 O linear_proj / o_proj [6144, 16384]; 64*256",
    ),
    Glm54Projection(
        name="lm_head",
        k=GLM54_HIDDEN,
        n=GLM54_VOCAB,
        lora_target=False,
        frozen=True,
        notes="P6 LM lm_head / output_layer [154880, 6144]; untied, padded 155648",
        padded_vocab=True,
        padded_n=GLM54_PADDED_VOCAB,
    ),
)
GLM54_PROJECTIONS_BY_NAME: dict[str, Glm54Projection] = {
    projection.name: projection for projection in GLM54_PROJECTIONS
}

# --------------------------------------------------------------------------- #
# Test matrix constants (frozen design section 4.4)
# --------------------------------------------------------------------------- #

M_DECODE_ROWS = (1, 2, 8, 16, 31, 32, 64, 127, 128, 129)
M_PREFILL_ROWS = (256, 512, 1024, 2048, 4096)
BOUNDARY_M = (1, 8, 129)
BOUNDARY_SECOND_SEED = 20261224

ACCURACY_M_P1_P5 = (1, 8, 64, 129, 256, 1024)
ACCURACY_M_P6_CUDA_FWD = (1, 8, 64, 256, 512)
ACCURACY_M_P6_CUDA_DX = (1, 8, 64, 256)
ACCURACY_M_P6_TRITON = (1, 8, 32, 64)
ACCURACY_M_LMHEAD_SM90 = (1, 8, 64, 256)
ACCURACY_M_TRITON_LMHEAD_BF16 = (1, 8, 32, 64)
ACCURACY_M_TRITON_LMHEAD_FP32 = (1, 8, 64, 256)
ACCURACY_M_TRITON_LMHEAD_DX = (1, 8, 64, 256)

ROW_INVARIANCE_M_P1_P5 = M_DECODE_ROWS + M_PREFILL_ROWS
ROW_INVARIANCE_M_P6_CUDA_FWD = M_DECODE_ROWS + M_PREFILL_ROWS
ROW_INVARIANCE_M_P6_CUDA_DX = M_DECODE_ROWS + (256,)
ROW_INVARIANCE_M_LM_SM90 = M_DECODE_ROWS + (256,)
ROW_INVARIANCE_M_TRITON = (1, 2, 8, 16, 31, 32, 64)

CHUNK_REORDER_M_P1_P5 = (257, 1024)
CHUNK_REORDER_M_P6_CUDA_FWD = (257, 1024)
CHUNK_REORDER_M_P6_CUDA_DX = (64, 257)
CHUNK_REORDER_M_LM_HEAD = (64, 257)
CHUNK_REORDER_M_TRITON = (32, 64)
RESTRIDE_REPEAT_M = (64,)
SPECIAL_VALUES_M = 5
SPECIAL_VALUES_K = 64
SPECIAL_VALUES_N = 64

T1_M_P1_P5 = (1, 8, 64, 256)
T1_M_P6_LM = (1, 8, 64)
T2_LEAF_CONFIGS = (
    (16, 32, 1, False),
    (32, 128, 2, True),
    (64, 64, 4, False),
    (128, 64, 2, True),
)
T2_RAGGED_M_N = (3, 37)
T2_REGULAR_M_N = (4, 128)
T2_LEAF_K_SET = (512, 576, 2048, 6144, 16384, 28672, 154880)
T3_LM_M = 2
T3_O_M = 64
T4_M_P1_P5 = (1, 8, 64)
T4_M_LM_HEAD = (1, 8)
T4_FORWARD_N_SPLIT_PARTS = (2, 4)
T4_DX_HIDDEN_SPLIT_PARTS = (2, 4)
T5_M_FORWARD_P1_P5 = (1, 8, 64)
T5_M_FORWARD_P6 = (1, 8)
T5_M_DX_LM_NAIVE = (1, 8, 32)
T5_M_DX_OTHER = (1, 8, 64)
T5_TP_SIZES = (2, 4, 8)

GLM54_INPUT_DISTRIBUTION = {
    "x": "N(0,1) -> bfloat16",
    "weight": "N(0,0.02) -> bfloat16",
    "dy": "N(0,1) -> bfloat16",
    "generator": (
        "torch.randn float32 * scale on target device -> bfloat16; "
        "seed offsets x=seed, weight=seed+1, dy=seed+2"
    ),
    "boundary_second_seed": BOUNDARY_SECOND_SEED,
    "padded_vocab": (
        "real weight rows / dy columns use the same generators as the unpadded "
        "inputs; padding weight rows and dy padding columns are zero"
    ),
}

GLM54_ROW04_RECONCILIATION = {
    "status": "pending_confirmation",
    "reference": (
        "read-only check of sibling worktree rlk-1388-04-capacity-fixture "
        "design doc (RFC #1388 row 04)"
    ),
    "observed_head": "0192520484a2f3cd93f08b8aad48fbe6c1dd00ce",
    "observed_design_sha256": ("0b3932f936c454b1d991e42e38e37016524f4d776d1a3de81ad5d1345265a4c2"),
    "observed_on": "2026-12-24",
    "fixture_artifact": (
        "no committed fixture artifact at check; row 04 implementation in progress"
    ),
    "observed_shapes": {
        "hidden_size": 6144,
        "vocab_size": 154880,
        "q_a_proj": [2048, 6144],
        "q_b_proj": [16384, 2048],
        "kv_a_proj_with_mqa": [576, 6144],
        "kv_b_proj": [28672, 512],
        "o_proj": [6144, 16384],
        "lm_head": [154880, 6144],
    },
    "padded_vocab_155648": (
        "not found in the row 04 design/implementation at check; pending R5 (row 04/28)"
    ),
}

DESIGN_CONFIRMATIONS = (
    {
        "id": "R1",
        "status": "pending_confirmation",
        "assumption": (
            "Per-path same-topology gold (SM90 leaf-space vs Triton/CUDA-naive "
            "element-midpoint); no cross-backend bitwise equality claim"
        ),
    },
    {
        "id": "R2",
        "status": "pending_confirmation",
        "assumption": (
            "LM dX K=154880/155648 is qualified on the deterministic CUDA naive "
            "element-midpoint fallback; SM90 fast path is not claimed"
        ),
    },
    {
        "id": "R3",
        "status": "pending_confirmation",
        "assumption": (
            "WS1 contract tolerances + same-path tree gold + FP32 diagnostics + "
            "raw-bit bits_equal; standard/contract unchanged"
        ),
    },
    {
        "id": "R4",
        "status": "pending_confirmation",
        "assumption": ("SM90LMHeadOp, TritonLMHeadOp and det_gemm_linear LM paths all covered"),
    },
    {
        "id": "R5",
        "status": "pending_confirmation",
        "assumption": (
            "Real vocab 154880 and projection shapes pinned from RFC #1388 section 2/"
            "Miles snapshot; padded vocab 155648 pending row 04/28 reconciliation"
        ),
    },
    {
        "id": "R6",
        "status": "pending_confirmation",
        "assumption": (
            "LoRA rank 16/alpha 32 adapter arithmetic and dA/dB gradients are out of scope (row 27)"
        ),
    },
    {
        "id": "R7",
        "status": "pending_confirmation",
        "assumption": (
            "cublaslt_nosplitk optional T7 path is wired in its own subprocess; not "
            "part of main evidence unless run"
        ),
    },
    {
        "id": "R8",
        "status": "pending_confirmation",
        "assumption": (
            "H20 SM90 host/extension availability must be verified on target hardware; "
            "CPU tests are not GPU evidence"
        ),
    },
    {
        "id": "R9",
        "status": "pending_confirmation",
        "assumption": (
            "LM accuracy uses small-M subsets with row-chunked gold; row invariance covers larger M"
        ),
    },
    {
        "id": "R10",
        "status": "pending_confirmation",
        "assumption": (
            "SM90 tile size has no runtime knob; tiling coverage uses Triton leaf "
            "configs/fused, M chunking, N column splits, K/N split policies, naive "
            "fallback and optional cublaslt"
        ),
    },
    {
        "id": "R11",
        "status": "pending_confirmation",
        "assumption": (
            "Synthetic inputs x~N(0,1), W~N(0,0.02), dY~N(0,1) BF16; reconcile with "
            "the row 04 fixture if it defines another distribution"
        ),
    },
    {
        "id": "R12",
        "status": "pending_confirmation",
        "assumption": (
            "Local implementation/commit only; no push/PR/GitHub actions; row 04 dependency noted"
        ),
    },
)

# 8-way merge-order negative control: balanced = 1.0078125, left-fold = 1.0.
LEFT_FOLD_NEGATIVE_PARTIALS = (
    1.0,
    0.00390625,
    0.00390625,
    0.00390625,
    0.0,
    0.0,
    0.0,
    0.0,
)


def validate_projection_dimensions(
    projections: Sequence[Glm54Projection] = GLM54_PROJECTIONS,
) -> list[str]:
    """Return dimension-table inconsistencies; an empty list means valid."""

    failures: list[str] = []
    if len(projections) != len(GLM54_PROJECTIONS):
        failures.append(
            f"projection table must contain {len(GLM54_PROJECTIONS)} entries, "
            f"got {len(projections)}"
        )
    names = [projection.name for projection in projections]
    if len(set(names)) != len(names):
        failures.append(f"duplicate projection names: {names}")
    expected_names = [projection.name for projection in GLM54_PROJECTIONS]
    if names != expected_names:
        failures.append(f"projection order/names {names} != {expected_names}")

    by_name = {projection.name: projection for projection in projections}
    expected_shapes = {
        "q_a": (GLM54_HIDDEN, GLM54_Q_LORA_RANK),
        "q_b": (GLM54_Q_LORA_RANK, GLM54_HEADS * (GLM54_QK_HEAD_DIM + GLM54_QK_ROPE_DIM)),
        "kv_a": (GLM54_HIDDEN, GLM54_KV_LORA_RANK + GLM54_QK_ROPE_DIM),
        "kv_b": (GLM54_KV_LORA_RANK, GLM54_HEADS * (GLM54_QK_HEAD_DIM + GLM54_V_HEAD_DIM)),
        "o_proj": (GLM54_HEADS * GLM54_V_HEAD_DIM, GLM54_HIDDEN),
        "lm_head": (GLM54_HIDDEN, GLM54_VOCAB),
    }
    for name, (k, n) in expected_shapes.items():
        projection = by_name.get(name)
        if projection is None:
            failures.append(f"missing projection {name}")
            continue
        if (projection.k, projection.n) != (k, n):
            failures.append(
                f"projection {name} (k, n)=({projection.k}, {projection.n}) != ({k}, {n})"
            )
        if projection.k <= 0 or projection.n <= 0:
            failures.append(f"projection {name} must have positive k/n")
        if projection.k % 32 != 0:
            failures.append(f"projection {name} K={projection.k} is not 32-aligned")
        if projection.n % 64 != 0:
            failures.append(f"projection {name} N={projection.n} is not 64-aligned")
        if projection.bias:
            failures.append(f"projection {name} must not have bias")
        if name == "lm_head":
            if not projection.padded_vocab:
                failures.append("lm_head must declare the padded_vocab variant")
            elif projection.padded_output_width() != GLM54_PADDED_VOCAB:
                failures.append(
                    f"lm_head padded width {projection.padded_output_width()} != "
                    f"{GLM54_PADDED_VOCAB}"
                )
        elif projection.padded_vocab:
            failures.append(f"projection {name} must not declare padded_vocab")

    lora_targets = {projection.name for projection in projections if projection.lora_target}
    frozen_names = {projection.name for projection in projections if projection.frozen}
    if lora_targets != {"q_a", "q_b", "kv_a", "o_proj"}:
        failures.append(f"unexpected LoRA targets: {sorted(lora_targets)}")
    if frozen_names != {"kv_b", "lm_head"}:
        failures.append(f"unexpected frozen projections: {sorted(frozen_names)}")

    pinned_literals = (
        ("GLM54_HIDDEN", GLM54_HIDDEN, 6144),
        ("GLM54_HEADS", GLM54_HEADS, 64),
        ("GLM54_Q_LORA_RANK", GLM54_Q_LORA_RANK, 2048),
        ("GLM54_KV_LORA_RANK", GLM54_KV_LORA_RANK, 512),
        ("GLM54_QK_HEAD_DIM", GLM54_QK_HEAD_DIM, 192),
        ("GLM54_QK_ROPE_DIM", GLM54_QK_ROPE_DIM, 64),
        ("GLM54_V_HEAD_DIM", GLM54_V_HEAD_DIM, 256),
        ("GLM54_VOCAB", GLM54_VOCAB, 154880),
        ("GLM54_PADDED_VOCAB", GLM54_PADDED_VOCAB, 155648),
        ("GLM54_LORA_RANK", GLM54_LORA_RANK, 16),
        ("GLM54_LORA_ALPHA", GLM54_LORA_ALPHA, 32),
    )
    for label, actual, expected in pinned_literals:
        if actual != expected:
            failures.append(f"{label} expected {expected}, got {actual}")
    if GLM54_HEADS != 64:
        failures.append(f"GLM54_HEADS expected 64, got {GLM54_HEADS}")
    if GLM54_QK_HEAD_DIM + GLM54_QK_ROPE_DIM != 256:
        failures.append("QK head dim + rope dim must equal 256")
    if GLM54_QK_HEAD_DIM + GLM54_V_HEAD_DIM != 448:
        failures.append("QK nope + V head dim must equal 448 (28672 = 64*448)")
    if GLM54_KV_LORA_RANK + GLM54_QK_ROPE_DIM != 576:
        failures.append("KV latent + rope dim must equal 576")
    if GLM54_HEADS * GLM54_V_HEAD_DIM != 16384:
        failures.append("O input width must equal 64*256 = 16384")
    if GLM54_PADDED_VOCAB <= GLM54_VOCAB:
        failures.append("padded vocab must exceed real vocab")
    if (GLM54_PADDED_VOCAB - GLM54_VOCAB) % 64 != 0:
        failures.append("padded vocab difference must be 64-aligned")
    if GLM54_PADDED_VOCAB % 64 != 0:
        failures.append("padded vocab must be 64-aligned")
    if GLM54_VOCAB % 64 != 0:
        failures.append("real vocab must be 64-aligned")

    for label, values in (
        ("M_DECODE_ROWS", M_DECODE_ROWS),
        ("M_PREFILL_ROWS", M_PREFILL_ROWS),
        ("ACCURACY_M_P1_P5", ACCURACY_M_P1_P5),
        ("ROW_INVARIANCE_M_P1_P5", ROW_INVARIANCE_M_P1_P5),
    ):
        if not values or any(m <= 0 for m in values):
            failures.append(f"{label} must contain positive row counts")
        if list(values) != sorted(set(values)):
            failures.append(f"{label} must be sorted and unique")
    if list(M_DECODE_ROWS + M_PREFILL_ROWS) != sorted(set(M_DECODE_ROWS + M_PREFILL_ROWS)):
        failures.append("decode/prefill rows must be disjoint and sorted")
    return failures


# --------------------------------------------------------------------------- #
# Path / topology helpers
# --------------------------------------------------------------------------- #

_TREE_LEAF_WIDTH = 32
_SM90_N_TILE = 64
_SM90_TREE_DEPTH = 10


def sm90_tree_path_applicable(k_red: int, n_out: int, *, sm_major: int = 9) -> bool:
    """Whether the CUDA kernel selects the SM90 leaf-space TMA tree path."""

    return (
        sm_major >= 9
        and k_red > 0
        and n_out > 0
        and k_red % _TREE_LEAF_WIDTH == 0
        and n_out % _SM90_N_TILE == 0
        and k_red // _TREE_LEAF_WIDTH <= (1 << _SM90_TREE_DEPTH)
    )


def cuda_det_gemm_path_id(
    k_red: int,
    n_out: int,
    *,
    operation: str,
    backend_id: str,
    sm_major: int = 9,
) -> str:
    """Predict the CUDA det_gemm path ID from shape and selected strict backend."""

    if operation not in ("forward", "dx"):
        raise ValueError(f"unsupported operation {operation!r}")
    if backend_id == CUBLASLT_BACKEND_ID:
        return PATH_C_CUBLASLT
    if backend_id != SM90_BACKEND_ID:
        raise ValueError(f"unknown CUDA det_gemm backend id {backend_id!r}")
    if sm90_tree_path_applicable(k_red, n_out, sm_major=sm_major):
        return PATH_C_SM90_TREE
    return PATH_C_NAIVE_TREE


def lm_head_op_path_id(
    candidate: str,
    entry_point: str,
    *,
    vocab: int,
    hidden: int,
    cuda_backend_id: str | None = None,
) -> str:
    """Predict the path ID for an ``lm_head`` operator entry point."""

    if candidate == "cuda":
        if entry_point == "lm_head":
            return PATH_C_LMHEAD_BLOCK
        if entry_point == "lm_head_dx":
            # SM90LMHeadOp.backward always calls _C.det_gemm_fwd directly.
            del cuda_backend_id
            return cuda_det_gemm_path_id(
                vocab,
                hidden,
                operation="dx",
                backend_id=SM90_BACKEND_ID,
            )
    elif candidate == "triton":
        mapping = {
            "lm_head": PATH_T_TREE,
            "lm_head_fp32": PATH_T_LMHEAD_FP32,
            "lm_head_fp32_prepared": PATH_T_LMHEAD_FP32,
            "lm_head_dx": PATH_T_LMHEAD_BWD_FP32,
        }
        if entry_point in mapping:
            return mapping[entry_point]
    raise ValueError(f"unsupported lm_head path: candidate={candidate!r} entry={entry_point!r}")


def sm90_forward_split_applicable(k_red: int, n_out: int, tp: int, *, sm_major: int = 9) -> bool:
    """Tree-aligned SM90 forward K-split path stays on C-SM90-TREE."""

    if tp not in (2, 4, 8) or k_red % tp != 0:
        return False
    return sm90_tree_path_applicable(k_red, n_out, sm_major=sm_major) and (
        sm90_tree_path_applicable(k_red // tp, n_out, sm_major=sm_major)
    )


def sm90_dx_split_applicable(n_out: int, k_in: int, tp: int, *, sm_major: int = 9) -> bool:
    """Tree-aligned SM90 dX N-split path stays on C-SM90-TREE."""

    if tp not in (2, 4, 8) or n_out % tp != 0:
        return False
    return sm90_tree_path_applicable(n_out, k_in, sm_major=sm_major) and (
        sm90_tree_path_applicable(n_out // tp, k_in, sm_major=sm_major)
    )


@functools.lru_cache(maxsize=None)
def _element_leaf_bounds(k_size: int) -> frozenset[int]:
    from rl_engine.reference.gemm.det_gemm import element_split_leaf_ranges

    bounds = {0}
    for start, end in element_split_leaf_ranges(k_size):
        bounds.add(start)
        bounds.add(end)
    return frozenset(bounds)


def element_tree_split_aligned(k_red: int, tp: int) -> bool:
    """Whether K/tp boundaries are nodes of the element-midpoint tree.

    All tp shards must line up with the full tree's leaves and hierarchy; for
    example K=64, tp=4 splits at 16 inside a 32-wide leaf and is not aligned.
    """

    if tp not in (2, 4, 8) or k_red <= 0 or k_red % tp != 0:
        return False
    width = k_red // tp
    full_bounds = _element_leaf_bounds(k_red)
    part_bounds = _element_leaf_bounds(width)
    for shard in range(tp):
        base = shard * width
        if any((base + offset) not in full_bounds for offset in part_bounds):
            return False
        for full_bound in full_bounds:
            if base <= full_bound <= base + width and (full_bound - base) not in part_bounds:
                return False
    return True


def triton_tree_split_applicable(k_red: int, tp: int) -> bool:
    """Element-midpoint tree split at K/tp lands on tree node boundaries."""

    return element_tree_split_aligned(k_red, tp)


def naive_dx_split_applicable(
    k_red: int,
    n_out: int,
    tp: int,
    *,
    sm_major: int = 9,
) -> bool:
    """C-NAIVE-TREE dX N-split keeps both full and partial on the naive path."""

    if not triton_tree_split_applicable(k_red, tp):
        return False
    if sm90_tree_path_applicable(k_red, n_out, sm_major=sm_major):
        return False
    return not sm90_tree_path_applicable(k_red // tp, n_out, sm_major=sm_major)


# --------------------------------------------------------------------------- #
# Input construction and split helpers
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Glm54Inputs:
    x: torch.Tensor
    weight: torch.Tensor
    dy: torch.Tensor | None = None


def _resolve_projection(projection: Glm54Projection | str) -> Glm54Projection:
    if isinstance(projection, Glm54Projection):
        return projection
    try:
        return GLM54_PROJECTIONS_BY_NAME[projection]
    except KeyError:
        raise ValueError(f"unknown GLM-5.4 projection {projection!r}") from None


def make_glm54_rows(
    m: int,
    width: int,
    *,
    seed: int = 123,
    device: torch.device | str = "cpu",
    scale: float = 1.0,
) -> torch.Tensor:
    """BF16 random rows used for row-wise invariance cases."""

    if m <= 0 or width <= 0:
        raise ValueError(f"invalid row shape m={m}, width={width}")
    resolved_device = torch.device(device)
    generator = torch.Generator(device=resolved_device)
    generator.manual_seed(seed)
    values = torch.randn(
        (m, width),
        generator=generator,
        device=resolved_device,
        dtype=torch.float32,
    )
    return (values * scale).to(torch.bfloat16)


def make_glm54_inputs(
    projection: Glm54Projection | str,
    m: int,
    *,
    seed: int = 123,
    device: torch.device | str = "cpu",
    padded_vocab: bool = False,
    k: int | None = None,
    n: int | None = None,
    include_dy: bool = True,
    x_scale: float = 1.0,
    weight_scale: float = GLM54_WEIGHT_INIT_RANGE,
    dy_scale: float = 1.0,
) -> Glm54Inputs:
    """Build same-source BF16 projection inputs for candidate and gold.

    ``weight`` is the native ``[N, K]`` projection weight.  When
    ``padded_vocab=True`` the real rows/columns come from the same generators
    as the unpadded call, and the padding weight rows and ``dy`` padding
    columns are zero (matching the row 28 masking boundary).  ``k``/``n``
    optionally override the input width/output width for synthetic harness
    tests or shard shapes.
    """

    resolved = _resolve_projection(projection)
    if m < 0:
        raise ValueError(f"m must be non-negative, got {m}")
    device_obj = torch.device(device)

    def random_tensor(shape: tuple[int, ...], offset: int, scale: float) -> torch.Tensor:
        generator = torch.Generator(device=device_obj)
        generator.manual_seed(seed + offset)
        values = torch.randn(shape, generator=generator, device=device_obj, dtype=torch.float32)
        return (values * scale).to(torch.bfloat16)

    input_width = resolved.k if k is None else int(k)
    if input_width <= 0:
        raise ValueError(f"input width must be positive, got {input_width}")
    real_n = resolved.n
    if padded_vocab:
        if n is None:
            if resolved.padded_vocab:
                output_n = resolved.padded_output_width()
            else:
                raise ValueError(f"projection {resolved.name!r} has no padded vocab default")
        else:
            output_n = int(n)
        if output_n < real_n:
            raise ValueError(f"padded output width {output_n} < real width {real_n}")
    else:
        output_n = real_n if n is None else int(n)
        if output_n <= 0:
            raise ValueError(f"output width must be positive, got {output_n}")

    x = random_tensor((m, input_width), 0, x_scale)
    dy: torch.Tensor | None = None
    if padded_vocab:
        real_weight = random_tensor((real_n, input_width), 1, weight_scale)
        weight = torch.zeros((output_n, input_width), dtype=torch.bfloat16, device=device_obj)
        weight[:real_n].copy_(real_weight)
        if include_dy:
            real_dy = random_tensor((m, real_n), 2, dy_scale)
            dy = torch.zeros((m, output_n), dtype=torch.bfloat16, device=device_obj)
            dy[:, :real_n].copy_(real_dy)
    else:
        weight = random_tensor((output_n, input_width), 1, weight_scale)
        if include_dy:
            dy = random_tensor((m, output_n), 2, dy_scale)
    return Glm54Inputs(x=x, weight=weight, dy=dy)


def aligned_split_lengths(total: int, parts: int, *, alignment: int = 64) -> tuple[int, ...]:
    """Split ``total`` into ``parts`` positive shards aligned to ``alignment``.

    Remainder blocks go to the trailing shards, matching the pinned design
    examples: KV-A N=576 -> 2 parts ``(256, 320)`` and 4 parts
    ``(128, 128, 128, 192)``; LM real 154880 -> 4 parts ``38720`` each;
    padded 155648 -> 4 parts ``38912`` each.
    """

    if parts <= 0 or total <= 0 or alignment <= 0:
        raise ValueError(f"invalid split request total={total}, parts={parts}, align={alignment}")
    if total % alignment != 0:
        raise ValueError(f"total {total} is not {alignment}-aligned")
    units = total // alignment
    if units < parts:
        raise ValueError(f"cannot split {total} into {parts} {alignment}-aligned shards")
    base, remainder = divmod(units, parts)
    lengths = [base] * parts
    for index in range(parts - remainder, parts):
        lengths[index] += 1
    return tuple(length * alignment for length in lengths)


def equal_split_lengths(total: int, parts: int) -> tuple[int, ...]:
    if parts <= 0 or total <= 0 or total % parts != 0:
        raise ValueError(f"cannot equally split {total} into {parts} parts")
    return tuple(total // parts for _ in range(parts))


def split_ranges(lengths: Sequence[int]) -> tuple[tuple[int, int], ...]:
    ranges: list[tuple[int, int]] = []
    start = 0
    for length in lengths:
        if length <= 0:
            raise ValueError(f"split lengths must be positive, got {tuple(lengths)}")
        ranges.append((start, start + length))
        start += length
    return tuple(ranges)


def tree_add(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """BF16 tree node add: FP32 add followed by one round-to-nearest-even."""

    if left.shape != right.shape:
        raise ValueError(f"tree_add shape mismatch: {tuple(left.shape)} vs {tuple(right.shape)}")
    if left.dtype != right.dtype:
        raise ValueError(f"tree_add dtype mismatch: {left.dtype} vs {right.dtype}")
    return (left.float() + right.float()).to(left.dtype)


def balanced_tree_sum(parts: Sequence[torch.Tensor]) -> torch.Tensor:
    """Merge partials with the balanced binary tree order used by tree paths."""

    if not parts:
        raise ValueError("balanced_tree_sum requires at least one partial")
    level = list(parts)
    while len(level) > 1:
        if len(level) % 2 != 0:
            raise ValueError("balanced_tree_sum requires a power-of-two number of partials")
        level = [tree_add(level[i], level[i + 1]) for i in range(0, len(level), 2)]
    return level[0]


def left_fold_sum(parts: Sequence[torch.Tensor]) -> torch.Tensor:
    """Left-fold merge order used only as a negative control."""

    if not parts:
        raise ValueError("left_fold_sum requires at least one partial")
    accumulator = parts[0]
    for part in parts[1:]:
        accumulator = tree_add(accumulator, part)
    return accumulator


def left_fold_negative_partials(
    shape: tuple[int, ...],
    *,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, ...]:
    """Preconstructed 8-way BF16 partials whose balanced/left-fold bits differ."""

    device_obj = torch.device(device)
    return tuple(
        torch.full(shape, value, dtype=torch.bfloat16, device=device_obj)
        for value in LEFT_FOLD_NEGATIVE_PARTIALS
    )


def triton_rows_per_chunk(k_size: int, n_size: int) -> int:
    """Rows per chunk the Triton tree uses when its workspace cap is exceeded."""

    from rl_engine.backends.shared.triton.gemm.det_gemm import (
        _MAX_TREE_WORKSPACE_ELEMENTS,
        _build_tree_plan,
    )

    node_count = _build_tree_plan(k_size).node_count
    return max(1, _MAX_TREE_WORKSPACE_ELEMENTS // (node_count * n_size))


# --------------------------------------------------------------------------- #
# Strict FP32 reference helpers
# --------------------------------------------------------------------------- #


@contextmanager
def strict_fp32_context(device_type: str = "cpu") -> Iterator[None]:
    """Disable TF32 and autocast, restoring the ambient state afterwards."""

    prev_allow_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = getattr(torch.backends.cudnn, "allow_tf32", None)
    try:
        prev_precision = torch.get_float32_matmul_precision()
    except Exception:  # pragma: no cover - older torch without the API
        prev_precision = None
    torch.backends.cuda.matmul.allow_tf32 = False
    if prev_cudnn_tf32 is not None:
        torch.backends.cudnn.allow_tf32 = False
    if prev_precision is not None:
        torch.set_float32_matmul_precision("highest")
    try:
        with torch.autocast(device_type=device_type, enabled=False):
            yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_allow_tf32
        if prev_cudnn_tf32 is not None:
            torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        if prev_precision is not None:
            torch.set_float32_matmul_precision(prev_precision)


def fp32_reference(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """True FP32 reference ``a.float() @ b.float()`` with TF32/autocast off."""

    if a.dim() != 2 or b.dim() != 2:
        raise ValueError("fp32_reference expects two 2-D tensors")
    if a.size(1) != b.size(0):
        raise ValueError(f"fp32_reference K mismatch: {a.size(1)} and {b.size(0)}")
    with strict_fp32_context(a.device.type):
        return a.float() @ b.float()


@dataclass(frozen=True)
class GoldSpec:
    path_id: str
    gold_name: str
    fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
    arithmetic_role: str
    judgment: str
    tolerance_dtype: str
    is_tree_gold: bool
    materialize_rhs: bool = True


@functools.lru_cache(maxsize=None)
def _det_tree_reference_op():
    from rl_engine.reference.gemm.det_gemm import DetGemmTreeReferenceOp

    return DetGemmTreeReferenceOp()


@functools.lru_cache(maxsize=None)
def _element_tree_reference_op():
    from rl_engine.reference.gemm.det_gemm import ElementSplitTreeReferenceOp

    return ElementSplitTreeReferenceOp()


@functools.lru_cache(maxsize=None)
def _native_lm_head_op():
    from rl_engine.reference.embedding.lm_head import NativeLMHeadOp

    return NativeLMHeadOp()


def _det_tree_gold(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return _det_tree_reference_op()(a, b)


def _element_tree_gold(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return _element_tree_reference_op()(a, b)


def _native_lm_head_gold(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    weight = b.t()
    if not weight.is_contiguous():
        weight = weight.contiguous()
    return _native_lm_head_op().forward_fp32(a, weight)


def _fp32_vjp_bf16_gold(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return fp32_reference(a, b).to(torch.bfloat16)


def _fp32_gold(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return fp32_reference(a, b)


_GOLD_BY_PATH: dict[str, tuple[Any, ...]] = {}


def _register_gold(
    path_id: str,
    fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    *,
    gold_name: str,
    arithmetic_role: str,
    tolerance_dtype: str,
    is_tree_gold: bool,
    operations: tuple[str, ...] = ("forward", "dx"),
    materialize_rhs: bool = True,
) -> None:
    for operation in operations:
        judgment = "forward_accuracy" if operation == "forward" else "gradient_accuracy"
        _GOLD_BY_PATH[f"{path_id}:{operation}"] = (
            fn,
            gold_name,
            arithmetic_role,
            tolerance_dtype,
            is_tree_gold,
            judgment,
            materialize_rhs,
        )


_register_gold(
    PATH_C_SM90_TREE,
    _det_tree_gold,
    gold_name="DetGemmTreeReferenceOp",
    arithmetic_role="leaf_space_32_wide_mid_split_tree_gold",
    tolerance_dtype="bfloat16",
    is_tree_gold=True,
)
_register_gold(
    PATH_C_NAIVE_TREE,
    _element_tree_gold,
    gold_name="ElementSplitTreeReferenceOp",
    arithmetic_role="element_midpoint_mid_split_tree_gold",
    tolerance_dtype="bfloat16",
    is_tree_gold=True,
)
_register_gold(
    PATH_T_TREE,
    _element_tree_gold,
    gold_name="ElementSplitTreeReferenceOp",
    arithmetic_role="element_midpoint_mid_split_tree_gold",
    tolerance_dtype="bfloat16",
    is_tree_gold=True,
)
_register_gold(
    PATH_C_LMHEAD_BLOCK,
    _native_lm_head_gold,
    gold_name="NativeLMHeadOp.forward_fp32",
    arithmetic_role="fp32_fixed_k_reference_gold",
    tolerance_dtype="bfloat16",
    is_tree_gold=False,
    operations=("forward",),
    materialize_rhs=False,
)
_register_gold(
    PATH_T_LMHEAD_FP32,
    _native_lm_head_gold,
    gold_name="NativeLMHeadOp.forward_fp32",
    arithmetic_role="fp32_fixed_k_reference_gold",
    tolerance_dtype="float32",
    is_tree_gold=False,
    operations=("forward",),
    materialize_rhs=False,
)
_register_gold(
    PATH_T_LMHEAD_BWD_FP32,
    _fp32_vjp_bf16_gold,
    gold_name="fp32_single_rounding_vjp",
    arithmetic_role="fp32_single_rounding_vjp_bf16_cast",
    tolerance_dtype="bfloat16",
    is_tree_gold=False,
    operations=("dx",),
)
_register_gold(
    PATH_C_CUBLASLT,
    _fp32_gold,
    gold_name="fp32_single_rounding_reference",
    arithmetic_role="fp32_single_rounding_reference_gold",
    tolerance_dtype="bfloat16",
    is_tree_gold=False,
)


def tree_gold_for_path(path_id: str, *, operation: str = "forward") -> GoldSpec:
    """Return the frozen same-path gold for ``path_id`` and ``operation``."""

    if path_id not in ALL_PATH_IDS:
        raise ValueError(f"unknown path id {path_id!r}")
    if operation not in ("forward", "dx"):
        raise ValueError(f"unsupported operation {operation!r}")
    key = f"{path_id}:{operation}"
    if key not in _GOLD_BY_PATH:
        raise ValueError(f"path {path_id!r} has no {operation!r} gold")
    fn, gold_name, arithmetic_role, tolerance_dtype, is_tree_gold, judgment, materialize_rhs = (
        _GOLD_BY_PATH[key]
    )
    return GoldSpec(
        path_id=path_id,
        gold_name=gold_name,
        fn=fn,
        arithmetic_role=arithmetic_role,
        judgment=judgment,
        tolerance_dtype=tolerance_dtype,
        is_tree_gold=is_tree_gold,
        materialize_rhs=materialize_rhs,
    )


# --------------------------------------------------------------------------- #
# Comparisons and evidence rows
# --------------------------------------------------------------------------- #

_BIT_DTYPES: dict[torch.dtype, torch.dtype] = {
    torch.float64: torch.int64,
    torch.float32: torch.int32,
    torch.bfloat16: torch.int16,
    torch.float16: torch.int16,
}


def _raw_bits(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.dtype not in _BIT_DTYPES:
        raise TypeError(f"no raw-bit view for {tensor.dtype}")
    return tensor.contiguous().view(_BIT_DTYPES[tensor.dtype])


def compare_raw_bits(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, Any]:
    """Raw-bit comparison plus the diagnostics required by the JSON schema."""

    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return {
            "N": int(actual.numel()),
            "equal": False,
            "mismatch_count": max(1, int(expected.numel()), int(actual.numel())),
            "mean_abs_diff": float("inf"),
            "max_abs_diff": float("inf"),
            "first_mismatch_row_col": None,
            "shape_mismatch": True,
        }
    n = int(expected.numel())
    if n == 0:
        return {
            "N": 0,
            "equal": True,
            "mismatch_count": 0,
            "mean_abs_diff": 0.0,
            "max_abs_diff": 0.0,
            "first_mismatch_row_col": None,
            "shape_mismatch": False,
        }
    if bits_equal(actual, expected):
        return {
            "N": n,
            "equal": True,
            "mismatch_count": 0,
            "mean_abs_diff": 0.0,
            "max_abs_diff": 0.0,
            "first_mismatch_row_col": None,
            "shape_mismatch": False,
        }
    differing = (_raw_bits(actual) != _raw_bits(expected)).reshape(-1)
    mismatch_count = int(differing.sum().item())
    flat_index = int(torch.nonzero(differing, as_tuple=False)[0].item())
    if expected.dim() >= 2:
        row, col = divmod(flat_index, expected.shape[-1])
        first_mismatch = [int(row), int(col)]
    else:
        first_mismatch = [flat_index]
    diff = (actual.float() - expected.float()).abs()
    diff = torch.nan_to_num(diff, nan=float("inf"), posinf=float("inf"), neginf=float("inf"))
    return {
        "N": n,
        "equal": False,
        "mismatch_count": mismatch_count,
        "mean_abs_diff": float(diff.mean().item()),
        "max_abs_diff": float(diff.max().item()),
        "first_mismatch_row_col": first_mismatch,
        "shape_mismatch": False,
    }


def compare_accuracy(
    candidate: torch.Tensor,
    gold: torch.Tensor,
    *,
    judgment: str,
    tolerance_dtype: str,
    gold_name: str,
    gold_arithmetic_role: str,
    contract: Mapping[str, Any] | None = None,
    op_class: str = "reduction",
    backend_profile: str | None = None,
    arch_key: str | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Tolerance comparison using only WS1 contract thresholds."""

    from rl_engine.contracts.numerical import load_contract, resolve_tolerance

    loaded = dict(contract or load_contract())
    spec = resolve_tolerance(
        loaded,
        judgment=judgment,
        op_class=op_class,
        dtype=tolerance_dtype,
        arch_key=arch_key,
        backend_profile=backend_profile,
    )
    n = int(candidate.numel())
    shape_mismatch = candidate.shape != gold.shape
    if shape_mismatch:
        max_abs = mean_abs = max_rel = float("inf")
        passed = False
        message = f"shape mismatch: candidate={tuple(candidate.shape)} gold={tuple(gold.shape)}"
    else:
        cand_fp32 = candidate.float()
        gold_fp32 = gold.float()
        abs_error = (cand_fp32 - gold_fp32).abs()
        if abs_error.numel() == 0:
            max_abs = mean_abs = max_rel = 0.0
        else:
            max_abs = float(abs_error.max().item())
            mean_abs = float(abs_error.mean().item())
            rel_error = abs_error / gold_fp32.abs().clamp_min(1e-12)
            max_rel = float(rel_error.max().item())
        passed = bool(
            n > 0 and torch.allclose(cand_fp32, gold_fp32, atol=spec.atol, rtol=spec.rtol)
        )
        message = "" if passed else "tolerance or empty-output failure"
    row: dict[str, Any] = {
        "N": n,
        "shape": list(candidate.shape),
        "candidate_dtype": str(candidate.dtype),
        "gold_dtype": str(gold.dtype),
        "max_abs": max_abs,
        "mean_abs": mean_abs,
        "max_rel": max_rel,
        "gold": gold_name,
        "gold_arithmetic_role": gold_arithmetic_role,
        "judgment": judgment,
        "comparison_lhs_role": spec.comparison_lhs_role,
        "comparison_rhs_role": spec.comparison_rhs_role,
        "tolerance_resolution": spec.to_dict(),
        "thresholds": {"atol": spec.atol, "rtol": spec.rtol, "mode": spec.mode},
        "passed": passed,
        "message": message,
    }
    if extra:
        row.update(extra)
    return row


def compare_invariance_tensors(
    actual: torch.Tensor,
    reference: torch.Tensor,
    *,
    variant: str,
    m: int,
    seed: int,
    category: str = "invariance",
    mismatch_names: Sequence[str] = (),
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build one JSON invariance row from a direct raw-bit tensor comparison."""

    stats = compare_raw_bits(actual, reference)
    mismatches = 0 if stats["equal"] else 1
    passed = bool(
        stats["N"] > 0
        and stats["equal"]
        and stats["mismatch_count"] == 0
        and stats["mean_abs_diff"] == 0
        and stats["max_abs_diff"] == 0
    )
    row: dict[str, Any] = {
        "variant": variant,
        "category": category,
        "M": int(m),
        "m": int(m),
        "seed": int(seed),
        "N": stats["N"],
        "shape": list(actual.shape),
        "mismatches": mismatches,
        "mismatch_count": stats["mismatch_count"],
        "mean_abs_diff": stats["mean_abs_diff"],
        "max_abs_diff": stats["max_abs_diff"],
        "first_mismatch_row_col": stats["first_mismatch_row_col"],
        "mismatch_names": list(mismatch_names),
        "shape_mismatch": stats.get("shape_mismatch", False),
        "passed": passed,
    }
    if extra:
        row.update(extra)
    return row


def make_helper_invariance_row(
    *,
    variant: str,
    m: int,
    seed: int,
    category: str,
    differing_names: Sequence[str],
    n_elements: int,
    mismatch_count: int = 0,
    mean_abs_diff: float = 0.0,
    max_abs_diff: float = 0.0,
    first_mismatch_row_col: Sequence[int] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build an invariance row from a ``batch_invariance`` helper result."""

    mismatches = len(differing_names)
    if mismatches == 0:
        mismatch_count = 0
        mean_abs_diff = 0.0
        max_abs_diff = 0.0
        first_mismatch_row_col = None
    elif mismatch_count == 0:
        mismatch_count = max(1, mismatches)
    passed = bool(
        n_elements > 0
        and mismatches == 0
        and mismatch_count == 0
        and mean_abs_diff == 0
        and max_abs_diff == 0
    )
    row: dict[str, Any] = {
        "variant": variant,
        "category": category,
        "M": int(m),
        "m": int(m),
        "seed": int(seed),
        "N": int(n_elements),
        "mismatches": mismatches,
        "mismatch_count": int(mismatch_count),
        "mean_abs_diff": float(mean_abs_diff),
        "max_abs_diff": float(max_abs_diff),
        "first_mismatch_row_col": (
            list(first_mismatch_row_col) if first_mismatch_row_col is not None else None
        ),
        "mismatch_names": list(differing_names),
        "passed": passed,
    }
    if extra:
        row.update(extra)
    return row


def fp32_diagnostic(
    candidate: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    chunk_rows: int | None = None,
) -> dict[str, Any]:
    """Diagnostics of ``candidate`` versus ``a.float() @ b.float()`` (TF32 off).

    When ``chunk_rows`` is set, the FP32 reference is recomputed per row chunk,
    so a chunked candidate should be compared against a reference built with
    the same row chunks rather than a full matmul whose BLAS last bits may
    differ.
    """

    if a.dim() != 2 or b.dim() != 2:
        raise ValueError("fp32_diagnostic expects two 2-D reference operands")
    if a.size(1) != b.size(0):
        raise ValueError(f"fp32_diagnostic K mismatch: {a.size(1)} and {b.size(0)}")
    m = a.size(0)
    n_out = b.size(1)
    if tuple(candidate.shape) != (m, n_out):
        return {
            "N": int(candidate.numel()),
            "max_abs": float("inf"),
            "mean_abs": float("inf"),
            "max_rel": float("inf"),
            "shape_mismatch": True,
        }
    chunk = m if chunk_rows is None or chunk_rows <= 0 else min(chunk_rows, max(m, 1))
    with strict_fp32_context(a.device.type):
        b_fp32 = b.float()
        total_abs = 0.0
        max_abs = 0.0
        max_rel = 0.0
        total_elements = 0
        for start in range(0, m, chunk):
            stop = min(m, start + chunk)
            ref = a[start:stop].float() @ b_fp32
            cand = candidate[start:stop].float()
            abs_error = (cand - ref).abs()
            if abs_error.numel() > 0:
                total_abs += float(abs_error.sum().item())
                max_abs = max(max_abs, float(abs_error.max().item()))
                rel_error = abs_error / ref.abs().clamp_min(1e-12)
                max_rel = max(max_rel, float(rel_error.max().item()))
                total_elements += int(abs_error.numel())
    return {
        "N": total_elements,
        "max_abs": max_abs,
        "mean_abs": total_abs / total_elements if total_elements else 0.0,
        "max_rel": max_rel,
        "shape_mismatch": False,
        "chunk_rows": chunk,
    }


# --------------------------------------------------------------------------- #
# Backend / route recording
# --------------------------------------------------------------------------- #


def det_gemm_backend_record() -> dict[str, Any]:
    """Record the resolved strict CUDA det_gemm backend without swallowing errors."""

    backend_env = os.getenv("RL_KERNEL_DET_GEMM_BACKEND", "auto")
    from rl_engine.ops.gemm.det_gemm import (
        det_gemm_backend,
        det_gemm_backend_id,
        det_gemm_fallback_reason,
    )

    try:
        requested = os.getenv("RL_KERNEL_DET_GEMM_BACKEND", "auto")
        backend = det_gemm_backend()
        backend_id = det_gemm_backend_id()
        fallback_reason = det_gemm_fallback_reason()
        return {
            "backend_env": backend_env,
            "requested_backend_env": requested,
            "resolved_backend": backend,
            "det_gemm_backend_id": backend_id,
            "fallback_reason": fallback_reason,
            "error": None,
        }
    except Exception as exc:  # pragma: no cover - exercised via invalid env tests
        return {
            "backend_env": backend_env,
            "requested_backend_env": backend_env,
            "resolved_backend": None,
            "det_gemm_backend_id": None,
            "fallback_reason": None,
            "error": f"{type(exc).__name__}: {exc}",
        }


def cublaslt_startup_contract_ready(environ: Mapping[str, str] | None = None) -> bool:
    env = os.environ if environ is None else environ
    return (
        env.get("CUBLAS_WORKSPACE_CONFIG", "").strip() == ":16:8"
        and env.get("CUBLASLT_WORKSPACE_SIZE", "").strip() == "1"
    )


__all__ = [
    "ACCURACY_M_LMHEAD_SM90",
    "ACCURACY_M_P1_P5",
    "ACCURACY_M_P6_CUDA_DX",
    "ACCURACY_M_P6_CUDA_FWD",
    "ACCURACY_M_P6_TRITON",
    "ACCURACY_M_TRITON_LMHEAD_BF16",
    "ACCURACY_M_TRITON_LMHEAD_DX",
    "ACCURACY_M_TRITON_LMHEAD_FP32",
    "ALL_PATH_IDS",
    "BOUNDARY_M",
    "BOUNDARY_SECOND_SEED",
    "CHUNK_REORDER_M_LM_HEAD",
    "CHUNK_REORDER_M_P1_P5",
    "CHUNK_REORDER_M_P6_CUDA_DX",
    "CHUNK_REORDER_M_P6_CUDA_FWD",
    "CHUNK_REORDER_M_TRITON",
    "CUBLASLT_BACKEND_ID",
    "DESIGN_CONFIRMATIONS",
    "GLM54_DIMENSION_SOURCE",
    "GLM54_INPUT_DISTRIBUTION",
    "GLM54_ROW04_RECONCILIATION",
    "GLM54_HEADS",
    "GLM54_HIDDEN",
    "GLM54_KV_LORA_RANK",
    "GLM54_LORA_ALPHA",
    "GLM54_LORA_RANK",
    "GLM54_PADDED_VOCAB",
    "GLM54_PROJECTIONS",
    "GLM54_PROJECTIONS_BY_NAME",
    "GLM54_QK_HEAD_DIM",
    "GLM54_QK_ROPE_DIM",
    "GLM54_Q_LORA_RANK",
    "GLM54_VOCAB",
    "GLM54_V_HEAD_DIM",
    "GLM54_WEIGHT_INIT_RANGE",
    "Glm54Inputs",
    "Glm54Projection",
    "GoldSpec",
    "LEFT_FOLD_NEGATIVE_PARTIALS",
    "M_DECODE_ROWS",
    "M_PREFILL_ROWS",
    "PATH_C_CUBLASLT",
    "PATH_C_LMHEAD_BLOCK",
    "PATH_C_NAIVE_TREE",
    "PATH_C_SM90_TREE",
    "PATH_T_LMHEAD_BWD_FP32",
    "PATH_T_LMHEAD_FP32",
    "PATH_T_TREE",
    "RESTRIDE_REPEAT_M",
    "ROW_INVARIANCE_M_LM_SM90",
    "ROW_INVARIANCE_M_P1_P5",
    "ROW_INVARIANCE_M_P6_CUDA_DX",
    "ROW_INVARIANCE_M_P6_CUDA_FWD",
    "ROW_INVARIANCE_M_TRITON",
    "SM90_BACKEND_ID",
    "SPECIAL_VALUES_K",
    "SPECIAL_VALUES_M",
    "SPECIAL_VALUES_N",
    "T1_M_P1_P5",
    "T1_M_P6_LM",
    "T2_LEAF_CONFIGS",
    "T2_LEAF_K_SET",
    "T2_RAGGED_M_N",
    "T2_REGULAR_M_N",
    "T3_LM_M",
    "T3_O_M",
    "T4_DX_HIDDEN_SPLIT_PARTS",
    "T4_FORWARD_N_SPLIT_PARTS",
    "T4_M_LM_HEAD",
    "T4_M_P1_P5",
    "T5_M_DX_LM_NAIVE",
    "T5_M_DX_OTHER",
    "T5_M_FORWARD_P1_P5",
    "T5_M_FORWARD_P6",
    "T5_TP_SIZES",
    "TRITON_TREE_KERNEL_ID",
    "WORK_ITEM",
    "aligned_split_lengths",
    "balanced_tree_sum",
    "compare_accuracy",
    "compare_invariance_tensors",
    "compare_raw_bits",
    "cublaslt_startup_contract_ready",
    "cuda_det_gemm_path_id",
    "det_gemm_backend_record",
    "equal_split_lengths",
    "element_tree_split_aligned",
    "fp32_diagnostic",
    "fp32_reference",
    "left_fold_negative_partials",
    "left_fold_sum",
    "lm_head_op_path_id",
    "make_glm54_inputs",
    "make_glm54_rows",
    "make_helper_invariance_row",
    "naive_dx_split_applicable",
    "sm90_dx_split_applicable",
    "sm90_forward_split_applicable",
    "sm90_tree_path_applicable",
    "split_ranges",
    "strict_fp32_context",
    "tree_add",
    "tree_gold_for_path",
    "triton_rows_per_chunk",
    "triton_tree_split_applicable",
    "validate_projection_dimensions",
]
