# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Byte-compare expand_qsa_selected_tokens with vLLM's qsa_selected_tokens.

Extracts the verbatim ``qsa_selection_count``, ``qsa_selected_tokens``, and
``qsa_selection_width`` definitions directly from a checkout of vLLM's
``vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py`` (``vllm-project/vllm#71659``,
commit ``90d317c0``). On CUDA with Triton installed (``--backend triton`` or
``auto``), it compiles and runs vLLM's real ``@triton.jit`` helpers on GPU. On
CPU-only hosts (``--backend cpu`` or ``auto`` fallback), it executes the same
verbatim source against a minimal ``tl`` tensor shim so parity can also be
verified without a GPU.

Usage:
    python scripts/check_qsa_selected_tokens_vllm_parity.py \\
        --vllm-ref /path/to/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import sys
import tempfile
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from rl_engine.contracts.operators.qsa_block_select import QSABlockSelectContract
from rl_engine.ops.attention.qsa_block_select import expand_qsa_selected_tokens, qsa_select_blocks

_REQUIRED_FUNCS = (
    "qsa_selection_count",
    "qsa_selected_tokens",
    "qsa_selection_width",
)

_TRITON_WRAPPER = """
@triton.jit
def _eval_qsa_selected_tokens_kernel(
    block_ids_ptr,
    positions_ptr,
    tokens_out_ptr,
    counts_out_ptr,
    stride_blocks_row,
    stride_out_row,
    BLOCK_TOPK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    OUTPUT_WIDTH: tl.constexpr,
    COLUMN_BLOCK: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    col_block = tl.program_id(1)
    cols = col_block * COLUMN_BLOCK + tl.arange(0, COLUMN_BLOCK)
    pos = tl.load(positions_ptr + row)
    toks = qsa_selected_tokens(
        block_ids_ptr + row * stride_blocks_row,
        pos,
        cols,
        BLOCK_TOPK,
        COMPRESS_RATIO,
    )
    tl.store(
        tokens_out_ptr + row * stride_out_row + cols,
        toks,
        mask=cols < OUTPUT_WIDTH,
    )
    if col_block == 0:
        tl.store(counts_out_ptr + row, qsa_selection_count(pos, BLOCK_TOPK, COMPRESS_RATIO))
"""


def _extract_vllm_source(vllm_ref: Path) -> str:
    source = vllm_ref.read_text(encoding="utf-8")
    lines = source.splitlines(keepends=True)
    tree = ast.parse(source, filename=str(vllm_ref))
    slices: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in _REQUIRED_FUNCS:
            start = min([node.lineno, *(d.lineno for d in node.decorator_list)]) - 1
            if node.end_lineno is None:
                raise ValueError(f"Cannot locate end line for {node.name} in {vllm_ref}")
            slices[node.name] = "".join(lines[start : node.end_lineno])
    missing = [name for name in _REQUIRED_FUNCS if name not in slices]
    if missing:
        raise ValueError(
            f"{vllm_ref} is missing {missing}; pass "
            "vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py from commit 90d317c0"
        )
    return "\n\n".join(slices[name] for name in _REQUIRED_FUNCS) + "\n"


def _load_vllm_module(
    vllm_ref: Path,
    *,
    backend: str,
    work_dir: Path,
    triton_mod: Any | None = None,
    tl_mod: Any | None = None,
) -> Any:
    body = _extract_vllm_source(vllm_ref)
    if backend == "triton":
        header = "import triton\nimport triton.language as tl\n\n"
        full_source = header + body + "\n" + _TRITON_WRAPPER
    else:
        full_source = body
    module_path = work_dir / "vllm_qsa_selected_tokens_ref.py"
    module_path.write_text(full_source, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("vllm_qsa_selected_tokens_ref", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load generated parity module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    if backend != "triton":
        module.__dict__["triton"] = triton_mod
        module.__dict__["tl"] = tl_mod
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class _RowPtr:
    def __init__(self, row: Tensor) -> None:
        self.row = row

    def __add__(self, offsets: Tensor) -> tuple[Tensor, Tensor]:
        return self.row, offsets


class _CpuTriton:
    @staticmethod
    def jit(fn: Any) -> Any:
        return fn


class _CpuTl:
    constexpr = int
    int32 = torch.int32

    @staticmethod
    def maximum(a: Tensor, b: Tensor | int) -> Tensor:
        return torch.maximum(a, torch.as_tensor(b, dtype=a.dtype, device=a.device))

    @staticmethod
    def minimum(a: Tensor, b: Tensor | int) -> Tensor:
        return torch.minimum(a, torch.as_tensor(b, dtype=a.dtype, device=a.device))

    @staticmethod
    def load(ptr: tuple[Tensor, Tensor], *, mask: Tensor, other: int = -1) -> Tensor:
        row, offsets = ptr
        safe = offsets.to(torch.int64).clamp(0, max(row.numel() - 1, 0))
        loaded = row[safe] if row.numel() else torch.full_like(offsets, other)
        return torch.where(mask, loaded, torch.as_tensor(other, dtype=row.dtype, device=row.device))

    @staticmethod
    def where(cond: Tensor, x: Tensor | int, y: Tensor | int) -> Tensor:
        tx = torch.as_tensor(x, dtype=torch.int32, device=cond.device)
        ty = torch.as_tensor(y, dtype=torch.int32, device=cond.device)
        return torch.where(cond, tx, ty)


def _run_vllm_cpu(
    vllm_mod: Any,
    block_ids: Tensor,
    positions: Tensor,
    contract: QSABlockSelectContract,
) -> tuple[Tensor, Tensor]:
    width = contract.selection_width
    cols = torch.arange(width, dtype=torch.int32)
    rows = block_ids.shape[0]
    out_tokens = torch.empty((rows, width), dtype=torch.int32)
    out_counts = torch.empty((rows,), dtype=torch.int32)
    for r in range(rows):
        pos = positions[r].to(torch.int32)
        out_tokens[r] = vllm_mod.qsa_selected_tokens(
            _RowPtr(block_ids[r]), pos, cols, contract.block_topk, contract.compress_ratio
        )
        out_counts[r] = vllm_mod.qsa_selection_count(
            pos, contract.block_topk, contract.compress_ratio
        )
    return out_tokens, out_counts


def _run_vllm_triton(
    vllm_mod: Any,
    block_ids: Tensor,
    positions: Tensor,
    contract: QSABlockSelectContract,
) -> tuple[Tensor, Tensor]:
    import triton

    width = contract.selection_width
    rows = block_ids.shape[0]
    out_tokens = torch.empty((rows, width), dtype=torch.int32, device=block_ids.device)
    out_counts = torch.empty((rows,), dtype=torch.int32, device=block_ids.device)
    col_block = 256
    grid = (rows, triton.cdiv(width, col_block))
    vllm_mod._eval_qsa_selected_tokens_kernel[grid](
        block_ids,
        positions,
        out_tokens,
        out_counts,
        block_ids.stride(0),
        out_tokens.stride(0),
        BLOCK_TOPK=contract.block_topk,
        COMPRESS_RATIO=contract.compress_ratio,
        OUTPUT_WIDTH=width,
        COLUMN_BLOCK=col_block,
    )
    return out_tokens, out_counts


def _positions_for(contract: QSABlockSelectContract) -> Tensor:
    r = contract.compress_ratio
    budget = contract.block_topk * r
    raw = [
        -2,
        -1,
        0,
        1,
        max(0, r - 1),
        r,
        r + 1,
        max(0, budget - r - 1),
        max(0, budget - 1),
        budget,
        budget + 1,
        budget + r - 1,
        budget + r,
        budget * 2 + 3,
        65535,
    ]
    return torch.tensor(sorted(set(raw)), dtype=torch.int32)


def _build_block_cases(contract: QSABlockSelectContract, positions: Tensor) -> dict[str, Tensor]:
    rows = positions.shape[0]
    max_visible = max(
        int((positions.long() + 1).clamp_min(0).max().item()) // contract.compress_ratio, 1
    )
    gen = torch.Generator().manual_seed(contract.block_topk * 31 + contract.compress_ratio)

    # 1. Real stable_topk selection over ReLU-like scores (common zero ties).
    relu_scores = torch.relu(torch.randn(rows, max_visible, generator=gen) - 1.5)
    selected = qsa_select_blocks(relu_scores, positions, contract=contract, impl="golden")

    # 2. Arbitrary (non-best-first) valid block permutations.
    permuted = torch.full((rows, contract.block_topk), -1, dtype=torch.int32)
    for r, pos in enumerate(positions.tolist()):
        visible = max(pos + 1, 0) // contract.compress_ratio
        count = min(visible, contract.block_topk)
        if count:
            chosen = torch.randperm(visible, generator=gen, dtype=torch.int32)[:count]
            permuted[r, :count] = chosen

    # 3. Rows with -1 holes inside the expanded block region.
    sparse = permuted.clone()
    for r in range(rows):
        if sparse[r, 0] >= 0:
            sparse[r, ::2] = -1

    return {"selected": selected, "permuted": permuted, "sparse": sparse}


def _resolve_backend(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        try:
            import triton  # noqa: F401
        except ImportError:
            return "cpu"
        return "triton"
    return "cpu"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--vllm-ref",
        required=True,
        type=Path,
        help="path to vLLM vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py (90d317c0)",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "triton", "cpu"),
        default="auto",
        help="execution backend for vLLM's qsa_selected_tokens source (default: auto)",
    )
    args = parser.parse_args()

    backend = _resolve_backend(args.backend)
    with tempfile.TemporaryDirectory(prefix="vllm_qsa_parity_") as tmp:
        work_dir = Path(tmp)
        if backend == "triton":
            vllm_mod = _load_vllm_module(args.vllm_ref, backend="triton", work_dir=work_dir)
            device = torch.device("cuda")
            eval_ref = _run_vllm_triton
        else:
            vllm_mod = _load_vllm_module(
                args.vllm_ref,
                backend="cpu",
                work_dir=work_dir,
                triton_mod=_CpuTriton,
                tl_mod=_CpuTl,
            )
            device = torch.device("cpu")
            eval_ref = _run_vllm_cpu

        configs = [(512, 4), (4, 4), (16, 8), (8, 1), (512, 2)]
        bad = total = 0
        for block_topk, compress_ratio in configs:
            contract = QSABlockSelectContract(block_topk=block_topk, compress_ratio=compress_ratio)
            ref_width = vllm_mod.qsa_selection_width(block_topk, compress_ratio)
            total += 1
            if contract.selection_width != ref_width:
                bad += 1
                print(
                    f"WIDTH MISMATCH ({block_topk}, {compress_ratio}): "
                    f"actual={contract.selection_width} vllm={ref_width}"
                )
                continue
            positions = _positions_for(contract)
            for name, blocks in _build_block_cases(contract, positions).items():
                total += 1
                blocks_dev = blocks.to(device=device)
                pos_dev = positions.to(device=device)
                actual = expand_qsa_selected_tokens(blocks_dev, pos_dev, contract=contract)
                ref_tokens, ref_counts = eval_ref(vllm_mod, blocks_dev, pos_dev, contract)
                tokens_ok = torch.equal(actual, ref_tokens)
                # qsa_selection_count assumes all min(visible, block_topk) slots hold valid IDs.
                counts_ok = name == "sparse" or torch.equal(
                    (actual >= 0).sum(dim=1, dtype=torch.int32), ref_counts
                )
                if not (tokens_ok and counts_ok):
                    bad += 1
                    print(
                        f"MISMATCH ({block_topk}, {compress_ratio}) case={name}: "
                        f"tokens_ok={tokens_ok} counts_ok={counts_ok}"
                    )
    sys.modules.pop("vllm_qsa_selected_tokens_ref", None)
    print(f"vLLM qsa_selected_tokens parity ({backend}): {total - bad}/{total} cases byte-equal")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
