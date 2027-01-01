# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch

import rl_engine.ops.autograd.vjp_fp32 as vjp_fp32
from rl_engine.ops.autograd.vjp_fp32 import reduce_rows_fp32

_ROOT = Path(__file__).resolve().parents[3]
_CUDA_SOURCE = _ROOT / "csrc/cuda/norm/rmsnorm.cu"
_OPS_SOURCE = _ROOT / "csrc/bindings/ops.cpp"
_RMSNORM_BACKENDS = (
    _ROOT / "rl_engine/backends/cuda/norm/rmsnorm.py",
    _ROOT / "rl_engine/backends/shared/triton/norm/rmsnorm.py",
)


def _left_fold_reference(rows: torch.Tensor) -> torch.Tensor:
    output_shape = tuple(rows.shape[1:])
    columns = 1
    for extent in output_shape:
        columns *= extent
    flat = rows.reshape(rows.shape[0], columns).float()
    acc = torch.zeros(columns, device=rows.device, dtype=torch.float32)
    for row in range(flat.shape[0]):
        acc = acc + flat[row]
    return acc.reshape(output_shape)


@pytest.mark.parametrize(
    "shape",
    [
        (1, 1),
        (32, 128),
        (1024, 128),
        (37, 127),
        (3, 2, 5),
        (4,),
    ],
)
@pytest.mark.parametrize(
    "dtype",
    [torch.float16, torch.bfloat16, torch.float32, torch.float64],
)
def test_reduce_rows_fp32_matches_ascending_left_fold_on_cpu(shape, dtype):
    values = torch.arange(torch.tensor(shape).prod().item(), dtype=torch.float32)
    rows = ((values.remainder(29) - 14) / 8).reshape(shape).to(dtype)

    reduced = reduce_rows_fp32(rows)

    assert reduced.dtype == torch.float32
    assert torch.equal(reduced, _left_fold_reference(rows))


def test_reduce_rows_fp32_pins_non_associative_order():
    rows = torch.tensor([[1.0e20], [1.0], [-1.0e20], [1.0]], dtype=torch.float32)

    reduced = reduce_rows_fp32(rows)

    assert torch.equal(reduced, torch.tensor([1.0], dtype=torch.float32))


def test_reduce_rows_fp32_accepts_noncontiguous_rows():
    rows = torch.arange(7 * 37, dtype=torch.float32).reshape(7, 37).transpose(0, 1)
    assert not rows.is_contiguous()

    assert torch.equal(reduce_rows_fp32(rows), _left_fold_reference(rows))


@pytest.mark.parametrize("shape", [(0, 128), (0, 2, 3), (0,), (4, 0)])
def test_reduce_rows_fp32_empty_boundaries(shape):
    rows = torch.empty(shape, dtype=torch.bfloat16)

    reduced = reduce_rows_fp32(rows)

    assert reduced.shape == rows.shape[1:]
    assert reduced.dtype == torch.float32
    assert torch.equal(reduced, torch.zeros(rows.shape[1:], dtype=torch.float32))


def test_reduce_rows_fp32_rejects_scalar_input():
    with pytest.raises(ValueError, match="at least one dimension"):
        reduce_rows_fp32(torch.tensor(1.0))


def test_reduce_rows_fp32_keeps_cpu_fallback_when_extension_is_present(monkeypatch):
    class _UnexpectedExtensionCall:
        def reduce_rows_fp32_left_fold(self, rows):
            raise AssertionError(f"CPU rows reached the CUDA extension: {rows.shape}")

    monkeypatch.setattr(vjp_fp32, "_EXT_AVAILABLE", True)
    monkeypatch.setattr(vjp_fp32, "_C", _UnexpectedExtensionCall())
    rows = torch.arange(33 * 5, dtype=torch.float32).reshape(33, 5)

    assert torch.equal(reduce_rows_fp32(rows), _left_fold_reference(rows))


def test_cuda_left_fold_is_one_ordered_kernel_launch():
    source = _CUDA_SOURCE.read_text(encoding="utf-8")
    kernel_start = source.index("__global__ void reduce_rows_fp32_left_fold_kernel")
    launcher_start = source.index("void reduce_rows_fp32_left_fold_cuda")
    kernel = source[kernel_start:launcher_start]
    launcher = source[launcher_start:]

    assert "for (int64_t row = 0; row < row_count; ++row)" in kernel
    assert "#pragma unroll 1" in kernel
    assert "__fadd_rn(acc, rows[row * columns + column])" in kernel
    assert "float acc = 0.0f;" in kernel
    assert "output[column] = acc;" in kernel
    assert "tl.sum" not in kernel
    assert "cub::" not in kernel.lower()
    assert launcher.count("reduce_rows_fp32_left_fold_kernel<<<") == 1


def test_cuda_left_fold_binding_has_no_multilaunch_reduction():
    source = _OPS_SOURCE.read_text(encoding="utf-8")
    tree = ast.parse((_ROOT / "rl_engine/ops/autograd/vjp_fp32.py").read_text())
    reduce_function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "reduce_rows_fp32"
    )

    extension_calls = [
        node
        for node in ast.walk(reduce_function)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "reduce_rows_fp32_left_fold"
    ]
    assert len(extension_calls) == 1
    assert source.count('m.def(\n        "reduce_rows_fp32_left_fold"') == 1
    assert "if (rows.size(1) != 0)" in source


def test_cuda_and_triton_rmsnorm_share_the_left_fold_entrypoint():
    for path in _RMSNORM_BACKENDS:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "reduce_rows_fp32"
        ]
        assert len(calls) == 1, path


_HAS_CUDA_LEFT_FOLD = (
    torch.cuda.is_available()
    and torch.version.hip is None
    and vjp_fp32._EXT_AVAILABLE
    and hasattr(vjp_fp32._C, "reduce_rows_fp32_left_fold")
)


@pytest.mark.skipif(not _HAS_CUDA_LEFT_FOLD, reason="CUDA left-fold extension is unavailable")
@pytest.mark.parametrize("shape", [(32, 128), (1024, 128), (37, 127), (0, 128), (4, 0)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_cuda_reduce_rows_fp32_is_bitwise_equal_to_original_row_loop(shape, dtype):
    generator = torch.Generator().manual_seed(17)
    rows = torch.randn(shape, generator=generator, dtype=torch.float32).to(
        device="cuda", dtype=dtype
    )

    expected = _left_fold_reference(rows)
    reduced = reduce_rows_fp32(rows)

    assert torch.equal(reduced, expected)


# ------------------------------------------------------------------ fixed-shape tile tree
def _tile_tree_definition(rows: torch.Tensor, tile_rows: int) -> torch.Tensor:
    """Scalar-loop statement of the tile-tree order (FP32 adds one at a time, CPU)."""
    flat = rows.reshape(rows.shape[0], rows.shape[1]).float().cpu()
    n, columns = flat.shape
    tiles = -(-n // tile_rows)
    partials = []
    for t in range(tiles):
        acc = torch.zeros(columns, dtype=torch.float32)
        for r in range(t * tile_rows, min((t + 1) * tile_rows, n)):
            acc = acc + flat[r]
        partials.append(acc)
    stride = 1
    while stride < tiles:
        for i in range(0, tiles, 2 * stride):
            if i + stride < tiles:
                partials[i] = partials[i] + partials[i + stride]
        stride *= 2
    return partials[0] if partials else torch.zeros(columns, dtype=torch.float32)


@pytest.mark.parametrize("n_rows", [0, 1, 5, 8, 9, 31, 33, 100])
@pytest.mark.parametrize("tile_rows", [1, 4, 8])
def test_tile_tree_reference_is_the_stated_order(n_rows, tile_rows):
    generator = torch.Generator().manual_seed(n_rows * 31 + tile_rows)
    rows = torch.randn((n_rows, 6), generator=generator) * torch.logspace(-6, 6, 6)
    got = vjp_fp32.reduce_rows_fp32_tile_tree_reference(rows, tile_rows)
    assert torch.equal(got, _tile_tree_definition(rows, tile_rows))


def test_tile_tree_differs_from_the_left_fold_order():
    rows = torch.tensor([[1.0], [1.0], [1e8], [-1e8]], dtype=torch.float32)
    # left fold: ((1 + 1) + 1e8) - 1e8 = 0 in FP32 (1e8 + 2 rounds to 1e8);
    # 2-row tiles: (1 + 1) + (1e8 - 1e8) = 2
    assert reduce_rows_fp32(rows).item() == 0.0
    assert vjp_fp32.reduce_rows_fp32_tile_tree_reference(rows, 2).item() == 2.0


def test_tile_tree_rejects_bad_tile_rows():
    with pytest.raises(ValueError, match="tile_rows"):
        vjp_fp32.reduce_rows_fp32_tile_tree_reference(torch.ones(3, 2), 0)


_HAS_CUDA_TILE_TREE = (
    torch.cuda.is_available()
    and torch.version.hip is None
    and vjp_fp32._EXT_AVAILABLE
    and hasattr(vjp_fp32._C, "reduce_rows_fp32_tile_tree")
)


@pytest.mark.skipif(not _HAS_CUDA_TILE_TREE, reason="CUDA tile-tree extension is unavailable")
@pytest.mark.parametrize(
    "n_rows", [0, 1, 255, 256, 257, 4095, 4096, 49152, 49152 + 13, 3 * 256 * 37 + 1]
)
@pytest.mark.parametrize("columns", [1, 100, 128, 300])
@pytest.mark.parametrize("tile_rows", [64, 256])
def test_cuda_tile_tree_is_bitwise_equal_to_reference(n_rows, columns, tile_rows):
    generator = torch.Generator(device="cuda").manual_seed(n_rows + columns + tile_rows)
    scale = torch.logspace(-4, 4, columns, device="cuda")
    rows = torch.randn((n_rows, columns), generator=generator, device="cuda") * scale
    got = vjp_fp32.reduce_rows_fp32_tile_tree(rows, tile_rows)
    assert torch.equal(got, vjp_fp32.reduce_rows_fp32_tile_tree_reference(rows, tile_rows))
    assert torch.equal(got, vjp_fp32.reduce_rows_fp32_tile_tree(rows, tile_rows))  # run to run


@pytest.mark.skipif(not _HAS_CUDA_TILE_TREE, reason="CUDA tile-tree extension is unavailable")
def test_cuda_tile_tree_depends_only_on_the_packed_row_sequence():
    """The tree is a function of (row count, tile_rows): how the packed rows are split into
    samples, laid out (strides, views) or launched never changes the bits."""
    generator = torch.Generator(device="cuda").manual_seed(5)
    samples = [
        torch.randn((n, 128), generator=generator, device="cuda") * 10 ** (i - 2)
        for i, n in enumerate((700, 1, 4096, 2300, 513))
    ]
    packed = torch.cat(samples)
    expected = vjp_fp32.reduce_rows_fp32_tile_tree_reference(packed, 256)
    total = packed.shape[0]
    # same packed sequence through other splits of the same total (another batch composition)
    for cut in (1, 256, 257, 4000, total - 1):
        resplit = torch.cat([packed[:cut].clone(), packed[cut:].clone()])
        assert torch.equal(vjp_fp32.reduce_rows_fp32_tile_tree(resplit, 256), expected)
    # a [B, S, H] view and a strided slice of a larger buffer hold the same rows
    wide = torch.zeros((total, 256), device="cuda")
    wide[:, 64:192] = packed
    assert torch.equal(vjp_fp32.reduce_rows_fp32_tile_tree(wide[:, 64:192], 256), expected)
    padded = torch.cat([packed, torch.zeros((-total % 10, 128), device="cuda")])
    assert torch.equal(
        vjp_fp32.reduce_rows_fp32_tile_tree(
            padded.reshape(10, -1, 128).reshape(-1, 128)[:total], 256
        ),
        expected,
    )
    # a different sample order is a different packed sequence: it matches its own reference
    swapped = torch.cat(samples[::-1])
    assert torch.equal(
        vjp_fp32.reduce_rows_fp32_tile_tree(swapped, 256),
        vjp_fp32.reduce_rows_fp32_tile_tree_reference(swapped, 256),
    )


def test_cuda_tile_tree_kernel_uses_round_to_nearest_adds_only():
    source = _CUDA_SOURCE.read_text(encoding="utf-8")
    start = source.index("__global__ void reduce_rows_fp32_tile_partial_kernel")
    end = source.index("int64_t rmsnorm_backward_dw_chunks_cuda")
    kernels = source[start:end]
    assert kernels.count("__fadd_rn(") == 2
    assert "atomic" not in kernels and "cub::" not in kernels.lower() and "fma" not in kernels
