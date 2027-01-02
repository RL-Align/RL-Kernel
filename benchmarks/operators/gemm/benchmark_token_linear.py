# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Compare strict token projections with PyTorch/cuBLAS on Cosmos3-Edge (#1476)."""

# (projection, input width, output width, bias)
SHAPES = (
    ("proj_in", 192, 2048, True),
    ("qkv", 2048, 4096, False),
    ("k_or_v", 2048, 1024, False),
    ("out", 2048, 2048, False),
    ("ffn_up", 2048, 9216, False),
    ("ffn_down", 9216, 2048, False),
    ("proj_out", 2048, 192, True),
)


def main():
    if not __package__:
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

    from benchmarks.operators.gemm.token_linear_benchmark import run_cli

    rows = (256, 390, 2730)
    run_cli([(*shape, rows) for shape in SHAPES])


if __name__ == "__main__":
    main()
