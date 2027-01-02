# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Benchmark token linear for FLUX.3 Image Klein (#1477, row 08) against cuBLAS."""

# The stacked text input has 20,480 features. mlp_in packs gate and up.
IMAGE_ROWS = (576, 4096)
SHAPES = (
    ("emb_in", 128, 3072, False, IMAGE_ROWS),
    ("txt_in", 20480, 3072, False, IMAGE_ROWS),
    ("q_k_v_or_out", 3072, 3072, False, IMAGE_ROWS),
    ("qkv", 3072, 9216, False, IMAGE_ROWS),
    ("mlp_in", 3072, 18432, False, IMAGE_ROWS),
    ("mlp_out", 9216, 3072, False, IMAGE_ROWS),
    ("proj_out", 3072, 128, False, IMAGE_ROWS),
)

if __name__ == "__main__":
    if not __package__:
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

    from benchmarks.operators.gemm.token_linear_benchmark import run_cli

    run_cli(SHAPES)
