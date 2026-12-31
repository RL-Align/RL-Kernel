# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Benchmark token linear for Qwen-Image 2.1 (#1475, row 09) against cuBLAS."""

IMAGE_ROWS = (1024, 4096)
# One timestep per sample, optionally followed by t=0. Image lengths stress the same GEMMs.
CONDITION_ROWS = (1, 2, *IMAGE_ROWS)
SHAPES = (
    ("timestep_in", 256, 4096, False, CONDITION_ROWS),
    ("shared_modulation", 4096, 16384, False, CONDITION_ROWS),
    ("img_in", 64, 4096, False, IMAGE_ROWS),
    # Q, K, V, attention out and both txt_in projections share one shape.
    ("attn_or_txt_in", 4096, 4096, False, IMAGE_ROWS),
    # Packed QKV has the same shape as either FFN gate or up.
    ("qkv_or_ffn_up", 4096, 12288, False, IMAGE_ROWS),
    ("gate_up", 4096, 24576, False, IMAGE_ROWS),
    ("ffn_down", 12288, 4096, False, IMAGE_ROWS),
    ("proj_out", 4096, 64, False, IMAGE_ROWS),
)

if __name__ == "__main__":
    if not __package__:
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

    from benchmarks.operators.gemm.token_linear_benchmark import run_cli

    run_cli(SHAPES)
