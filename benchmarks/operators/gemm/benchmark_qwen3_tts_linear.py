# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Benchmark token linear for Qwen3-TTS 0.6B (#1478, row 08) against cuBLAS."""

from benchmarks.operators.gemm.token_linear_benchmark import run

# Synthetic full sequence: 512 text tokens, 360 frames and 8 extra positions.
# VeRL-Omni drops the last row after the frozen text projection.
DECODE_ROWS = (1, 8)
TEXT_ROWS = (*DECODE_ROWS, 512 + 360 + 8)
TALKER_ROWS = (*DECODE_ROWS, TEXT_ROWS[-1] - 1)
SHAPES = (
    ("text_fc1", 2048, 2048, True, TEXT_ROWS),
    ("text_fc2", 2048, 1024, True, TEXT_ROWS),
    ("q", 1024, 2048, False, TALKER_ROWS),
    ("k_or_v", 1024, 1024, False, TALKER_ROWS),
    ("qkv", 1024, 4096, False, TALKER_ROWS),
    ("out", 2048, 1024, False, TALKER_ROWS),
    ("gate_up_half_or_codec_head", 1024, 3072, False, TALKER_ROWS),
    ("gate_up", 1024, 6144, False, TALKER_ROWS),
    ("ffn_down", 3072, 1024, False, TALKER_ROWS),
)

if __name__ == "__main__":
    run(SHAPES, decode_rows=DECODE_ROWS)
