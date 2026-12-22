# SPDX-License-Identifier: Apache-2.0
"""Explicit torch_npu composition. No CPU or extension fallback."""

from rl_engine.ops.loss.chunked_grpo import ChunkedGRPO


class AscendChunkedGRPO(ChunkedGRPO):
    device_type = "npu"
    backend = "ascend.torch_npu.chunked_grpo"
