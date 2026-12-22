# SPDX-License-Identifier: Apache-2.0
"""Use torch_npu index_select and unique index_copy_ on the input NPU."""

from rl_engine.ops.packing.training import TrainingPack


class AscendTrainingPack(TrainingPack):
    device_type = "npu"
