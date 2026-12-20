# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Distributed transport backends (HCCL TP/CP collectives & EP transport bindings)."""

from rl_engine.distributed.transports.hccl import (
    AscendDeterministicCollective,
    CollectiveAccounting,
    CollectiveCallRecord,
    EPBufferLease,
    EPBufferLeaseState,
    EPBufferPool,
    EPTransferHandle,
    EPTransferRecord,
    EPTransportBufferInUseError,
    EPTransportCapacityError,
    EPTransportError,
    EPTransportMismatchError,
    EPTransportMode,
    EPTransportUnfinishedAccessError,
    HCCLEPTransport,
    HCCLEPTransportConfig,
    HCCLEPTransportStats,
    fixed_tree_reduce,
    fixed_tree_reduce_fp32_acc,
    fixed_tree_reduce_per_add_round,
    merge_cp_attention_partials_ordered,
)

__all__ = [
    "AscendDeterministicCollective",
    "CollectiveAccounting",
    "CollectiveCallRecord",
    "EPBufferLease",
    "EPBufferLeaseState",
    "EPBufferPool",
    "EPTransferHandle",
    "EPTransferRecord",
    "EPTransportBufferInUseError",
    "EPTransportCapacityError",
    "EPTransportError",
    "EPTransportMismatchError",
    "EPTransportMode",
    "EPTransportUnfinishedAccessError",
    "HCCLEPTransport",
    "HCCLEPTransportConfig",
    "HCCLEPTransportStats",
    "fixed_tree_reduce",
    "fixed_tree_reduce_fp32_acc",
    "fixed_tree_reduce_per_add_round",
    "merge_cp_attention_partials_ordered",
]
