# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Portable evidence API; runtime-specific adapters are loaded only for live replay."""

from .capture.core import fingerprint
from .capture.evidence import Capture
from .capture.auto import AutoCapture, ModuleBoundary, auto_capture, prepare_auto
from .capture.events import EventCapture, LogicalTensor
from .discovery.capture import DiscoverCapture
from .capture.shards import ShardSet, TensorShard, parallel_tensor
from .runtime.megatron import load_megatron_model, megatron_weight_shards
from .capture.decode import DecodeCapture, paged_kv
from .capture.routing import RoutedTensor, moe_dispatch
from .capture.graph import GraphCapture
from .capture.probes import FusedCapture
from .capture.training import TrainingCapture
