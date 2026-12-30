# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Vidu S3 (RFC #1015): streaming block-causal audio-video DiT.

- ``config``: released geometry and per-variant numeric flags (fail closed).
- ``loader``: read one block from a local BF16 checkpoint, unsharding TP4 Pro tensors.

No weights or weight-derived tensors are shipped with RL-Kernel.
"""
