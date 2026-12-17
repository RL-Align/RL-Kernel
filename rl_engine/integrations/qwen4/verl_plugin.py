# SPDX-License-Identifier: Apache-2.0
"""Opt in via VERL_USE_EXTERNAL_MODULES in both trainer and Ray actors.

Set RLK_QWEN4_CAPTURE_QSA=1 only for eager R3 replay in a dedicated
Qwen4 pool. Capture serializes requests and bypasses prefix reads.
"""

import os

from .verl_rollout import register

register(capture=os.environ.get("RLK_QWEN4_CAPTURE_QSA") == "1")
