# SPDX-License-Identifier: Apache-2.0
"""Opt-in verl external module for the Qwen4 VeOmni recipe."""

import os
from pathlib import Path

from rl_engine.models.qwen4.spec import HF_REVISION, Qwen4Spec

from . import DEFAULT_KV_RECIPE_ID, VeOmniBringupConfig, register_qwen4_verl_veomni

# Check the released metadata before verl resolves AutoConfig in each process.
checkpoint = Path(os.environ["CHECKPOINT"])
Qwen4Spec.from_metadata(
    "huggingface",
    HF_REVISION,
    (checkpoint / "config.json").read_bytes(),
    (checkpoint / "tokenizer_config.json").read_bytes(),
    trust_remote_code=True,
)
enabled = {"on": True, "off": False}[os.environ["KV_FP4"]]
register_qwen4_verl_veomni(
    VeOmniBringupConfig(
        kv_fp4_enabled=enabled,
        kv_recipe_id=DEFAULT_KV_RECIPE_ID if enabled else None,
        require_cuda_kv_backend=enabled,
        ep_size=int(os.environ["EP_SIZE"]),
        sp_size=int(os.environ["SP_SIZE"]),
        ple_parallel_size=int(os.environ["PLE_PARALLEL_SIZE"]),
    )
)
