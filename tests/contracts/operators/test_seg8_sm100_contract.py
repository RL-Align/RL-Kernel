# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Contract ``seg8_fp32_sm100.v1`` without a GPU: the source digest the evidence ids name, the shared
segment rule, and the ids an SM100 build reports (they must differ from every SM90 id)."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

from rl_engine.contracts.operators import seg8_gemm, seg8_sm100

ROOT = Path(__file__).resolve().parents[3]
IDS = """
import json, sys
import rl_engine.backends.extension as extension
if sys.argv[1] == "sm100":
    extension.sm100_build = lambda: True
from rl_engine.models.muse_glimmer import gen2, gen2_lora
from rl_engine.ops import muse_overlay
print(json.dumps({
    "contract": gen2.strict_contract("base", frozenset(gen2.OPS)),
    "gen2": gen2.kernel_ids(frozenset(gen2.OPS)),
    "lora": [gen2_lora.LORA_CONTRACT, gen2_lora.LORA_KERNEL_ID],
    "overlay": [op.kernel_id() for op in muse_overlay.OPS.values()],
}))
"""


def test_source_id_is_the_digest_of_the_kernel_sources():
    digest = hashlib.sha1()
    for name in seg8_sm100.SOURCES:
        digest.update((ROOT / name).read_bytes())
    assert digest.hexdigest() == seg8_sm100.SOURCE_ID, "update SOURCE_ID with the kernel sources"


def test_the_segment_rule_is_shared_with_sm90():
    assert seg8_sm100.SEGMENTS == seg8_gemm.SEGMENTS == 8
    assert seg8_sm100.CONTRACT_VERSION != seg8_gemm.CONTRACT_VERSION


def _ids(build):
    code = subprocess.run(
        [sys.executable, "-c", IDS, build], cwd=ROOT, capture_output=True, text=True, check=True
    )
    return json.loads(code.stdout.splitlines()[-1])


def test_no_evidence_id_of_an_sm100_build_names_an_sm90_kernel():
    ids = _ids("sm100")
    assert ids["contract"] == "base+gen2.sm100.seg8v1.qkvgf2v1.gateupf5v1.resf1v1.lorav1"
    text = json.dumps(ids)
    assert "sm90" not in text and "wgmma" not in text
    assert all("sm100" in i for i in ids["gen2"])
    assert ids["lora"][0] == seg8_sm100.LORA_CONTRACT_VERSION
