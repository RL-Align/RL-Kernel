# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the run_8x.sh referee bridge at DP > 1 (rel/8x-fixes). The gate numbers microbatches per
(rollout, DP rank) and Miles dumps one train_data file per rank, so the 8x DP4 run has 4 x microbatch 0..m-1 per
step and <rid>_0..3.pt; the 2x rehearsal (DP1) never produced that layout."""

import json
from pathlib import Path

import pytest

from rl_engine.integrations.orchestrators.miles.muse_glimmer import m2_layout

DIGESTS = [f"{i:064x}" for i in range(1, 10)]


def _run(tmp_path: Path, dp: int, steps: int = 3, mbs_per_rank: int = 2) -> Path:
    run = tmp_path / f"run-dp{dp}"
    (run / "gate").mkdir(parents=True)
    (run / "readback").mkdir()
    for rank in range(dp):
        with open(run / "gate" / f"gate-rank{rank}.jsonl", "w") as fh:
            for rid in range(steps):
                for mb in range(mbs_per_rank):
                    fh.write(json.dumps(dict(
                        rollout_id=rid, rank=rank, microbatch=mb, samples=1, sample_lengths=[5], tokens=4,
                        mismatches=0, nonfinite=0, k3_sum=0.0, mismatch_positions=[], adapter_ack=True,
                        rollout_slot_sha256=DIGESTS[rid])) + "\n")
    with open(run / "readback" / "adapter-trainer-rank0.jsonl", "w") as fh:
        for i in range(steps):  # export i+1 follows rollout i; the last trained step has no export (Miles)
            fh.write(json.dumps(dict(export_index=i, sha256=DIGESTS[i], rollout_id=i - 1 if i else None)) + "\n")
    with open(run / "readback" / "sglang-gpu4-1.jsonl", "w") as fh:
        fh.write(json.dumps(dict(model_module="rl_engine.x", strict_marker=True)) + "\n")
    return run


@pytest.mark.parametrize("dp", [1, 2, 4])
def test_bridge_accepts_per_rank_microbatch_numbering(tmp_path, dp):
    res = m2_layout.bridge(_run(tmp_path, dp))
    assert res["judged"] == 2 and res["bundle_fail"] == []
    lines = [json.loads(x) for x in (tmp_path / f"run-dp{dp}" / "m2" / "metrics.jsonl").read_text().splitlines()]
    assert [ln["rlk/gate/microbatches"] for ln in lines] == [2 * dp, 2 * dp]
    assert all(len(ln["rlk/gate/compared_lengths"]) == 2 * dp for ln in lines)


def test_bridge_still_refuses_gaps_and_duplicates(tmp_path):
    run = _run(tmp_path, 4)
    with open(run / "gate" / "gate-rank2.jsonl", "a") as fh:  # rank 2 logs microbatch 1 of rollout 0 twice
        fh.write(json.dumps(dict(rollout_id=0, rank=2, microbatch=1, samples=1, sample_lengths=[5], tokens=4,
                                 mismatches=0, nonfinite=0, k3_sum=0.0, mismatch_positions=[])) + "\n")
    with pytest.raises(m2_layout.LayoutError, match="rank 2: microbatch numbering"):
        m2_layout.bridge(run)
    run = _run(tmp_path / "b", 4)
    (run / "gate" / "gate-rank1.jsonl").unlink()  # a DP rank without gate records
    with pytest.raises(m2_layout.LayoutError, match=r"DP ranks \[0, 2, 3\]"):
        m2_layout.bridge(run)


def test_offline_ncc_checks_every_rank_file(tmp_path):
    torch = pytest.importorskip("torch")
    td = tmp_path / "dump" / "train_data"
    td.mkdir(parents=True)
    for rid in range(2):
        for rank in range(4):
            lp = [torch.linspace(-3.0, -0.1, 40, dtype=torch.float32) - 0.01 * (rank + i) for i in range(2)]
            m = [torch.ones(40) for _ in range(2)]
            torch.save({"rollout_data": {"log_probs": lp, "rollout_log_probs": [x.clone() for x in lp],
                                         "loss_masks": m}}, td / f"{rid}_{rank}.pt")
    res = m2_layout.offline_ncc(tmp_path, 8)
    assert res["ranks"] == 4 and res["pass"] is True
    assert [s["samples"] for s in res["steps"].values()] == [8, 8]
    (td / "1_3.pt").unlink()
    with pytest.raises(m2_layout.LayoutError, match="differ or have gaps"):
        m2_layout.offline_ncc(tmp_path, 8)
