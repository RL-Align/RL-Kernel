# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 37 on CPU: the quantized-collective audit arm and the strict-profile gate.

The audit arm is report-only. These tests check what is exact: the INT8 wire format, the byte and
call accounting, the fail-closed selection and that the strict path never reaches the audit
arithmetic. Drift numbers are not asserted beyond sanity bounds.
"""

from __future__ import annotations

import os
import pathlib
import socket
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rl_engine.models.vidu_s3 import parallel as par
from rl_engine.models.vidu_s3 import quantized_collectives as qc

ROOT = pathlib.Path(__file__).resolve().parents[3]

# ----------------------------------------------------------------------------- single process


def test_selection_fails_closed():
    assert qc.select_collectives("strict") == frozenset()
    assert qc.select_collectives("audit", ("qkv_int8", "moe_fused")) == {"qkv_int8", "moe_fused"}
    for profile, arms in (("strict", ("qkv_int8",)), ("audit", ("fp8",)), ("fast", ()), ("", ())):
        with pytest.raises(ValueError):
            qc.select_collectives(profile, arms)
    with pytest.raises(ValueError):
        with qc.instrument(qc.CollectiveLog(), frozenset({"fp8"})):
            pass


def test_strict_modules_do_not_import_the_audit_arm():
    for name in ("tp_block.py", "parallel.py"):
        text = (ROOT / "rl_engine/models/vidu_s3" / name).read_text()
        assert "quantized_collectives" not in text, name


def test_quantize_rows_follows_the_released_rule():
    x = torch.zeros(3, 200)
    x[0, :2] = torch.tensor([127.0, 0.5])  # scale 1.0: 0.5 -> 0 (half to even)
    x[0, 2:4] = torch.tensor([1.5, -2.5])  # 1.5 -> 2, -2.5 -> -2
    x[1, 0] = 3.0e-3
    q, s = qc.quantize_rows(x)
    assert q.dtype == torch.int8 and q.shape == (3, 256) and s.dtype == torch.float32
    assert s[0].item() == 127.0 * (1.0 / 127.0)
    assert q[0, :4].tolist() == [127, 0, 2, -2]
    assert s[2] == torch.tensor(1.0e-8) * (1.0 / 127.0)  # all-zero row: scale floor (fp32)
    assert not q[:, 200:].any() and not q[2].any()
    assert q.abs().max() <= 127
    # smoothing multiplies before the row max
    inv = torch.full((256,), 2.0)
    q2, s2 = qc.quantize_rows(x, inv)
    assert torch.equal(q2, q) and torch.allclose(s2[0], 2 * s[0])


def test_roundtrip_error_is_half_a_step():
    torch.manual_seed(0)
    x = torch.randn(17, 4096)
    q, s = qc.quantize_rows(x)
    back = qc.dequantize_rows(q, s, 4096, torch.float32)
    assert ((back - x).abs() <= 0.5 * s[:, None] * (1 + 1e-5)).all()


def test_pack_unpack_is_exact():
    torch.manual_seed(1)
    q, s = qc.quantize_rows(torch.randn(5, 300))
    pkt = qc.pack_rows(q, s)
    assert pkt.dtype == torch.uint8 and pkt.shape == (5, 384 + 4)
    q2, s2 = qc.unpack_rows(pkt, 384)
    assert torch.equal(q2, q) and torch.equal(s2, s)


def test_strict_tp1_block_never_reaches_the_audit_arithmetic():
    from benchmarks.distributed import vidu_s3_ws2_matrix as ws2
    from benchmarks.vidu_s3 import row37_quantized_collectives_audit as bench

    cfg = bench.small_cfg()
    device = torch.device("cpu")
    w = ws2.gpu_weights(cfg, 1, 5, device)
    fx = ws2.fixture(cfg, w, 6, device)
    call = ws2.run_block(cfg, w, 1, fx, par.SINGLE)
    before = qc.audit_call_counts()
    _, log = bench.run_cell(call, frozenset(), cfg)
    assert qc.audit_call_counts() == before
    s = log.summary()
    assert set(s["dtypes"]) <= {"bfloat16", "float32"}
    assert s["calls"]["gather_sequence"] > 0 and s["total_recv_bytes"] == 0
    # the patches are gone after the context
    assert par.gather_sequence.__module__ == par.__name__


# ----------------------------------------------------------------------------- multi process


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _worker(rank: int, world: int, port: int) -> None:
    torch.set_num_threads(1)  # ranks share the host: avoid thread oversubscription
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        from benchmarks.vidu_s3 import row37_quantized_collectives_audit as bench

        tp = par.TPGroup(world, rank, dist.group.WORLD)
        # the quantized gather delivers exactly what quantizing the full tensor gives
        torch.manual_seed(3)
        x = torch.randn(13, 300)
        mine = par.split_sequence(x, tp)
        q, s, recv = qc.gather_quantized_rows(mine, 13, tp)
        q_ref, s_ref = qc.quantize_rows(x)
        assert torch.equal(q, q_ref) and torch.equal(s, s_ref)
        counts = par.sequence_counts(13, world)
        assert recv == (13 - counts[rank]) * (384 + 4)

        # BF16 reduce-scatter fallback: sum of the contributions in BF16, my tokens
        parts = [torch.randn(13, 6).to(torch.bfloat16) for _ in range(world)]
        got, recv = qc.reduce_scatter_bf16(parts[rank].contiguous(), tp)
        want = sum(p.float() for p in parts)
        assert got.shape[0] == counts[rank]
        start = par.sequence_offsets(counts)[rank]
        assert torch.allclose(got.float(), want[start : start + counts[rank]], atol=0.1)
        assert recv == (world - 1) * counts[rank] * 6 * 2

        # the benchmark cells at this world size
        args = bench.build_parser().parse_args(["--device", "cpu", "--small", "--tp", "1,2,4"])
        cfg = bench.small_cfg()
        res: dict[str, Any] = bench.measure(args, cfg, rank, world, torch.device("cpu"))
        again = bench.measure(args, cfg, rank, world, torch.device("cpu"))
        assert bench.digest_of(res) == bench.digest_of(again)
        assert res["gates"]["pass"], res["gates"]
        assert res["config"]["tp_sizes_run"] == [t for t in (1, 2, 4) if t <= world]
        k, row = cfg.hidden_size, 2 * cfg.hidden_size
        for size_key, layers in res["tp"].items():
            size = int(size_key)
            for cell in layers.values():
                for arm in cell["arms"].values():
                    if "not_applicable" in arm:
                        continue
                    b = arm["bytes_vs_strict"]
                    if size > 1 and "qkv_gather" in b:
                        assert b["qkv_gather"]["ratio"] == (k + 4) / row
                    if size > 1 and "moe_reduce_scatter" in b:
                        assert b["moe_reduce_scatter"]["ratio"] == 1.0 / (2 * cfg.top_k)
                    if size == 1:
                        assert arm["collectives"]["total_recv_bytes"] == 0
                    for d in arm["drift"].values():
                        assert 0.0 <= d["rel_l2"] < 1.0 and d["max_abs"] < 8.0
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world", [2, 4])
def test_audit_arm_cells_over_gloo(world):
    mp.spawn(_worker, args=(world, _free_port()), nprocs=world, join=True)
