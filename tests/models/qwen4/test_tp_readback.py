# SPDX-License-Identifier: Apache-2.0
"""Unpack TP2 parameter views independently of any model loader."""

from contextlib import nullcontext
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch import nn

from rl_engine.models.qwen4 import checkpoint as ck
from rl_engine.models.qwen4 import tp_readback as tp

BASE = "model.language_model.layers."
GDN = BASE + "0.linear_attn."
QSA = BASE + "3.self_attn."
EXPERT = BASE + "0.mlp.experts."
REV = ck.REVISIONS["huggingface"]


def _rows(*pairs):
    return torch.cat([torch.full((n, 1), val, dtype=torch.bfloat16) for n, val in pairs])


@pytest.mark.parametrize("conv", [True, False])
def test_gdn_local_qkv_order(conv):
    shards = []
    for r in range(2):
        qkv = _rows((1024, r), (1024, r + 2), (2048, r + 4))
        shards.append(qkv if conv else torch.cat((qkv, _rows((2048, r + 6)))))
    key = GDN + ("conv1d.weight" if conv else "in_proj_qkvz.weight")
    restored = dict(tp._restore(key, *shards))
    qkv = restored[GDN + ("conv1d.weight" if conv else "in_proj_qkv.weight")]
    assert qkv[:, 0].tolist() == [i for i in range(6) for _ in range(1024 if i < 4 else 2048)]
    if not conv:
        assert restored[GDN + "in_proj_z.weight"][:, 0].tolist() == [6] * 2048 + [7] * 2048


def test_qsa_replicated_indexer():
    parts = [_rows((4096, r), (256, r + 2), (256, r + 4), (640, 6)) for r in range(2)]
    key = QSA + "qkv_proj.weight"
    out = dict(tp._restore(key, *parts))
    assert out[QSA + "indexer.index_qk_proj.weight"].shape == (640, 1)
    for i, label in enumerate("qkv"):
        assert out[f"{QSA}{label}_proj.weight"][:, 0].unique().tolist() == [2 * i, 2 * i + 1]
    parts[1].view(torch.int16)[-1] ^= 1
    with pytest.raises(ValueError, match="divergent"):
        dict(tp._restore(key, *parts))


@pytest.mark.parametrize(
    "proj,width", [("linear_attn.in_proj_ba", 16), ("mlp.shared_expert.gate_up_proj", 256)]
)
def test_adjacent_packed_heads(proj, width):
    parts = [_rows((width, r), (width, r + 2)) for r in range(2)]
    a, b = dict(tp._restore(BASE + "0." + proj + ".weight", *parts)).values()
    assert a[:, 0].tolist() == [0] * width + [1] * width
    assert b[:, 0].tolist() == [2] * width + [3] * width


def test_cutlass_expert_postprocessing(monkeypatch):
    monkeypatch.setattr(tp, "_EXPERT_SHAPES", {"w13_weight": (2, 4, 3), "w2_weight": (2, 3, 2)})
    gate, up = torch.arange(48).reshape(2, 2, 4, 3).bfloat16()
    down = torch.arange(24).reshape(2, 3, 4).bfloat16()
    # The backend swaps the two projection blocks after receiving TP-local rows.
    w13 = [torch.cat((u, g), dim=1) for g, u in zip(gate.chunk(2, 1), up.chunk(2, 1), strict=True)]
    name = EXPERT + "routed_experts."
    out = dict(tp._restore(name + "w13_weight", *w13))
    out.update(tp._restore(name + "w2_weight", *down.chunk(2, 2)))
    assert len(out) == 6
    for i in range(2):
        for label, matrix in (("gate", gate), ("up", up), ("down", down)):
            assert torch.equal(out[f"{EXPERT}{i}.{label}_proj.weight"], matrix[i])
    with pytest.raises(ValueError, match="expert shape"):
        dict(tp._restore(name + "w13_weight", *down.chunk(2, 2)))


def test_padding_and_replicas():
    name = BASE + "0.attn_hyper_connection.input_mix_weight_down_block_inject.weight"
    parts = [_rows((260, 1), (12, r)).expand(-1, 8192) for r in range(2)]
    assert len(dict(tp._restore(name, *parts))) == 2
    value = torch.tensor([-0.0], dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="divergent"):
        dict(tp._restore("model.language_model.norm.weight", value, -value))
    with pytest.raises(ValueError, match="different TP"):
        dict(tp._restore(GDN + "A_log", value, value.float()))


def test_strided_singleton_replica_compares_raw_bytes():
    left = torch.zeros(2, dtype=torch.bfloat16)[::2]
    right = torch.zeros(3, dtype=torch.bfloat16)[::3]
    assert tp._replica("norm", left, right) is left
    right[0] = -0.0
    with pytest.raises(ValueError, match="divergent TP replicas"):
        tp._replica("norm", left, right)


def _register(module, name, value, *, buffer=False):
    *parts, key = name.split(".")
    for part in parts:
        if not hasattr(module, part):
            module.add_module(part, nn.Module())
        module = getattr(module, part)
    if buffer:
        module.register_buffer(key, value)
    else:
        module.register_parameter(key, nn.Parameter(value, requires_grad=False))
    return module


def _worker(rank, store):
    dist.init_process_group(
        "gloo", init_method=store, rank=rank, world_size=2, timeout=timedelta(seconds=60)
    )
    try:
        ck._ROWS, ck._WIDTH = 3, 2
        model = nn.Module()
        full = torch.arange(128 * 3 * 2).reshape(-1, 2).bfloat16()
        table = _register(model, ck._TABLE + "weight", full.chunk(2)[rank].clone())
        table.shard_indices = SimpleNamespace(
            org_vocab_start_index=192 * rank, org_vocab_end_index=192 * (rank + 1)
        )
        for name in ck._BUFFERS:
            _register(model, name, torch.arange(3), buffer=True)
        vec = torch.arange(-16, 16).bfloat16()
        gdn = _register(model, GDN + "A_log", vec.chunk(2)[rank])
        _register(model, GDN + "norm.weight", torch.ones(8).bfloat16())
        _register(model, GDN + "out_proj.weight", torch.full((2, 2), rank, dtype=torch.bfloat16))

        def capture(backend="flashinfer_cutlass", **kwargs):
            return tp.capture_rollout_tp2(
                model, revision=REV, moe_backend=backend, cpu_group=dist.group.WORLD, **kwargs
            )

        # Each failure originates on one rank. Both must raise and remain in sync.
        for failing_rank, target, method, error in (
            (1, tp, "_inventory", TypeError("bad inventory")),
            (1, gdn.A_log, "detach", TypeError("bad staging")),
            (0, tp, "_restore", KeyError("bad restore")),
        ):
            fault = patch.object(target, method, side_effect=error)
            with fault if rank == failing_rank else nullcontext():
                with pytest.raises(ValueError, match=f"TP rank {failing_rank}: .*{error.args[0]}"):
                    capture()
        with pytest.raises(ValueError, match="inconsistent TP"):
            capture(fp32_a_log=bool(rank))
        with pytest.raises(ValueError, match="expected nonempty torch.float32"):
            capture(fp32_a_log=True)
        result = capture()
        if rank == 0:
            records = result["tensors"]
            assert records[GDN + "A_log"] == ck._tensor_record(vec)
            assert records[GDN + "out_proj.weight"] == ck._tensor_record(
                torch.tensor([[0, 0, 1, 1]] * 2).bfloat16()
            )
            for key, shard in zip(ck._TABLES, full.split(3), strict=True):
                assert records[key] == ck._tensor_record(shard)
        else:
            assert result is None
        gdn.A_log = nn.Parameter(gdn.A_log.float(), requires_grad=False)
        with pytest.raises(ValueError, match="expected nonempty torch.bfloat16"):
            capture()
        widened = capture(fp32_a_log=True)
        if rank == 0:
            assert widened["tensors"][GDN + "A_log"] == ck._widened_record(vec)
        else:
            assert widened is None
            model.get_parameter(GDN + "norm.weight").view(torch.int16)[0] ^= 1
        with pytest.raises(ValueError, match="divergent TP"):
            capture(fp32_a_log=True)
        with pytest.raises(ValueError, match="flashinfer_cutlass"):
            capture("auto" if rank else "flashinfer_cutlass")
        if rank:
            table.shard_indices.org_vocab_start_index -= 1
        with pytest.raises(ValueError, match="ETP2 vocabulary"):
            capture()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_two_live_cpu_ranks(tmp_path):
    torch.multiprocessing.spawn(_worker, args=((tmp_path / "store").as_uri(),), nprocs=2)
