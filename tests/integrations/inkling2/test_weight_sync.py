# SPDX-License-Identifier: Apache-2.0
import asyncio
import json
import sys
import types

import pytest
import torch

from rl_engine.distributed.algorithms.tensor_digest import tensor_digest
from rl_engine.integrations.common import inkling2_ws2
from rl_engine.integrations.common.inkling2_weight_sync import (
    QKVR_PROJECTIONS,
    SGLangLayout,
    SGLangPlacement,
    WeightSync,
    compare_digests,
    expected_engine_digests,
    hf_to_sglang,
    hf_to_titan,
    loop_aliases,
    pack_qkvr,
    sglang_local,
    titan_to_hf,
    validate_loop_aliases,
    w13_hf_to_titan,
    w13_titan_to_hf,
    weight_digest,
)


def aliases():
    return loop_aliases()


def test_digest_and_aliases():
    weights = {"w": torch.tensor([1.0]).bfloat16()}
    assert weight_digest(weights) != weight_digest({"w": weights["w"].float()})
    validate_loop_aliases(aliases())
    sync = WeightSync(platform="cuda")
    with pytest.raises(RuntimeError, match="GPU"):
        sync.publish(
            1,
            weight_digest(weights),
            reload=lambda: None,
            readback=lambda: weights,
            aliases=aliases,
            reset_cache=lambda: True,
        )
    with pytest.raises(RuntimeError, match="not published"):
        sync.require_version(1)


@pytest.mark.parametrize("platform", ["cuda", "rocm"])
def test_gpu_readback_and_failed_publication(platform):
    if not torch.cuda.is_available() or (torch.version.hip is not None) != (platform == "rocm"):
        pytest.skip(f"{platform} required")
    weights = {"w": torch.ones(4, device="cuda", dtype=torch.bfloat16)}
    sync = WeightSync(platform=platform)
    kw = dict(
        reload=lambda: None, readback=lambda: weights, aliases=aliases, reset_cache=lambda: True
    )
    sync.publish(1, weight_digest(weights), **kw)
    sync.require_version(1)
    with pytest.raises(RuntimeError, match="digest mismatch"):
        sync.publish(2, "a" * 64, **kw)
    with pytest.raises(RuntimeError, match="not published"):
        sync.require_version(1)


TITAN_HF = {
    "tok_embeddings.weight": "model.llm.embed.weight",
    "lm_head.weight": "model.llm.unembed.weight",
    "loop_queries.kv_queries": "model.llm.middle_cycle_cross_pass_kv_queries",
    "layers.7.attn.wq_du.weight": "model.llm.layers.7.attn.wq_du.weight",
    "layers.7.attn_query.query": "model.llm.attn_res.attn_queries.6",
    "layers.0.mlp_query.query": "model.llm.attn_res.mlp_queries.0",
    "layers.9.feed_forward.expert_bias_E": "model.llm.layers.9.mlp.gate.bias",
    "layers.9.feed_forward.routed_experts.w13.weight": "model.llm.layers.9.mlp.experts.w13_weight",
}


def test_titan_hf_names_round_trip():
    for titan, hf in TITAN_HF.items():
        assert titan_to_hf(titan) == hf
        assert hf_to_titan(hf) == titan
    assert titan_to_hf("not_a_param") is None


def test_w13_layouts():
    w = torch.arange(2 * 2 * 3 * 4).view(2, 2, 3, 4)  # [E, (gate, up), F, D]
    hf = w13_titan_to_hf(w)
    assert torch.equal(hf[:, 0::2], w[:, 0]) and torch.equal(hf[:, 1::2], w[:, 1])
    assert torch.equal(w13_hf_to_titan(hf), w)


def test_hf_to_sglang_names():
    assert hf_to_sglang("model.llm.layers.3.attn.wr_du.weight") == (
        "llm.layers.3.attn.qkvr.weight",
        3,
    )
    assert hf_to_sglang("model.llm.embed.weight") == ("llm.embed_tokens.weight", None)
    assert hf_to_sglang("model.llm.unembed.weight") == ("llm.lm_head.weight", None)
    assert hf_to_sglang("model.llm.layers.3.mlp.experts.w2_weight") == (
        "llm.layers.3.mlp.experts.w2_weight",
        None,
    )
    assert hf_to_sglang("model.mtp.layers.0.x") is None
    assert [
        hf_to_sglang(f"model.llm.layers.0.attn.{p}.weight")[1] for p in QKVR_PROJECTIONS
    ] == list(range(6))


def _projections(heads=24, kv=8, dh=128, rel=16, dim=32):
    rows = (heads * dh, kv * dh, kv * dh, heads * rel, heads * dh, heads)
    return {i: torch.full((r, dim), float(i + 1)) for i, r in enumerate(rows)}


@pytest.mark.parametrize("tp,pad", [(1, 0), (2, 4), (4, 2)])
def test_pack_qkvr_merged_column_layout(tp, pad):
    projections = _projections()
    for rank in range(tp):
        packed = pack_qkvr(projections, SGLangPlacement(attn_tp_rank=rank, attn_tp_size=tp))
        sizes = [p.shape[0] // tp for p in projections.values()]
        assert packed.shape[0] == sum(sizes) + pad
        offset = 0
        for i, size in enumerate(sizes):
            assert torch.equal(packed[offset : offset + size], projections[i].chunk(tp)[rank])
            offset += size
        assert torch.equal(packed[offset:], torch.zeros(pad, 32))


def test_sglang_local_shards():
    w13 = torch.randn(8, 2 * 6, 4)
    placement = SGLangPlacement(moe_tp_rank=1, moe_tp_size=2, moe_ep_rank=1, moe_ep_size=2)
    assert torch.equal(sglang_local("x.mlp.experts.w13_weight", w13, placement), w13[4:, 6:])
    wo = torch.randn(4, 8)
    tp2 = SGLangPlacement(attn_tp_rank=1, attn_tp_size=2)
    assert torch.equal(sglang_local("llm.layers.0.attn.wo_ud.weight", wo, tp2), wo[:, 4:])
    assert torch.equal(sglang_local("llm.lm_head.weight", wo, tp2), wo[2:])
    assert torch.equal(sglang_local("llm.layers.0.attn.k_sconv.static_w", wo, tp2), wo[:, 4:])
    assert torch.equal(sglang_local("llm.layers.0.mlp.gate.weight", wo, tp2), wo)


def _named(seed=0):
    g = torch.Generator().manual_seed(seed)
    named = [
        (f"model.llm.layers.0.attn.{p}.weight", t.to(torch.bfloat16))
        for p, t in zip(QKVR_PROJECTIONS, _projections(dim=16).values())
    ]
    named += [
        ("model.llm.embed.weight", torch.randn(64, 16, generator=g).bfloat16()),
        ("model.visual.blocks.0.w", torch.randn(4, generator=g).bfloat16()),
    ]
    return named


def test_layout_and_expected_digests():
    layout = SGLangLayout()
    done = []
    for name, tensor in _named():
        done += layout.feed(name, tensor)
    assert [n for n, _ in done] == [
        "llm.layers.0.attn.qkvr.weight",
        "llm.embed_tokens.weight",
        "visual.blocks.0.w",
    ]
    assert not layout.pending()
    placements = [SGLangPlacement(attn_tp_rank=r, attn_tp_size=2) for r in range(2)]
    expected = expected_engine_digests(_named(), placements, tensor_digest)
    assert (
        expected[placements[0]]["llm.embed_tokens.weight"]
        != expected[placements[1]]["llm.embed_tokens.weight"]
    )


def test_compare_digests_classes():
    expected = {"0/a": "1", "0/b": "2", "0/visual.x": "3", "0/c": "4"}
    actual = {"0/a": "1", "0/b": "9", "0/buf": "5"}
    result = compare_digests(expected, actual)
    assert result.matched == ["0/a"] and result.mismatched == ["0/b"]
    assert result.missing_on_engine == ["0/c"] and result.skipped_by_engine == ["0/visual.x"]
    assert result.engine_only == ["0/buf"] and not result.ok
    assert compare_digests({"a": "1"}, {"a": "1", "b": "2"}).ok


def test_publish_digests_protocol():
    sync = WeightSync(platform="rocm" if torch.version.hip else "cuda")
    calls = []
    kw = dict(
        reload=lambda: calls.append("reload"),
        aliases=aliases,
        reset_cache=lambda: calls.append("reset") or True,
    )
    result = sync.publish_digests(1, {"a": "1"}, readback=lambda: {"a": "1", "buf": "x"}, **kw)
    assert result.ok and sync.version == 1 and calls == ["reload", "reset"]
    sync.require_version(1)
    with pytest.raises(RuntimeError, match="digest mismatch"):
        sync.publish_digests(2, {"a": "1"}, readback=lambda: {"a": "2"}, **kw)
    with pytest.raises(RuntimeError, match="not published"):
        sync.require_version(1)
    assert calls[-1] == "reload" and not sync.history[-1]["ok"]
    with pytest.raises(ValueError, match="increase"):
        sync.publish_digests(2, {"a": "1"}, readback=lambda: {"a": "1"}, **kw)
    with pytest.raises(RuntimeError, match="accelerator"):
        sync.publish_digests(
            3, {"a": "1"}, readback=lambda: {"a": "1"}, on_device=lambda: False, **kw
        )
    with pytest.raises(RuntimeError, match="cache reset"):
        sync.publish_digests(
            4,
            {"a": "1"},
            readback=lambda: {"a": "1"},
            reload=lambda: None,
            aliases=aliases,
            reset_cache=lambda: None,
        )


# ---------------------------------------------------------------------------
# Miles actor hooks with fakes (no Miles / SGLang import)
# ---------------------------------------------------------------------------
class _Engine:
    def __init__(self, corrupt=None):
        self.loaded = {}
        self.corrupt = corrupt
        self.flushed = 0
        self.layout = SGLangLayout()  # packed qkvr projections may span buckets

    def load(self, bucket):
        for name, tensor in bucket:
            for sg, local in self.layout.feed(name, tensor):
                self.loaded[sg] = local.clone()

    async def check_weights(self, action, skip_list=None):
        assert action == "checksum"
        sums = {n: tensor_digest(t) for n, t in self.loaded.items()}
        if self.corrupt:
            sums[self.corrupt] = "0" * 32
        sums["llm.layers.0.mlp.gate._one"] = "buffer"
        return {
            "success": True,
            "ranks": [
                {
                    "checksums": sums,
                    "parallelism_info": [{"role": "target", "tp_rank": 0, "tp_size": 1}],
                }
            ],
        }

    async def flush_cache(self):
        self.flushed += 1


class _Protocol:
    """Like Miles' UpdateWeightFromTensor: no engine is known before ``connect``."""

    def __init__(self):
        self._ipc_gather_src = 0
        self._ipc_gather_group = object()

    def connect(self, engine):
        self._ipc_engine = engine

    def send_bucket(self, bucket):
        self._ipc_engine.load(bucket)


def _fake_miles(monkeypatch, engine, *, rank=0, connects=True, sends=True):
    actor_mod = types.ModuleType("fake_actor")

    class TorchtitanTrainRayActor:
        def init(self):
            self.trainer = object()
            self.model_parts, self.optimizers = [], []
            self._published_weight_version = 0
            self.weight_updater = types.SimpleNamespace(protocol=_Protocol())
            return 0

        def update_weights(self):
            if not connects:  # Miles' debug_train_only: returns before it connects
                return "updated"
            self.weight_updater.protocol.connect(engine)  # inside the first update, as Miles does
            for start in range(0, len(_named()) if sends else 0, 3):
                self.weight_updater.protocol.send_bucket(_named()[start : start + 3])
            self._published_weight_version += 1
            return "updated"

    actor_mod.TorchtitanTrainRayActor = TorchtitanTrainRayActor
    ipc_mod = types.ModuleType(inkling2_ws2.CUDA_IPC_MODULE)
    ipc_mod.UpdateWeightFromTensor = _Protocol
    async_mod = types.ModuleType("miles.utils.async_utils")
    async_mod.run = asyncio.run
    utils_mod = types.ModuleType("miles.utils")
    utils_mod.async_utils = async_mod
    for name, mod in {
        inkling2_ws2.CUDA_IPC_MODULE: ipc_mod,
        "miles": types.ModuleType("miles"),
        "miles.utils": utils_mod,
        "miles.utils.async_utils": async_mod,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(inkling2_ws2, "_sglang_hash", lambda: tensor_digest)
    monkeypatch.setattr(inkling2_ws2, "_rank", lambda: rank)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group=None: rank)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 1)
    return actor_mod


def test_patch_actor_is_inert_without_variables(monkeypatch):
    for key in list(__import__("os").environ):
        if key.startswith(inkling2_ws2.PREFIX):
            monkeypatch.delenv(key)
    mod = _fake_miles(monkeypatch, _Engine())
    native = mod.TorchtitanTrainRayActor.init
    inkling2_ws2.patch_actor(mod)
    assert mod.TorchtitanTrainRayActor.init is native


@pytest.mark.parametrize("corrupt", [None, "llm.layers.0.attn.qkvr.weight"])
def test_weight_sync_check_end_to_end(monkeypatch, tmp_path, corrupt):
    monkeypatch.setenv(inkling2_ws2.WEIGHT_SYNC_CHECK, "enforce")
    monkeypatch.setenv(inkling2_ws2.WEIGHT_SYNC_DIR, str(tmp_path))
    engine = _Engine(corrupt)
    mod = _fake_miles(monkeypatch, engine)
    inkling2_ws2.patch_actor(mod)
    actor = mod.TorchtitanTrainRayActor()
    actor.init()
    if corrupt:
        with pytest.raises(RuntimeError, match="digest mismatch"):
            actor.update_weights()
        assert engine.flushed == 0
        return
    assert actor.update_weights() == "updated"
    assert actor.update_weights() == "updated"
    lines = [json.loads(row) for row in open(tmp_path / "weight-sync-rank0.jsonl")]
    assert [x["version"] for x in lines] == [1, 2] and all(x["ok"] for x in lines)
    assert lines[0]["matched"] == 3 and lines[0]["skipped_by_engine"] == 0
    assert lines[0]["engine_only"] == ["0/llm.layers.0.mlp.gate._one"]
    assert engine.flushed == 2 and actor._rlk_sync.sync.version == 2


def _checked_actor(monkeypatch, tmp_path, engine, mode="enforce", **fake):
    monkeypatch.setenv(inkling2_ws2.WEIGHT_SYNC_CHECK, mode)
    monkeypatch.setenv(inkling2_ws2.WEIGHT_SYNC_DIR, str(tmp_path))
    mod = _fake_miles(monkeypatch, engine, **fake)
    inkling2_ws2.patch_actor(mod)
    actor = mod.TorchtitanTrainRayActor()
    actor.init()
    return actor


def test_weight_sync_check_records_a_bad_first_sync(monkeypatch, tmp_path):
    engine = _Engine("llm.layers.0.attn.qkvr.weight")
    actor = _checked_actor(monkeypatch, tmp_path, engine, mode="record")
    assert actor.update_weights() == "updated"
    (row,) = [json.loads(line) for line in open(tmp_path / "weight-sync-rank0.jsonl")]
    assert row["version"] == 1 and row["ok"] is False and "digest mismatch" in row["error"]
    assert engine.flushed == 0 and actor._rlk_sync.sync.version is None


def test_weight_sync_check_leaves_other_ranks_of_an_engine_to_its_sender(
    monkeypatch, tmp_path, capfd
):
    engine = _Engine()
    actor = _checked_actor(monkeypatch, tmp_path, engine, rank=1)
    assert [actor.update_weights(), actor.update_weights()] == ["updated", "updated"]
    assert engine.flushed == 0 and not (tmp_path / "weight-sync-rank1.jsonl").exists()
    assert "not checked" not in capfd.readouterr().err


def test_weight_sync_check_says_when_a_rank_has_no_engine(monkeypatch, tmp_path, capfd):
    actor = _checked_actor(monkeypatch, tmp_path, _Engine(), connects=False)
    assert [actor.update_weights(), actor.update_weights()] == ["updated", "updated"]
    assert not (tmp_path / "weight-sync-rank0.jsonl").exists()
    assert capfd.readouterr().err.count("weight sync not checked") == 2


def test_weight_sync_check_refuses_an_update_that_sent_nothing(monkeypatch, tmp_path):
    actor = _checked_actor(monkeypatch, tmp_path, _Engine(), sends=False)
    with pytest.raises(RuntimeError, match="no weights"):
        actor.update_weights()


def test_failed_update_voids_the_published_version(monkeypatch, tmp_path):
    engine = _Engine()
    actor = _checked_actor(monkeypatch, tmp_path, engine, mode="record")
    actor.update_weights()
    assert actor._rlk_sync.sync.version == 1

    def broken(bucket):
        raise RuntimeError("engine is gone")

    engine.load = broken
    with pytest.raises(RuntimeError, match="engine is gone"):
        actor.update_weights()
    assert actor._rlk_sync.sync.version is None
