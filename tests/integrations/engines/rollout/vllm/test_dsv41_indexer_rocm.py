# SPDX-License-Identifier: Apache-2.0
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture(autouse=True, scope="module")
def require_rocm():
    if not torch.version.hip or not torch.cuda.is_available():
        if os.environ.get("RLK_REQUIRE_ROCM") == "1":
            pytest.fail("ROCm GPU required")
        pytest.skip("ROCm GPU required")


FIXTURES = Path(__file__).parents[4] / "models" / "deepseek_v41" / "fixtures"


def _engine_config():
    return SimpleNamespace(
        model_config=SimpleNamespace(model=str(FIXTURES)),
        kernel_config=SimpleNamespace(monokernel=False),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        attention_config=SimpleNamespace(resolve_indexer_kv_dtype=lambda default: default),
    )


def _methods(monkeypatch, meta):
    pytest.importorskip("vllm.models.deepseek_v41.attention")
    import vllm.forward_context

    from rl_engine.integrations.engines.rollout.vllm import dsv41_indexer
    from rl_engine.models.deepseek_v41.config import DeepSeekV41Config

    monkeypatch.setattr(
        vllm.forward_context,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata=meta),
    )
    config = DeepSeekV41Config.from_json(FIXTURES / "config.json")
    return config, dsv41_indexer._mxfp4_methods(config)


def _paged_cache(blocks, block, seed):
    """uint8 [blocks, block, 132] with a padded block stride, like the shared KV pages."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    stride = block * 132 + 448
    raw = torch.randint(0, 256, (blocks * stride,), generator=g, device="cuda").to(torch.uint8)
    return raw.as_strided((blocks, block, 132), (stride, 132, 1))


def _sample(*shape, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(*shape, generator=g, device="cuda") * 3).bfloat16()


def test_paged_scoring_matches_dense_selection(monkeypatch):
    from rl_engine.backends.rocm.attention import v41_index_mxfp4 as mx
    from rl_engine.backends.rocm.attention.v41_topk import candidate_mask, stable_topk
    from rl_engine.integrations.engines.rollout.vllm.dsv41_indexer import store_keys

    block, heads, topk = 64, 32, 512
    lens = [700, 40, 1300, 9]  # two decode requests, then two prefill requests
    cache = _paged_cache(64, block, 0)
    perm = torch.randperm(64, generator=torch.Generator().manual_seed(1)).cuda()
    tables, keys, used = [], [], 0
    for i, n in enumerate(lens):
        count = -(-n // block)
        tables.append(perm[used : used + count])
        used += count
        keys.append(mx.encode(_sample(n, 128, seed=10 + i)))
        slots = tables[-1].long()[torch.arange(n, device="cuda") // block] * block + (
            torch.arange(n, device="cuda") % block
        )
        store_keys(cache, slots, keys[-1])
    width = max(len(t) for t in tables)
    table = torch.zeros(len(lens), width, device="cuda", dtype=torch.int32)
    for i, t in enumerate(tables):
        table[i, : len(t)] = t

    # Rows: decode (req 0 sees 700, req 1 sees 40), prefill req 2 (5 rows), req 3 (3 rows).
    visible = [700, 40, 1296, 1297, 1298, 1299, 1300, 0, 4, 9]
    owner = [0, 1, 2, 2, 2, 2, 2, 3, 3, 3]
    rows = len(visible)
    q = mx.encode(_sample(rows, heads, 128, seed=3))
    w = torch.randn(rows, heads, device="cuda", generator=torch.Generator("cuda").manual_seed(4))
    cu = torch.tensor([0, 1300, 1309], device="cuda", dtype=torch.int32)
    ks = torch.tensor([0] * 5 + [1300] * 3, device="cuda", dtype=torch.int32)
    ke = ks + torch.tensor(visible[2:], device="cuda", dtype=torch.int32)
    chunk = SimpleNamespace(
        block_table=table[2:],
        cu_seqlen_ks=ks,
        cu_seqlen_ke=ke,
        cu_seq_lens=cu,
        token_to_seq=torch.repeat_interleave(
            torch.arange(2, device="cuda"), torch.tensor([1300, 9], device="cuda")
        ).int(),
        total_seq_lens=1309,
        token_start=2,
        token_end=rows,
        pcp_deinterleave_idx=None,
    )
    meta = {
        "idx": SimpleNamespace(
            num_decodes=2,
            num_decode_tokens=2,
            num_prefills=2,
            decode=SimpleNamespace(
                seq_lens=torch.tensor([[700], [40]], device="cuda", dtype=torch.int32),
                block_table=table[:2],
                requires_padding=False,
            ),
            prefill=SimpleNamespace(chunks=[chunk]),
        )
    }
    _, (_, _, forward_hip) = _methods(monkeypatch, meta)

    for mode in ("dense", "write", "consume"):
        candidates = None
        if mode == "consume":
            g = torch.Generator("cuda").manual_seed(5)
            limit = torch.tensor([-(-n // 8) for n in visible], device="cuda")[:, None]
            draw = torch.randint(0, 1 << 20, (rows, 64), device="cuda", generator=g)
            candidates = torch.where(limit > 0, draw % limit.clamp_min(1), -1)
            candidates[:, ::3] = -1
            candidates = candidates.int()
        elif mode == "write":
            candidates = torch.full((rows, 64), 7, device="cuda", dtype=torch.int32)
        before = None if candidates is None else candidates.clone()
        op = SimpleNamespace(
            k_cache=SimpleNamespace(prefix="idx", kv_cache=cache),
            topk_indices_buffer=torch.full((16, topk), 9, device="cuda", dtype=torch.int32),
            topk_tokens=topk,
            candidate_blocks=candidates,
            candidate_block_size=8,
            candidate_write=mode == "write",
            skip_k_cache_insert=True,
            use_pcp=False,
            dcp_world_size=1,
        )
        out = forward_hip(op, torch.empty(rows, 1, device="cuda"), q, None, w)
        for r in range(rows):
            n = visible[r]
            scores = mx.index_logits(q[r : r + 1], keys[owner[r]][:n], w[r : r + 1])
            if mode == "consume":
                scores = scores.masked_fill(~candidate_mask(before[r : r + 1], n, 8), -torch.inf)
            expected = torch.full((topk,), -1, device="cuda", dtype=torch.int32)
            if n:
                picked = stable_topk(scores, min(topk, n))[0]
                expected[: picked.numel()] = picked
            assert torch.equal(out[r], expected), (mode, r)
            if mode == "write":
                from rl_engine.backends.rocm.attention.v41_topk import candidate_block_ids

                ids = torch.full((64,), -1, device="cuda", dtype=torch.int32)
                if n:
                    got = candidate_block_ids(scores, torch.tensor([[n]], device="cuda"), 64, 8)[0]
                    ids[: got.numel()] = got
                assert torch.equal(candidates[r], ids), r


def test_produce_k_stores_group_keys_at_actor_positions(monkeypatch):
    from rl_engine.backends.rocm.attention import v41_index_mxfp4 as mx
    from rl_engine.backends.rocm.attention.v41_transforms import rotary
    from rl_engine.backends.rocm.norm.v41_rmsnorm import rmsnorm
    from rl_engine.integrations.engines.rollout.vllm.dsv41_indexer import gather_keys
    from rl_engine.models.deepseek_v41.attention import frequencies

    ratio, block, tokens = 2, 16, 37
    cache = _paged_cache(8, block, 6)
    table = torch.tensor([[5, 2, 7]], device="cuda", dtype=torch.int32)
    positions = torch.arange(10, 10 + tokens, device="cuda")
    group = (positions + 1) // ratio - 1
    slots = torch.where(
        (positions + 1) % ratio == 0,
        table[0].long()[group.clamp_min(0) // block] * block + group.clamp_min(0) % block,
        -1,
    )
    slots[5] = -1
    meta = {"idx": SimpleNamespace(slot_mapping=slots)}
    config, (produce_k, _, _) = _methods(monkeypatch, meta)
    latent = _sample(tokens, 128, seed=7)
    gain = _sample(128, seed=8)
    layer = SimpleNamespace(
        k_cache=SimpleNamespace(prefix="idx", kv_cache=cache),
        compress_ratio=ratio,
        wk=lambda x: (x, None),
        k_norm=SimpleNamespace(weight=gain),
    )
    produce_k(layer, latent, positions, None)

    rows = ((positions + 1) % ratio == 0) & (slots >= 0)
    starts = (positions[rows] // ratio) * ratio
    cos, sin = frequencies(config, ratio, starts, 1)
    eps = config.text["rms_norm_eps"]
    expected = mx.encode(rotary(rmsnorm(latent[rows][None], gain, eps=eps), cos, sin))[0]
    got = gather_keys(cache, table, torch.zeros_like(group[rows]), group[rows])
    assert torch.equal(got, expected)


def test_installs_and_restores_on_pinned_vllm():
    pytest.importorskip("vllm.models.deepseek_v41.attention")
    from vllm.model_executor.layers.sparse_attn_indexer import SparseAttnIndexer
    from vllm.models.deepseek_v41.attention import DeepseekV4Indexer

    from rl_engine.integrations.engines.rollout.vllm import dsv41_indexer

    config = _engine_config()
    indexer_before = dict(vars(DeepseekV4Indexer))
    hip_before = vars(SparseAttnIndexer)["forward_hip"]
    with dsv41_indexer.stable_indexer_selection(config):
        assert vars(DeepseekV4Indexer)["forward_q"] is not indexer_before["forward_q"]
        assert vars(DeepseekV4Indexer)["_produce_k"] is not indexer_before["_produce_k"]
        assert vars(SparseAttnIndexer)["forward_hip"] is not hip_before
    assert dict(vars(DeepseekV4Indexer)) == indexer_before
    assert vars(SparseAttnIndexer)["forward_hip"] is hip_before


@pytest.mark.parametrize(
    "field,value",
    [
        ("kernel_config", SimpleNamespace(monokernel=True)),
        ("parallel_config", SimpleNamespace(decode_context_parallel_size=2)),
        ("attention_config", SimpleNamespace(resolve_indexer_kv_dtype=lambda default: "mxfp4")),
    ],
)
def test_unvalidated_modes_fail_closed(field, value):
    pytest.importorskip("vllm.models.deepseek_v41.attention")
    from rl_engine.integrations.engines.rollout.vllm import dsv41_indexer

    config = _engine_config()
    setattr(config, field, value)
    with pytest.raises(RuntimeError):
        with dsv41_indexer.stable_indexer_selection(config):
            pass
