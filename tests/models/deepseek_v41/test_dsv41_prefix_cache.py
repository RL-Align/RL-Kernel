# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for DSv4.1-1214 CUDA multi-turn parallel-tool-call prefix-cache replay (#1125 07).

CPU tests verify ``PrefixCacheStore`` capture/restore, odd/even ratio-2 open-pair carry,
CoW partial-tail block isolation, Engram 2/3/4-gram lookback windows, and ``ScratchStatePool``.
CUDA SM90 tests verify 0-mismatch byte equality (``max_abs_diff == 0.0`` on FP32 logprobs,
final hidden states, and all layer mHC streams) between prefix-cache HIT and cold-prefill MISS
across odd/even prefix cuts, multi-turn parallel tool calls, CoW branches, mixed HIT/MISS
batches, and post-HIT decode CUDA graphs, plus drift-control detection.
"""

from __future__ import annotations

import pytest
import torch

from rl_engine.integrations.dsv41.engine_caches import (
    EngineLayer,
    PrefixCacheStore,
    ScratchStatePool,
    StepCaches,
    build_prefix_lookback,
    engram_windows,
)
from rl_engine.models.deepseek_v41 import Dsv41Config, toy_config
from rl_engine.models.deepseek_v41.engram import ngram_windows, prefix_lookback_windows

# --------------------------------------------------------------------------- CPU unit tests


def _make_cpu_engine_layers(cfg: Dsv41Config, reqs: int, max_len: int, seed: int = 0):
    gen = torch.Generator().manual_seed(seed)
    n_blocks = reqs * (-(-max_len // 32) + 2) + 4
    layers: list[EngineLayer] = []
    for i in range(cfg.num_hidden_layers):
        role = cfg.layer_role(i)
        swa = torch.randint(0, 255, (n_blocks, 32, 584), generator=gen, dtype=torch.uint8)
        w_swa = -(-max_len // 32) + 1
        swa_t = (torch.randperm(n_blocks - 1, generator=gen)[: reqs * w_swa] + 1).view(reqs, w_swa)
        el = EngineLayer(swa=swa, swa_table=swa_t.int())
        if role.ratio and role.kv_source == i:
            per = 64 // role.ratio
            kv = torch.randint(0, 255, (n_blocks, per, 584), generator=gen, dtype=torch.uint8)
            idx_k = torch.randint(0, 255, (n_blocks, per, 132), generator=gen, dtype=torch.uint8)
            w_kv = -(-max_len // 64) + 1
            kv_t = (torch.randperm(n_blocks - 1, generator=gen)[: reqs * w_kv] + 1).view(reqs, w_kv)
            el.kv, el.kv_table = kv, kv_t.int()
            el.idx_k, el.idx_k_table = idx_k, kv_t.int()
            if role.ratio > 1:
                ring = torch.randn(n_blocks, 8, 1024, generator=gen, dtype=torch.float32)
                el.ring = ring
                el.ring_blocks = torch.randperm(n_blocks, generator=gen)[:reqs].long()
        layers.append(el)
    return layers


@pytest.mark.parametrize("prefix_len", [1, 2, 3, 63, 64, 127, 128, 129, 191])
def test_prefix_cache_store_capture_restore_cow_and_ratio2_carry_cpu(prefix_len: int):
    cfg = Dsv41Config.from_dict({**toy_config(vocab_size=1024), "moe_intermediate_size": 256})
    layers = _make_cpu_engine_layers(cfg, reqs=3, max_len=256, seed=prefix_len)
    store = PrefixCacheStore(cfg)

    prefix_ids = list(range(10, 10 + prefix_len))
    snap = store.capture(prefix_ids, layers, req_row=0)
    assert snap.prefix_len == prefix_len
    assert len(store) == 1

    # Layer 1 is FULL ratio-2 KV source in toy_config
    l1_snap = snap.layers[1]
    if prefix_len % 2 == 1:
        assert l1_snap.open_pair_state is not None
        assert l1_snap.open_pair_positions == (prefix_len - 1,)
    else:
        assert l1_snap.open_pair_state is None
        assert l1_snap.open_pair_positions == ()

    # Lookup finds longest prefix leaving >= 1 suffix token
    full_ids = prefix_ids + [99, 100, 101]
    found = store.lookup(full_ids)
    assert found is snap
    assert store.hits == 1 and store.misses == 0
    assert store.lookup([999, 998, 997]) is None
    assert store.misses == 1

    # Restore onto req_row=1 (different physical blocks and ring slot)
    l0_snap = snap.layers[0]
    orig_swa_src = layers[0].swa[int(l0_snap.swa_blocks[-1])].clone()
    lookback = store.restore(snap, layers, target_row=1)
    assert torch.equal(lookback, build_prefix_lookback(prefix_ids, cfg.engram_max_ngram_size - 1))

    # Verify full SWA blocks shared zero-copy and partial tail rows CoW-cloned
    full_swa, rem_swa = divmod(prefix_len, 32)
    if full_swa > 0:
        assert torch.equal(layers[0].swa_table[1, :full_swa], layers[0].swa_table[0, :full_swa])
    if rem_swa > 0:
        src_b = int(layers[0].swa_table[0, full_swa])
        dst_b = int(layers[0].swa_table[1, full_swa])
        assert dst_b != src_b
        flat_swa = layers[0].swa.view(layers[0].swa.shape[0], -1)
        assert torch.equal(flat_swa[dst_b, : rem_swa * 576], flat_swa[src_b, : rem_swa * 576])
        s_off = 32 * 576
        assert torch.equal(
            flat_swa[dst_b, s_off : s_off + rem_swa * 8],
            flat_swa[src_b, s_off : s_off + rem_swa * 8],
        )
        # Mutating req 1's suffix slot in dst_b MUST NOT mutate req 0's cached src_b
        flat_swa[dst_b, rem_swa * 576 : (rem_swa + 1) * 576].fill_(42)
        assert torch.equal(layers[0].swa[src_b], orig_swa_src)

    # Verify ratio-2 open pair restored into req 1's ring when prefix_len is odd
    if prefix_len % 2 == 1:
        rb0 = int(layers[1].ring_blocks[0])
        rb1 = int(layers[1].ring_blocks[1])
        row = (prefix_len - 1) % layers[1].ring.shape[1]
        assert torch.equal(layers[1].ring[rb1, row], layers[1].ring[rb0, row])


def test_engram_prefix_lookback_and_scratch_pool_cpu():
    prefix = torch.tensor([11, 22, 33, 44, 55], dtype=torch.long)
    suffix = torch.tensor([66, 77, 88], dtype=torch.long)
    full = torch.cat([prefix, suffix])

    ref = ngram_windows([full], [torch.arange(5, 8)], max_ngram=4)
    got_helper = prefix_lookback_windows(prefix, suffix, max_ngram=4)
    assert torch.equal(got_helper, ref)

    lb = build_prefix_lookback(prefix, depth=3).unsqueeze(0)
    got_engine = engram_windows(suffix, torch.tensor([0, 3]), lb, max_ngram=4)
    assert torch.equal(got_engine, ref)

    # Empty input_ids handled cleanly
    empty = engram_windows(torch.empty(0, dtype=torch.long), torch.tensor([0]), lb, max_ngram=4)
    assert empty.shape == (0, 4)

    # ScratchStatePool reuses backing storage & StepCaches validates non-finite prefix carry
    cfg = Dsv41Config.from_dict({**toy_config(vocab_size=1024), "moe_intermediate_size": 256})
    layers = _make_cpu_engine_layers(cfg, reqs=1, max_len=128, seed=9)
    pool = ScratchStatePool()
    s1 = StepCaches(cfg, layers, [17], [4], scratch_pool=pool, all_rings_valid=True)
    ptr1 = s1.caches[1].state.data_ptr()
    s1.finish()
    s2 = StepCaches(cfg, layers, [19], [2], scratch_pool=pool, all_rings_valid=True)
    assert s2.caches[1].state.data_ptr() == ptr1
    s2.finish()

    # Corrupt odd carry row with NaN -> fail closed when validate_prefix_carry=True
    rb = int(layers[1].ring_blocks[0])
    layers[1].ring[rb, 12 % layers[1].ring.shape[1]].fill_(float("nan"))
    with pytest.raises(RuntimeError, match="non-finite"):
        StepCaches(cfg, layers, [15], [2], validate_prefix_carry=True)


# --------------------------------------------------------------------------- CUDA SM90 tests


def _cuda_dsv41_ready() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        import rl_engine._C as ext
    except ImportError:
        return False
    return hasattr(ext, "dsv41_mhc_pre") and hasattr(ext, "dsv41_engram_gate")


@pytest.fixture(scope="module")
def cuda_model():
    if not _cuda_dsv41_ready():
        pytest.skip("CUDA rl_engine._C with DSv4.1 SM90 kernels required")
    from rl_engine.models.deepseek_v41.loader import load_model, random_checkpoint

    cfg = Dsv41Config.from_dict({**toy_config(vocab_size=1024), "moe_intermediate_size": 256})
    ckpt = random_checkpoint(cfg, seed=0, device="cuda")
    return load_model(ckpt, cfg, max_model_len=1024, token_map=list(range(1024)))


def _cuda_engine(model, reqs: int, max_len: int, seed: int = 3):
    from tests.models.deepseek_v41.test_dsv41_engine_caches import _Engine

    return _Engine(model, reqs, max_len, seed)


def _slice_rows(layers: list[EngineLayer], rows: list[int]) -> list[EngineLayer]:
    from dataclasses import replace

    idx = torch.tensor(rows, dtype=torch.long, device="cuda")
    out = []
    for el in layers:
        pick = {
            k: getattr(el, k)[idx]
            for k in ("swa_table", "kv_table", "idx_k_table", "ring_blocks")
            if getattr(el, k) is not None
        }
        out.append(replace(el, **pick))
    return out


def _step_engine(
    model,
    layers: list[EngineLayer],
    req_rows: list[int],
    chunks: list[tuple[torch.Tensor, int, torch.Tensor]],
    *,
    scratch_pool: ScratchStatePool | None = None,
):
    """Run one engine forward. Each entry of ``chunks`` is ``(tok_ids, start_pos, lookback_1d)``."""
    from rl_engine.models.deepseek_v41.attention import Dsv41Batch

    seq_lens = [start + int(tok.shape[0]) for tok, start, _ in chunks]
    query_lens = [int(tok.shape[0]) for tok, _, _ in chunks]
    sliced = _slice_rows(layers, req_rows)
    step = StepCaches(
        model.config,
        sliced,
        seq_lens,
        query_lens,
        scratch_pool=scratch_pool,
        all_rings_valid=True,
        validate_prefix_carry=True,
    )
    tok = torch.cat([t for t, _, _ in chunks])
    qsl = torch.tensor([0] + query_lens, dtype=torch.long, device="cuda").cumsum(0)
    look = torch.stack([lb for _, _, lb in chunks]).to(device="cuda", dtype=torch.long)
    win = engram_windows(tok, qsl, look, model.config.engram_max_ngram_size)
    batch = Dsv41Batch.from_lens(seq_lens, query_lens, model.config.sliding_window)
    h, streams = model.forward_batch(
        tok, batch, step.caches, engram_windows=win, return_streams=True
    )
    step.finish()
    return h, streams


def _assert_zero_mismatch(a: torch.Tensor, b: torch.Tensor, label: str) -> None:
    if a.dtype == torch.bfloat16:
        diff_cells = int((a.view(torch.int16) != b.view(torch.int16)).sum().item())
    else:
        diff_cells = int((a != b).sum().item())
    max_abs = float((a.float() - b.float()).abs().max().item()) if a.numel() else 0.0
    assert (
        diff_cells == 0 and max_abs == 0.0
    ), f"{label}: {diff_cells}/{a.numel()} cells differ, max_abs={max_abs}"


@pytest.mark.parametrize("prefix_len", [1, 2, 3, 63, 64, 127, 128, 191])
def test_cuda_prefix_cache_hit_vs_miss_zero_mismatch(cuda_model, prefix_len: int):
    g = torch.Generator().manual_seed(100 + prefix_len)
    total_len = prefix_len + 47
    seq = torch.randint(0, 1024, (total_len,), generator=g).cuda()
    targets = torch.randint(0, 1024, (total_len,), generator=g).cuda()
    depth = cuda_model.config.engram_max_ngram_size - 1
    empty_lb = torch.full((depth,), -1, dtype=torch.long, device="cuda")

    # 1. Cold-prefill MISS baseline (full sequence from scratch)
    eng_miss = _cuda_engine(cuda_model, reqs=1, max_len=512, seed=11)
    h_miss, s_miss = _step_engine(cuda_model, eng_miss.layers, [0], [(seq, 0, empty_lb)])
    lp_miss, _ = cuda_model.selected_logprob(h_miss, targets)

    # 2. Prefix-cache HIT replay on a brand-new request slot (row 1)
    eng_hit = _cuda_engine(cuda_model, reqs=2, max_len=512, seed=29)
    pool = ScratchStatePool()
    store = PrefixCacheStore(cuda_model.config)
    _step_engine(
        cuda_model, eng_hit.layers, [0], [(seq[:prefix_len], 0, empty_lb)], scratch_pool=pool
    )
    snap = store.capture(seq[:prefix_len], eng_hit.layers, req_row=0)
    lb = store.restore(snap, eng_hit.layers, target_row=1)
    h_hit, s_hit = _step_engine(
        cuda_model, eng_hit.layers, [1], [(seq[prefix_len:], prefix_len, lb)], scratch_pool=pool
    )
    lp_hit, _ = cuda_model.selected_logprob(h_hit, targets[prefix_len:])

    _assert_zero_mismatch(lp_hit, lp_miss[prefix_len:], f"FP32 logprob P={prefix_len}")
    _assert_zero_mismatch(h_hit, h_miss[prefix_len:], f"final hidden P={prefix_len}")
    for layer_idx, (a, b) in enumerate(zip(s_hit, s_miss, strict=True)):
        _assert_zero_mismatch(a, b[prefix_len:], f"layer {layer_idx} stream P={prefix_len}")


def test_cuda_multiturn_parallel_tool_call_and_decode_graphs(cuda_model):
    from rl_engine.integrations.dsv41.decode_graphs import DecodeGraphs

    g = torch.Generator().manual_seed(777)
    # Multi-turn parallel-tool-call trajectory:
    # Turn 1 prompt (135 tokens, odd!) -> assistant calls 2 tools (42 tokens) ->
    # Branch A: interleaved tool_result_1 (31) + tool_result_2 (27) + 8 decode tokens
    # Branch B: alternate tool_result_1 (19) + tool_result_2 (33) + 8 decode tokens
    p1 = torch.randint(0, 1024, (135,), generator=g).cuda()
    a1 = torch.randint(0, 1024, (42,), generator=g).cuda()
    shared_turn1 = torch.cat([p1, a1])  # 177 tokens (odd!)
    tr_a1 = torch.randint(0, 1024, (31,), generator=g).cuda()
    tr_a2 = torch.randint(0, 1024, (27,), generator=g).cuda()
    dec_a = torch.randint(0, 1024, (8,), generator=g).cuda()
    tr_b1 = torch.randint(0, 1024, (19,), generator=g).cuda()
    tr_b2 = torch.randint(0, 1024, (33,), generator=g).cuda()
    dec_b = torch.randint(0, 1024, (8,), generator=g).cuda()

    full_a = torch.cat([shared_turn1, tr_a1, tr_a2, dec_a])
    full_b = torch.cat([shared_turn1, tr_b1, tr_b2, dec_b])
    depth = cuda_model.config.engram_max_ngram_size - 1
    empty_lb = torch.full((depth,), -1, dtype=torch.long, device="cuda")

    # Cold MISS baselines for Branch A and Branch B
    eng_miss = _cuda_engine(cuda_model, reqs=2, max_len=512, seed=41)
    h_miss_a, _ = _step_engine(cuda_model, eng_miss.layers, [0], [(full_a, 0, empty_lb)])
    h_miss_b, _ = _step_engine(cuda_model, eng_miss.layers, [1], [(full_b, 0, empty_lb)])

    # Prefix-cached multi-turn replay with interleaved chunks + mixed batch + DecodeGraphs
    eng = _cuda_engine(cuda_model, reqs=3, max_len=512, seed=53)
    store = PrefixCacheStore(cuda_model.config)
    pool = ScratchStatePool()

    # Populate Turn 1 prefix into req 0 and snapshot
    _step_engine(cuda_model, eng.layers, [0], [(shared_turn1, 0, empty_lb)], scratch_pool=pool)
    snap = store.capture(shared_turn1, eng.layers, req_row=0)

    # Restore onto req 1 (Branch A) and req 2 (Branch B) via CoW
    lb_a = store.restore(snap, eng.layers, target_row=1)
    lb_b = store.restore(snap, eng.layers, target_row=2)
    p = int(shared_turn1.shape[0])

    # Interleaved chunk 1 (both branches in one packed step!)
    h_c1, _ = _step_engine(
        cuda_model,
        eng.layers,
        [1, 2],
        [(tr_a1, p, lb_a), (tr_b1, p, lb_b)],
        scratch_pool=pool,
    )
    h_a1, h_b1 = h_c1[: tr_a1.shape[0]], h_c1[tr_a1.shape[0] :]
    _assert_zero_mismatch(h_a1, h_miss_a[p : p + tr_a1.shape[0]], "Branch A tool_result_1")
    _assert_zero_mismatch(h_b1, h_miss_b[p : p + tr_b1.shape[0]], "Branch B tool_result_1")

    # Interleaved chunk 2
    p_a2 = p + int(tr_a1.shape[0])
    p_b2 = p + int(tr_b1.shape[0])
    lb_a2 = build_prefix_lookback(full_a[:p_a2], depth, device="cuda")
    lb_b2 = build_prefix_lookback(full_b[:p_b2], depth, device="cuda")
    h_c2, _ = _step_engine(
        cuda_model,
        eng.layers,
        [1, 2],
        [(tr_a2, p_a2, lb_a2), (tr_b2, p_b2, lb_b2)],
        scratch_pool=pool,
    )
    h_a2, h_b2 = h_c2[: tr_a2.shape[0]], h_c2[tr_a2.shape[0] :]
    _assert_zero_mismatch(h_a2, h_miss_a[p_a2 : p_a2 + tr_a2.shape[0]], "Branch A tool_result_2")
    _assert_zero_mismatch(h_b2, h_miss_b[p_b2 : p_b2 + tr_b2.shape[0]], "Branch B tool_result_2")

    # Post-HIT decode steps through DecodeGraphs!
    for layer in cuda_model.layers:
        layer.moe.check_finite = "defer"
    graphs = DecodeGraphs(cuda_model, max_model_len=512, sizes=(2,))
    cur_a = p_a2 + int(tr_a2.shape[0])
    cur_b = p_b2 + int(tr_b2.shape[0])
    for step_idx in range(8):
        ids_step = torch.stack([dec_a[step_idx], dec_b[step_idx]])
        seq_step = torch.tensor([cur_a + 1, cur_b + 1], dtype=torch.int32, device="cuda")
        lb_step = torch.stack(
            [
                build_prefix_lookback(full_a[:cur_a], depth, device="cuda"),
                build_prefix_lookback(full_b[:cur_b], depth, device="cuda"),
            ]
        )
        win_step = engram_windows(
            ids_step,
            torch.tensor([0, 1, 2], dtype=torch.long, device="cuda"),
            lb_step,
            cuda_model.config.engram_max_ngram_size,
        )
        rows = cuda_model.engram_rows(win_step)
        h_dec = graphs.run(2, 2, ids_step, seq_step, _slice_rows(eng.layers, [1, 2]), rows)
        _assert_zero_mismatch(h_dec[0:1], h_miss_a[cur_a : cur_a + 1], f"Graph decode A@{step_idx}")
        _assert_zero_mismatch(h_dec[1:2], h_miss_b[cur_b : cur_b + 1], f"Graph decode B@{step_idx}")
        cur_a += 1
        cur_b += 1
    assert graphs.captures == 1 and graphs.replays == 8


def test_cuda_drift_control_missing_odd_ratio2_carry(cuda_model):
    """Negative control: dropping odd-prefix ratio-2 carry MUST produce detectable drift."""
    g = torch.Generator().manual_seed(303)
    prefix_len = 127  # odd!
    seq = torch.randint(0, 1024, (prefix_len + 16,), generator=g).cuda()
    depth = cuda_model.config.engram_max_ngram_size - 1
    empty_lb = torch.full((depth,), -1, dtype=torch.long, device="cuda")

    eng_miss = _cuda_engine(cuda_model, reqs=1, max_len=256, seed=7)
    h_miss, _ = _step_engine(cuda_model, eng_miss.layers, [0], [(seq, 0, empty_lb)])

    eng_bad = _cuda_engine(cuda_model, reqs=2, max_len=256, seed=9)
    store = PrefixCacheStore(cuda_model.config)
    _step_engine(cuda_model, eng_bad.layers, [0], [(seq[:prefix_len], 0, empty_lb)])
    snap = store.capture(seq[:prefix_len], eng_bad.layers, req_row=0)
    lb = store.restore(snap, eng_bad.layers, target_row=1)
    # Intentionally zero out the restored open-pair carry row on layer 1 (ratio-2 KV source)
    rb1 = int(eng_bad.layers[1].ring_blocks[1])
    eng_bad.layers[1].ring[rb1, (prefix_len - 1) % eng_bad.layers[1].ring.shape[1]].zero_()
    h_bad, _ = _step_engine(cuda_model, eng_bad.layers, [1], [(seq[prefix_len:], prefix_len, lb)])
    diff = int((h_bad.view(torch.int16) != h_miss[prefix_len:].view(torch.int16)).sum().item())
    assert diff > 0, "drift control failed: corrupted odd ratio-2 carry was not detected"
