# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Unit, handoff, chunking, cache-hit/miss, and negative-control tests for RFC #924 item 19."""

from __future__ import annotations

import pytest
import torch

from rl_engine.ops.attention.k31_hybrid_cache import (
    HybridCacheContractError,
    K31HybridCacheConfig,
    K31HybridStateCache,
    default_k31_schedule,
    dsa_cache_gather,
    dsa_cache_scatter,
    dsa_cached_sparse_step_exact,
    kda_chunk_recurrence_exact,
    kda_state_gather,
    kda_state_scatter,
)

CUDA_AVAILABLE = torch.cuda.is_available()
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device required")


def _small_hybrid_config(block_size: int = 16) -> K31HybridCacheConfig:
    return K31HybridCacheConfig(
        layer_schedule=("kda", "kda", "kda", "dsa"),
        kda_num_heads=4,
        kda_head_dim_k=16,
        kda_head_dim_v=16,
        kda_conv_width=4,
        max_kda_slots=16,
        dsa_latent_dim=64,
        dsa_index_heads=8,
        dsa_index_head_dim=16,
        block_size=block_size,
        max_dsa_pages=32,
    )


def _run_hybrid_sequence(
    cache: K31HybridStateCache,
    handle,
    q_kda: torch.Tensor,
    k_kda: torch.Tensor,
    v_kda: torch.Tensor,
    decay: torch.Tensor,
    beta: torch.Tensor,
    conv_w: torch.Tensor,
    dsa_q_idx: torch.Tensor,
    dsa_q_lat: torch.Tensor,
    dsa_kv: torch.Tensor,
    dsa_ik: torch.Tensor,
    dsa_is: torch.Tensor,
    *,
    chunk_sizes: list[int],
    top_k: int = 32,
    start_pos: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Execute KDA layer 0 + DSA layer 3 across ``chunk_sizes`` starting at ``start_pos``."""
    device = cache.device
    kda_slot_t = torch.tensor([handle.kda_slot], dtype=torch.int64, device=device)

    kda_outs: list[torch.Tensor] = []
    dsa_outs: list[torch.Tensor] = []
    dsa_ids_list: list[torch.Tensor] = []

    pos = start_pos
    for cs in chunk_sizes:
        end = pos + cs
        # KDA layer 0
        rec, conv = cache.read_kda_state(0, kda_slot_t)
        k_out, rec_new, conv_new = kda_chunk_recurrence_exact(
            q_kda[:, pos:end],
            k_kda[:, pos:end],
            v_kda[:, pos:end],
            decay[:, pos:end],
            beta[:, pos:end],
            conv_w,
            rec,
            conv,
        )
        cache.write_kda_state(0, rec_new, conv_new, kda_slot_t)
        kda_outs.append(k_out)

        # DSA layer 3
        cache.ensure_capacity(handle, end)
        write_slots = torch.tensor(
            handle.token_slots(pos, cs, cache.config.block_size),
            dtype=torch.int64,
            device=device,
        )
        cache.write_dsa_tokens(3, dsa_kv[pos:end], dsa_ik[pos:end], dsa_is[pos:end], write_slots)
        handle.seq_len = end

        hist_slots = torch.tensor(
            handle.token_slots(0, end, cache.config.block_size),
            dtype=torch.int64,
            device=device,
        )
        h_kv, h_ik, h_is = cache.read_dsa_tokens(3, hist_slots)
        d_out, d_ids = dsa_cached_sparse_step_exact(
            dsa_q_idx[pos:end],
            dsa_q_lat[pos:end],
            h_kv,
            h_ik,
            h_is,
            top_k=top_k,
            causal_lengths=list(range(pos + 1, end + 1)),
        )
        dsa_outs.append(d_out)
        dsa_ids_list.append(d_ids)
        pos = end

    return (
        torch.cat(kda_outs, dim=1),
        torch.cat(dsa_outs, dim=0),
        torch.cat(dsa_ids_list, dim=0),
    )


def _make_inputs(seq_len: int, cfg: K31HybridCacheConfig, device: torch.device, seed: int = 123):
    g = torch.Generator(device="cpu").manual_seed(seed)
    h, dk, dv, w = cfg.kda_num_heads, cfg.kda_head_dim_k, cfg.kda_head_dim_v, cfg.kda_conv_width
    q_kda = (torch.randn((1, seq_len, h, dk), generator=g) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    k_kda = (torch.randn((1, seq_len, h, dk), generator=g) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    v_kda = (torch.randn((1, seq_len, h, dv), generator=g) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    decay = torch.sigmoid(torch.randn((1, seq_len, h), generator=g)).to(device)
    beta = (torch.sigmoid(torch.randn((1, seq_len, h), generator=g)) * 0.2).to(device)
    conv_w = (torch.randn((h, w, dk), generator=g) * 0.25).to(device)

    dsa_q_idx = torch.randn((seq_len, cfg.dsa_index_heads, cfg.dsa_index_head_dim), generator=g).to(
        device=device, dtype=torch.bfloat16
    )
    dsa_q_lat = torch.randn((seq_len, cfg.dsa_latent_dim), generator=g).to(
        device=device, dtype=torch.bfloat16
    )
    dsa_kv = torch.randn((seq_len, cfg.dsa_latent_dim), generator=g).to(
        device=device, dtype=torch.bfloat16
    )
    dsa_ik = torch.randn(
        (seq_len, cfg.dsa_index_heads, cfg.dsa_index_head_dim), generator=g
    ).to(device, torch.float8_e4m3fn).view(torch.uint8)
    dsa_is = (torch.rand((seq_len, cfg.dsa_index_heads), generator=g) + 0.1).to(device)
    return (
        q_kda,
        k_kda,
        v_kda,
        decay,
        beta,
        conv_w,
        dsa_q_idx,
        dsa_q_lat,
        dsa_kv,
        dsa_ik,
        dsa_is,
    )


class TestHybridCacheKernels:
    @requires_cuda
    @pytest.mark.parametrize("dk,dv,w", [(16, 16, 4), (128, 128, 4), (65, 33, 3)])
    def test_kda_scatter_gather_cuda_matches_reference(self, dk: int, dv: int, w: int) -> None:
        g = torch.Generator(device="cpu").manual_seed(11 + dk)
        max_slots, b, h = 12, 5, 4
        pool_r_cuda = torch.zeros((max_slots, h, dk, dv), dtype=torch.float32, device="cuda")
        pool_c_cuda = torch.zeros((max_slots, h, w, dk), dtype=torch.float32, device="cuda")
        pool_r_ref = pool_r_cuda.clone()
        pool_c_ref = pool_c_cuda.clone()

        src_r = torch.randn((b, h, dk, dv), generator=g).cuda()
        src_c = torch.randn((b, h, w, dk), generator=g).cuda()
        slots = torch.tensor([7, -1, 2, 11, 0], dtype=torch.int64, device="cuda")

        kda_state_scatter(src_r, src_c, pool_r_cuda, pool_c_cuda, slots, allow_fallback=False)
        kda_state_scatter(src_r.cpu(), src_c.cpu(), pool_r_ref.cpu(), pool_c_ref.cpu(), slots.cpu())
        # Compare directly against golden mask logic on GPU.
        pool_r_gold = torch.zeros_like(pool_r_cuda)
        pool_c_gold = torch.zeros_like(pool_c_cuda)
        for i, s in enumerate(slots.tolist()):
            if s >= 0:
                pool_r_gold[s] = src_r[i]
                pool_c_gold[s] = src_c[i]
        assert torch.equal(pool_r_cuda, pool_r_gold)
        assert torch.equal(pool_c_cuda, pool_c_gold)

        g_slots = torch.tensor([0, -1, 11, 7, 2], dtype=torch.int64, device="cuda")
        out_r, out_c = kda_state_gather(pool_r_cuda, pool_c_cuda, g_slots, allow_fallback=False)
        for i, s in enumerate(g_slots.tolist()):
            if s < 0:
                assert torch.equal(out_r[i], torch.zeros_like(out_r[i]))
                assert torch.equal(out_c[i], torch.zeros_like(out_c[i]))
            else:
                assert torch.equal(out_r[i], pool_r_gold[s])
                assert torch.equal(out_c[i], pool_c_gold[s])

    @requires_cuda
    @pytest.mark.parametrize("d_kv,h_idx,d_idx", [(576, 32, 128), (66, 8, 17)])
    def test_dsa_paged_scatter_gather_cuda_matches_reference(
        self, d_kv: int, h_idx: int, d_idx: int
    ) -> None:
        g = torch.Generator(device="cpu").manual_seed(77 + d_kv)
        pages, block_size, tok = 8, 16, 25
        pkv = torch.zeros((pages, block_size, d_kv), dtype=torch.bfloat16, device="cuda")
        pik = torch.zeros((pages, block_size, h_idx, d_idx), dtype=torch.uint8, device="cuda")
        pis = torch.zeros((pages, block_size, h_idx), dtype=torch.float32, device="cuda")

        skv = torch.randn((tok, d_kv), generator=g).to(device="cuda", dtype=torch.bfloat16)
        sik = torch.randint(0, 256, (tok, h_idx, d_idx), generator=g, dtype=torch.uint8).cuda()
        sis = torch.rand((tok, h_idx), generator=g).cuda()

        perm = torch.randperm(pages * block_size, generator=g)[:tok].to(
            device="cuda", dtype=torch.int64
        )
        perm[3] = -1  # skipped slot
        dsa_cache_scatter(skv, sik, sis, pkv, pik, pis, perm, allow_fallback=False)

        for pool, src in ((pkv, skv), (pik, sik), (pis, sis)):
            expected = torch.zeros_like(pool)
            for i, slot in enumerate(perm.tolist()):
                if slot >= 0:
                    expected[divmod(slot, block_size)] = src[i]
            assert torch.equal(pool, expected)

        okv, oik, ois = dsa_cache_gather(pkv, pik, pis, perm, allow_fallback=False)
        for i, s in enumerate(perm.tolist()):
            if s < 0:
                assert torch.equal(okv[i], torch.zeros_like(okv[i]))
                assert torch.equal(oik[i], torch.zeros_like(oik[i]))
                assert torch.equal(ois[i], torch.zeros_like(ois[i]))
            else:
                assert torch.equal(okv[i], skv[i])
                assert torch.equal(oik[i], sik[i])
                assert torch.equal(ois[i], sis[i])


class TestHybridCacheInvarianceContracts:
    def _device(self) -> torch.device:
        return torch.device("cuda" if CUDA_AVAILABLE else "cpu")

    def test_93_layer_schedule_and_memory_budget(self) -> None:
        cfg = K31HybridCacheConfig()
        assert cfg.layer_schedule == default_k31_schedule()
        assert cfg.num_layers == 93
        assert cfg.num_kda_layers == 69
        assert cfg.num_dsa_layers == 24
        b_4k = cfg.estimate_bytes_for_sequence(4096)
        b_128k = cfg.estimate_bytes_for_sequence(131072)
        # KDA state is O(1) independent of context length; DSA scales linearly.
        assert b_4k["kda_bytes"] == b_128k["kda_bytes"]
        assert b_128k["dsa_bytes"] == 32 * b_4k["dsa_bytes"]

    def test_prefill_decode_handoff_bitwise_parity(self) -> None:
        dev = self._device()
        cfg = _small_hybrid_config(block_size=16)
        cache = K31HybridStateCache(cfg, device=dev, require_cuda_kernels=dev.type == "cuda")
        seq_len, prefill_len = 50, 34
        inp = _make_inputs(seq_len, cfg, dev, seed=101)

        # Arm A: single-shot full prefill
        h_full = cache.allocate_sequence(initial_tokens=seq_len)
        kda_full, dsa_full, ids_full = _run_hybrid_sequence(
            cache, h_full, *inp, chunk_sizes=[seq_len]
        )

        # Arm B: prefill(34) + 16 token-by-token decode steps
        h_pd = cache.allocate_sequence(initial_tokens=prefill_len)
        kda_pd, dsa_pd, ids_pd = _run_hybrid_sequence(
            cache, h_pd, *inp, chunk_sizes=[prefill_len] + [1] * (seq_len - prefill_len)
        )

        assert torch.equal(kda_full, kda_pd)
        assert torch.equal(dsa_full, dsa_pd)
        assert torch.equal(ids_full, ids_pd)
        # Final KDA states match bit for bit.
        r_a, c_a = cache.read_kda_state(0, torch.tensor([h_full.kda_slot], device=dev))
        r_b, c_b = cache.read_kda_state(0, torch.tensor([h_pd.kda_slot], device=dev))
        assert torch.equal(r_a, r_b)
        assert torch.equal(c_a, c_b)

    @pytest.mark.parametrize(
        "chunks",
        [
            [16, 16, 16, 16],
            [7, 19, 13, 25],
            [1, 31, 2, 30],
        ],
    )
    def test_chunked_prefill_bitwise_invariance(self, chunks: list[int]) -> None:
        dev = self._device()
        cfg = _small_hybrid_config(block_size=16)
        cache = K31HybridStateCache(cfg, device=dev, require_cuda_kernels=dev.type == "cuda")
        seq_len = sum(chunks)
        inp = _make_inputs(seq_len, cfg, dev, seed=202)

        h_one = cache.allocate_sequence(initial_tokens=seq_len)
        k_one, d_one, i_one = _run_hybrid_sequence(cache, h_one, *inp, chunk_sizes=[seq_len])

        h_chk = cache.allocate_sequence(initial_tokens=chunks[0])
        k_chk, d_chk, i_chk = _run_hybrid_sequence(cache, h_chk, *inp, chunk_sizes=chunks)

        assert torch.equal(k_one, k_chk)
        assert torch.equal(d_one, d_chk)
        assert torch.equal(i_one, i_chk)

    def test_prefix_cache_hit_vs_miss_and_physical_placement_invariance(self) -> None:
        dev = self._device()
        cfg = _small_hybrid_config(block_size=16)
        cache = K31HybridStateCache(cfg, device=dev, require_cuda_kernels=dev.type == "cuda")
        prefix_len, suffix_len = 37, 23
        seq_len = prefix_len + suffix_len
        inp = _make_inputs(seq_len, cfg, dev, seed=303)

        # Arm A (cache miss): cold-start full prompt + suffix on physical slot 1, pages [0,1,2,3]
        h_miss = cache.allocate_sequence(
            initial_tokens=seq_len,
            explicit_kda_slot=1,
            explicit_pages=[0, 1, 2, 3],
        )
        k_miss, d_miss, i_miss = _run_hybrid_sequence(cache, h_miss, *inp, chunk_sizes=[seq_len])

        # Arm B (prefix cached): run prefix first on slot 14, scrambled pages [31, 17, 5]
        h_pref = cache.allocate_sequence(
            initial_tokens=prefix_len,
            explicit_kda_slot=14,
            explicit_pages=[31, 17, 5],
        )
        _run_hybrid_sequence(cache, h_pref, *inp, chunk_sizes=[prefix_len])

        # Fork snapshot onto slot 9, scrambled pages [28, 12, 6] and resume suffix (chunk + decode)
        h_hit = cache.fork_prefix_snapshot(
            h_pref,
            prefix_tokens=prefix_len,
            explicit_kda_slot=9,
            explicit_pages=[28, 12, 6],
        )
        k_hit, d_hit, i_hit = _run_hybrid_sequence(
            cache,
            h_hit,
            *inp,
            chunk_sizes=[15] + [1] * (suffix_len - 15),
            start_pos=prefix_len,
        )

        # Suffix outputs must be bitwise identical to the cold-start run.
        assert torch.equal(k_miss[:, prefix_len:], k_hit)
        assert torch.equal(d_miss[prefix_len:], d_hit)
        assert torch.equal(i_miss[prefix_len:], i_hit)

    def test_negative_controls_fail_closed_and_detect_corruption(self) -> None:
        dev = self._device()
        cfg = _small_hybrid_config(block_size=16)
        cache = K31HybridStateCache(cfg, device=dev, require_cuda_kernels=dev.type == "cuda")

        # 1. Wrong layer kind fails closed.
        slot_t = torch.tensor([0], dtype=torch.int64, device=dev)
        with pytest.raises(HybridCacheContractError):
            cache.read_kda_state(3, slot_t)  # layer 3 is DSA
        with pytest.raises(HybridCacheContractError):
            cache.read_dsa_tokens(0, slot_t)  # layer 0 is KDA

        # 2. Stale K3 / unknown layer kind fails closed.
        with pytest.raises(HybridCacheContractError):
            K31HybridCacheConfig(layer_schedule=("mla", "mla"))

        # 3. Corrupted KDA conv state breaks prefill/decode parity (caught by bitwise check).
        seq_len, pref = 32, 20
        inp = _make_inputs(seq_len, cfg, dev, seed=404)
        h_ref = cache.allocate_sequence(initial_tokens=seq_len)
        k_ref, _, _ = _run_hybrid_sequence(cache, h_ref, *inp, chunk_sizes=[seq_len])

        h_bad = cache.allocate_sequence(initial_tokens=pref)
        _run_hybrid_sequence(cache, h_bad, *inp, chunk_sizes=[pref])
        # Inject bug: zero out KDA conv window at prefill->decode boundary.
        rec, conv = cache.read_kda_state(0, torch.tensor([h_bad.kda_slot], device=dev))
        cache.write_kda_state(
            0, rec, torch.zeros_like(conv), torch.tensor([h_bad.kda_slot], device=dev)
        )
        k_bad, _, _ = _run_hybrid_sequence(
            cache, h_bad, *inp, chunk_sizes=[1] * (seq_len - pref), start_pos=pref
        )
        assert not torch.equal(k_ref[:, pref:], k_bad)


@requires_cuda
def test_e4m3_payload_sign_and_scale():
    out, ids = dsa_cached_sparse_step_exact(
        torch.ones(1, 1, 1, device="cuda"), torch.ones(1, 1, device="cuda"),
        torch.tensor([[1], [2], [3]], dtype=torch.bfloat16, device="cuda"),
        torch.tensor([[[0xB8]], [[0x38]], [[0x40]]], dtype=torch.uint8, device="cuda"),
        torch.tensor([[1.0], [3.0], [1.0]], device="cuda"), top_k=1, causal_lengths=[3],
    )
    assert ids.item() == 1 and out.item() == 2


@requires_cuda
def test_long_dsa_grid():
    slots = torch.arange(65536, device="cuda")
    kv = torch.arange(65536, device="cuda", dtype=torch.float32).view(-1, 1)
    keys, scales = kv.byte().unsqueeze(-1), kv.clone()
    pool = [torch.empty_like(x).view(4096, 16, *x.shape[1:]) for x in (kv, keys, scales)]
    dsa_cache_scatter(kv, keys, scales, *pool, slots, allow_fallback=False)
    result = dsa_cache_gather(*pool, slots, allow_fallback=False)
    assert all(torch.equal(a, b) for a, b in zip(result, (kv, keys, scales), strict=True))


def test_cache_strict_cpu_and_invalid_length():
    cfg = _small_hybrid_config()
    with pytest.raises(HybridCacheContractError, match="CUDA device"):
        K31HybridStateCache(cfg, device="cpu", require_cuda_kernels=True)
    with pytest.raises(HybridCacheContractError, match="negative sequence"):
        cfg.estimate_bytes_for_sequence(-1)


@pytest.mark.parametrize("pages", [[1], [1, 2, 3], [1, 1], [1, 0], [1, 32], None])
def test_sequence_allocation_failure_is_atomic(pages):
    cache = K31HybridStateCache(_small_hybrid_config(), device="cpu")
    first = cache.allocate_sequence(initial_tokens=1)
    with pytest.raises(HybridCacheContractError):
        cache.allocate_sequence(
            initial_tokens=32 if pages is not None else 512,
            explicit_kda_slot=1,
            explicit_pages=pages,
        )
    with pytest.raises(HybridCacheContractError):
        cache.ensure_capacity(first, 513)
    assert first.page_table == [0]
    cache.allocate_sequence(initial_tokens=496, explicit_kda_slot=1, explicit_pages=range(1, 32))


@pytest.mark.parametrize("grow", [False, True])
def test_dsa_pages_zeroed_before_reuse(grow):
    dev = torch.device("cuda" if CUDA_AVAILABLE else "cpu")
    cache = K31HybridStateCache(
        _small_hybrid_config(), device=dev, require_cuda_kernels=CUDA_AVAILABLE
    )
    old = cache.allocate_sequence(initial_tokens=1)
    slots = torch.tensor([0], device=dev)
    payload = cache.read_dsa_tokens(3, slots)
    cache.write_dsa_tokens(3, *(torch.ones_like(t) for t in payload), slots)
    assert all(t.count_nonzero() for t in cache.read_dsa_tokens(3, slots))
    cache.free_sequence(old)
    new = cache.allocate_sequence(initial_tokens=0 if grow else 1)
    cache.ensure_capacity(new, 1)
    assert new.page_table == [0]
    assert all(not t.count_nonzero() for t in cache.read_dsa_tokens(3, slots))


@pytest.mark.parametrize("top_k", [0, -1])
def test_sparse_step_rejects_invalid_top_k(top_k):
    x = torch.ones(1, 1)
    with pytest.raises(HybridCacheContractError, match="top_k"):
        dsa_cached_sparse_step_exact(
            x[:, None], x, x, x[:, None].byte(), x, top_k=top_k, causal_lengths=[1]
        )


@pytest.mark.parametrize("prefix", [0, 1, 3])
def test_prefix_requires_matching_kda_state(prefix):
    cache = K31HybridStateCache(_small_hybrid_config(), device="cpu")
    src = cache.allocate_sequence(initial_tokens=2)
    src.seq_len = 2
    with pytest.raises(HybridCacheContractError, match="cannot rewind"):
        cache.fork_prefix_snapshot(src, prefix_tokens=prefix)
