# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU contract tests for Kimi-K3.1 expert parallelism (RFC #924 item 32)."""

from __future__ import annotations

import pytest
import torch

from rl_engine.models.kimi_k31.moe_ep import (
    K31_NUM_ROUTED_EXPERTS,
    K31_NUM_SHARED_EXPERTS,
    K31_TOP_K,
    STRICT_COMBINE_ORDER,
    SUPPORTED_EP_SIZES,
    K31EPError,
    K31EPRankTrace,
    K31ExpertOwnership,
    _sha256,
    bitwise_report,
    k31_ep_layer_role,
    reference_owner_rows,
    require_ep_layer,
    validate_ep_traces,
)

E = K31_NUM_ROUTED_EXPERTS


@pytest.mark.parametrize("ep", SUPPORTED_EP_SIZES)
def test_contiguous_map_partitions_all_experts(ep):
    own = K31ExpertOwnership.contiguous(ep)
    per = E // ep
    assert own.experts_per_rank == per
    seen = []
    for r in range(ep):
        lo, hi = own.local_range(r)
        assert hi - lo == per
        seen.extend(range(lo, hi))
        assert all(own.owner[e] == r for e in range(lo, hi))
    assert seen == list(range(E))
    assert len(own.digest()) == 64
    blocks = [list(range(*own.local_range(r))) for r in range(ep)]
    assert K31ExpertOwnership.from_rank_experts(blocks) == own


def test_digests_differ_per_ep_size():
    assert len({K31ExpertOwnership.contiguous(ep).digest() for ep in SUPPORTED_EP_SIZES}) == len(
        SUPPORTED_EP_SIZES
    )


@pytest.mark.parametrize("ep", [0, 3, 5, 6, 7, 12, 14, 24, 64, 128, True])
def test_unsupported_ep_sizes_rejected(ep):
    with pytest.raises(K31EPError) as err:
        K31ExpertOwnership.contiguous(ep)
    assert err.value.code == "unsupported_ep_size"


def _code(fn):
    with pytest.raises(K31EPError) as err:
        fn()
    return err.value.code


def test_wrong_maps_rejected():
    per = E // 8
    blocks = [list(range(r * per, (r + 1) * per)) for r in range(8)]
    assert _code(lambda: K31ExpertOwnership.from_owner([e % 8 for e in range(E)])) == (
        "non_canonical_map"
    )
    rotated = [((e // per) + 1) % 8 for e in range(E)]
    assert _code(lambda: K31ExpertOwnership.from_owner(rotated)) == "non_canonical_map"
    unbalanced = [0] * (per + 1) + [e // per for e in range(per + 1, E)]
    assert _code(lambda: K31ExpertOwnership.from_owner(unbalanced)) == "unbalanced_map"
    assert _code(lambda: K31ExpertOwnership(8, tuple(range(8)))) == "wrong_map_length"
    assert _code(lambda: K31ExpertOwnership(8, (9,) * E)) == "owner_out_of_range"
    dup = [blocks[0] + [blocks[1][0]]] + blocks[1:]
    assert _code(lambda: K31ExpertOwnership.from_rank_experts(dup)) == "duplicate_owner"
    gap = [blocks[0][1:]] + blocks[1:]
    assert _code(lambda: K31ExpertOwnership.from_rank_experts(gap)) == "unowned_expert"
    for sid in range(E, E + K31_NUM_SHARED_EXPERTS):
        shared = [blocks[0] + [sid]] + blocks[1:]
        assert _code(lambda s=shared: K31ExpertOwnership.from_rank_experts(s)) == (
            "shared_expert_in_ep_map"
        )
    neg = [blocks[0] + [-1]] + blocks[1:]
    assert _code(lambda: K31ExpertOwnership.from_rank_experts(neg)) == "invalid_expert_id"
    assert _code(lambda: K31ExpertOwnership.contiguous(8).local_range(8)) == "rank_out_of_range"


def test_dense_first_layer_is_not_expert_parallel():
    assert k31_ep_layer_role(0) == "dense_replicated"
    assert k31_ep_layer_role(1) == "latent_moe_ep"
    assert k31_ep_layer_role(92) == "latent_moe_ep"
    assert _code(lambda: require_ep_layer(0)) == "dense_layer_not_expert_parallel"
    require_ep_layer(1)
    assert _code(lambda: k31_ep_layer_role(-1)) == "invalid_layer_index"


def _routing(t: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.stack([torch.randperm(E, generator=g)[:K31_TOP_K] for _ in range(t)]).int()


def _traces(ids: torch.Tensor, own: K31ExpertOwnership, counts: list[int]):
    """Traces an exact EP run would record for ``ids`` split over ranks by ``counts``."""
    rows = reference_owner_rows(ids, own)
    per = own.experts_per_rank
    out, base = [], 0
    shared = torch.arange(E, E + K31_NUM_SHARED_EXPERTS, dtype=torch.int32)
    for r, n in enumerate(counts):
        part = ids[base : base + n]
        owner = torch.cat(
            [part.long() // per, torch.full((n, K31_NUM_SHARED_EXPERTS), -1)], 1
        ).int()
        out.append(
            K31EPRankTrace(
                rank=r,
                ep_size=own.ep_size,
                token_base=base,
                n_tokens=n,
                ownership_digest=own.digest(),
                ids16=part.clone(),
                owner_ranks=owner,
                combine_order=STRICT_COMBINE_ORDER,
                combine_seq=torch.cat([part, shared.expand(n, -1)], 1),
                recv_keys=rows[r][1].clone(),
                recv_experts=rows[r][0].int(),
                send_splits=[],
                recv_splits=[],
                routing_digest_u64=[],
            )
        )
        base += n
    return out


def test_reference_owner_rows_order():
    ids = _routing(40)
    own = K31ExpertOwnership.contiguous(8)
    rows = reference_owner_rows(ids, own)
    assert sum(r.shape[1] for r in rows) == ids.numel()
    for r, (experts, keys) in enumerate(zip(*[[x[0] for x in rows], [x[1] for x in rows]])):
        lo, hi = own.local_range(r)
        assert bool(((experts >= lo) & (experts < hi)).all())
        key = experts * (1 << 32) + keys
        assert bool((key[1:] > key[:-1]).all())


def test_validate_traces_accepts_exact_run_and_flags_controls():
    ids = _routing(64, seed=3)
    own = K31ExpertOwnership.contiguous(4)
    counts = [20, 0, 1, 43]
    tr = _traces(ids, own, counts)
    assert validate_ep_traces(tr, ids, own)["pass"]

    # perturbed combine order: expert-id order on one rank
    bad = _traces(ids, own, counts)
    bad[3].combine_seq = bad[3].combine_seq.sort(1).values
    bad[3].combine_order = "expert_id_asc_fp32"
    res = validate_ep_traces(bad, ids, own)
    assert not res["pass"] and not res["combine_seq_equal"] and not res["combine_order_strict"]

    # an owner computed its rows in another order
    bad = _traces(ids, own, counts)
    bad[1].recv_keys = bad[1].recv_keys.flip(0)
    res = validate_ep_traces(bad, ids, own)
    assert not res["pass"] and res["owner_row_order_per_rank"] == [True, False, True, True]

    # a replayed / different selection on one token
    bad = _traces(ids, own, counts)
    bad[0].ids16[5, 15] = (int(bad[0].ids16[5, 15]) + 1) % E
    res = validate_ep_traces(bad, ids, own)
    assert not res["pass"] and not res["selected_ids_equal"]

    # a rank that recorded a different ownership map
    bad = _traces(ids, own, counts)
    bad[2].ownership_digest = K31ExpertOwnership.contiguous(8).digest()
    assert not validate_ep_traces(bad, ids, own)["ownership_digests_equal"]


def test_bitwise_report():
    a = torch.randn(5, 3)
    b = a.clone()
    assert bitwise_report("x", a, b)["equal"]
    b[2, 1] = torch.nextafter(b[2, 1], torch.tensor(1e9))
    rep = bitwise_report("x", a, b)
    assert not rep["equal"] and rep["mismatched_elements"] == 1 and rep["first_bad_row"] == 2
    assert not bitwise_report("x", a, b.double())["equal"]
    z = torch.zeros(0, 16, dtype=torch.int32)
    assert bitwise_report("ids", z, z.clone())["equal"]


def test_sha256_takes_every_dtype():
    for dt in (torch.bfloat16, torch.float32, torch.int32, torch.int64):
        t = torch.arange(6).to(dt)
        assert _sha256(t) == _sha256(t.clone())
    assert _sha256(torch.zeros(0, dtype=torch.bfloat16)) == _sha256(torch.zeros(0))


def test_sm90mx_subset_owns_its_backend(monkeypatch):
    """An EP slice aliases the full weights (rank 0's slice starts at the same address), so
    it must not share the backend whose caches are keyed by data pointer."""
    from rl_engine.models.kimi_k31.moe_ep import K31Sm90MxExperts
    from rl_engine.moe.mx_format import MXTensor

    made: list[object] = []

    def fake_backend() -> object:
        made.append(object())
        return made[-1]

    monkeypatch.setattr(K31Sm90MxExperts, "_make_backend", staticmethod(fake_backend))
    e, n, k = 8, 64, 32
    full = object.__new__(K31Sm90MxExperts)
    full.experts = tuple(range(e))
    full.latent, full.ffn = k, n // 2
    full.w1 = MXTensor(
        torch.zeros(e, n, k // 2, dtype=torch.uint8),
        torch.zeros(e, n, k // 32, dtype=torch.uint8),
        "e2m1",
        (e, n, k),
    )
    full.w2 = full.w1
    full.backend = fake_backend()
    head, tail = full.subset(0, 4), full.subset(4, 8)
    assert len({id(full.backend), id(head.backend), id(tail.backend)}) == 3
    assert head.w1.codes.data_ptr() == full.w1.codes.data_ptr()  # the aliasing the fix guards
    assert head.experts == (0, 1, 2, 3) and tail.experts == (4, 5, 6, 7)
    assert tuple(tail.w1.shape) == (4, n, k)


def test_expert_rows_must_be_grouped():
    """Grouped backends read one segment per expert; the old token-major shared order
    (0, 1, 0, 1, ...) gave rows to the wrong shared expert on SM90."""
    from rl_engine.models.kimi_k31.moe_ep import require_grouped_rows

    t = 5
    require_grouped_rows(torch.arange(2, dtype=torch.int32).repeat_interleave(t), "shared")
    require_grouped_rows(torch.tensor([3, 3, 7, 9, 9], dtype=torch.int32), "routed")
    require_grouped_rows(torch.zeros(0, dtype=torch.int32), "routed")
    require_grouped_rows(torch.zeros(1, dtype=torch.int32), "routed")
    assert (
        _code(lambda: require_grouped_rows(torch.arange(2, dtype=torch.int32).repeat(t), "shared"))
        == "ungrouped_expert_rows"
    )
