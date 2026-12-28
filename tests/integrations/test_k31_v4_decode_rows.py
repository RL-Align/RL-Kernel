# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""ARITH v4 decode in one pass over the batch == the per-request loop, bitwise.

``indexer_logits_rows`` + ``dsa_topk`` + ``sparse_attention_latent_rows`` (one query row per
request, each over its own cached keys; K / V expanded for the selected rows only) against
``select_topk`` + ``mla_expand_kv`` over the whole table + ``sparse_attention`` per request. On
the GPU the det-GEMM and the top-k are the real kernels. Also: what the rollout seams read from
the device once per forward (positions, LoRA batch info, the MXFP4 fingerprint) is read again
for the next forward.
"""

from __future__ import annotations

import sys
import types

import pytest
import torch

from rl_engine.integrations.common import kimi_k31_strict_math as sm

from .test_k31_v4_lora_seams import _tree_linear

HEADS, IDX_H, IDX_D, KVL, EXTRA, NOPE, VH = 4, 4, 16, 64, 8, 16, 16


def _dims(topk: int) -> sm.MLADims:
    return sm.MLADims(local_heads=HEADS, qk_nope=NOPE, qk_extra=EXTRA, v_head=VH, kv_lora=KVL,
                      idx_heads=IDX_H, idx_dim=IDX_D, topk=topk, eps=sm.RMS_EPS)  # fmt: skip


def _case(device: str, lens: list[int], slots: int, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    b, s = len(lens), max(lens)

    def r(*shape):
        return torch.randn(*shape, generator=g)

    # every slot's table is full of finite junk: only [0, len) of the request's slot may be read
    k8, ksc = sm.indexer_quantize_k(r(slots, s + 3, IDX_D) * 3)
    q8, w_eff = sm.indexer_quantize_q(r(b, IDX_H, IDX_D), r(b, IDX_H) * 0.1)
    lat = r(slots, s + 3, KVL + EXTRA).to(torch.bfloat16)
    q4 = r(b, HEADS, NOPE + EXTRA).to(torch.bfloat16)
    kv_b = (r(HEADS * (NOPE + VH), KVL) * 0.2).to(torch.bfloat16)
    rows = torch.randperm(slots, generator=g)[:b]
    return [t.to(device) for t in (q4, q8, w_eff, lat, k8, ksc, rows, torch.tensor(lens), kv_b)]


def _per_request(case, d: sm.MLADims) -> tuple[list[torch.Tensor], torch.Tensor]:
    q4, q8, w_eff, lat, k8, ksc, rows, ends, kv_b = case
    ids, out = [], []
    for b in range(q4.shape[0]):
        slot, s = int(rows[b]), int(ends[b])
        k, v = sm.mla_expand_kv(lat[slot, :s], lambda x: sm.strict_linear(x, kv_b), d)
        start = torch.zeros(1, dtype=torch.int64, device=q4.device)
        idx = sm.select_topk(q8[b : b + 1], w_eff[b : b + 1], k8[slot, :s], ksc[slot, :s],
                             start, ends[b : b + 1], d.topk)  # fmt: skip
        ids.append(idx)
        out.append(sm.sparse_attention(q4[b : b + 1], k, v, idx, scale=d.scale))
    return ids, torch.cat(out)


def _batched(case, d: sm.MLADims, **kw) -> tuple[torch.Tensor, torch.Tensor]:
    q4, q8, w_eff, lat, k8, ksc, rows, ends, kv_b = case
    need = int(ends.max())
    logits = sm.indexer_logits_rows(q8, w_eff, k8[rows, :need], ksc[rows, :need], ends)
    idx = sm.dsa_topk(logits, torch.zeros_like(ends), ends, d.topk, check_ranges=False)
    expand = kw.pop("expand", lambda x: sm.mla_expand_kv(x, lambda y: sm.strict_linear(y, kv_b), d))
    return idx, sm.sparse_attention_latent_rows(
        q4, lat, kw.pop("rows", rows), idx, expand, scale=d.scale, max_valid=min(need, d.topk), **kw
    )


def _device(name: str, monkeypatch) -> str:
    if name == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("no GPU")
    else:
        monkeypatch.setattr(sm, "det_tree_linear", _tree_linear)
    return name


def _bits(t: torch.Tensor) -> torch.Tensor:
    # -0.0 and +0.0 count as different
    return t.contiguous().view(torch.int32 if t.dtype == torch.float32 else torch.int16)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize(
    "lens,topk",
    [([1, 2, 3], 64), ([37, 5, 64, 1, 20], 16), ([90, 33, 70], 32), ([9] * 19, 4)],
    ids=["shorter-than-topk", "mixed", "all-longer", "two-chunks"],
)
def test_batched_decode_equals_per_request(device, lens, topk, monkeypatch):
    device = _device(device, monkeypatch)
    d = _dims(topk)
    case = _case(device, lens, slots=len(lens) + 2, seed=topk)
    ids, want = _per_request(case, d)
    idx, got = _batched(case, d)
    for b, one in enumerate(ids):
        assert torch.equal(idx[b], one[0]), b
    assert got.dtype == want.dtype == torch.float32
    assert torch.equal(_bits(got), _bits(want))
    # chunk sizes are not part of the arithmetic
    assert torch.equal(_bits(_batched(case, d, chunk=16)[1]), _bits(want))
    monkeypatch.setattr(sm, "INDEXER_ROWS_BYTES", 1)
    assert torch.equal(_bits(_batched(case, d, chunk=1)[1]), _bits(want))


def test_long_contexts_select_2048_of_more_keys(monkeypatch):
    """The K3.1 top-k (2048) with contexts below, at and past it."""
    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    d = _dims(2048)
    case = _case("cuda", [5000, 2048, 2049, 100], slots=6)
    ids, want = _per_request(case, d)
    idx, got = _batched(case, d)
    assert torch.equal(idx, torch.cat(ids))
    assert torch.equal(_bits(got), _bits(want))


def test_wrong_table_or_slot_order_is_caught(monkeypatch):
    _device("cpu", monkeypatch)
    d = _dims(16)
    case = _case("cpu", [37, 25, 64], slots=5)
    _, want = _per_request(case, d)
    swapped = case[6].roll(1)  # each request reads another request's latents
    assert not torch.equal(_bits(_batched(case, d, rows=swapped)[1]), _bits(want))
    kv_b = case[-1]

    def reversed_rows(lat):
        k, v = sm.mla_expand_kv(lat, lambda y: sm.strict_linear(y, kv_b), d)
        return k.flip(0), v.flip(0)

    assert not torch.equal(_bits(_batched(case, d, expand=reversed_rows)[1]), _bits(want))


@pytest.fixture
def full_seams(monkeypatch):
    for name in ("sglang", "sglang.srt"):
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name) or types.ModuleType(name))
    from rl_engine.integrations.engines.rollout.sglang.kimi_k31_strict import full_seams as fs

    monkeypatch.setattr(fs, "_POSITIONS", fs._ForwardMemo())
    monkeypatch.setattr(fs, "_PENDING_FP", {})
    return fs


def test_positions_are_read_again_for_every_forward(full_seams):
    fb, pos = object(), torch.tensor([3, 9])
    assert full_seams._positions_needed(1, fb, pos) == 10
    pos[1] = 20  # same forward (the layer index advances): not read again
    assert full_seams._positions_needed(2, fb, pos) == 10
    # the next forward reuses the batch object and the tensor, updated in place
    assert full_seams._positions_needed(1, fb, pos) == 21
    assert full_seams._positions_needed(2, object(), torch.tensor([4])) == 5


def test_lora_batch_info_is_remembered_per_batch_object_only(full_seams):
    def info(graph: bool, scale: float):
        return types.SimpleNamespace(
            use_cuda_graph=graph, permutation=None, num_segments=3, moe_lora_info=None,
            seg_indptr=torch.tensor([0, 1, 2, 3]), weight_indices=torch.tensor([1, 0, 1]),
            lora_ranks=torch.tensor([0, 8]), scalings=torch.tensor([1.0, scale]),
        )  # fmt: skip

    current = [info(False, 2.0)]
    backend = types.SimpleNamespace(get_batch_info=lambda layout=None: current[0])

    def read():
        return full_seams._dense_lora_rows(backend, 3, torch.device("cpu"), 8)

    first = read()
    assert [(s, v, r.tolist()) for s, v, r in first] == [(1, 2.0, [0, 2])]
    assert read() is first
    current[0] = info(False, 4.0)
    assert read()[0][1] == 4.0
    current[0] = info(True, 2.0)  # a graph batch is updated in place: always read
    assert read()[0][1] == 2.0
    current[0].scalings[1] = 8.0
    assert read()[0][1] == 8.0


def test_changed_mxfp4_bytes_fail_before_the_logits_or_at_the_next_forward(full_seams):
    def layer():
        raw = tuple(torch.arange(64, dtype=torch.uint8) + i for i in range(4))
        return types.SimpleNamespace(_rlk_mxfp4_raw=raw, _rlk_mxfp4_fp=full_seams._fingerprint(raw))

    a, b = layer(), layer()
    for _ in range(2):  # clean forwards, with and without an LM head closing them
        full_seams._raw_bytes(a)
        full_seams._raw_bytes(b)
    full_seams.check_raw_bytes()
    assert not full_seams._PENDING_FP
    b._rlk_mxfp4_raw[2].zero_()
    full_seams._raw_bytes(a)
    full_seams._raw_bytes(b)
    with pytest.raises(RuntimeError, match="bytes changed"):
        full_seams.check_raw_bytes()
    full_seams._raw_bytes(b)
    with pytest.raises(RuntimeError, match="bytes changed"):
        full_seams._raw_bytes(b)
