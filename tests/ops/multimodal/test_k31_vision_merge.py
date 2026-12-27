# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kimi-K3.1 vision soft-token merge kernel (item 59): byte-equal to the goldens and to the
faithful transcription of the public HF merge, forward and backward. Needs the CUDA extension."""

from __future__ import annotations

import pytest
import torch

from rl_engine.contracts.operators.k31_vision_merge import (
    K31VisionMergeContract,
    K31VisionMergeError,
)
from rl_engine.ops.multimodal.k31_vision_merge import (
    merge_packed,
    merge_rows,
    merge_rows_backward_golden,
    merge_rows_golden,
    merge_vision_embeddings,
    pack_batch,
    validate_src_map,
)
from rl_engine.reference.multimodal.k31_hf_merge import hf_merge_input_ids_with_image_features

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

C = K31VisionMergeContract()
P, PAD, H = C.placeholder_token_id, C.pad_token_id, C.hidden_size
DEV = "cuda"


def _ext_ok() -> bool:
    from rl_engine.backends.extension import _C

    return _C is not None and hasattr(_C, "k31_vision_merge_forward")


@pytest.fixture(autouse=True)
def _need_ext():
    if torch.cuda.is_available() and not _ext_ok():
        pytest.fail("rl_engine._C lacks k31_vision_merge_* (rebuild the CUDA extension)")


def beq(a, b):
    return (
        a.shape == b.shape
        and a.dtype == b.dtype
        and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
    )


def rnd(n, h=H, seed=0, dtype=torch.bfloat16):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, h, generator=g).to(dtype).to(DEV)


def packed_case(seq_specs, seed=0):
    """seq_specs: list of (list of 'text'/image-token-count)."""
    ids, grids = [], []
    g = torch.Generator().manual_seed(seed)
    for spec in seq_specs:
        r, gr = [], []
        for item in spec:
            if item == "t":
                r.append(int(torch.randint(0, 1000, (1,), generator=g)))
            else:
                r.append(P)
                gr.append((1, 2 * item[0], 2 * item[1]))  # item = (tok_h, tok_w)
        ids.append(torch.tensor(r))
        grids.append(gr)
    batch = pack_batch(ids, grids)
    text = rnd(batch.total_tokens, seed=seed + 1)
    feats = rnd(batch.num_features, seed=seed + 2)
    return batch, text, feats


CASES = {
    "many_images": [["t", (2, 2), "t", (1, 3), (3, 1), "t", (2, 4)], ["t", "t", (4, 4)]],
    "no_images": [["t"] * 5, ["t"] * 3],
    "image_first": [[(2, 2), "t", "t"]],
    "image_last": [["t", "t", (3, 3)]],
    "consecutive": [["t", (1, 1), (1, 2), (2, 1), "t"]],
    "T1_text": [["t"]],
    "T1_image": [[(1, 1)]],
    "only_image": [[(5, 5)]],
}


@pytest.mark.parametrize("name", list(CASES))
def test_packed_forward_backward_byte_equal(name):
    batch, text, feats = packed_case(CASES[name])
    m = batch.src_map.to(DEV)
    T, F = text.shape[0], feats.shape[0]
    # forward: kernel == index golden == masked_scatter (identity-on-text packed layout)
    k = merge_rows(text, feats, m, backend="cuda")
    g = merge_rows_golden(text, feats, m)
    mask = (batch.feature_idx >= 0).to(DEV)[:, None]
    ms = text.masked_scatter(mask, feats)
    assert beq(k, g) and beq(k, ms)
    # backward vs golden vs autograd of masked_scatter
    go = rnd(T, seed=9)
    t1 = text.clone().requires_grad_(True)
    f1 = feats.clone().requires_grad_(True)
    merge_rows(t1, f1, m, backend="cuda").backward(go)
    gt, gf = merge_rows_backward_golden(go, m, T, F)
    t2 = text.clone().requires_grad_(True)
    f2 = feats.clone().requires_grad_(True)
    out2 = t2.masked_scatter(mask, f2)
    out2.backward(go)
    assert beq(t1.grad, gt) and beq(f1.grad, gf)
    assert beq(t1.grad, t2.grad) and beq(f1.grad, f2.grad)


def test_max_size_grid_16k_soft_tokens():
    # 512x512-patch limit: one image of 128 x 128 merged tokens (16384 soft tokens)
    batch, text, feats = packed_case([["t", (128, 128), "t"]])
    assert feats.shape[0] == 16384
    m = batch.src_map.to(DEV)
    k = merge_rows(text, feats, m, backend="cuda")
    assert beq(k, merge_rows_golden(text, feats, m))
    go = rnd(text.shape[0], seed=3)
    t = text.clone().requires_grad_(True)
    f = feats.clone().requires_grad_(True)
    merge_rows(t, f, m, backend="cuda").backward(go)
    gt, gf = merge_rows_backward_golden(go, m, text.shape[0], feats.shape[0])
    assert beq(t.grad, gt) and beq(f.grad, gf)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("h", [8, 64, 7168])
def test_dtype_and_hidden_generic(dtype, h):
    batch, _, _ = packed_case(CASES["many_images"])
    text = rnd(batch.total_tokens, h, 1, dtype)
    feats = rnd(batch.num_features, h, 2, dtype)
    m = batch.src_map.to(DEV)
    assert beq(merge_rows(text, feats, m, backend="cuda"), merge_rows_golden(text, feats, m))


# ------------------------------------------------------------ HF padded layout vs transcription
def make_padded(rows, side):
    S = max(len(r) for r in rows)
    ids = torch.full((len(rows), S), PAD, dtype=torch.int64)
    mask = torch.zeros(len(rows), S, dtype=torch.int64)
    for i, r in enumerate(rows):
        t = torch.tensor(r)
        if side == "left":
            ids[i, S - len(r) :] = t
            mask[i, S - len(r) :] = 1
        else:
            ids[i, : len(r)] = t
            mask[i, : len(r)] = 1
    return ids.to(DEV), mask.to(DEV)


HF_CASES = {
    "single_row_one_image": ([[5, P, 6, 7]], [3], "left"),
    "left_pad_unequal": ([[5, P, 6], [7, 8, 9, 10, 11], [P, P, 12]], [2, 4, 1], "left"),
    "left_pad_no_image_row": ([[1, 2, 3], [P, 4]], [5], "left"),
    "no_padding_equal": ([[1, P, 2], [3, P, 4]], [2, 2], "left"),
    "image_start_end": ([[P, 1, 2, P], [3, 4, 5, 6]], [3, 1], "left"),
    "right_pad_equal_images": ([[1, P, 2], [3, P]], [2, 2], "right"),
    # unequal image tokens + right padding: the HF placement quirk (see doc); must still match
    "right_pad_unequal": ([[1, P, 2], [3, 4]], [3], "right"),
    # the quirk in full: a SHORTER right-padded row with an image gets its soft tokens scattered
    "right_pad_image_row_shorter": ([[P, 1], [P, P, 2, 3]], [3, 3, 3], "right"),
}


@pytest.mark.parametrize("name", list(HF_CASES))
@pytest.mark.parametrize("with_labels", [False, True])
def test_hf_merge_matches_transcription(name, with_labels):
    rows, lens, side = HF_CASES[name]
    ids, mask = make_padded(rows, side)
    emb = rnd(ids.numel(), seed=4).reshape(*ids.shape, H)
    feats = [rnd(n, seed=10 + i) for i, n in enumerate(lens)]
    labels = (
        (torch.arange(ids.numel(), device=DEV).reshape(ids.shape) + 100) if with_labels else None
    )
    try:
        ref = hf_merge_input_ids_with_image_features(feats, emb, ids, mask, labels)
    except (ValueError, AssertionError, RuntimeError) as exc:
        with pytest.raises((K31VisionMergeError, ValueError, AssertionError, RuntimeError)):
            merge_vision_embeddings(emb, ids, mask, feats, labels, backend="cuda")
        pytest.skip(f"reference itself rejects the batch: {type(exc).__name__}")
    out = merge_vision_embeddings(emb, ids, mask, feats, labels, backend="cuda")
    assert beq(out[0], ref[0])
    assert beq(out[1], ref[1])
    assert beq(out[3], ref[3])
    if with_labels:
        assert beq(out[2], ref[2])
    # torch golden backend agrees too
    gold = merge_vision_embeddings(emb, ids, mask, feats, labels, backend="torch")
    assert beq(gold[0], ref[0])


@pytest.mark.parametrize("name", ["left_pad_unequal", "image_start_end", "no_padding_equal"])
def test_hf_merge_backward_matches_autograd_of_transcription(name):
    rows, lens, side = HF_CASES[name]
    ids, mask = make_padded(rows, side)
    emb0 = rnd(ids.numel(), seed=4).reshape(*ids.shape, H)
    feats0 = [rnd(n, seed=10 + i) for i, n in enumerate(lens)]
    g = None

    def run(fn):
        e = emb0.clone().requires_grad_(True)
        fs = [f.clone().requires_grad_(True) for f in feats0]
        out = fn(e, fs)[0]
        nonlocal g
        if g is None:
            g = rnd(out.numel() // H, seed=77).reshape(out.shape)
        out.backward(g)
        return out, e.grad, [f.grad for f in fs]

    ref = run(lambda e, fs: hf_merge_input_ids_with_image_features(fs, e, ids, mask))
    ours = run(lambda e, fs: merge_vision_embeddings(e, ids, mask, fs, backend="cuda"))
    assert beq(ours[0], ref[0]) and beq(ours[1], ref[1])
    assert all(beq(a, b) for a, b in zip(ours[2], ref[2], strict=True))


def test_hf_merge_embeds_cast_to_feature_dtype():
    ids, mask = make_padded([[1, P, 2]], "left")
    emb32 = rnd(3, seed=1, dtype=torch.float32).reshape(1, 3, H)
    feats = [rnd(2, seed=2)]
    out = merge_vision_embeddings(emb32, ids, mask, feats, backend="cuda")[0]
    ref = hf_merge_input_ids_with_image_features(feats, emb32.to(torch.bfloat16), ids, mask)[0]
    assert out.dtype == torch.bfloat16 and beq(out, ref)


# --------------------------------------------------------------------------------- fail closed
def test_validate_rejects_duplicate_oob_and_incomplete():
    ok = torch.tensor([0, 2, -1, 3], dtype=torch.int32)
    validate_src_map(ok, 2, 2)  # n_text=2, F=2: sources 0,2,3 used, feature 3 and 2 used
    with pytest.raises(K31VisionMergeError):
        validate_src_map(torch.tensor([0, 0], dtype=torch.int32), 2, 0)  # not injective
    with pytest.raises(K31VisionMergeError):
        validate_src_map(torch.tensor([0, 4], dtype=torch.int32), 2, 2)  # out of range
    with pytest.raises(K31VisionMergeError):
        validate_src_map(torch.tensor([0, -2], dtype=torch.int32), 2, 2, complete=False)
    with pytest.raises(K31VisionMergeError):
        validate_src_map(torch.tensor([0, 1], dtype=torch.int32), 2, 2)  # features not injected
    validate_src_map(torch.tensor([0, 1], dtype=torch.int32), 2, 2, complete=False)
    with pytest.raises(K31VisionMergeError):
        validate_src_map(torch.tensor([0, 1]), 2, 0)  # int64


def test_merge_rows_fail_closed_inputs():
    text, feats = rnd(4), rnd(2, seed=1)
    m = torch.tensor([0, 4, 1, 5], dtype=torch.int32, device=DEV)
    merge_rows(text, feats, m, backend="cuda")
    with pytest.raises(K31VisionMergeError):  # duplicate source
        merge_rows(
            text, feats, torch.tensor([0, 0, 4, 5], dtype=torch.int32, device=DEV), backend="cuda"
        )
    with pytest.raises(K31VisionMergeError):  # dtype mismatch, no implicit cast
        merge_rows(text, feats.float(), m, backend="cuda")
    with pytest.raises(K31VisionMergeError):  # hidden mismatch
        merge_rows(text, rnd(2, 64), m, backend="cuda")
    with pytest.raises(K31VisionMergeError):  # a feature row never injected
        merge_rows(
            text, feats, torch.tensor([0, 4, 1, 2], dtype=torch.int32, device=DEV), backend="cuda"
        )
    with pytest.raises(RuntimeError):  # raw kernel: hidden bytes not 16B multiple
        from rl_engine.backends.extension import _C

        _C.k31_vision_merge_forward(rnd(2, 12)[:, :11].contiguous(), rnd(1, 11), m[:2].int())
    with pytest.raises(RuntimeError):  # map on CPU
        from rl_engine.backends.extension import _C

        _C.k31_vision_merge_forward(text, feats, m.cpu())


def test_merge_packed_count_mismatch_fails_closed():
    batch, text, feats = packed_case(CASES["many_images"])
    with pytest.raises(K31VisionMergeError):
        merge_packed(text, batch, feats[:-1], backend="cuda")
    with pytest.raises(K31VisionMergeError):
        merge_packed(text[:-1], batch, feats, backend="cuda")


def test_chunk_slice_matches_full_rows():
    batch, text, feats = packed_case(CASES["many_images"])
    m = batch.src_map.to(DEV)
    full = merge_rows(text, feats, m, backend="cuda")
    for c in (1, 2, 3, 7):
        parts = [
            merge_rows(text, feats, m[s : s + c], backend="cuda", complete=False)
            for s in range(0, m.numel(), c)
        ]
        assert beq(torch.cat(parts), full)


def test_zero_rows_and_empty_features():
    text = rnd(3)
    feats = torch.zeros(0, H, dtype=torch.bfloat16, device=DEV)
    m = torch.tensor([0, 1, 2], dtype=torch.int32, device=DEV)
    assert beq(merge_rows(text, feats, m, backend="cuda"), text)
    g = rnd(3, seed=2)
    t = text.clone().requires_grad_(True)
    f = feats.clone().requires_grad_(True)
    merge_rows(t, f, m, backend="cuda").backward(g)
    assert beq(t.grad, g) and f.grad.shape == (0, H)


@pytest.mark.parametrize("with_image", [False, True])
def test_merge_host_or_empty_features(with_image):
    ids = torch.tensor([[10, P if with_image else 11]], device="cuda")
    emb = torch.randn(1, 2, H, device="cuda", dtype=torch.bfloat16)
    features = [torch.randn(2, H, dtype=emb.dtype)] if with_image else []
    out, mask, _, pos = merge_vision_embeddings(
        emb, ids, torch.ones_like(ids), features, backend="cuda"
    )
    expected = torch.cat((emb[:, :1], features[0].cuda()[None]), 1) if with_image else emb
    assert torch.equal(out, expected)
    assert mask.all()
    assert pos.tolist() == [list(range(expected.shape[1]))]


@pytest.mark.parametrize("mask_device", ["cpu", "cuda"])
def test_merge_cpu_ids_with_cuda_embeddings(mask_device):
    ids = torch.tensor([[1, P, 2]])
    mask = torch.ones_like(ids, device=mask_device)
    emb = rnd(3).reshape(1, 3, H)
    feats = [rnd(2, seed=1)]
    expected = hf_merge_input_ids_with_image_features(feats, emb, ids, mask)
    actual = merge_vision_embeddings(emb, ids, mask, feats, backend="cuda")
    for idx in (0, 1, 3):
        assert actual[idx].device == expected[idx].device == emb.device
        assert beq(actual[idx], expected[idx])
