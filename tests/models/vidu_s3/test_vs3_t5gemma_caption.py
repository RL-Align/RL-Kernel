# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""T5Gemma caption contract (RFC #1015 row 30), tiny random-weight encoder."""

from __future__ import annotations

import importlib.util
import pathlib

import pytest
import torch

from rl_engine.validation.models import vidu_s3_caption as C

pytest.importorskip("transformers.models.t5gemma")

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
BF = torch.bfloat16
GATE = (
    pathlib.Path(__file__).resolve().parents[3] / "benchmarks/vidu_s3/row30_t5gemma_caption_gate.py"
)


@pytest.fixture(scope="module")
def prompts():
    return C.load_prompts()


def test_fixture_is_small_plain_text(prompts):
    raw = C.PROMPT_FIXTURE.read_bytes()
    assert C.PROMPT_FIXTURE.suffix == ".txt" and len(raw) < 4096
    raw.decode("ascii")
    assert 5 <= len(prompts) <= 12
    lengths = sorted(len(p.split()) for p in prompts)
    assert lengths[0] < 8 and lengths[-1] > 25  # short and long captions both present


def test_released_pp4_layout():
    assert [len(r) for r in C.released_pp4_split(42)] == [11, 11, 10, 10]
    assert [(r.start, r.stop) for r in C.released_pp4_split(42)] == [
        (0, 11),
        (11, 22),
        (22, 32),
        (32, 42),
    ]
    flat = [i for r in C.released_pp4_split(42) for i in r]
    assert flat == list(range(42))
    assert C.RELEASED["encoder_hidden"] == C.RELEASED["text_dim"] == 3584
    assert C.RELEASED["caption_hidden"] == C.RELEASED["caption_length"] == 4096


def test_tokenizer_truncates_and_right_pads(prompts):
    tok = C.HashTokenizer()
    ids, mask = tok([prompts[0], prompts[-1]], max_length=12, padding=True)
    assert ids.shape == (2, 12) and int(mask[1].sum()) == 12
    assert ids[0, 0] == C.BOS and int(mask[0].sum()) == len(prompts[0].split()) + 1
    assert (ids[mask == 0] == C.PAD).all() and mask[0, : int(mask[0].sum())].all()
    with pytest.raises(ValueError):
        tok(prompts[:2], max_length=12, padding=False)


@pytest.mark.parametrize("device", DEVICES)
def test_encoder_repeat_is_bitwise_equal(prompts, device):
    enc = C.tiny_encoder(device=device)
    tok = C.HashTokenizer()
    ids, mask = tok(prompts[:3], max_length=128, padding=True)
    a, _ = C.encode(enc, ids, mask)
    b, _ = C.encode(enc, ids, mask)
    assert a.dtype == BF and a.shape == (3, ids.shape[1], 64)
    assert torch.equal(a, b)


def test_eager_attention_is_padding_and_batch_invariant_on_cpu(prompts):
    rows = C.invariance(
        C.tiny_encoder(attn="eager"),
        C.HashTokenizer(),
        prompts,
        max_length=128,
        bucket=64,
    )
    assert rows and all(r["equal"] for r in rows)


def test_sdpa_difference_is_only_from_padded_length_on_cpu(prompts):
    """Recorded CPU finding: SDPA bytes depend on the padded key length only."""
    rows = C.invariance(
        C.tiny_encoder(attn="sdpa"),
        C.HashTokenizer(),
        prompts,
        max_length=128,
        bucket=64,
    )
    same_len = [r for r in rows if r["padded_to"] == r["tokens"]]
    assert same_len and all(r["equal"] for r in same_len)  # batch and neighbours do not matter
    for r in rows:
        if not r["equal"]:
            assert r["padded_to"] != r["tokens"]
            assert r["first_divergence"]["hidden_index"] >= 1  # embeddings never differ


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("attn", ["sdpa", "eager"])
def test_placement_report_is_self_consistent_on_every_device(prompts, device, attn):
    """Invariance on CUDA is a measurement (gate report), not an assertion; check the probe."""
    rows = C.invariance(
        C.tiny_encoder(attn=attn, device=device),
        C.HashTokenizer(),
        prompts[:3],
        max_length=128,
        bucket=64,
    )
    assert rows
    for r in rows:
        assert r["equal"] == (r["digest"] == r["alone_digest"])
        assert (r["first_divergence"] is None) == r["equal"]


@pytest.mark.parametrize("device", DEVICES)
def test_sdpa_at_max_length_4096(device):
    enc = C.tiny_encoder(attn="sdpa", device=device)
    tok = C.HashTokenizer()
    text = " ".join(f"w{i}" for i in range(5000))
    ids, mask = tok([text], max_length=4096, padding=False)
    assert ids.shape == (1, 4096) and int(mask.sum()) == 4096
    alone, _ = C.encode(enc, ids, mask)
    again, _ = C.encode(enc, ids, mask)
    short = "a presenter greets the camera"
    ids2, mask2 = tok([text, short], max_length=4096, padding=True)
    both, _ = C.encode(enc, ids2, mask2)
    assert torch.equal(alone, again)
    if device == "cpu":  # CUDA: see the gate report
        assert torch.equal(alone[0], both[0])  # at max_length there is no pad to change


@pytest.mark.parametrize("device", DEVICES)
def test_projection_3584_to_4096_matches_float64_within_bf16_tolerance(device):
    g = torch.Generator(device="cpu").manual_seed(1)
    w = (torch.randn(4096, 3584, generator=g) / 3584**0.5).to(BF).to(device)
    b = (0.02 * torch.randn(4096, generator=g)).to(BF).to(device)
    x = torch.randn(33, 3584, generator=g).to(BF).to(device)
    y = C.project(x, w, b)
    assert y.shape == (33, 4096) and y.dtype == BF
    rep = C.projection_check(y, x, w, b)
    assert rep["within_tolerance"] and rep["max_err_over_allowed"] < 1.0
    assert torch.equal(y, C.project(x.clone(), w, b))  # deterministic
    # a deliberately wrong projection must fail the same check
    bad = y.clone()
    bad[0, 0] = bad[0, 0] * 1.05 + 0.1
    assert not C.projection_check(bad, x, w, b)["within_tolerance"]


def _encode_fn(enc, tok):
    def encode_text(text):
        ids, mask = tok([text], max_length=128, padding=False)
        h, _ = C.encode(enc, ids, mask)
        return h[0]

    return encode_text


def test_cache_reuse_and_invalidation_with_row13_caption_kv(prompts):
    enc, tok = C.tiny_encoder(), C.HashTokenizer()
    g = torch.Generator(device="cpu").manual_seed(2)
    w = (torch.randn(256, 64, generator=g) / 8).to(BF)
    b = (0.02 * torch.randn(256, generator=g)).to(BF)
    a, c = prompts[1], prompts[2]

    steady_cache = C.CaptionStateCache(_encode_fn(enc, tok))
    steady = C.run_driver({0: a}, steady_cache, w, b, chunks=4)
    assert steady_cache.encodes == 1 and len(steady["stores"]) == 1
    assert steady["hits"] == steady["lookups"] - 1 > 0  # unchanged prompt: KV reused every time

    swap_cache = C.CaptionStateCache(_encode_fn(enc, tok))
    swap = C.run_driver({0: a, 2: c, 4: a}, swap_cache, w, b, chunks=4)
    keys = [s["prompt_key"] for s in swap["stores"]]
    assert keys == [0, 2, 4]  # rebuilt exactly when the prompt chunk changes
    d = [s["digest"] for s in swap["stores"]]
    assert d[0] != d[1] and d[0] == d[2]  # new text -> new KV; same text -> same bytes
    assert swap_cache.encodes == 2 and swap_cache.hits == 1  # third use is a state-cache hit
    assert swap["final_latent"] != steady["final_latent"]

    warm_cache = C.CaptionStateCache(_encode_fn(enc, tok))
    warm_cache.get(a)
    warm_cache.get(c)
    warm = C.run_driver({0: a, 2: c, 4: a}, warm_cache, w, b, chunks=4)
    assert warm_cache.encodes == 2  # nothing re-encoded
    assert warm["final_latent"] == swap["final_latent"]  # cached states give the same rollout


def test_state_cache_is_bounded_lru():
    cache = C.CaptionStateCache(lambda t: torch.zeros(1), capacity=2)
    for t in ("a", "b", "a", "c", "b"):
        cache.get(t)
    assert cache.encodes == 4 and cache.hits == 1  # "b" was evicted by "c"
    assert list(cache.entries) == ["c", "b"]


def test_released_loading_recipe_roundtrip(tmp_path, prompts):
    """``load_encoder`` on a saved encoder-decoder checkpoint keeps only the encoder half."""
    from transformers.models.t5gemma.configuration_t5gemma import T5GemmaConfig, T5GemmaModuleConfig
    from transformers.models.t5gemma.modeling_t5gemma import T5GemmaForConditionalGeneration

    mc = dict(
        hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, head_dim=8, vocab_size=128, query_pre_attn_scalar=8,
        layer_types=["sliding_attention", "full_attention"],
    )  # fmt: skip
    cfg = T5GemmaConfig(
        encoder=T5GemmaModuleConfig(**mc),
        decoder=T5GemmaModuleConfig(**mc, is_decoder=True, cross_attention_hidden_size=32),
        is_encoder_decoder=True,
    )
    torch.manual_seed(0)
    full = T5GemmaForConditionalGeneration._from_config(
        cfg, attn_implementation="sdpa", dtype=BF
    ).eval()
    full.save_pretrained(tmp_path)
    enc = C.load_encoder(str(tmp_path), device="cpu")
    tok = C.HashTokenizer(128)
    ids, mask = tok(prompts[:2], max_length=64, padding=True)
    got, _ = C.encode(enc, ids, mask)
    with torch.no_grad():
        want = full.get_encoder()(input_ids=ids, attention_mask=mask).last_hidden_state
    assert enc.config._attn_implementation == "sdpa"
    assert not hasattr(enc, "decoder") and torch.equal(got, want)


def test_gate_compare_mode(tmp_path):
    spec = importlib.util.spec_from_file_location("row30_gate", GATE)
    assert spec is not None and spec.loader is not None
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    assert gate.long_prompt(["a b c"], 100).split()[:3] == ["a", "b", "c"]
    assert len(gate.long_prompt(["a b c"], 100).split()) > 100


def test_alone_caption_attends_without_mask_batched_with_mask(prompts):
    """The released single-string path has no mask; any batch carries one (different kernel)."""
    kinds = C.sdpa_call_kinds(
        C.tiny_encoder(attn="sdpa"), C.HashTokenizer(), [prompts[-1], prompts[0]], max_length=128
    )
    assert kinds["alone"]["calls"] == kinds["batched"]["calls"] == 4
    assert kinds["alone"]["with_mask"] == 0
    assert kinds["batched"]["with_mask"] == 4
    assert kinds["alone"]["enable_gqa"] == 4 and kinds["batched"]["enable_gqa"] == 0
    assert kinds["alone"]["q_shape"][0] == 1 and kinds["batched"]["q_shape"][0] == 2


def test_signed_zeros_count_as_a_difference(monkeypatch, prompts):
    zero, neg = torch.zeros(3, 4, dtype=BF), -torch.zeros(3, 4, dtype=BF)
    assert torch.equal(zero, neg) and not C.same_bytes(zero, neg) and C.same_bytes(zero, zero)
    assert C.first_divergence([zero, zero], [zero, neg]) == {"hidden_index": 1, "max_abs_diff": 0.0}

    def encode(encoder, tok, pl, *, max_length, with_layers):
        out = zero if len(pl.texts) == 1 else neg
        return out, [out]

    monkeypatch.setattr(C, "encode_placement", encode)
    rows = C.invariance(None, C.HashTokenizer(), prompts[:2], max_length=128)
    assert any(not r["equal"] for r in rows)
    for r in rows:
        assert r["equal"] == (r["digest"] == r["alone_digest"])
        assert (r["first_divergence"] is None) == r["equal"]
