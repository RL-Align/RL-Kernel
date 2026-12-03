# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""DSv4.1 vision wiring of the text backbone (roadmap M5, text side) on the toy checkpoint.

* text-only is untouched: a vision model without images equals the text model byte for byte;
* ``image_embeds`` (``merge(h) -> h``) lands at the ``inputs_embeds`` trace point, image-id
  tokens route by ``bias_vl`` (checked against the official-style golden on the recorded
  gate logits) and get no Engram contribution, and are excluded from n-grams;
* images are refused at ``start_pos > 0``, off the first pipeline stage, on a text-only model.

The toy checkpoint has no ``gate.bias_vl``; a thin checkpoint wrapper synthesizes it.
"""

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

IMAGE_ID = 2000  # the toy vocabulary is 2048 wide
LAYERS = (0, 1, 2, 3)  # layer 1 carries the toy Engram


class _VlCheckpoint:
    """Delegates to a ``LayerCheckpoint`` and adds ``layers.N.ffn.gate.bias_vl``."""

    def __init__(self, inner):
        self._inner = inner

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def tensor(self, key, *, device="cpu"):
        if key.endswith(".gate.bias_vl"):
            base = self._inner.tensor(key[: -len("_vl")], device=device).float()
            return (base.flip(0) * 4.0 + 1.0).contiguous()
        return self._inner.tensor(key, device=device)


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    from rl_engine.models.deepseek_v41.checkpoint import LayerCheckpoint
    from rl_engine.models.deepseek_v41.toy_rocm import random_checkpoint

    directory = random_checkpoint(tmp_path_factory.mktemp("vision_toy"), seed=0)
    return directory, LayerCheckpoint(directory)


def _model(toy, **kwargs):
    from rl_engine.models.deepseek_v41.config import DeepSeekV41Config
    from rl_engine.models.deepseek_v41.model import DeepSeekV41TextModel

    directory, ckpt = toy
    config = DeepSeekV41Config.from_json(directory / "config.json")
    if kwargs.get("vision"):
        ckpt = _VlCheckpoint(ckpt)
    return DeepSeekV41TextModel(
        config, ckpt, layer_ids=kwargs.pop("layer_ids", LAYERS), max_seq_len=64, **kwargs
    )


@pytest.fixture(scope="module")
def text_model(toy):
    return _model(toy)


@pytest.fixture(scope="module")
def vl_model(toy):
    return _model(toy, vision=True, image_token_id=IMAGE_ID)


def _ids(with_images=True):
    g = torch.Generator().manual_seed(1)
    ids = torch.randint(3, 1500, (2, 24), generator=g)
    if with_images:
        ids[0, 5:11] = IMAGE_ID
        ids[1, 2:6] = IMAGE_ID
    return ids.cuda()


def _merge_rows(ids, model):
    """A fake vision tower: known rows for every image position."""
    mask = ids == IMAGE_ID
    rows = (torch.arange(int(mask.sum()), device=ids.device).float()[:, None] * 0.01 + 0.5).expand(
        -1, model.config.text["hidden_size"]
    )

    def merge(h):
        h[mask] = rows.to(h.dtype)
        return h

    return merge, mask, rows


def _same(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape
    return torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def test_text_only_is_byte_identical(text_model, vl_model):
    ids = _ids(with_images=False)
    a = text_model(ids, collect_trace=True)
    b = vl_model(ids, collect_trace=True)
    assert a.trace.keys() == b.trace.keys() and "inputs_embeds" not in b.trace
    for k in a.trace:
        assert _same(a.trace[k], b.trace[k]), k
    assert _same(a.logits, b.logits)
    # image-id tokens without a merge callable are plain text (the official behaviour)
    ids = _ids()
    a, b = text_model(ids), vl_model(ids)
    assert _same(a.logits, b.logits)
    # decode after a text prefill is unchanged too
    step = torch.tensor([[7], [9]], device="cuda")
    assert _same(text_model(step, start_pos=24).logits, vl_model(step, start_pos=24).logits)


def test_merge_lands_at_inputs_embeds_and_routes_by_bias_vl(vl_model, monkeypatch):
    from rl_engine.models.deepseek_v41 import moe_rocm
    from rl_engine.reference.moe import dsv41_router_vl as golden

    ids = _ids()
    merge, mask, rows = _merge_rows(ids, vl_model)
    calls = []
    real = moe_rocm.route_topk_triton

    def spy(logits, bias, scale, **kw):
        out = real(logits, bias, scale, **kw)
        calls.append((logits.clone(), bias, scale, kw, out))
        return out

    monkeypatch.setattr(moe_rocm, "route_topk_triton", spy)
    out = vl_model(ids, collect_trace=True, image_embeds=merge)
    monkeypatch.undo()

    want = F.embedding(ids, vl_model.embedding)
    want[mask] = rows.to(want.dtype)
    assert _same(out.trace["inputs_embeds"], want)
    assert _same(out.trace["embedding"][:, :, 0], want)

    assert len(calls) == len(LAYERS)
    flat = mask.reshape(-1)
    for logits, bias, scale, kw, (w, i) in calls:
        assert kw["bias_vl"] is not None and kw["image_token_id"] == IMAGE_ID
        gw, gi = golden.route_topk_vl(logits, bias, kw["bias_vl"], flat, scale)
        assert torch.equal(i, gi) and _same(w, gw)
        _, text_ids = real(logits, bias, scale)
        assert torch.equal(i[~flat], text_ids[~flat])
    # the bias really changes the choice somewhere (the case discriminates)
    assert any(not torch.equal(real(c[0], c[1], c[2])[1][flat], c[4][1][flat]) for c in calls)
    assert out.trace["logits"].isfinite().all()


def test_engram_ignores_image_tokens(vl_model, text_model):
    ids = _ids()
    merge, mask, _ = _merge_rows(ids, vl_model)
    seen = []
    handle = vl_model.hasher.register_forward_hook(lambda m, a, o: seen.append(a))
    try:
        out = vl_model(ids, collect_trace=True, image_embeds=merge)
    finally:
        handle.remove()
    assert len(seen[0]) == 3 and torch.equal(seen[0][2], ~mask)
    # image positions get no Engram contribution: layer 1's engram output == its input
    engram, before = out.trace["layers.1.engram"], out.trace["layers.0.hidden"]
    assert _same(engram[mask], before[mask])
    assert not torch.equal(engram[~mask], before[~mask])
    # a mask of all True is the unmasked hash; masking image ids changes neighbours' n-grams
    hasher = vl_model.hasher
    plain = hasher(ids)
    assert _same(hasher(ids, 0, torch.ones_like(mask)), plain)
    masked = hasher(ids, 0, ~mask)
    assert not torch.equal(masked, plain)
    after_span = (0, 11)  # first text token after the span: its n-gram reaches into it
    assert not torch.equal(masked[after_span], plain[after_span])
    assert torch.equal(masked[0, 20], plain[0, 20])  # n-gram wholly past the span
    assert out.trace["layers.1.engram"].isfinite().all()


def test_images_are_refused_where_they_cannot_enter(toy, vl_model, text_model):
    ids = _ids()
    merge, _, _ = _merge_rows(ids, vl_model)
    vl_model(ids[:, :16])  # prefill, then a decode step
    with pytest.raises(ValueError, match="start_pos 0"):
        vl_model(ids[:, 16:17], start_pos=16, image_embeds=merge)
    with pytest.raises(ValueError, match="vision=True"):
        text_model(ids, image_embeds=merge)
    stage = _model(toy, vision=True, image_token_id=IMAGE_ID, first_stage=False)
    with pytest.raises(ValueError, match="first pipeline stage"):
        stage(ids, image_embeds=merge)
    with pytest.raises(ValueError, match="merged"):
        vl_model(ids, image_embeds=lambda h: h[:, :-1])


def test_vision_needs_an_image_id(toy):
    with pytest.raises(ValueError, match="image_token_id"):
        _model(toy, vision=True)  # the toy config has no top-level image_token_id
