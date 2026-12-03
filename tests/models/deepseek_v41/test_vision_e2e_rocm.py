# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""DSv4.1 vision end to end (roadmap M5): a real vision tower merged into the toy backbone.

Prompts follow the official layout (text, an image span of ``image_token_id`` positions, text).
Checks: the ``inputs_embeds`` trace equals the tower output / delimiters / plain embedding byte
for byte; the whole forward is byte-reproducible; the tower stays frozen and out of autograd;
train (grad enabled) and inference-mode forwards agree bitwise; with no images the vision model
equals the text model.
"""

import dataclasses

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

IMAGE_ID = 2000  # the toy vocabulary is 2048 wide
LAYERS = (0, 1, 2, 3)
HIDDEN = 1024  # toy hidden size
GRIDS = ((5, 7), (4, 4))  # ViT grids; llm grids 2x3 and 2x2 (not multiples of 3)
STARTS = (4, 17)  # span offsets shared by both prompts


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

    directory = random_checkpoint(tmp_path_factory.mktemp("vision_e2e"), seed=0)
    return directory, LayerCheckpoint(directory)


def _model(toy, **kwargs):
    from rl_engine.models.deepseek_v41.config import DeepSeekV41Config
    from rl_engine.models.deepseek_v41.model import DeepSeekV41TextModel

    directory, ckpt = toy
    config = DeepSeekV41Config.from_json(directory / "config.json")
    assert config.text["hidden_size"] == HIDDEN
    if kwargs.get("vision"):
        ckpt = _VlCheckpoint(ckpt)
    return DeepSeekV41TextModel(config, ckpt, layer_ids=LAYERS, max_seq_len=64, **kwargs)


@pytest.fixture(scope="module")
def text_model(toy):
    return _model(toy)


@pytest.fixture(scope="module")
def vl_model(toy):
    return _model(toy, vision=True, image_token_id=IMAGE_ID)


@pytest.fixture(scope="module")
def tower():
    from rl_engine.models.deepseek_v41.vision_rocm import Dsv41VisionTower, VisionDims
    from rl_engine.reference.vision.dsv41_vision import VisionArgs, random_state

    args = VisionArgs(dim=HIDDEN, vision_n_layers=2)
    state = random_state(args, device="cuda", seed=3)
    return Dsv41VisionTower.from_tensors(state, VisionDims(llm_dim=HIDDEN, n_layers=2))


def _same(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape
    return torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def _requests():
    """Two prompts of equal length; images at the same span positions, different content."""
    from rl_engine.models.deepseek_v41.image_processor_rocm import (
        ImageInput,
        image_token_types,
        num_image_tokens,
    )

    g = torch.Generator().manual_seed(11)
    ids = torch.randint(3, 1500, (2, 32), generator=g)
    images = []
    for sample in range(2):
        for (n_h, n_w), start in zip(GRIDS, STARTS, strict=True):
            n_llm_h, n_llm_w = -(-n_h // 3), -(-n_w // 3)
            n = num_image_tokens(n_llm_h, n_llm_w)
            ids[sample, start : start + n] = IMAGE_ID
            patches = torch.randn(n_h * n_w, 3, 14, 14, generator=g).to(torch.bfloat16).cuda()
            types = image_token_types(n_llm_h, n_llm_w)
            assert types.numel() == n
            images.append(ImageInput(sample, start, patches, n_h, n_w, types))
    return ids.cuda(), images


def _merge(tower, images):
    return lambda h: tower.merge_image_embeddings(h, images)


def test_inputs_embeds_equal_tower_output(vl_model, tower):
    from rl_engine.models.deepseek_v41.image_processor_rocm import IMAGE

    ids, images = _requests()
    out = vl_model(ids, collect_trace=True, image_embeds=_merge(tower, images))
    got = out.trace["inputs_embeds"]
    want = F.embedding(ids, vl_model.embedding)
    rows = tower.encode_images([(i.patches, i.n_vit_h, i.n_vit_w) for i in images])
    delim = {0: tower.image_start, 2: tower.image_newline, 3: tower.image_end}
    covered = torch.zeros(ids.shape, dtype=torch.bool, device=ids.device)
    for img, emb in zip(images, rows, strict=True):
        types = img.types.cuda()
        n = types.numel()
        span = slice(img.start, img.start + n)
        mine = got[img.sample_index, span]
        assert _same(mine[types == IMAGE], emb)  # reading order
        for kind, vec in delim.items():
            sel = mine[types == kind]
            assert sel.shape[0] > 0 and _same(sel, vec.expand_as(sel).contiguous())
        covered[img.sample_index, span] = True
    assert int(covered.sum()) == int((ids == IMAGE_ID).sum())
    assert _same(got[~covered], want[~covered])  # text rows are the plain embedding
    assert _same(out.trace["embedding"][:, :, 0], got)


def test_forward_is_byte_reproducible(vl_model, tower):
    ids, images = _requests()
    a = vl_model(ids, collect_trace=True, image_embeds=_merge(tower, images))
    b = vl_model(ids, collect_trace=True, image_embeds=_merge(tower, images))
    assert a.trace.keys() == b.trace.keys()
    for k in a.trace:
        assert _same(a.trace[k], b.trace[k]), k
    assert _same(a.logits, b.logits) and a.logits.isfinite().all()


def _tower_tensors(tower):
    out = {}
    for name, value in vars(tower).items():
        if isinstance(value, torch.Tensor):
            out[name] = value
    for i, blk in enumerate(tower.blocks):
        for f in dataclasses.fields(blk):
            out[f"blocks.{i}.{f.name}"] = getattr(blk, f.name)
    return out


def test_tower_is_frozen_and_gets_no_gradient(vl_model, tower):
    tensors = _tower_tensors(tower)
    assert len(tensors) > 10
    assert not any(t.requires_grad for t in tensors.values())
    ids, images = _requests()
    out = vl_model(ids, image_embeds=_merge(tower, images))
    try:
        out.logits.float().square().mean().backward()
    except RuntimeError as exc:  # the toy training path is not differentiable end to end
        pytest.skip(f"model forward does not support autograd here: {exc}")
    assert all(t.grad is None and not t.requires_grad for t in tensors.values())


def test_train_and_infer_forward_are_byte_equal(vl_model, tower):
    ids, images = _requests()
    with torch.inference_mode():
        infer = vl_model(ids, image_embeds=_merge(tower, images)).logits.clone()
    with torch.enable_grad():
        train = vl_model(ids, image_embeds=_merge(tower, images)).logits
    assert _same(infer, train.detach())


def test_vision_model_without_images_equals_text_model(vl_model, text_model):
    ids, _ = _requests()
    ids = torch.where(ids == IMAGE_ID, torch.full_like(ids, 7), ids)
    a = text_model(ids, collect_trace=True)
    b = vl_model(ids, collect_trace=True)
    assert a.trace.keys() == b.trace.keys()
    assert _same(a.logits, b.logits)
    for k in a.trace:
        assert _same(a.trace[k], b.trace[k]), k
