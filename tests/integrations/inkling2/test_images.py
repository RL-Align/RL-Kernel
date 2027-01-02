# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the image path (INK-62, INK-65, INK-70); Miles and SGLang are stubbed."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

import rl_engine
from rl_engine.integrations.common import inkling2_vision as V
from rl_engine.integrations.orchestrators.miles import inkling2_images as M

H = 6
BF16 = torch.bfloat16


class Tower(torch.nn.Module):
    """Rows depend on the whole call, like the real encoder's: grouping images changes them."""

    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones((), dtype=BF16), requires_grad=False)
        self.calls = []

    def forward(self, patches, grids):
        self.calls.append(grids.tolist())
        return (patches.flatten(1).mean(1, keepdim=True) + patches.shape[0]).expand(-1, H).clone()


def media(*grids):
    grid = torch.tensor([[1, h, w] for h, w in grids])
    n = int(grid.prod(1).sum())
    patches = torch.arange(n, dtype=torch.float32).view(n, 1, 1, 1, 1).expand(n, 2, 4, 4, 3)
    return patches.to(BF16).contiguous(), grid


def test_switch():
    assert not V.images_enabled({}) and V.images_enabled({V.IMAGES: "1"})
    with pytest.raises(ValueError):
        V.images_enabled({V.IMAGES: "yes"})


def test_one_tower_call_per_image():
    patches, grids = media((1, 2), (2, 2), (1, 1))
    tower = Tower()
    rows = V.encode_images(tower, patches, grids)
    assert tower.calls == [[[1, 1, 2]], [[1, 2, 2]], [[1, 1, 1]]]
    alone = V.encode_images(Tower(), patches[2:6], grids[1:2])[0]
    assert torch.equal(rows[1], alone)
    with pytest.raises(ValueError):
        V.encode_images(tower, patches[:-1], grids)
    with pytest.raises(TypeError):
        V.encode_images(tower, patches.float(), grids)


def test_readback_finds_a_feature_mismatch(tmp_path, monkeypatch):
    patches, grids = media((1, 2), (2, 2))
    rows = V.encode_images(Tower(), patches, grids)
    V.record_images("trainer", patches, grids, rows)  # no directory: nothing is written
    monkeypatch.setenv(V.READBACK_DIR, str(tmp_path))
    V.record_images("trainer", patches, grids, rows)
    V.record_images("sglang", patches, grids, rows)
    report = V.compare_records(V.read_records(str(tmp_path)))
    assert report == {
        "encodings": 4,
        "images": 2,
        "images_on_all_sides": 2,
        "mismatched_images": 0,
        "sides": ["sglang", "trainer"],
    }
    rows[1][0, 0] += 1
    V.record_images("sglang", patches, grids, rows)
    assert V.compare_records(V.read_records(str(tmp_path)))["mismatched_images"] == 1


class Decoder(torch.nn.Module):
    """``embed_norm(tok_embeddings(tokens))`` once per forward, as Miles' Inkling2Model."""

    def __init__(self):
        super().__init__()
        self.tok_embeddings = torch.nn.Embedding(8, H, dtype=BF16)
        self.embed_norm = torch.nn.LayerNorm(H, dtype=BF16)

    def forward(self, tokens, positions=None, *, skip_norm=False):
        hidden = self.tok_embeddings(tokens)
        return hidden if skip_norm else self.embed_norm(hidden)


def test_image_rows_replace_only_their_positions():
    model = Decoder()
    tokens = torch.tensor([1, 2, 3, 3, 4])
    text = model(tokens)
    M.ImageRows(model)
    assert torch.equal(model(tokens), text)  # no image: untouched
    rows, at = torch.full((2, H), 7.0, dtype=BF16), torch.tensor([2, 3])
    out = model(tokens, **{M._ROWS: rows, M._ROW_POSITIONS: at})
    assert torch.equal(out[at], rows)
    keep = torch.tensor([0, 1, 4])
    assert torch.equal(out[keep], text[keep])
    out.float().pow(2).sum().backward()
    grad = model.tok_embeddings.weight.grad
    assert grad[3].abs().sum() == 0  # the placeholder id gets no gradient
    assert grad[[1, 2, 4]].abs().sum() > 0
    assert torch.equal(model(tokens), text)  # nothing left over for the next forward
    with pytest.raises(RuntimeError, match="never called embed_norm"):
        model(tokens, skip_norm=True, **{M._ROWS: rows, M._ROW_POSITIONS: at})


def batch_with_images():
    patches, grids = media((1, 2), (1, 1))
    tokens = torch.tensor([5, M.PLACEHOLDER_ID, M.PLACEHOLDER_ID, 6, M.PLACEHOLDER_ID, 7])
    return tokens, {
        "tokens": tokens[None],
        "multimodal_train_inputs": {
            M.PATCHES: patches,
            M.GRIDS: grids,
            M.COUNTS: torch.tensor([2, 1]),
            M.POSITIONS: torch.tensor([1, 2, 4]),
        },
    }


def test_image_kwargs_and_refusals():
    tokens, batch = batch_with_images()
    out = M.image_kwargs(Tower(), batch, tokens)
    assert out[M._ROWS].shape == (3, H) and out[M._ROW_POSITIONS].tolist() == [1, 2, 4]
    assert M.image_kwargs(Tower(), {"multimodal_train_inputs": {}}, tokens) == {}
    assert M.image_kwargs(Tower(), {}, tokens) == {}
    for key, value in (
        (M.COUNTS, torch.tensor([1, 2])),
        (M.POSITIONS, torch.tensor([1, 2])),
        (M.POSITIONS, torch.tensor([0, 1, 2])),
        ("mm_audio_positions", torch.tensor([0])),
    ):
        _, bad = batch_with_images()
        bad["multimodal_train_inputs"][key] = value
        with pytest.raises(ValueError):
            M.image_kwargs(Tower(), bad, tokens)


def trainer_module(cp=False):
    class TitanTrainer:
        def __init__(self, config):
            self.parallelism = SimpleNamespace(pp_enabled=False, cp_enabled=cp)
            self.device = "cpu"
            self.model_parts = [Decoder()]

        def _microbatch_inputs(self, batches):
            return [(b["tokens"].flatten(), None, {"positions": None}, {}) for b in batches]

    return SimpleNamespace(TitanTrainer=TitanTrainer)


def test_trainer_hook(monkeypatch):
    _, batch = batch_with_images()
    module = trainer_module()
    native = module.TitanTrainer._microbatch_inputs
    M.patch_trainer(module)
    assert module.TitanTrainer._microbatch_inputs is native  # off by default
    monkeypatch.setenv(V.IMAGES, "1")
    monkeypatch.setattr(M, "load_tower", lambda path, device: Tower())
    M.patch_trainer(module)
    trainer = module.TitanTrainer(SimpleNamespace(hf_assets_path="ckpt"))
    text = {"tokens": torch.tensor([[1, 2]])}
    (_, _, with_images, _), (_, _, without, _) = trainer._microbatch_inputs([batch, text])
    assert set(with_images) == {"positions", M._ROWS, M._ROW_POSITIONS}
    assert set(without) == {"positions"}
    module = trainer_module(cp=True)
    M.patch_trainer(module)
    with pytest.raises(ValueError, match="CP"):
        module.TitanTrainer(SimpleNamespace(hf_assets_path="ckpt"))


def stub(monkeypatch, name, **attrs):
    parts = name.split(".")
    for i in range(1, len(parts) + 1):
        path = ".".join(parts[:i])
        if path not in sys.modules or i == len(parts):
            monkeypatch.setitem(sys.modules, path, ModuleType(path))
    for key, value in attrs.items():
        setattr(sys.modules[name], key, value)


def test_processor(monkeypatch, tmp_path):
    seen = {}

    class ImageProcessor:
        @classmethod
        def from_pretrained(cls, path):
            return cls()

        def preprocess(self, images):
            seen["images"] = images
            patches, grids = media((1, 2), (1, 1))
            return {
                "vision_patches_bthwc": patches,
                "vision_grid_thw": grids,
                "num_tokens": [2, 1],
            }

    stub(
        monkeypatch,
        "miles.utils.processing_utils",
        load_tokenizer=lambda *a, **k: "tok",
        encode_image_for_rollout_engine=lambda image: f"png:{image}",
    )
    stub(monkeypatch, "sglang.srt.multimodal.inkling2", Inkling2ImageProcessor=ImageProcessor)
    stub(monkeypatch, "sglang.srt.parser.inkling_tokenizer", IMAGE_TOKEN_ID=-101)
    stub(
        monkeypatch,
        "sglang.srt.parser.inkling_renderer",
        check_served_tokenizer=lambda tok, spec: seen.update(spec=spec),
        render_inkling_messages=lambda messages, spec: [1, -101, 2, -101, 3][
            : 1 + 2 * len(messages)
        ],
    )
    processor = M.Inkling2TrainProcessor("ckpt")
    out = processor(text=[{}, {}], images=["a", "b"], images_kwargs={})
    assert out["input_ids"] == [[1, -101, 2, -101, 3]]
    assert seen == {"spec": "inkling2", "images": ["png:a", "png:b"]}  # the request's own bytes
    assert out[M.COUNTS].tolist() == [2, 1]
    with pytest.raises(ValueError):
        processor(text=[{}, {}], images=["a"])
    with pytest.raises(ValueError):
        processor(text=[{}], audios=["x"])
    with pytest.raises(TypeError):
        processor(text="rendered")

    mini = tmp_path / "mini"
    mini.mkdir()
    (mini / "config.json").write_text(
        '{"architectures": ["Inkling2LoopForConditionalGeneration"], "vision_config": {"a": 1}}'
    )
    module = SimpleNamespace(load_processor=lambda name, **kwargs: "native")
    M.patch_processing(module)
    assert module.load_processor(str(mini)) == "native"  # off by default
    monkeypatch.setenv(V.IMAGES, "1")
    M.patch_processing(module)
    assert isinstance(module.load_processor(str(mini), trust_remote_code=True), type(processor))
    assert module.load_processor(str(tmp_path)) == "native"


def test_geo3k_launcher_changes_only_the_data_arguments():
    path = Path(rl_engine.__file__).parent.parent / "scripts/inkling2_miles_geo3k.py"
    spec = importlib.util.spec_from_file_location("geo3k_launcher", path)
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    native = "--prompt-data /d/dapo.jsonl --apply-chat-template --rm-type deepscaler --lr 1e-6"
    assert launcher.geo3k_train_args(native, "/d") == (
        "--prompt-data /d/geo3k/geo3k_train.jsonl --rm-type math --lr 1e-6 "
        "--sglang-enable-multimodal"
    )
    with pytest.raises(ValueError):
        launcher.geo3k_train_args("--rm-type math", "/d")


# ---- SGLang strict binding --------------------------------------------------------------


def item(patches, grid, start=0, **kwargs):
    fields = dict(
        feature=patches,
        model_specific_data={"vision_grid_thw": grid},
        offsets=[(start, start + patches.shape[0] - 1)],
        precomputed_embeddings=None,
        modality="IMAGE",
        is_image=lambda: kwargs.get("modality", "IMAGE") == "IMAGE",
    )
    return SimpleNamespace(**{**fields, **kwargs})


def test_engine_encodes_each_image_alone(monkeypatch, tmp_path):
    from rl_engine.integrations.engines.rollout.sglang.inkling2_strict import images as S

    patches, grids = media((1, 2), (2, 2))
    items = [item(patches[:2], grids[:1]), item(patches[2:], grids[1:], start=9)]
    monkeypatch.setenv(V.READBACK_DIR, str(tmp_path))
    rows = S.encode_items(Tower(), items)
    for got, want in zip(rows, V.encode_images(Tower(), patches, grids), strict=True):
        assert torch.equal(got, want)
    assert {r["side"] for r in V.read_records(str(tmp_path))} == {"sglang"}
    for bad in (
        item(patches[:2], grids[:1], modality="VIDEO"),
        item(patches[:2], grids[:1], precomputed_embeddings=patches),
        item(patches[:2], grids[:1], offsets=[(0, 0), (2, 2)]),
        item(patches[:2], grids[:1], offsets=[(0, 4)]),
    ):
        with pytest.raises(RuntimeError):
            S.encode_items(Tower(), [bad])


def test_engine_decoder_input(monkeypatch):
    from rl_engine.integrations.engines.rollout.sglang.inkling2_strict import images as S

    def prepare(
        input_ids, batch, language_model, kwargs, *, multimodal_model, data_embedding_funcs
    ):
        embedding = language_model.get_input_embeddings()
        assert embedding.num_embeddings == 8 and kwargs == {}
        out = embedding(input_ids.clamp_(max=7))
        found = [i for m in batch.mm_inputs if m is not None for i in m.mm_items]
        out[1:3] = torch.cat(data_embedding_funcs["IMAGE"](found))
        return out

    stub(monkeypatch, "sglang.srt.managers.mm_utils", prepare_mm_inputs=prepare)
    stub(monkeypatch, "sglang.srt.multimodal.modality", Modality=SimpleNamespace(IMAGE="IMAGE"))
    patches, grids = media((1, 2))
    tower = Tower()
    strict = SimpleNamespace(
        config=SimpleNamespace(valid_vocab=6),
        weights=SimpleNamespace(embed=torch.zeros(8, H)),
        embed=lambda ids: ids[:, None].expand(-1, H).to(BF16).clone(),
    )
    model = SimpleNamespace(
        visual=tower, rlk_strict=strict, get_image_feature=lambda i: S.encode_items(tower, i)
    )

    def batch(decode=False, items=(), targets=None):
        return SimpleNamespace(
            extend_input_logprob_token_ids_gpu=targets,
            forward_mode=SimpleNamespace(is_decode=lambda: decode),
            contains_mm_inputs=lambda: bool(items),
            mm_inputs=[None, SimpleNamespace(mm_items=list(items))],
        )

    ids = torch.tensor([4, 900, 900, 5])
    image = item(patches, grids, start=1)
    assert S.decoder_input(model, ids, batch()) is None
    assert S.decoder_input(model, ids, batch(decode=True, items=[image])) is None
    assert tower.calls == []
    out = S.decoder_input(model, ids, batch(items=[image]))
    assert torch.equal(out[1:3], V.encode_images(Tower(), patches, grids)[0])
    assert out[0, 0] == 4 and out[3, 0] == 5
    for targets in (torch.tensor([], dtype=torch.long), torch.tensor([5, 0])):
        scored = S.decoder_input(model, ids, batch(items=[image], targets=targets))
        assert torch.equal(scored, out)
    with pytest.raises(RuntimeError, match="score image placeholders"):  # 7: a clamped hash
        S.decoder_input(model, ids, batch(items=[image], targets=torch.tensor([7, 5])))
    with pytest.raises(RuntimeError, match="precomputed"):
        bad = item(patches, grids, start=1, precomputed_embeddings=patches)
        S.decoder_input(model, ids, batch(items=[bad]))
    model.visual = None
    with pytest.raises(RuntimeError, match="enable-multimodal"):
        S.decoder_input(model, ids, batch(items=[image]))


def test_engine_refusals(monkeypatch):
    from rl_engine.integrations.engines.rollout.sglang.inkling2_strict import images as S

    disagg = SimpleNamespace(
        encoder_only=False, language_only=False, enable_adaptive_dispatch_to_encoder=False
    )
    group = SimpleNamespace(world_size=1)
    stub(
        monkeypatch,
        "sglang.srt.runtime_context",
        get_disagg=lambda: disagg,
        get_parallel=lambda: SimpleNamespace(attn_tp_group=group),
    )
    monkeypatch.delenv(V.IMAGES, raising=False)
    with pytest.raises(RuntimeError, match="serves text only"):
        S.require_supported()
    monkeypatch.setenv(V.IMAGES, "1")
    S.require_supported()
    disagg.enable_adaptive_dispatch_to_encoder = True
    with pytest.raises(RuntimeError, match="separate encoder"):
        S.require_supported()
    disagg.enable_adaptive_dispatch_to_encoder = False
    group.world_size = 2
    with pytest.raises(RuntimeError, match="TP1"):
        S.require_supported()


def test_image_check_expands_like_the_trainer(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(rl_engine.__file__).parent.parent / "scripts"))
    check = importlib.import_module("inkling2_sglang_image_check")
    assert check.PLACEHOLDER == M.PLACEHOLDER_ID
    processor = SimpleNamespace(
        preprocess=lambda images: {
            "num_tokens": [3, 2],
            "vision_patches_bthwc": "patches",
            "vision_grid_thw": "grids",
        }
    )
    item = check.expand({"prompt": [5, -101, 6, -101, 7], "images": ["a", "b"]}, processor)
    p = check.PLACEHOLDER
    assert item["tokens"] == [5, p, p, p, 6, p, p, 7] and item["positions"] == [1, 2, 3, 5, 6]
    text = check.expand({"prompt": [5, 6], "images": []}, processor)
    assert text["tokens"] == [5, 6] and text["counts"] == [] and text["positions"] == []
    assert check.images_cut([item, text], []) == 0
    assert check.images_cut([item, text], ["--chunked-prefill-size", "2"]) == 2
    assert check.images_cut([item, text], ["--chunked-prefill-size", "4"]) == 0
