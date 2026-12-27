# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""UMT5 token states and tokenizer mask against the pinned pipeline.

Most tests use a small tokenizer and a small random encoder, pinned like the released files. Both
sides run the same operators on the same shapes, so they compare bits. ``LONGCAT_VIDEO_ROOT`` adds
the released files. Their token IDs were made with the pipeline's own Transformers 4.41.0.
"""

import gc
import hashlib
import json
import os
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import AutoTokenizer, PreTrainedTokenizerFast, UMT5Config, UMT5EncoderModel

from rl_engine.models.longcat_video_avatar.checkpoint_identity import CHECKPOINT, _layout_sha256
from rl_engine.models.longcat_video_avatar.text_conditioning import (
    PromptTokenizer,
    TextConditioner,
    clean_prompt,
)
from rl_engine.validation.models.longcat_video_avatar.strict_profile import (
    _LISTED,
    StrictProfileError,
    check_strict_run,
    load_profiles,
    record_run,
    strict_environment,
)

pytest.importorskip("ftfy")

BF16, FP32 = torch.bfloat16, torch.float32
PROMPT = (  # of the released fixtures (row 41)
    "A young man in a dark blue shirt sits in a bright office and talks calmly to the camera. "
    "Behind him is a window with a blurred view of a city."
)
NEGATIVE = (  # of run_demo_avatar_single_audio_to_video.py
    "Close-up, Bright tones, overexposed, static, blurred details, subtitles, style, works, "
    "paintings, images, static, overall gray, worst quality, low quality, JPEG compression "
    "residue, ugly, incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, "
    "disfigured, misshapen limbs, fused fingers, still picture, messy background, three legs, "
    "many people in the background, walking backwards"
)
LONG = " ".join(f"word{i}" for i in range(400))
WORDS = 600  # the small vocabulary: w0 has ID 3, w1 has ID 4, and so on


# --- A small checkpoint, and the pinned code on it ---


def write_tokenizer(folder):
    vocab = {"<pad>": 0, "</s>": 1, "<unk>": 2, **{f"w{i}": i + 3 for i in range(WORDS)}}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.post_processor = processors.TemplateProcessing(
        single="$A </s>", special_tokens=[("</s>", 1)]
    )
    tokenizer.add_special_tokens(["<pad>", "</s>", "<unk>"])
    folder.mkdir()
    tokenizer.save(str(folder / "tokenizer.json"))


def write_encoder(folder):
    """FP32 weights as in the release. Each tensor has other values, so none can be exchanged."""
    config = UMT5Config(
        vocab_size=WORDS + 3,
        d_model=64,
        d_kv=16,
        d_ff=128,
        num_heads=4,
        num_layers=2,
        feed_forward_proj="gated-gelu",
        tie_word_embeddings=False,
    )
    with torch.device("meta"):
        shapes = {name: p.shape for name, p in UMT5EncoderModel(config).named_parameters()}
    generator = torch.Generator().manual_seed(1210)
    weights = {}
    for name, shape in shapes.items():
        value = torch.randn(shape, generator=generator, dtype=FP32)
        if "layer_norm" in name:
            value = 1 + 0.2 * value
        elif "shared" not in name and "relative_attention_bias" not in name:
            value *= shape[-1] ** -0.5
        weights[name] = value
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps({**config.to_dict(), "torch_dtype": "float32"}))
    save_file(weights, folder / "model.safetensors", metadata={"format": "pt"})


def write_checkpoint(root):
    """Write both parts and return their pins, in the form of ``checkpoint.json``."""
    write_tokenizer(root / "tokenizer")
    write_encoder(root / "text_encoder")
    pins = {}
    for path in root.glob("*/*"):
        pin = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        if path.suffix == ".safetensors":
            pin["layout_sha256"] = _layout_sha256(path)
        pins[str(path.relative_to(root))] = pin
    return pins


@pytest.fixture
def small(tmp_path, monkeypatch):
    """The root of a small checkpoint that is pinned like the released one."""
    monkeypatch.setitem(CHECKPOINT["video"], "files", write_checkpoint(tmp_path))
    return tmp_path


def load_reference(root, device):
    """The encoder as the pinned demo loads it."""
    encoder = UMT5EncoderModel.from_pretrained(root, subfolder="text_encoder", torch_dtype=BF16)
    return encoder.to(device)


def pinned_pipeline(encoder, tokenizer):
    pinned = pytest.importorskip("longcat_video.pipeline_longcat_video_avatar")
    pipe = object.__new__(pinned.LongCatVideoAvatarPipeline)
    pipe.text_encoder, pipe.tokenizer = encoder, tokenizer
    return pipe


def padded(*rows):
    """The IDs and the mask of 512 tokens for the given IDs."""
    ids = torch.tensor([row + [0] * (512 - len(row)) for row in rows])
    mask = torch.tensor([[1] * len(row) + [0] * (512 - len(row)) for row in rows])
    return ids, mask


# --- Prompts ---


@pytest.mark.parametrize(
    "text, expected",
    [
        ("x < &amp;amp;", "x < &"),  # ftfy leaves HTML alone in a text with "<"
        ("the cafÃ©", "the café"),
        ("“quoted” it’s", '"quoted" it\'s'),
        ("ＡＢＣ　１２３", "ABC 123"),
        ("ﬁne ﬂow", "fine flow"),
        ("a\x07b\x1b[31mc", "abc"),
        ("a\u3000b", "a b"),
        (" a\r\n b\n\n\tc ", "a b c"),
        ("&nbsp;a", "a"),
        ("a&nbsp;b", "a b"),
        ("< &ldquo;a&rdquo;", "< “a”"),  # unescaped after ftfy, which would straighten the quotes
        ("", ""),
    ],
)
def test_cleaning(text, expected):
    assert clean_prompt(text) == expected


def test_cleaning_matches_the_pipeline():
    pinned = pytest.importorskip("longcat_video.pipeline_longcat_video_avatar")
    parts = [
        "x < &amp;amp;",
        "cafÃ©",
        "“q”",
        "Ａ　１",
        "ﬁ",
        "\x1b[31m",
        "\u3000",
        "\r\n",
        "&lt;",
        "",
    ]
    for first in parts:
        for second in parts:
            text = f" {first} {second}"
            assert clean_prompt(text) == pinned.prompt_clean(text)


def test_small_tokenizer(small):
    ids, mask = PromptTokenizer(small)(["w0  &#119;5\nw7", "", "w1 other"])
    expected = padded([3, 8, 10, 1], [1], [4, 2, 1])
    assert ids.dtype == mask.dtype == torch.int64
    assert torch.equal(ids, expected[0]) and torch.equal(mask, expected[1])


def test_long_prompt(small):
    """The text is cut to 511 tokens, so the end token stays. Cutting the IDs would lose it."""
    ids, mask = PromptTokenizer(small)([" ".join(f"w{i}" for i in range(WORDS))])
    assert ids.tolist() == [[*range(3, 514), 1]]
    assert mask.tolist() == [[1] * 512]


def test_mask_keeps_a_typed_pad(small):
    ids, mask = PromptTokenizer(small)(["w0 <pad> w1"])
    expected = padded([3, 0, 4, 1])
    assert torch.equal(ids, expected[0]) and torch.equal(mask, expected[1])


def test_tokenizer_ignores_the_default_device(small):
    tokenizer = PromptTokenizer(small)
    with torch.device("meta"):
        ids, mask = tokenizer(["w1"])
    assert ids.device.type == mask.device.type == "cpu"


@pytest.mark.parametrize("prompts", ["w1 w2", [], ["w1", None], None])
def test_only_a_list_of_strings(small, prompts):
    with pytest.raises(ValueError, match="non-empty list of strings"):
        PromptTokenizer(small)(prompts)


# --- The encoder ---


def test_small_encoder_matches_reference(small, device):
    conditioner = TextConditioner(small).to(device)
    out = conditioner(["w1 w2 w3 w4 w5", "w9 w8"])
    ids, mask = padded([4, 5, 6, 7, 8, 1], [12, 11, 1])
    assert torch.equal(out.token_ids, ids) and torch.equal(out.mask.cpu(), mask)
    assert out.states.dtype == BF16 and out.states.shape == (2, 1, 512, 64)
    assert out.states.device.type == out.mask.device.type == device.type
    assert out.token_ids.device.type == "cpu"
    assert not any(p.requires_grad for p in conditioner.parameters())

    ids, mask = ids.to(device), mask.to(device)
    encoder = load_reference(small, device)

    def encode(mask=mask):
        with torch.no_grad():
            return encoder(ids, mask).last_hidden_state[:, None].to(BF16)

    assert torch.equal(out.states, encode())
    # Each of these mistakes changes the states, so the comparison above can see it.
    assert not torch.equal(out.states, encode(torch.ones_like(mask)))
    bias = encoder.encoder.block[0].layer[0].SelfAttention.relative_attention_bias.weight
    kept = bias.detach().clone()
    bias.data.zero_()
    assert not torch.equal(out.states, encode())
    bias.data.copy_(kept)
    encoder.float()
    assert not torch.equal(out.states, encode())


def test_padding_is_kept(small, device):
    out = TextConditioner(small).to(device)(["w1 w2 w3", "w4"])
    padding = out.states[:, 0][out.mask == 0]
    assert padding.shape == (508 + 510, 64)
    assert padding.any(dim=1).all()
    ids, mask = padded([4, 5, 6, 1], [7, 1])
    with torch.no_grad():
        expected = load_reference(small, device)(ids.to(device), mask.to(device))
    assert torch.equal(padding, expected.last_hidden_state[mask == 0])


def small_tokenizer(root):
    return PreTrainedTokenizerFast(
        tokenizer_file=str(root / "tokenizer" / "tokenizer.json"),
        pad_token="<pad>",
        eos_token="</s>",
        unk_token="<unk>",
    )


def test_small_encoder_matches_pipeline(small, device):
    pipe = pinned_pipeline(load_reference(small, device), small_tokenizer(small))
    prompts, negatives = ["w1  w2 &amp; w3", "w4"], ["w5 w6", ""]
    with torch.no_grad():
        expected = pipe.encode_prompt(prompts, negatives, True, device=device, dtype=BF16)
    positive, negative = TextConditioner(small).to(device).encode_pair(prompts, negatives)
    actual = positive.states, positive.mask, negative.states, negative.mask
    for ours, theirs in zip(actual, expected, strict=True):
        assert ours.dtype == theirs.dtype and torch.equal(ours, theirs)


def watch(encoder):
    """Return the list of the IDs of each encoder call."""
    calls = []
    encoder.register_forward_pre_hook(
        lambda module, args, kwargs: calls.append(kwargs["input_ids"].cpu()), with_kwargs=True
    )
    return calls


def test_prompts_are_encoded_apart(small):
    """The values cannot show this: a joined call can give equal bits."""
    conditioner = TextConditioner(small)
    calls = watch(conditioner.encoder)
    positive, negative = conditioner.encode_pair(["w1", "w2 w3"], ["w4 w5 w6", ""])
    assert len(calls) == 2
    assert torch.equal(calls[0], padded([4, 1], [5, 6, 1])[0])
    assert torch.equal(calls[1], padded([7, 8, 9, 1], [1])[0])
    assert torch.equal(positive.token_ids, calls[0]) and torch.equal(negative.token_ids, calls[1])
    assert torch.equal(positive.states, conditioner(["w1", "w2 w3"]).states)
    assert torch.equal(negative.states, conditioner(["w4 w5 w6", ""]).states)


@pytest.mark.parametrize(
    "negatives, message", [(["w4"], "2 prompts, 1 negative"), (["w4", None], "list of strings")]
)
def test_wrong_pair_is_refused_before_the_encoder_runs(small, negatives, message):
    conditioner = TextConditioner(small)
    calls = watch(conditioner.encoder)
    with pytest.raises(ValueError, match=message):
        conditioner.encode_pair(["w1", "w2"], negatives)
    assert not calls


def test_outer_autocast_is_switched_off(small, device):
    conditioner = TextConditioner(small).to(device)
    expected = conditioner(["w1 w2"]).states
    seen = []
    conditioner.encoder.register_forward_pre_hook(
        lambda *_: seen.append(torch.is_autocast_enabled(device.type))
    )
    # The pinned model has an FP32 autocast around parts of the DiT. The CPU has no FP32 autocast.
    with torch.autocast(device.type, dtype=FP32 if device.type == "cuda" else BF16):
        states = conditioner(["w1 w2"]).states
    assert seen == [False]
    assert states.dtype == BF16 and torch.equal(states, expected)


def test_parent_module_cannot_change_the_encoder(small, device):
    """The small config has the released dropout rate of 0.1, which ``train()`` switches on."""
    conditioner = TextConditioner(small).to(device)
    expected = conditioner(["w1 w2"]).states
    parent = torch.nn.ModuleList([conditioner])
    parent.train()
    parent.requires_grad_(True)
    states = conditioner(["w1 w2"]).states
    assert torch.equal(states, expected) and not states.requires_grad
    for module in parent.modules():  # also reaches the encoder without its parents
        module.train()
    assert torch.equal(conditioner(["w1 w2"]).states, expected)


@pytest.mark.parametrize("part", ["", "encoder.block.1"])
def test_encoder_must_stay_in_bf16(small, part):
    conditioner = TextConditioner(small)
    calls = watch(conditioner.encoder)
    conditioner.get_submodule(part).float()
    with pytest.raises(ValueError, match="must stay in BF16.*float32"):
        conditioner(["w1 w2"])
    assert not calls


@pytest.mark.parametrize(
    "name",
    ["tokenizer/tokenizer.json", "text_encoder/config.json", "text_encoder/model.safetensors"],
)
def test_changed_file_is_refused(small, name):
    TextConditioner(small)
    path = small / name
    data = bytearray(path.read_bytes())
    data[-3] ^= 1
    path.write_bytes(data)
    with pytest.raises(ValueError, match=f"{name}: SHA-256"):
        TextConditioner(small)


# --- The strict profile (row 08) ---


def test_routes_are_those_of_the_component(small, device):
    """Every entry has the kernels of the encoder, and no others."""
    conditioner = TextConditioner(small).to(device)
    for profile_id, profile in load_profiles().items():
        with record_run(profile_id, "text_encoder") as run:
            conditioner(["w1 w2"])
        listed = {k: v for k, v in run.record.dtypes.items() if _LISTED.match(k)}
        assert listed == profile["components"]["text_encoder"]
        counts = [run.record.routes[k] for k in ("aten::mm", "aten::bmm", "aten::_softmax")]
        assert counts == [2 * 7, 2 * 2, 2 * 1]  # q, k, v, o and three of the MLP per block


def test_strict_record(small, profile_id):
    conditioner = TextConditioner(small).cuda()
    ids, mask = (x.cuda() for x in padded([4, 5, 1]))

    def check(call):
        with strict_environment(profile_id), record_run(profile_id, "text_encoder") as run:
            call()
        check_strict_run(run.record, profile_id, "text_encoder", required={})

    check(lambda: conditioner(["w1 w2"]))
    with torch.autocast("cuda", dtype=BF16), pytest.raises(StrictProfileError, match="autocast"):
        check(lambda: conditioner.encoder(ids, mask))
    conditioner.encoder.block[1].layer[1].DenseReluDense.wo.float()
    with pytest.raises(StrictProfileError, match="aten::mm"):
        check(lambda: conditioner.encoder(ids, mask))


# --- The released files ---


@pytest.fixture
def released():
    root = os.getenv("LONGCAT_VIDEO_ROOT")
    if not root:
        pytest.skip("requires LONGCAT_VIDEO_ROOT")
    return Path(root)


@pytest.mark.parametrize(
    "prompt, tokens, digest",
    [
        (PROMPT, 38, "d3de6ed8df2f238391f21463addba40c7de308828559998452d54b69aa36c805"),
        (NEGATIVE, 102, "45869c0e87c147a713427a577ce97f7e80d03195c8bc8be2a366ec5159d6e00d"),
        (  # AutoTokenizer of Transformers 5.13.1 gives 8 tokens
            "a </s> b <pad> c <extra_id_0> d",
            11,
            "1327888f6369d13968edcd1801d17a490bb4d6613db7b0f8be4fbc247af0231c",
        ),
        (
            "the cafÃ© &amp;amp; â€œopenâ€\x9d",
            7,
            "abbee1cb89be1fcbbeb4025c3c7fc27c6eac18e044f28a2da2c3d326e209623d",
        ),
        (LONG, 512, "6de166aa3b2209efdf05451b814fb13a9e2fe3a22eb704d67740f26301701985"),
    ],
    ids=["prompt", "negative", "special", "mojibake", "long"],
)
def test_released_token_ids(released, prompt, tokens, digest):
    ids, mask = PromptTokenizer(released)([prompt])
    assert mask.tolist() == [[1] * tokens + [0] * (512 - tokens)]
    assert ids[0, tokens - 1] == 1
    assert hashlib.sha256(ids.numpy().tobytes()).hexdigest() == digest


def test_released_encoder_matches_pipeline(released, card):
    pairs = [([PROMPT], [NEGATIVE]), ([LONG], [""])]
    tokenizer = AutoTokenizer.from_pretrained(released, subfolder="tokenizer")
    pipe = pinned_pipeline(load_reference(released, card), tokenizer)
    with torch.no_grad():
        expected = [
            [x.cpu() for x in pipe.encode_prompt(*pair, True, device=card, dtype=BF16)]
            for pair in pairs
        ]
    del pipe  # only one encoder at a time on the card
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    conditioner = TextConditioner(released).to(card)
    actual = []
    for pair in pairs:
        positive, negative = conditioner.encode_pair(*pair)
        actual.append([positive.states, positive.mask, negative.states, negative.mask])
    print(f"peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    for ours, theirs in zip(actual, expected, strict=True):
        assert ours[0].shape == (1, 1, 512, 4096)
        for x, y in zip(ours, theirs, strict=True):
            assert x.dtype == y.dtype and torch.equal(x.cpu(), y)
        assert not torch.equal(ours[0], ours[2])
