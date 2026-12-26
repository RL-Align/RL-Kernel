# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""The pinned LongCat pipeline with small random models."""

import hashlib
import importlib.util
import subprocess
from contextlib import nullcontext
from functools import partial
from pathlib import Path

import pytest
import torch

from rl_engine.models.longcat_video_avatar.audio_window_indices import audio_window_indices
from rl_engine.validation.cross_config._execution import canonical_fingerprint


def weight_digest(module):
    digest = hashlib.sha256()
    for name, value in module.state_dict().items():
        digest.update(str((name, value.dtype, tuple(value.shape))).encode())
        digest.update(value.detach().cpu().contiguous().flatten().view(torch.uint8).numpy())
    return digest.hexdigest()


def attention_route():
    """FlashAttention 2 as released, or xFormers where it is missing."""
    if importlib.util.find_spec("flash_attn"):
        return "flash_attn"
    pytest.importorskip("xformers")
    return "xformers"


@pytest.fixture(scope="session")
def build_dit():
    """The pinned DiT on the CPU with random weights and two released-style adapters."""
    vendor = pytest.importorskip("longcat_video.modules.avatar.longcat_video_dit_avatar")
    from longcat_video.modules.lora_utils import create_lora_network

    def build(depth, **attention):
        bf = torch.bfloat16
        dit = (
            vendor.LongCatVideoAvatarTransformer3DModel(
                depth=depth,
                hidden_size=256,
                num_heads=2,
                caption_channels=64,
                adaln_tembed_dim=64,
                frequency_embedding_size=64,
                cp_split_hw=(1, 1),
                text_tokens_zero_pad=True,
                audio_block=5,
                audio_channel=32,
                intermediate_dim=64,
                output_dim=64,
                **attention,
            )
            .eval()
            .to(bf)
        )
        dit.t_embedder.float()
        dit.final_layer.float()
        for block in dit.blocks:
            block.adaLN_modulation.float()
            block.audio_adaLN_modulation.float()
        name = (
            "lora___lorahyphen___blocks___lorahyphen___{}___lorahyphen___attn___lorahyphen___proj"
        )
        keys = {name.format(i) + ".lora_down.weight": None for i in range(depth)}
        for role in ("dmd", "opsd"):
            adapter = create_lora_network(dit, keys, 1.0, 8, 4)
            # The pinned code creates the layers in the order of a set, which differs per process.
            for lora in sorted(adapter.loras, key=lambda lora: lora.lora_name):
                torch.nn.init.kaiming_uniform_(lora.lora_down.weight, a=5**0.5)
                torch.nn.init.normal_(lora.lora_up.weight, std=0.1)
            dit.lora_dict[role] = adapter
        return dit

    return build


@pytest.fixture(scope="module")
def reference(build_pipeline):
    return build_pipeline(depth=1)


@pytest.fixture(scope="session")
def build_pipeline(build_dit):
    return torch.random.fork_rng()(partial(_build_pipeline, build_dit))


def _build_pipeline(build_dit, depth):
    upstream = pytest.importorskip("longcat_video")
    from longcat_video.pipeline_longcat_video_avatar import (
        AutoencoderKLWan,
        FlowMatchEulerDiscreteScheduler,
        LongCatVideoAvatarPipeline,
    )
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import (
        PreTrainedTokenizerFast,
        UMT5Config,
        UMT5EncoderModel,
        WhisperConfig,
        WhisperFeatureExtractor,
        WhisperModel,
    )

    from rl_engine.validation.models.longcat_video_avatar.evidence_schema import CaptureProfile
    from rl_engine.validation.models.longcat_video_avatar.reference_capture import (
        REFERENCE_REVISION,
    )

    source = Path(next(iter(upstream.__path__))) / "pipeline_longcat_video_avatar.py"
    assert hashlib.sha256(source.read_bytes()).hexdigest() == (
        "99046f994d722bd7289a2abedc39d34518969369f268f2ac4833b9e1e3e0e63d"
    )
    torch.manual_seed(17)
    bf = torch.bfloat16
    route = attention_route()
    switch = {"flash_attn": "enable_flashattn2", "xformers": "enable_xformers"}[route]
    dit = build_dit(depth, **{switch: True}).cuda()
    dit.enable_lora_mix("dmd", "opsd", mix_alpha=1.0, mix_steps=4)

    vocab = {"[PAD]": 0, "[UNK]": 1, "hello": 2, "world": 3}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    text = (
        UMT5EncoderModel(
            UMT5Config(vocab_size=4, d_model=64, d_ff=128, d_kv=32, num_heads=2, num_layers=1)
        )
        .eval()
        .to(bf)
    )
    vae = AutoencoderKLWan(base_dim=8, num_res_blocks=1).eval().to(bf)
    whisper = (
        WhisperModel(
            WhisperConfig(
                d_model=32,
                encoder_layers=32,
                decoder_layers=1,
                encoder_attention_heads=2,
                decoder_attention_heads=2,
                encoder_ffn_dim=64,
                decoder_ffn_dim=64,
                vocab_size=16,
                pad_token_id=0,
                bos_token_id=1,
                eos_token_id=2,
                decoder_start_token_id=1,
            )
        )
        .eval()
        .cuda()
        .float()
    )
    scheduler = FlowMatchEulerDiscreteScheduler(shift=7.0, time_shift_type="linear")
    pipe = LongCatVideoAvatarPipeline(
        PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]", pad_token="[PAD]"),
        text,
        vae,
        scheduler,
        dit,
        whisper,
        WhisperFeatureExtractor(),
        model_type="avatar-v1.5",
    ).to("cuda")
    components = dict(dit=dit, text=text, vae=vae, whisper=whisper, **dit.lora_dict)
    profile = CaptureProfile(
        checkpoint_sha256=canonical_fingerprint(
            {k: weight_digest(v) for k, v in components.items()}
        ),
        code_revision=REFERENCE_REVISION,
        device=torch.cuda.get_device_name(),
        driver=subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
        ).splitlines()[0],
        torch_version=torch.__version__,
        dtype="bfloat16",
        attention_route=route,
        deterministic=torch.are_deterministic_algorithms_enabled(),
        tf32=torch.backends.cuda.matmul.allow_tf32,
        scheduler_sha256=canonical_fingerprint(
            {k: v for k, v in scheduler.config.items() if not k.startswith("_")}
        ),
    )
    return pipe, profile


@pytest.fixture
def generate(reference):
    import numpy as np
    from PIL import Image

    from rl_engine.validation.models.longcat_video_avatar.reference_capture import capture_reference

    pipe, profile = reference
    image = Image.fromarray(
        np.random.default_rng(17).integers(0, 256, (480, 832, 3), dtype=np.uint8)
    )

    @torch.no_grad()
    def run(frames=5, *, observe=True, start_frame=0):
        wave = np.sin(np.arange(frames * 640) * 0.09).astype("float32") * 0.2
        pipe._prompt_cache_key = None
        generator = torch.Generator(device="cuda").manual_seed(17)
        scope = capture_reference(pipe, profile) if observe else nullcontext()
        with scope as capture:
            features = pipe.get_audio_embedding_whisper(
                wave, fps=25, device="cuda", use_loudness_norm=False
            )
            windows = audio_window_indices(len(features), frames, start_frame=start_frame)
            output = pipe.generate_ai2v(
                image=image,
                prompt="hello world",
                audio_emb=features[windows][None],
                generator=generator,
                num_frames=frames,
                num_inference_steps=8,
                use_distill=True,
                text_guidance_scale=1.0,
                audio_guidance_scale=1.0,
                output_type="latent",
                max_sequence_length=16,
            )
        return output.cpu(), generator.get_state(), capture

    return run
