# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CUDA integration with the pinned LongCat-Video checkout on PYTHONPATH."""

import hashlib
import subprocess
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from rl_engine.models.longcat_video_avatar.audio_window_indices import audio_window_indices
from rl_engine.validation.cross_config._execution import canonical_fingerprint

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires one CUDA GPU")


def weight_digest(module):
    digest = hashlib.sha256()
    for name, value in module.state_dict().items():
        digest.update(str((name, value.dtype, tuple(value.shape))).encode())
        digest.update(value.detach().cpu().contiguous().flatten().view(torch.uint8).numpy())
    return digest.hexdigest()


@pytest.fixture(scope="module")
@torch.random.fork_rng()
def reference():
    upstream = pytest.importorskip("longcat_video")
    from longcat_video.modules.lora_utils import create_lora_network
    from longcat_video.pipeline_longcat_video_avatar import (
        AutoencoderKLWan,
        FlowMatchEulerDiscreteScheduler,
        LongCatVideoAvatarPipeline,
        LongCatVideoAvatarTransformer3DModel,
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
    dit = (
        LongCatVideoAvatarTransformer3DModel(
            depth=1,
            hidden_size=256,
            num_heads=2,
            caption_channels=64,
            adaln_tembed_dim=64,
            frequency_embedding_size=64,
            enable_xformers=True,
            cp_split_hw=(1, 1),
            text_tokens_zero_pad=True,
            audio_block=5,
            audio_channel=32,
            intermediate_dim=64,
            output_dim=64,
        )
        .cuda()
        .eval()
        .to(bf)
    )
    dit.t_embedder.float()
    dit.final_layer.float()
    dit.blocks[0].adaLN_modulation.float()
    dit.blocks[0].audio_adaLN_modulation.float()
    target = "lora___lorahyphen___blocks___lorahyphen___0___lorahyphen___attn___lorahyphen___proj"
    for role in ("dmd", "opsd"):
        adapter = create_lora_network(dit, {target + ".lora_down.weight": None}, 1.0, 8, 4)
        torch.nn.init.normal_(adapter.loras[0].lora_up.weight, std=0.1)
        dit.lora_dict[role] = adapter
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
        attention_route="xformers",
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


@pytest.mark.parametrize("frames", [5, 93])
def test_capture_preserves_run(reference, generate, frames):
    from rl_engine.validation.models.longcat_video_avatar.evidence_schema import (
        AvatarTrace,
        TensorRecord,
    )

    pipe, _ = reference
    baseline, rng, _ = generate(frames, observe=False)
    cpu, cuda = torch.get_rng_state(), torch.cuda.get_rng_state()
    output, observed_rng, capture = generate(frames)
    assert torch.equal(cpu, torch.get_rng_state())
    assert torch.equal(cuda, torch.cuda.get_rng_state())
    assert torch.equal(rng, observed_rng)
    assert torch.equal(output.view(torch.uint8), baseline.view(torch.uint8))
    assert not pipe.dit._forward_hooks
    trace = capture.trace
    assert AvatarTrace.from_json(trace.to_json()) == trace
    assert [s.adapter for s in trace.steps] == ["dmd"] * 4 + ["opsd"] * 4
    assert capture.events[:3] == ["get_audio_embedding_whisper", "encode_prompt", "prepare_latents"]
    assert capture.events[3:] == ["set_lora_mix_step", "dit", "step"] * 8
    assert torch.equal(output, capture.tensors["7.next_latents"])
    assert torch.equal(
        capture.tensors["initial_rng_state"],
        torch.Generator(device="cuda").manual_seed(17).get_state(),
    )
    # Only the suffix is denoised. The scheduler receives the negated raw prediction.
    replay = capture.tensors["initial_latents"].clone()
    deltas = capture.tensors["sigmas"].diff()
    for i, step in enumerate(trace.steps):
        prediction = capture.tensors[f"{i}.prediction"]
        assert step.prediction == TensorRecord.capture(prediction, "BCTHW", role="prediction")
        replay[:, :, 1:] -= deltas[i] * prediction[:, :, 1:]
        assert torch.equal(replay, capture.tensors[f"{i}.next_latents"]), i
        assert step.next_latents == TensorRecord.capture(replay, "BCTHW", role="next_latents")

    def perturb(module, args, result):
        handle.remove()
        return result + 0.25

    with pipe.dit.register_forward_hook(perturb) as handle:
        changed, _, bad = generate(frames)
    assert not torch.equal(changed.view(torch.uint8), baseline.view(torch.uint8))
    assert bad.trace.steps[0].next_latents != trace.steps[0].next_latents


def test_disabled_adapters(reference, generate):
    dit = reference[0].dit
    dit.disable_all_loras()
    try:
        with pytest.raises(ValueError, match="active LoRAs"):
            generate()
    finally:
        dit.enable_lora_mix("dmd", "opsd", mix_alpha=1.0, mix_steps=4)


def test_changed_first_frame(reference, generate):
    pipe, _ = reference
    prepare = pipe.prepare_latents
    latents = None

    def remember(**kwargs):
        nonlocal latents
        latents = prepare(**kwargs)
        return latents

    def overwrite(module, args):
        if pipe.scheduler.step_index == 4:
            latents[:, :, :1].add_(1)

    with (
        patch.object(pipe, "prepare_latents", remember),
        pipe.dit.register_forward_pre_hook(overwrite),
    ):
        with pytest.raises(ValueError, match="first frame at step 4"):
            generate()


def test_shifted_audio_windows(generate):
    with pytest.raises(ValueError, match="audio does not match"):
        generate(start_frame=1)


def test_hooks_removed_after_exception(reference):
    from rl_engine.validation.models.longcat_video_avatar.reference_capture import capture_reference

    pipe, profile = reference
    hooks = tuple(pipe.dit._forward_hooks)
    with pytest.raises(RuntimeError, match="stop"):
        with capture_reference(pipe, profile):
            raise RuntimeError("stop")
    assert tuple(pipe.dit._forward_hooks) == hooks
    assert "set_lora_mix_step" not in vars(pipe.dit)
    assert "step" not in vars(pipe.scheduler)
    assert (
        not {"get_audio_embedding_whisper", "encode_prompt", "prepare_latents"} & vars(pipe).keys()
    )
