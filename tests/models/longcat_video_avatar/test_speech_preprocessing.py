# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import os
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.models.longcat_video_avatar.speech_preprocessing import (
    SpeechPreprocessor,
    _group_hidden_states,
)


def test_whisper_layer_order():
    states = tuple(torch.full((1, 2, 1), float(i)) for i in range(33))
    groups = _group_hidden_states(states)
    assert groups[:, :, 0].tolist() == [[3.5, 11.5, 19.5, 27.5, 32.0]] * 2


@pytest.fixture(scope="module")
def whisper(wav):
    root = os.getenv("LONGCAT_AVATAR_ROOT")
    if not root or not torch.cuda.is_available():
        pytest.skip("requires LONGCAT_AVATAR_ROOT and CUDA")
    from longcat_video.pipeline_longcat_video_avatar import LongCatVideoAvatarPipeline
    from transformers import AutoFeatureExtractor, WhisperModel

    native = SpeechPreprocessor(Path(root))
    folder = Path(root) / "whisper-large-v3"
    encoder = WhisperModel.from_pretrained(folder, torch_dtype=torch.float32).encoder.cuda().eval()
    pipe = SimpleNamespace(
        audio_encoder=SimpleNamespace(encoder=encoder, dtype=encoder.dtype),
        audio_feature_extractor=AutoFeatureExtractor.from_pretrained(folder),
    )
    assert native.encoder.dtype == encoder.dtype == torch.float32
    clips = {
        "fixed": wav,
        "short": wav[:640],
        "padded": torch.nn.functional.pad(wav, (0, 480000 - len(wav) + 1280)),
        "silent": torch.zeros(5 * 640),
    }
    # Run the two encoders in sequence so only one needs to reside on the GPU.
    reference = LongCatVideoAvatarPipeline.get_audio_embedding_whisper
    old = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        with (
            torch.backends.cudnn.flags(enabled=True, allow_tf32=False),
            torch.autocast("cuda", enabled=False),
        ):
            expected = {
                name: reference(pipe, clip.numpy(), fps=25, device="cuda", use_loudness_norm=False)
                for name, clip in clips.items()
            }
            del pipe, encoder
            yield native.cuda(), clips, expected
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old


@pytest.fixture(scope="module")
def wav(tmp_path_factory):
    # Fixed mono PCM16 clip with changing frequency and a partial final frame.
    import numpy as np

    path = tmp_path_factory.mktemp("speech") / "speech.wav"
    t = np.arange(93 * 640 + 129) / 16000
    pcm = (12000 * np.sin(2 * np.pi * (160 + 100 * t) * t)).astype("<i2")
    with wave.open(str(path), "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", ""))
        audio.writeframes(pcm.tobytes())
    with wave.open(str(path), "rb") as audio:
        data = audio.readframes(audio.getnframes())
    return torch.frombuffer(bytearray(data), dtype=torch.int16).float() / 32768


@pytest.mark.parametrize("case", ["fixed", "short", "padded", "silent"])
def test_whisper_matches_pipeline(whisper, case):
    native, clips, outputs = whisper
    wav, expected = clips[case], outputs[case]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        actual = native(wav)
    assert actual.shape == (len(wav) // 640, 5, 1280)
    assert actual.dtype == expected.dtype == torch.float32
    scale = expected.square().mean().sqrt()
    tol = resolve_tolerance(
        load_contract(), judgment="forward_accuracy", op_class="reduction", dtype=actual.dtype
    )
    torch.testing.assert_close(actual / scale, expected / scale, atol=tol.atol, rtol=tol.rtol)
