# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""LongCat-Video-Avatar 1.6 isolated speech to five Whisper groups at 25 fps."""

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .base_weight_loader import load_base_weights


def _group_hidden_states(states: tuple[torch.Tensor, ...]) -> torch.Tensor:
    """Average states 0..31 in groups of eight, keeping the final state separate."""
    layers = torch.stack(states[:32], dim=2)
    groups = layers.unflatten(2, (4, 8)).mean(dim=3)
    return torch.cat((groups, states[32].unsqueeze(2)), dim=2)[0]


class SpeechPreprocessor(nn.Module):
    """Frozen FP32 Whisper encoder for one already isolated 16 kHz waveform."""

    def __init__(self, avatar_root: Path):
        super().__init__()
        from transformers import WhisperConfig, WhisperFeatureExtractor
        from transformers.models.whisper.modeling_whisper import WhisperEncoder

        weights = load_base_weights(avatar_root, "whisper")
        folder = avatar_root / "whisper-large-v3"
        self.extractor = WhisperFeatureExtractor.from_json_file(folder / "preprocessor_config.json")
        config = WhisperConfig.from_json_file(folder / "config.json")
        with torch.device("meta"):
            self.encoder = WhisperEncoder(config)
        state = {k.removeprefix("whisper.encoder."): v for k, v in weights.items()}
        self.encoder.load_state_dict(state, assign=True)
        self.encoder.float().eval().requires_grad_(False)

    @torch.no_grad()
    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """Return [video frames, 5, 1280] without loudness normalization."""
        frames = int(len(waveform) / 16000 * 25)
        if waveform.ndim != 1 or not frames:
            raise ValueError("expected mono 16 kHz audio covering at least one video frame")
        chunks = []
        device = self.encoder.device
        with torch.autocast(device.type, enabled=False):
            for samples in waveform.split(self.extractor.n_samples):
                mel = self.extractor(
                    samples.cpu().numpy(), sampling_rate=16000, return_tensors="pt"
                )
                states = self.encoder(
                    mel.input_features.to(device, torch.float32), output_hidden_states=True
                ).hidden_states
                chunks.append(_group_hidden_states(states))

        # Drop Whisper padding before resampling, keeping both endpoints of the full clip.
        features = torch.cat(chunks)[: 2 * frames].permute(1, 2, 0)
        return F.interpolate(features, frames, mode="linear", align_corners=True).permute(2, 0, 1)
