# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""A tiny LTX-2.5 release that the pinned one-stage pipeline runs on the CPU (RFC #1208 row 06).

``write_release`` writes checkpoint files with the header configs that row 01 pinned. Sizes are
smaller, and Gemma has a small vocabulary and no vision or audio part. The weights are random, so
the outputs have no meaning. As in the release, they are BF16 and the ``scale_shift`` tables FP32.
``build_pipeline`` returns the pinned ``TI2VidOneStagePipeline`` on those files. Three things
differ from a real run:

- the video encoder, both decoders and the vocoder are stubs. The video stub draws from its
  generator, as the diffusion decoder does, so the decoded bytes depend on the generator's state;
- the text encoder builds no image processor;
- ``CALL`` turns the tiling off, because the automatic tiling needs a GPU.

The functions need the pinned ``ltx-core`` and ``ltx-pipelines`` packages on the path.
"""

from __future__ import annotations

import json
import pathlib

import torch

from rl_engine.models.ltx.checkpoint_identity import COMPONENTS

ROLES = ("transformer", "text_encoder", "video_vae", "audio_vae", "duration_head")
NUM_BLOCKS = 3
WORDS = ("<pad>", "<eos>", "<bos>", "<unk>", "a", "fox", "runs", "red", "blurry", "low", "quality")
CALL = dict(
    prompt="a red fox runs",
    negative_prompt="blurry low quality",
    seed=17,
    height=64,
    width=96,
    num_frames=9,
    frame_rate=24.0,
    num_inference_steps=4,
    images=[],
    tiling_config=None,
)

_HEADS, _VIDEO_HEAD, _AUDIO_HEAD = 2, 32, 16
_TRANSFORMER = dict(
    num_layers=NUM_BLOCKS,
    num_attention_heads=_HEADS,
    attention_head_dim=_VIDEO_HEAD,
    cross_attention_dim=_HEADS * _VIDEO_HEAD,
    audio_num_attention_heads=_HEADS,
    audio_attention_head_dim=_AUDIO_HEAD,
    audio_cross_attention_dim=_HEADS * _AUDIO_HEAD,
    connector_num_layers=1,
    connector_num_attention_heads=_HEADS,
    connector_attention_head_dim=_VIDEO_HEAD,
    audio_connector_num_attention_heads=_HEADS,
    audio_connector_attention_head_dim=_AUDIO_HEAD,
)
# One head size in both kinds of layers: Transformers 5.27 fails to build the model otherwise.
_GEMMA = dict(
    vocab_size=len(WORDS),
    vocab_size_per_layer_input=len(WORDS),
    hidden_size=16,
    intermediate_size=32,
    num_hidden_layers=2,
    num_attention_heads=2,
    num_key_value_heads=1,
    num_global_key_value_heads=1,
    head_dim=8,
    global_head_dim=8,
    layer_types=["sliding_attention", "full_attention"],
)
_TABLES = getattr(torch, COMPONENTS["transformer"]["implied_config"]["scale_shift_table_dtype"])
_PREFIX = "model.diffusion_model."
_CONNECTORS = ("video_connector.", "audio_connector.")


def _header(metadata):
    return {k: v if isinstance(v, str) else json.dumps(v) for k, v in metadata.items()}


def _random_weights(module, seed, rename):
    """Return a checkpoint for ``module``. ``rename`` maps its keys, or drops one with ``None``."""
    generator, weights = torch.Generator().manual_seed(seed), {}
    for name, tensor in module.state_dict().items():
        if (key := rename(name)) is not None:
            weight = 0.05 * torch.randn(tensor.shape, generator=generator)
            weights[key] = weight.to(_TABLES if "scale_shift_table" in key else torch.bfloat16)
    return weights


def _tokenizer_assets():
    from tokenizers import Tokenizer, models, pre_tokenizers

    vocabulary = {word: i for i, word in enumerate(WORDS)}
    tokenizer = Tokenizer(models.WordLevel(vocabulary, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    special = {f"{name}_token": f"<{name}>" for name in ("pad", "eos", "bos", "unk")}
    files = {
        "tokenizer_json": tokenizer.to_str(),
        "hf_asset__tokenizer_config.json": json.dumps(special),
        "hf_asset__processor_config.json": "{}",
    }
    return {
        name: torch.tensor(list(text.encode()), dtype=torch.uint8) for name, text in files.items()
    }


def write_release(directory):
    """Write the five component files and return their paths by role."""
    from ltx_core.duration_head import DurationHeadConfigurator
    from ltx_core.model.transformer.model_configurator import LTXModelConfigurator
    from ltx_core.text_encoders.gemma import (
        EmbeddingsProcessorConfigurator,
        GemmaTextEncoderConfigurator,
    )
    from safetensors.torch import save_file

    paths = {role: str(pathlib.Path(directory, f"{role}.safetensors")) for role in ROLES}
    pinned = {role: component["metadata"] for role, component in COMPONENTS.items()}
    config = pinned["transformer"]["config"]
    config = {**config, "transformer": {**config["transformer"], **_TRANSFORMER}}
    metadata = {**pinned["transformer"], "config": config}
    gemma = {**pinned["text_encoder"]["gemma_config"], "vision_config": None, "audio_config": None}
    gemma["text_config"] = {**gemma["text_config"], **_GEMMA}
    gemma_header = {"gemma_config": json.dumps(gemma)}

    # The configurators read the Gemma config and the tokenizer from the file itself.
    assets = _tokenizer_assets()
    save_file(assets, paths["text_encoder"], metadata=gemma_header)
    at_gemma = (GemmaTextEncoderConfigurator, EmbeddingsProcessorConfigurator)
    text_encoder, processor = (x.with_gemma_model_path(paths["text_encoder"]) for x in at_gemma)
    with torch.device("meta"):
        text_encoder, processor = text_encoder.from_metadata({}), processor.from_metadata(metadata)
        transformer = LTXModelConfigurator.from_metadata(metadata)
        duration_head = DurationHeadConfigurator.from_metadata(metadata)

    def gemma_key(name):  # the head shares the weight of the embedding
        tied = name == "model.lm_head.weight"
        return (
            None if tied else name.replace("model.model.language_model.", "model.language_model.")
        )

    def processor_key(name):
        if name.startswith(_CONNECTORS):
            return _PREFIX + name.replace("_connector.", "_embeddings_connector.", 1)
        return name.replace("feature_extractor.", "text_embedding_projection.", 1)

    embeddings = _random_weights(processor, 2, processor_key)
    connectors = {k: v for k, v in embeddings.items() if k.startswith(_PREFIX)}
    projections = {k: v for k, v in embeddings.items() if k not in connectors}
    text_weights = {**_random_weights(text_encoder, 1, gemma_key), **projections}
    weights = {**_random_weights(transformer, 3, lambda name: _PREFIX + name), **connectors}
    head_weights = _random_weights(duration_head, 4, lambda name: f"duration_head.{name}")
    save_file({**assets, **text_weights}, paths["text_encoder"], metadata=gemma_header)
    save_file(weights, paths["transformer"], metadata=_header(metadata))
    save_file(head_weights, paths["duration_head"], metadata=_header(metadata))
    for role in ("video_vae", "audio_vae"):
        save_file({"unused": torch.zeros(1)}, paths[role], metadata=_header(pinned[role]))
    return paths


def write_lora(path, transformer_path):
    """Write a random LoRA on the video self-attention of the tiny transformer."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    generator, weights = torch.Generator().manual_seed(5), {}
    with safe_open(transformer_path, "pt") as file:
        for name in file.keys():
            if name.endswith(".attn1.to_q.weight"):
                rows, columns = file.get_slice(name).get_shape()
                stem = name.replace(_PREFIX, "diffusion_model.").removesuffix(".weight")
                weights[f"{stem}.lora_A.weight"] = torch.randn(4, columns, generator=generator)
                weights[f"{stem}.lora_B.weight"] = torch.randn(rows, 4, generator=generator)
    save_file(weights, path)


class _Stub(torch.nn.Module):
    """Stands in for the video encoder, a decoder or the vocoder."""

    output_sampling_rate = 16000

    def __init__(self, generator_states):
        super().__init__()
        self._generator_states = generator_states

    def dispose(self):
        pass

    def forward(self, x):
        return x.float()

    def decode_video(self, latent, tiling_config, generator):
        self._generator_states.append(generator.get_state())
        yield latent.float() + torch.randn(latent.shape, generator=generator)


class _StubBuilder:
    module_ops = ()

    def __init__(self, name, pipeline):
        self._name, self._pipeline = name, pipeline

    def with_module_ops(self, operations):
        return self

    def build(self, **kwargs):
        self._pipeline.built.append(self._name)
        return _Stub(self._pipeline.decoder_generator_states)


def build_pipeline(paths, duration_head=False):
    """Return the pinned pipeline. It gets two lists that tests may read and clear.

    ``built`` names each stub that was built. ``decoder_generator_states`` holds the state of the
    pipeline's generator at each start of the video decoder.
    """
    from ltx_pipelines.ti2vid_one_stage import TI2VidOneStagePipeline
    from ltx_pipelines.utils.model_paths import ModelPaths

    files = {f"{role}_path": path for role, path in paths.items()}
    if not duration_head:
        del files["duration_head_path"]
    model_paths = ModelPaths.from_split(**files)
    pipeline = TI2VidOneStagePipeline(model_paths, [], device=torch.device("cpu"))
    pipeline.built, pipeline.decoder_generator_states = [], []

    encoder = pipeline.prompt_encoder
    builder = encoder._text_encoder_builder
    # The last one builds the image processor.
    encoder._text_encoder_builder = builder.with_module_ops(builder.module_ops[:-1])
    pipeline.image_conditioner._encoder_builder = _StubBuilder("video encoder", pipeline)
    pipeline.video_decoder._decoder_builder = _StubBuilder("video decoder", pipeline)
    pipeline.audio_decoder._decoder_builder = _StubBuilder("audio decoder", pipeline)
    pipeline.audio_decoder._vocoder_builder = _StubBuilder("vocoder", pipeline)
    return pipeline
