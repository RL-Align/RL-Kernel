# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Native Qwen3-TTS for one talker layer and for the logits, RFC #1478 row 04, part b.

``record`` turns the rollouts of ``qwen3tts_native_runs.py`` into inputs. ``run`` computes them in
BF16 and in FP32 and writes the limits. ``time`` times the layer.
"""

import argparse
import hashlib
import json
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any
from unittest.mock import patch

import qwen_tts.core.models.modeling_qwen3_tts as native
import torch
from safetensors.torch import load_file, save_file
from transformers import DynamicCache
from verl_omni.pipelines.qwen3_tts.talker_forward import (
    TalkerTokens,
    build_talker_batch,
    codec0_logits,
)

from rl_engine.models.qwen3tts.checkpoint_identity import (
    fixture,
    make_speaker_embedding,
    verify_snapshot,
)
from rl_engine.validation.common.native_limits import calibrate
from tools.validation.models.qwen3tts_native_runs import (
    DECODE_STEPS,
    FIXTURES,
    REQUESTS,
    ROUNDS,
    TRAIN_STEPS,
    Sample,
    environment,
    make_loss,
    make_train_batch,
    score,
    start_trainer,
    summarize,
)

LAYER = 14
Tensors = dict[str, torch.Tensor]


def load_samples(folder: Path, name: str) -> list[Sample]:
    """The first run of a fixture."""
    rollouts = load_file(folder / "rollouts.safetensors")
    texts = [case["text_ids"] for case in fixture(name)["cases"] for _ in case["seeds"]]
    samples = []
    for index, text_ids in enumerate(texts):
        fields = (rollouts[f"{name}.0.{index}.{field}"] for field in Sample._fields[1:])
        token_ids, log_probs, audio_codes = fields
        samples.append(Sample(text_ids, token_ids.tolist(), log_probs, audio_codes))
    return samples


@contextmanager
def record_layer(model: torch.nn.Module) -> Iterator[list[Tensors]]:
    """What the layer gets in each forward of the model, and the gradient at its output.

    Gradient checkpointing calls the layer again, with equal inputs.
    """
    recorded: list[Tensors] = []

    def on_start(module: torch.nn.Module, args: tuple) -> None:
        recorded.append({})

    def on_input(module: torch.nn.Module, args: tuple, kwargs: dict[str, Any]) -> None:
        cos, sin = kwargs["position_embeddings"]
        recorded[-1] |= {"hidden": args[0].detach(), "cos": cos, "sin": sin}

    def on_output(module: torch.nn.Module, args: tuple) -> None:
        args[0].register_hook(partial(recorded[-1].__setitem__, "grad"))

    layers = [x for x in model.modules() if isinstance(x, native.Qwen3TTSTalkerDecoderLayer)]
    with (
        model.register_forward_pre_hook(on_start),
        layers[LAYER].register_forward_pre_hook(on_input, with_kwargs=True),
        layers[LAYER + 1].register_forward_pre_hook(on_output),
    ):
        yield recorded


def record_inputs(root: Path, folder: Path) -> None:
    """The longest sample of each text, with the gradient of the recipe's loss."""
    with TemporaryDirectory() as scratch:
        trainer = start_trainer(root, Path(scratch))
    selected = []
    for name in FIXTURES:
        samples = load_samples(folder, name)
        batch = make_train_batch(samples, score(trainer, samples))
        with trainer.train_mode(), record_layer(trainer.module) as recorded:
            trainer.forward_backward_batch(batch, make_loss())
        for case in fixture(name)["cases"]:
            rows = [x for x in range(len(samples)) if samples[x].text_ids == case["text_ids"]]
            longest = max(rows, key=lambda x: len(samples[x].token_ids))
            fields = {
                "text_ids": torch.tensor(samples[longest].text_ids),
                "audio_codes": samples[longest].audio_codes,
            }
            selected.append(recorded[longest] | fields)
    for index, inputs in enumerate(selected):
        inputs = {key: value.cpu().contiguous() for key, value in inputs.items()}
        save_file(inputs, folder / f"{index}-inputs.safetensors")


def load_model(root: Path) -> Any:
    return native.Qwen3TTSForConditionalGeneration.from_pretrained(
        root, dtype=torch.bfloat16, attn_implementation="eager"
    ).cuda()


def make_mask(hidden: torch.Tensor) -> torch.Tensor:
    """The causal mask of the model for a sequence without padding."""
    length = hidden.shape[1]
    return hidden.new_full((length, length), torch.finfo(hidden.dtype).min).triu(1)[None, None]


@contextmanager
def record_boundaries(layer: torch.nn.Module) -> Iterator[Tensors]:
    """Output of every operator. What no module returns is the input of the next one."""
    seen: Tensors = {}
    rotate = native.apply_multimodal_rotary_pos_emb

    def on_forward(name: str, module: torch.nn.Module, args: tuple, output: torch.Tensor) -> None:
        seen[name] = output
        if name.endswith(("o_proj", "down_proj", "post_attention_layernorm")):
            seen[f"{name}.input"] = args[0]

    def on_rotation(*args: Any, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        seen["self_attn.query"], seen["self_attn.key"] = rotate(*args, **kwargs)
        return seen["self_attn.query"], seen["self_attn.key"]

    with (
        patch.object(native, "apply_multimodal_rotary_pos_emb", on_rotation),
        ExitStack() as hooks,
    ):
        for name, module in layer.named_modules():
            if not list(module.children()):
                hooks.enter_context(module.register_forward_hook(partial(on_forward, name)))
        yield seen


def differentiate(layer: torch.nn.Module, inputs: Tensors) -> Tensors:
    """The output, and the gradients of the input and of all weights."""
    dtype = next(layer.parameters()).dtype
    hidden, cos, sin, grad = (inputs[x].to("cuda", dtype) for x in ("hidden", "cos", "sin", "grad"))
    leaves = {"hidden": hidden.requires_grad_(), **dict(layer.named_parameters())}
    (output,) = layer(hidden, attention_mask=make_mask(hidden), position_embeddings=(cos, sin))
    grads = torch.autograd.grad(output, list(leaves.values()), grad)
    return {"output": output} | {f"grad.{name}": x for name, x in zip(leaves, grads)}


@torch.no_grad()
def compute_logits(model: Any, inputs: Tensors) -> torch.Tensor:
    """The logits from which the tokens were sampled."""
    codes = inputs["audio_codes"]
    codebook_size = model.talker.code_predictor.get_input_embeddings()[0].num_embeddings
    batch = build_talker_batch(
        [inputs["text_ids"]],
        [codes],
        TalkerTokens.from_config(model.config),
        sub_codebook_vocab=codebook_size,
        device="cuda",
    )
    # FP32 starts from the values that BF16 reads.
    speaker = make_speaker_embedding().to("cuda", torch.bfloat16)[None]
    start = batch.logit_start[0]
    return codec0_logits(model.talker, batch, speaker)[0, start : start + len(codes)]


def run_inputs(root: Path, folder: Path) -> None:
    """The same weight values in BF16 and in FP32."""
    model = load_model(root)
    layer = model.talker.model.layers[LAYER]
    paths = sorted(folder.glob("*-inputs.safetensors"))

    def run_precision(name: str) -> list[Tensors]:
        results = []
        for path in paths:
            inputs = load_file(path)
            with record_boundaries(layer) as found:
                found |= differentiate(layer, inputs)
            found["logits"] = compute_logits(model, inputs)
            found = {key: x.detach().cpu().contiguous() for key, x in found.items()}
            save_file(found, path.with_name(path.name.replace("inputs", name)))
            results.append(found)
        return results

    bf16 = run_precision("bfloat16")
    model.float()
    limits, invalid = calibrate(zip(bf16, run_precision("float32")))
    report = {**environment(), "layer": LAYER, "limits": limits, "invalid": invalid}
    (folder / "limits.json").write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")
    digests = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(folder.glob("*-*.safetensors"))
    }
    (folder / "digests.json").write_text(json.dumps(digests, indent=1) + "\n")


def measure_rounds(run: Callable[[], object], warmup: int, timed: int) -> dict[str, Any]:
    rounds = []
    for _ in range(ROUNDS):
        elapsed = []
        for _ in range(warmup + timed):
            torch.cuda.synchronize()
            start = perf_counter()
            run()
            torch.cuda.synchronize()
            elapsed.append(1000 * (perf_counter() - start))
        rounds.append(elapsed[warmup:])
    return summarize(rounds)


def time_layer(root: Path, folder: Path) -> None:
    """The longest input: forward and backward, and one decode step of eight requests."""
    layer = load_model(root).talker.model.layers[LAYER]
    recorded = [load_file(path) for path in folder.glob("*-inputs.safetensors")]
    inputs = max(recorded, key=lambda x: x["hidden"].shape[1])
    train = measure_rounds(partial(differentiate, layer, inputs), *TRAIN_STEPS)

    hidden = inputs["hidden"].cuda().expand(REQUESTS, -1, -1)
    tables = [inputs[name].cuda().expand(-1, REQUESTS, -1, -1) for name in ("cos", "sin")]
    mask, length = make_mask(hidden), hidden.shape[1]
    cache: Any = DynamicCache()

    def forward(rows: slice) -> None:
        position = tuple(x[:, :, rows] for x in tables)
        layer(
            hidden[:, rows],
            attention_mask=mask[:, :, rows],
            position_embeddings=position,
            past_key_values=cache,
        )

    def decode() -> None:
        forward(slice(length - 1, length))
        cache.crop(-1)

    with torch.no_grad():
        forward(slice(length - 1))
        decoded = measure_rounds(decode, *DECODE_STEPS)
    report = {
        "tokens": length,
        "train_step": train,
        "decode_step": decoded | {"requests": REQUESTS},
    }
    print(json.dumps(environment() | report, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = {"record": record_inputs, "run": run_inputs, "time": time_layer}
    parser.add_argument("command", choices=commands)
    parser.add_argument("root", type=Path, help="snapshot of the pinned checkpoint")
    parser.add_argument("folder", type=Path, help="directory of the recorded files")
    args = parser.parse_args()
    verify_snapshot(args.root)
    commands[args.command](args.root, args.folder)


if __name__ == "__main__":
    main()
