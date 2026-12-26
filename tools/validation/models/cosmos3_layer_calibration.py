# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Native Diffusers for one layer of Cosmos3-Edge and for the velocity, RFC #1476 row 04 (b).

``record`` turns the rollouts of ``cosmos3_native_runs.py`` into inputs. ``run`` computes them in
BF16 and in FP32 and writes the limits. ``time`` times the layer.
"""

import argparse
import hashlib
import json
from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any
from unittest.mock import patch

import diffusers.models.transformers.transformer_cosmos3 as native
import torch
from diffusers import Cosmos3OmniTransformer
from peft import LoraConfig
from safetensors.torch import load_file, save_file
from verl_omni.pipelines.cosmos3_flow_grpo.common import configure_cosmos3_scheduler
from verl_omni.pipelines.cosmos3_flow_grpo.diffusers_training_adapter import Cosmos3FlowGRPO
from verl_omni.pipelines.schedulers import FlowMatchSDEDiscreteScheduler

from rl_engine.models.cosmos3.checkpoint_identity import EDGE_T2I, verify_snapshot
from rl_engine.models.cosmos3.native_limits import calibrate, check_kernels, observe_kernels
from rl_engine.validation.operators.accelerator import describe

LAYER = 14
LORA_TARGETS = ["add_q_proj", "add_k_proj", "add_v_proj", "to_add_out"]
TABLES = ("cos_und", "sin_und", "cos_gen", "sin_gen")
INPUTS = ("und", "gen", *TABLES, "grad_und", "grad_gen")
ADAPTER = "adapter.safetensors"
WARMUP_STEPS, TIMED_STEPS = 5, 20


def load_trainer(root: Path, dtype: torch.dtype = torch.bfloat16) -> Cosmos3OmniTransformer:
    model = Cosmos3OmniTransformer.from_pretrained(root / "transformer", torch_dtype=dtype)
    return model.cuda().requires_grad_(False)


def make_factors(model: Cosmos3OmniTransformer) -> dict[str, torch.Tensor]:
    """The fixed LoRA adapter: rank 64, scale 1, FP32 factors that are both nonzero."""
    generator = torch.Generator().manual_seed(1)
    factors = {}
    for name, module in model.named_modules():
        if name.endswith(tuple(LORA_TARGETS)):
            down = torch.randn(64, module.in_features, generator=generator) / 64
            up = torch.randn(module.out_features, 64, generator=generator) * 1e-3
            factors |= {f"{name}.lora_A.weight": down, f"{name}.lora_B.weight": up}
    return factors


def add_adapter(model: Cosmos3OmniTransformer, factors: dict[str, torch.Tensor]) -> None:
    model.add_adapter(LoraConfig(r=64, lora_alpha=64, target_modules=LORA_TARGETS))
    for name, parameter in model.named_parameters():
        if ".lora_" in name:
            parameter.data = factors[name.replace(".default", "")].cuda()


def kernel_names(observed: dict[str, set[str]]) -> dict[str, str]:
    return {side: " + ".join(sorted(kernels)) for side, kernels in observed.items()}


def gpu_names() -> dict[str, str]:
    gpu = describe(torch.device("cuda"))
    return {"gpu": gpu.name, "architecture": gpu.arch_key}


def make_scheduler() -> tuple[FlowMatchSDEDiscreteScheduler, torch.Tensor]:
    scheduler = FlowMatchSDEDiscreteScheduler()
    steps, shift = EDGE_T2I["num_inference_steps"], EDGE_T2I["flow_shift"]
    return scheduler, configure_cosmos3_scheduler(scheduler, steps, shift, device="cuda")[1]


def trainer_velocity(
    model: Any, latent: torch.Tensor, timestep: torch.Tensor, prompt: int
) -> torch.Tensor:
    """The guided forward of the trainer in VeRL-Omni."""
    return Cosmos3FlowGRPO._predict_single_sample(
        model,
        model.config,
        sample_x_gen=latent,
        sample_reference=None,
        timestep=timestep,
        cond_ids=torch.tensor(EDGE_T2I["cases"][prompt]["token_ids"], device="cuda"),
        uncond_ids=torch.tensor(EDGE_T2I["negative_token_ids"], device="cuda"),
        is_i2v=False,
        fps=24.0,
        guidance_scale=EDGE_T2I["guidance_scale"],
        guidance_interval=tuple(EDGE_T2I["guidance_interval"]),
        model_dtype=model.proj_in.weight.dtype,
    )


def step_log_prob(
    velocity: torch.Tensor, latent: torch.Tensor, next_sample: torch.Tensor, timestep: torch.Tensor
) -> torch.Tensor:
    return make_scheduler()[0].sample_previous_step(
        sample=latent,
        model_output=velocity,
        timestep=timestep[None],
        prev_sample=next_sample,
        noise_level=EDGE_T2I["noise_level"],
        sde_type=EDGE_T2I["sde_type"],
    )[1]


@contextmanager
def record_boundaries(layer: torch.nn.Module) -> Iterator[dict[str, torch.Tensor]]:
    """Output of every operator of the layer. A sum or product is the input of the next module."""
    seen: dict[str, torch.Tensor] = {}

    def make_recorder(name: str) -> Callable:
        def hook(module: torch.nn.Module, args: tuple, output: torch.Tensor) -> None:
            seen[f"{name}.output"] = output
            if name.endswith(("_out", "down_proj")) or name.startswith("post_attention"):
                seen[f"{name}.input"] = args[0]

        return hook

    dispatch, rotated = native.dispatch_attention_fn, []

    def record_attention(query: torch.Tensor, key: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        rotated.extend((query, key))
        return dispatch(query, key, *args, **kwargs)

    with ExitStack() as hooks, patch.object(native, "dispatch_attention_fn", record_attention):
        for name, module in layer.named_modules():
            if hasattr(module, "weight"):
                hooks.enter_context(module.register_forward_hook(make_recorder(name)))
        yield seen
    seen |= rotated_tensors(*rotated)


def rotated_tensors(
    text_query: torch.Tensor, text_key: torch.Tensor, image_query: torch.Tensor, keys: torch.Tensor
) -> dict[str, torch.Tensor]:
    """The rotations of one layer. The image attends to keys of the text and of the image."""
    split = keys.tensor_split([text_key.shape[1]], dim=1)
    names = ("query_und", "key_und", "query_gen", "key_und_for_gen", "key_gen")
    return dict(zip(names, (text_query, text_key, image_query, *split)))


def differentiate(layer: torch.nn.Module, inputs: dict[str, torch.Tensor]) -> dict:
    """Outputs, and the gradients of the inputs and of all weights."""
    layer.requires_grad_(True)
    dtype = layer.input_layernorm.weight.dtype
    moved = {name: inputs[name].to("cuda", dtype) for name in INPUTS}
    leaves = {name: moved[name].requires_grad_() for name in ("und", "gen")}
    outputs = layer(*leaves.values(), tuple(moved[name] for name in TABLES))
    leaves |= layer.named_parameters()
    grads = torch.autograd.grad(outputs, leaves.values(), [moved["grad_und"], moved["grad_gen"]])
    found = {f"grad.{name}": grad for name, grad in zip(leaves, grads)}
    return found | dict(zip(("output_und", "output_gen"), outputs))


def record_input(model: Any, rollout: dict[str, torch.Tensor], prompt: int, step: int) -> dict:
    """What the layer gets for the prompt, and the gradient of the log-probability at its output."""
    latent, next_sample, timestep = (
        rollout[f"{name}.{prompt}.{step}"].cuda() for name in ("latent", "next", "timestep")
    )
    recorded: dict[str, torch.Tensor] = {}
    outputs = []

    def start(module: torch.nn.Module, args: tuple) -> tuple:
        *hidden, table = args
        recorded.update(zip(INPUTS, (*hidden, *table)))
        return *(value.detach().requires_grad_() for value in hidden), table

    def on_output(module: torch.nn.Module, args: tuple, output: tuple) -> None:
        outputs.extend(output)
        # The second guidance branch has the negative prompt.
        for hook in hooks:
            hook.remove()

    layer = model.layers[LAYER]
    hooks = layer.register_forward_pre_hook(start), layer.register_forward_hook(on_output)
    velocity = trainer_velocity(model, latent, timestep, prompt)
    log_prob = step_log_prob(velocity, latent, next_sample, timestep)
    recorded |= zip(("grad_und", "grad_gen"), torch.autograd.grad(log_prob.sum(), outputs))
    recorded |= {"latent": latent, "timestep": timestep, "prompt": torch.tensor(prompt)}
    return {name: value.detach().cpu().contiguous() for name, value in recorded.items()}


def record_inputs(root: Path, folder: Path) -> None:
    """Every other trained step of the rollouts, which covers all prompts."""
    model = load_trainer(root)
    rollout = load_file(folder / "rollouts.safetensors")
    names = sorted(name for name in rollout if name.startswith("latent."))[::2]
    for index, name in enumerate(names):
        prompt, step = map(int, name.split(".")[1:])
        save_file(
            record_input(model, rollout, prompt, step), folder / f"{index}-inputs.safetensors"
        )


def run_precision(root: Path, paths: list[Path], dtype: str) -> tuple[list[dict], dict[str, str]]:
    """The tensors of each input, and the attention kernels."""
    model = load_trainer(root, getattr(torch, dtype))
    results: dict[Path, dict[str, torch.Tensor]] = defaultdict(dict)

    def run_boundaries(path: Path) -> None:
        layer = model.layers[LAYER]
        with record_boundaries(layer) as tensors:
            tensors |= differentiate(layer, load_file(path))
        results[path] |= {name: value.detach().cpu() for name, value in tensors.items()}

    def run_velocity(path: Path, arm: str) -> None:
        inputs = load_file(path, device="cuda")
        with torch.no_grad():
            velocity = trainer_velocity(
                model, inputs["latent"], inputs["timestep"], int(inputs["prompt"])
            )
        results[path][f"velocity.{arm}"] = velocity.cpu()

    observed = [
        {
            "layer": observe_kernels(lambda: run_boundaries(path)),
            "velocity.base": observe_kernels(lambda: run_velocity(path, "base")),
        }
        for path in paths
    ]
    add_adapter(model, load_file(paths[0].with_name(ADAPTER)))
    for path, kernels in zip(paths, observed):
        kernels["velocity.lora"] = observe_kernels(lambda: run_velocity(path, "lora"))
    attention = kernel_names(observed[0])
    for kernels in observed:
        check_kernels(attention, kernels)
    return [results[path] for path in paths], attention


def run_inputs(root: Path, folder: Path) -> None:
    """Everything the limits need, in BF16 and in FP32."""
    paths = sorted(folder.glob("*-inputs.safetensors"))
    results, attention = {}, {}
    for dtype in ("bfloat16", "float32"):
        results[dtype], attention[dtype] = run_precision(root, paths, dtype)
        for path, tensors in zip(paths, results[dtype]):
            contiguous = {name: value.contiguous() for name, value in tensors.items()}
            save_file(contiguous, folder / path.name.replace("inputs", dtype))
    limits, invalid = calibrate(zip(results["bfloat16"], results["float32"]))
    report = {**gpu_names(), "attention": attention, "invalid": invalid}
    lines = [f'  "{name}": {json.dumps(value, allow_nan=False)}' for name, value in report.items()]
    entries = [f'    "{name}": {json.dumps(limit)}' for name, limit in sorted(limits.items())]
    lines.append('  "limits": {\n' + ",\n".join(entries) + "\n  }")
    (folder / "limits.json").write_text("{\n" + ",\n".join(lines) + "\n}\n")
    files = sorted(folder.glob("*.safetensors"))
    digests = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
    (folder / "digests.json").write_text(json.dumps(digests, indent=2) + "\n")


def measure_steps(run: Callable[[], object]) -> list[float]:
    """Milliseconds of the timed steps, after the warm-up steps."""
    elapsed = []
    for _ in range(WARMUP_STEPS + TIMED_STEPS):
        torch.cuda.synchronize()
        start = perf_counter()
        run()
        torch.cuda.synchronize()
        elapsed.append(1e3 * (perf_counter() - start))
    return elapsed[WARMUP_STEPS:]


def benchmark(root: Path, folder: Path) -> None:
    layer = load_trainer(root).layers[LAYER]
    inputs = load_file(folder / "0-inputs.safetensors", device="cuda")
    elapsed = [
        value for _ in range(3) for value in measure_steps(lambda: differentiate(layer, inputs))
    ]
    kernels = observe_kernels(lambda: differentiate(layer, inputs))
    gpu = " ".join([*gpu_names().values(), *kernels])
    print(f"{gpu}: forward and backward of layer {LAYER} take {median(elapsed):.2f} ms")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = {"record": record_inputs, "run": run_inputs, "time": benchmark}
    parser.add_argument("command", choices=commands)
    parser.add_argument("root", type=Path, help="snapshot of the pinned Edge release")
    parser.add_argument("folder", type=Path, help="directory of the recorded files")
    args = parser.parse_args()
    verify_snapshot(args.root)
    commands[args.command](args.root, args.folder)


if __name__ == "__main__":
    main()
