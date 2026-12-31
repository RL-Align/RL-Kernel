# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Unmodified vLLM-Omni and VeRL-Omni on both P0 fixtures, RFC #1478 row 04 (a).

Run it on one free GPU: ``python -m tools.validation.models.qwen3tts_native_runs ROOT FOLDER``.
"""

import argparse
import asyncio
import json
import os
import platform
import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from functools import partial
from importlib.metadata import version
from itertools import combinations, count
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any, NamedTuple

import torch
import verl_omni.pipelines.qwen3_tts.talker_training_adapter  # noqa: F401
import verl_omni.workers.engine.fsdp.omni_impl  # noqa: F401
import yaml
from safetensors.torch import save_file
from tensordict import TensorDict
from verl.trainer.config import CheckpointConfig
from verl.utils import tensordict_utils
from verl.utils.dataset.dataset_utils import DatasetPadMode
from verl.workers.config import FSDPActorConfig, FSDPEngineConfig, FSDPOptimizerConfig
from verl.workers.engine import EngineRegistry
from verl.workers.utils.losses import ppo_loss
from verl_omni.pipelines.qwen3_tts.omni_rollout_adapter import Qwen3TTSRolloutAdapter
from verl_omni.pipelines.qwen3_tts.rollout_utils import QWEN3_TTS_REPLAY_KEY, align_audio_codes
from verl_omni.workers.config.omni.model import OmniModelConfig
from vllm import SamplingParams
from vllm_omni.entrypoints import AsyncOmni

from rl_engine.models.qwen3tts.checkpoint_identity import (
    RELEASE,
    fixture,
    make_speaker_embedding,
    verify_snapshot,
)
from rl_engine.validation.common.batch_invariance import bits_equal
from rl_engine.validation.operators.accelerator import describe

PACKAGES = ("torch", "vllm", "vllm-omni", "verl", "verl-omni", "transformers", "triton")
FIXTURES = ("tts-recipe", "tts-short")
END_TOKEN = RELEASE["architecture"]["talker"]["codec_eos_token_id"]
REQUESTS, REPEATS, ROUNDS = 8, 3, 3
DECODE_STEPS = 20, 200
TRAIN_STEPS = 5, 20
RECIPE_SEED = 42
FRAMES = {"frames_0_1": slice(0, 2), "later_frames": slice(2, None)}


class Sample(NamedTuple):
    text_ids: list[int]
    tokens: list[int]
    log_probs: torch.Tensor
    codes: torch.Tensor


class EngineProbe:
    """Methods that vLLM adds to its worker. The engine computes everything itself."""

    model_runner: Any

    def start_probe(self) -> None:
        self.calls: list[tuple[str, torch.Tensor, torch.Tensor]] = []
        self.hooks = []

        def record(name: str, module: Any, args: tuple, kwargs: dict, output: Any) -> None:
            tensors = [x for x in (*args, *kwargs.values()) if isinstance(x, torch.Tensor)]
            result = output[0] if isinstance(output, tuple) else output
            self.calls.append((name, tensors[0].cpu(), result.cpu()))

        for name, module in self.model_runner.model.model.named_modules():
            if is_operator(name):
                hook = partial(record, name)
                self.hooks.append(module.register_forward_hook(hook, with_kwargs=True))

    def stop_probe(self, path: str) -> None:
        for hook in self.hooks:
            hook.remove()
        torch.save(self.calls, path)

    def start_replay(self, codes: list[list[int]]) -> None:
        """Recorded codes replace what the engine samples, and each talker call is timed."""
        runner = self.model_runner
        recorded = torch.tensor(codes, device="cuda")
        first_codes = [*(row[0] for row in codes), END_TOKEN]
        self.starts: list[tuple[int, float]] = []
        self.prompt_ms: list[float] = []
        sampled: dict[str, int] = defaultdict(int)
        rows: list[str] = []
        forward, sample = runner._talker_mtp_forward, runner.sampler.sample

        def forward_rows(request_ids: list[str], *args: Any, **kwargs: Any) -> Any:
            rows[:] = request_ids
            return forward(request_ids, *args, **kwargs)

        def replace_codes(module: Any, args: tuple, output: torch.Tensor) -> torch.Tensor:
            output = output.clone()
            for index, request_id in enumerate(rows):
                request = runner.requests[request_id]
                frame = request.num_computed_tokens - len(request.prompt_token_ids)
                # The engine runs one more step after the end token.
                if frame < len(recorded):
                    output[index] = recorded[frame]
            return output

        def sample_recorded(*args: Any, **kwargs: Any) -> Any:
            tokens, log_probs = sample(*args, **kwargs)
            for index, request_id in enumerate(filter(None, runner.input_batch.req_ids)):
                tokens[index] = first_codes[min(sampled[request_id], len(codes))]
                sampled[request_id] += 1
            return tokens, log_probs

        def start_timer(module: Any, args: tuple, kwargs: dict) -> None:
            tokens = kwargs["positions"].shape[-1]
            if tokens > REQUESTS:
                torch.cuda.synchronize()
            self.starts.append((tokens, perf_counter()))

        def stop_timer(module: Any, args: tuple, output: Any) -> None:
            tokens, start = self.starts[-1]
            if tokens > REQUESTS:
                torch.cuda.synchronize()
                self.prompt_ms.append(1000 * (perf_counter() - start))

        runner._talker_mtp_forward = forward_rows
        runner.sampler.sample = sample_recorded
        runner.model.code_predictor.register_forward_hook(replace_codes)
        runner.model.register_forward_pre_hook(start_timer, with_kwargs=True)
        runner.model.register_forward_hook(stop_timer)
        torch.cuda.reset_peak_memory_stats()

    def read_replay(self) -> tuple[list[float], list[float], float]:
        """Milliseconds between decode steps of all requests, and of each prompt pass."""
        pairs = zip(self.starts, self.starts[1:])
        steps = [1000 * (end - start) for (n, start), (m, end) in pairs if n == m == REQUESTS]
        result = steps, self.prompt_ms, torch.cuda.max_memory_allocated() / 2**30
        self.starts, self.prompt_ms = [], []
        return result


def is_operator(name: str) -> bool:
    """Whether this path below the talker is an operator of a decoder layer or the final norm."""
    parent = name.endswith(("rotary_emb", "self_attn", "mlp"))
    return name == "norm" or name.startswith("layers.") and name.count(".") > 1 and not parent


def start_engine(root: Path, folder: Path) -> AsyncOmni:
    """The rollout engine with the settings of the public script, both stages on one GPU."""
    Qwen3TTSRolloutAdapter.ensure_pipeline_registered("full")
    limits = ((872, 1024), (65536, 65536))
    stages = [
        {
            "stage_id": index,
            "devices": "0",
            "tensor_parallel_size": 1,
            "engine_extras": {"max_model_len": length, "max_num_batched_tokens": tokens},
        }
        for index, (length, tokens) in enumerate(limits)
    ]
    pipeline = Qwen3TTSRolloutAdapter.get_pipeline_id("full")
    deploy = folder / "deploy.yaml"
    deploy.write_text(yaml.dump({"pipeline": pipeline, "async_chunk": False, "stages": stages}))
    return AsyncOmni(
        model=str(root),
        deploy_config=str(deploy),
        dtype="bfloat16",
        gpu_memory_utilization=0.2,
        max_num_seqs=REQUESTS,
        enforce_eager=True,
        enable_prefix_caching=False,
        logprobs_mode="processed_logprobs",
        seed=RECIPE_SEED,
        attention_config={"backend": "TRITON_ATTN"},
        worker_extension_cls="tools.validation.models.qwen3tts_native_runs.EngineProbe",
    )


async def generate_samples(
    engine: AsyncOmni, name: str, jobs: Iterable[tuple[Mapping[str, Any], int]], ids: count
) -> list[Sample]:
    """One sample for each case and seed, with at most eight requests in flight."""
    settings = fixture(name)
    speaker = make_speaker_embedding().tolist()
    gate = asyncio.Semaphore(REQUESTS)

    async def generate(case: Mapping[str, Any], seed: int) -> Sample:
        information = {
            "task_type": ["Base"],
            "text": [case["text"]],
            "language": ["Auto"],
            "non_streaming_mode": [True],
            "x_vector_only_mode": [True],
            "voice_clone_prompt": [{"ref_spk_embedding": speaker}],
            "max_new_tokens": [settings["max_response_tokens"]],
        }
        # Seven rows of the prompt come before the text: the speaker, the language and the tags.
        prompt = {
            "prompt_token_ids": [1] * (len(case["text_ids"]) + 7),
            "additional_information": information,
        }
        talker = SamplingParams(
            temperature=settings["temperature"],
            top_p=settings["top_p"],
            top_k=settings["top_k"],
            max_tokens=settings["max_response_tokens"],
            min_tokens=settings["min_tokens"],
            logprobs=0,
            stop_token_ids=[END_TOKEN],
            detokenize=False,
            seed=seed,
            extra_args={"tts_local_seed": seed},
        )
        decoder = SamplingParams(temperature=0.0, max_tokens=65536)
        async with gate:
            async for output in engine.generate(
                prompt=prompt,
                sampling_params_list=[talker, decoder],
                request_id=str(next(ids)),
                output_modalities=["latent", "audio"],
            ):
                if output.stage_id == 0:
                    result = output
        completion = result.outputs[0]
        log_probs = [next(iter(x.values())).logprob for x in completion.logprobs]
        codes = result.multimodal_output["codes"]["audio"].cpu()
        return Sample(case["text_ids"], list(completion.token_ids), torch.tensor(log_probs), codes)

    return await asyncio.gather(*(generate(*job) for job in jobs))


async def run_engine(
    root: Path, folder: Path
) -> tuple[dict[str, list[list[Sample]]], Sample, dict]:
    """All rollouts of each fixture, the probed sample and the decode times."""
    engine, ids = start_engine(root, folder), count()

    async def call(method: str, *args: Any) -> Any:
        result = await engine.collective_rpc(method=method, args=args, stage_ids=[0])
        while isinstance(result, list) and len(result) == 1:
            result = result[0]
        return result

    rollouts: dict[str, list[list[Sample]]] = {name: [] for name in FIXTURES}
    for _ in range(REPEATS):
        for name in FIXTURES:
            jobs = [(case, seed) for case in fixture(name)["cases"] for seed in case["seeds"]]
            rollouts[name].append(await generate_samples(engine, name, jobs, ids))
    recipe = partial(generate_samples, engine, "tts-recipe", ids=ids)
    case = fixture("tts-recipe")["cases"][1]
    await call("start_probe")
    probed = (await recipe([(case, case["seeds"][0])]))[0]
    await call("stop_probe", str(folder / "calls.pt"))

    longest = max(rollouts["tts-recipe"][0], key=lambda sample: len(sample.tokens))
    case = next(x for x in fixture("tts-recipe")["cases"] if x["text_ids"] == longest.text_ids)
    codes = align_audio_codes(longest.codes, longest.tokens)[: len(longest.tokens) - 1]
    await call("start_replay", codes.tolist())
    warmup, timed = DECODE_STEPS
    rounds, prompts, peak = [], [], 0.0
    for _ in range(ROUNDS):
        steps: list[float] = []
        while len(steps) < warmup + timed:
            replayed = await recipe([(case, seed) for seed in case["seeds"]])
            if any(sample.tokens != longest.tokens for sample in replayed):
                raise RuntimeError("the engine did not decode the recorded codes")
            step_ms, prompt_ms, peak = await call("read_replay")
            steps += step_ms
            prompts += prompt_ms
        rounds.append(steps[warmup : warmup + timed])
    engine.shutdown()
    timing = {
        "decode_step": summarize(rounds) | {"frames": len(codes), "requests": REQUESTS},
        "prompt_pass": {"min_ms": min(prompts), "max_ms": max(prompts), "calls": len(prompts)},
        "decode_peak_gib": peak,
    }
    return rollouts, probed, timing


def summarize(rounds: list[list[float]]) -> dict[str, Any]:
    everything = sorted(x for times in rounds for x in times)
    return {
        "median_ms": median(everything),
        "p90_ms": everything[len(everything) * 9 // 10],
        "round_medians_ms": [median(times) for times in rounds],
    }


def start_trainer(root: Path, folder: Path) -> Any:
    """The training engine with the settings of the public script on one GPU."""
    speaker = folder / "speaker.json"
    speaker.write_text(json.dumps(make_speaker_embedding().tolist()))
    torch.distributed.init_process_group(
        "nccl", init_method=f"file://{folder.resolve()}/rendezvous", rank=0, world_size=1
    )
    engine = EngineRegistry.new(
        model_type="omni_model",
        backend="fsdp",
        model_config=OmniModelConfig(
            path=str(root),
            model_stage="talker",
            hf_config_name="talker_config",
            use_remove_padding=False,
            enable_gradient_checkpointing=True,
            override_config={
                "attn_implementation": "eager",
                "tts_language": "Auto",
                "tts_spk_embed_path": str(speaker),
            },
        ),
        engine_config=FSDPEngineConfig(
            strategy="fsdp",
            fsdp_size=1,
            seed=RECIPE_SEED,
            model_dtype="float32",
            dtype="bfloat16",
            mixed_precision={"param_dtype": "bf16", "reduce_dtype": "fp32", "buffer_dtype": "fp32"},
            param_offload=False,
            optimizer_offload=False,
            use_orig_params=True,
            use_torch_compile=False,
            wrap_policy={"min_num_params": 0},
        ),
        optimizer_config=FSDPOptimizerConfig(
            lr=1e-6,
            lr_warmup_steps=10,
            lr_scheduler_type="constant",
            weight_decay=0.0,
            clip_grad=1.0,
            total_training_steps=500,
        ),
        checkpoint_config=CheckpointConfig(),
    )
    engine.initialize()
    return engine


def make_batch(samples: list[Sample]) -> TensorDict:
    """The trainer's batch for these rollouts. The advantages are 1 and -1 in turn."""

    def nest(tensors: Iterable[torch.Tensor]) -> torch.Tensor:
        return torch.nested.as_nested_tensor(list(tensors), layout=torch.jagged)

    codes = [align_audio_codes(sample.codes, sample.tokens) for sample in samples]
    responses = [x[:, 0] for x in codes]
    log_probs = nest(sample.log_probs[: len(x)] for sample, x in zip(samples, codes))
    ones = nest(torch.ones(len(x)) for x in codes)
    signs = [1.0 - 2.0 * (index % 2) for index in range(len(samples))]
    batch = TensorDict(
        {
            "prompts": nest(torch.zeros(1, dtype=torch.long) for _ in samples),
            "responses": nest(responses),
            "input_ids": nest(torch.nn.functional.pad(x, (1, 0)) for x in responses),
            "position_ids": nest(torch.arange(len(x) + 1) for x in codes),
            "loss_mask": ones,
            "response_mask": ones,
            "old_log_probs": log_probs,
            "ref_log_prob": log_probs,
            "advantages": nest(torch.full((len(x),), sign) for x, sign in zip(codes, signs)),
        },
        batch_size=len(samples),
    )
    tensordict_utils.assign_non_tensor(
        batch,
        temperature=1.0,
        use_remove_padding=False,
        pad_mode=DatasetPadMode.NO_PADDING,
        use_dynamic_bsz=False,
        micro_batch_size_per_gpu=1,
        global_batch_size=len(samples),
        calculate_entropy=False,
        use_fused_kernels=False,
    )
    extra = [
        {QWEN3_TTS_REPLAY_KEY: {"text_ids": sample.text_ids, "audio_codes": x}}
        for sample, x in zip(samples, codes)
    ]
    batch["extra_fields"] = tensordict_utils.NonTensorStack(
        *(tensordict_utils.NonTensorData(x) for x in extra)
    )
    return batch


def score(trainer: Any, samples: list[Sample]) -> list[torch.Tensor]:
    """The log-probabilities of the trainer for the tokens of these rollouts."""
    with trainer.eval_mode():
        output = trainer.forward_backward_batch(make_batch(samples), None, forward_only=True)
    return [x[:-1].float().cpu() for x in output["model_output"]["log_probs"].unbind()]


def gaps(rollout: Iterable[torch.Tensor], scores: Iterable[torch.Tensor]) -> dict[str, dict]:
    """Differences of the log-probabilities, with frames 0 and 1 apart."""
    pairs = list(zip(rollout, scores, strict=True))
    result = {}
    for name, frames in FRAMES.items():
        gap = torch.cat([(x[: len(y)][frames] - y[frames]).abs() for x, y in pairs])
        result[name] = {
            "tokens": len(gap),
            "different": int(gap.count_nonzero()),
            "max": gap.max().item(),
            "mean": gap.mean().item(),
        }
    return result


def compare_runs(runs: list[list[Sample]]) -> list[dict[str, int]]:
    """Two engine runs with equal seeds each. Tokens count until the first other one."""
    result = []
    for first, second in combinations(runs, 2):
        entry = {"samples": len(first), "equal_samples": 0, "common_tokens": 0, "different": 0}
        for a, b in zip(first, second):
            pairs = enumerate(zip(a.tokens, b.tokens))
            length = next((i for i, (x, y) in pairs if x != y), min(len(a.tokens), len(b.tokens)))
            entry["equal_samples"] += a.tokens == b.tokens
            entry["common_tokens"] += length
            changed = a.log_probs[:length] != b.log_probs[:length]
            entry["different"] += int(changed.sum())
        result.append(entry)
    return result


def relative_l2(actual: torch.Tensor, reference: torch.Tensor) -> float:
    reference = reference.double()
    return ((actual - reference).norm() / reference.norm()).item()


def compare_operators(trainer: Any, sample: Sample, path: Path) -> list[dict[str, Any]]:
    """Output of each operator in the engine and in the trainer, in the order of the engine.

    The first entry is the input of layer 0, the sum of the embeddings. The engine has one matrix
    for query, key and value, and one for gate and up.
    """
    parts: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = defaultdict(list)
    for name, *tensors in torch.load(path):
        parts[name].append((tensors[0], tensors[1]))
    first_norm = "layers.0.input_layernorm"
    engine = {"input_embedding": torch.cat([x for x, _ in parts[first_norm]])}
    engine |= {name: torch.cat([y for _, y in found]) for name, found in parts.items()}
    trained: dict[str, torch.Tensor] = {}

    def record(name: str, module: Any, args: tuple, output: torch.Tensor) -> None:
        if name == first_norm:
            trained["input_embedding"] = args[0][0].cpu()
        trained[name] = output[0].cpu()
        # The engine's activation multiplies by up too, and its attention module joins the heads.
        for projection, operator in {"down_proj": "act_fn", "o_proj": "attn"}.items():
            if name.endswith(projection):
                trained[name.replace(projection, operator)] = args[0][0].cpu()

    hooks = []
    for name, module in trainer.module.named_modules():
        name = name.replace("_fsdp_wrapped_module.", "").replace("_checkpoint_wrapped_module.", "")
        name = name.partition("talker.model.")[2]
        if is_operator(name):
            hooks.append(module.register_forward_hook(partial(record, name)))
    score(trainer, [sample])
    for hook in hooks:
        hook.remove()
    for name in list(engine):
        for joined, names in {"qkv_proj": "qkv", "gate_up_proj": ("gate", "up")}.items():
            if name.endswith(joined):
                prefix = name.removesuffix(joined)
                outputs = [trained[f"{prefix}{part}_proj"] for part in names]
                trained[name] = torch.cat(outputs, -1)
    result = []
    for name, actual in engine.items():
        if name not in trained:
            continue
        # The engine runs one more step after the end token.
        expected = trained[name].flatten(1)
        length = min(len(actual), len(expected))
        actual, expected = actual[:length].flatten(1), expected[:length]
        changed = (actual != expected).double().mean().item()
        error = relative_l2(actual, expected)
        result.append({"operator": name, "different": changed, "relative_l2": error})
    return result


def make_loss() -> Callable:
    config = FSDPActorConfig(
        strategy="fsdp",
        ppo_mini_batch_size=4,
        ppo_micro_batch_size_per_gpu=1,
        use_dynamic_bsz=False,
        use_kl_loss=True,
        kl_loss_coef=0.12,
        kl_loss_type="low_var_kl",
        clip_ratio=0.2,
        entropy_coeff=0.0,
        loss_agg_mode="seq-mean-token-mean",
        use_torch_compile=False,
        rollout_n=8,
    )
    return partial(ppo_loss, config)


def repeat_gradients(trainer: Any, samples: list[Sample]) -> dict[str, int]:
    """How many gradients differ between two equal training steps."""
    gradients, loss = [], make_loss()
    with trainer.train_mode():
        for _ in range(2):
            trainer.optimizer_zero_grad()
            trainer.forward_backward_batch(make_batch(samples), loss)
            parameters = trainer.module.parameters()
            gradients.append([x.grad.cpu() for x in parameters if x.grad is not None])
        trainer.optimizer_zero_grad()
    different = sum(not bits_equal(*pair) for pair in zip(*gradients))
    return {"tensors": len(gradients[0]), "different": different}


def time_training(trainer: Any, samples: list[Sample]) -> dict[str, Any]:
    """Forward and backward of one mini-batch, and the optimizer step apart."""
    loss, (warmup, timed) = make_loss(), TRAIN_STEPS
    rounds: dict[str, list[list[float]]] = {"train_step": [], "optimizer_step": []}
    torch.cuda.reset_peak_memory_stats()

    def measure(run: Callable[[], object]) -> float:
        torch.cuda.synchronize()
        start = perf_counter()
        run()
        torch.cuda.synchronize()
        return 1000 * (perf_counter() - start)

    with trainer.train_mode():
        for _ in range(ROUNDS):
            elapsed = []
            for _ in range(warmup + timed):
                batch = make_batch(samples)
                trainer.optimizer_zero_grad()
                step = measure(partial(trainer.forward_backward_batch, batch, loss))
                elapsed.append((step, measure(trainer.optimizer_step)))
            for times, values in zip(rounds.values(), zip(*elapsed[warmup:])):
                times.append(list(values))
    result: dict[str, Any] = {name: summarize(times) for name, times in rounds.items()}
    result["train_step"]["tokens"] = [len(sample.tokens) for sample in samples]
    return result | {"train_peak_gib": torch.cuda.max_memory_allocated() / 2**30}


def name_tensors(rollouts: Mapping[str, list[list[Sample]]]) -> dict[str, torch.Tensor]:
    """``FIXTURE.RUN.SAMPLE.FIELD`` for each field, with the codes that the trainer reads."""
    result = {}
    for name, runs in rollouts.items():
        for run, samples in enumerate(runs):
            for index, sample in enumerate(samples):
                prefix = f"{name}.{run}.{index}"
                result[f"{prefix}.tokens"] = torch.tensor(sample.tokens)
                result[f"{prefix}.log_probs"] = sample.log_probs
                result[f"{prefix}.codes"] = align_audio_codes(sample.codes, sample.tokens)
    return result


def environment() -> dict[str, Any]:
    device = describe(torch.device("cuda"))
    driver = re.search(r"\d+\.\d+\.\d+", Path("/proc/driver/nvidia/version").read_text())
    return {
        "gpu": device.name,
        "architecture": device.arch_key,
        "kernel_driver": driver and driver.group(),
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
        **{name: version(name) for name in PACKAGES},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="snapshot of the pinned checkpoint")
    parser.add_argument("folder", type=Path, help="new directory for the results")
    args = parser.parse_args()
    verify_snapshot(args.root)
    args.folder.mkdir(parents=True)
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    rollouts, probed, timing = asyncio.run(run_engine(args.root, args.folder))
    save_file(name_tensors(rollouts), args.folder / "rollouts.safetensors")

    trainer = start_trainer(args.root, args.folder)
    report: dict[str, Any] = {"environment": environment(), "fixtures": {}}
    for name, runs in rollouts.items():
        scores = [score(trainer, run) for run in runs]
        repeated = score(trainer, runs[0])
        report["fixtures"][name] = {
            "runs": [gaps([x.log_probs for x in a], b) for a, b in zip(runs, scores)],
            "engine_repeat": compare_runs(runs),
            "scoring_repeat": gaps(scores[0], repeated),
        }
    report["operators"] = compare_operators(trainer, probed, args.folder / "calls.pt")
    per_text = fixture("tts-recipe")["samples_per_text"]
    batch = rollouts["tts-recipe"][0][::per_text]
    report["gradient_repeat"] = repeat_gradients(trainer, batch)
    report["timing"] = timing | time_training(trainer, batch)
    (args.folder / "native_runs.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
