# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Unmodified vLLM-Omni and VeRL-Omni on both P0 fixtures, RFC #1478 row 04, part a.

Run it on one free GPU: ``python -m tools.validation.models.qwen3tts_native_runs ROOT FOLDER``.
"""

import argparse
import asyncio
import copy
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
FRAME_SECONDS = 1920 / 24000
FIRST_NORM = "layers.0.input_layernorm"
PROJECTION = (
    "text_embedding",
    "text_projection.linear_fc1",
    "text_projection.act_fn",
    "text_projection.linear_fc2",
)
FRAMES = {"frames_0_1": slice(0, 2), "later_frames": slice(2, None)}


class Sample(NamedTuple):
    """One rollout, with the row of 16 codes that the trainer reads for each token."""

    text_ids: list[int]
    token_ids: list[int]
    log_probs: torch.Tensor
    audio_codes: torch.Tensor


class EngineProbe:
    """Methods that vLLM adds to its worker. The engine computes everything itself."""

    model_runner: Any

    def start_recording(self, header: list[int]) -> None:
        """Keep the output of each operator. The text is projected in parts, first the header."""
        self.calls: list[tuple[str, torch.Tensor]] = []
        self.hooks = []
        projects_header = False

        def on_projection(name: str, module: Any, args: tuple, output: torch.Tensor) -> None:
            nonlocal projects_header
            if name == "text_embedding":
                projects_header = args[0].flatten().tolist() == header
            if projects_header:
                self.calls.append((name, output[0].cpu()))

        def on_forward(name: str, module: Any, args: tuple, kwargs: dict, output: Any) -> None:
            if name == FIRST_NORM:
                self.calls.append(("input_embedding", (*args, *kwargs.values())[0].cpu()))
            self.calls.append((name, (output[0] if isinstance(output, tuple) else output).cpu()))

        talker = self.model_runner.model
        for name in PROJECTION:
            hook = partial(on_projection, name)
            self.hooks.append(talker.get_submodule(name).register_forward_hook(hook))
        for name, module in talker.model.named_modules():
            if is_operator(name):
                hook = partial(on_forward, name)
                self.hooks.append(module.register_forward_hook(hook, with_kwargs=True))

    def stop_recording(self, path: str) -> None:
        for hook in self.hooks:
            hook.remove()
        torch.save(self.calls, path)

    def load_replay(
        self, token_ids: list[int], audio_codes: list[list[int]], prompt_length: int
    ) -> None:
        self.token_ids, self.prompt_length = token_ids, prompt_length
        self.audio_codes = torch.tensor(audio_codes, device="cuda")

    def start_replay(self) -> None:
        """Recorded codes replace what the engine samples, and each talker call is timed."""
        runner = self.model_runner
        self.starts: list[tuple[int, float]] = []
        self.prompt_passes: list[tuple[int, float]] = []
        sampled: dict[str, int] = defaultdict(int)
        decoded_ids: list[str] = []
        forward, sample = runner._talker_mtp_forward, runner.sampler.sample

        def forward_rows(request_ids: list[str], *args: Any, **kwargs: Any) -> Any:
            decoded_ids[:] = request_ids
            return forward(request_ids, *args, **kwargs)

        def replace_codes(module: Any, args: tuple, output: torch.Tensor) -> torch.Tensor:
            for index, request_id in enumerate(decoded_ids):
                request = runner.requests[request_id]
                frame = request.num_computed_tokens - len(request.prompt_token_ids)
                # The engine runs one more step after the last token.
                if frame < len(self.audio_codes):
                    output[index] = self.audio_codes[frame]
            return output

        def sample_recorded(*args: Any, **kwargs: Any) -> Any:
            tokens, log_probs = sample(*args, **kwargs)
            for index, request_id in enumerate(filter(None, runner.input_batch.req_ids)):
                position = min(sampled[request_id], len(self.token_ids) - 1)
                # Assigning a number would wait for the GPU.
                tokens[index].fill_(self.token_ids[position])
                sampled[request_id] += 1
            return tokens, log_probs

        def on_start(module: Any, args: tuple, kwargs: dict) -> None:
            rows = kwargs["positions"].shape[-1]
            if rows > REQUESTS:
                torch.cuda.synchronize()
            self.starts.append((rows, perf_counter()))

        def on_stop(module: Any, args: tuple, output: Any) -> None:
            rows, start = self.starts[-1]
            # All prompts have the same length, so other row counts hold decode steps too.
            if rows > REQUESTS and rows % self.prompt_length == 0:
                torch.cuda.synchronize()
                elapsed = 1000 * (perf_counter() - start)
                self.prompt_passes.append((rows // self.prompt_length, elapsed))

        runner._talker_mtp_forward = forward_rows
        runner.sampler.sample = sample_recorded
        runner.model.code_predictor.register_forward_hook(replace_codes)
        runner.model.register_forward_pre_hook(on_start, with_kwargs=True)
        runner.model.register_forward_hook(on_stop)

    def read_replay(self) -> tuple[list[float], list[tuple[int, float]], float]:
        """Milliseconds between decode steps of all requests, and of each prompt pass."""
        pairs = zip(self.starts, self.starts[1:])
        steps = [1000 * (end - start) for (n, start), (m, end) in pairs if n == m == REQUESTS]
        result = steps, self.prompt_passes, torch.cuda.max_memory_allocated() / 2**30
        self.starts, self.prompt_passes = [], []
        torch.cuda.reset_peak_memory_stats()
        return result


def is_operator(name: str) -> bool:
    """Whether this path below the talker is an operator of a decoder layer or the final norm."""
    parent = name.endswith(("rotary_emb", "self_attn", "mlp"))
    return name == "norm" or name.startswith("layers.") and name.count(".") > 1 and not parent


def prompt_length(text_ids: list[int]) -> int:
    """Rows of the prompt: speaker, control and end rows come to the text."""
    return len(text_ids) + 7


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
        load_format="safetensors",
        distributed_executor_backend="mp",
        enable_sleep_mode=True,
        gpu_memory_utilization=0.2,
        max_num_seqs=REQUESTS,
        enforce_eager=True,
        enable_prefix_caching=False,
        enable_chunked_prefill=True,
        disable_log_stats=True,
        logprobs_mode="processed_logprobs",
        seed=RECIPE_SEED,
        attention_config={"backend": "TRITON_ATTN"},
        worker_extension_cls="tools.validation.models.qwen3tts_native_runs.EngineProbe",
    )


async def generate_samples(
    engine: AsyncOmni, name: str, jobs: Iterable[tuple[Mapping[str, Any], int | None]], ids: count
) -> list[Sample]:
    """One sample for each case and seed, with at most eight requests in flight.

    The recipe seeds no single request. Such a seed adds random generators, which costs time.
    """
    settings = fixture(name)
    speaker = make_speaker_embedding().tolist()
    gate = asyncio.Semaphore(REQUESTS)

    async def generate(case: Mapping[str, Any], seed: int | None) -> Sample:
        additional_information = {
            "task_type": ["Base"],
            "text": [case["text"]],
            "language": ["Auto"],
            "non_streaming_mode": [True],
            "x_vector_only_mode": [True],
            "voice_clone_prompt": [{"ref_spk_embedding": speaker}],
            "max_new_tokens": [settings["max_response_tokens"]],
        }
        prompt = {
            "prompt_token_ids": [1] * prompt_length(case["text_ids"]),
            "additional_information": additional_information,
        }
        talker, decoder = engine.default_sampling_params_list
        talker = copy.copy(talker)
        talker.temperature = settings["temperature"]
        talker.top_p, talker.top_k = settings["top_p"], settings["top_k"]
        talker.max_tokens = settings["max_response_tokens"]
        talker.repetition_penalty = 1.0
        talker.logprobs = 0
        if seed is not None:
            talker.seed, talker.extra_args = seed, {"tts_local_seed": seed}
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
        token_ids = list(completion.token_ids)
        codes = align_audio_codes(result.multimodal_output["codes"]["audio"].cpu(), token_ids)
        return Sample(case["text_ids"], token_ids, torch.tensor(log_probs), codes)

    return await asyncio.gather(*(generate(*job) for job in jobs))


async def run_engine(root: Path, folder: Path) -> tuple[dict[str, dict[str, list]], dict]:
    """The rollouts and the probed sample of each fixture, the early ends, and the decode times."""
    engine, ids = start_engine(root, folder), count()
    generate = partial(generate_samples, engine, ids=ids)

    async def call(method: str, *args: Any) -> Any:
        result = await engine.collective_rpc(method=method, args=args, stage_ids=[0])
        while isinstance(result, list) and len(result) == 1:
            result = result[0]
        return result

    samples: dict[str, dict[str, list]] = {name: {"runs": []} for name in FIXTURES}
    for _ in range(REPEATS):
        for name in FIXTURES:
            jobs = [(case, seed) for case in fixture(name)["cases"] for seed in case["seeds"]]
            samples[name]["runs"].append(await generate(name, jobs))
    for name in FIXTURES:
        case = fixture(name)["cases"][1]
        await call("start_recording", case["text_ids"][:3])
        samples[name]["probed"] = await generate(name, [(case, case["seeds"][0])])
        await call("stop_recording", str(folder / f"{name}.pt"))

    await call("start_replay")

    async def replay(name: str, case: Mapping[str, Any], requests: int, recorded: Sample) -> list:
        rows = prompt_length(recorded.text_ids)
        codes = recorded.audio_codes[:-1].tolist()
        await call("load_replay", recorded.token_ids, codes, rows)
        replayed = await generate(name, [(case, None)] * requests)
        if any(sample.token_ids != recorded.token_ids for sample in replayed):
            raise RuntimeError("the engine did not decode the recorded codes")
        return replayed

    short, runs = fixture("tts-short"), []
    first_run = samples["tts-short"]["runs"][0]
    for _ in range(REPEATS):
        ends = []
        for case in short["cases"]:
            recorded = next(x for x in first_run if x.text_ids == case["text_ids"])
            token_ids = [*recorded.token_ids[: short["min_tokens"]], END_TOKEN]
            audio_codes = recorded.audio_codes[: len(token_ids)]
            end = recorded._replace(token_ids=token_ids, audio_codes=audio_codes)
            ends += await replay("tts-short", case, 1, end)
        runs.append(ends)
    samples["tts-short, first allowed end"] = {"runs": runs}

    longest = max(samples["tts-recipe"]["runs"][0], key=lambda sample: len(sample.token_ids))
    case = next(x for x in fixture("tts-recipe")["cases"] if x["text_ids"] == longest.text_ids)
    await call("read_replay")
    warmup, timed = DECODE_STEPS
    rounds, prompts, peak = [], defaultdict(list), 0.0
    for _ in range(ROUNDS):
        steps: list[float] = []
        round_prompts = defaultdict(list)
        while len(steps) < warmup + timed:
            await replay("tts-recipe", case, REQUESTS, longest)
            durations, prompt_passes, allocated = await call("read_replay")
            steps += durations
            peak = max(peak, allocated)
            for requests, elapsed in prompt_passes:
                round_prompts[requests].append(elapsed)
        rounds.append(steps[warmup : warmup + timed])
        for requests, times in round_prompts.items():
            prompts[requests].append(times)
    engine.shutdown()
    timing = {
        "decode_step": summarize(rounds) | {"tokens": len(longest.token_ids), "requests": REQUESTS},
        "prompt_pass": {
            requests: {"passes": sum(map(len, prompts[requests]))} | summarize(prompts[requests])
            for requests in sorted(prompts)
        },
        "decode_peak_gib": peak,
    }
    return samples, timing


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
    trainer = EngineRegistry.new(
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
            use_no_sync_for_gradient_accumulation=False,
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
    trainer.initialize()
    return trainer


def make_nested_tensor(tensors: Iterable[torch.Tensor]) -> torch.Tensor:
    return torch.nested.as_nested_tensor(list(tensors), layout=torch.jagged)


def make_batch(rollouts: list[Sample]) -> TensorDict:
    """The trainer's batch for these rollouts, without the inputs of the loss."""
    responses = [torch.tensor(sample.token_ids) for sample in rollouts]
    ones = make_nested_tensor(torch.ones(len(x)) for x in responses)
    batch = TensorDict(
        {
            "prompts": make_nested_tensor(torch.zeros(1, dtype=torch.long) for _ in rollouts),
            "responses": make_nested_tensor(responses),
            "input_ids": make_nested_tensor(torch.nn.functional.pad(x, (1, 0)) for x in responses),
            "position_ids": make_nested_tensor(torch.arange(len(x) + 1) for x in responses),
            "loss_mask": ones,
            "response_mask": ones,
        },
        batch_size=len(rollouts),
    )
    replays = [{"text_ids": x.text_ids, "audio_codes": x.audio_codes} for x in rollouts]
    tensordict_utils.assign_non_tensor(
        batch,
        temperature=1.0,
        use_remove_padding=False,
        pad_mode=DatasetPadMode.NO_PADDING,
        use_dynamic_bsz=False,
        micro_batch_size_per_gpu=1,
        global_batch_size=len(rollouts),
        calculate_entropy=True,
        use_fused_kernels=False,
        extra_fields=[{QWEN3_TTS_REPLAY_KEY: replay} for replay in replays],
    )
    return batch


def score(trainer: Any, rollouts: list[Sample]) -> list[torch.Tensor]:
    """The log-probabilities of the trainer for the tokens of these rollouts."""
    with trainer.eval_mode():
        output = trainer.forward_backward_batch(make_batch(rollouts), None, forward_only=True)
    return [x[:-1].float().cpu() for x in output["model_output"]["log_probs"].unbind()]


def make_train_batch(rollouts: list[Sample], scores: list[torch.Tensor]) -> TensorDict:
    """One mini-batch of the recipe at its first update, where actor and reference are equal.

    The reward is the length of the speech in seconds, as in the smoke test of VeRL-Omni.
    """
    batch = make_batch(rollouts)
    tensordict_utils.assign_non_tensor(batch, calculate_entropy=False)
    batch["old_log_probs"] = batch["ref_log_prob"] = make_nested_tensor(scores)
    durations = torch.tensor([(len(x) - 1) * FRAME_SECONDS for x in scores])
    rewards = durations.view(-1, fixture("tts-recipe")["samples_per_text"])
    centered = rewards - rewards.mean(1, keepdim=True)
    advantages = (centered / (rewards.std(1, keepdim=True) + 1e-6)).flatten()
    batch["advantages"] = make_nested_tensor(x.expand(len(y)) for x, y in zip(advantages, scores))
    return batch


def gaps(rollouts: list[Sample], scores: list[torch.Tensor]) -> dict[str, dict]:
    """Differences of the log-probabilities, with frames 0 and 1 apart."""
    differences = [(x.log_probs - y).abs() for x, y in zip(rollouts, scores)]
    result = {}
    for name, frames in FRAMES.items():
        gap = torch.cat([x[frames] for x in differences])
        result[name] = {
            "tokens": len(gap),
            "different": int(gap.count_nonzero()),
            "max": gap.max().item(),
            "mean": gap.mean().item(),
        }
    return result


def run_differences(runs: list[list[Sample]]) -> list[dict[str, int]]:
    """Two engine runs with equal seeds each. A token counts while all frames before it agree."""
    result = []
    for first, second in combinations(runs, 2):
        entry = {"samples": len(first), "equal_samples": 0, "common_tokens": 0, "different": 0}
        for left, right in zip(first, second):
            pairs = zip(left.token_ids, right.token_ids)
            rows = zip(left.audio_codes.tolist(), right.audio_codes.tolist())
            for index, ((left_id, right_id), (row, other)) in enumerate(zip(pairs, rows)):
                if left_id != right_id:
                    break
                entry["common_tokens"] += 1
                entry["different"] += bool(left.log_probs[index] != right.log_probs[index])
                if row != other:
                    break
            else:
                entry["equal_samples"] += 1
        result.append(entry)
    return result


def relative_l2(actual: torch.Tensor, reference: torch.Tensor) -> float:
    reference = reference.double()
    return ((actual - reference).norm() / reference.norm()).item()


def compare_operators(trainer: Any, sample: Sample, path: Path) -> list[dict[str, Any]]:
    """Difference between the outputs of engine and trainer for each operator, in engine order.

    The text projection is compared on the three header tokens, where the prompt holds nothing else.
    Then comes the input of layer 0, the sum of the embeddings. The engine has one matrix
    for query, key and value, and one for gate and up.
    """
    parts: dict[str, list[torch.Tensor]] = defaultdict(list)
    for name, output in torch.load(path):
        parts[name].append(output)
    trained: dict[str, torch.Tensor] = {}

    def on_forward(name: str, module: Any, args: tuple, output: torch.Tensor) -> None:
        # The engine's activation multiplies by up too, and its attention module joins the heads.
        inputs = {"down_proj": "act_fn", "o_proj": "attn", FIRST_NORM: "input_embedding"}
        for operator, source in inputs.items():
            if name.endswith(operator):
                trained[name.replace(operator, source)] = args[0][0].cpu()
        trained[name] = output[0].cpu()

    hooks = []
    for path_name, module in trainer.module.named_modules():
        path_name = re.sub(r"\.?_(fsdp|checkpoint)_wrapped_module", "", path_name)
        name = path_name.partition("talker.model.")[2]
        projection = path_name.partition("talker.")[2].removeprefix("model.")
        if projection in PROJECTION:
            name = projection
        elif not is_operator(name) or name.endswith("act_fn"):
            continue
        hooks.append(module.register_forward_hook(partial(on_forward, name)))
    score(trainer, [sample])
    for hook in hooks:
        hook.remove()
    for name in parts:
        for joined, names in {"qkv_proj": "qkv", "gate_up_proj": ("gate", "up")}.items():
            if name.endswith(joined):
                prefix = name.removesuffix(joined)
                outputs = [trained[f"{prefix}{part}_proj"] for part in names]
                trained[name] = torch.cat(outputs, -1)
    # The last token is scored, but it is not an input of any other one.
    length = prompt_length(sample.text_ids) + len(sample.token_ids) - 1
    result = []
    for name, outputs in parts.items():
        actual = torch.cat(outputs)[:length].flatten(1)
        expected = trained[name][: len(actual)].flatten(1)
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


def repeat_gradients(trainer: Any, batch: TensorDict) -> dict[str, int]:
    """How many gradients differ between two equal training steps."""
    gradients, loss = [], make_loss()
    for _ in range(2):
        # The gradients are cleared at the end of the block.
        with trainer.train_mode():
            trainer.forward_backward_batch(batch, loss)
            parameters = trainer.module.parameters()
            gradients.append([x.grad.cpu() for x in parameters if x.grad is not None])
    different = sum(not bits_equal(*pair) for pair in zip(*gradients))
    return {"tensors": len(gradients[0]), "different": different}


def time_training(trainer: Any, batch: TensorDict) -> dict[str, Any]:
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
                trainer.optimizer_zero_grad()
                step = measure(partial(trainer.forward_backward_batch, batch, loss))
                elapsed.append((step, measure(trainer.optimizer_step)))
                trainer.lr_scheduler_step()
            for times, values in zip(rounds.values(), zip(*elapsed[warmup:])):
                times.append(list(values))
    result: dict[str, Any] = {name: summarize(times) for name, times in rounds.items()}
    result["train_step"]["samples"] = len(batch)
    return result | {"train_peak_gib": torch.cuda.max_memory_allocated() / 2**30}


def rollout_tensors(samples: Mapping[str, dict[str, list]]) -> dict[str, torch.Tensor]:
    """``FIXTURE.RUN.SAMPLE.FIELD`` for tokens, log-probabilities and codes."""
    result = {}
    for name, found in samples.items():
        for run, rollouts in enumerate(found["runs"]):
            for index, sample in enumerate(rollouts):
                prefix = f"{name}.{run}.{index}"
                result[f"{prefix}.token_ids"] = torch.tensor(sample.token_ids)
                result[f"{prefix}.log_probs"] = sample.log_probs
                result[f"{prefix}.audio_codes"] = sample.audio_codes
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
    samples, timing = asyncio.run(run_engine(args.root, args.folder))
    save_file(rollout_tensors(samples), args.folder / "rollouts.safetensors")

    trainer = start_trainer(args.root, args.folder)
    report: dict[str, Any] = {"environment": environment(), "fixtures": {}, "operators": {}}

    for name, found in samples.items():
        scores = [[score(trainer, rollouts) for _ in range(2)] for rollouts in found["runs"]]
        report["fixtures"][name] = {
            "runs": [gaps(rollouts, x[0]) for rollouts, x in zip(found["runs"], scores)],
            "engine_repeat": run_differences(found["runs"]),
            "scoring_repeat": [
                sum(not bits_equal(*pair) for pair in zip(*repeated)) for repeated in scores
            ],
        }
        if name in FIXTURES:
            path = args.folder / f"{name}.pt"
            report["operators"][name] = compare_operators(trainer, found["probed"][0], path)
        if name == "tts-recipe":
            batch = make_train_batch(found["runs"][0], scores[0][0])
    report["gradient_repeat"] = repeat_gradients(trainer, batch)
    report["timing"] = timing | time_training(trainer, batch)
    (args.folder / "native_runs.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
