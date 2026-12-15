#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Multi-step GRPO on Qwen3-Next: the strict path against community mitigations.

Run it after a passing certified chain (EP1) at the same commit, on one node with eight GPUs:

    python tools/validation/models/qwen3_next/qwen3_next_run.py --stage all --until l2 ...
    python benchmarks/models/qwen3_next/qwen3_next_mitigation.py prefilter --run <l2 run> \
        --out <dir> --qa <gsm8k-test-qa.jsonl>
    python benchmarks/models/qwen3_next/qwen3_next_mitigation.py run --run <l2 run> \
        --out <dir> --qa <gsm8k-test-qa.jsonl> --pool <dir>/pool.json --arm s1_tis --steps 100

Processes. The rollout engine (vLLM TP4) lives on GPUs 4-7 for the whole run and serves the
trainer over a local socket; the trainer (VIME/Megatron, four ranks) lives on GPUs 0-3 and
keeps its CPU-offloaded Adam state for the whole run. After every optimizer step the trainer
sends its weights to the engine through vLLM's NCCL weight-transfer engine; the source is
VIME's own Megatron-to-HF iterator. Before the first step the trainer sends its unchanged
weights once and the engine's parameter fingerprints must not change (sync identity).

One step: sample ``SAMPLES_PER_PROMPT`` answers to each of the step's questions (temperature
1, per-request seeds shared by all arms), score them (last ``\\boxed{}`` against the GSM8K
answer), normalize the rewards per group as VIME's rollout manager does, recompute the old
logprobs with VIME's ``forward_only``, compute VIME's advantages, run one VIME
``train_one_step`` and sync. With one optimizer step per rollout the PPO ratio is 1; the
only off-policy part is the train-rollout gap, which every step records per token.

Arms (``mitigation_cases.ARMS``): ``s0`` stock BF16; ``s1_tis`` VIME TIS; ``s2_icepop`` VIME's
IcePop mask; ``s3_r3`` VIME's rollout routing replay (vLLM ``routed_experts`` into VIME's
``RoutingReplay``, installed through Megatron's router-replay hook instead of VIME's Megatron
patch); ``s4_fp16`` FP16 engine and actor; ``strict`` the certified strict engine and actor,
whose rollout logprobs come from the RL-Kernel provider (``mitigation_workers``).
"""

import argparse
import contextlib
import hashlib
import json
import os
import secrets
import socket
import subprocess
import sys
import threading
import time
import traceback
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools/validation/models/qwen3_next"))

from benchmarks.models.qwen3_next import mitigation_cases as cases  # noqa: E402
from benchmarks.models.qwen3_next import qwen3_next_e2e_bench as bench  # noqa: E402
from benchmarks.models.qwen3_next.e2e_bench_cases import (  # noqa: E402
    STOCK_VIME_LAYOUT,
    STRICT_ARM,
    actor_layout,
    arm_environment,
)
from benchmarks.models.qwen3_next.stock_gap_cases import (  # noqa: E402
    STOP_TOKEN_IDS,
    chat_prompt_ids,
    sampled_logprobs,
)

TRAIN_GPUS, ROLLOUT_GPUS = "0,1,2,3", "4,5,6,7"
# A forward-only run keeps the engine and the trainer apart in time, not on different GPUs:
# the weights never change, so every rollout can be recorded first and scored afterwards. One
# 4-GPU node (an H100 node has no more) holds either of them, never both.
FORWARD_ONLY_GPUS = "0,1,2,3"
# The engine starts in about 7 minutes; a worker that dies while compiling leaves the
# engine core waiting forever, so the run gives up on an engine that is not up by then.
ENGINE_STARTUP_LIMIT_S = 1800
FP16_INITIAL_LOSS_SCALE = 2.0**16
LAYERS, TOPK, EXPERTS = 48, 10, 512
KV_CACHE_BYTES = 8 << 30
ENGINE_MAX_SEQS = 64


# --------------------------------------------------------------------------- rollout server


def stock_engine_arguments(manifest, dtype, r3):
    checkpoint = manifest["checkpoint"]
    return dict(
        model=checkpoint,
        tokenizer=checkpoint,
        skip_tokenizer_init=True,
        trust_remote_code=False,
        tensor_parallel_size=4,
        pipeline_parallel_size=1,
        enable_expert_parallel=False,
        distributed_executor_backend="mp",
        dtype=dtype,
        seed=1234,
        enforce_eager=False,
        enable_prefix_caching=False,
        max_model_len=cases.MAX_MODEL_LEN,
        max_num_seqs=ENGINE_MAX_SEQS,
        max_num_batched_tokens=16384,
        gpu_memory_utilization=0.85,
        kv_cache_memory_bytes=KV_CACHE_BYTES,
        generation_config="vllm",
        enable_return_routed_experts=r3,
        weight_transfer_config={"backend": "nccl"},
        worker_cls="benchmarks.models.qwen3_next.mitigation_workers.StockFingerprintWorker",
        # vLLM's automatic choice on B200 is the FlashInfer TRT-LLM MoE kernel, which takes
        # BF16 weights only and fails at load for FP16; Triton's fused MoE runs FP16.
        **({"moe_backend": "triton"} if dtype == "float16" else {}),
    )


def strict_engine_arguments(identity):
    """The certified engine without the L2 trace scheduler and teacher forcing (as the speed
    test runs it), with the provider-logprob worker and NCCL weight transfer."""
    from rl_engine.integrations.engines.rollout.vllm.qwen3_next_native_rollout import (
        engine_arguments,
    )
    from rl_engine.integrations.engines.rollout.vllm.qwen3_next_vllm_model import (
        register_shared_model,
    )
    from rl_engine.integrations.orchestrators.vime.experiments.qwen3_next.profile import (
        activate_for_identity,
    )

    if activate_for_identity(identity) != "certified":
        raise RuntimeError("The strict arm must run the certified provider profile")
    arguments = engine_arguments(identity, register_shared_model())
    for name in ("scheduler_cls", "long_prefill_token_threshold", "logits_processors"):
        arguments.pop(name)
    arguments.update(
        max_model_len=cases.MAX_MODEL_LEN,
        kv_cache_memory_bytes=KV_CACHE_BYTES,
        weight_transfer_config={"backend": "nccl"},
        worker_cls="benchmarks.models.qwen3_next.mitigation_workers.SampledLogprobWorker",
    )
    return arguments


def _match_request(worker_ids, request_id):
    """The engine-internal request ID (``<id>-<8 hex>``) of an external request ID."""
    found = [name for name in worker_ids if name.rsplit("-", 1)[0] == request_id]
    if len(found) != 1:
        raise RuntimeError(f"Request {request_id}: {len(found)} internal matches")
    return found[0]


def generate(engine, strict, r3, requests, max_tokens):
    import numpy as np
    from vllm import SamplingParams

    params = [
        SamplingParams(
            temperature=1.0,
            top_p=1.0,
            top_k=-1,
            seed=item["seed"],
            max_tokens=max_tokens,
            stop_token_ids=list(STOP_TOKEN_IDS),
            logprobs=0,
            detokenize=False,
        )
        for item in requests
    ]
    if strict:
        engine.collective_rpc("start_sampled_logprobs")
    start = time.perf_counter()
    outputs = engine.generate(
        [{"prompt_token_ids": item["prompt"]} for item in requests], params, use_tqdm=False
    )
    seconds = time.perf_counter() - start
    provider = engine.collective_rpc("collect_sampled_logprobs")[0] if strict else None
    results = []
    for item, output in zip(requests, outputs, strict=True):
        completion = output.outputs[0]
        tokens = list(completion.token_ids)
        if not tokens:
            raise RuntimeError("A response has no tokens")
        record = {
            "tokens": tokens,
            "finish_reason": completion.finish_reason,
            "vllm_logprobs": sampled_logprobs(tokens, completion.logprobs),
        }
        if strict:
            mine = provider[_match_request(provider, output.request_id)]
            if mine["tokens"] != tokens:
                raise RuntimeError("Provider logprobs cover different tokens than the output")
            record["provider_logprobs"] = mine["logprobs"]
        if r3:
            experts = np.asarray(completion.routed_experts)
            cases.check_routed_experts(
                experts.shape, len(item["prompt"]) + len(tokens), LAYERS, TOPK
            )
            record["routed_experts"] = experts.astype(np.int16)
        results.append(record)
    return {"seconds": seconds, "results": results}


def rollout_main(args):
    from multiprocessing.connection import Listener

    from vllm import LLM

    manifest, identity = bench.load_run(args.run)
    arm = cases.ARMS[args.arm]
    strict = arm["path"] == "strict"
    arguments = (
        strict_engine_arguments(identity)
        if strict
        else stock_engine_arguments(manifest, arm["dtype"], arm["r3"])
    )
    start = time.perf_counter()
    engine = LLM(**arguments)
    startup = time.perf_counter() - start
    key = bytes.fromhex(os.environ.pop("MITIGATION_AUTHKEY"))
    with Listener(args.socket, family="AF_UNIX", authkey=key) as listener:
        Path(args.socket + ".ready").write_text(
            json.dumps(
                {"startup_s": startup, "engine_arguments": bench._public_arguments(arguments)}
            )
        )
        with listener.accept() as connection:
            while True:
                command, payload = connection.recv()
                try:
                    if command == "shutdown":
                        connection.send(("ok", None))
                        break
                    if command == "generate":
                        value = generate(
                            engine, strict, arm["r3"], payload["requests"], payload["max_tokens"]
                        )
                    elif command == "fingerprint":
                        value = engine.collective_rpc("param_fingerprint")
                    elif command == "init_weight_transfer_engine":
                        value = engine.init_weight_transfer_engine({"init_info": payload})
                    elif command == "start_weight_update":
                        value = engine.start_weight_update()
                    elif command == "update_weights":
                        value = engine.update_weights({"update_info": payload})
                    elif command == "finish_weight_update":
                        value = engine.finish_weight_update(payload)
                    else:
                        raise ValueError(f"Unknown command {command!r}")
                    connection.send(("ok", value))
                except BaseException as error:  # report, then stop serving
                    connection.send(("error", "".join(traceback.format_exception(error))))
                    raise
    engine.llm_engine.engine_core.shutdown()
    return 0


def rollout_requests(prompts, seed, step, questions):
    """The step's rollout requests: every question sampled ``SAMPLES_PER_PROMPT`` times."""
    return [
        {
            "prompt": prompts[index],
            "seed": cases.sample_seed(seed, step, slot, sample),
            "question": index,
        }
        for slot, index in enumerate(questions)
        for sample in range(cases.SAMPLES_PER_PROMPT)
    ]


def generate_payload(requests):
    return {
        "requests": [{"prompt": r["prompt"], "seed": r["seed"]} for r in requests],
        "max_tokens": cases.MAX_RESPONSE_TOKENS,
    }


def generate_key(payload):
    """Names a recorded reply by the request it answers (prompts, seeds, token limit)."""
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:24]


def prepare_prompts(checkpoint, qa_path, pool_path, steps, seed):
    """Tokenizer, answers, chat prompt ids of the pool and the step schedule."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    qa = cases.qa_records(Path(qa_path).read_text().splitlines())
    pool = json.loads(Path(pool_path).read_text())["pool"]
    prompts = {index: chat_prompt_ids(tokenizer, qa[index]["question"]) for index in pool}
    return tokenizer, qa, prompts, cases.step_schedule(pool, steps, seed=seed)


def record_replies(client, prompts, seed, schedule, directory):
    """Ask the engine for every step's rollout and keep each reply on disk.

    The weights of a forward-only run never change, so the replies do not depend on what the
    trainer does with them: ``ReplayClient`` serves them back to a trainer that runs later,
    when the engine has released the GPUs.
    """
    import pickle

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for step, questions in enumerate(schedule):
        payload = generate_payload(rollout_requests(prompts, seed, step, questions))
        reply = client.call("generate", payload)
        path = directory / f"{generate_key(payload)}.pkl"
        if path.exists():
            raise RuntimeError(f"Reply {path.name} already recorded")
        path.write_bytes(pickle.dumps(reply))
        print(f"recorded step {step}: {reply['seconds']:.1f}s", flush=True)


class ReplayClient:
    """Serves recorded rollout replies; stands in for ``RolloutClient`` on the trainer."""

    def __init__(self, directory):
        self.directory = Path(directory)

    def call(self, command, payload=None):
        import pickle

        if command == "shutdown":
            return None
        if command != "generate":
            raise RuntimeError(f"A replayed rollout cannot answer {command!r}")
        path = self.directory / f"{generate_key(payload)}.pkl"
        if not path.exists():
            raise RuntimeError("No recorded reply for this request: the schedule differs")
        return pickle.loads(path.read_bytes())


class RolloutClient:
    """Trainer-side stub of the rollout server; also vLLM's ``VLLMWeightSyncClient``."""

    def __init__(self, path, key, timeout):
        from multiprocessing.connection import Client

        deadline = time.monotonic() + timeout
        while not Path(path + ".ready").exists():
            if time.monotonic() > deadline:
                raise TimeoutError("The rollout engine did not come up")
            time.sleep(5)
        self.ready = json.loads(Path(path + ".ready").read_text())
        self.connection = Client(path, family="AF_UNIX", authkey=key)
        self.lock = threading.Lock()

    def call(self, command, payload=None):
        with self.lock:
            self.connection.send((command, payload))
            status, value = self.connection.recv()
        if status != "ok":
            raise RuntimeError(f"Rollout server failed on {command}:\n{value}")
        return value

    def init_weight_transfer_engine(self, init_info):
        return self.call("init_weight_transfer_engine", init_info)

    def start_weight_update(self):
        return self.call("start_weight_update")

    def update_weights(self, update_info):
        return self.call("update_weights", update_info)

    def finish_weight_update(self, weight_version=None):
        return self.call("finish_weight_update", weight_version)


# --------------------------------------------------------------------------- weight source


def make_weight_source(args, model, is_sender):
    """vLLM ``WeightSource`` over VIME's Megatron-to-HF iterator (the exporter's own path)."""
    from vime.backends.megatron_utils.update_weight.common import named_params_and_buffers
    from vime.backends.megatron_utils.update_weight.hf_weight_iterator_direct import (
        HfWeightIteratorDirect,
    )
    from vllm.distributed.weight_transfer.base import ParamMeta, WeightSource

    class VimeHfSource(WeightSource):
        def __init__(self):
            self.iterator = HfWeightIteratorDirect(
                args=args,
                model=model,
                model_name="qwen3_next",
                quantization_config=None,
                transform_ue8m0=False,
            )
            self._meta = None
            self.sent_fingerprints = None

        def __iter__(self):
            weights = dict(named_params_and_buffers(args, model, convert_to_global_name=True))
            for chunk in self.iterator.get_hf_weight_chunks(
                weights,
                progress_desc="weight sync",
                should_convert_chunk=lambda _index: is_sender,
            ):
                yield from chunk

        def metadata(self):
            if self._meta is None:  # one gather pass, every rank (it is collective)
                self._meta = [
                    ParamMeta(name=name, dtype=tensor.dtype, shape=tuple(tensor.shape))
                    for name, tensor in self
                ]
            return self._meta

    return VimeHfSource()


# --------------------------------------------------------------------------- routing replay


def install_vime_routing_replay(model):
    """VIME's R3 on the unpatched Megatron: its two-hunk Megatron patch, through the hook.

    VIME's ``docker/patch/latest/megatron.patch`` wraps ``compute_topk`` with
    ``get_routing_replay_compute_topk`` and calls ``register_routing_replay(router)`` in
    ``TopKRouter.__init__``. Megatron 1dcf0daf already routes every top-k through
    ``router.router_replay.get_replay_topk(..., default_compute_topk)``; an adapter there
    calls VIME's wrapper, so VIME's ``RoutingReplay`` code runs unmodified. Returns the
    routers in layer order (VIME fills the replays in that order).
    """
    from megatron.core.transformer.moe.router import TopKRouter
    from vime.utils.routing_replay import get_routing_replay_compute_topk, register_routing_replay

    if os.environ.get("ENABLE_ROUTING_REPLAY") != "1":
        raise RuntimeError("Set ENABLE_ROUTING_REPLAY=1 before building the R3 actor")

    class VimeReplayHook:
        def get_replay_topk(self, scores, topk, num_groups, group_topk, default_compute_topk):
            return get_routing_replay_compute_topk(default_compute_topk)(
                scores, topk, num_groups, group_topk
            )

    routers = [
        module for chunk in model for module in chunk.modules() if isinstance(module, TopKRouter)
    ]
    if len(routers) != LAYERS:
        raise RuntimeError(f"Expected {LAYERS} MoE routers, found {len(routers)}")
    for router in routers:
        if router.router_replay is not None:
            raise RuntimeError("Megatron's own router replay is already enabled")
        if getattr(router.config, "moe_router_fusion", False):
            raise RuntimeError("The fused router bypasses the replay hook")
        router.router_replay = VimeReplayHook()
        register_routing_replay(router)
    return routers


def fill_routing_replay(args, model, data_iterator, num_microbatches, rollout_data):
    """VIME ``MegatronTrainRayActor.fill_routing_replay`` (actor.py), which needs Ray to import."""
    from megatron.core.transformer.transformer_block import get_num_layers_to_build
    from megatron.core.transformer.transformer_layer import get_transformer_layer_offset
    from vime.backends.megatron_utils.cp_utils import prepare_routed_experts_for_routing_replay
    from vime.utils.routing_replay import RoutingReplay

    for iterator in data_iterator:
        iterator.reset()
    for _ in range(sum(num_microbatches)):
        batch = data_iterator[0].get_next(["rollout_routed_experts", "tokens"])
        routed = prepare_routed_experts_for_routing_replay(
            batch["rollout_routed_experts"],
            batch["tokens"],
            num_experts=args.num_experts,
            data_pad_size_multiplier=args.data_pad_size_multiplier,
            sequence_parallel=args.sequence_parallel,
            allgather_cp=args.allgather_cp,
        )
        offset_index = 0
        for vp_stage, chunk in enumerate(model):
            config = chunk.module.config
            count = get_num_layers_to_build(config, vp_stage=vp_stage)
            offset = get_transformer_layer_offset(config, vp_stage=vp_stage)
            for layer_id in range(offset, offset + count):
                if isinstance(config.moe_layer_freq, list) and config.moe_layer_freq[layer_id] == 0:
                    continue
                RoutingReplay.all_routing_replays[offset_index].record(routed[:, layer_id])
                offset_index += 1
        if offset_index != len(RoutingReplay.all_routing_replays):
            raise RuntimeError("Not every router received its replay rows")
    for iterator in data_iterator:
        iterator.reset()


def routing_diagnostic(args, model, data_iterator, num_microbatches, rollout_data, local_lengths):
    """Trainer routing without replay against the rollout's, plus the no-replay logprobs."""
    from megatron.core import mpu
    from vime.backends.megatron_utils.cp_utils import prepare_routed_experts_for_routing_replay
    from vime.backends.megatron_utils.loss import get_log_probs_and_entropy
    from vime.backends.megatron_utils.model import forward_only
    from vime.utils.routing_replay import RoutingReplay

    os.environ["ROUTING_REPLAY_STAGE"] = "record"
    scored = forward_only(get_log_probs_and_entropy, args, model, data_iterator, num_microbatches)
    tp_size, tp_rank = (
        mpu.get_tensor_model_parallel_world_size(),
        mpu.get_tensor_model_parallel_rank(),
    )
    parts = []
    for micro, sample in enumerate(range(len(local_lengths))):
        routed = prepare_routed_experts_for_routing_replay(
            [rollout_data["rollout_routed_experts"][sample]],
            [rollout_data["tokens"][sample]],
            num_experts=args.num_experts,
            data_pad_size_multiplier=args.data_pad_size_multiplier,
            sequence_parallel=args.sequence_parallel,
            allgather_cp=args.allgather_cp,
        )
        mask = cases.replay_row_mask(
            [local_lengths[sample]],
            tp_size,
            tp_rank,
            args.sequence_parallel,
            args.data_pad_size_multiplier,
        )
        for layer, replay in enumerate(RoutingReplay.all_routing_replays):
            recorded = replay.top_indices_list[micro]
            parts.append(
                cases.routing_agreement(
                    routed[:, layer].cpu().tolist(), recorded.cpu().tolist(), mask
                )
            )
    RoutingReplay.clear_all()
    return scored["log_probs"], parts


# --------------------------------------------------------------------------- trainer


def release_cached_memory():
    """Return the caching allocator's free blocks to the driver.

    NCCL allocates its communicator buffers with cudaMalloc, outside PyTorch's allocator. The
    weight export and the old-logprob pass leave several GiB reserved but unused, and the
    first gradient-norm all-reduce of the step then failed with a CUDA out-of-memory.
    """
    import gc

    import torch

    gc.collect()
    torch.cuda.empty_cache()


def memory_mark(marks, phase):
    """Peak allocated and reserved GiB since the last mark, and the device's free GiB."""
    import torch

    free, _total = torch.cuda.mem_get_info()
    gib = 1 << 30
    marks[phase] = {
        "peak_allocated": torch.cuda.max_memory_allocated() / gib,
        "peak_reserved": torch.cuda.max_memory_reserved() / gib,
        "free": free / gib,
    }
    print(f"memory {phase}: {marks[phase]}", flush=True)
    torch.cuda.reset_peak_memory_stats()


class PrepareGradsOnce:
    """Unscale FP16 gradients once per step.

    With dynamic loss scaling VIME's ``train_one_step`` calls ``optimizer.prepare_grads()``
    to check for overflow, then ``optimizer.step()``, whose Megatron implementation calls
    ``prepare_grads()`` again. The second call unscales the gradients a second time and
    updates the loss scaler twice per step: on B200 the applied gradient was the true one
    divided by the loss scale (grad norm ~2e-5 against ~0.7 in BF16), so Adam's epsilon
    swamped it. Within one step this wrapper returns the first call's result instead.
    BF16 never takes that path (VIME checks for NaN there and steps directly).
    """

    def __init__(self, optimizer):
        self.optimizer = optimizer
        self.original = optimizer.prepare_grads
        self.calls = 0
        self.flag = None

    def __call__(self):
        self.calls += 1
        if self.calls == 1:
            self.flag = self.original()
        return self.flag

    def __enter__(self):
        self.calls, self.flag = 0, None
        self.optimizer.prepare_grads = self
        return self

    def __exit__(self, *exc):
        self.optimizer.prepare_grads = self.original
        return False


# Transformer Engine's tensor table holds 20321 NVTETensors; one multi_tensor call must
# stay below it.
MULTI_TENSOR_LIMIT = 8192


def install_chunked_grad_clipping(limit=MULTI_TENSOR_LIMIT):
    """Clip gradients in chunks that fit Transformer Engine's tensor table.

    Megatron's ``clip_grad_by_total_norm_fp32`` scales every gradient in one
    ``multi_tensor_scale`` call over ``[grads, grads]``. With the stock layout's grouped
    experts each rank holds more than 10k gradient tensors, so the first step whose grad
    norm passed ``clip_grad`` failed with "Maximum number of tensors reached: 20321". The
    norm itself (one list) fits. Scaling is per tensor, so chunking gives the same bits.
    """
    from megatron.core.optimizer import clip_grads

    applier = clip_grads.multi_tensor_applier
    if getattr(applier, "chunked", False):
        return applier

    def chunked(op, noop_flag, tensor_lists, *args):
        if op is not clip_grads.multi_tensor_scale_impl:
            return applier(op, noop_flag, tensor_lists, *args)
        step = max(1, limit // len(tensor_lists))
        for start in range(0, len(tensor_lists[0]), step):
            applier(op, noop_flag, [part[start : start + step] for part in tensor_lists], *args)
        return None

    chunked.chunked = True
    clip_grads.multi_tensor_applier = chunked
    return chunked


def merge_memory(per_rank):
    """Worst case over ranks: the largest peaks and the smallest free memory per phase."""
    merged = {}
    for marks in per_rank:
        for phase, mark in marks.items():
            into = merged.setdefault(phase, dict(mark))
            for key in ("peak_allocated", "peak_reserved"):
                into[key] = max(into[key], mark[key])
            into["free"] = min(into["free"], mark["free"])
    return merged


def _gather_on_zero(value):
    import torch.distributed as dist

    out = [None] * dist.get_world_size()
    dist.all_gather_object(out, value)
    return out


def trainer_rank(rank, options, staging):
    import torch
    import torch.distributed as dist

    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE="4")
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method=f"file://{staging}/rendezvous",
        rank=rank,
        world_size=4,
        timeout=timedelta(minutes=90),
        device_id=torch.device("cuda", rank),
    )
    try:
        Trainer(rank, options).run()
        dist.barrier()
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(3)
    finally:
        dist.destroy_process_group()


class Trainer:
    def __init__(self, rank, options):
        self.rank, self.options = rank, options
        self.arm = cases.ARMS[options["arm"]]
        self.strict = self.arm["path"] == "strict"
        self.out = Path(options["out"])

    # ---- setup
    def build(self):
        import torch
        from megatron.core import mpu
        from megatron.core.distributed import finalize_model_grads
        from megatron.core.utils import get_model_config

        from rl_engine.integrations.orchestrators.vime.providers.qwen3_next_vime_runtime import (
            create_actor,
        )

        layout = actor_layout(1, STRICT_ARM if self.strict else "native")
        policy = cases.arm_policy(self.options["arm"])
        fp16 = self.arm["dtype"] == "float16"
        if fp16:
            # VIME skips an overflowed FP16 step only on this path; the other path asserts.
            policy["check_for_nan_in_loss_and_grad"] = False
            # Megatron's dynamic scaler starts at 2**32 and halves only after repeated
            # overflows, so the B200 gate skipped every update; start at PyTorch's 2**16.
            policy["initial_loss_scale"] = FP16_INITIAL_LOSS_SCALE
            # Megatron turns on FP32 gradient accumulation and all-reduce by itself only for
            # BF16; FP16 gradients then reach the precision-aware optimizer, whose clipping
            # accepts FP32 or BF16 only. With it the FP16 arm differs from s0 in dtype only.
            policy["accumulate_allreduce_grads_in_fp32"] = True
        install_chunked_grad_clipping()
        self.forward_only = self.options["forward_only"]
        self.args, self.model, self.optimizer, self.scheduler = create_actor(
            self.options["checkpoint"],
            training=not self.forward_only,
            ep=layout["ep"],
            providers=self.strict,
            seq_length=cases.MAX_MODEL_LEN,
            tp=layout["tp"],
            policy=policy,
            fp16=fp16,
        )
        self.layout = layout
        self.dp_rank = mpu.get_data_parallel_rank()
        self.dp_size = mpu.get_data_parallel_world_size()
        self.tp_rank = mpu.get_tensor_model_parallel_rank()
        if self.dp_size != layout["dp"]:
            raise RuntimeError(f"Expected data parallel {layout['dp']}, got {self.dp_size}")
        if not self.forward_only:
            for chunk in self.model:
                chunk.train()
                config = get_model_config(chunk)
                config.grad_scale_func = self.optimizer.scale_loss
                config.finalize_model_grads_func = finalize_model_grads
                config.timers = None
        if self.arm["r3"]:
            install_vime_routing_replay(self.model)
        if self.strict:
            from rl_engine.integrations.orchestrators.vime.providers.qwen3_next_vime import (
                install_vime_gdn_weight_hooks,
            )

            install_vime_gdn_weight_hooks()
        self.device = torch.cuda.current_device()
        cap = os.environ.get("MITIGATION_MEMORY_CAP_GIB")
        if cap:  # fit check: make a B200 trainer GPU as small as an H100
            total = torch.cuda.get_device_properties(self.device).total_memory
            torch.cuda.set_per_process_memory_fraction(float(cap) * (1 << 30) / total)

    def connect_client(self):
        """The rollout side alone: forward-only runs never send weights.

        With recorded replies there is no engine to talk to.
        """
        self.client = None
        if self.rank == 0:
            if self.options["replays"]:
                self.client = ReplayClient(self.options["replays"])
            else:
                self.client = RolloutClient(
                    self.options["socket"], bytes.fromhex(self.options["authkey"]), 3600
                )

    def connect(self):
        from vllm.distributed.weight_transfer.nccl_engine import (
            NCCLTrainerInitInfo,
            NCCLTrainerWeightTransferEngine,
        )

        sender = self.rank == 0
        self.client = None
        if sender:
            self.client = RolloutClient(
                self.options["socket"], bytes.fromhex(self.options["authkey"]), 3600
            )
        self.source = make_weight_source(self.args, self.model, sender)
        self.sync_engine = NCCLTrainerWeightTransferEngine.trainer_init(
            NCCLTrainerInitInfo(
                master_address="127.0.0.1",
                master_port=self.options["nccl_port"],
                world_size=5,
                rank=self.rank,
            ),
            client=self.client,
            source=self.source,
        )

    def sync(self):
        import torch
        import torch.distributed as dist

        dist.barrier()
        torch.cuda.synchronize()
        start = time.perf_counter()
        self.sync_engine.send_weights()
        dist.barrier()
        seconds = time.perf_counter() - start
        release_cached_memory()
        return seconds

    def sync_identity(self):
        """Sending the unchanged weights must leave every engine parameter bit-identical."""
        before = self.client.call("fingerprint") if self.client else None
        seconds = self.sync()
        if not self.client:
            return None
        after = self.client.call("fingerprint")
        changed = sorted(
            f"rank{rank}:{name}"
            for rank, (old, new) in enumerate(zip(before, after, strict=True))
            for name in old
            if old[name] != new.get(name)
        )
        return {
            "parameters_per_rank": [len(item) for item in before],
            "changed": changed[:50],
            "changed_count": len(changed),
            "identical": not changed,
            "seconds": seconds,
        }

    # ---- one step
    def rollout(self, step, questions):
        requests = rollout_requests(self.prompts, self.options["seed"], step, questions)
        reply = self.client.call("generate", generate_payload(requests))
        raw = []
        for request, result in zip(requests, reply["results"], strict=True):
            text = self.tokenizer.decode(result["tokens"], skip_special_tokens=True)
            raw.append(
                cases.gsm8k_reward(
                    text, self.qa[request["question"]]["answer"], result["finish_reason"]
                )
            )
        return {
            "requests": requests,
            "results": reply["results"],
            "rollout_s": reply["seconds"],
            "raw_rewards": raw,
            "rewards": cases.group_normalized(raw),
        }

    def local_data(self, payload):
        import torch

        partition = cases.dp_partition(len(payload["requests"]), self.dp_size)[self.dp_rank]
        tokens, rollout_lp, lengths, responses, routed = [], [], [], [], []
        for i in partition:
            prompt = payload["requests"][i]["prompt"]
            result = payload["results"][i]
            row = prompt + result["tokens"]
            tokens.append(torch.tensor(row, device=self.device, dtype=torch.long))
            side = "provider_logprobs" if self.strict else "vllm_logprobs"
            rollout_lp.append(torch.tensor(result[side], device=self.device, dtype=torch.float32))
            lengths.append(len(row))
            responses.append(len(result["tokens"]))
            if self.arm["r3"]:
                routed.append(torch.from_numpy(result["routed_experts"].astype("int32")))
        data = {
            "tokens": tokens,
            "total_lengths": lengths,
            "response_lengths": responses,
            "loss_masks": [torch.ones(n, device=self.device, dtype=torch.int) for n in responses],
            "rollout_mask_sums": torch.tensor(
                [float(n) for n in responses], device=self.device, dtype=torch.float32
            ),
            "rollout_log_probs": rollout_lp,
            "rewards": [payload["rewards"][i] for i in partition],
            "raw_reward": list(payload["raw_rewards"]),
            "partition": partition,
            "micro_batch_indices": [[i] for i in range(len(partition))],
            "num_microbatches": [len(partition)],
            "global_batch_sizes": [len(payload["requests"])],
        }
        if self.arm["r3"]:
            data["rollout_routed_experts"] = routed
        return data

    def step(self, step, questions):
        import torch
        import torch.distributed as dist
        from vime.backends.megatron_utils.data import get_data_iterator
        from vime.backends.megatron_utils.loss import (
            compute_advantages_and_returns,
            get_log_probs_and_entropy,
        )
        from vime.backends.megatron_utils.model import forward_only, train_one_step

        timings = {}
        payload = [self.rollout(step, questions) if self.rank == 0 else None]
        dist.broadcast_object_list(payload, src=0)
        payload = payload[0]
        timings["rollout_s"] = payload["rollout_s"]
        data = self.local_data(payload)
        iterator = get_data_iterator(data)
        micro = data["num_microbatches"]
        record_extra = {}
        memory = {}
        memory_mark(memory, "before_step")

        torch.cuda.synchronize()
        start = time.perf_counter()
        if self.arm["r3"]:
            from vime.utils.routing_replay import RoutingReplay

            if self.forward_only or step % cases.DIAGNOSTIC_EVERY == 0:
                no_replay, parts = routing_diagnostic(
                    self.args, self.model, iterator, micro, data, data["total_lengths"]
                )
                record_extra["no_replay_logprobs"] = self._gather_logprobs(no_replay, data)
                record_extra["routing_parts"] = _gather_on_zero(parts)
            fill_routing_replay(self.args, self.model, iterator, micro, data)
            os.environ["ROUTING_REPLAY_STAGE"] = "replay_forward"
        scored = forward_only(get_log_probs_and_entropy, self.args, self.model, iterator, micro)
        if self.arm["r3"]:
            RoutingReplay.clear_all_forward()
        torch.cuda.synchronize()
        timings["old_logprob_s"] = time.perf_counter() - start
        memory_mark(memory, "old_logprob")
        release_cached_memory()
        data["log_probs"] = scored["log_probs"]
        trainer_lp = self._gather_logprobs(scored["log_probs"], data)
        if self.forward_only:
            # The weights never change, so every step scores the base checkpoint again on a
            # new rollout: no advantages, backward, optimizer step or weight sync.
            if self.arm["r3"]:
                # A training step ends with this; without it the rows filled for this step
                # stay in every router and the next step's routing diagnostic reads them.
                RoutingReplay.clear_all()
            record_extra["memory_gib"] = merge_memory(_gather_on_zero(memory))
            if self.rank != 0:
                return None
            return self._record(
                step, questions, payload, trainer_lp, [], None, timings, record_extra
            )
        compute_advantages_and_returns(self.args, data)

        if self.arm["r3"]:
            os.environ["ROUTING_REPLAY_STAGE"] = "replay_backward"
        optimizer_s = []
        original = self.optimizer.step

        def timed(*a, **k):
            torch.cuda.synchronize()
            memory_mark(memory, "forward_backward")
            release_cached_memory()
            begin = time.perf_counter()
            result = original(*a, **k)
            torch.cuda.synchronize()
            optimizer_s.append(time.perf_counter() - begin)
            return result

        self.optimizer.step = timed
        once = PrepareGradsOnce(self.optimizer) if self.arm["dtype"] == "float16" else None
        for part in iterator:
            part.reset()
        dist.barrier()
        start = time.perf_counter()
        try:
            with once or contextlib.nullcontext():
                loss, grad_norm = train_one_step(
                    self.args,
                    rollout_id=step,
                    step_id=0,
                    data_iterator=iterator,
                    model=self.model,
                    optimizer=self.optimizer,
                    opt_param_scheduler=self.scheduler,
                    num_microbatches=micro[0],
                    step_global_batch_size=data["global_batch_sizes"][0],
                )
        finally:
            self.optimizer.step = original
        torch.cuda.synchronize()
        timings["train_s"] = time.perf_counter() - start
        memory_mark(memory, "optimizer")
        timings["optimizer_s"] = optimizer_s[0] if optimizer_s else None
        if self.arm["r3"]:
            consumed = [
                replay.forward_index == len(replay.top_indices_list)
                for replay in RoutingReplay.all_routing_replays
            ]
            if not all(consumed):
                raise RuntimeError("A routing replay was not consumed by the training forward")
            RoutingReplay.clear_all()
        timings["sync_s"] = self.sync()
        memory_mark(memory, "weight_sync")
        loss = {key: float(value) for key, value in (loss or {}).items()}
        losses = _gather_on_zero(loss)
        record_extra["memory_gib"] = merge_memory(_gather_on_zero(memory))
        if self.arm["dtype"] == "float16":
            record_extra["loss_scale"] = float(self.optimizer.get_loss_scale())
            record_extra["prepare_grads_calls"] = once.calls
        if self.rank != 0:
            return None
        return self._record(
            step, questions, payload, trainer_lp, losses, grad_norm, timings, record_extra
        )

    def _gather_logprobs(self, values, data):
        """Per-sample trainer logprobs from every data-parallel replica, on rank 0."""
        mine = {}
        if self.tp_rank == 0:
            for index, value in zip(data["partition"], values, strict=True):
                mine[index] = value.float().cpu().tolist()
        merged = {}
        for part in _gather_on_zero(mine):
            for index, value in part.items():
                if index in merged and merged[index] != value:
                    raise RuntimeError(f"Two replicas scored sample {index} differently")
                merged[index] = value
        return merged

    def _record(self, step, questions, payload, trainer_lp, losses, grad_norm, timings, extra):
        import math

        count = len(payload["requests"])
        if sorted(trainer_lp) != list(range(count)):
            raise RuntimeError("Trainer logprobs are missing samples")
        side = "provider_logprobs" if self.strict else "vllm_logprobs"
        rollout = [payload["results"][i][side] for i in range(count)]
        trainer = [trainer_lp[i] for i in range(count)]
        gap = cases.gap_metrics(rollout, trainer)
        loss = next((item for item in losses if item), {})
        norm = float(grad_norm) if grad_norm is not None else None
        record = {
            "step": step,
            "questions": questions,
            "reward_mean": sum(payload["raw_rewards"]) / count,
            "mixed_group_fraction": cases.mixed_group_fraction(payload["raw_rewards"]),
            "response_tokens_mean": sum(len(r["tokens"]) for r in payload["results"]) / count,
            "truncated_fraction": sum(r["finish_reason"] != "stop" for r in payload["results"])
            / count,
            "grad_norm": norm,
            "update_skipped": (
                None if self.forward_only else norm is None or not math.isfinite(norm)
            ),
            "vime_loss": loss,
            "gap": gap,
            "timings": timings,
            "memory_gib": extra["memory_gib"],
            **{
                name: extra[name] for name in ("loss_scale", "prepare_grads_calls") if name in extra
            },
        }
        if self.strict:
            record["strict_vllm_sampler_vs_provider"] = cases.gap_metrics(
                [payload["results"][i]["vllm_logprobs"] for i in range(count)], rollout
            )
        if "no_replay_logprobs" in extra:
            no_replay = [extra["no_replay_logprobs"][i] for i in range(count)]
            record["r3_no_replay_gap"] = cases.gap_metrics(rollout, no_replay)
            record["r3_routing_agreement"] = cases.merge_agreement(
                [part for rank_parts in extra["routing_parts"] for part in rank_parts]
            )
        tensors = {
            "rollout_logprobs": rollout,
            "trainer_logprobs": trainer,
            "tokens": [payload["results"][i]["tokens"] for i in range(count)],
            "raw_rewards": payload["raw_rewards"],
        }
        path = self.out / "steps" / f"step-{step:04d}.json"
        path.write_text(json.dumps(record))
        (self.out / "tokens" / f"step-{step:04d}.json").write_text(json.dumps(tensors))
        return record

    # ---- loop
    def run(self):
        import torch.distributed as dist

        self.build()
        if self.forward_only:
            self.connect_client()
        else:
            self.connect()
        state = [None]
        if self.rank == 0:
            self.tokenizer, self.qa, self.prompts, schedule = prepare_prompts(
                self.options["checkpoint"],
                self.options["qa"],
                self.options["pool"],
                self.options["steps"],
                self.options["seed"],
            )
            state = [schedule]
        if not self.forward_only:
            identity = self.sync_identity()
            if self.rank == 0:
                (self.out / "sync-identity.json").write_text(json.dumps(identity, indent=2))
                # FP16: the engine keeps some parameters (e.g. GDN A_log) in FP32 cast from the
                # BF16 checkpoint, while the FP16 actor sends them rounded to FP16; recorded
                # only.
                if not identity["identical"] and self.arm["dtype"] != "float16":
                    raise RuntimeError(
                        f"Weight sync changed engine parameters: {identity['changed'][:5]}"
                    )
        dist.broadcast_object_list(state, src=0)
        schedule = state[0]
        for step, questions in enumerate(schedule):
            if (self.out / "steps" / f"step-{step:04d}.json").exists():
                raise RuntimeError("Step records already exist; a run never resumes")
            start = time.perf_counter()
            record = self.step(step, questions)
            if self.rank == 0:
                record["timings"]["step_s"] = time.perf_counter() - start
                (self.out / "steps" / f"step-{step:04d}.json").write_text(json.dumps(record))
                print(
                    f"step {step}: reward {record['reward_mean']:.3f} "
                    f"|d| {record['gap']['abs_delta']['mean']:.3e} "
                    f"bitwise {record['gap']['bitwise_equal_fraction']:.3f} "
                    f"grad {record['grad_norm']} {record['timings']['step_s']:.1f}s",
                    flush=True,
                )
                if (
                    self.strict
                    and self.options["require_zero_gap"]
                    and record["gap"]["bitwise_equal_fraction"] != 1.0
                ):
                    raise RuntimeError(f"Strict step {step}: rollout and trainer logprobs differ")
        if self.rank == 0:
            self.client.call("shutdown")


def trainer_main(args):
    import torch.multiprocessing as mp

    manifest, _identity = bench.load_run(args.run)
    out = Path(args.out).resolve()
    staging = out / "trainer-ranks"
    staging.mkdir(parents=True, exist_ok=False)
    options = {
        "arm": args.arm,
        "checkpoint": manifest["checkpoint"],
        "out": str(out),
        "qa": str(Path(args.qa).resolve()),
        "pool": str(Path(args.pool).resolve()),
        "steps": args.steps,
        "seed": args.seed,
        "socket": args.socket,
        "authkey": os.environ.pop("MITIGATION_AUTHKEY"),
        "nccl_port": args.nccl_port,
        "require_zero_gap": args.require_zero_gap,
        "forward_only": args.forward_only,
        "replays": str(Path(args.replays).resolve()) if args.replays else None,
    }
    mp.spawn(trainer_rank, args=(options, str(staging)), nprocs=4, join=True)
    return 0


# --------------------------------------------------------------------------- prefilter


def prefilter_main(args):
    """Base-weight pass over every question: keep those with mixed outcomes."""
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    manifest, _identity = bench.load_run(args.run)
    tokenizer = AutoTokenizer.from_pretrained(manifest["checkpoint"])
    qa = cases.qa_records(Path(args.qa).read_text().splitlines())
    arguments = stock_engine_arguments(manifest, "bfloat16", False)
    arguments.pop("weight_transfer_config")
    engine = LLM(**arguments)
    prompts, params = [], []
    for row in qa:
        ids = chat_prompt_ids(tokenizer, row["question"])
        for sample in range(cases.PREFILTER_SAMPLES):
            prompts.append({"prompt_token_ids": ids})
            params.append(
                SamplingParams(
                    temperature=1.0,
                    top_p=1.0,
                    top_k=-1,
                    seed=cases.sample_seed(args.seed + 7919, row["index"], 0, sample),
                    max_tokens=cases.MAX_RESPONSE_TOKENS,
                    stop_token_ids=list(STOP_TOKEN_IDS),
                    detokenize=False,
                )
            )
    start = time.perf_counter()
    outputs = engine.generate(prompts, params, use_tqdm=False)
    seconds = time.perf_counter() - start
    engine.llm_engine.engine_core.shutdown()
    counts, lengths, truncated = {}, [], 0
    per = cases.PREFILTER_SAMPLES
    for position, row in enumerate(qa):
        correct = 0
        for output in outputs[position * per : (position + 1) * per]:
            completion = output.outputs[0]
            text = tokenizer.decode(list(completion.token_ids), skip_special_tokens=True)
            correct += cases.gsm8k_reward(text, row["answer"], completion.finish_reason) == 1.0
            lengths.append(len(completion.token_ids))
            truncated += completion.finish_reason != "stop"
        counts[row["index"]] = correct
    pool = cases.prefilter_keep(counts)
    record = {
        "samples_per_question": cases.PREFILTER_SAMPLES,
        "questions": len(qa),
        "pool": pool,
        "pool_size": len(pool),
        "all_correct": sum(c == cases.PREFILTER_SAMPLES for c in counts.values()),
        "all_wrong": sum(c == 0 for c in counts.values()),
        "accuracy": sum(counts.values()) / (len(qa) * cases.PREFILTER_SAMPLES),
        "response_tokens_mean": sum(lengths) / len(lengths),
        "truncated_fraction": truncated / len(lengths),
        "seconds": seconds,
        "correct_counts": counts,
        "qa_sha256": hashlib.sha256(Path(args.qa).read_bytes()).hexdigest(),
    }
    Path(args.out, "pool.json").write_text(json.dumps(record, indent=2))
    print(json.dumps({k: v for k, v in record.items() if k not in ("pool", "correct_counts")}))
    return 0


# --------------------------------------------------------------------------- orchestration


def _free_port():
    with socket.socket() as handle:
        handle.bind(("127.0.0.1", 0))
        return handle.getsockname()[1]


def _environment(base, arm, gpus):
    path = arm["path"]
    env = arm_environment(base, STRICT_ARM if path == "strict" else "native_graph")
    env["CUDA_VISIBLE_DEVICES"] = gpus
    return env


def rollout_environment(base, arm, gpus=ROLLOUT_GPUS):
    """The rollout engine's environment.

    With AOT compile on, vLLM points every tensor-parallel rank of a node at one shared
    ``{hash}/inductor_cache``; on B200 one rank's autotune then failed to load a kernel
    another rank was writing ("CUDA driver error: file not found"), on local disk as well
    as on NFS. Without AOT compile each rank caches under its own ``rank_i_j`` directory.

    Per-rank caches alone did not stop it: the error comes from Inductor's static CUDA
    launcher, which loads each Triton kernel's cubin back from a file path, and a rank
    found that file gone. With the launcher off, Triton loads the kernel from memory. Both
    settings change how kernels are compiled and loaded, not which kernels run.

    The strict engine keeps its certified environment: batch-invariant mode already turns
    AOT compile off in its workers, and its gates passed.
    """
    env = _environment(base, arm, gpus)
    if arm["path"] != "strict":
        env["VLLM_USE_AOT_COMPILE"] = "0"
        env["TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER"] = "0"
    return env


def stop_process_group(process, grace=30):
    """SIGTERM, then SIGKILL, to the process group ``process`` leads, until it is gone."""
    import signal

    def group_alive():
        process.poll()  # reap the leader, so a zombie does not count
        try:
            os.killpg(process.pid, 0)
        except ProcessLookupError:
            return False
        return True

    for sig in (signal.SIGTERM, signal.SIGKILL):
        if not group_alive():
            break
        os.killpg(process.pid, sig)
        deadline = time.time() + grace
        while time.time() < deadline and group_alive():
            time.sleep(0.5)
    process.wait()


def engine_nccl_settings():
    """The NCCL settings vLLM's batch-invariant mode puts into the strict engine's workers.

    The weight-transfer communicator joins trainer rank 0 with those workers, and NCCL hangs
    when the ranks of one communicator disagree on protocol, algorithm or channel count (the
    strict gate's first sync hung for the full 90-minute timeout). The strict trainer runs
    with the same NCCL settings; its numerics use no NCCL reduction, which the zero-gap
    gate checks.
    """
    from unittest import mock

    from vllm.model_executor.determinism.batch_invariant import override_envs_for_invariance

    with mock.patch.dict(os.environ, {}, clear=True):
        override_envs_for_invariance()
        return {name: value for name, value in os.environ.items() if name.startswith("NCCL_")}


def write_report(args, out, sock, arm, manifest, identity, code, started):
    """report.json from the step records; the exit status of the run."""
    steps = [json.loads(path.read_text()) for path in sorted((out / "steps").glob("step-*.json"))]
    report = {
        "schema_version": 1,
        "scope": "qwen3_next_mitigation",
        "arm": args.arm,
        "arm_settings": {**arm, "policy": cases.arm_policy(args.arm)},
        "seed": args.seed,
        "steps_requested": args.steps,
        "steps_completed": len(steps),
        "trainer_exit": code,
        "wall_s": time.time() - started,
        "rl_kernel_commit": manifest["source_commit"],
        "source_tree": manifest["source_tree"],
        "l2_run_id": manifest["run_id"],
        "identity_sha256": hashlib.sha256(
            json.dumps(identity, sort_keys=True).encode()
        ).hexdigest(),
        "layout": {
            "trainer": (
                actor_layout(1, STRICT_ARM) if arm["path"] == "strict" else STOCK_VIME_LAYOUT
            ),
            "trainer_gpus": FORWARD_ONLY_GPUS if args.forward_only else TRAIN_GPUS,
            "rollout_gpus": FORWARD_ONLY_GPUS if args.forward_only else ROLLOUT_GPUS,
            "engine_and_trainer": "one after the other" if args.forward_only else "side by side",
            "rollout_tp": 4,
        },
        "protocol": {
            "prompts_per_step": cases.PROMPTS_PER_STEP,
            "samples_per_prompt": cases.SAMPLES_PER_PROMPT,
            "max_response_tokens": cases.MAX_RESPONSE_TOKENS,
            "temperature": 1.0,
            "optimizer_steps_per_rollout": 0 if args.forward_only else 1,
            "forward_only": args.forward_only,
            "pool_sha256": hashlib.sha256(Path(args.pool).read_bytes()).hexdigest(),
            "qa_sha256": hashlib.sha256(Path(args.qa).read_bytes()).hexdigest(),
        },
        "sync_identity": (
            json.loads((out / "sync-identity.json").read_text())
            if (out / "sync-identity.json").exists()
            else None
        ),
        "stability": cases.stability_summary(steps) if steps else None,
        "steps": steps,
    }
    ready = Path(sock + ".ready")
    if ready.exists():
        report["rollout_engine"] = json.loads(ready.read_text())
        ready.unlink()
    (out / "report.json").write_text(json.dumps(report, indent=2))
    return 0 if code == 0 and len(steps) == args.steps else 1


def orchestrate(args):
    from qwen3_next_run import stage_environment

    out = Path(args.out).resolve()
    manifest, identity = bench.load_run(args.run)
    if manifest["topology"]["ep"] != 1:
        raise SystemExit("The strict actor trains only on an EP1 l2 run")
    arm = cases.ARMS[args.arm]
    if (out / "report.json").exists() or (out / "steps").exists():
        raise SystemExit(f"--out {out} already holds a run")
    for directory in ("steps", "tokens", "logs"):
        (out / directory).mkdir(parents=True)
    base = stage_environment(manifest, out, "mitigation")
    script = Path(manifest["source"]) / "benchmarks/models/qwen3_next/qwen3_next_mitigation.py"
    sock = str(Path(os.environ.get("TMPDIR", "/tmp")) / f"mit-{secrets.token_hex(4)}.sock")
    key = secrets.token_hex(32)
    port = _free_port()
    common = ["--run", str(Path(args.run).resolve()), "--out", str(out), "--arm", args.arm]
    common += ["--socket", sock, "--seed", str(args.seed)]
    rollout_env = rollout_environment(base, arm)
    trainer_env = _environment(base, arm, TRAIN_GPUS)
    if not arm["path"] == "strict":
        # The stock actor arm keeps CUDA_DEVICE_MAX_CONNECTIONS (Megatron TP > 1 needs it).
        trainer_env = arm_environment(base, "native")
        trainer_env["CUDA_VISIBLE_DEVICES"] = TRAIN_GPUS
    else:
        trainer_env.update(engine_nccl_settings())
    if arm["r3"]:
        trainer_env["ENABLE_ROUTING_REPLAY"] = "1"
        trainer_env["ROUTING_REPLAY_STAGE"] = "fallthrough"
    # Megatron's torch.compile'd fusions (bias SwiGLU) hit the same missing-cubin failure as
    # the stock engine (see rollout_environment); every trainer loads kernels from memory.
    trainer_env["TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER"] = "0"
    rollout_env["MITIGATION_AUTHKEY"] = trainer_env["MITIGATION_AUTHKEY"] = key
    started = time.time()
    with (
        (out / "logs" / "rollout.log").open("w") as rlog,
        (out / "logs" / "trainer.log").open("w") as tlog,
    ):
        # Each side in its own process group: killing only the parent would leave vLLM's
        # engine core and workers (or the spawned trainer ranks) holding the GPUs.
        rollout = subprocess.Popen(
            [manifest["python"], str(script), "rollout-server", *common],
            cwd=manifest["source"],
            env=rollout_env,
            stdout=rlog,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        trainer = subprocess.Popen(
            [
                manifest["python"],
                str(script),
                "trainer",
                *common,
                "--qa",
                str(Path(args.qa).resolve()),
                "--pool",
                str(Path(args.pool).resolve()),
                "--steps",
                str(args.steps),
                "--nccl-port",
                str(port),
                *(["--require-zero-gap"] if args.require_zero_gap else []),
            ],
            cwd=manifest["source"],
            env=trainer_env,
            stdout=tlog,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            while True:
                code = trainer.poll()
                if code is not None:
                    break
                if rollout.poll() not in (None, 0):
                    code = "rollout server failed"
                    break
                ready = Path(sock + ".ready").exists()
                if not ready and time.time() - started > ENGINE_STARTUP_LIMIT_S:
                    code = "rollout engine did not start"
                    break
                time.sleep(10)
            if code == 0:  # the trainer sent shutdown; let the engine exit on its own
                try:
                    rollout.wait(timeout=600)
                except subprocess.TimeoutExpired:
                    pass
        finally:
            for process in (trainer, rollout):
                stop_process_group(process)
    return write_report(args, out, sock, arm, manifest, identity, code, started)


# --------------------------------------------------------------------------- forward only


def record_main(args):
    """Record every step's rollout from the running engine, then stop it."""
    out = Path(args.out).resolve()
    key = bytes.fromhex(os.environ.pop("MITIGATION_AUTHKEY"))
    _tokenizer, _qa, prompts, schedule = prepare_prompts(
        bench.load_run(args.run)[0]["checkpoint"], args.qa, args.pool, args.steps, args.seed
    )
    client = RolloutClient(args.socket, key, ENGINE_STARTUP_LIMIT_S)
    record_replies(client, prompts, args.seed, schedule, args.replays or out / "replays")
    client.call("shutdown")
    return 0


def _watch(processes, ready, started, finished):
    """Poll until ``finished`` exits (its code) or a watched process or the start-up limit fails."""
    while True:
        code = finished.poll()
        if code is not None:
            return code
        for process, name in processes:
            if process.poll() not in (None, 0):
                return f"{name} failed"
        if ready is not None and not Path(ready).exists():
            if time.time() - started > ENGINE_STARTUP_LIMIT_S:
                return "rollout engine did not start"
        time.sleep(10)


def orchestrate_forward_only(args):
    """Forward-only run in two phases on one 4-GPU node: record rollouts, then score them."""
    from qwen3_next_run import stage_environment

    out = Path(args.out).resolve()
    manifest, identity = bench.load_run(args.run)
    if manifest["topology"]["ep"] != 1:
        raise SystemExit("The strict actor runs only on an EP1 l2 run")
    arm = cases.ARMS[args.arm]
    if (out / "report.json").exists() or (out / "steps").exists():
        raise SystemExit(f"--out {out} already holds a run")
    for directory in ("steps", "tokens", "logs", "replays"):
        (out / directory).mkdir(parents=True)
    base = stage_environment(manifest, out, "mitigation")
    script = Path(manifest["source"]) / "benchmarks/models/qwen3_next/qwen3_next_mitigation.py"
    sock = str(Path(os.environ.get("TMPDIR", "/tmp")) / f"mit-{secrets.token_hex(4)}.sock")
    key = secrets.token_hex(32)
    replays = out / "replays"
    common = ["--run", str(Path(args.run).resolve()), "--out", str(out), "--arm", args.arm]
    common += ["--seed", str(args.seed), "--replays", str(replays)]
    data = ["--qa", str(Path(args.qa).resolve()), "--pool", str(Path(args.pool).resolve())]
    started = time.time()

    # Phase 1: the engine alone on the node's GPUs, and a CPU driver that records its replies.
    rollout_env = rollout_environment(base, arm, FORWARD_ONLY_GPUS)
    record_env = dict(base, CUDA_VISIBLE_DEVICES="")
    rollout_env["MITIGATION_AUTHKEY"] = record_env["MITIGATION_AUTHKEY"] = key
    with (
        (out / "logs" / "rollout.log").open("w") as rlog,
        (out / "logs" / "record.log").open("w") as clog,
    ):
        rollout = subprocess.Popen(
            [manifest["python"], str(script), "rollout-server", *common, "--socket", sock],
            cwd=manifest["source"],
            env=rollout_env,
            stdout=rlog,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        record = subprocess.Popen(
            [
                manifest["python"],
                str(script),
                "record",
                *common,
                "--socket",
                sock,
                *data,
                "--steps",
                str(args.steps),
            ],
            cwd=manifest["source"],
            env=record_env,
            stdout=clog,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            code = _watch([(rollout, "rollout server")], sock + ".ready", started, record)
            if code == 0:  # the driver sent shutdown; let the engine exit on its own
                try:
                    rollout.wait(timeout=600)
                except subprocess.TimeoutExpired:
                    pass
        finally:
            for process in (record, rollout):
                stop_process_group(process)
    if code == 0:
        # Phase 2: the engine is gone; the trainer scores the recorded replies on the same GPUs.
        trainer_env = (
            _environment(base, arm, FORWARD_ONLY_GPUS)
            if arm["path"] == "strict"
            else dict(arm_environment(base, "native"), CUDA_VISIBLE_DEVICES=FORWARD_ONLY_GPUS)
        )
        if arm["path"] == "strict":
            trainer_env.update(engine_nccl_settings())
        if arm["r3"]:
            trainer_env["ENABLE_ROUTING_REPLAY"] = "1"
            trainer_env["ROUTING_REPLAY_STAGE"] = "fallthrough"
        trainer_env["TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER"] = "0"
        trainer_env["MITIGATION_AUTHKEY"] = key
        with (out / "logs" / "trainer.log").open("w") as tlog:
            trainer = subprocess.Popen(
                [
                    manifest["python"],
                    str(script),
                    "trainer",
                    *common,
                    "--socket",
                    sock,
                    *data,
                    "--steps",
                    str(args.steps),
                    "--nccl-port",
                    str(_free_port()),
                    "--forward-only",
                    *(["--require-zero-gap"] if args.require_zero_gap else []),
                ],
                cwd=manifest["source"],
                env=trainer_env,
                stdout=tlog,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                code = _watch([], None, started, trainer)
            finally:
                stop_process_group(trainer)
    return write_report(args, out, sock, arm, manifest, identity, code, started)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "role",
        choices=("run", "prefilter", "rollout-server", "trainer", "record"),
        help="what to run",
    )
    parser.add_argument("--run", type=Path, required=True, help="passed certified l2 run (EP1)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--qa", type=Path, help="GSM8K JSONL with index, question, answer")
    parser.add_argument("--pool", type=Path, help="pool.json written by prefilter")
    parser.add_argument("--arm", choices=tuple(cases.ARMS), default="s0")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--require-zero-gap", action="store_true")
    parser.add_argument(
        "--forward-only",
        action="store_true",
        help="score the base checkpoint only (rollout + old logprob): no optimizer, backward "
        "or weight sync, so a trainer GPU holds weights alone and fits 80 GB",
    )
    parser.add_argument("--replays", type=Path, help="recorded rollout replies (forward-only)")
    parser.add_argument("--socket")
    parser.add_argument("--nccl-port", type=int)
    args = parser.parse_args(argv)
    if args.role in ("run", "trainer", "record") and (args.qa is None or args.pool is None):
        parser.error("run needs --qa and --pool")
    if args.role == "prefilter" and args.qa is None:
        parser.error("prefilter needs --qa")
    if args.steps < 1:
        parser.error("--steps must be positive")
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.role == "prefilter":
        Path(args.out).mkdir(parents=True, exist_ok=True)
        return prefilter_main(args)
    if args.role == "rollout-server":
        return rollout_main(args)
    if args.role == "trainer":
        return trainer_main(args)
    if args.role == "record":
        return record_main(args)
    return orchestrate_forward_only(args) if args.forward_only else orchestrate(args)


if __name__ == "__main__":
    raise SystemExit(main())
