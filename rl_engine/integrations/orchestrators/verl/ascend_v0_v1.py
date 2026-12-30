# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""V0 -> training update -> V1 rollout validation harness for Ascend Qwen3-8B.

The default CPU/mock path uses a deterministic toy language model, the
Ascend-safe shared-memory full-state bridge, two mock rollout workers, the
versioned update coordinator and a mock vLLM-Ascend engine implementing the
weight reload and cache-fence hooks.  It never claims real NPU or vLLM-Ascend
execution.  ``device="npu"`` fails closed until a real Qwen3-8B device/model
path replaces this toy-model CPU harness.
"""

from __future__ import annotations

import copy
import hashlib
import json
import resource
import time
from pathlib import Path
from typing import Any, Mapping, Optional

import torch

from rl_engine.integrations.common.weight_update import (
    StaleCacheError,
    StaleWeightVersionError,
    VLLMWeightUpdateCacheFence,
    WeightBridgeError,
    WeightUpdateCoordinator,
)
from rl_engine.integrations.common.weights import (
    AscendSharedMemoryTensorBridge,
    TensorDescriptor,
    VLLMInProcessWeightReloadAdapter,
)
from rl_engine.integrations.engines.rollout.interface import RolloutExecutor
from rl_engine.integrations.engines.rollout.vllm.sampler import VLLMSamplerConfig
from rl_engine.integrations.engines.train.contract import (
    RolloutStageResult,
    TrainingStageResult,
)
from rl_engine.integrations.orchestrators.verl.ascend_qwen3_8b import (
    DEFAULT_CONFIG_DIR,
    PairedConfigError,
    load_profile,
    resolve_config_paths,
    validate_paired_profiles,
)

V0_V1_SCHEMA_VERSION = "rlkernel.verl.ascend.v0_v1_validation.v1"
FAULT_INJECTIONS = ("retain-old-weights", "stale-kv")


class V0V1ValidationError(RuntimeError):
    """Raised when a V0->V1 invariant fails and the harness fails closed."""


class DeterministicToyLM(torch.nn.Module):
    """Small deterministic causal LM used for CPU/mock parameter-update tests."""

    def __init__(self, vocab_size: int = 32, hidden_dim: int = 16, seed: int = 20260812):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.hidden_dim = int(hidden_dim)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            self.embedding = torch.nn.Embedding(self.vocab_size, self.hidden_dim)
            self.proj = torch.nn.Linear(self.hidden_dim, self.vocab_size, bias=False)

    def logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.proj(self.embedding(input_ids.long())).float()

    def logprobs(self, input_ids: torch.Tensor, target_ids: torch.Tensor) -> torch.Tensor:
        logits = self.logits(input_ids)
        log_probs = torch.log_softmax(logits, dim=-1)
        gathered = log_probs.gather(-1, target_ids.long().unsqueeze(-1)).squeeze(-1)
        return gathered.float()

    def greedy_generate(self, prompt_ids: torch.Tensor, max_new_tokens: int) -> list[int]:
        ids = prompt_ids.long()
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
        with torch.no_grad():
            for _ in range(int(max_new_tokens)):
                logits = self.logits(ids[:, -1:])
                next_token = int(logits[:, -1].argmax(dim=-1).item())
                next_tensor = torch.tensor(
                    [[next_token]],
                    dtype=torch.long,
                    device=ids.device,
                )
                ids = torch.cat([ids, next_tensor], dim=1)
        return [int(token) for token in ids[0].detach().cpu().tolist()]


class FakeAscendRolloutEngine:
    """Minimal vLLM-Ascend-like fake exposing reload and cache-fence hooks."""

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        device: str = "cpu",
        dtype: torch.dtype = torch.float32,
        retain_old_weights: bool = False,
        skip_kv_reset: bool = False,
        reload_failure: Optional[str] = None,
    ):
        self.device = torch.device(device)
        self.dtype = dtype
        self.model = copy.deepcopy(model).to(device=self.device, dtype=self.dtype)
        self.retain_old_weights = bool(retain_old_weights)
        self.skip_kv_reset = bool(skip_kv_reset)
        self.reload_failure = reload_failure
        self.reload_calls = 0
        self.prefix_cache_reset_count = 0
        self.kv_cache_reset_count = 0
        self.weight_cache_refresh_count = 0
        self.kv_cache_generation = 0
        self.refresh_after_last_reload = False
        self.prefix_cache: dict[str, Any] = {}
        self.kv_cache: dict[str, Any] = {}
        self.last_reload_names: tuple[str, ...] = ()

    def reload_weights(self, *, weights_iterator: Any, is_checkpoint_format: bool) -> None:
        del is_checkpoint_format
        self.reload_calls += 1
        self.refresh_after_last_reload = False
        if self.reload_failure:
            raise RuntimeError(self.reload_failure)
        weights = {
            str(name): tensor.detach().to(device=self.device, dtype=self.dtype).clone()
            for name, tensor in weights_iterator
        }
        self.last_reload_names = tuple(sorted(weights))
        expected = set(self.model.state_dict())
        if set(weights) != expected:
            missing = sorted(expected - set(weights))
            extra = sorted(set(weights) - expected)
            raise RuntimeError(
                f"mock vLLM-Ascend reload tensor set mismatch: missing={missing}, extra={extra}"
            )
        if self.retain_old_weights:
            return
        self.model.load_state_dict(weights, strict=True)

    def reset_prefix_cache(self) -> bool:
        self.prefix_cache_reset_count += 1
        self.prefix_cache.clear()
        return True

    def reset_kv_cache(self) -> bool:
        if self.skip_kv_reset:
            # Simulate a runtime that reports a successful reset while retaining
            # stale KV state so the harness can detect the retained V0 cache.
            return True
        self.kv_cache_reset_count += 1
        self.kv_cache_generation += 1
        self.kv_cache.clear()
        return True

    def refresh_weight_cache(self) -> bool:
        self.weight_cache_refresh_count += 1
        self.refresh_after_last_reload = True
        return True

    def logprobs(self, input_ids: torch.Tensor, target_ids: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            values = self.model.logprobs(
                input_ids.to(self.device),
                target_ids.to(self.device),
            )
        return values.detach().float().cpu()

    def greedy_generate(self, prompt_tokens: list[int], max_new_tokens: int) -> list[int]:
        prompt = torch.tensor(prompt_tokens, dtype=torch.long, device=self.device)
        return self.model.greedy_generate(prompt, max_new_tokens)


class _FakeSampler:
    def __init__(
        self,
        engine: FakeAscendRolloutEngine,
        prompt_tokens: list[int],
        *,
        max_new_tokens: int = 4,
    ):
        self.engine = engine
        self.prompt_tokens = list(prompt_tokens)
        self.max_new_tokens = int(max_new_tokens)

    def generate(
        self,
        prompts: Any,
        *,
        num_generations: Optional[int] = None,
        sampling_params: Optional[Mapping[str, Any]] = None,
    ) -> dict[str, Any]:
        token_ids = self.engine.greedy_generate(self.prompt_tokens, self.max_new_tokens)
        prompt_list = [prompts] if isinstance(prompts, str) else list(prompts)
        return {
            "backend": "mock-vllm-ascend",
            "num_generations": num_generations,
            "sampling_params": sampling_params,
            "prompts": prompt_list,
            "prompt_tokens": list(self.prompt_tokens),
            "token_ids": token_ids,
        }


def _npu_available() -> bool:
    try:
        npu = getattr(torch, "npu", None)
        is_available = getattr(npu, "is_available", None)
        if callable(is_available) and bool(is_available()):
            return True
        import torch_npu  # noqa: F401

        npu = getattr(torch, "npu", None)
        is_available = getattr(npu, "is_available", None)
        return bool(callable(is_available) and is_available())
    except Exception:
        return False


def _validate_harness_device_and_workers(
    device: str,
    num_rollout_workers: int,
    *,
    seed: int = 0,
) -> None:
    if device not in {"cpu", "npu"}:
        raise V0V1ValidationError(f"unsupported harness device {device!r}")
    if (
        isinstance(num_rollout_workers, bool)
        or not isinstance(num_rollout_workers, int)
        or num_rollout_workers < 1
    ):
        raise V0V1ValidationError(
            "num_rollout_workers must be a strict integer >= 1; zero or boolean workers is invalid"
        )
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise V0V1ValidationError(f"seed must be a strict integer, got {seed!r}")


def _preflight_harness_runtime(device: str) -> None:
    if device != "npu":
        return
    if not _npu_available():
        raise V0V1ValidationError(
            "device='npu' requested but Ascend NPU is not available in this process; "
            "the device-gated path fails closed on CPU hosts"
        )
    raise V0V1ValidationError(
        "device='npu' requires the real Qwen3-8B checkpoint and vLLM-Ascend/Megatron "
        "device/model path, which this mock harness does not implement; the deterministic "
        "toy model is only supported for device='cpu' validation"
    )


def _select_harness_model(
    device: str,
    *,
    seed: int,
    dtype: torch.dtype,
) -> DeterministicToyLM:
    if device != "cpu":
        raise V0V1ValidationError(
            f"refusing to construct the deterministic toy model for device={device!r}; "
            "use the real Qwen3-8B device/model path"
        )
    return DeterministicToyLM(seed=int(seed)).to(device="cpu", dtype=dtype)


def _descriptor_map(model: torch.nn.Module) -> dict[str, TensorDescriptor]:
    return {
        name: TensorDescriptor.from_tensor(name, tensor)
        for name, tensor in model.state_dict().items()
        if isinstance(tensor, torch.Tensor)
    }


def _tensor_descriptor_map(tensors: Mapping[str, torch.Tensor]) -> dict[str, TensorDescriptor]:
    return {
        name: TensorDescriptor.from_tensor(name, tensor)
        for name, tensor in tensors.items()
        if isinstance(tensor, torch.Tensor)
    }


def _changed_signatures(
    previous: Mapping[str, TensorDescriptor],
    current: Mapping[str, TensorDescriptor],
    *,
    context: str,
) -> list[str]:
    if set(previous) != set(current):
        missing = sorted(set(previous) - set(current))
        extra = sorted(set(current) - set(previous))
        raise V0V1ValidationError(
            f"{context}: tensor set changed between versions: missing={missing}, extra={extra}"
        )
    changed: list[str] = []
    for name in sorted(current):
        old = previous[name]
        new = current[name]
        if tuple(old.shape) != tuple(new.shape) or old.dtype != new.dtype:
            raise V0V1ValidationError(
                f"{context}: tensor {name} changed shape/dtype: "
                f"{old.shape}/{old.dtype} -> {new.shape}/{new.dtype}"
            )
        if old.sha256 != new.sha256:
            changed.append(name)
    return changed


def _assert_same_parameters(
    expected: Mapping[str, TensorDescriptor],
    actual: Mapping[str, TensorDescriptor],
    *,
    context: str,
) -> None:
    changed = _changed_signatures(expected, actual, context=context)
    if changed:
        raise V0V1ValidationError(
            f"{context}: parameter bytes differ for tensors: {', '.join(changed)}"
        )


def _state_digest(descriptors: Mapping[str, TensorDescriptor]) -> str:
    digest = hashlib.sha256()
    for name in sorted(descriptors):
        descriptor = descriptors[name]
        digest.update(name.encode("utf-8"))
        digest.update(repr(tuple(descriptor.shape)).encode("utf-8"))
        digest.update(descriptor.dtype.encode("utf-8"))
        digest.update(descriptor.sha256.encode("utf-8"))
    return digest.hexdigest()


def _tensor_digest(tensor: torch.Tensor) -> str:
    digest = hashlib.sha256()
    snapshot = tensor.detach().cpu().contiguous()
    digest.update(repr(tuple(snapshot.shape)).encode("utf-8"))
    digest.update(str(snapshot.dtype).encode("utf-8"))
    digest.update(snapshot.numpy().tobytes())
    return digest.hexdigest()


def _logprob_comparison(
    trainer: torch.Tensor,
    rollout: torch.Tensor,
    *,
    tolerance: float,
) -> dict[str, Any]:
    if trainer.shape != rollout.shape:
        raise V0V1ValidationError(
            "logprob shape mismatch: "
            f"trainer={tuple(trainer.shape)}, rollout={tuple(rollout.shape)}"
        )
    finite = bool(torch.isfinite(trainer).all().item() and torch.isfinite(rollout).all().item())
    if not finite:
        raise V0V1ValidationError("logprob comparison produced non-finite values")
    diff = (trainer.float() - rollout.float()).abs()
    max_abs_diff = float(diff.max().item()) if diff.numel() else 0.0
    bitwise_equal = bool(torch.equal(trainer.float(), rollout.float()))
    if max_abs_diff > tolerance:
        raise V0V1ValidationError(
            "rollout logprobs do not match trainer logprobs for the same inputs: "
            f"max_abs_diff={max_abs_diff} > tolerance={tolerance}"
        )
    return {
        "trainer_vs_rollout_bitwise_equal": bitwise_equal,
        "max_abs_diff": max_abs_diff,
        "tolerance": tolerance,
        "finite": finite,
        "tokens": int(trainer.numel()),
    }


def _paired_profile_metadata(config_dir: str | Path | None) -> dict[str, Any]:
    directory = Path(config_dir) if config_dir is not None else DEFAULT_CONFIG_DIR
    native_path, rl_kernel_path = resolve_config_paths(config_dir=directory)
    try:
        native = load_profile(native_path)
        rl_kernel = load_profile(rl_kernel_path)
        validate_paired_profiles(native, rl_kernel)
    except PairedConfigError as exc:
        raise V0V1ValidationError(f"paired profile validation failed: {exc}") from exc
    return {
        "native": {
            "path": str(native_path),
            "sha256": hashlib.sha256(native_path.read_bytes()).hexdigest(),
            "name": native["name"],
        },
        "rl_kernel": {
            "path": str(rl_kernel_path),
            "sha256": hashlib.sha256(rl_kernel_path.read_bytes()).hexdigest(),
            "name": rl_kernel["name"],
        },
        "pair_id": native["pair"]["pair_id"],
        "provenance": copy.deepcopy(native["provenance"]),
        "weight_update": copy.deepcopy(native["weight_update"]),
        "model_revision": native["model"]["revision"],
        "hardware": copy.deepcopy(native["hardware"]),
        "software": copy.deepcopy(native["software"]),
    }


def _make_worker(
    worker_id: str,
    base_model: torch.nn.Module,
    *,
    device: str,
    dtype: torch.dtype,
    prompt_tokens: list[int],
    retain_old_weights: bool = False,
    skip_kv_reset: bool = False,
) -> tuple[FakeAscendRolloutEngine, RolloutExecutor]:
    engine = FakeAscendRolloutEngine(
        base_model,
        device=device,
        dtype=dtype,
        retain_old_weights=retain_old_weights,
        skip_kv_reset=skip_kv_reset,
    )
    bridge = AscendSharedMemoryTensorBridge(source_worker=worker_id, source_rank=0)
    adapter = VLLMInProcessWeightReloadAdapter(
        engine,
        target_dtype=dtype,
        target_device=device,
        is_checkpoint_format=True,
        synchronize_cuda=False,
        synchronize_npu=(device == "npu"),
    )
    fence = VLLMWeightUpdateCacheFence(engine)
    executor = RolloutExecutor(
        {
            "platform": "ascend",
            "device_type": "npu",
            "device": device,
            "weight_transport": "shared-memory",
            "enable_prefix_caching": True,
        },
        weight_bridge=bridge,
        weight_install_adapter=adapter,
        cache_fence=fence,
        worker_id=worker_id,
    )
    executor.sampler_config = VLLMSamplerConfig(
        model="mock-qwen3-8b-dense",
        num_generations=1,
        enable_prefix_caching=True,
    )
    executor.sampler = _FakeSampler(engine, prompt_tokens)
    return engine, executor


def _stage_result_to_dict(result: RolloutStageResult) -> dict[str, Any]:
    return {
        "iteration": result.iteration,
        "weight_version": result.weight_version,
        "started_at": result.started_at,
        "finished_at": result.finished_at,
        "duration_seconds": result.duration_seconds,
        "payload": result.payload,
        "metrics": dict(result.metrics),
    }


def _untested_fields(device: str) -> list[str]:
    fields = [
        "real_ascend_910b_hardware_execution",
        "real_vllm_ascend_worker_reload",
        "real_vllm_ascend_prefix_and_kv_cache_engine",
        "real_megatron_mindspeed_training_step",
        "npu_peak_device_memory",
        "npu_step_and_iteration_time",
        "ascend_task36_rollout_and_training_hooks_on_npu",
        "end_to_end_train_rollout_logprob_parity_on_real_model",
    ]
    if device == "cpu":
        fields.append("npu_device_execution")
    return fields


def run_v0_v1_validation(
    *,
    device: str = "cpu",
    seed: int = 20260812,
    num_rollout_workers: int = 2,
    fault_injection: Optional[str] = None,
    config_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run the reproducible V0 -> update -> V1 validity harness."""

    if fault_injection is not None and fault_injection not in FAULT_INJECTIONS:
        raise V0V1ValidationError(f"unknown fault injection {fault_injection!r}")
    _validate_harness_device_and_workers(device, num_rollout_workers, seed=seed)
    _preflight_harness_runtime(device)
    dtype = torch.bfloat16 if device == "npu" else torch.float32
    paired_metadata = _paired_profile_metadata(config_dir)
    started_at = time.perf_counter()
    torch.manual_seed(int(seed))

    model = _select_harness_model(device, seed=seed, dtype=dtype)
    input_ids = torch.tensor(
        [[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]],
        dtype=torch.long,
        device=device,
    )
    target_ids = torch.tensor(
        [[2, 3, 4, 5, 6], [7, 8, 9, 10, 11]],
        dtype=torch.long,
        device=device,
    )
    prompt_tokens = [1, 2, 3]
    max_new_tokens = 4
    tolerance = 0.0 if device == "cpu" else 1e-2

    engines: dict[str, FakeAscendRolloutEngine] = {}
    executors: dict[str, RolloutExecutor] = {}
    for index in range(int(num_rollout_workers)):
        worker_id = f"rollout-{index}"
        retain_old = fault_injection == "retain-old-weights" and index == 0
        skip_kv = fault_injection == "stale-kv" and index == 0
        engine, executor = _make_worker(
            worker_id,
            model,
            device=device,
            dtype=dtype,
            prompt_tokens=prompt_tokens,
            retain_old_weights=retain_old,
            skip_kv_reset=skip_kv,
        )
        engines[worker_id] = engine
        executors[worker_id] = executor

    publisher = AscendSharedMemoryTensorBridge(source_worker="trainer", source_rank=0)
    coordinator = WeightUpdateCoordinator(
        publisher,
        executors,
        require_parameter_change=True,
    )

    try:
        return _execute_v0_v1_validation(
            coordinator=coordinator,
            model=model,
            input_ids=input_ids,
            target_ids=target_ids,
            prompt_tokens=prompt_tokens,
            max_new_tokens=max_new_tokens,
            tolerance=tolerance,
            engines=engines,
            executors=executors,
            paired_metadata=paired_metadata,
            device=device,
            dtype=dtype,
            seed=seed,
            num_rollout_workers=num_rollout_workers,
            started_at=started_at,
        )
    finally:
        coordinator.close()


def _execute_v0_v1_validation(
    *,
    coordinator: WeightUpdateCoordinator,
    model: DeterministicToyLM,
    input_ids: torch.Tensor,
    target_ids: torch.Tensor,
    prompt_tokens: list[int],
    max_new_tokens: int,
    tolerance: float,
    engines: Mapping[str, FakeAscendRolloutEngine],
    executors: Mapping[str, RolloutExecutor],
    paired_metadata: Mapping[str, Any],
    device: str,
    dtype: torch.dtype,
    seed: int,
    num_rollout_workers: int,
    started_at: float,
) -> dict[str, Any]:
    # V0: publish and install the initial full-state snapshot.
    manifest_v0, record_v0 = coordinator.publish_and_apply(
        model,
        weight_version=0,
        metadata={"step": 0, "update_kind": "full-state", "source": "initial_checkpoint"},
    )
    trainer_v0_descriptors = _descriptor_map(model)
    imported_v0_descriptors = _tensor_descriptor_map(executors["rollout-0"].shared_weights)
    for worker_id, engine in engines.items():
        _assert_same_parameters(
            trainer_v0_descriptors,
            _descriptor_map(engine.model),
            context=f"rollout worker {worker_id} at weight version 0",
        )
    trainer_v0_logp = model.logprobs(input_ids, target_ids).detach().float().cpu()

    v0_leases = {}
    v0_generations: dict[str, dict[str, Any]] = {}
    v0_logprob_metrics: dict[str, dict[str, Any]] = {}
    v0_stage_started = time.perf_counter()
    for worker_id, executor in executors.items():
        engine = engines[worker_id]
        with coordinator.rollout_request(worker_id, expected_weight_version=0) as lease:
            v0_leases[worker_id] = lease
            rollout_v0_logp = engine.logprobs(input_ids, target_ids)
            v0_logprob_metrics[worker_id] = _logprob_comparison(
                trainer_v0_logp,
                rollout_v0_logp,
                tolerance=tolerance,
            )
            executor.cache_store("prefix", "prompt-1", {"version": 0}, lease=lease)
            executor.cache_store(
                "kv", "request-1", {"version": 0, "tokens": [1, 2, 3]}, lease=lease
            )
            engine.prefix_cache["prompt-1"] = {"weight_version": 0}
            engine.kv_cache["request-1"] = {"weight_version": 0}
            v0_generations[worker_id] = executor.generate_candidates(
                ["prompt-1"],
                expected_weight_version=0,
            )
    v0_stage_finished = time.perf_counter()
    v0_rollout_stage = RolloutStageResult(
        iteration=0,
        weight_version=coordinator.active_weight_version,
        payload={"generations": copy.deepcopy(v0_generations)},
        started_at=v0_stage_started,
        finished_at=v0_stage_finished,
        metrics={
            "workers": sorted(executors),
            "logprob_max_abs_diff": max(
                item["max_abs_diff"] for item in v0_logprob_metrics.values()
            ),
            "cache_epoch": executors["rollout-0"].cache_epoch,
        },
    )
    cache_epoch_v0 = executors["rollout-0"].cache_epoch
    prefix_reset_before = {
        worker_id: engine.prefix_cache_reset_count for worker_id, engine in engines.items()
    }
    kv_reset_before = {
        worker_id: engine.kv_cache_reset_count for worker_id, engine in engines.items()
    }
    weight_refresh_before = {
        worker_id: engine.weight_cache_refresh_count for worker_id, engine in engines.items()
    }
    kv_generation_before = {
        worker_id: engine.kv_cache_generation for worker_id, engine in engines.items()
    }

    # One training optimizer step updates the training model in place.
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
    train_started = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    loss_before = -model.logprobs(input_ids, target_ids).mean()
    loss_before.backward()
    optimizer.step()
    train_finished = time.perf_counter()
    loss_v0 = float(loss_before.detach().float().cpu().item())
    loss_v1 = float(-model.logprobs(input_ids, target_ids).mean().detach().float().cpu().item())
    if not (torch.isfinite(loss_before).item() and torch.isfinite(torch.tensor(loss_v1)).item()):
        raise V0V1ValidationError("training step produced a non-finite loss")
    training_result = TrainingStageResult(
        iteration=0,
        consumed_weight_version=0,
        published_weight_version=1,
        metrics={
            "loss_before_update": loss_v0,
            "loss_after_update": loss_v1,
            "device": device,
            "dtype": str(dtype),
        },
        started_at=train_started,
        finished_at=train_finished,
    )

    # Publish V1, install on every worker and verify all acknowledgements.
    manifest_v1 = coordinator.publish(
        model,
        weight_version=1,
        metadata={"step": 1, "update_kind": "full-state"},
        training_result=training_result,
    )
    apply_started = time.perf_counter()
    record_v1 = coordinator.apply_update(manifest_v1)
    apply_finished = time.perf_counter()

    changed_tensors = list(record_v1["changed_tensors"])
    if not changed_tensors:
        raise V0V1ValidationError("weight update V1 did not change any parameter checksum")
    trainer_v1_descriptors = _descriptor_map(model)
    changed_manifest = _changed_signatures(
        manifest_v0.tensors,
        manifest_v1.tensors,
        context="manifest V0->V1",
    )
    if not changed_manifest:
        raise V0V1ValidationError("manifest V0 and V1 have identical parameter checksums")
    v1_imported_descriptors = _tensor_descriptor_map(executors["rollout-0"].shared_weights)
    changed_imported = _changed_signatures(
        imported_v0_descriptors,
        v1_imported_descriptors,
        context="rollout imported V0->V1",
    )
    if not changed_imported:
        raise V0V1ValidationError(
            "rollout imported V0 and V1 tensors have identical parameter bytes"
        )
    if set(record_v1["acknowledgements"]) != set(executors):
        raise V0V1ValidationError("missing worker acknowledgements after V1 update")
    if set(record_v1.get("committed_worker_ids", ())) != set(executors):
        raise V0V1ValidationError(
            "not all rollout workers committed weight version 1: "
            f"{record_v1.get('committed_worker_ids')!r}"
        )
    if set(record_v1.get("unfenced_worker_ids", ())) != set(executors):
        raise V0V1ValidationError(
            "not all rollout workers unfenced after committing weight version 1: "
            f"{record_v1.get('unfenced_worker_ids')!r}"
        )
    for worker_id, ack in record_v1["acknowledgements"].items():
        ack_version = ack.get("weight_version")
        ack_cache_epoch = ack.get("cache_epoch")
        ack_barrier_epoch = ack.get("barrier_epoch")
        if (
            not ack.get("acknowledged")
            or isinstance(ack_version, bool)
            or ack_version != 1
            or isinstance(ack_cache_epoch, bool)
            or not isinstance(ack_cache_epoch, int)
            or ack_cache_epoch < 1
            or isinstance(ack_barrier_epoch, bool)
            or not isinstance(ack_barrier_epoch, int)
            or ack_barrier_epoch < 1
        ):
            raise V0V1ValidationError(
                f"worker {worker_id} did not acknowledge weight version 1: {ack}"
            )

    # Cache/version fencing: V0 runtime and versioned cache state must not survive V1.
    stale_cache_rejected = True
    stale_version_request_rejected = True
    cache_fence_details: list[dict[str, Any]] = []
    for worker_id, executor in executors.items():
        engine = engines[worker_id]
        if executor.active_weight_version != 1:
            raise V0V1ValidationError(
                f"worker {worker_id} active version is {executor.active_weight_version}, expected 1"
            )
        if executor.update_state != "idle" or executor.is_quarantined:
            raise V0V1ValidationError(
                f"worker {worker_id} did not return to clean idle state after V1 update: "
                f"state={executor.update_state!r}, quarantine={executor.quarantine_reason!r}"
            )
        if executor.cache_epoch <= cache_epoch_v0:
            raise V0V1ValidationError(
                f"worker {worker_id} cache epoch did not advance across weight update"
            )
        _assert_same_parameters(
            trainer_v1_descriptors,
            _descriptor_map(engine.model),
            context=f"rollout worker {worker_id} at weight version 1",
        )
        old_lease = v0_leases[worker_id]
        try:
            executor.cache_lookup("prefix", "prompt-1", lease=old_lease)
        except StaleCacheError:
            pass
        else:
            stale_cache_rejected = False
            raise V0V1ValidationError(
                f"worker {worker_id} served stale V0 prefix cache after V1 update"
            )
        try:
            executor.cache_store("kv", "stale-write", {"version": 0}, lease=old_lease)
        except StaleCacheError:
            pass
        else:
            stale_cache_rejected = False
            raise V0V1ValidationError(
                f"worker {worker_id} accepted a stale V0 cache write after V1 update"
            )
        try:
            executor.generate_candidates(["prompt-1"], expected_weight_version=0)
        except StaleWeightVersionError:
            pass
        else:
            stale_version_request_rejected = False
            raise V0V1ValidationError(
                f"worker {worker_id} accepted a stale V0 request after V1 update"
            )
        if engine.prefix_cache:
            raise V0V1ValidationError(
                f"worker {worker_id} retained V0 prefix cache after V1 update: "
                f"{engine.prefix_cache}"
            )
        if engine.kv_cache:
            raise V0V1ValidationError(
                f"worker {worker_id} retained V0 KV cache after V1 update: {engine.kv_cache}"
            )
        if (
            engine.prefix_cache_reset_count <= prefix_reset_before[worker_id]
            or engine.kv_cache_reset_count <= kv_reset_before[worker_id]
        ):
            raise V0V1ValidationError(
                f"worker {worker_id} cache fence hooks did not execute across V0->V1: "
                f"prefix={engine.prefix_cache_reset_count} "
                f"(before={prefix_reset_before[worker_id]}), "
                f"kv={engine.kv_cache_reset_count} (before={kv_reset_before[worker_id]})"
            )
        if engine.weight_cache_refresh_count <= weight_refresh_before[worker_id]:
            raise V0V1ValidationError(
                f"worker {worker_id} weight-derived cache refresh hook did not "
                "execute across V0->V1"
            )
        if not engine.refresh_after_last_reload:
            raise V0V1ValidationError(
                f"worker {worker_id} did not refresh weight-derived caches after V1 reload"
            )
        if engine.kv_cache_generation <= kv_generation_before[worker_id]:
            raise V0V1ValidationError(
                f"worker {worker_id} KV cache generation did not advance across weight update"
            )
        cache_fence_details.append(
            {
                "worker_id": worker_id,
                "prefix_cache_reset_count": engine.prefix_cache_reset_count,
                "kv_cache_reset_count": engine.kv_cache_reset_count,
                "weight_cache_refresh_count": engine.weight_cache_refresh_count,
                "refresh_after_last_reload": engine.refresh_after_last_reload,
                "kv_cache_generation": engine.kv_cache_generation,
                "cache_epoch": executor.cache_epoch,
            }
        )

    # V1 logprobs and continued generation on the same inputs and prompts.
    trainer_v1_logp = model.logprobs(input_ids, target_ids).detach().float().cpu()
    v0_v1_diff = float((trainer_v1_logp - trainer_v0_logp).abs().max().item())
    if v0_v1_diff <= 0.0:
        raise V0V1ValidationError(
            "V0 and V1 trainer logprobs are identical despite changed parameter bytes"
        )
    v1_logprob_metrics: dict[str, dict[str, Any]] = {}
    v1_generations: dict[str, dict[str, Any]] = {}
    v1_stage_started = time.perf_counter()
    for worker_id, executor in executors.items():
        engine = engines[worker_id]
        with coordinator.rollout_request(worker_id, expected_weight_version=1) as lease:
            rollout_v1_logp = engine.logprobs(input_ids, target_ids)
            v1_logprob_metrics[worker_id] = _logprob_comparison(
                trainer_v1_logp,
                rollout_v1_logp,
                tolerance=tolerance,
            )
            v1_generations[worker_id] = executor.generate_candidates(
                ["prompt-1"],
                expected_weight_version=1,
            )
        if v1_generations[worker_id].get("weight_version") != 1:
            raise V0V1ValidationError(
                f"worker {worker_id} V1 generation reported weight version "
                f"{v1_generations[worker_id].get('weight_version')}"
            )
    v1_stage_finished = time.perf_counter()
    v1_rollout_stage = RolloutStageResult(
        iteration=1,
        weight_version=coordinator.active_weight_version,
        payload={"generations": copy.deepcopy(v1_generations)},
        started_at=v1_stage_started,
        finished_at=v1_stage_finished,
        metrics={
            "workers": sorted(executors),
            "logprob_max_abs_diff": max(
                item["max_abs_diff"] for item in v1_logprob_metrics.values()
            ),
            "cache_epoch": executors["rollout-0"].cache_epoch,
        },
    )

    for worker_id, generation in {**v0_generations, **v1_generations}.items():
        token_ids = generation.get("token_ids")
        if not isinstance(token_ids, list) or len(token_ids) != len(prompt_tokens) + max_new_tokens:
            raise V0V1ValidationError(
                f"worker {worker_id} generation did not continue after weight update: {generation}"
            )

    # Deterministic timing/memory metadata; hardware device memory stays untested.
    peak_rss_raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    finished_at = time.perf_counter()
    record = {
        "schema_version": V0_V1_SCHEMA_VERSION,
        "status": "pass",
        "mode": "cpu-mock" if device == "cpu" else "npu-mock-runtime",
        "hardware_executed": False,
        "seed": int(seed),
        "device": device,
        "dtype": str(dtype),
        "runtime": {
            "model": "DeterministicToyLM",
            "model_params": int(sum(p.numel() for p in model.parameters())),
            "vocab_size": model.vocab_size,
            "hidden_dim": model.hidden_dim,
            "bridge": "AscendSharedMemoryTensorBridge",
            "install_adapter": "VLLMInProcessWeightReloadAdapter(mock vLLM-Ascend engine)",
            "cache_fence": "VLLMWeightUpdateCacheFence(mock vLLM-Ascend engine)",
            "workers": int(num_rollout_workers),
            "real_vllm_ascend_executed": False,
            "real_megatron_mindspeed_executed": False,
            "note": (
                "CPU/mock adapters only; the fake engine exercises the real "
                "RolloutExecutor barrier, manifest, bridge and adapter code paths."
            ),
        },
        "paired_profiles": paired_metadata,
        "versions": [0, 1],
        "training": {
            "consumed_weight_version": training_result.consumed_weight_version,
            "published_weight_version": training_result.published_weight_version,
            "loss_before_update": loss_v0,
            "loss_after_update": loss_v1,
            "step_seconds": training_result.duration_seconds,
            "optimizer": "sgd",
            "learning_rate": 0.5,
        },
        "weight_update": {
            "update_id": manifest_v1.update_id,
            "weight_version": manifest_v1.weight_version,
            "previous_version": 0,
            "tensor_count": manifest_v1.tensor_count,
            "total_nbytes": manifest_v1.total_nbytes,
            "changed_tensor_count": len(changed_tensors),
            "changed_tensors": changed_tensors,
            "parameter_bytes_changed": True,
            "manifest_digest_v0": _state_digest(manifest_v0.tensors),
            "manifest_digest_v1": _state_digest(manifest_v1.tensors),
            "imported_digest_v0": _state_digest(imported_v0_descriptors),
            "imported_digest_v1": _state_digest(v1_imported_descriptors),
            "acknowledgements": record_v1["acknowledgements"],
            "committed_worker_ids": list(record_v1["committed_worker_ids"]),
            "unfenced_worker_ids": list(record_v1["unfenced_worker_ids"]),
            "apply_seconds": apply_finished - apply_started,
            "v0_record_status": record_v0["status"],
            "v1_record_status": record_v1["status"],
        },
        "cache_fence": {
            "stale_cache_rejected": stale_cache_rejected,
            "stale_version_request_rejected": stale_version_request_rejected,
            "cache_epoch_v0": cache_epoch_v0,
            "cache_epoch_v1": executors["rollout-0"].cache_epoch,
            "workers": cache_fence_details,
        },
        "logprob_comparison": {
            "inputs": {
                "input_ids": input_ids.detach().cpu().tolist(),
                "target_ids": target_ids.detach().cpu().tolist(),
                "input_ids_sha256": _tensor_digest(input_ids),
                "target_ids_sha256": _tensor_digest(target_ids),
            },
            "v0": {
                "workers": v0_logprob_metrics,
                "max_abs_diff": max(item["max_abs_diff"] for item in v0_logprob_metrics.values()),
                "all_bitwise_equal": all(
                    item["trainer_vs_rollout_bitwise_equal"] for item in v0_logprob_metrics.values()
                ),
                "finite": all(item["finite"] for item in v0_logprob_metrics.values()),
            },
            "v1": {
                "workers": v1_logprob_metrics,
                "max_abs_diff": max(item["max_abs_diff"] for item in v1_logprob_metrics.values()),
                "all_bitwise_equal": all(
                    item["trainer_vs_rollout_bitwise_equal"] for item in v1_logprob_metrics.values()
                ),
                "finite": all(item["finite"] for item in v1_logprob_metrics.values()),
            },
            "v0_vs_v1": {
                "max_abs_dlogp": v0_v1_diff,
                "changed": True,
            },
        },
        "generation": {
            "prompt_tokens": prompt_tokens,
            "max_new_tokens": max_new_tokens,
            "v0": {
                worker_id: {
                    "token_ids": generation["token_ids"],
                    "weight_version": generation.get("weight_version"),
                    "cache_epoch": generation.get("cache_epoch"),
                }
                for worker_id, generation in v0_generations.items()
            },
            "v1": {
                worker_id: {
                    "token_ids": generation["token_ids"],
                    "weight_version": generation.get("weight_version"),
                    "cache_epoch": generation.get("cache_epoch"),
                }
                for worker_id, generation in v1_generations.items()
            },
            "continued_after_update": True,
        },
        "rollout_stage_results": [
            _stage_result_to_dict(v0_rollout_stage),
            _stage_result_to_dict(v1_rollout_stage),
        ],
        "timings": {
            "total_seconds": finished_at - started_at,
            "training_step_seconds": training_result.duration_seconds,
            "weight_apply_seconds": apply_finished - apply_started,
            "v0_rollout_seconds": v0_rollout_stage.duration_seconds,
            "v1_rollout_seconds": v1_rollout_stage.duration_seconds,
        },
        "peak_memory": {
            "status": "not_measured_for_npu",
            "npu_device_memory_gb": None,
            "host_max_rss_raw": peak_rss_raw,
            "host_max_rss_note": "resource.getrusage(RUSAGE_SELF).ru_maxrss from this process",
        },
        "untested": _untested_fields(device),
        "limitations": [
            "CPU/mock adapters only by default; no real Ascend 910B, CANN/torch_npu, "
            "vLLM-Ascend or verl execution was performed.",
            "Merged Task 36 Ascend training/rollout hooks (#752, #1372, #1375, #1507, "
            "#1509, #1510) are not executed on NPU here; this fixture exercises the "
            "merged Task 40 weight-update coordinator, bridge and cache-fence boundaries "
            "with a mock vLLM-Ascend engine.",
            "Hardware peak NPU memory, NPU step time and real BF16 kernel parity remain untested.",
        ],
        "finished_at": finished_at,
    }
    return record


def run_fault_injection_validation(
    fault_injection: str,
    *,
    device: str = "cpu",
    seed: int = 20260812,
    num_rollout_workers: int = 2,
    config_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run a negative fault injection and return a fail-closed validation report."""

    if fault_injection not in FAULT_INJECTIONS:
        raise V0V1ValidationError(
            f"unknown fault injection {fault_injection!r}; choose from {FAULT_INJECTIONS}"
        )
    _validate_harness_device_and_workers(device, num_rollout_workers, seed=seed)
    _preflight_harness_runtime(device)
    try:
        run_v0_v1_validation(
            device=device,
            seed=seed,
            num_rollout_workers=num_rollout_workers,
            fault_injection=fault_injection,
            config_dir=config_dir,
        )
    except (V0V1ValidationError, WeightBridgeError) as exc:
        return {
            "schema_version": V0_V1_SCHEMA_VERSION,
            "status": "fail_closed",
            "mode": "cpu-mock" if device == "cpu" else "npu-mock-runtime",
            "hardware_executed": False,
            "fault_injection": fault_injection,
            "fault_detected": True,
            "error": str(exc),
            "untested": _untested_fields(device),
            "limitations": [
                "Negative fault injection intentionally retained stale V0 weights or KV state; "
                "the harness detected it and failed closed without claiming V1 parity."
            ],
        }
    raise V0V1ValidationError(
        f"fault injection {fault_injection!r} was not detected; harness did not fail closed"
    )


def write_validation_record(record: Mapping[str, Any], output: str | Path | None) -> None:
    if output is None:
        return
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")


__all__ = [
    "DeterministicToyLM",
    "FAULT_INJECTIONS",
    "FakeAscendRolloutEngine",
    "V0V1ValidationError",
    "V0_V1_SCHEMA_VERSION",
    "run_fault_injection_validation",
    "run_v0_v1_validation",
    "write_validation_record",
]
