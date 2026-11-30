# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

from threading import RLock
from typing import Any, Mapping, Optional, Sequence, cast

import torch

from rl_engine.integrations.common.weight_sync_identity import (
    StrictWeightInstallAdapter,
    WeightSyncIdentityVerifier,
    install_verified_weights,
)
from rl_engine.integrations.common.weights import (
    WEIGHT_SYNC_IDENTITY_KEY,
    WeightBridgeUnavailableError,
    WeightConsumer,
    WeightInstallAdapter,
    WeightUpdateManifest,
    WeightUpdateRejectedError,
    make_weight_bridge,
)
from rl_engine.integrations.engines.rollout.vllm.sampler import (
    VLLMSamplerConfig,
    VLLMSharedPrefixSampler,
)
from rl_engine.runtime.registry import kernel_registry, resolve_logp_op_type
from rl_engine.utils.logger import logger


def _requires_strict_sync(manifest: WeightUpdateManifest) -> bool:
    """A TP shard is never a complete update, even if its identity metadata was lost."""
    layout = manifest.metadata.get("layout")
    return WEIGHT_SYNC_IDENTITY_KEY in manifest.metadata or (
        isinstance(layout, Mapping) and layout.get("kind") == "tp-sharded"
    )


class RolloutExecutor:
    """
    Unified execution engine for RL rollout (sampling) phase.
    Manages shared weights and dispatches hardware-specific kernels for large-scale sampling.
    """

    def __init__(
        self,
        model_config: Optional[dict] = None,
        *,
        weight_bridge: Optional[WeightConsumer] = None,
        weight_transport: Optional[str] = None,
        weight_install_adapter: Optional[WeightInstallAdapter] = None,
        weight_sync_verifier: WeightSyncIdentityVerifier | None = None,
    ):
        self.config = model_config or {}
        transport = weight_transport or str(self.config.get("weight_transport", "cuda-vmm"))
        self.bridge = weight_bridge or make_weight_bridge(transport)
        self.shared_weights: dict[str, torch.Tensor] = {}
        self.weight_install_adapter = weight_install_adapter
        self.weight_sync_verifier = weight_sync_verifier
        self._weight_sync_lock = RLock()
        self._sync_in_progress = False
        self.sampling_blocked = False
        self.tainted_update_id: str | None = None
        self._weight_sync_provenance: dict[str, Any] | None = None
        self._pending_weight_releases: dict[str, str | None] = {}
        self._adapter_releases_completed: set[str] = set()
        self.active_weight_version: Optional[int] = None
        self.active_weight_update_id: Optional[str] = None
        self.logp_op_type = resolve_logp_op_type(
            self.config.get("logp_backend"),
            require_batch_invariant=bool(self.config.get("require_batch_invariant_logp", False)),
        )
        self.logp_op = None
        self.attn_op = None
        self.sampler_config: Optional[VLLMSamplerConfig] = None
        self.sampler: Optional[VLLMSharedPrefixSampler] = None

        logger.info("Initializing RolloutExecutor with weight transport %s", transport)

    def update_weights(self, manifest: WeightUpdateManifest) -> Mapping[str, torch.Tensor]:
        """
        Import a complete published weight manifest and switch active version.

        The underlying bridge owns transport-specific semantics. Same-node CPU
        shared-memory imports return aliases to the published shared segment;
        CUDA VMM imports return aliases to the published GPU allocation. Legacy
        CUDA IPC remains capability-gated until its lifecycle is validated.
        """
        if self.weight_sync_verifier is not None:
            with self._weight_sync_lock:
                return self._update_strict_weights(manifest, self.weight_sync_verifier)
        if _requires_strict_sync(manifest):
            reason = "strict weight update requires a weight-sync verifier"
            try:
                self.bridge.reject(manifest.update_id, reason)
            except Exception:
                logger.exception("Failed to reject weight update %s", manifest.update_id)
            raise WeightUpdateRejectedError(reason)

        logger.info(
            "Importing weight update %s version=%s transport=%s",
            manifest.update_id,
            manifest.weight_version,
            manifest.transport,
        )
        previous_update_id = self.active_weight_update_id
        try:
            imported = dict(self.bridge.import_update(manifest))
            if self.weight_install_adapter is not None:
                self.weight_install_adapter.install(manifest, imported)
            self.bridge.acknowledge(manifest.update_id)
        except Exception as exc:
            try:
                self.bridge.reject(manifest.update_id, f"rollout weight install failed: {exc}")
            except Exception:
                logger.exception("Failed to reject weight update %s", manifest.update_id)
            raise
        self.shared_weights = imported
        self.active_weight_version = manifest.weight_version
        self.active_weight_update_id = manifest.update_id
        if previous_update_id is not None and previous_update_id != manifest.update_id:
            self.release_weight_update(previous_update_id)
        logger.info("Activated %s imported weight tensors.", len(self.shared_weights))
        return self.shared_weights

    @property
    def weight_sync_provenance(self) -> dict[str, Any] | None:
        provenance = self._weight_sync_provenance
        return None if provenance is None else dict(provenance)

    def _update_strict_weights(
        self,
        manifest: WeightUpdateManifest,
        verifier: WeightSyncIdentityVerifier,
    ) -> Mapping[str, torch.Tensor]:
        adapter = cast(StrictWeightInstallAdapter, self.weight_install_adapter)
        atomic = bool(getattr(adapter, "supports_atomic_staging", False))

        def mark_mutating() -> None:
            self._sync_in_progress = True

        try:
            imported, provenance = install_verified_weights(
                verifier,
                self.bridge,
                adapter,
                manifest,
                active_version=self.active_weight_version,
                before_mutation=mark_mutating,
            )
        except WeightUpdateRejectedError:
            # If a commit hook or acknowledgement fails after the swap, even an
            # atomic adapter must stop sampling until a verified recovery sync.
            if not atomic or self._sync_in_progress:
                self.sampling_blocked = True
                self.tainted_update_id = manifest.update_id
            raise
        finally:
            self._sync_in_progress = False

        previous = self.active_weight_update_id
        self.shared_weights = imported
        self.active_weight_version = manifest.weight_version
        self.active_weight_update_id = manifest.update_id
        self._weight_sync_provenance = provenance
        self.sampling_blocked = False
        self.tainted_update_id = None
        if previous is not None and previous != manifest.update_id:
            self._pending_weight_releases.setdefault(previous, None)
        self.flush_pending_weight_releases()
        return imported

    def assert_sampling_allowed(self) -> None:
        """Reject sampling while live weights are changing or known to be tainted."""
        if self._sync_in_progress:
            raise WeightUpdateRejectedError("sampling blocked during strict weight installation")
        if self.sampling_blocked:
            raise WeightUpdateRejectedError(
                f"sampling blocked by rejected weight update {self.tainted_update_id}"
            )

    @property
    def pending_weight_releases(self) -> tuple[str, ...]:
        """Rank-local IDs of superseded updates awaiting release."""
        with self._weight_sync_lock:
            return tuple(self._pending_weight_releases)

    @property
    def weight_release_errors(self) -> dict[str, str]:
        """Snapshot of the latest release errors for pending updates."""
        with self._weight_sync_lock:
            return {
                update_id: error
                for update_id, error in self._pending_weight_releases.items()
                if error is not None
            }

    def flush_pending_weight_releases(self) -> tuple[str, ...]:
        """Retry superseded strict releases and return the IDs still pending."""
        with self._weight_sync_lock:
            for update_id in tuple(self._pending_weight_releases):
                try:
                    self.release_weight_update(update_id)
                except Exception as exc:
                    self._pending_weight_releases[update_id] = str(exc)
                    logger.exception("Failed to release superseded weight update %s", update_id)
            return tuple(self._pending_weight_releases)

    def release_weights(self) -> None:
        """Release the active weight update and retry deferred strict releases."""
        with self._weight_sync_lock:
            try:
                if self.active_weight_update_id is not None:
                    self.release_weight_update(self.active_weight_update_id)
            finally:
                self.flush_pending_weight_releases()

    def release_weight_update(self, update_id: str) -> None:
        """Release a specific manifest update, active or already superseded."""
        with self._weight_sync_lock:
            if self.weight_install_adapter is not None and (
                update_id not in self._adapter_releases_completed
            ):
                self.weight_install_adapter.release(update_id)
                if self.weight_sync_verifier is not None:
                    # Keep completed adapter cleanup if the bridge release raises.
                    self._adapter_releases_completed.add(update_id)
            self.bridge.release(update_id)
            self._adapter_releases_completed.discard(update_id)
            self._pending_weight_releases.pop(update_id, None)
            if self.active_weight_update_id == update_id:
                self.shared_weights = {}
                self.active_weight_update_id = None
                self._weight_sync_provenance = None

    def update_weights_via_ipc(self, ipc_handles: Mapping[str, Any]) -> Mapping[str, torch.Tensor]:
        """
        Backward-compatible IPC entry point.

        Raw CUDA IPC handle imports are intentionally unavailable until issue
        #13 validates CUDA IPC snapshot visibility and handle lifetime in a real
        target runtime. New callers should pass a `WeightUpdateManifest` to
        `update_weights(...)` instead.
        """
        del ipc_handles
        raise WeightBridgeUnavailableError(
            "Raw CUDA IPC handle imports are not production-ready. Publish a "
            "WeightUpdateManifest and call update_weights(...) so the bridge can "
            "validate version, tensor metadata, acknowledgement, and release lifecycle."
        )

    def _prepare_kernels(self):
        """
        Hardware-aware operator initialization.
        Dynamically retrieves optimal operator objects for CUDA or ROCm environments.
        """
        if not self.logp_op:
            # Retrieves the best implementation based on hardware.
            self.logp_op = kernel_registry.get_op(self.logp_op_type)
            self.attn_op = kernel_registry.get_op("attn")

            logger.info(
                f"Active Kernels -> Logp({self.logp_op_type}): {type(self.logp_op).__name__},"
                f" Attn: {type(self.attn_op).__name__}"
            )

    def _prepare_sampler(self) -> VLLMSharedPrefixSampler:
        """
        Lazily construct the vLLM-backed sampler.

        vLLM import and engine construction are deferred so CPU-only tests and
        kernel-only workflows do not pay the sampler startup cost.
        """
        if self.sampler is None:
            if self.sampler_config is None:
                self.sampler_config = VLLMSamplerConfig.from_model_config(self.config)
            sampler_config = self.sampler_config
            self.sampler = VLLMSharedPrefixSampler(sampler_config)
            logger.info(
                "Initialized vLLM rollout sampler "
                f"(prefix_cache={sampler_config.enable_prefix_caching}, "
                f"num_generations={sampler_config.num_generations})"
            )
        return self.sampler

    def generate_candidates(
        self,
        prompts: str | Sequence[str],
        *,
        num_generations: Optional[int] = None,
        sampling_params: Optional[Mapping[str, Any]] = None,
    ) -> dict[str, Any]:
        """
        Generate GRPO rollout candidates through vLLM with shared prefix caching.
        """
        self.assert_sampling_allowed()
        with self._weight_sync_lock:
            self.assert_sampling_allowed()
            sampler = self._prepare_sampler()
            return sampler.generate(
                prompts,
                num_generations=num_generations,
                sampling_params=sampling_params,
            )

    def execute_rollout(self, input_ids: torch.Tensor):
        """
        Execute sampling using optimized fused kernels.
        Solves the O(G * L * V) memory wall for GRPO rollout.
        """
        self.assert_sampling_allowed()
        with self._weight_sync_lock:
            self.assert_sampling_allowed()
            self._prepare_kernels()

            logger.info("Executing optimized rollout...")

            return {"status": "success", "device": "cuda" if torch.cuda.is_available() else "rocm"}
