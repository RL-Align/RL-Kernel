# SPDX-License-Identifier: Apache-2.0
"""Standard verl bucketed-IPC weight receiver for the DSV4 ROCm Worker."""

import torch

from verl.workers.rollout.vllm_rollout.bucketed_weight_transfer import BucketedWeightReceiver
from verl.workers.rollout.vllm_rollout.utils import vLLMColocateWorkerExtension

from rl_engine.integrations.engines.rollout.vllm.checkpoint_sync import (
    readback_original_tensor,
    verify_loaded_update,
)
from rl_engine.integrations.orchestrators.verl.dsv4_plugin_contract import (
    METADATA_KEY,
    decode_weight_sync_metadata,
    validate_weight_against_manifest,
)


class RLKDsv4WorkerExtension(vLLMColocateWorkerExtension):
    """Receive only the trainable native DSV4 tensors through verl's IPC path.

    The packed FP4/FP8 base checkpoint is loaded once by vLLM and remains
    frozen. This extension consumes the metadata sentinel, verifies every
    received tensor, and applies one complete model.load_weights call per
    policy version. It deliberately does not use the legacy shared-file
    load_actor_update path.
    """

    def update_weights_from_ipc(self, peft_config=None, base_sync_done=False, use_shm=False):
        if peft_config is not None:
            raise RuntimeError("DSV4 ROCm Plugin expects native tensors, not a PEFT adapter payload")

        device = getattr(self, "device", None)
        if device is None:
            device = torch.device(f"cuda:{self.local_rank}")
            self.device = device

        if torch.version.hip is not None:
            from verl.utils.vllm.rocm_vllm_moe_expert_map import restore_moe_expert_maps

            for model in self._iter_all_models():
                restore_moe_expert_maps(model)

        wrapper = self.model_runner.get_model()
        p1 = getattr(self, "_dsv4_diagnostic_p1", None)
        if p1 is None:
            raise RuntimeError("DSV4 Worker did not initialize its numerical version guard")

        metadata = None
        received = {}

        def on_bucket_received(weights, is_last):
            nonlocal metadata
            for name, value in weights:
                if name == METADATA_KEY:
                    if metadata is not None or received:
                        raise RuntimeError("DSV4 IPC metadata must appear exactly once, before weights")
                    metadata = decode_weight_sync_metadata(value)
                    version = metadata["weight_version"]
                    if version not in (p1.version, p1.version + 1):
                        raise RuntimeError(
                            f"DSV4 weight version {version} is stale or skipped; "
                            f"Worker is at version {p1.version}"
                        )
                    continue

                if metadata is None:
                    raise RuntimeError("received DSV4 weights before their IPC manifest")
                manifest = metadata["manifest"]
                if name not in manifest:
                    raise RuntimeError(f"unexpected DSV4 IPC tensor: {name}")
                if name in received:
                    raise RuntimeError(f"duplicate DSV4 IPC tensor: {name}")
                validate_weight_against_manifest(name, value, manifest[name])
                # The receiver reuses its IPC bucket after this callback. Keep
                # a CPU copy until the complete manifest has been received.
                received[name] = value.detach().to(device="cpu").clone()

            if is_last:
                if metadata is None:
                    raise RuntimeError("DSV4 IPC transfer ended without metadata")
                expected = set(metadata["manifest"])
                if set(received) != expected:
                    missing = sorted(expected - set(received))
                    extra = sorted(set(received) - expected)
                    raise RuntimeError(
                        f"incomplete DSV4 IPC transfer; missing={missing[:10]}, extra={extra[:10]}"
                    )

        receiver = BucketedWeightReceiver(
            self._get_zmq_handle(),
            device,
            use_shm=use_shm,
        )
        receiver.receive_weights(on_bucket_received=on_bucket_received)

        if metadata is None or set(received) != set(metadata["manifest"]):
            raise RuntimeError("DSV4 IPC receiver returned without a complete weight manifest")

        payload = {"weights": received, "manifest": metadata["manifest"]}
        version = metadata["weight_version"]

        if version == p1.version:
            # Initial sync is a read-only contract check: both sides must have
            # loaded the same original checkpoint before the first optimizer step.
            expected_loaded = {
                readback_original_tensor(wrapper, name, value)[0]
                for name, value in received.items()
            }
            checked = verify_loaded_update(wrapper, payload, expected_loaded)
            applied = False
        else:
            with p1.updating(version, lambda: torch.cuda.synchronize(device)):
                update = [
                    (name, value.to(device=device, non_blocking=True))
                    for name, value in received.items()
                ]
                loaded = wrapper.load_weights(update)
                torch.cuda.synchronize(device)
                checked = verify_loaded_update(wrapper, payload, loaded)
            if p1.version != version:
                raise RuntimeError(
                    f"DSV4 Worker committed version {p1.version}, expected {version}"
                )
            applied = True

        return {
            "weight_version": version,
            "tensor_count": len(received),
            "verified_tensor_count": len(checked),
            "weights_applied": applied,
            "base_sync_done": bool(base_sync_done),
        }
