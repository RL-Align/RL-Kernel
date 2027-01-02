# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tests for Hy4.1-flash I4 publish, live sync smoke & RL_KERNEL_MODE audit (RFC #1408 row 26)."""

from __future__ import annotations

import hashlib
import json
import os
import socket
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

from rl_engine.integrations.hy41_flash.adapter_publish import (
    PEFT_EXPORT_MANIFEST_SCHEMA,
    RFC1408_MANIFEST_SCHEMA,
    AdapterPublishCoordinator,
    PublishBarrierError,
    RankAck,
    compute_adapter_digest,
    make_adapter_cache_salt,
)
from rl_engine.integrations.hy41_flash.live_sync_smoke import (
    Hy41I4WorkerExtension,
    Hy41LiveSmokeError,
    NativeHy41RolloutWorker,
    RolloutSampleRecord,
    VllmHy41RolloutWorker,
    WorkerLedgerEntry,
    build_three_view_drift_report,
    compute_pairwise_drift,
    pack_fp32_logprobs,
    run_hy41_live_sync_smoke,
    run_hy41_vllm_live_sync_smoke,
    verify_rollout_source,
)
from rl_engine.integrations.hy41_flash.mode_audit import (
    AUDIT_SCOPE_NATIVE_SMOKE,
    DISPATCH_SOURCE_DECLARATION,
    Hy41ModeAuditor,
    ModePropagationError,
    RLKernelMode,
    StrictModeFallbackError,
    propagate_rl_kernel_mode,
    scoped_rl_kernel_mode,
    verify_cross_component_mode_propagation,
)
from rl_engine.ops.autograd.backward_runtime import record_backward, reset_backward_runtime
from rl_engine.runtime.policy import rl_kernel_mode, strict_contract_enabled

_PRIMES = (101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179)


class _FaultInjectHy41I4WorkerExtension(Hy41I4WorkerExtension):
    """Test-only vLLM worker extension for single-rank GPU LoRA slot fault injection."""

    def rlk_test_tamper_rank_slot(self, target_rank: int, lora_int_id: int) -> dict[str, Any]:
        rank = int(getattr(self, "rank", 0))
        if rank != int(target_rank):
            return {"rank": rank, "tampered": False}
        runner = getattr(self, "model_runner", None)
        lora_mgr = getattr(runner, "lora_manager", None) if runner is not None else None
        manager = getattr(lora_mgr, "_adapter_manager", None) if lora_mgr is not None else None
        if manager is None:
            return {"rank": rank, "tampered": False}
        index_to_id = list(getattr(manager, "lora_index_to_id", ()))
        if int(lora_int_id) not in index_to_id:
            return {"rank": rank, "tampered": False}
        slot = index_to_id.index(int(lora_int_id))
        for mod_name, wrapper in sorted(manager.modules.items()):
            if "q_a_proj" not in mod_name and "linear_gate" not in mod_name:
                continue
            b_stack = getattr(wrapper, "lora_b_stacked", None)
            if b_stack is not None:
                for buf in b_stack:
                    if buf is not None and buf.numel() > 0:
                        with torch.no_grad():
                            buf[slot, 0].add_(0.25)
                        return {"rank": rank, "tampered": True, "module": mod_name, "slot": slot}
        return {"rank": rank, "tampered": False}


def _full_stack_available() -> bool:
    try:
        import megatron.lite  # noqa: F401
        import safetensors  # noqa: F401
        import verl  # noqa: F401
        import verl_mlite.engine.mlite_engine  # noqa: F401

        from rl_engine.integrations.hy41_flash import (  # noqa: F401
            grpo_step_runner,
            lora_freeze_and_export,
            mlite_registry,
            verl_mlite_actor,
        )

        return True
    except Exception:
        return False


def _vllm_hy41_stack_available() -> bool:
    if not _full_stack_available():
        return False
    try:
        import vllm  # noqa: F401
        import vllm.models.hy_v4_flash  # noqa: F401

        from rl_engine.integrations.hy41_flash import (  # noqa: F401
            prefix_cache,
            rollout_logprobs,
            vllm_lora,
            vllm_model,
            vllm_worker,
        )

        return True
    except Exception:
        return False


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_minimal_lora_safetensors(target: str, *, seed_byte: int = 1) -> tuple[bytes, str]:
    """Build valid BF16 safetensors bytes for one (lora_A, lora_B) pair + #1504 checksum."""
    a_bytes = bytes([(seed_byte + i) % 251 for i in range(4 * 8 * 2)])  # [4, 8] BF16
    b_bytes = bytes([(seed_byte * 7 + i) % 251 for i in range(6 * 4 * 2)])  # [6, 4] BF16
    key_a = f"base_model.model.{target}.lora_A.weight"
    key_b = f"base_model.model.{target}.lora_B.weight"
    header = {
        key_a: {"dtype": "BF16", "shape": [4, 8], "data_offsets": [0, len(a_bytes)]},
        key_b: {
            "dtype": "BF16",
            "shape": [6, 4],
            "data_offsets": [len(a_bytes), len(a_bytes) + len(b_bytes)],
        },
    }
    hdr_bytes = json.dumps(header, sort_keys=True).encode("utf-8")
    raw = struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + a_bytes + b_bytes
    h = hashlib.sha256()
    h.update(b"A:(4, 8)torch.bfloat16")
    h.update(a_bytes)
    h.update(b"B:(6, 4)torch.bfloat16")
    h.update(b_bytes)
    return raw, h.hexdigest()


def _write_fake_peft_adapter(
    root: Path,
    *,
    version: int,
    payload_bytes: bytes | None = None,
    seed_byte: int | None = None,
    base_digest: str = "base-digest-abc",
    modules_to_save: list[str] | None = None,
    target: str = "model.layers.0.self_attn.q_a_proj",
) -> str:
    root.mkdir(parents=True, exist_ok=True)
    if payload_bytes is None:
        raw_bytes, pair_sum = _make_minimal_lora_safetensors(
            target, seed_byte=int(version + 1 if seed_byte is None else seed_byte)
        )
        pair_checksums = {target: pair_sum}
    else:
        raw_bytes = payload_bytes
        pair_checksums = {}
    cfg = {
        "peft_type": "LORA",
        "r": 4,
        "lora_alpha": 8.0,
        "modules_to_save": modules_to_save,
        "target_modules": [target],
        "hy41_unmerged": True,
        "hy41_adapter_version": version,
    }
    (root / "adapter_config.json").write_text(json.dumps(cfg, sort_keys=True), encoding="utf-8")
    (root / "adapter_model.safetensors").write_bytes(raw_bytes)
    digest = compute_adapter_digest(root)
    manifest = {
        "schema_version": PEFT_EXPORT_MANIFEST_SCHEMA,
        "adapter_version": version,
        "adapter_digest": digest,
        "base_model_digest": base_digest,
        "config_fingerprint": "fp-test",
        "lora_rank": 4,
        "lora_alpha": 8.0,
        "adapter_dtype": "bf16",
        "unmerged": True,
        "targets": [target],
        "tensor_shapes": {},
        "tensor_digests": {},
        "pair_checksums": pair_checksums,
        "global_step": version,
    }
    (root / "adapter_manifest.json").write_text(
        json.dumps(manifest, sort_keys=True), encoding="utf-8"
    )
    return digest


def test_hy41_i4_publish_ack_barrier_replay_and_stale_cache_negative_controls_cpu(tmp_path: Path):
    """Verify multi-rank ACK barrier, missing ACK block, replay rejection, and stale cache guard."""
    base_digest = "base-sha256-0001"
    v0_dir = tmp_path / "v0"
    v1_dir = tmp_path / "v1"
    v0_digest = _write_fake_peft_adapter(v0_dir, version=0, seed_byte=1, base_digest=base_digest)
    v1_digest = _write_fake_peft_adapter(v1_dir, version=1, seed_byte=2, base_digest=base_digest)

    coord = AdapterPublishCoordinator(expected_ranks=[0, 1], base_model_digest=base_digest)

    # Sampling before any publish is blocked.
    with pytest.raises(PublishBarrierError, match="no adapter version"):
        coord.assert_ready_for_sampling()

    # Publish v0 -> only rank 0 ACKs -> sampling MUST stay blocked on missing rank 1 ACK!
    art0 = coord.publish_version(v0_dir, adapter_version=0, step=0)
    assert art0.adapter_digest == v0_digest
    assert (
        coord.acknowledge_rank(
            RankAck(
                0, 0, v0_digest, base_digest, cache_invalidated=True, cache_salt=art0.cache_salt
            )
        )
        is None
    )
    with pytest.raises(PublishBarrierError, match=r"awaiting ACK from rank\(s\) \(1,\)"):
        coord.assert_ready_for_sampling(expected_version=0)

    # Wrong digest ACK from rank 1 is rejected fail-closed.
    with pytest.raises(PublishBarrierError, match="digest mismatch"):
        coord.acknowledge_rank(
            RankAck(
                1,
                0,
                "deadbeef" * 8,
                base_digest,
                cache_invalidated=True,
                cache_salt=art0.cache_salt,
            )
        )

    # Valid rank 1 ACK commits v0 barrier -> sampling allowed (and stale cache_salt rejected!).
    receipt0 = coord.acknowledge_rank(
        RankAck(1, 0, v0_digest, base_digest, cache_invalidated=True, cache_salt=art0.cache_salt)
    )
    assert receipt0 is not None and receipt0.barrier_complete
    coord.assert_ready_for_sampling(expected_version=0, cache_salt=art0.cache_salt)
    with pytest.raises(PublishBarrierError, match="stale cache_salt"):
        coord.assert_ready_for_sampling(expected_version=0, cache_salt="rlk-hy41:stale")

    # Negative control: replaying v0 version or v0 digest as v1 is rejected.
    with pytest.raises(PublishBarrierError, match="Version replay refused"):
        coord.publish_version(v0_dir, adapter_version=0, step=1)
    v1_replay_dir = tmp_path / "v1_replay"
    _write_fake_peft_adapter(v1_replay_dir, version=1, seed_byte=1, base_digest=base_digest)
    # Write identical config+bytes digest to trigger digest replay guard.
    (v1_replay_dir / "adapter_config.json").write_text(
        (v0_dir / "adapter_config.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    m_rep = json.loads((v1_replay_dir / "adapter_manifest.json").read_text(encoding="utf-8"))
    m_rep["adapter_digest"] = v0_digest
    (v1_replay_dir / "adapter_manifest.json").write_text(json.dumps(m_rep), encoding="utf-8")
    with pytest.raises(PublishBarrierError, match="Digest replay refused"):
        coord.publish_version(v1_replay_dir, adapter_version=1, step=1)

    # Negative control: merged weights (modules_to_save) rejected fail-closed.
    bad_merged_dir = tmp_path / "v1_merged"
    _write_fake_peft_adapter(
        bad_merged_dir,
        version=1,
        seed_byte=9,
        base_digest=base_digest,
        modules_to_save=["lm_head"],
    )
    with pytest.raises(PublishBarrierError, match="modules_to_save"):
        coord.publish_version(bad_merged_dir, adapter_version=1, step=1)

    # Negative control: PEFT manifest with empty base_model_digest or unmerged="false" rejected!
    bad_empty_base = tmp_path / "v1_empty_base"
    _write_fake_peft_adapter(bad_empty_base, version=1, seed_byte=10, base_digest="")
    with pytest.raises(PublishBarrierError, match="Base model digest mismatch"):
        coord.publish_version(bad_empty_base, adapter_version=1, step=1)

    bad_str_unmerged = tmp_path / "v1_str_unmerged"
    _write_fake_peft_adapter(bad_str_unmerged, version=1, seed_byte=11, base_digest=base_digest)
    m_str = json.loads((bad_str_unmerged / "adapter_manifest.json").read_text(encoding="utf-8"))
    m_str["unmerged"] = "false"
    (bad_str_unmerged / "adapter_manifest.json").write_text(json.dumps(m_str), encoding="utf-8")
    with pytest.raises(PublishBarrierError, match="unmerged=True"):
        coord.publish_version(bad_str_unmerged, adapter_version=1, step=1)

    # Negative control: safetensors containing non-LoRA base weight key is rejected fail-closed!
    bad_nonlora_dir = tmp_path / "v1_nonlora_key"
    bad_nonlora_hdr = json.dumps(
        {
            "model.embed_tokens.weight": {
                "dtype": "BF16",
                "shape": [4, 8],
                "data_offsets": [0, 64],
            }
        }
    ).encode("utf-8")
    bad_nonlora_raw = struct.pack("<Q", len(bad_nonlora_hdr)) + bad_nonlora_hdr + bytes(64)
    _write_fake_peft_adapter(
        bad_nonlora_dir, version=1, payload_bytes=bad_nonlora_raw, base_digest=base_digest
    )
    with pytest.raises(PublishBarrierError, match="forbidden non-LoRA key"):
        coord.publish_version(bad_nonlora_dir, adapter_version=1, step=1)

    # Publish v1 -> ACK without cache invalidation rejected!
    art1 = coord.publish_version(v1_dir, adapter_version=1, step=1)
    assert art1.adapter_digest == v1_digest
    with pytest.raises(PublishBarrierError, match="did not invalidate prefix cache"):
        coord.acknowledge_rank(
            RankAck(
                0, 1, v1_digest, base_digest, cache_invalidated=False, cache_salt=art1.cache_salt
            )
        )

    coord.acknowledge_rank(
        RankAck(0, 1, v1_digest, base_digest, cache_invalidated=True, cache_salt=art1.cache_salt)
    )
    receipt1 = coord.acknowledge_rank(
        RankAck(1, 1, v1_digest, base_digest, cache_invalidated=True, cache_salt=art1.cache_salt)
    )
    assert receipt1 is not None and v0_digest in receipt1.invalidated_digests

    # Unsalted in-place cache collision test: registering v1 at shared path without reset fails.
    shared_path = str(tmp_path / "shared_slot")
    coord.assert_ready_for_sampling(
        expected_version=1, cache_salt=None, adapter_path_override=shared_path
    )
    v2_dir = tmp_path / "v2"
    v2_digest = _write_fake_peft_adapter(v2_dir, version=2, seed_byte=3, base_digest=base_digest)
    # Manually test guard without reset: prefix_cache_guard refuses unsalted reuse on same path!
    with pytest.raises(Exception, match="prefix-cache|Stale prefix cache"):
        coord.prefix_cache_guard.check("hy41_lora", shared_path, v2_digest, cache_salt=None)
    # Salted key with v2 digest succeeds cleanly.
    coord.prefix_cache_guard.check(
        "hy41_lora", shared_path, v2_digest, cache_salt=make_adapter_cache_salt(v2_digest)
    )

    # RFC #1408 entries schema (#1504) requires non-empty entries, matching adapter_digest,
    # and per-entry canonical #1504 checksum verified against adapter_model.safetensors!
    rfc_target = "model.layers.0.self_attn.q_a_proj"
    rfc_raw, rfc_pair_sum = _make_minimal_lora_safetensors(rfc_target, seed_byte=13)
    rfc_dir = tmp_path / "v_rfc"
    rfc_digest = _write_fake_peft_adapter(
        rfc_dir, version=0, payload_bytes=rfc_raw, base_digest=base_digest
    )
    valid_rfc_manifest = {
        "schema_version": RFC1408_MANIFEST_SCHEMA,
        "frozen_base_digest": base_digest,
        "version": 0,
        "adapter_digest": rfc_digest,
        "entries": [
            {
                "target": rfc_target,
                "unmerged": True,
                "checksum": rfc_pair_sum,
                "version": 0,
                "frozen_base_digest": base_digest,
            }
        ],
    }
    (rfc_dir / "adapter_manifest.json").write_text(json.dumps(valid_rfc_manifest), encoding="utf-8")
    coord_rfc = AdapterPublishCoordinator(expected_ranks=[0], base_model_digest=base_digest)
    art_rfc = coord_rfc.publish_version(rfc_dir, adapter_version=0, step=0)
    assert art_rfc.adapter_digest == rfc_digest

    # RFC #1408 negative controls: missing entries, empty entries, missing adapter_digest,
    # missing/tampered entry checksum MUST all fail closed!
    for label, mutated_manifest, match_re in (
        (
            "missing_entries",
            {k: v for k, v in valid_rfc_manifest.items() if k != "entries"},
            "non-empty 'entries' list",
        ),
        (
            "empty_entries",
            {**valid_rfc_manifest, "entries": []},
            "non-empty 'entries' list",
        ),
        (
            "missing_adapter_digest",
            {k: v for k, v in valid_rfc_manifest.items() if k != "adapter_digest"},
            "missing or mismatched adapter_digest",
        ),
        (
            "empty_adapter_digest",
            {**valid_rfc_manifest, "adapter_digest": ""},
            "missing or mismatched adapter_digest",
        ),
        (
            "missing_entry_checksum",
            {
                **valid_rfc_manifest,
                "entries": [{"target": rfc_target, "unmerged": True}],
            },
            "valid 64-char SHA-256 checksum",
        ),
        (
            "tampered_entry_checksum",
            {
                **valid_rfc_manifest,
                "entries": [
                    {
                        "target": rfc_target,
                        "unmerged": True,
                        "checksum": "f" * 64,
                    }
                ],
            },
            "checksum mismatch",
        ),
        (
            "duplicate_entry_target",
            {
                **valid_rfc_manifest,
                "entries": [
                    valid_rfc_manifest["entries"][0],
                    valid_rfc_manifest["entries"][0],
                ],
            },
            "Duplicate target",
        ),
    ):
        bad_rfc_dir = tmp_path / f"v_rfc_{label}"
        _write_fake_peft_adapter(
            bad_rfc_dir, version=0, payload_bytes=rfc_raw, base_digest=base_digest
        )
        (bad_rfc_dir / "adapter_manifest.json").write_text(
            json.dumps(mutated_manifest), encoding="utf-8"
        )
        with pytest.raises(PublishBarrierError, match=match_re):
            AdapterPublishCoordinator(
                expected_ranks=[0], base_model_digest=base_digest
            ).publish_version(bad_rfc_dir, adapter_version=0, step=0)

    bad_schema_dir = tmp_path / "v_bad_schema"
    _write_fake_peft_adapter(bad_schema_dir, version=0, seed_byte=17, base_digest=base_digest)
    bad_m = json.loads((bad_schema_dir / "adapter_manifest.json").read_text(encoding="utf-8"))
    bad_m["schema_version"] = "unknown-manifest-v99"
    (bad_schema_dir / "adapter_manifest.json").write_text(json.dumps(bad_m), encoding="utf-8")
    with pytest.raises(PublishBarrierError, match="Unsupported adapter manifest schema_version"):
        AdapterPublishCoordinator(
            expected_ranks=[0], base_model_digest=base_digest
        ).publish_version(bad_schema_dir, adapter_version=0, step=0)


def test_hy41_i4_vllm_worker_fails_closed_on_false_add_lora_or_reset_cache_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """vLLM add_lora()==False or reset_prefix_cache()==False must NOT advance state or emit ACK."""
    import sys
    import types

    try:
        from vllm.lora.request import LoRARequest  # noqa: F401
    except ImportError:

        class _FakeLoRARequest:
            def __init__(self, lora_name: str, lora_int_id: int, lora_path: str) -> None:
                self.lora_name = lora_name
                self.lora_int_id = lora_int_id
                self.lora_path = lora_path

        fake_vllm = types.ModuleType("vllm")
        fake_lora = types.ModuleType("vllm.lora")
        fake_req_mod = types.ModuleType("vllm.lora.request")
        fake_req_mod.LoRARequest = _FakeLoRARequest  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
        monkeypatch.setitem(sys.modules, "vllm.lora", fake_lora)
        monkeypatch.setitem(sys.modules, "vllm.lora.request", fake_req_mod)

    try:
        from rl_engine.integrations.hy41_flash import rollout_logprobs

        monkeypatch.setattr(rollout_logprobs, "enable", lambda llm: None)
    except ImportError:
        fake_rlp = types.ModuleType("rl_engine.integrations.hy41_flash.rollout_logprobs")
        fake_rlp.enable = lambda llm: None  # type: ignore[attr-defined]
        monkeypatch.setitem(
            sys.modules, "rl_engine.integrations.hy41_flash.rollout_logprobs", fake_rlp
        )

    class _StubEngine:
        def __init__(self) -> None:
            self.add_result: bool = True
            self.removed_ids: list[int] = []

        def add_lora(self, req: Any) -> bool:
            del req
            return self.add_result

        def remove_lora(self, lora_id: int) -> bool:
            self.removed_ids.append(int(lora_id))
            return True

    class _StubLLM:
        def __init__(self) -> None:
            self.llm_engine = _StubEngine()
            self.reset_result: bool = True
            self.reset_calls = 0
            self.worker_mode: str | None = "off"
            self.worker_installed: bool = True
            self.worker_weights_verified: bool = True
            self.worker_base_weights_intact: bool = True
            self.worker_tamper_digest: bool = False
            self.worker_tamper_salt: bool = False
            self.worker_bad_live_digest: bool = False
            self.rpc_raise_on_verify: bool = False

        def collective_rpc(self, method: str, args: tuple[Any, ...] = ()) -> list[Any]:
            if method == "rlk_model_layout":
                return [("RlkHYV4FlashVLForConditionalGeneration", 0, 16)] * 2
            if method == "rlk_worker_runtime_info":
                return [
                    {
                        "rank": r,
                        "pid": 10000 + r,
                        "rl_kernel_mode": self.worker_mode,
                        "installed_lora_ids": [],
                        "worker_base_weights_digest": f"{r:064x}",
                    }
                    for r in (0, 1)
                ]
            if method == "rlk_verify_installed_adapter":
                if self.rpc_raise_on_verify:
                    raise RuntimeError("simulated collective_rpc timeout")
                lora_id, adapter_dir, ver, salt = args
                dig = "0" * 64 if self.worker_tamper_digest else compute_adapter_digest(adapter_dir)
                rep_salt = "rlk-hy41:tampered" if self.worker_tamper_salt else salt
                live_dig = "" if self.worker_bad_live_digest else "a" * 64
                return [
                    {
                        "rank": r,
                        "pid": 10000 + r,
                        "installed": self.worker_installed if r == 1 else True,
                        "weights_verified": self.worker_weights_verified if r == 1 else True,
                        "base_weights_intact": (
                            self.worker_base_weights_intact if r == 1 else True
                        ),
                        "worker_base_weights_digest": (
                            "f" * 64
                            if (r == 1 and not self.worker_base_weights_intact)
                            else f"{r:064x}"
                        ),
                        "manifest_base_model_digest": base_digest,
                        "installed_weights_digest": live_dig,
                        "lora_int_id": lora_id,
                        "adapter_version": ver,
                        "adapter_digest": dig,
                        "cache_salt": rep_salt,
                        "rl_kernel_mode": self.worker_mode,
                        "unmerged": True,
                    }
                    for r in (0, 1)
                ]
            raise AssertionError(f"unexpected collective_rpc method {method!r}")

        def reset_prefix_cache(self) -> bool:
            self.reset_calls += 1
            return self.reset_result

    base_digest = "base-sha256-vllm-bool-guard"
    v0_dir = tmp_path / "v0"
    v1_dir = tmp_path / "v1"
    v2_dir = tmp_path / "v2"
    _write_fake_peft_adapter(v0_dir, version=0, seed_byte=21, base_digest=base_digest)
    _write_fake_peft_adapter(v1_dir, version=1, seed_byte=22, base_digest=base_digest)
    _write_fake_peft_adapter(v2_dir, version=2, seed_byte=23, base_digest=base_digest)

    stub_llm = _StubLLM()
    worker = VllmHy41RolloutWorker(llm=stub_llm, base_model_digest=base_digest, owns_engine=False)
    coord = AdapterPublishCoordinator(expected_ranks=worker.ranks, base_model_digest=base_digest)

    # Commit v0 cleanly first.
    rec0 = coord.publish_and_apply_to_workers([worker], v0_dir, adapter_version=0, step=0)
    assert rec0.barrier_complete
    assert worker._active_artifact is not None
    assert worker._active_artifact.adapter_version == 0
    assert worker.cache_invalidation_count == 1

    # Case 1: add_lora returns False -> fails closed, does NOT reset cache or advance state.
    stub_llm.llm_engine.add_result = False
    stub_llm.reset_result = True
    reset_before = stub_llm.reset_calls
    with pytest.raises(PublishBarrierError, match="vLLM add_lora returned False"):
        coord.publish_and_apply_to_workers([worker], v1_dir, adapter_version=1, step=1)
    assert stub_llm.reset_calls == reset_before
    assert worker._active_artifact.adapter_version == 0
    assert worker.cache_invalidation_count == 1
    with pytest.raises(PublishBarrierError, match="awaiting ACK"):
        coord.assert_ready_for_sampling(expected_version=1)

    # Case 2: add_lora returns True, reset_prefix_cache returns False -> rolls back & blocks ACK.
    coord2 = AdapterPublishCoordinator(expected_ranks=worker.ranks, base_model_digest=base_digest)
    stub_llm.llm_engine.add_result = True
    stub_llm.reset_result = True
    coord2.publish_and_apply_to_workers([worker], v0_dir, adapter_version=0, step=0)
    inv_before = worker.cache_invalidation_count
    stub_llm.reset_result = False
    with pytest.raises(PublishBarrierError, match="vLLM reset_prefix_cache returned False"):
        coord2.publish_and_apply_to_workers([worker], v2_dir, adapter_version=2, step=2)
    assert stub_llm.llm_engine.removed_ids == [3]  # lora_int_id = version(2) + 1
    assert worker._active_artifact.adapter_version == 0
    assert worker.cache_invalidation_count == inv_before
    with pytest.raises(PublishBarrierError, match="awaiting ACK"):
        coord2.assert_ready_for_sampling(expected_version=2)

    # Case 3: worker reports installed=False, weights_verified=False, tampered digest, or tampered
    # salt -> MUST remove_lora AND leave prior active artifact / lora_request / invalidation count
    # completely untouched!
    stub_llm.reset_result = True
    prev_artifact = worker._active_artifact
    prev_lora_req = worker._active_lora_request
    prev_inv = worker.cache_invalidation_count

    stub_llm.llm_engine.removed_ids.clear()
    stub_llm.worker_installed = False
    coord3 = AdapterPublishCoordinator(expected_ranks=worker.ranks, base_model_digest=base_digest)
    with pytest.raises(PublishBarrierError, match="failed installed-weight verification"):
        coord3.publish_and_apply_to_workers([worker], v1_dir, adapter_version=1, step=1)
    assert stub_llm.llm_engine.removed_ids == [2]
    assert worker._active_artifact == prev_artifact
    assert worker._active_lora_request == prev_lora_req
    assert worker.cache_invalidation_count == prev_inv

    stub_llm.llm_engine.removed_ids.clear()
    stub_llm.worker_installed = True
    stub_llm.worker_weights_verified = False
    coord3b = AdapterPublishCoordinator(expected_ranks=worker.ranks, base_model_digest=base_digest)
    with pytest.raises(PublishBarrierError, match="failed installed-weight verification"):
        coord3b.publish_and_apply_to_workers([worker], v1_dir, adapter_version=1, step=1)
    assert stub_llm.llm_engine.removed_ids == [2]
    assert worker._active_artifact == prev_artifact
    assert worker._active_lora_request == prev_lora_req
    assert worker.cache_invalidation_count == prev_inv

    stub_llm.llm_engine.removed_ids.clear()
    stub_llm.worker_weights_verified = True
    stub_llm.worker_tamper_digest = True
    coord4 = AdapterPublishCoordinator(expected_ranks=worker.ranks, base_model_digest=base_digest)
    with pytest.raises(PublishBarrierError, match="adapter_digest mismatch"):
        coord4.publish_and_apply_to_workers([worker], v1_dir, adapter_version=1, step=1)
    assert stub_llm.llm_engine.removed_ids == [2]
    assert worker._active_artifact == prev_artifact
    assert worker._active_lora_request == prev_lora_req
    assert worker.cache_invalidation_count == prev_inv

    stub_llm.llm_engine.removed_ids.clear()
    stub_llm.worker_tamper_digest = False
    stub_llm.worker_tamper_salt = True
    coord4b = AdapterPublishCoordinator(expected_ranks=worker.ranks, base_model_digest=base_digest)
    with pytest.raises(PublishBarrierError, match="cache_salt mismatch"):
        coord4b.publish_and_apply_to_workers([worker], v1_dir, adapter_version=1, step=1)
    assert stub_llm.llm_engine.removed_ids == [2]
    assert worker._active_artifact == prev_artifact
    assert worker._active_lora_request == prev_lora_req
    assert worker.cache_invalidation_count == prev_inv

    stub_llm.llm_engine.removed_ids.clear()
    stub_llm.worker_tamper_salt = False
    stub_llm.worker_bad_live_digest = True
    coord4c = AdapterPublishCoordinator(expected_ranks=worker.ranks, base_model_digest=base_digest)
    with pytest.raises(PublishBarrierError, match="invalid installed_weights_digest"):
        coord4c.publish_and_apply_to_workers([worker], v1_dir, adapter_version=1, step=1)
    assert stub_llm.llm_engine.removed_ids == [2]
    assert worker._active_artifact == prev_artifact

    stub_llm.llm_engine.removed_ids.clear()
    stub_llm.worker_bad_live_digest = False
    stub_llm.worker_base_weights_intact = False
    coord4e = AdapterPublishCoordinator(expected_ranks=worker.ranks, base_model_digest=base_digest)
    with pytest.raises(PublishBarrierError, match="frozen base-weight mutation"):
        coord4e.publish_and_apply_to_workers([worker], v1_dir, adapter_version=1, step=1)
    assert stub_llm.llm_engine.removed_ids == [2]
    assert worker._active_artifact == prev_artifact
    with pytest.raises(PublishBarrierError, match="awaiting ACK"):
        coord4e.assert_ready_for_sampling(expected_version=1)

    stub_llm.llm_engine.removed_ids.clear()
    stub_llm.worker_base_weights_intact = True
    stub_llm.rpc_raise_on_verify = True
    coord4d = AdapterPublishCoordinator(expected_ranks=worker.ranks, base_model_digest=base_digest)
    with pytest.raises(RuntimeError, match="simulated collective_rpc timeout"):
        coord4d.publish_and_apply_to_workers([worker], v1_dir, adapter_version=1, step=1)
    assert stub_llm.llm_engine.removed_ids == [2]
    assert worker._active_artifact == prev_artifact

    # Case 4: worker missing RL_KERNEL_MODE in process env fails closed at worker init!
    stub_llm.rpc_raise_on_verify = False
    stub_llm.worker_mode = None
    with pytest.raises(ModePropagationError, match="did not receive RL_KERNEL_MODE"):
        VllmHy41RolloutWorker(llm=stub_llm, base_model_digest=base_digest, owns_engine=False)


def test_hy41_i4_three_view_anti_echo_and_rl_kernel_mode_audit_cpu():
    """Verify actor score echo rejection and RL_KERNEL_MODE Off/Audit/Strict/Auto semantics."""
    # 1. Three-view drift & anti-echo verification.
    lp_vals = [-1.25, -0.5, -2.0]
    lp_bytes = pack_fp32_logprobs(lp_vals)
    ledger = {
        "req-0": WorkerLedgerEntry("cap-roll-0", (10, 20, 30), lp_bytes, 0, "dig-v0"),
    }
    good_rec = RolloutSampleRecord(
        "req-0", (1, 2), (10, 20, 30), lp_bytes, 0, "dig-v0", "cap-roll-0"
    )
    verify_rollout_source(good_rec, ledger)

    old_lp = torch.tensor([[-1.25, -0.5, -2.0]])
    actor_lp = torch.tensor([[-1.24, -0.5, -2.01]])
    mask = torch.tensor([[1.0, 1.0, 1.0]])
    rep = build_three_view_drift_report(
        adapter_version=0,
        adapter_digest="dig-v0",
        rollout_records=[good_rec],
        rollout_ledger=ledger,
        old_policy_log_probs=old_lp,
        grad_actor_log_probs=actor_lp,
        response_mask=mask,
        old_policy_capture_id="old-0",
        grad_actor_capture_id="grad-0",
    )
    assert rep.rollout_vs_old_policy.exact_bit_matches == 3
    assert rep.rollout_vs_grad_actor.max_abs_diff == pytest.approx(0.01, abs=1e-5)

    # Negative control: actor score echo (forged bytes or forged capture_id) rejected!
    echo_bytes_rec = RolloutSampleRecord(
        "req-0",
        (1, 2),
        (10, 20, 30),
        pack_fp32_logprobs([-1.24, -0.5, -2.01]),
        0,
        "dig-v0",
        "cap-roll-0",
    )
    with pytest.raises(Hy41LiveSmokeError, match="actor score echo rejected"):
        verify_rollout_source(echo_bytes_rec, ledger)

    echo_cap_rec = RolloutSampleRecord(
        "req-0", (1, 2), (10, 20, 30), lp_bytes, 0, "dig-v0", "old-0"
    )
    with pytest.raises(Hy41LiveSmokeError, match="capture_id mismatch"):
        verify_rollout_source(echo_cap_rec, ledger)

    # 2. RL_KERNEL_MODE Off / Audit / Strict / Auto propagation & forced-fallback audit.
    _, actor_env = propagate_rl_kernel_mode(RLKernelMode.STRICT, env={})
    _, rollout_env = propagate_rl_kernel_mode(RLKernelMode.STRICT, env={})
    assert (
        verify_cross_component_mode_propagation(actor_env, rollout_env).mode == RLKernelMode.STRICT
    )

    # Split-brain mode mismatch across actor/rollout fails closed.
    _, mismatched_rollout = propagate_rl_kernel_mode(RLKernelMode.OFF, env={})
    with pytest.raises(ModePropagationError, match="Split-brain"):
        verify_cross_component_mode_propagation(actor_env, mismatched_rollout)

    # Strict mode rejects forced fallback fail-closed.
    strict_auditor = Hy41ModeAuditor(RLKernelMode.STRICT)
    with pytest.raises(StrictModeFallbackError, match="RL_KERNEL_MODE=strict rejected fallback"):
        strict_auditor.record_dispatch(
            "actor",
            "gated_mla",
            requested_backend="rl_kernel_triton",
            executed_backend="torch_eager",
            is_fallback=True,
            fallback_reason="forced fallback negative control",
        )

    # Audit mode records fallback without crashing (report_only=True).
    audit_auditor = Hy41ModeAuditor(RLKernelMode.AUDIT)
    audit_auditor.record_dispatch(
        "rollout",
        "gated_mla",
        requested_backend="rl_kernel_triton",
        executed_backend="torch_eager",
        is_fallback=True,
        fallback_reason="audit telemetry test",
    )
    assert audit_auditor.summary()["fallback_count"] == 1
    assert audit_auditor.summary()["report_only"] is True
    assert audit_auditor.summary()["audit_scope"] == AUDIT_SCOPE_NATIVE_SMOKE
    assert audit_auditor.summary()["dispatch_source"] == DISPATCH_SOURCE_DECLARATION

    # Auto mode records P/P execution cleanly.
    auto_auditor = Hy41ModeAuditor(RLKernelMode.AUTO)
    auto_auditor.record_dispatch(
        "actor",
        "gated_mla",
        requested_backend="auto",
        executed_backend="native_eager",
        is_fallback=False,
    )
    assert auto_auditor.summary()["case_id"] == "P/P"

    # Off mode verifies 0-bit native parity, rejects unexpected observed backward_runtime ops,
    # and rejects NaN/Inf/empty/negative atol & RL-Kernel ops.
    off_auditor = Hy41ModeAuditor(RLKernelMode.OFF)
    reset_backward_runtime()
    assert off_auditor.observe_backward_runtime() == {}
    record_backward("det_gemm", kernel_id="test.strict.gemm", impl="test_strict", family="triton")
    try:
        with pytest.raises(ModePropagationError, match="observed unexpected RL-Kernel backward"):
            off_auditor.observe_backward_runtime()
    finally:
        reset_backward_runtime()
    baseline = torch.tensor([-1.0, -2.5, -0.25], dtype=torch.float32)
    assert off_auditor.verify_off_mode_native_parity(baseline.clone(), baseline, atol=0.0) == 0.0
    nan_out = torch.tensor([float("nan"), -2.5, -0.25], dtype=torch.float32)
    with pytest.raises(ModePropagationError, match="non-finite"):
        off_auditor.verify_off_mode_native_parity(nan_out, baseline, atol=0.0)
    with pytest.raises(ModePropagationError, match="empty tensors"):
        off_auditor.verify_off_mode_native_parity(torch.empty(0), torch.empty(0), atol=0.0)
    with pytest.raises(ModePropagationError, match="atol must be finite >= 0"):
        off_auditor.verify_off_mode_native_parity(baseline, baseline, atol=-1e-3)
    with pytest.raises(ModePropagationError, match="Invalid RL_KERNEL_MODE"):
        verify_cross_component_mode_propagation(
            {"RL_KERNEL_MODE": "bogus_mode"}, {"RL_KERNEL_MODE": "off"}
        )
    with pytest.raises(ModePropagationError, match="RL_KERNEL_MODE=off forbids"):
        off_auditor.record_dispatch(
            "actor",
            "gated_mla",
            requested_backend="rl_kernel_triton",
            executed_backend="rl_kernel_triton",
            used_rl_kernel=True,
        )


def test_hy41_i4_drift_edge_cases_logical_join_and_env_isolation_cpu(
    monkeypatch: pytest.MonkeyPatch,
):
    """Negative tests: signed zero, empty mask, NaN/Inf, padding, logical join, env isolation."""
    # 1. Signed zero (+0.0 vs -0.0): max_abs_diff == 0.0 but exact_bit_matches == 0.
    pos_zero = torch.tensor([0.0, -1.0], dtype=torch.float32)
    neg_zero = torch.tensor([-0.0, -1.0], dtype=torch.float32)
    m2 = torch.tensor([1.0, 1.0])
    sz_stats = compute_pairwise_drift("signed_zero", pos_zero, neg_zero, m2)
    assert sz_stats.max_abs_diff == 0.0
    assert sz_stats.exact_bit_matches == 1  # only -1.0 matches bitwise; +0.0 != -0.0

    # 2. Empty mask fails closed.
    with pytest.raises(Hy41LiveSmokeError, match="Zero active tokens"):
        compute_pairwise_drift("empty", pos_zero, pos_zero, torch.zeros_like(m2))

    # 3. Matching NaN bits, Inf values, and non-binary/NaN masks MUST fail closed!
    nan_t = torch.tensor([float("nan"), -1.0], dtype=torch.float32)
    with pytest.raises(Hy41LiveSmokeError, match="Non-finite"):
        compute_pairwise_drift("nan_pair", nan_t, nan_t.clone(), m2)
    inf_t = torch.tensor([float("-inf"), -1.0], dtype=torch.float32)
    with pytest.raises(Hy41LiveSmokeError, match="Non-finite"):
        compute_pairwise_drift("inf_pair", inf_t, inf_t.clone(), m2)
    with pytest.raises(Hy41LiveSmokeError, match="Non-finite values in response_mask"):
        compute_pairwise_drift(
            "nan_mask", pos_zero, pos_zero, torch.tensor([float("nan"), 1.0], dtype=torch.float32)
        )
    with pytest.raises(Hy41LiveSmokeError, match="strictly binary 0/1"):
        compute_pairwise_drift(
            "frac_mask", pos_zero, pos_zero, torch.tensor([0.5, 1.0], dtype=torch.float32)
        )

    # 4. RFC #1408 §6.1 logical-key join: permuted rollout records align by
    #    (target_id, logical_pos, policy_version, reasoning_effort), and padding-mask
    #    active beyond short rollout length fails closed!
    lp_a = [-1.0, -2.0, -3.0]
    lp_b = [-0.5, -1.5]
    bytes_a = pack_fp32_logprobs(lp_a)
    bytes_b = pack_fp32_logprobs(lp_b)
    ledger = {
        "req-a": WorkerLedgerEntry("cap-a", (10, 11, 12), bytes_a, 1, "dig-v1"),
        "req-b": WorkerLedgerEntry("cap-b", (20, 21), bytes_b, 1, "dig-v1"),
    }
    rec_a = RolloutSampleRecord(
        "req-a",
        (1,),
        (10, 11, 12),
        bytes_a,
        1,
        "dig-v1",
        "cap-a",
        target_id="traj-A",
        reasoning_effort="high",
    )
    rec_b = RolloutSampleRecord(
        "req-b",
        (2,),
        (20, 21),
        bytes_b,
        1,
        "dig-v1",
        "cap-b",
        target_id="traj-B",
        reasoning_effort="low",
    )
    # Actor rows are [traj-B, traj-A] (reversed vs rollout_records=[rec_a, rec_b]).
    old_lp = torch.tensor([[-0.5, -1.5, 0.0], [-1.0, -2.0, -3.0]], dtype=torch.float32)
    actor_lp = old_lp.clone()
    good_mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]], dtype=torch.float32)
    rep_perm = build_three_view_drift_report(
        adapter_version=1,
        adapter_digest="dig-v1",
        rollout_records=[rec_a, rec_b],
        rollout_ledger=ledger,
        old_policy_log_probs=old_lp,
        grad_actor_log_probs=actor_lp,
        response_mask=good_mask,
        old_policy_capture_id="old-perm",
        grad_actor_capture_id="grad-perm",
        actor_row_keys=[("traj-B", 1, "low"), ("traj-A", 1, "high")],
    )
    assert rep_perm.rollout_vs_old_policy.num_tokens == 5
    assert rep_perm.rollout_vs_old_policy.exact_bit_matches == 5

    # Mismatched reasoning_effort or policy_version fails logical-key join closed!
    with pytest.raises(Hy41LiveSmokeError, match="Logical-key join failed"):
        build_three_view_drift_report(
            adapter_version=1,
            adapter_digest="dig-v1",
            rollout_records=[rec_a, rec_b],
            rollout_ledger=ledger,
            old_policy_log_probs=old_lp,
            grad_actor_log_probs=actor_lp,
            response_mask=good_mask,
            old_policy_capture_id="old-bad-eff",
            grad_actor_capture_id="grad-bad-eff",
            actor_row_keys=[("traj-B", 1, "high"), ("traj-A", 1, "high")],
        )
    with pytest.raises(Hy41LiveSmokeError, match="policy_version"):
        build_three_view_drift_report(
            adapter_version=1,
            adapter_digest="dig-v1",
            rollout_records=[rec_a, rec_b],
            rollout_ledger=ledger,
            old_policy_log_probs=old_lp,
            grad_actor_log_probs=actor_lp,
            response_mask=good_mask,
            old_policy_capture_id="old-bad-ver",
            grad_actor_capture_id="grad-bad-ver",
            actor_row_keys=[("traj-B", 0, "low"), ("traj-A", 1, "high")],
        )

    # Active response_mask on padded position past short rollout (traj-B len=2, col 2 active).
    bad_pad_mask = torch.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]], dtype=torch.float32)
    with pytest.raises(Hy41LiveSmokeError, match="Padding-mask violation"):
        build_three_view_drift_report(
            adapter_version=1,
            adapter_digest="dig-v1",
            rollout_records=[rec_a, rec_b],
            rollout_ledger=ledger,
            old_policy_log_probs=old_lp,
            grad_actor_log_probs=actor_lp,
            response_mask=bad_pad_mask,
            old_policy_capture_id="old-bad-pad",
            grad_actor_capture_id="grad-bad-pad",
            actor_row_keys=[("traj-B", 1, "low"), ("traj-A", 1, "high")],
        )

    # Partial response_mask dropping a rollout token (hiding drift at traj-B pos 1) MUST fail!
    drifting_old_lp = old_lp.clone()
    drifting_old_lp[0, 1] = -99.0
    partial_mask = torch.tensor([[1.0, 0.0, 0.0], [1.0, 1.0, 1.0]], dtype=torch.float32)
    with pytest.raises(Hy41LiveSmokeError, match="One-to-one logical-key violation"):
        build_three_view_drift_report(
            adapter_version=1,
            adapter_digest="dig-v1",
            rollout_records=[rec_a, rec_b],
            rollout_ledger=ledger,
            old_policy_log_probs=drifting_old_lp,
            grad_actor_log_probs=drifting_old_lp,
            response_mask=partial_mask,
            old_policy_capture_id="old-partial",
            grad_actor_capture_id="grad-partial",
            actor_row_keys=[("traj-B", 1, "low"), ("traj-A", 1, "high")],
        )

    # Duplicate actor_row_keys (matching traj-A twice and ignoring traj-B) MUST fail!
    with pytest.raises(Hy41LiveSmokeError, match="duplicate entries"):
        build_three_view_drift_report(
            adapter_version=1,
            adapter_digest="dig-v1",
            rollout_records=[rec_a, rec_b],
            rollout_ledger=ledger,
            old_policy_log_probs=old_lp,
            grad_actor_log_probs=actor_lp,
            response_mask=good_mask,
            old_policy_capture_id="old-dup",
            grad_actor_capture_id="grad-dup",
            actor_row_keys=[("traj-A", 1, "high"), ("traj-A", 1, "high")],
        )

    # 5. Unset RL_KERNEL_MODE, legacy VIME_RL_KERNEL_STRICT, and subprocess mode isolation.
    monkeypatch.delenv("RL_KERNEL_MODE", raising=False)
    monkeypatch.delenv("VIME_RL_KERNEL_STRICT", raising=False)
    assert rl_kernel_mode() == RLKernelMode.STRICT
    assert strict_contract_enabled() is False

    monkeypatch.setenv("VIME_RL_KERNEL_STRICT", "1")
    assert strict_contract_enabled() is True
    monkeypatch.setenv("RL_KERNEL_MODE", "off")
    assert strict_contract_enabled() is False  # explicit RL_KERNEL_MODE overrides legacy var

    monkeypatch.delenv("RL_KERNEL_MODE", raising=False)
    monkeypatch.delenv("VIME_RL_KERNEL_STRICT", raising=False)
    assert os.environ.get("RL_KERNEL_MODE") is None
    with scoped_rl_kernel_mode(RLKernelMode.AUDIT):
        out = subprocess.check_output(
            [sys.executable, "-c", "import os; print(os.environ.get('RL_KERNEL_MODE', ''))"],
            text=True,
        ).strip()
        assert out == "audit"
    assert os.environ.get("RL_KERNEL_MODE") is None  # parent env cleanly restored!


def _write_reduced_checkpoint(root: Path, *, layout: str = "F4") -> dict[str, Any]:
    from safetensors.torch import save_file

    from rl_engine.integrations.hy41_flash.mlite_config import Hy41FlashConfig
    from rl_engine.integrations.hy41_flash.mlite_model import Hy41FlashModel

    layer_types = (
        ["deepseek_sparse_attention"] * 2 + ["sliding_attention"] * 2
        if layout == "F4"
        else ["deepseek_sparse_attention"] * 2
        + ["sliding_attention"] * 3
        + ["deepseek_sparse_attention"]
        + ["sliding_attention"] * 3
        + ["deepseek_sparse_attention"]
        + ["sliding_attention"] * 2
    )
    engram_ids = [2] if layout == "F4" else [2, 12]
    n_experts = 8 if layout == "F4" else 16
    num_layers = len(layer_types)
    text_cfg = {
        "model_type": "hy_v4_flash",
        "vocab_size": 512,
        "hidden_size": 128,
        "intermediate_size": 256,
        "moe_intermediate_size": 64,
        "routed_expert_hidden_size": 64,
        "num_hidden_layers": num_layers,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "swa_num_attention_heads": 4,
        "q_lora_rank": 64,
        "kv_lora_rank": 64,
        "qk_nope_head_dim": 32,
        "qk_rope_head_dim": 64,
        "v_head_dim": 64,
        "swa_qk_nope_head_dim": 32,
        "swa_qk_rope_head_dim": 64,
        "swa_v_head_dim": 64,
        "layer_types": layer_types,
        "mlp_layer_types": ["dense"] + ["sparse"] * (num_layers - 1),
        "first_k_dense_replace": 1,
        "n_routed_experts": n_experts,
        "n_shared_experts": 1,
        "num_experts_per_tok": 4,
        "routed_scaling_factor": 3.998,
        "norm_topk_prob": True,
        "swiglu_limit": 10.0,
        "sliding_window": 512,
        "index_topk": 2048,
        "index_head_dim": 32,
        "index_n_heads": 4,
        "compressed_indexer_compress_ratio": 4,
        "compressed_indexer_group_topk": 512,
        "enable_ihc": True,
        "hc_mult": 4,
        "hc_magnitude": 2.0,
        "hc_eps": 1e-6,
        "gated_mla": True,
        "learnable_sink": True,
        "sandwich_norm": True,
        "enable_lm_head_fp32": True,
        "engram_layer_ids": engram_ids,
        "engram_max_ngram_size": 3,
        "engram_n_embed_per_ngram": 32,
        "engram_n_head_per_ngram": 8,
        "engram_layer_head_vocab_sizes": {
            str(lid): [list(_PRIMES[:8]), list(_PRIMES[8:])] for lid in engram_ids
        },
        "engram_pad_id": 0,
        "engram_seed": 0,
        "engram_lookup_table_size": 512,
        "max_position_embeddings": 4096,
        "rms_norm_eps": 1e-5,
        "tie_word_embeddings": False,
        "rope_parameters": {
            "deepseek_sparse_attention": {
                "rope_type": "default",
                "rope_theta": 10_000_000,
                "mrope_section": [12, 10, 10],
                "mrope_interleaved": True,
            },
            "sliding_attention": {
                "rope_type": "default",
                "rope_theta": 10_000,
                "mrope_section": [12, 10, 10],
                "mrope_interleaved": True,
            },
        },
    }
    raw_cfg = {
        "model_type": "hy_v4_flash",
        "architectures": ["HYV4FlashForConditionalGeneration"],
        "text_config": text_cfg,
        "vision_config": {"model_type": "hy_v4_flash", "hidden_size": 64},
        "tie_word_embeddings": False,
    }
    cfg = Hy41FlashConfig.from_hf_dict(raw_cfg)
    model = Hy41FlashModel(cfg)
    weights: dict[str, torch.Tensor] = {}
    for name, tensor in model.state_dict().items():
        if tensor.dtype == torch.int32:
            weights[name] = torch.arange(tensor.numel(), dtype=torch.int32).reshape_as(tensor)
            continue
        h = hashlib.sha256(f"i4:{layout}:{name}".encode()).digest()
        gen = torch.Generator().manual_seed(int.from_bytes(h[:8], "little") >> 1)
        if name.endswith("weight") and "norm" in name:
            val = torch.ones(tensor.shape, dtype=torch.float32)
        elif name.endswith("hc_scale") or name.endswith("hc_head_scale"):
            val = torch.ones(tensor.shape, dtype=torch.float32)
        else:
            val = torch.randn(tensor.shape, generator=gen, dtype=torch.float32) * 0.05
        weights[name] = val.to(tensor.dtype).contiguous()
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps(raw_cfg, indent=2), encoding="utf-8")
    save_file(weights, str(root / "model.safetensors"), metadata={"format": "pt"})
    return raw_cfg


@pytest.mark.skipif(
    not (_full_stack_available() and torch.cuda.is_available()),
    reason="requires I1 (row 23), I2 (row 24), real verl + megatron.lite, and CUDA GPU",
)
@pytest.mark.parametrize("layout", ["F4", "F12"])
def test_hy41_i4_live_sync_smoke_v0_to_v1_three_view_drift_gpu(tmp_path: Path, layout: str):
    """Run full v0 -> GRPO step -> publish v1 + 2-rank ACK -> fresh v1 rollout on GPU."""
    import torch.distributed as dist

    from rl_engine.integrations.hy41_flash.lora_freeze_and_export import (
        build_expert_layer_lora_targets,
    )
    from rl_engine.integrations.hy41_flash.mlite_registry import unregister_hy41_mlite_model

    ckpt_dir = tmp_path / f"ckpt_{layout.lower()}"
    raw_cfg = _write_reduced_checkpoint(ckpt_dir, layout=layout)
    n_experts = int(raw_cfg["text_config"]["n_routed_experts"])

    started_pg = False
    try:
        if not dist.is_initialized():
            dist.init_process_group(
                backend="nccl",
                init_method=f"tcp://127.0.0.1:{_free_port()}",
                world_size=1,
                rank=0,
            )
            started_pg = True

        lora_targets = (
            "model.layers.0.self_attn.q_a_proj",
            "model.layers.0.self_attn.linear_gate",
            "model.layers.1.mlp.routed_expert_down_proj",
            "model.layers.1.mlp.routed_expert_up_proj",
        ) + build_expert_layer_lora_targets(1, n_routed_experts=n_experts)

        p0 = [7, 19, 31, 43]
        p1 = [11, 23, 37, 53, 67]
        prev_mode_env = os.environ.get("RL_KERNEL_MODE")
        report = run_hy41_live_sync_smoke(
            hf_model_path=ckpt_dir,
            work_dir=tmp_path / f"run_{layout.lower()}",
            lora_targets=lora_targets,
            prompts=[p0, p0, p1, p1],
            rewards=[10.0, 8.0, 2.0, 0.0],
            n_routed_experts=n_experts,
            layout=layout,
            lora_rank=4,
            lora_alpha=8.0,
            lr=2e-2,
            max_new_tokens=5,
            num_rollout_ranks=2,
            dtype="bfloat16",
            mode=RLKernelMode.OFF,
        )
        assert os.environ.get("RL_KERNEL_MODE") == prev_mode_env
        assert report.v0_adapter_digest != report.v1_adapter_digest
        assert report.v0_ack_ranks == (0, 1)
        assert report.v1_ack_ranks == (0, 1)
        assert report.v0_adapter_digest in report.v1_invalidated_digests
        assert report.lora_max_abs_delta > 0.0
        assert report.v0_vs_v1_rollout_logprob_shift > 0.0
        # Native BF16 (RL_KERNEL_MODE=off) exhibits finite batch-shape GEMM & BF16-LoRA-export
        # quantization drift between per-sequence decode rollout and packed-THD FP32-LoRA actor,
        # while old-policy == grad-actor and v1 rollout stays far closer to v1 actor than to v0.
        assert report.v0_drift.rollout_vs_old_policy.max_abs_diff < 5e-2
        assert report.v0_drift.old_policy_vs_grad_actor.max_abs_diff < 1e-4
        assert report.v1_drift.rollout_vs_old_policy.max_abs_diff < 1e-1
        assert (
            report.v1_drift.rollout_vs_old_policy.max_abs_diff
            < report.v0_vs_v1_rollout_logprob_shift
        )
        assert report.v1_drift.old_policy_vs_grad_actor.max_abs_diff < 1e-4
        assert report.mode_audit["mode"] == "off"
        assert report.mode_audit["fallback_count"] == 0
        assert len(report.mode_audit["worker_runtime_info"]) == 2
        assert all(w["rl_kernel_mode"] == "off" for w in report.mode_audit["worker_runtime_info"])
        # JSON serializable drift report check.
        serialized = json.dumps(report.to_dict(), indent=2)
        assert '"v0_drift"' in serialized and '"v1_drift"' in serialized

        if layout == "F4":
            # Strict mode on native backend MUST fail closed with StrictModeFallbackError!
            with pytest.raises(StrictModeFallbackError, match="RL_KERNEL_MODE=strict rejected"):
                run_hy41_live_sync_smoke(
                    hf_model_path=ckpt_dir,
                    work_dir=tmp_path / "run_f4_strict",
                    lora_targets=lora_targets,
                    prompts=[p0, p0],
                    rewards=[1.0, 0.0],
                    n_routed_experts=n_experts,
                    layout=layout,
                    lora_rank=4,
                    lora_alpha=8.0,
                    lr=2e-2,
                    max_new_tokens=3,
                    num_rollout_ranks=1,
                    dtype="bfloat16",
                    mode=RLKernelMode.STRICT,
                )
            assert os.environ.get("RL_KERNEL_MODE") == prev_mode_env

            # Audit mode records native fallbacks cleanly without crashing.
            audit_rep = run_hy41_live_sync_smoke(
                hf_model_path=ckpt_dir,
                work_dir=tmp_path / "run_f4_audit",
                lora_targets=lora_targets,
                prompts=[p0, p0],
                rewards=[1.0, 0.0],
                n_routed_experts=n_experts,
                layout=layout,
                lora_rank=4,
                lora_alpha=8.0,
                lr=2e-2,
                max_new_tokens=3,
                num_rollout_ranks=1,
                dtype="bfloat16",
                mode=RLKernelMode.AUDIT,
            )
            assert audit_rep.mode_audit["mode"] == "audit"
            assert audit_rep.mode_audit["fallback_count"] >= 2
            assert audit_rep.mode_audit["worker_runtime_info"][0]["rl_kernel_mode"] == "audit"
    finally:
        unregister_hy41_mlite_model()
        if started_pg and dist.is_initialized():
            dist.destroy_process_group()


def _write_vllm_compatible_f4_vl_checkpoint(root: Path) -> dict[str, Any]:
    """Write an F4 VL checkpoint with vLLM hy_v4_flash kernel-compatible head/KV dims."""
    from safetensors.torch import save_file

    from rl_engine.integrations.hy41_flash.mlite_config import Hy41FlashConfig
    from rl_engine.integrations.hy41_flash.mlite_model import Hy41FlashModel

    text_cfg = {
        "model_type": "hy_v4_flash",
        "dtype": "bfloat16",
        "vocab_size": 4096,
        "hidden_size": 512,
        "intermediate_size": 1024,
        "moe_intermediate_size": 256,
        "routed_expert_hidden_size": 256,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "swa_num_attention_heads": 8,
        "q_lora_rank": 256,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 192,
        "qk_rope_head_dim": 64,
        "qk_head_dim": 256,
        "head_dim": 64,
        "v_head_dim": 256,
        "swa_qk_nope_head_dim": 192,
        "swa_qk_rope_head_dim": 64,
        "swa_qk_head_dim": 256,
        "swa_v_head_dim": 256,
        "layer_types": ["deepseek_sparse_attention"] * 2 + ["sliding_attention"] * 2,
        "mlp_layer_types": ["dense"] + ["sparse"] * 3,
        "first_k_dense_replace": 1,
        "n_routed_experts": 32,
        "n_shared_experts": 1,
        "num_experts_per_tok": 4,
        "n_group": 1,
        "topk_group": 1,
        "routed_scaling_factor": 3.998,
        "norm_topk_prob": True,
        "swiglu_limit": 10.0,
        "sliding_window": 512,
        "window_size": [511, 0],
        "index_topk": 2048,
        "index_head_dim": 128,
        "index_n_heads": 16,
        "use_compressed_indexer": True,
        "compressed_indexer_compress_ratio": 4,
        "compressed_indexer_num_attention_heads": 16,
        "compressed_indexer_head_dim": 128,
        "compressed_indexer_group_topk": 512,
        "compressed_indexer_candidate_topk": 2048,
        "compressed_indexer_key_pooling": "gated",
        "compressed_indexer_reuse_fine_indexer": False,
        "compressed_indexer_skip_fine_select": True,
        "enable_ihc": True,
        "hc_mult": 4,
        "hc_magnitude": 2.0,
        "hc_eps": 1e-6,
        "gated_mla": True,
        "gating_type": "elementwise",
        "learnable_sink": True,
        "sandwich_norm": True,
        "enable_lm_head_fp32": True,
        "engram_layer_ids": [2],
        "engram_max_ngram_size": 3,
        "engram_n_embed_per_ngram": 128,
        "engram_n_head_per_ngram": 8,
        "engram_layer_head_vocab_sizes": {"2": [list(_PRIMES[:8]), list(_PRIMES[8:])]},
        "engram_pad_id": 4002,
        "engram_seed": 0,
        "engram_fp8_embedding": False,
        "engram_lookup_table_size": 4096,
        "num_nextn_predict_layers": 0,
        "max_position_embeddings": 8192,
        "rms_norm_eps": 1e-5,
        "hidden_act": "silu",
        "tie_word_embeddings": False,
        "bos_token_id": 4000,
        "pad_token_id": 4002,
        "eos_token_id": 4025,
        "rope_parameters": {
            "deepseek_sparse_attention": {
                "rope_type": "default",
                "rope_theta": 10_000_000,
                "mrope_section": [12, 10, 10],
                "mrope_interleaved": True,
            },
            "sliding_attention": {
                "rope_type": "default",
                "rope_theta": 10_000,
                "mrope_section": [12, 10, 10],
                "mrope_interleaved": True,
            },
        },
    }
    raw_cfg = {
        "model_type": "hy_v4_flash",
        "dtype": "bfloat16",
        "architectures": ["HYV4FlashForConditionalGeneration"],
        "text_config": text_cfg,
        "vision_config": {
            "model_type": "hy_v4_flash",
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_channels": 3,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "out_hidden_size": 512,
            "text_hidden_size": 512,
            "hidden_act": "gelu",
            "rms_norm_eps": 1e-5,
        },
        "image_start_token_id": 4018,
        "image_end_token_id": 4019,
        "image_token_id": 4020,
        "image_newline_token_id": 4021,
        "video_start_token_id": 4022,
        "video_end_token_id": 4023,
        "video_token_id": 4024,
        "tie_word_embeddings": False,
    }
    cfg = Hy41FlashConfig.from_hf_dict(raw_cfg)
    model = Hy41FlashModel(cfg)
    fp32_markers = (
        "hc_attn_layer.",
        "hc_mlp_layer.",
        "hc_head.",
        "learnable_sink_param",
        "key_value_projection",
        "key_gate_projection",
        "intra_group_ape",
        ".mlp.gate.",
    )
    weights: dict[str, torch.Tensor] = {}
    for name, tensor in model.state_dict().items():
        if tensor.dtype == torch.int32:
            weights[name] = torch.arange(tensor.numel(), dtype=torch.int32).reshape_as(tensor)
            continue
        h = hashlib.sha256(f"i4-vllm:{name}".encode()).digest()
        gen = torch.Generator().manual_seed(int.from_bytes(h[:8], "little") >> 1)
        if name.endswith("weight") and "norm" in name:
            val = torch.ones(tensor.shape, dtype=torch.float32)
        elif name.endswith("hc_scale") or name.endswith("hc_head_scale"):
            val = torch.ones(tensor.shape, dtype=torch.float32)
        else:
            scale = 0.02 if tensor.ndim >= 2 else 0.05
            val = torch.randn(tensor.shape, generator=gen, dtype=torch.float32) * scale
        target_dtype = torch.float32 if any(m in name for m in fp32_markers) else torch.bfloat16
        weights[name] = val.to(target_dtype).contiguous()
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps(raw_cfg, indent=2), encoding="utf-8")
    save_file(weights, str(root / "model.safetensors"), metadata={"format": "pt"})
    return raw_cfg


@pytest.mark.skipif(
    not (_vllm_hy41_stack_available() and torch.cuda.is_available()),
    reason="requires real vLLM (hy_v4_flash), PR #1470 (row 25), I1/I2 (rows 23/24), and CUDA GPU",
)
def test_hy41_i4_real_vllm_verl_mlite_live_sync_smoke_gpu(tmp_path: Path):
    """Run REAL vLLM + PR #1470 + verl + MegatronLiteEngine v0->GRPO->v1 live smoke on GPU."""
    import torch.distributed as dist

    from rl_engine.integrations.hy41_flash.lora_freeze_and_export import (
        build_expert_layer_lora_targets,
    )
    from rl_engine.integrations.hy41_flash.mlite_registry import unregister_hy41_mlite_model

    ckpt_dir = tmp_path / "ckpt_f4_vllm_vl"
    raw_cfg = _write_vllm_compatible_f4_vl_checkpoint(ckpt_dir)
    n_experts = int(raw_cfg["text_config"]["n_routed_experts"])

    started_pg = False
    try:
        if not dist.is_initialized():
            dist.init_process_group(
                backend="nccl",
                init_method=f"tcp://127.0.0.1:{_free_port()}",
                world_size=1,
                rank=0,
            )
            started_pg = True

        lora_targets = (
            "model.layers.0.self_attn.q_a_proj",
            "model.layers.0.self_attn.linear_gate",
            "model.layers.1.mlp.routed_expert_down_proj",
            "model.layers.1.mlp.routed_expert_up_proj",
        ) + build_expert_layer_lora_targets(1, n_routed_experts=n_experts)

        vp0 = [7, 19, 31, 43, 59]
        prev_mode_env = os.environ.get("RL_KERNEL_MODE")
        report = run_hy41_vllm_live_sync_smoke(
            hf_model_path=ckpt_dir,
            work_dir=tmp_path / "vllm_live_run",
            lora_targets=lora_targets,
            prompts=[vp0, vp0],
            rewards=[1.0, 0.0],
            n_routed_experts=n_experts,
            layout="F4-vLLM-VL",
            lora_rank=4,
            lora_alpha=8.0,
            lr=2e-2,
            max_new_tokens=5,
            tensor_parallel_size=1,
            language_model_only=True,
            max_model_len=1024,
            gpu_memory_utilization=0.25,
            dtype="bfloat16",
            mode=RLKernelMode.OFF,
        )
        assert os.environ.get("RL_KERNEL_MODE") == prev_mode_env
        assert report.v0_adapter_digest != report.v1_adapter_digest
        assert report.v0_ack_ranks == (0,)
        assert report.v1_ack_ranks == (0,)
        assert report.v0_adapter_digest in report.v1_invalidated_digests
        assert report.lora_max_abs_delta > 0.0
        assert report.v0_vs_v1_rollout_logprob_shift > 0.0
        # Real native vLLM (BF16) vs native mLite (BF16) three-view drift report.
        assert report.v0_drift.rollout_vs_old_policy.num_tokens == 10
        assert report.v0_drift.rollout_vs_old_policy.max_abs_diff < 0.5
        assert report.v0_drift.old_policy_vs_grad_actor.max_abs_diff < 1e-4
        assert report.v1_drift.rollout_vs_old_policy.num_tokens == 10
        assert report.v1_drift.rollout_vs_old_policy.max_abs_diff < 0.5
        assert report.v1_drift.old_policy_vs_grad_actor.max_abs_diff < 1e-4
        assert report.mode_audit["mode"] == "off"
        assert report.mode_audit["fallback_count"] == 0
        assert set(report.mode_audit["components_observed"]) == {"actor", "rollout"}
        # Confirm worker runtime info came from a real spawned vLLM worker process!
        w_infos = report.mode_audit["worker_runtime_info"]
        assert len(w_infos) == 1
        assert w_infos[0]["rl_kernel_mode"] == "off"
        assert int(w_infos[0]["pid"]) != os.getpid()
        # Active v1 (id=2) is installed and superseded v0 (id=1) was evicted after ACK.
        assert w_infos[0]["installed_lora_ids"] == [2]

        # Weight-bound GPU slot ACK proof on REAL vLLM worker: load v0 into lora_int_id=1,
        # confirm rlk_verify_installed_adapter passes against v0_dir and FAILS against v1_dir
        # (proving worker ACK checks live GPU VRAM weights rather than just ID + disk path!).
        v0_dir = tmp_path / "vllm_live_run" / "adapter_v0"
        v1_dir = tmp_path / "vllm_live_run" / "adapter_v1"
        v0_base_digest = json.loads((v0_dir / "adapter_manifest.json").read_text(encoding="utf-8"))[
            "base_model_digest"
        ]
        wb_worker = VllmHy41RolloutWorker.from_checkpoint(
            hf_model_path=ckpt_dir,
            base_model_digest=v0_base_digest,
            plugin_work_dir=tmp_path / "vllm_wb_check",
            tensor_parallel_size=1,
            language_model_only=True,
            max_lora_rank=8,
            max_model_len=1024,
            gpu_memory_utilization=0.25,
            mode=RLKernelMode.OFF,
        )
        try:
            wb_coord = AdapterPublishCoordinator(
                expected_ranks=wb_worker.ranks, base_model_digest=v0_base_digest
            )
            wb_art = wb_coord.publish_version(v0_dir, adapter_version=0, step=0)
            wb_acks = wb_worker.apply_adapter_and_invalidate(wb_art)
            assert len(wb_acks) == 1
            assert len(wb_acks[0].installed_weights_digest) == 64

            # Live GPU slot 1 matches v0_dir bit-for-bit!
            rep_match = wb_worker.llm.collective_rpc(
                "rlk_verify_installed_adapter",
                args=(1, str(v0_dir), 0, wb_art.cache_salt),
            )[0]
            assert rep_match["installed"] is True
            assert rep_match["weights_verified"] is True
            assert rep_match["checked_slices"] > 0
            assert rep_match["adapter_digest"] == report.v0_adapter_digest
            assert rep_match["installed_weights_digest"] == wb_acks[0].installed_weights_digest

            # Asking slot 1 (holding v0 weights in GPU VRAM) to verify against v1_dir MUST fail!
            rep_mismatch = wb_worker.llm.collective_rpc(
                "rlk_verify_installed_adapter",
                args=(1, str(v1_dir), 1, make_adapter_cache_salt(report.v1_adapter_digest)),
            )[0]
            assert rep_mismatch["installed"] is False
            assert rep_mismatch["weights_verified"] is False
            assert rep_mismatch["adapter_digest"] == ""
            assert "diverge" in rep_mismatch["error"]
        finally:
            wb_worker.shutdown()

        # Real vLLM Strict mode must fail closed with StrictModeFallbackError!
        with pytest.raises(StrictModeFallbackError, match="RL_KERNEL_MODE=strict rejected"):
            run_hy41_vllm_live_sync_smoke(
                hf_model_path=ckpt_dir,
                work_dir=tmp_path / "vllm_live_strict",
                lora_targets=lora_targets,
                prompts=[vp0, vp0],
                rewards=[1.0, 0.0],
                n_routed_experts=n_experts,
                layout="F4-vLLM-VL",
                lora_rank=4,
                lora_alpha=8.0,
                lr=2e-2,
                max_new_tokens=3,
                tensor_parallel_size=1,
                language_model_only=True,
                max_model_len=1024,
                gpu_memory_utilization=0.25,
                dtype="bfloat16",
                mode=RLKernelMode.STRICT,
            )
        assert os.environ.get("RL_KERNEL_MODE") == prev_mode_env
    finally:
        unregister_hy41_mlite_model()
        if started_pg and dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.skipif(
    not (_full_stack_available() and torch.cuda.is_available()),
    reason="requires I1 (row 23), I2 (row 24), real verl + megatron.lite, and CUDA GPU",
)
def test_hy41_i4_multirank_bad_rank_fault_injection_blocks_sampling_gpu(tmp_path: Path):
    """Inject stale/wrong adapter and base-weight drift on 1 bad rank through full publish+ACK."""
    from rl_engine.integrations.hy41_flash.lora_freeze_and_export import (
        export_unmerged_lora_adapter,
    )

    ckpt_dir = tmp_path / "ckpt_f4_fault"
    _write_reduced_checkpoint(ckpt_dir, layout="F4")
    lora_targets = (
        "model.layers.0.self_attn.q_a_proj",
        "model.layers.0.self_attn.linear_gate",
    )

    # Export valid v0 and v1 adapters from a reference native worker's model.
    w0 = NativeHy41RolloutWorker(rank=0, hf_model_path=ckpt_dir, dtype="bfloat16", mode="off")
    w1 = NativeHy41RolloutWorker(rank=1, hf_model_path=ckpt_dir, dtype="bfloat16", mode="off")
    base_digest = w0.base_model_digest
    assert w1.base_model_digest == base_digest

    ref_worker = NativeHy41RolloutWorker(
        rank=99, hf_model_path=ckpt_dir, dtype="bfloat16", mode="off"
    )
    ref_worker.model.attach_unmerged_lora(lora_targets, rank=4, alpha=8.0, dtype=torch.float32)
    v0_dir = tmp_path / "adapter_v0"
    v1_dir = tmp_path / "adapter_v1"
    export_unmerged_lora_adapter(
        ref_worker.model,
        v0_dir,
        adapter_version=0,
        lora_rank=4,
        lora_alpha=8.0,
        base_model_digest=base_digest,
        config_fingerprint=ref_worker.cfg.config_fingerprint(),
        global_step=0,
    )
    with torch.no_grad():
        for delta in ref_worker.model._attached_lora_targets.values():
            delta.lora_b.fill_(0.05)
    export_unmerged_lora_adapter(
        ref_worker.model,
        v1_dir,
        adapter_version=1,
        lora_rank=4,
        lora_alpha=8.0,
        base_model_digest=base_digest,
        config_fingerprint=ref_worker.cfg.config_fingerprint(),
        global_step=1,
    )

    # Case A: 2 ranks commit v0 cleanly; on v1 publish, rank 0 installs v1 cleanly while rank 1
    # injects stale v0 adapter weights and emits a stale ACK -> barrier MUST fail closed and
    # block sampling on BOTH the coordinator and rank 0!
    coord_a = AdapterPublishCoordinator(expected_ranks=[0, 1], base_model_digest=base_digest)
    rec0 = coord_a.publish_and_apply_to_workers([w0, w1], v0_dir, adapter_version=0, step=0)
    assert rec0.barrier_complete
    # Sanity: sampling works on v0 after full 2-rank ACK.
    p0 = [7, 19, 31, 43]
    w0.sample_batch([p0], max_new_tokens=2, coordinator=coord_a, expected_version=0)

    orig_w1_apply = w1.apply_adapter_and_invalidate
    stale_v0_artifact = rec0.artifact

    def _inject_stale_rank1(_art):
        # Rank 1 wrongly installs stale v0 instead of v1!
        return orig_w1_apply(stale_v0_artifact)

    w1.apply_adapter_and_invalidate = _inject_stale_rank1  # type: ignore[method-assign]
    try:
        with pytest.raises(PublishBarrierError, match="Rank 1 ACK version mismatch"):
            coord_a.publish_and_apply_to_workers([w0, w1], v1_dir, adapter_version=1, step=1)
    finally:
        w1.apply_adapter_and_invalidate = orig_w1_apply  # type: ignore[method-assign]

    # Rank 0 already ACKed v1, rank 1 failed -> sampling MUST be blocked everywhere!
    assert coord_a.missing_ack_ranks() == (1,)
    with pytest.raises(PublishBarrierError, match=r"awaiting ACK from rank\(s\) \(1,\)"):
        coord_a.assert_ready_for_sampling(expected_version=1)
    with pytest.raises(PublishBarrierError, match=r"awaiting ACK from rank\(s\) \(1,\)"):
        w0.sample_batch([p0], max_new_tokens=2, coordinator=coord_a, expected_version=1)
    with pytest.raises(PublishBarrierError, match=r"awaiting ACK from rank\(s\) \(1,\)"):
        w0.sample_batch([p0], max_new_tokens=2, coordinator=coord_a, expected_version=0)
    with pytest.raises(PublishBarrierError, match=r"awaiting ACK from rank\(s\) \(1,\)"):
        w1.sample_batch([p0], max_new_tokens=2, coordinator=coord_a, expected_version=1)

    # Case B: Frozen base-weight mutation on rank 1 ONLY is caught dynamically on publish and
    # blocks sampling across all ranks!
    w0_b = NativeHy41RolloutWorker(rank=0, hf_model_path=ckpt_dir, dtype="bfloat16", mode="off")
    w1_b = NativeHy41RolloutWorker(rank=1, hf_model_path=ckpt_dir, dtype="bfloat16", mode="off")
    coord_b = AdapterPublishCoordinator(expected_ranks=[0, 1], base_model_digest=base_digest)
    coord_b.publish_and_apply_to_workers([w0_b, w1_b], v0_dir, adapter_version=0, step=0)
    with torch.no_grad():
        w1_b.model.model.embed_tokens.weight[0, 0].add_(0.5)
    with pytest.raises(PublishBarrierError, match="Rank 1 frozen base weights mutated in place"):
        coord_b.publish_and_apply_to_workers([w0_b, w1_b], v1_dir, adapter_version=1, step=1)
    assert coord_b.missing_ack_ranks() == (1,)
    with pytest.raises(PublishBarrierError, match=r"awaiting ACK from rank\(s\) \(1,\)"):
        w0_b.sample_batch([p0], max_new_tokens=2, coordinator=coord_b, expected_version=1)


@pytest.mark.skipif(
    not (
        _vllm_hy41_stack_available()
        and torch.cuda.is_available()
        and torch.cuda.device_count() >= 2
    ),
    reason="requires real vLLM (hy_v4_flash), PR #1470, I1/I2, and >=2 CUDA GPUs for TP=2",
)
def test_hy41_i4_real_vllm_tp2_multirank_smoke_and_bad_rank_fault_injection_gpu(tmp_path: Path):
    """Real 2-GPU TP=2 vLLM multi-rank publish+ACK smoke + 1-bad-rank VRAM tamper fault test."""
    from rl_engine.integrations.hy41_flash.lora_freeze_and_export import (
        build_expert_layer_lora_targets,
        export_unmerged_lora_adapter,
    )

    ckpt_dir = tmp_path / "ckpt_f4_vllm_tp2"
    raw_cfg = _write_vllm_compatible_f4_vl_checkpoint(ckpt_dir)
    n_experts = int(raw_cfg["text_config"]["n_routed_experts"])
    lora_targets = (
        "model.layers.0.self_attn.q_a_proj",
        "model.layers.0.self_attn.linear_gate",
        "model.layers.1.mlp.routed_expert_down_proj",
        "model.layers.1.mlp.routed_expert_up_proj",
    ) + build_expert_layer_lora_targets(1, n_routed_experts=n_experts)

    # Export real v0 and v1 PEFT adapters with matching frozen base_model_digest.
    ref_worker = NativeHy41RolloutWorker(
        rank=0, hf_model_path=ckpt_dir, dtype="bfloat16", device="cpu", mode="off"
    )
    base_digest = ref_worker.base_model_digest
    ref_worker.model.attach_unmerged_lora(lora_targets, rank=4, alpha=8.0, dtype=torch.float32)
    v0_dir = tmp_path / "tp2_adapter_v0"
    v1_dir = tmp_path / "tp2_adapter_v1"
    export_unmerged_lora_adapter(
        ref_worker.model,
        v0_dir,
        adapter_version=0,
        lora_rank=4,
        lora_alpha=8.0,
        base_model_digest=base_digest,
        config_fingerprint=ref_worker.cfg.config_fingerprint(),
        global_step=0,
        n_routed_experts=n_experts,
        model_config=ref_worker.cfg,
    )
    with torch.no_grad():
        for delta in ref_worker.model._attached_lora_targets.values():
            delta.lora_b.fill_(0.04)
    export_unmerged_lora_adapter(
        ref_worker.model,
        v1_dir,
        adapter_version=1,
        lora_rank=4,
        lora_alpha=8.0,
        base_model_digest=base_digest,
        config_fingerprint=ref_worker.cfg.config_fingerprint(),
        global_step=1,
        n_routed_experts=n_experts,
        model_config=ref_worker.cfg,
    )

    fault_ext_cls = (
        f"{_FaultInjectHy41I4WorkerExtension.__module__}."
        f"{_FaultInjectHy41I4WorkerExtension.__qualname__}"
    )
    tp2_worker = VllmHy41RolloutWorker.from_checkpoint(
        hf_model_path=ckpt_dir,
        base_model_digest=base_digest,
        plugin_work_dir=tmp_path / "vllm_tp2_plugin",
        tensor_parallel_size=2,
        language_model_only=True,
        max_lora_rank=8,
        max_model_len=1024,
        gpu_memory_utilization=0.25,
        mode=RLKernelMode.OFF,
        worker_extension_cls=fault_ext_cls,
    )
    try:
        assert tp2_worker.ranks == (0, 1)
        infos = tp2_worker.query_runtime_info()
        assert len(infos) == 2
        assert len({int(r["pid"]) for r in infos}) == 2
        assert all(len(str(r.get("worker_base_weights_digest", ""))) == 64 for r in infos)

        # 1. Commit v0 across BOTH TP=2 worker processes and sample cleanly.
        coord = AdapterPublishCoordinator(expected_ranks=[0, 1], base_model_digest=base_digest)
        rec0 = coord.publish_and_apply_to_workers([tp2_worker], v0_dir, adapter_version=0, step=0)
        assert rec0.barrier_complete
        assert tuple(a.rank for a in rec0.acks) == (0, 1)
        assert all(len(a.installed_weights_digest) == 64 for a in rec0.acks)
        assert all(len(a.worker_base_weights_digest) == 64 for a in rec0.acks)

        prompts = [[7, 19, 31, 43, 59], [11, 23, 37, 53, 67]]
        v0_resps, v0_recs, _ = tp2_worker.sample_batch(
            prompts, max_new_tokens=4, coordinator=coord, expected_version=0, temperature=1.0
        )
        assert len(v0_recs) == 2

        # 2. Inject a GPU VRAM LoRA tamper on RANK 1 ONLY during the FULL v1 publish+ACK path!
        #    Rank 0 holds exact v1 GPU weights; rank 1 has corrupted GPU slot weights.
        orig_add_lora = tp2_worker.llm.llm_engine.add_lora

        def _add_lora_and_tamper_rank1(req: Any) -> bool:
            ok = orig_add_lora(req)
            if ok is True:
                tamper_res = tp2_worker.llm.collective_rpc(
                    "rlk_test_tamper_rank_slot", args=(1, int(req.lora_int_id))
                )
                assert any(r["rank"] == 1 and r["tampered"] for r in tamper_res)
                assert all(r["rank"] != 0 or not r["tampered"] for r in tamper_res)
            return ok

        tp2_worker.llm.llm_engine.add_lora = _add_lora_and_tamper_rank1
        try:
            with pytest.raises(
                PublishBarrierError,
                match=r"vLLM worker rank 1 failed installed-weight verification.*diverge",
            ):
                coord.publish_and_apply_to_workers([tp2_worker], v1_dir, adapter_version=1, step=1)
        finally:
            tp2_worker.llm.llm_engine.add_lora = orig_add_lora

        # Rollback verified: lora_int_id=2 removed from BOTH ranks, active version stays v0 on
        # worker, AND sampling is BLOCKED on coordinator + worker until resolved!
        post_fault_infos = tp2_worker.query_runtime_info()
        assert all(2 not in r["installed_lora_ids"] for r in post_fault_infos)
        assert coord.missing_ack_ranks() == (0, 1)
        with pytest.raises(PublishBarrierError, match=r"awaiting ACK from rank\(s\) \(0, 1\)"):
            coord.assert_ready_for_sampling(expected_version=1)
        with pytest.raises(PublishBarrierError, match=r"awaiting ACK from rank\(s\) \(0, 1\)"):
            tp2_worker.sample_batch(
                prompts, max_new_tokens=4, coordinator=coord, expected_version=1
            )
        with pytest.raises(PublishBarrierError, match=r"awaiting ACK from rank\(s\) \(0, 1\)"):
            tp2_worker.sample_batch(
                prompts, max_new_tokens=4, coordinator=coord, expected_version=0
            )

        # 3. Clean v1 publish on fresh coordinator succeeds across BOTH ranks and shifts logprobs!
        coord_clean = AdapterPublishCoordinator(
            expected_ranks=[0, 1], base_model_digest=base_digest
        )
        rec1 = coord_clean.publish_and_apply_to_workers(
            [tp2_worker], v1_dir, adapter_version=1, step=1
        )
        assert rec1.barrier_complete and tuple(a.rank for a in rec1.acks) == (0, 1)
        v1_on_v0 = tp2_worker.score_trajectories(
            prompts, v0_resps, coordinator=coord_clean, expected_version=1
        )
        v0_vec = torch.tensor([v for r in v0_recs for v in r.values()], dtype=torch.float32)
        v1_vec = torch.tensor([v for row in v1_on_v0 for v in row], dtype=torch.float32)
        shift = float((v1_vec - v0_vec).abs().max().item())
        assert shift > 0.0, f"Expected nonzero v0->v1 TP=2 shift, got {shift}"
    finally:
        tp2_worker.shutdown()


def test_hy41_i4_native_worker_unprefixed_keys_and_nonvacuous_mode_propagation(tmp_path: Path):
    """Native worker accepts unprefixed safetensors keys & reports its own configured mode."""
    from safetensors.torch import load_file, save_file

    from rl_engine.integrations.hy41_flash.adapter_publish import AdapterPublishCoordinator
    from rl_engine.integrations.hy41_flash.live_sync_smoke import NativeHy41RolloutWorker
    from rl_engine.integrations.hy41_flash.lora_freeze_and_export import (
        compute_base_model_digest,
        export_unmerged_lora_adapter,
    )
    from rl_engine.integrations.hy41_flash.mlite_config import Hy41FlashConfig
    from rl_engine.integrations.hy41_flash.mlite_model import Hy41FlashModel
    from rl_engine.integrations.hy41_flash.mode_audit import (
        ModePropagationError,
        RLKernelMode,
        scoped_rl_kernel_mode,
        verify_cross_component_mode_propagation,
    )

    ckpt_dir = tmp_path / "ckpt_unprefixed"
    raw_cfg = _write_reduced_checkpoint(ckpt_dir, layout="F4")
    n_experts = int(raw_cfg["text_config"]["n_routed_experts"])
    targets = ("model.layers.0.self_attn.q_a_proj",)

    # 1. Construct worker with mode=AUDIT while ambient os.environ is OFF -> worker MUST report
    #    AUDIT (not ambient OFF), making cross-component mode propagation checks non-vacuous!
    with scoped_rl_kernel_mode(RLKernelMode.OFF):
        worker = NativeHy41RolloutWorker(
            rank=0,
            hf_model_path=ckpt_dir,
            dtype="float32",
            device="cpu",
            mode=RLKernelMode.AUDIT,
        )
        info = worker.query_runtime_info()
        assert info["rl_kernel_mode"] == "audit"
        with pytest.raises(ModePropagationError):
            verify_cross_component_mode_propagation(
                os.environ, {"RL_KERNEL_MODE": info["rl_kernel_mode"]}
            )

        # 2. Export a valid PEFT adapter, then strip `base_model.model.` prefixes from safetensors
        #    (matching adapter_publish & PR #1470 optional-prefix regex) -> MUST pass both
        #    coordinator validation and NativeHy41RolloutWorker ACK!
        cfg = Hy41FlashConfig.from_hf(ckpt_dir)
        ref_model = Hy41FlashModel(cfg)
        from rl_engine.integrations.hy41_flash.mlite_checkpoint import load_hf_weights

        load_hf_weights(ref_model, ckpt_dir, cfg)
        base_digest = compute_base_model_digest(ref_model)
        ref_model.attach_unmerged_lora(targets, rank=4, alpha=8.0, dtype=torch.float32)
        prefixed_dir = tmp_path / "adapter_prefixed"
        export_unmerged_lora_adapter(
            ref_model,
            prefixed_dir,
            adapter_version=0,
            lora_rank=4,
            lora_alpha=8.0,
            base_model_digest=base_digest,
            config_fingerprint=cfg.config_fingerprint(),
            global_step=0,
            n_routed_experts=n_experts,
            model_config=cfg,
        )
        unprefixed_dir = tmp_path / "adapter_unprefixed"
        unprefixed_dir.mkdir(parents=True, exist_ok=True)
        (unprefixed_dir / "adapter_config.json").write_text(
            (prefixed_dir / "adapter_config.json").read_text(encoding="utf-8"), encoding="utf-8"
        )
        raw_t = load_file(str(prefixed_dir / "adapter_model.safetensors"))
        stripped = {k.removeprefix("base_model.model."): v for k, v in raw_t.items()}
        save_file(stripped, str(unprefixed_dir / "adapter_model.safetensors"))
        from rl_engine.integrations.hy41_flash.adapter_publish import compute_adapter_digest

        m_data = json.loads((prefixed_dir / "adapter_manifest.json").read_text(encoding="utf-8"))
        m_data["adapter_digest"] = compute_adapter_digest(unprefixed_dir)
        (unprefixed_dir / "adapter_manifest.json").write_text(
            json.dumps(m_data, indent=2), encoding="utf-8"
        )

        coord = AdapterPublishCoordinator(expected_ranks=[0], base_model_digest=base_digest)
        receipt = coord.publish_and_apply_to_workers(
            [worker], unprefixed_dir, adapter_version=0, step=0
        )
        assert receipt.barrier_complete
        assert receipt.acks[0].executed_mode == "audit"


def test_hy41_i4_vllm_worker_evicts_superseded_lora_across_three_versions(tmp_path: Path):
    """Publishing v0 -> v1 -> v2 with max_loras=2 evicts superseded adapters after ACK."""
    from safetensors.torch import save_file

    from rl_engine.integrations.hy41_flash.adapter_publish import (
        AdapterPublishCoordinator,
        compute_adapter_digest,
        make_adapter_cache_salt,
    )
    from rl_engine.integrations.hy41_flash.live_sync_smoke import VllmHy41RolloutWorker
    from rl_engine.integrations.hy41_flash.mode_audit import RLKernelMode, rl_kernel_mode_policy

    base_digest = "a" * 64
    targets = ["model.layers.0.self_attn.q_a_proj"]

    def _make_adapter(ver: int) -> Path:
        ad_dir = tmp_path / f"v{ver}"
        ad_dir.mkdir(parents=True, exist_ok=True)
        cfg = {
            "peft_type": "LORA",
            "r": 4,
            "lora_alpha": 8.0,
            "target_modules": targets,
            "hy41_adapter_version": ver,
            "hy41_unmerged": True,
        }
        (ad_dir / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")
        save_file(
            {
                f"base_model.model.{targets[0]}.lora_A.weight": torch.full(
                    (4, 16), float(ver + 1), dtype=torch.bfloat16
                ),
                f"base_model.model.{targets[0]}.lora_B.weight": torch.full(
                    (8, 4), float(ver + 1), dtype=torch.bfloat16
                ),
            },
            str(ad_dir / "adapter_model.safetensors"),
        )
        return ad_dir

    class _BoundedSlotEngine:
        def __init__(self, max_loras: int = 2) -> None:
            self.max_loras = max_loras
            self.loaded: dict[int, str] = {}

        def add_lora(self, req: Any) -> bool:
            aid = int(req.lora_int_id)
            if aid not in self.loaded and len(self.loaded) >= self.max_loras:
                return False
            self.loaded[aid] = str(req.lora_path)
            return True

        def remove_lora(self, lora_int_id: int) -> bool:
            return self.loaded.pop(int(lora_int_id), None) is not None

    class _BoundedSlotLLM:
        def __init__(self) -> None:
            self.llm_engine = _BoundedSlotEngine(max_loras=2)

        def reset_prefix_cache(self) -> bool:
            return True

        def collective_rpc(self, method: str, args: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
            assert method == "rlk_verify_installed_adapter"
            lid, ad_dir, ver, salt = args
            digest = compute_adapter_digest(ad_dir)
            return [
                {
                    "rank": 0,
                    "pid": 1234,
                    "installed": int(lid) in self.llm_engine.loaded,
                    "weights_verified": True,
                    "base_weights_intact": True,
                    "worker_base_weights_digest": base_digest,
                    "manifest_base_model_digest": base_digest,
                    "checked_slices": 1,
                    "installed_weights_digest": "b" * 64,
                    "error": "",
                    "lora_int_id": int(lid),
                    "adapter_version": int(ver),
                    "adapter_digest": digest,
                    "cache_salt": make_adapter_cache_salt(digest),
                    "rl_kernel_mode": "off",
                    "unmerged": True,
                }
            ]

    worker = VllmHy41RolloutWorker.__new__(VllmHy41RolloutWorker)
    worker.llm = _BoundedSlotLLM()
    worker.base_model_digest = base_digest
    worker.policy = rl_kernel_mode_policy(RLKernelMode.OFF)
    worker.ranks = (0,)
    worker._boot_worker_base_digests = {0: base_digest}
    worker._active_artifact = None
    worker._active_lora_request = None
    worker.cache_invalidation_count = 0

    coord = AdapterPublishCoordinator(expected_ranks=[0], base_model_digest=base_digest)
    for ver in (0, 1, 2, 3):
        rec = coord.publish_and_apply_to_workers(
            [worker], _make_adapter(ver), adapter_version=ver, step=ver
        )
        assert rec.barrier_complete
        # Only the active adapter remains loaded after evicting superseded versions!
        assert list(worker.llm.llm_engine.loaded.keys()) == [ver + 1]
