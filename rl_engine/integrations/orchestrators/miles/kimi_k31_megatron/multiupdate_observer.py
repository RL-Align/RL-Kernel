# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #924 row 54: observe a Miles Kimi-K3.1 run's optimizer updates and weight syncs.

Installed by the item-39 bootstrap when ``RL_KERNEL_KIMI_K31_MULTIUPDATE_DIR`` is set, in
the native and the strict arm alike (it never changes the arithmetic). It wraps four
Miles functions and one SGLang method at import time; no Miles or SGLang file changes:

``miles.backends.megatron_utils.model.train_one_step``
    one line per optimizer step: grad norm, ``update_successful``, loss.
``miles.backends.training_utils.weight_update.updater.WeightUpdater``
    at every ``update_weights(version)``: the per-shard checksum of every trainer LoRA
    shard (#979 ``audit_adapter_shard``: digest, changed elements and max |delta| against
    the previous sync) and of every frozen base shard (#979 freeze guard), read from the
    weights Miles syncs from; and the SHA-256 of every adapter tensor in the HF layout the
    trainer streams, taken from the bucket before the protocol sends it.
``miles.backends.megatron_utils.actor.log_rollout_data``
    per sample on the PP-last / TP-0 ranks: sample index, the engine weight version that
    generated it, response tokens, the trainer's independently recomputed selected-token
    logprob (Miles' forward-only pass on this rollout, before the optimizer step, i.e. the
    same policy version) and the rollout's logprob, as raw FP32 bits.
``sglang...scheduler_components.weight_updater.SchedulerWeightUpdaterManager``
    on every SGLang TP rank, at ``_apply_lora_stash``: the SHA-256 of every streamed
    adapter tensor the rank received, before SGLang installs it.

Negative controls (``RL_KERNEL_KIMI_K31_MULTIUPDATE_CONTROL``, never on a gate run):
``stale_adapter`` streams the previous sync's adapter bytes under the new version from
sync ``..._CONTROL_SYNC`` on (Miles still bumps the version); ``skip_sync`` turns every
``update_weights`` from that sync on into a no-op that reports success. Both are
injected after the trainer-side digest is taken, so the evidence shows what the
trainer meant to send next to what the rollout received.

Files (one writer per process, JSON lines): ``trainer-steps-r<rank>.jsonl``,
``trainer-syncs-r<rank>.jsonl``, ``trainer-logp-r<rank>.jsonl``,
``rollout-acks-tp<rank>-p<pid>.jsonl``.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import re
import struct
import time
from pathlib import Path
from typing import Any, Callable

from rl_engine.integrations.common import kimi_k31_strict_env as contract

LORA_MARKERS = ("lora_a", "lora_b", "lora_A", "lora_B", ".adapter")
TRAINER_TARGETS = (
    "miles.backends.megatron_utils.model",
    "miles.backends.megatron_utils.actor",
    "miles.backends.training_utils.weight_update.updater",
)
ROLLOUT_TARGETS = ("sglang.srt.managers.scheduler_components.weight_updater",)
TARGETS = TRAINER_TARGETS + ROLLOUT_TARGETS


def evidence_dir(env: Any = os.environ) -> Path | None:
    d = env.get(contract.MULTIUPDATE_DIR)
    return Path(d) if d else None


def control(env: Any = os.environ) -> tuple[str, int]:
    name = (env.get(contract.MULTIUPDATE_CONTROL) or "none").strip().lower()
    if name not in contract.MULTIUPDATE_CONTROLS:
        raise ValueError(
            f"{contract.MULTIUPDATE_CONTROL}={name!r}: not in {contract.MULTIUPDATE_CONTROLS}"
        )
    return name, int(env.get(contract.MULTIUPDATE_CONTROL_SYNC) or 2)


def control_active(name: str, start: int, sync_index: int, wanted: str) -> bool:
    return name == wanted and sync_index >= start


# Miles' native Megatron LoRA registers ``<prefix>_A`` / ``<prefix>_B`` on its adapter modules
# (``lora_A``, ``w1_A``, ``head_B``, ...); HF names carry ``.lora_A.`` / ``.lora_B.``.
_LORA_LEAF = re.compile(r"(^|\.)\w*_[AB]$")


def is_lora_name(name: str) -> bool:
    return bool(_LORA_LEAF.search(name)) or any(m in name for m in LORA_MARKERS)


def served_versions(value: Any) -> list[str] | None:
    """The weight versions a sample was generated under, sorted.

    Miles records either one version per sample or span records
    (``[{"spans": [{"version": "2", ...}], "prefill_spans": [...], ...}]``), which a
    sample generated across a weight update has several of.
    """
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text.startswith(("[", "{")):
            return [text]
        import ast

        try:
            value = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            return [text]
    if isinstance(value, (int, float)):
        return [str(int(value))]
    found: set[str] = set()

    def walk(x: Any) -> None:
        if isinstance(x, dict):
            if "version" in x and not isinstance(x["version"], (dict, list)):
                found.add(str(x["version"]))
            for v in x.values():
                if isinstance(v, (dict, list)):
                    walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
        elif x is not None:
            found.add(str(x))

    walk(value)
    return sorted(found, key=lambda v: (len(v), v))


def f32_bits(values: Any) -> list[str]:
    """Raw FP32 bits (8 lowercase hex digits) of a float tensor / sequence."""
    import torch

    t = torch.as_tensor(values).detach().float().cpu().contiguous()
    return [f"{v & 0xFFFFFFFF:08x}" for v in t.view(torch.int32).tolist()]


def bits_to_f32(bits: str) -> float:
    return float(struct.unpack(">f", bytes.fromhex(bits))[0])


def sha256_tensor(t: Any) -> str:
    """Miles' and SGLang's adapter checksum (``hash_tensor_sha256`` / ``_sha256_tensor``)."""
    import torch

    return hashlib.sha256(
        t.detach().cpu().contiguous().flatten().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


def policy_digest(tensor_sha: dict[str, str]) -> str:
    """Canonical digest of an adapter: SHA-256 over its sorted ``name:sha256`` lines."""
    return hashlib.sha256(
        "".join(f"{k}:{tensor_sha[k]}\n" for k in sorted(tensor_sha)).encode()
    ).hexdigest()


class _Writer:
    def __init__(self, name: str) -> None:
        d = evidence_dir()
        assert d is not None
        d.mkdir(parents=True, exist_ok=True)
        self.path = d / name

    def write(self, record: dict) -> None:
        record = {"t": time.time(), **record}
        with self.path.open("a") as f:
            f.write(json.dumps(record, sort_keys=True) + "\n")


def _rank() -> int:
    try:
        import torch.distributed as dist

        return dist.get_rank() if dist.is_initialized() else 0
    except Exception:
        return 0


def _megatron_ranks() -> dict[str, int]:
    try:
        from megatron.core import parallel_state as ps

        return {
            "tp": ps.get_tensor_model_parallel_rank(),
            "pp": ps.get_pipeline_model_parallel_rank(),
            "ep": ps.get_expert_model_parallel_rank(),
            "dp": ps.get_data_parallel_rank(),
        }
    except Exception:
        return {}


# ------------------------------------------------------------------------------ trainer


class TrainerObserver:
    """Per-process trainer state (one Megatron rank)."""

    def __init__(self) -> None:
        self.rank = _rank()
        self.steps = _Writer(f"trainer-steps-r{self.rank}.jsonl")
        self.syncs = _Writer(f"trainer-syncs-r{self.rank}.jsonl")
        self.logp = _Writer(f"trainer-logp-r{self.rank}.jsonl")
        self.control, self.control_sync = control()
        self.sync_index = 0
        self.step_index = 0
        self.prev_lora: dict[str, Any] = {}
        self.prev_sent: dict[str, Any] = {}
        self.cur_sent: dict[str, Any] = {}

    # one optimizer step
    def on_train_step(self, result: Any) -> None:
        loss, grad_norm, outcome = (tuple(result) + (None, None, None))[:3]
        gn = float(grad_norm) if grad_norm is not None else None
        self.steps.write(
            {
                "event": "optimizer_step",
                "step": self.step_index,
                "sync_index_before": self.sync_index,
                "grad_norm": gn,
                "outcome": repr(outcome)[:200],
                "loss": {k: float(v) for k, v in (loss or {}).items() if _is_number(v)},
                **_megatron_ranks(),
            }
        )
        self.step_index += 1

    # shard checksums of the weights Miles syncs from
    def shard_checksums(self, weights: dict[str, Any]) -> dict[str, Any]:
        import torch

        from rl_engine.integrations.miles import k31_weight_sync_audit as audit

        lora, base = [], []
        base_hash = hashlib.sha256()
        if self.sync_index == 0:
            # the classification of every trainer tensor, once, so it can be checked by eye
            _Writer(f"trainer-names-r{self.rank}.jsonl").write(
                {
                    "event": "tensor_names",
                    "tensors": [
                        [n, list(getattr(t, "shape", [])), is_lora_name(n)]
                        for n, t in sorted(weights.items())
                    ],
                }
            )
        for name in sorted(weights):
            t = weights[name]
            if not isinstance(t, torch.Tensor):
                continue
            dev = t.cuda(non_blocking=False) if torch.cuda.is_available() else t
            if is_lora_name(name):
                prev = self.prev_lora.get(name)
                prev_dev = prev.to(dev.device) if prev is not None else None
                tel = audit.audit_adapter_shard(dev, prev_dev)
                lora.append(
                    {
                        "name": name,
                        "shape": list(t.shape),
                        "dtype": str(t.dtype).removeprefix("torch."),
                        **tel.to_dict(),
                    }
                )
                self.prev_lora[name] = t.detach().to("cpu", copy=True)
            else:
                digest, nonfinite = audit.freeze_guard_base_weight(dev)
                base.append(
                    {"name": name, "digest_hex": f"0x{digest:016x}", "non_finite": nonfinite}
                )
                base_hash.update(f"{name}:{digest:016x}\n".encode())
            del dev
        return {
            "lora_shards": lora,
            "lora_changed_elements": sum(x["changed_elements"] for x in lora),
            "lora_shard_digest": hashlib.sha256(
                "".join(f"{x['name']}:{x['digest_hex']}\n" for x in lora).encode()
            ).hexdigest(),
            "base_shards": len(base),
            "base_shard_digest": base_hash.hexdigest(),
            "base_non_finite": sum(x["non_finite"] for x in base),
        }

    # the HF-layout adapter tensors the trainer streams (taken before the send)
    def observe_bucket(self, bucket: list) -> list:
        out = []
        stale = control_active(self.control, self.control_sync, self.sync_index, "stale_adapter")
        for name, tensor in bucket:
            if ":" in name and tensor is not None:
                self.cur_sent[name] = tensor.detach().to("cpu", copy=True)
                if stale and name in self.prev_sent:
                    tensor = self.prev_sent[name].to(tensor.device)
            out.append((name, tensor))
        return out

    def on_sync(self, updater: Any, version: Any, native: Callable[[], Any]) -> Any:
        info: dict[str, Any] = {
            "event": "weight_sync",
            "sync_index": self.sync_index,
            "weight_version": str(version),
            "control": self.control,
            **_megatron_ranks(),
        }
        try:
            weights = updater.weights_getter()
            info.update(self.shard_checksums(dict(weights or {})))
        except Exception as exc:  # evidence must not take the run down
            info["shard_error"] = repr(exc)[:500]
        skip = control_active(self.control, self.control_sync, self.sync_index, "skip_sync")
        self.cur_sent = {}
        t0 = time.time()
        if skip:
            result = True
            info["skipped"] = True
        else:
            result = native()
            info["skipped"] = False
        info["seconds"] = time.time() - t0
        info["stale_injected"] = control_active(
            self.control, self.control_sync, self.sync_index, "stale_adapter"
        ) and bool(self.prev_sent)
        sent = {k.split(":", 1)[1]: sha256_tensor(v) for k, v in sorted(self.cur_sent.items())}
        info["adapter_sha256"] = sent
        info["adapter_policy_digest"] = policy_digest(sent) if sent else None
        if self.cur_sent:
            self.prev_sent = self.cur_sent
        self.syncs.write(info)
        self.sync_index += 1
        return result

    # per-sample logprobs of one rollout, on the ranks Miles logs from
    def on_rollout_data(self, rollout_id: int, rollout_data: dict) -> None:
        r = _megatron_ranks()
        if r and (r.get("tp", 0) != 0):
            return
        if "log_probs" not in rollout_data or "rollout_log_probs" not in rollout_data:
            self.logp.write({"event": "rollout", "rollout_id": rollout_id, "missing": True})
            return
        tokens = rollout_data["tokens"]
        resp = rollout_data["response_lengths"]
        idx = rollout_data.get("sample_indices") or list(range(len(tokens)))
        versions = rollout_data.get("weight_versions") or [None] * len(tokens)
        masks = rollout_data.get("loss_masks") or [None] * len(tokens)
        samples = []
        for i, (tok, n) in enumerate(zip(tokens, resp)):
            tlp = rollout_data["log_probs"][i]
            rlp = rollout_data["rollout_log_probs"][i]
            samples.append(
                {
                    "sample_index": int(idx[i]),
                    "weight_version": served_versions(versions[i]),
                    "response_tokens": [int(x) for x in list(tok[-int(n) :])],
                    "prompt_len": int(len(tok) - int(n)),
                    "trainer_logp_bits": f32_bits(tlp),
                    "trainer_logp_dtype": str(getattr(tlp, "dtype", "")),
                    "rollout_logp_bits": f32_bits(rlp),
                    "rollout_logp_dtype": str(getattr(rlp, "dtype", "")),
                    "loss_mask": None if masks[i] is None else [int(x) for x in list(masks[i])],
                }
            )
        self.logp.write(
            {
                "event": "rollout",
                "rollout_id": int(rollout_id),
                "sync_index": self.sync_index,
                "step_index": self.step_index,
                "samples": samples,
                **r,
            }
        )


def _is_number(v: Any) -> bool:
    try:
        float(v)
        return True
    except Exception:
        return False


_TRAINER: TrainerObserver | None = None


def trainer() -> TrainerObserver:
    global _TRAINER
    if _TRAINER is None:
        _TRAINER = TrainerObserver()
    return _TRAINER


def _hook_model(module: Any) -> None:
    native = module.train_one_step
    if getattr(native, "_rlk_k31_mu", False):
        return

    @functools.wraps(native)
    def train_one_step(*args: Any, **kwargs: Any) -> Any:
        result = native(*args, **kwargs)
        try:
            trainer().on_train_step(result)
        except Exception as exc:
            trainer().steps.write(
                {"event": "observer_error", "where": "train_step", "error": repr(exc)[:500]}
            )
        return result

    train_one_step._rlk_k31_mu = True  # type: ignore[attr-defined]
    module.train_one_step = train_one_step


def _hook_actor(module: Any) -> None:
    native = module.log_rollout_data
    if getattr(native, "_rlk_k31_mu", False):
        return

    @functools.wraps(native)
    def log_rollout_data(rollout_id: int, args: Any, rollout_data: Any, *a: Any, **kw: Any) -> Any:
        try:
            trainer().on_rollout_data(rollout_id, rollout_data)
        except Exception as exc:
            trainer().logp.write(
                {"event": "observer_error", "where": "logp", "error": repr(exc)[:500]}
            )
        return native(rollout_id, args, rollout_data, *a, **kw)

    log_rollout_data._rlk_k31_mu = True  # type: ignore[attr-defined]
    module.log_rollout_data = log_rollout_data


def _hook_updater(module: Any) -> None:
    cls = module.WeightUpdater
    if getattr(cls, "_rlk_k31_mu", False):
        return
    native_update = cls.update_weights

    @functools.wraps(native_update)
    def update_weights(self: Any, weight_version: int, *a: Any, **kw: Any) -> Any:
        it = self._hf_weight_iterator
        if not getattr(it, "_rlk_k31_mu", False):
            native_iter = it.iter_hf_weights

            def iter_hf_weights(*ia: Any, **ikw: Any) -> Any:
                for bucket in native_iter(*ia, **ikw):
                    yield trainer().observe_bucket(bucket)

            it.iter_hf_weights = iter_hf_weights
            it._rlk_k31_mu = True
        return trainer().on_sync(
            self, weight_version, lambda: native_update(self, weight_version, *a, **kw)
        )

    cls.update_weights = update_weights
    cls._rlk_k31_mu = True


# ------------------------------------------------------------------------------ rollout


class RolloutObserver:
    def __init__(self) -> None:
        self.acks = _Writer(f"rollout-acks-p{os.getpid()}.jsonl")
        self.index = 0
        #: routed-expert stacks this rank keeps only its EP rows of: ``hf_key`` ->
        #: (digest of the whole stack as received, digest of the kept rows, [start, stop])
        self.ep_rows: dict[str, tuple[str, str, list[int]]] = {}

    @staticmethod
    def tp_rank(manager: Any = None) -> int:
        sched = getattr(manager, "scheduler", None)
        for obj in (sched, manager):
            v = getattr(obj, "tp_rank", None)
            if isinstance(v, int):
                return v
        try:
            from sglang.srt.distributed import get_tensor_model_parallel_rank

            return int(get_tensor_model_parallel_rank())
        except Exception:
            return -1

    def on_ep_rows(self, hf_key: str, tensor: Any, rows: slice) -> None:
        self.ep_rows[hf_key] = (
            sha256_tensor(tensor),
            sha256_tensor(tensor[rows]),
            [int(rows.start), int(rows.stop)],
        )

    def on_apply(self, stash: dict, result: Any, manager: Any = None) -> None:
        digests = {
            lora: {name: sha256_tensor(t) for name, t in sorted(tensors.items())}
            for lora, tensors in stash.items()
        }
        # Under EP a rank holds its rows of a per-expert stack, so its digest differs from the
        # trainer's and from the other ranks'. Report the received stack's digest, only while the
        # held rows are bit for bit the rows cut from it; otherwise the held digest stays and the
        # ranks disagree (as with several adapters, whose stacks share these keys).
        ep_rows: dict[str, list[int]] = {}
        if len(digests) == 1:
            held = next(iter(digests.values()))
            for name, (whole, kept, bounds) in self.ep_rows.items():
                if held.get(name) == kept:
                    held[name] = whole
                    ep_rows[name] = bounds
        self.ep_rows = {}
        ok, msg = (tuple(result) + (None, None))[:2] if isinstance(result, tuple) else (None, None)
        self.acks.write(
            {
                "event": "lora_applied",
                "ack_index": self.index,
                "tp_rank": self.tp_rank(manager),
                "success": ok,
                "message": None if msg is None else str(msg)[:300],
                "adapter_sha256": digests,
                "adapter_policy_digest": {k: policy_digest(v) for k, v in digests.items()},
                "ep_rows": ep_rows,
            }
        )
        self.index += 1


_ROLLOUT: RolloutObserver | None = None


def rollout() -> RolloutObserver:
    global _ROLLOUT
    if _ROLLOUT is None:
        _ROLLOUT = RolloutObserver()
    return _ROLLOUT


def _hook_sglang_updater(module: Any) -> None:
    cls = module.SchedulerWeightUpdaterManager
    if getattr(cls, "_rlk_k31_mu", False):
        return
    native = cls._apply_lora_stash

    @functools.wraps(native)
    def _apply_lora_stash(self: Any, expected_checksums: Any) -> Any:
        stash = {k: dict(v) for k, v in self._lora_stash.items()}
        result = native(self, expected_checksums)
        try:
            rollout().on_apply(stash, result, self)
        except Exception as exc:
            rollout().acks.write({"event": "observer_error", "error": repr(exc)[:500]})
        return result

    cls._apply_lora_stash = _apply_lora_stash

    native_rows = getattr(cls, "_local_rows_of_routed_expert_stack", None)
    if native_rows is not None:

        @functools.wraps(native_rows)
        def _local_rows_of_routed_expert_stack(self: Any, hf_key: str, tensor: Any) -> Any:
            rows = native_rows(self, hf_key, tensor)
            if rows is not None:
                try:
                    rollout().on_ep_rows(hf_key, tensor, rows)
                except Exception as exc:
                    rollout().acks.write({"event": "observer_error", "error": repr(exc)[:500]})
            return rows

        cls._local_rows_of_routed_expert_stack = _local_rows_of_routed_expert_stack
    cls._rlk_k31_mu = True


HOOKS: dict[str, Callable[[Any], None]] = {
    "miles.backends.megatron_utils.model": _hook_model,
    "miles.backends.megatron_utils.actor": _hook_actor,
    "miles.backends.training_utils.weight_update.updater": _hook_updater,
    "sglang.srt.managers.scheduler_components.weight_updater": _hook_sglang_updater,
}


def on_import(name: str, module: Any) -> None:
    hook = HOOKS.get(name)
    if hook is not None and evidence_dir() is not None:
        hook(module)


__all__ = [
    "HOOKS",
    "TARGETS",
    "bits_to_f32",
    "control",
    "control_active",
    "evidence_dir",
    "f32_bits",
    "is_lora_name",
    "on_import",
    "policy_digest",
    "sha256_tensor",
]
