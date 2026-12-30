# SPDX-License-Identifier: Apache-2.0
"""INK-35 / INK-21 / INK-41 / INK-58 / INK-60: WS2 hooks for the Miles TorchTitan trainer.

Opt-in through ``RL_KERNEL_INKLING2_*`` variables (the strict-switch
contract of ``inkling2_strict_env`` forwards every such variable to Miles' Ray
workers), independent of ``RL_KERNEL_INKLING2_STRICT``:

``RL_KERNEL_INKLING2_DETERMINISTIC=1``
    After the actor builds and parallelizes the model, install
    :func:`~rl_engine.distributed.algorithms.inkling2_fsdp.install_deterministic_training`.
    ``..._DETERMINISTIC_PIECES`` (comma list of ``dispatch``,
    ``reduce_scatter``, ``shared_grad``; default all),
    ``..._DETERMINISTIC_COLLECTIVE`` (``auto`` / ``ipc`` / ``all_to_all``) and
    ``..._VISIT_ORDER`` (``backward``, default, one FP32 running sum / ``forward``)
    select the variant. Digests and per-bucket weight hashing are diagnostics:
    they run only when their variable is set.
``RL_KERNEL_INKLING2_STEP_DIGEST_DIR=<dir>``
    Per-rank gradient and parameter digests at every optimizer step.
``RL_KERNEL_INKLING2_WEIGHT_SYNC_CHECK=enforce|record``
    After every Miles weight update, the initial one included, rebuild on each
    sending rank the tensors its colocated SGLang engine must hold
    (:class:`SGLangLayout`), digest them with SGLang's own GPU checksum, read
    the engine's per-parameter GPU checksums back (``/weights_checker``
    ``checksum``), compare, flush the engine cache and publish the version
    (:class:`WeightSync`). ``enforce`` fails the step on any mismatch. Reports
    go to ``RL_KERNEL_INKLING2_WEIGHT_SYNC_DIR`` (default: the step-digest
    dir).

:func:`patch_actor` is the only entry point; the trainer bootstrap calls it
with ``miles.backends.torchtitan_utils.actor`` right after that module is
imported. Nothing is patched when none of the variables is set.
"""

from __future__ import annotations

import functools
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

PREFIX = "RL_KERNEL_INKLING2_"
DETERMINISTIC = PREFIX + "DETERMINISTIC"
DETERMINISTIC_PIECES = PREFIX + "DETERMINISTIC_PIECES"
DETERMINISTIC_COLLECTIVE = PREFIX + "DETERMINISTIC_COLLECTIVE"
VISIT_ORDER = PREFIX + "VISIT_ORDER"
STEP_DIGEST_DIR = PREFIX + "STEP_DIGEST_DIR"
WEIGHT_SYNC_CHECK = PREFIX + "WEIGHT_SYNC_CHECK"
WEIGHT_SYNC_DIR = PREFIX + "WEIGHT_SYNC_DIR"
ACTOR_MODULE = "miles.backends.torchtitan_utils.actor"
CUDA_IPC_MODULE = "miles.backends.training_utils.weight_update.protocols.cuda_ipc"
# SGLang's weights checker reports buffers too; `_one` is a constant the
# Miles checker also skips.
CHECKSUM_SKIP = ["mlp.gate._one"]


def requested(env=None) -> bool:
    env = os.environ if env is None else env
    return (
        env.get(DETERMINISTIC, "0") == "1"
        or bool(env.get(STEP_DIGEST_DIR))
        or env.get(WEIGHT_SYNC_CHECK, "") in ("enforce", "record")
    )


def _log(message: str) -> None:
    print(f"[rlk-ws2] {message}", file=sys.stderr, flush=True)


def _rank() -> int:
    import torch.distributed as dist

    return dist.get_rank() if dist.is_initialized() else 0


def _write_json(directory: str | None, name: str, payload: dict) -> None:
    if not directory:
        return
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    with open(path / name, "a") as f:
        f.write(json.dumps(payload, default=str) + "\n")


def after_actor_init(actor) -> dict[str, Any]:
    """Install the requested WS2 pieces on an initialized ``TorchtitanTrainRayActor``."""
    env = os.environ
    report: dict[str, Any] = {"rank": _rank()}
    digest_dir = env.get(STEP_DIGEST_DIR)
    if env.get(DETERMINISTIC, "0") == "1":
        from rl_engine.distributed.algorithms.inkling2_fsdp import (
            PIECES,
            install_deterministic_training,
            public_report,
        )

        pieces = [p for p in env.get(DETERMINISTIC_PIECES, ",".join(PIECES)).split(",") if p]
        start = time.perf_counter()
        installed = install_deterministic_training(
            actor.model_parts,
            pieces=pieces,
            collective=env.get(DETERMINISTIC_COLLECTIVE, "auto"),
            visit_order=env.get(VISIT_ORDER, "backward"),
        )
        actor._rlk_ws2_install = installed
        report["deterministic"] = public_report(installed)
        report["install_seconds"] = round(time.perf_counter() - start, 3)
        _register_live_report(actor, installed, digest_dir)
    if digest_dir:
        from rl_engine.distributed.algorithms.inkling2_fsdp import StepDigestWriter

        StepDigestWriter(digest_dir).attach(actor.model_parts, actor.optimizers)
        report["step_digests"] = digest_dir
    mode = env.get(WEIGHT_SYNC_CHECK, "")
    if mode in ("enforce", "record"):
        actor._rlk_sync = MilesSyncCheck(mode=mode, out_dir=env.get(WEIGHT_SYNC_DIR) or digest_dir)
        report["weight_sync_check"] = mode
    _log(json.dumps(report, default=str))
    _write_json(digest_dir, f"install-rank{report['rank']}.jsonl", report)
    return report


def _register_live_report(actor, installed, directory) -> None:
    """Append the live reduction counters after every optimizer step (rank-local)."""
    if not directory:
        return
    from rl_engine.distributed.algorithms.inkling2_fsdp import public_report

    step = {"n": 0}

    def hook(*_):
        step["n"] += 1
        _write_json(
            directory,
            f"counters-rank{_rank()}.jsonl",
            {"step": step["n"], **public_report(installed)},
        )

    actor.optimizers[-1].register_step_post_hook(hook)


class MilesSyncCheck:
    """Per-update trainer -> colocated SGLang engine digest check (see module docstring)."""

    def __init__(self, *, mode: str, out_dir: str | None) -> None:
        from rl_engine.integrations.common.inkling2_weight_sync import WeightSync

        self.mode = mode
        self.out_dir = out_dir
        self.sync = WeightSync(platform="cuda")
        self._recording: dict[Any, Any] | None = None
        self._hash_seconds = 0.0

    # -- tap on UpdateWeightFromTensor.send_bucket --------------------------
    def record_bucket(self, protocol, bucket) -> None:
        state = self._recording
        if state is None or getattr(protocol, "_ipc_engine", None) is None:
            return
        import torch.distributed as dist

        if dist.get_rank() != getattr(protocol, "_ipc_gather_src", None):
            return
        from rl_engine.integrations.common.inkling2_weight_sync import SGLangLayout, SGLangPlacement

        if not state:
            tp = dist.get_world_size(protocol._ipc_gather_group)
            for rank in range(tp):
                placement = SGLangPlacement.for_tp_rank(rank, tp)
                state[placement] = (SGLangLayout(placement), {})
            state["engine"] = protocol._ipc_engine
        start = time.perf_counter()
        hash_tensor = _sglang_hash()
        for name, tensor in bucket:
            for placement, entry in state.items():
                if placement == "engine":
                    continue
                layout, digests = entry
                for sglang_name, local in layout.feed(name, tensor):
                    digests[sglang_name] = hash_tensor(local.contiguous())
        self._hash_seconds += time.perf_counter() - start

    # -- around Miles' update_weights ----------------------------------------
    def run(self, actor, update):
        from miles.utils import async_utils

        from rl_engine.integrations.common.inkling2_weight_sync import SGLangPlacement, loop_aliases

        self._recording, self._hash_seconds = {}, 0.0
        holder: dict[str, Any] = {}
        version = int(getattr(actor, "_published_weight_version", 0)) + 1
        start = time.perf_counter()

        state = self._recording
        # An update that fails leaves no published version.
        self.sync.version = self.sync.digest = None
        try:
            # Miles connects the engines inside its first update, so which rank
            # feeds which engine is known only after the update.
            out = update()
            if not _is_sender_rank(actor):
                if not _has_engine(actor):
                    _log(f"rank {_rank()}: weight sync not checked, no colocated engine")
                return out

            def readback():
                engine = state.get("engine")
                if engine is None:
                    raise RuntimeError("the update sent no weights to the colocated engine")
                t0 = time.perf_counter()
                response = async_utils.run(
                    engine.check_weights(action="checksum", skip_list=CHECKSUM_SKIP)
                )
                holder["readback_seconds"] = time.perf_counter() - t0
                ranks = response.get("ranks") or []
                holder["engine_ranks"] = len(ranks)
                actual: dict[str, str] = {}
                for entry in ranks:
                    placement = SGLangPlacement.from_parallelism_info(entry["parallelism_info"])
                    for name, value in entry["checksums"].items():
                        actual[f"{placement.attn_tp_rank}/{name}"] = value
                return actual

            def expected_all() -> dict[str, str]:
                out = {}
                for placement, entry in state.items():
                    if placement == "engine":
                        continue
                    layout, digests = entry
                    if layout.pending():
                        raise RuntimeError(f"packed parameters incomplete: {layout.pending()[:4]}")
                    out.update({f"{placement.attn_tp_rank}/{k}": v for k, v in digests.items()})
                return out

            def reset_cache() -> bool:
                async_utils.run(state["engine"].flush_cache())
                return True

            expected = _LazyMapping(expected_all)
            try:
                comparison = self.sync.publish_digests(
                    version,
                    expected,
                    reload=lambda: None,  # done above
                    readback=readback,
                    aliases=loop_aliases,
                    reset_cache=reset_cache,
                    on_device=lambda: True,  # `checksum` hashes on the GPU (gpu_tensors_blake3)
                )
                ok, detail = True, comparison.to_dict()
            except RuntimeError as error:
                ok, detail = False, {"error": str(error)[:4000]}
                if self.mode == "enforce":
                    raise
            record = {
                "rank": _rank(),
                "version": version,
                "ok": ok,
                "digest": self.sync.digest,
                "hash_seconds": round(self._hash_seconds, 3),
                "readback_seconds": round(holder.get("readback_seconds", 0.0), 3),
                "total_seconds": round(time.perf_counter() - start, 3),
                "engine_ranks": holder.get("engine_ranks"),
                **detail,
            }
            _log(json.dumps({k: record[k] for k in ("rank", "version", "ok", "digest")}))
            _write_json(self.out_dir, f"weight-sync-rank{record['rank']}.jsonl", record)
            return out
        finally:
            self._recording = None


class _LazyMapping(dict):
    """Evaluated on first access, after the reload callback filled the recorder."""

    def __init__(self, build):
        super().__init__()
        self._build = build
        self._ready = False

    def _fill(self):
        if not self._ready:
            self.update(self._build())
            self._ready = True

    def __iter__(self):
        self._fill()
        return super().__iter__()

    def __getitem__(self, key):
        self._fill()
        return super().__getitem__(key)

    def __contains__(self, key):
        self._fill()
        return super().__contains__(key)

    def __len__(self):
        self._fill()
        return super().__len__()

    def keys(self):
        self._fill()
        return super().keys()


def _has_engine(actor) -> bool:
    protocol = getattr(getattr(actor, "weight_updater", None), "protocol", None)
    return getattr(protocol, "_ipc_engine", None) is not None


def _is_sender_rank(actor) -> bool:
    """Whether this rank feeds an engine; known once Miles has connected the engines."""
    import torch.distributed as dist

    return _has_engine(actor) and (
        dist.get_rank() == getattr(actor.weight_updater.protocol, "_ipc_gather_src", None)
    )


@functools.lru_cache(maxsize=1)
def _sglang_hash():
    # The exact function SGLang's weights checker applies to each parameter.
    from sglang.srt.model_executor.weight_checker import _hash_tensor

    return _hash_tensor


def patch_actor(actor_module) -> None:
    """Wrap ``TorchtitanTrainRayActor.init`` / ``update_weights`` (idempotent, env-gated)."""
    if not requested():
        return
    cls = actor_module.TorchtitanTrainRayActor
    if getattr(cls, "_rlk_ws2_patched", False):
        return
    native_init = cls.init
    native_update = cls.update_weights

    @functools.wraps(native_init)
    def init(self, *args, **kwargs):
        out = native_init(self, *args, **kwargs)
        if hasattr(self, "trainer"):
            after_actor_init(self)
        return out

    @functools.wraps(native_update)
    def update_weights(self, *args, **kwargs):
        check = getattr(self, "_rlk_sync", None)
        if check is None:
            return native_update(self, *args, **kwargs)
        return check.run(self, lambda: native_update(self, *args, **kwargs))

    cls.init = init
    cls.update_weights = update_weights
    if os.environ.get(WEIGHT_SYNC_CHECK, "") in ("enforce", "record"):
        import importlib

        protocols = importlib.import_module(CUDA_IPC_MODULE)
        sender = protocols.UpdateWeightFromTensor
        native_send = sender.send_bucket
        if not getattr(native_send, "_rlk_tap", False):

            @functools.wraps(native_send)
            def send_bucket(protocol, bucket):
                actor = _CURRENT.get("actor")
                check = getattr(actor, "_rlk_sync", None) if actor is not None else None
                if check is not None:
                    check.record_bucket(protocol, bucket)
                return native_send(protocol, bucket)

            send_bucket._rlk_tap = True  # type: ignore[attr-defined]
            sender.send_bucket = send_bucket
        native_after_init = cls.init

        @functools.wraps(native_after_init)
        def init_and_register(self, *args, **kwargs):
            _CURRENT["actor"] = self
            return native_after_init(self, *args, **kwargs)

        cls.init = init_and_register
    cls._rlk_ws2_patched = True
    _log(f"patched {cls.__qualname__} ({', '.join(k for k in os.environ if k.startswith(PREFIX))})")


# One trainer actor per process (Ray actor); the send-bucket tap finds it here.
_CURRENT: dict[str, Any] = {}
