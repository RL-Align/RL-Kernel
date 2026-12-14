# SPDX-License-Identifier: Apache-2.0
"""Synchronous Qwen4 refits and single-request replay for both verl paths."""

from __future__ import annotations

import asyncio
from contextlib import ExitStack, contextmanager
from functools import partial

import torch

from rl_engine.models.qwen4.spec import LAYER_TYPES, TEXT_SEMANTICS

BLOCKS = TEXT_SEMANTICS["indexer_budget_blocks"]
QSA_LAYERS = tuple(i for i, kind in enumerate(LAYER_TYPES) if kind == "full_attention")


def capture_qsa(layers):
    """Snapshot request-relative block IDs before vLLM reuses its top-k buffer."""
    rows = {i: [] for i in QSA_LAYERS}

    def record(parts, module, inputs, output):
        selected, _ = output
        parts.append(selected.detach().clone())

    indexers = {i: layers[i].self_attn.indexer for i in rows}
    hooks = [m.register_forward_hook(partial(record, rows[i])) for i, m in indexers.items()]
    return rows, hooks


def replay_targets(output, *, weight_version: int, num_tokens: int, device):
    """Unpack a single unpadded text trajectory, excluding its last (unscored) input.

    Pass the first result to VeOmniRouterReplay.begin_microbatch(targets=...).
    QSA keys are decoder layer IDs. Keep ordered selections, including -1 padding.
    """
    if type(weight_version) is not int or output.extra_fields["global_steps"] != weight_version:
        raise ValueError("replay weight version mismatch")
    routes = torch.as_tensor(output.routed_experts)
    if routes.shape != (num_tokens, len(LAYER_TYPES), 8) or routes.dtype not in (
        torch.uint8,
        torch.int16,
        torch.int32,
        torch.int64,
    ):
        raise ValueError("invalid R3 shape or dtype")
    if (
        (routes < 0).any()
        or (routes.long() >= 256).any()
        or (routes.sort().values.diff() == 0).any()
    ):
        raise ValueError("R3 requires eight distinct expert IDs in [0, 256)")
    selections = output.extra_fields["qwen4_qsa"]
    if set(selections) != set(QSA_LAYERS):
        raise ValueError("missing or unexpected QSA layer")
    visible = torch.arange(1, num_tokens + 1)[:, None] // 4
    valid = torch.arange(BLOCKS) < visible
    targets = {}
    for layer, ids in selections.items():
        if not isinstance(ids, bytes) or len(ids) != num_tokens * BLOCKS * 4:
            raise ValueError(f"invalid QSA payload at layer {layer}")
        ids = torch.frombuffer(bytearray(ids), dtype=torch.int32).view(num_tokens, BLOCKS)
        ordered = ids.sort().values
        if (
            ((ids == -1) != ~valid).any()
            or (ids < -1).any()
            or (ids >= visible).any()
            or ((ordered[:, 1:] >= 0) & (ordered.diff() == 0)).any()
        ):
            raise ValueError(f"invalid QSA selection at layer {layer}")
        targets[layer] = ids.to(device)
    return list(routes.to(device=device, dtype=torch.long).unbind(1)), targets


@contextmanager
def teacher_forced_replay(output, *, weight_version, input_ids, router, indexers):
    """One full, unpadded forward. Use the same ordered indices on A and B.

    The caller owns the installed R3 controller. Indexers must return vLLM's
    (selection, prepared_q_and_gate) pair. Never bypass their cache writes.
    """
    expected = output.extra_fields["qwen4_inputs"]
    if input_ids.tolist() != expected:
        raise ValueError("teacher-forced token IDs differ from rollout")
    routes, selections = replay_targets(
        output, weight_version=weight_version, num_tokens=len(expected), device=input_ids.device
    )
    if set(indexers) != set(QSA_LAYERS):
        raise ValueError("expected all QSA indexers")
    pending = set(indexers)

    def replace(layer, module, args, result):
        selected, prepared = result
        if layer not in pending or selected.shape != selections[layer].shape:
            raise RuntimeError("expected one unchunked QSA forward per layer")
        pending.remove(layer)
        return selections[layer], prepared

    with ExitStack() as stack:
        router.begin_replay()
        stack.callback(router.clear)
        router.begin_microbatch(targets=routes)
        for layer, indexer in indexers.items():
            hook = indexer.register_forward_hook(partial(replace, layer))
            stack.callback(hook.remove)
        yield
        router.validate_replay()
        if pending:
            raise RuntimeError(f"missing QSA layers: {sorted(pending)}")


class Qwen4Sync:
    """Mix into verl's vLLMHttpServer. Keep its IPC, connector policy and R3 transport."""

    _phase = "uninitialized"
    _request_lock = None

    async def collective_rpc(self, method, *args, **kwargs):
        if method != "update_weights_from_ipc":
            return await super().collective_rpc(method, *args, **kwargs)
        if self._phase in ("loading", "clearing", "publishing") or (
            self._request_lock is not None and self._request_lock.locked()
        ):
            raise RuntimeError("Qwen4 refit requires an idle synchronous replica")
        self._phase = "loading"
        try:
            result = await super().collective_rpc(method, *args, **kwargs)
        except BaseException:
            self._phase = "failed"
            raise
        self._phase = "loaded"
        return result

    async def _reset_prefix_cache(self):
        # GDN and PLE conv/SSM, QSA KV and indexer pages share the hybrid block pool.
        # Never zero physical pages behind the scheduler or discard frozen PLE weights.
        reset = self.config.external_kv_cache_invalidation == "reset"
        if not await self.engine.reset_prefix_cache(reset_connector=reset):
            raise RuntimeError("Qwen4 hybrid cache reset refused")

    async def clear_kv_cache(self):
        refit = self._phase == "loaded"
        if refit:
            self._phase = "clearing"
        try:
            await super().clear_kv_cache()
        except BaseException:
            if refit:
                self._phase = "loaded"
            raise
        if refit:
            self._phase = "cleared"

    async def set_global_steps(self, global_steps):
        if self._phase != "cleared":
            raise RuntimeError("weight install and cache reset must complete before publication")
        if (
            type(global_steps) is not int
            or global_steps < 0
            or (self.global_steps is not None and global_steps <= self.global_steps)
        ):
            raise ValueError("expected an increasing Qwen4 weight version")
        self._phase = "publishing"
        try:
            acks = await self.collective_rpc("qwen4_commit", args=(global_steps,))
            if acks != [global_steps] * self.config.tensor_model_parallel_size:
                raise RuntimeError("Qwen4 worker version disagreement")
            await super().set_global_steps(global_steps)
        except BaseException:
            self._phase = "cleared"
            raise
        self._phase = "ready"

    async def generate(self, prompt_ids, sampling_params, request_id, *args, **kwargs):
        # One request in flight so each eager indexer call has unambiguous ownership.
        if self._request_lock is None:
            self._request_lock = asyncio.Lock()
        async with self._request_lock:
            if self._phase != "ready":
                raise RuntimeError("no committed Qwen4 weight version")
            # vLLM's R3 connector needs prefix caching enabled. A prefix hit
            # would skip indexer calls and leave holes in the QSA recording.
            sampling_params = dict(sampling_params, skip_reading_prefix_cache=True)
            try:
                await self.collective_rpc("qwen4_record", args=(self.global_steps,))
                output = await super().generate(
                    prompt_ids, sampling_params, request_id, *args, **kwargs
                )
            finally:
                parts = await self.collective_rpc("qwen4_finish")
            if output.stop_reason != "aborted":
                if output.routed_experts is None or output.num_preempted:
                    raise RuntimeError("Qwen4 replay requires uninterrupted R3 output")
                output.extra_fields["qwen4_inputs"] = list(prompt_ids) + output.token_ids[:-1]
                output.extra_fields["qwen4_qsa"] = parts[0]
                replay_targets(
                    output,
                    weight_version=self.global_steps,
                    num_tokens=len(prompt_ids) + len(output.token_ids) - 1,
                    device="cpu",
                )
            return output
