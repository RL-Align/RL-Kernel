# SPDX-License-Identifier: Apache-2.0
"""Synchronous Qwen4 refits and single-request replay for both verl paths."""

from __future__ import annotations

import asyncio
from contextlib import ExitStack, contextmanager
from functools import partial
from types import SimpleNamespace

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
    # AgentLoopOutput.as_dict aligns R3 to prompt + response. Only its last
    # unscored position may be the extra all-zero row.
    if routes.shape == (num_tokens + 1, len(LAYER_TYPES), 8) and not routes[-1].any():
        routes = routes[:-1]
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


def _veomni_selector(native, blocks, length, layer, pending):
    """Supply ordered blocks before VeOmni expands them and adds the causal tail."""
    offset = 0

    def select(scores, visible, top_count):
        nonlocal offset
        end = offset + scores.shape[1]
        if scores.shape[0] != 1 or scores.shape[-1] != length // 4 or end > length:
            raise NotImplementedError("expected a single unsharded QSA trajectory")
        ids = blocks[offset:end, :top_count].unsqueeze(0)
        valid = ids >= 0
        ids = ids.clamp_min(0).long()
        # The final generated token has no rollout selection. Keep its native
        # choice, just as verl's R3 controller does for an all-zero final row.
        if end > len(blocks):
            last, mask = native(scores[:, -1:], visible[:, -1:], top_count)
            ids = torch.cat((ids, last), dim=1)
            valid = torch.cat((valid, mask), dim=1)
        offset = end
        if end == length:
            pending.remove(layer)
        return ids, valid

    return select


@contextmanager
def teacher_forced_replay(output, *, weight_version, input_ids, router, indexers):
    """One unpadded forward with an installed R3 controller and exclusive indexers."""
    expected = output.extra_fields["qwen4_inputs"]
    full = len(input_ids) == len(expected) + 1
    if input_ids.tolist() != (expected + [output.token_ids[-1]] if full else expected):
        raise ValueError("teacher-forced token IDs differ from rollout")
    routes, selections = replay_targets(
        output, weight_version=weight_version, num_tokens=len(expected), device=input_ids.device
    )
    if set(indexers) != set(QSA_LAYERS):
        raise ValueError("expected all QSA indexers")
    if full:
        routes = [torch.nn.functional.pad(ids, (0, 0, 0, 1)) for ids in routes]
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
            if hasattr(indexer, "veomni_qsa_indexer"):
                native = indexer.veomni_qsa_indexer
                indexer.veomni_qsa_indexer = _veomni_selector(
                    native, selections[layer], len(input_ids), layer, pending
                )
                stack.callback(setattr, indexer, "veomni_qsa_indexer", native)
            else:
                # vLLM returns (selection, prepared_q_and_gate). Never skip
                # its indexer's cache writes or replace the prepared tensors.
                hook = indexer.register_forward_hook(partial(replace, layer))
                stack.callback(hook.remove)
        yield
        router.validate_replay()
        if pending:
            raise RuntimeError(f"missing QSA layers: {sorted(pending)}")


def replay_actor_forward(model, trajectory, *, weight_version, router, **kwargs):
    """Replay a single verl AgentLoopOutput.as_dict() on a VeOmni actor (SP=1)."""
    tokens = torch.cat((trajectory["prompts"], trajectory["responses"]))
    output = SimpleNamespace(
        routed_experts=trajectory["routed_experts"],
        extra_fields=trajectory["extra_fields"],
        token_ids=trajectory["responses"].tolist(),
    )
    layers = model.get_decoder().layers
    with teacher_forced_replay(
        output,
        weight_version=weight_version,
        input_ids=tokens,
        router=router,
        indexers={i: layers[i].self_attn.indexer for i in QSA_LAYERS},
    ):
        return model(input_ids=tokens.unsqueeze(0), **kwargs)


class Qwen4Sync:
    """Mix into verl's vLLMHttpServer. Keep its IPC, connector policy and R3 transport."""

    _phase = "uninitialized"
    _request_lock = None
    _active_requests = 0
    _drained = None
    _owns_pause = False
    _weight_hashes = None
    capture_qsa = False

    async def collective_rpc(self, method, *args, **kwargs):
        if method != "update_weights_from_ipc":
            return await super().collective_rpc(method, *args, **kwargs)
        if self._phase in ("loading", "clearing", "publishing"):
            raise RuntimeError("concurrent Qwen4 refit")
        self._phase = "loading"
        try:
            # verl starts the sender before awaiting the RPC. Drain requests
            # instead of rejecting a busy replica and stranding the sender.
            if self._active_requests:
                self._drained = asyncio.Event()
                try:
                    await self._drained.wait()
                finally:
                    self._drained = None
            # An abort can remove the frontend request before the scheduler
            # finishes it. Drain in EngineCore and close HTTP admission too.
            # Never resume a pause owned by verl (e.g. abort_all_requests).
            if not await self.engine.is_paused():
                await self.engine.pause_generation(mode="wait", clear_cache=False)
                self._owns_pause = True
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
        await self._publish(global_steps)

    async def restore_weight_version(self):
        """Resume the unchanged weights after colocated reward evaluation."""
        if self._phase != "cleared" or self.global_steps is None:
            raise RuntimeError("restore requires a committed version and a completed cache reset")
        if self._weight_hashes is None:
            raise RuntimeError("restore requires a committed weight digest")
        await self._publish(self.global_steps, restore=True)

    async def _publish(self, global_steps, *, restore=False):
        previous = self.global_steps, self._weight_hashes
        self._phase = "publishing"
        try:
            acks = await self.collective_rpc("qwen4_commit", args=(global_steps,))
            if len(acks) != self.config.tensor_model_parallel_size or any(
                version != global_steps for version, _ in acks
            ):
                raise RuntimeError("Qwen4 worker version disagreement")
            hashes = tuple(digest for _, digest in acks)
            if restore and hashes != self._weight_hashes:
                raise RuntimeError("restored Qwen4 worker weight digest disagreement")
            await super().set_global_steps(global_steps)
            self._weight_hashes = hashes
            if self._owns_pause:
                await self.engine.resume_generation()
                self._owns_pause = False
        except BaseException:
            self.global_steps, self._weight_hashes = previous
            self._phase = "cleared"
            raise
        self._phase = "ready"

    def get_weight_ack(self):
        """Read the published version and digests in TP rank order without a worker RPC."""
        if self._phase != "ready":
            raise RuntimeError("no committed Qwen4 weight version")
        return self.global_steps, self._weight_hashes

    async def resume_engine_generation(self):
        self.get_weight_ack()
        await super().resume_engine_generation()

    async def generate(self, prompt_ids, sampling_params, request_id, *args, **kwargs):
        # An async retry behind verl's rejecting gate must return an empty
        # abort even during IPC. It neither reads weights nor joins the drain.
        if getattr(self, "_submission_paused", False) and self._rejecting:
            return await self._park_until_admitted(request_id)
        self.get_weight_ack()
        self._active_requests += 1
        try:
            if not self.capture_qsa:
                return await super().generate(
                    prompt_ids, sampling_params, request_id, *args, **kwargs
                )
            # One request in flight so eager indexer calls have unambiguous ownership.
            if self._request_lock is None:
                self._request_lock = asyncio.Lock()
            async with self._request_lock:
                if self.engine.get_num_unfinished_requests():
                    raise RuntimeError("QSA capture requires an idle engine")
                # R3 needs prefix caching enabled. A hit would leave holes in the recording.
                params = dict(sampling_params, skip_reading_prefix_cache=True)
                return await self._capture(prompt_ids, params, request_id, *args, **kwargs)
        finally:
            self._active_requests -= 1
            if not self._active_requests and self._drained is not None:
                self._drained.set()

    async def _capture(self, prompt_ids, sampling_params, request_id, *args, **kwargs):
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
            if len(parts) != self.config.tensor_model_parallel_size or any(
                part != parts[0] for part in parts[1:]
            ):
                raise RuntimeError("QSA selections differ across TP workers")
            output.extra_fields["qwen4_inputs"] = list(prompt_ids) + output.token_ids[:-1]
            output.extra_fields["qwen4_qsa"] = parts[0]
            replay_targets(
                output,
                weight_version=self.global_steps,
                num_tokens=len(prompt_ids) + len(output.token_ids) - 1,
                device="cpu",
            )
        return output
