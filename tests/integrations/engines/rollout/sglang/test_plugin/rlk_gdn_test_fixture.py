# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Test-only SGLang plugin for the eager GDN lifecycle suite."""

import json
import os
import time
from contextvars import ContextVar
from hashlib import sha256
from pathlib import Path

import torch

PREFIX = "gdn-test-"
# Keep the last layer in flight while the scheduler cancels or retracts a request.
OVERLAP_DELAY_CYCLES = 1_550_000_000
FRAMES = {}
EVENTS = []
DECODE_COUNTS = {}
RETRACTIONS = set()
FORWARD = ContextVar("gdn_test_forward", default=None)
SCHEDULER = ContextVar("gdn_test_scheduler", default=None)
SHARED_SOURCE = None


def _control():
    return Path(os.environ["RLK_GDN_TEST_CONTROL"])


def _is_test_request(rid):
    return rid.startswith(PREFIX) and not rid.startswith(PREFIX + "dump-")


def _emit(kind, **values):
    EVENTS.append(dict(kind=kind, order=len(EVENTS), **values))


def _copy_to_host(tensor):
    data = torch.empty_like(tensor, device="cpu", pin_memory=True)
    data.copy_(tensor.detach(), non_blocking=True)
    return data


def _snapshot(pool, slots):
    return {
        "conv": _copy_to_host(pool.mamba_cache.conv[0].index_select(1, slots)),
        "ssm": _copy_to_host(pool.mamba_cache.temporal.index_select(1, slots)),
    }


def _hash(tensor):
    return sha256(tensor.contiguous().view(torch.uint8).numpy()).hexdigest()


def _state_rows(snapshot):
    return {
        name: [
            {"hash": _hash(row), "nonzero": int(torch.count_nonzero(row))}
            for row in tensor.unbind(dim=1)
        ]
        for name, tensor in snapshot.items()
    }


def _pending(scheduler):
    return [
        batch.forward_iter
        for batch, _ in scheduler.result_queue
        if (frame := FRAMES.get(batch.forward_iter)) is not None
        and (gate := frame.get("gate")) is not None
        and not gate.query()
    ]


def _binding(req, pool):
    row = req.kv.req_pool_idx
    return {
        "rid": req.rid,
        "request": id(req),
        "row": row,
        "generation": int(pool.req_generation[row]) if row is not None else None,
        "outputs": list(req.output_ids),
        "holds_state": req.kv.holds_mamba,
        "retractions": req.retraction_count,
    }


def _dump(rid):
    global SHARED_SOURCE
    frames = []
    for frame in FRAMES.values():
        assert frame["done"].query(), frame["tick"]
        value = {}
        for key, item in frame.items():
            if key in ("gate", "done", "capture_comparison", "capture_seed", "shared_prefix"):
                continue
            if key == "delivered":
                item = [
                    (layer, conv_ok, ssm_ok, slots.tolist(), offsets.tolist())
                    for layer, conv_ok, ssm_ok, slots, offsets in item
                ]
            elif key == "before":
                item = _state_rows({name: torch.stack(rows) for name, rows in item.items()})
            elif key in ("after", "source_after"):
                item = _state_rows(item)
            elif key in ("clear", "copy"):
                item = {
                    name: _state_rows(data) if isinstance(data, dict) else data.tolist()
                    for name, data in item.items()
                }
            elif key == "logits":
                item = [_hash(row) for row in item]
            elif isinstance(item, torch.Tensor):
                item = item.tolist()
            value[key] = item
        frames.append(value)
    (_control() / f"{rid}.json").write_text(json.dumps({"frames": frames, "events": EVENTS}))
    FRAMES.clear()
    EVENTS.clear()
    DECODE_COUNTS.clear()
    RETRACTIONS.clear()
    SHARED_SOURCE = None


def _delay_kind(rids, phase):
    if phase != "DECODE":
        return None
    for rid in rids:
        DECODE_COUNTS[rid] = DECODE_COUNTS.get(rid, 0) + 1
    cancel = DECODE_COUNTS.get(PREFIX + "cancel-old") if PREFIX + "cancel-old" in rids else None
    if cancel in (2, 3):
        return "cancel" if cancel == 2 else "overshoot"
    if len(rids) == 2 and min(DECODE_COUNTS[rid] for rid in rids) == 2:
        for kind in ("cold", "warm"):
            if all(rid.startswith(PREFIX + kind + "-") for rid in rids):
                return kind
    return None


def _run_batch(native, scheduler, batch, *args, **kwargs):
    rids = [req.rid for req in batch.reqs]
    if len(rids) == 1 and rids[0].startswith(PREFIX + "dump-"):
        _dump(rids[0])
        return native(scheduler, batch, *args, **kwargs)
    if not rids or not all(_is_test_request(rid) for rid in rids):
        return native(scheduler, batch, *args, **kwargs)
    assert scheduler.enable_overlap
    assert scheduler.schedule_stream.cuda_stream != scheduler.forward_stream.cuda_stream
    tick, phase = scheduler.forward_ct + 1, batch.forward_mode.name
    delay = _delay_kind(rids, phase)
    prefill = phase == "EXTEND"
    resumed = prefill and any(req.retraction_count for req in batch.reqs)
    names = [rid.removeprefix(PREFIX) for rid in rids]
    capture_comparison = resumed or any(
        name.startswith(("cancel-reference", "cancel-new", "pad", "clone"))
        or name in ("cold-reference", "warm-reference")
        for name in names
    )
    capture_seed = (
        prefill
        and len(names) == 1
        and names[0].endswith("-seed")
        and batch.seq_lens_cpu[0].item() == len(batch.reqs[0].origin_input_ids)
    )
    frame = {
        "rids": rids,
        "seq_lens": batch.seq_lens_cpu.tolist(),
        "tick": tick,
        "phase": phase,
        "bindings": [_binding(req, scheduler.req_to_token_pool) for req in batch.reqs],
        "prefixes": list(batch.prefix_lens) if prefill else None,
        "delay": delay,
        "delivered": [],
        "capture_comparison": capture_comparison,
        "capture_seed": capture_seed,
        "shared_prefix": "clone-a" in names,
    }
    if delay == "overshoot" or (
        prefill and (resumed or "cancel-new" in names or frame["shared_prefix"])
    ):
        frame["before"] = {"conv": [], "ssm": []}
    _emit("launch", tick=tick, rids=rids)
    FRAMES[tick] = frame
    token = FORWARD.set(frame)
    try:
        value = native(scheduler, batch, *args, **kwargs)
        assert batch.forward_iter == tick
        if delay == "cancel":
            assert not frame["gate"].query(), f"forward {tick} finished before cancellation"
            (_control() / "cancel-ready").write_text(str(tick))
            until = time.monotonic() + 12
            while not (_control() / "cancel-continue").exists():
                if time.monotonic() > until:
                    raise TimeoutError("The test client did not resume the scheduler")
                time.sleep(0.002)
        return value
    finally:
        FORWARD.reset(token)


def _prepare_eager_batch(native, runner, batch):
    frame = FORWARD.get()
    if frame is not None and frame["rids"] == [PREFIX + "pad"]:
        target = 2 if batch.forward_mode.is_decode() else 16
        assert batch.batch_size == 1 and batch.global_num_tokens_cpu is None
        assert batch.input_ids.shape[0] < target
        # Supply a peer width in the single-rank test and exercise native eager padding.
        batch.is_extend_in_batch = batch.forward_mode.is_extend()
        batch.global_num_tokens_cpu = [target]
        batch.global_num_tokens_for_logprob_cpu = [1]
        device = batch.input_ids.device
        batch.global_num_tokens_gpu = torch.tensor([target], dtype=torch.int64, device=device)
        batch.global_num_tokens_for_logprob_gpu = torch.tensor(
            [1], dtype=torch.int64, device=device
        )
    value = native(runner, batch)
    if frame is not None and frame["capture_comparison"]:
        frame["inputs"] = _copy_to_host(batch.input_ids)
        frame["positions"] = _copy_to_host(batch.positions)
    return value


def _model_forward(native, runner, batch, *args, **kwargs):
    frame = FORWARD.get()
    if frame is None:
        return native(runner, batch, *args, **kwargs)
    pool = runner.req_to_token_pool.mamba_pool
    frame["pool"] = pool
    value = native(runner, batch, *args, **kwargs)
    assert not value.can_run_graph
    frame["layers"] = list(pool.mamba_layer_ids)
    if frame["capture_seed"]:
        # The native forward has already resolved the seed's physical checkpoint slot.
        frame["checkpoint_slots"] = _copy_to_host(batch.mamba_track_indices)
    if (indices := frame.pop("state_indices", None)) is not None:
        frame["after"] = _snapshot(pool, indices)
        if frame["capture_comparison"]:
            frame["logits"] = _copy_to_host(
                value.logits_output.next_token_logits[: indices.numel()]
            )
    source = frame.pop("source_indices", None)
    if frame["shared_prefix"]:
        source = SHARED_SOURCE
    if source is not None:
        frame["source_after"] = _snapshot(pool, source)
    frame.pop("pool")
    frame["done"] = torch.cuda.Event()
    frame["done"].record()
    return value


def _before_gdn_layer(backend, layer, forward_batch, *args, **kwargs):
    frame = FORWARD.get()
    if frame is None:
        return
    if "slots" not in frame:
        # Snapshot the native batch once, before the adapter delivers any layer.
        metadata = backend.forward_metadata
        frame["slots"] = _copy_to_host(metadata.mamba_cache_indices)
        frame["offsets"] = _copy_to_host(metadata.query_start_loc)
        if frame["capture_comparison"] or frame["capture_seed"] or frame["delay"] == "overshoot":
            # Exclude padding and the padding control's peer from full state snapshots.
            rids = frame["rids"]
            rows = 1 if rids[0] == PREFIX + "pad-ref-a" else len(rids)
            frame["state_indices"] = metadata.mamba_cache_indices[:rows].clone()
    if frame["delay"] and layer.layer_id == frame["pool"].mamba_layer_ids[-1]:
        torch.cuda._sleep(OVERLAP_DELAY_CYCLES)
        frame["gate"] = torch.cuda.Event()
        frame["gate"].record()


def _on_state(state):
    frame = FORWARD.get()
    if frame is None:
        return
    pool = frame["pool"]
    idx = pool.mamba_layer_ids.index(state.layer_id)
    frame["delivered"].append(
        (
            state.layer_id,
            state.conv_states.is_set_to(pool.mamba_cache.conv[0][idx]),
            state.ssm_states.is_set_to(pool.mamba_cache.temporal[idx]),
            _copy_to_host(state.cache_indices),
            _copy_to_host(state.query_start_loc),
        )
    )
    if "before" in frame:
        indices = state.cache_indices[: len(frame["rids"])]
        for name, tensor in (("conv", state.conv_states), ("ssm", state.ssm_states)):
            frame["before"][name].append(_copy_to_host(tensor.index_select(0, indices)))


def _on_length(record):
    if record.request_id is None or _is_test_request(record.request_id):
        _emit("processed", **record._asdict())


def _with_scheduler(native, scheduler, *args, **kwargs):
    token = SCHEDULER.set(scheduler)
    try:
        return native(scheduler, *args, **kwargs)
    finally:
        SCHEDULER.reset(token)


def _process_result(native, scheduler, batch, result):
    if batch.forward_iter in FRAMES:
        _emit("result", tick=batch.forward_iter)
    return _with_scheduler(native, scheduler, batch, result)


def _replacement_dispatched(_result, _tokenizer, request):
    # The scheduler is paused until the tokenizer has sent the replacement.
    if getattr(request, "rid", None) == PREFIX + "cancel-new":
        (_control() / "cancel-replacement-dispatched").touch()


def _abort(native, scheduler, message):
    value = native(scheduler, message)
    if message.rid == PREFIX + "cancel-old":
        _emit("abort", pending=_pending(scheduler))
    return value


def _release(native, pool, req, *args, **kwargs):
    value = native(pool, req, *args, **kwargs)
    if (scheduler := SCHEDULER.get()) is not None and _is_test_request(req.rid):
        _emit("release", binding=_binding(req, pool), pending=_pending(scheduler))
    return value


def _allocate(native, pool, reqs, *args, **kwargs):
    # The 0.5.22 slot mapping can synchronize the host during allocation.
    scheduler = SCHEDULER.get()
    pending = _pending(scheduler) if scheduler is not None else None
    value = native(pool, reqs, *args, **kwargs)
    if value is not None and pending is not None:
        for req in reqs:
            if _is_test_request(req.rid):
                _emit("bind", binding=_binding(req, pool), pending_at_start=pending)
    return value


def _retract(native, scheduler, batch):
    frame = FRAMES.get(scheduler.forward_ct)
    kind = frame["delay"] if frame is not None else None
    if kind not in ("cold", "warm") or kind in RETRACTIONS:
        return native(scheduler, batch)
    from sglang.srt.managers import scheduler as upstream

    RETRACTIONS.add(kind)
    _emit("retract", case=kind, pending=_pending(scheduler))
    flag, interval = upstream.TEST_RETRACT, upstream.TEST_RETRACT_INTERVAL
    upstream.TEST_RETRACT, upstream.TEST_RETRACT_INTERVAL = True, 1
    try:
        return native(scheduler, batch)
    finally:
        upstream.TEST_RETRACT, upstream.TEST_RETRACT_INTERVAL = flag, interval


def _clear_slots(native, pool, slots, *args, **kwargs):
    frame = FORWARD.get()
    if frame is None or frame["rids"] != [PREFIX + "cancel-new"]:
        return native(pool, slots, *args, **kwargs)
    before = _snapshot(pool, slots)
    value = native(pool, slots, *args, **kwargs)
    frame["clear"] = {
        "slots": _copy_to_host(slots),
        "before": before,
        "after": _snapshot(pool, slots),
    }
    return value


def _copy_mamba_state(native, req_pool, src, dst, *args, **kwargs):
    global SHARED_SOURCE
    frame = FORWARD.get()
    if frame is None:
        return native(req_pool, src, dst, *args, **kwargs)
    rids = frame["rids"]
    shared = frame["shared_prefix"]
    warm_victim = PREFIX + "warm-victim" in rids
    if not (
        shared or warm_victim or PREFIX + "clone-ref-a" in rids or PREFIX + "warm-reference" in rids
    ):
        return native(req_pool, src, dst, *args, **kwargs)
    pool = req_pool.mamba_pool
    source = src[:1] if shared else src
    before = _snapshot(pool, source)
    value = native(req_pool, src, dst, *args, **kwargs)
    copy = frame["copy"] = {
        "src": _copy_to_host(src),
        "dst": _copy_to_host(dst),
        "source_before": before,
    }
    if shared or (warm_victim and "before" in frame):
        copy["dest_after"] = _snapshot(pool, dst)
        if shared:
            SHARED_SOURCE = source.clone()
        else:
            frame["source_indices"] = source.clone()
    return value


def register():
    if not os.getenv("RLK_GDN_TEST_CONTROL"):
        return

    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    from rl_engine.integrations.engines.rollout.sglang import install_gdn_state_adapter

    install_gdn_state_adapter(on_state=_on_state, on_processed_length=_on_length)
    sch = "sglang.srt.managers.scheduler.Scheduler."
    model = "sglang.srt.model_executor.model_runner.ModelRunner."
    pool = "sglang.srt.mem_cache.memory_pool."
    gdn = "sglang.srt.layers.attention.linear.gdn_backend.GDNAttnBackend."
    for target, hook in (
        (sch + "run_batch", _run_batch),
        (sch + "get_next_batch_to_run", _with_scheduler),
        (sch + "process_batch_result", _process_result),
        (sch + "abort_request", _abort),
        (sch + "update_running_batch", _retract),
        (model + "forward", _model_forward),
        (model + "_prepare_eager_forward_batch", _prepare_eager_batch),
        (pool + "HybridReqToTokenPool.alloc", _allocate),
        (pool + "HybridReqToTokenPool.free_mamba_cache", _release),
        (pool + "HybridReqToTokenPool.copy_mamba_state", _copy_mamba_state),
        (pool + "MambaPool.clear_slots", _clear_slots),
    ):
        HookRegistry.register(target, hook, HookType.AROUND)
    HookRegistry.register(gdn + "forward_decode", _before_gdn_layer, HookType.BEFORE)
    HookRegistry.register(gdn + "forward_extend", _before_gdn_layer, HookType.BEFORE)
    HookRegistry.register(
        "sglang.srt.managers.tokenizer_manager.TokenizerManager._dispatch_to_scheduler",
        _replacement_dispatched,
        HookType.AFTER,
    )
