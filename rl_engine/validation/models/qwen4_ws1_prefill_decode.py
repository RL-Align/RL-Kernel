# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""QW4-30: compare packed prefill and cached decode at logical request boundaries."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, fields
from functools import partial
from typing import Protocol

import torch

from rl_engine.models.qwen4.spec import OFFICIAL_FINGERPRINT, TEXT_SEMANTICS
from rl_engine.reference.packing.pack import NativePackOp


@dataclass(frozen=True)
class PackedStep:
    """Rows identify requests across calls, independently of packed order or cache slots."""

    rows: tuple[int, ...]
    token_ids: torch.Tensor  # [T], unpadded
    positions: torch.Tensor  # [T], zero-based within the original request
    cu_seqlens: torch.Tensor  # CPU [len(rows) + 1], repeated offsets for empty segments


@dataclass(frozen=True)
class StepOutput:
    """Token-major output and ordered request-local QSA block IDs (fixed width, -1 padded)."""

    output: torch.Tensor
    selected_blocks: torch.Tensor


@dataclass(frozen=True)
class HybridCache:
    """Logical readback for one request. Stack layers inside each field, omit unused pages."""

    gdn_recurrent: torch.Tensor
    gdn_conv: torch.Tensor
    qsa_kv: torch.Tensor  # [length, ...] K and V payload in logical token order
    qsa_scales: torch.Tensor  # [length, ...] corresponding scale bytes
    qsa_indexer: torch.Tensor  # [ceil(length/4), ...], including the current partial block
    ple_tokens: torch.Tensor  # [2] raw n-gram history
    ple_conv: torch.Tensor  # [9, ...] dilated convolution history


class PrefillDecodeSession(Protocol):
    """An adapter owns its cache. Each decode segment contains exactly one new token."""

    def prefill(self, batch: PackedStep) -> StepOutput: ...
    def decode(self, batch: PackedStep) -> StepOutput: ...
    def read_cache(self, row: int) -> HybridCache: ...


SessionFactory = Callable[[int, int, torch.device], PrefillDecodeSession]


def _compare(
    expected: torch.Tensor, actual: torch.Tensor, where: str, *, token_start: int | None = None
) -> None:
    if expected.shape != actual.shape or expected.dtype != actual.dtype:
        raise AssertionError(
            f"{where}: expected {expected.shape} {expected.dtype}, "
            f"got {actual.shape} {actual.dtype}"
        )
    if expected.device != actual.device:
        raise AssertionError(f"{where}: device changed {expected.device} -> {actual.device}")
    if actual.is_floating_point() and not torch.isfinite(actual).all():
        raise AssertionError(f"{where}: non-finite value")

    def raw(tensor: torch.Tensor) -> torch.Tensor:
        # Flatten logical elements before reinterpreting bytes, including strided readbacks.
        flat = tensor.reshape(-1)
        if flat.stride(0) != 1:
            flat = flat.clone(memory_format=torch.contiguous_format)
        return flat.view(torch.uint8)

    left, right = raw(expected), raw(actual)
    if not torch.equal(left, right):
        byte = int((left != right).byte().argmax())
        if token_start is not None:
            where += f" token={token_start + byte // (left.numel() // len(expected))}"
        mismatches = int((left != right).sum())
        raise AssertionError(
            f"{where}: bitwise mismatch at byte {byte} ({mismatches}/{left.numel()} bytes)"
        )


def _check_output(result: StepOutput, step: PackedStep, where: str) -> None:
    for name in ("output", "selected_blocks"):
        tensor = getattr(result, name)
        if tensor.ndim < 1 or len(tensor) != len(step.token_ids) or not tensor.numel():
            raise AssertionError(f"{where} {name}: expected one nonempty value per token")
        if tensor.device != step.token_ids.device:
            raise AssertionError(f"{where} {name}: expected device {step.token_ids.device}")
    if not result.output.is_floating_point():
        raise AssertionError(f"{where} output: expected floating point")
    blocks = result.selected_blocks
    if blocks.ndim < 2 or blocks.dtype not in (torch.int32, torch.int64):
        raise AssertionError(f"{where} selected_blocks: expected integer block IDs [T, ..., K]")
    if blocks.shape[-1] != TEXT_SEMANTICS["indexer_budget_blocks"]:
        raise AssertionError(f"{where} selected_blocks: expected Qwen4's 512 block slots")
    # QW4-23 ranks only complete blocks. A missing selection on both paths must not
    # pass just because both arrays are filled with -1. Partial tokens enter separately.
    ratio = OFFICIAL_FINGERPRINT["indexer_compress_ratio"]
    complete = ((step.positions + 1) // ratio).view(-1, *([1] * (blocks.ndim - 1)))
    required = torch.arange(blocks.shape[-1], device=blocks.device) < complete
    if not torch.where(required, (blocks >= 0) & (blocks < complete), blocks == -1).all():
        raise AssertionError(f"{where} selected_blocks: invalid causal range or padding")
    ranked = blocks.sort(dim=-1).values
    if ((ranked[..., 1:] == ranked[..., :-1]) & (ranked[..., 1:] >= 0)).any():
        raise AssertionError(f"{where} selected_blocks: duplicate block ID")


def _check_cache(expected: HybridCache, actual: HybridCache, end: int, where: str) -> None:
    ratio = OFFICIAL_FINGERPRINT["indexer_compress_ratio"]
    lengths = {
        "qsa_kv": end,
        "qsa_scales": end,
        "qsa_indexer": (end + ratio - 1) // ratio,
        "ple_tokens": OFFICIAL_FINGERPRINT["ngram_size"] - 1,
        "ple_conv": (OFFICIAL_FINGERPRINT["ple_conv_kernel_size"] - 1) * 3,
    }
    for field in fields(HybridCache):
        name = field.name
        tensor = getattr(actual, name)
        if end and not tensor.numel():
            raise AssertionError(f"{where} {name}: empty readback for a live request")
        if name in lengths and (not tensor.ndim or len(tensor) != lengths[name]):
            raise AssertionError(f"{where} {name}: expected leading length {lengths[name]}")
        if name == "gdn_conv" and tensor.shape[-1:] != (3,):
            raise AssertionError(f"{where} gdn_conv: expected three history columns")
        _compare(getattr(expected, name), tensor, f"{where} {name}")


def _execute(call: Callable[[PackedStep], StepOutput], step: PackedStep, where: str) -> StepOutput:
    # A frozen dataclass still permits in-place writes to its tensors.
    inputs = (step.token_ids, step.positions, step.cu_seqlens)
    saved = [tensor.clone() for tensor in inputs]
    result = call(step)
    names = ("token_ids", "positions", "cu_seqlens")
    for name, before, after in zip(names, saved, inputs, strict=True):
        if not torch.equal(before, after) or before.dtype != after.dtype:
            raise AssertionError(f"{where}: provider modified {name}")
    _check_output(result, step, where)
    return result


def _singleton(
    factory: SessionFactory, tokens: torch.Tensor
) -> tuple[StepOutput | None, HybridCache]:
    """Replay a prefix without packing, cache reuse or any unrelated request."""
    session = factory(1, max(1, len(tokens)), tokens.device)
    if not len(tokens):
        return None, session.read_cache(0)
    step = PackedStep(
        (0,),
        tokens.clone(),
        torch.arange(len(tokens), device=tokens.device),
        torch.tensor([0, len(tokens)], device="cpu"),
    )
    result = _execute(session.prefill, step, "singleton")
    # read_cache may reuse storage from the preceding forward, even on a singleton.
    snapshot = StepOutput(result.output.clone(), result.selected_blocks.clone())
    return snapshot, session.read_cache(0)


def _boundaries(
    lengths: list[int], cuts: tuple[int, ...], suffix: int, *, mixed: bool
) -> Iterator[tuple[str, list[int]]]:
    prompts = [max(1, n - suffix) if n else 0 for n in lengths]
    if mixed:
        # Delay the longest prompt. Decode a different row while it arrives.
        # Any other ongoing requests pause for this call, then resume together.
        delayed = lengths.index(max(lengths))
        lead = next(i for i, n in enumerate(lengths) if i != delayed and n >= 2)
        first = prompts.copy()
        first[delayed] = 0
        yield "prefill", first
        prompts[lead] += 1
        yield "mixed", prompts
    else:
        for cut in cuts:
            yield "prefill", [min(cut, n) for n in prompts]
        yield "prefill", prompts
    for offset in range(1, suffix + 1):
        yield "decode", [min(n, p + offset) for n, p in zip(lengths, prompts, strict=True)]


@torch.inference_mode()
def assert_qwen4_prefill_decode(
    factory: SessionFactory,
    token_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    chunk_ends: tuple[int, ...],
    decode_tokens: int = 2,
    include_mixed: bool = False,
) -> None:
    """Assert strict schedule invariance for a fixed teacher-forced batch.

    The factory takes (batch_size, max_length, device) and returns a fresh session with
    identical weights. Use the non-padding mask, including prompt tokens. Chunk ends are
    exclusive logical positions, capped per row to reserve a suffix for cached decode.
    Short rows always prefill at least one token. Empty and finished rows must stay intact.
    With include_mixed, also require session.mixed(step, num_decodes=1) for a single
    packed call containing a cached token followed by a different request's fresh prompt.
    This checks consistency within a provider. Operator accuracy is a separate judgment.
    """
    if token_ids.ndim != 2 or token_ids.dtype != torch.int64:
        raise ValueError("token_ids must be int64 [batch, sequence]")
    if attention_mask.shape != token_ids.shape or attention_mask.device != token_ids.device:
        raise ValueError("attention_mask must match token_ids shape and device")
    if not ((attention_mask == 0) | (attention_mask == 1)).all():
        raise ValueError("attention_mask must be binary")
    if type(decode_tokens) is not int or decode_tokens < 1:
        raise ValueError("decode_tokens must be positive")
    mask = attention_mask.bool()
    lengths = mask.sum(1).tolist()
    if sum(n > 0 for n in lengths) < 2:
        raise ValueError("at least two live requests are required to test row isolation")
    if include_mixed and sum(n >= 2 for n in lengths) < 2:
        raise ValueError("mixed execution needs two requests with at least two tokens each")
    longest = max(lengths)
    if not chunk_ends or any(type(c) is not int or c <= 0 for c in chunk_ends):
        raise ValueError("chunk_ends must contain positive integers")
    if tuple(sorted(set(chunk_ends))) != chunk_ends or chunk_ends[-1] >= longest - decode_tokens:
        raise ValueError("chunk_ends must increase strictly inside the longest prefill")

    rows = tuple(range(len(lengths)))
    positions = mask.long().cumsum(1) - 1
    sequences = [ids[keep] for ids, keep in zip(token_ids, mask, strict=True)]
    active = token_ids[mask]
    if ((active < 0) | (active >= OFFICIAL_FINGERPRINT["vocab_size"])).any():
        raise ValueError("active token_ids must be in the Qwen4 vocabulary")
    # Compare *all* emitted tokens with a single uninterrupted pass, even the first chunk.
    full: dict[int, StepOutput] = {}
    for row, tokens in enumerate(sequences):
        result, _ = _singleton(factory, tokens)
        if result is not None:
            full[row] = result

    schedules = [
        ("packed", (), 0),
        ("chunked", chunk_ends, 0),
        ("cached", (), decode_tokens),
        ("chunked-cached", chunk_ends, decode_tokens),
    ]
    if include_mixed:
        schedules.append(("interleaved", (), decode_tokens))
    for case, cuts, suffix in schedules:
        session = factory(len(rows), longest, token_ids.device)
        starts = [0] * len(rows)
        for phase, ends in _boundaries(lengths, cuts, suffix, mixed=case == "interleaved"):
            # Reverse the live batch at handoff and drop finished requests. Logical rows
            # keep their original identities even as the packed offsets change.
            if phase == "decode":
                order = tuple(i for i in reversed(rows) if starts[i] < ends[i])
                call = session.decode
            elif phase == "mixed":
                active_rows = [i for i in rows if starts[i] < ends[i]]
                order = tuple(sorted(active_rows, key=lambda i: starts[i] == 0))
                mixed_call = getattr(session, "mixed", None)
                if not callable(mixed_call):
                    raise TypeError("include_mixed requires session.mixed(step, num_decodes=...)")
                call = partial(mixed_call, num_decodes=1)
            else:
                order = rows
                call = session.prefill
            keep = torch.stack(
                [mask[i] & (positions[i] >= starts[i]) & (positions[i] < ends[i]) for i in order]
            )
            ids, cu = NativePackOp()(token_ids[list(order)], keep)
            step = PackedStep(order, ids, positions[list(order)][keep], cu.cpu())
            where = f"{case} {phase}"
            offsets = step.cu_seqlens.tolist()
            result = _execute(call, step, where)
            for j, row in enumerate(order):
                start, end = starts[row], ends[row]
                if start == end:
                    continue
                for name in ("output", "selected_blocks"):
                    _compare(
                        getattr(full[row], name)[start:end],
                        getattr(result, name)[offsets[j] : offsets[j + 1]],
                        f"{where} row={row} end={end} {name}",
                        token_start=start,
                    )
            # Check even idle rows immediately. An overwritten state can be repaired by
            # the next append and would be invisible in a final-output-only comparison.
            for row, end in enumerate(ends):
                label = f"{where} row={row} end={end}"
                # A second readback may overwrite the adapter's scratch buffers.
                live = session.read_cache(row)
                snapshot = HybridCache(*(getattr(live, f.name).clone() for f in fields(live)))
                replay, reference = _singleton(factory, sequences[row][:end])
                if replay is not None:
                    for name in ("output", "selected_blocks"):
                        _compare(
                            getattr(full[row], name)[:end],
                            getattr(replay, name),
                            f"{label} singleton replay {name}",
                            token_start=0,
                        )
                _check_cache(reference, snapshot, end, label)
            starts = ends
