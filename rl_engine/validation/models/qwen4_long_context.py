# SPDX-License-Identifier: Apache-2.0
"""QW4-64: exercise long prefixes on synthetic inputs before scheduling model runs."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Iterator
from math import ceil

import torch
from torch import Tensor

from rl_engine.contracts.operators.qsa_block_select import qwen4_qsa_block_select_contract
from rl_engine.models.qwen4.ple import PleHashLayout, ple_ngram_hash
from rl_engine.models.qwen4.spec import LAYER_TYPES, MODEL_ID
from rl_engine.models.qwen4.spec import OFFICIAL_FINGERPRINT as SPEC
from rl_engine.ops.attention.qsa_block_select import expand_qsa_selected_tokens, qsa_select_blocks
from rl_engine.reference.linear_attn import CausalConv1dUpdateOp, GatedDeltaRuleRecurrentStepOp
from rl_engine.reference.quant import (
    NVFP4_GROUP_SIZE,
    NVFP4_ROW_BYTES_PER_GROUP,
    nvfp4_kv_quantize,
    pack_vllm_nvfp4_row,
)

STAGES = (4096, 32768, 131072, 262144, SPEC["max_position_embeddings"])
_QSA = qwen4_qsa_block_select_contract(SPEC)
_QSA_LAYERS = LAYER_TYPES.count("full_attention")
_HEADS = SPEC["num_key_value_heads"]
_DIM = SPEC["head_dim"]
_ROW = _DIM // NVFP4_GROUP_SIZE * NVFP4_ROW_BYTES_PER_GROUP
_PAGE = 16  # Fixture page size, independent of the four-token selection blocks.


def kv_bytes(length: int) -> dict:
    """One unpadded request, both K and V, all QSA layers. Excludes the indexer."""
    if type(length) is not int or not 0 < length <= STAGES[-1]:
        raise ValueError("length outside the Qwen4 context window")
    rows = length * 2 * _HEADS * _QSA_LAYERS
    return {
        "payload": rows * (_DIM // 2),
        "scales": rows * (_DIM // NVFP4_GROUP_SIZE),
        "total": rows * _ROW,
    }


def _check_rows(actual: Tensor, expected: Tensor, field: str) -> None:
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise AssertionError(f"{field} layout mismatch")
    if not torch.equal(actual, expected):
        first = (actual != expected).reshape(len(actual), -1).any(1).nonzero()[0, 0].item()
        raise AssertionError(f"{field} mismatch at row {first}")


def _check_qsa(length: int, device: str) -> Tensor:
    """Probe absolute queries at budget rollover and at the end of a long prefix."""
    budget = SPEC["indexer_budget"]
    ratio = _QSA.compress_ratio
    lengths = sorted(
        {
            1,
            ratio - 1,
            ratio,
            *range(budget - 1, budget + ratio + 2),
            *range(length - 4, length + 1),
        }
    )
    lengths = [n for n in lengths if 0 < n <= length]
    # Repeated scores force ties at the selection cutoff. Future blocks would win if visible.
    width = length // ratio + 1
    scores = torch.full((len(lengths), width), 1000.0, dtype=torch.float32)
    expected_blocks, expected_tokens = [], []
    for row, n in enumerate(lengths):
        count, tail = divmod(n, ratio)
        values = [(i * 37 + n) % 61 for i in range(count)]
        scores[row, :count] = torch.tensor(values, dtype=torch.float32)
        # Independent finite-score oracle. A larger local ID wins an exact tie.
        order = sorted(range(count), key=lambda i: (values[i], i), reverse=True)
        chosen = order[: _QSA.block_topk]
        expanded = [i * ratio + j for i in chosen for j in range(ratio)] + list(range(n - tail, n))
        expected_blocks.append(chosen + [-1] * (_QSA.block_topk - len(chosen)))
        expected_tokens.append(expanded + [-1] * (_QSA.selection_width - len(expanded)))

    positions = torch.tensor(lengths, dtype=torch.int32, device=device) - 1
    blocks = qsa_select_blocks(
        scores.to(device), positions, contract=_QSA, impl="golden" if device == "cpu" else "cuda"
    )
    tokens = expand_qsa_selected_tokens(blocks, positions, contract=_QSA).cpu()
    _check_rows(blocks.cpu(), torch.tensor(expected_blocks, dtype=torch.int32), "QSA blocks")
    _check_rows(tokens, torch.tensor(expected_tokens, dtype=torch.int32), "QSA expansion")
    return tokens


def _check_kv(length: int, device: str, selected: Tensor) -> dict:
    """Write one layer in odd chunks, then read in logical and sparse attention order."""
    if device == "cuda":
        from rl_engine.backends.cuda.quant import nvfp4_kv_quantize_cuda as quantize
    else:
        quantize = nvfp4_kv_quantize

    rng = torch.Generator().manual_seed(64)
    pages = ceil(length / _PAGE)
    table = torch.randperm(pages, generator=rng)
    # Shuffle physical pages and leave one poison page outside the request.
    pool = torch.full((pages + 1, _PAGE, 2, _HEADS, _ROW), 173, device=device, dtype=torch.uint8)
    reference = torch.empty(length, 2, _HEADS, _ROW, dtype=torch.uint8)
    # The oracle never shares chunk boundaries with the writer except at the start/end.
    kv = torch.randn(length, 2, _HEADS, _DIM, generator=rng, dtype=torch.bfloat16)
    for start in range(0, length, 1024):
        span = slice(start, start + 1024)
        packed, scales = nvfp4_kv_quantize(kv[span])
        reference[span, ..., : _DIM // 2] = packed
        reference[span, ..., _DIM // 2 :] = scales.view(torch.uint8)
    for start in range(0, length, 509):
        x = kv[start : start + 509]
        pos = torch.arange(start, start + len(x))
        slots = table[pos // _PAGE] * _PAGE + pos % _PAGE
        pool.flatten(0, 1)[slots.to(device)] = pack_vllm_nvfp4_row(*quantize(x.to(device)))

    # Read through the page table independently of the writer's flattened addressing.
    rows = pool.index_select(0, table.to(device)).flatten(0, 1).cpu()
    if not (pool[-1] == 173).all() or not (rows[length:] == 173).all():
        raise AssertionError("NVFP4 write outside valid tokens")
    for part, span in (("payload", slice(None, _DIM // 2)), ("scales", slice(_DIM // 2, None))):
        _check_rows(rows[:length, ..., span], reference[..., span], f"NVFP4 {part}")
    # Never index the pool with QSA's -1 padding.
    positions = selected[selected >= 0].long()
    page = table[positions // _PAGE].to(device)
    gathered = pool[page, (positions % _PAGE).to(device)].cpu()
    _check_rows(gathered, reference[positions], "QSA paged read")
    return {
        "page_size": _PAGE,
        "single_layer_pool_bytes_including_guard": pool.numel(),
        "selected_tokens_checked": positions.numel(),
        "logical_all_layer_bytes": kv_bytes(length),
    }


def _ple_layout(device: str) -> PleHashLayout:
    return PleHashLayout.from_config(
        vocab_size=SPEC["vocab_size"],
        eos_token_id=SPEC["eos_token_id"],
        ngram_vocab_size_base=SPEC["ngram_vocab_size_base"],
        ple_layer_index=0,
        device=device,
    )


def _ple_addresses(ids: Tensor, span: int, stride: int) -> Tensor:
    # Split at checkpoint boundaries *before* applying the padded physical stride.
    return (ids // span) * stride + ids % span


def _check_ple(length: int, device: str) -> dict:
    """Compare whole host hashing and a chunked lookup in a sparse padded table."""
    host = _ple_layout("cpu")
    ids = torch.randint(SPEC["vocab_size"], (length,), generator=torch.Generator().manual_seed(64))
    # Include both an EOS boundary and ordinary rolling history across chunk splits.
    ids[1020::3063] = host.eos_token_id
    empty = ids.new_full((1, 2), host.eos_token_id)
    full = ple_ngram_hash(ids, ids.new_tensor([0, length]), empty, host)
    layout = _ple_layout(device)
    previous = empty.to(device)
    chunks = []
    for part in ids.to(device).split(1021):
        chunks.append(ple_ngram_hash(part, part.new_tensor([0, len(part)]), previous, layout))
        previous = torch.cat((previous[0], part))[-2:].unsqueeze(0)
    chunked = torch.cat(chunks)
    _check_rows(chunked.cpu(), full, "PLE history")

    # Each stored tag is the logical row ID. Retain just touched rows, including both
    # sides of every shard boundary, instead of allocating the 38 GiB embedding table.
    valid = int(host.primes.sum())
    # Independent oracle for the pinned Qwen4 release. Its 128 checkpoint tensors
    # have 1,250,028 rows each. VeOmni pads each local shard to 1,250,304 rows.
    checkpoint_span, physical_stride = 1_250_028, 1_250_304
    if (valid, SPEC["split_ngram_parts"]) != (160_003_086, 128):
        raise AssertionError("PLE geometry differs from the pinned checkpoint")
    span = ceil(valid / 512) * 512 // SPEC["split_ngram_parts"]
    stride = ceil(span / 512) * 512
    splits = torch.arange(checkpoint_span, valid, checkpoint_span)
    probes = torch.cat((splits - 1, splits, torch.tensor([0, valid - 1])))
    requested = torch.cat((full.flatten(), probes))
    tags = torch.unique(requested, sorted=True)
    if tags[0] < 0 or tags[-1] >= valid:
        raise AssertionError("PLE row outside the logical table")
    # Host construction uses explicit shard boundaries rather than the runtime quotient.
    shard = torch.bucketize(tags, splits, right=True)
    locations = (tags + shard * (physical_stride - checkpoint_span)).to(device)
    addresses = _ple_addresses(torch.cat((chunked.flatten(), probes.to(device))), span, stride)
    indices = torch.searchsorted(locations, addresses)
    if (indices == len(tags)).any() or not torch.equal(locations[indices], addresses):
        raise AssertionError("PLE lookup into padding or absent row")
    _check_rows(tags.to(device)[indices].cpu(), requested, "PLE placement")
    return {
        "chunk_count": len(chunks),
        "hash_ids_checked": full.numel(),
        "boundary_ids_checked": len(probes),
        "checkpoint_rows_per_shard": span,
        "padded_rows_per_shard": stride,
        "placement": "host_vs_sparse_padded_row_tags",
    }


def _restore_gdn(state, history):
    """Restore both banks from slot 1 into slot 2 in fresh storage. Slot zero is null."""
    restored = torch.zeros_like(state), torch.zeros_like(history)
    restored[0][2].copy_(state[1])
    restored[1][2].copy_(history[1])
    return restored


def _check_gdn_bits(actual, expected, field, offset):
    if not torch.isfinite(actual).all():
        raise AssertionError(f"GDN {field} non-finite at offset {offset}")
    if actual.dtype != expected.dtype or not torch.equal(
        actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)
    ):
        raise AssertionError(f"GDN {field} mismatch at offset {offset}")


@torch.inference_mode()
def check_gdn(length: int) -> dict:
    """Run reduced CPU recurrence over the entire prefix and replay its last four tokens."""
    if type(length) is not int or length < 7:
        raise ValueError("GDN needs three history tokens and four replay tokens")
    # One Q/K head of width 3, two V heads of width 2. Non-square state exposes V/K swaps.
    rng = torch.Generator().manual_seed(64)
    x = torch.randn(length, 10, generator=rng, device="cpu").bfloat16()
    weight = x.new_tensor([0.125, 0.25, -0.5, 0.75]).repeat(10, 1)
    gates = x.new_tensor([[0.25, -0.5]])
    log_a = gates.new_tensor([-1.0, -3.0], dtype=torch.float32)
    bias = torch.zeros_like(log_a)
    state = log_a.new_zeros(3, 2, 2, 3)
    history = x.new_zeros(3, 10, 3)
    first, second = x.new_tensor([[1], [2]], dtype=torch.long)
    conv, step = CausalConv1dUpdateOp(), GatedDeltaRuleRecurrentStepOp()

    def advance(token, bank, tail, slot):
        qkv, tail = conv(token, tail, weight, slot)
        output, bank = step(
            qkv, gates, gates, log_a, bias, bank, slot, scale=3**-0.5, num_k_heads=1
        )
        return output, bank, tail

    cut = length - 4
    for t in range(length):
        if t == cut:
            replay, past = _restore_gdn(state, history)
            _check_gdn_bits(replay[2], state[1], "recurrent", t)
            _check_gdn_bits(past[2], x[t - 3 : t].T, "history", t)
        token = x[t : t + 1]
        ref, state, history = advance(token, state, history, first)
        if not (torch.isfinite(ref).all() and torch.isfinite(state[1]).all()):
            raise AssertionError(f"GDN reference non-finite at offset {t + 1}")
        if t >= cut:
            out, replay, past = advance(token, replay, past, second)
            _check_gdn_bits(out, ref, "output", t + 1)
            _check_gdn_bits(replay[2], state[1], "recurrent", t + 1)
            _check_gdn_bits(past[2], history[1], "history", t + 1)
            _check_gdn_bits(past[2], x[t - 2 : t + 1].T, "raw history", t + 1)
    return {
        "tokens": length,
        "restored_tokens": length - cut,
        "state_shape": list(state.shape[1:]),
        "state_dtype": str(state.dtype),
        "history_shape": list(history.shape[1:]),
        "history_dtype": str(history.dtype),
    }


@torch.inference_mode()
def run(length: int, device: str = "cpu") -> dict:
    """This component probe cannot qualify a model or unlock a longer context."""
    if type(length) is not int or length not in STAGES[:2]:
        raise ValueError("fixture supports only 4096 or 32768 tokens")
    if device not in ("cpu", "cuda"):
        raise ValueError("expected cpu or cuda")
    if device == "cuda":
        if torch.version.hip is not None or not torch.cuda.is_available():
            raise RuntimeError("CUDA probe requires an NVIDIA GPU and compiled rl_engine._C")
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    selected = _check_qsa(length, device)
    kv = _check_kv(length, device, selected)
    ple = _check_ple(length, device)
    peak = None
    if device == "cuda":
        torch.cuda.synchronize()
        peak = {
            "gpu": torch.cuda.get_device_name(),
            "allocated_bytes": torch.cuda.max_memory_allocated(),
            "reserved_bytes": torch.cuda.max_memory_reserved(),
        }
    return {
        "model_geometry": MODEL_ID,
        "scope": "synthetic_components",
        "torch": str(torch.__version__),
        "device": device,
        "length": length,
        "qsa": {
            "queries_checked": len(selected),
            "max_selected_tokens": int((selected >= 0).sum(1).max()),
            "last_selected_tokens": int((selected[-1] >= 0).sum()),
        },
        "nvfp4_kv": kv,
        "ple": ple,
        "gdn_reduced_cpu": check_gdn(length),
        "fixture_cuda_peak": peak,
        "full_text_validated": False,
    }


def measure_text_stages(
    validate_prefix: Callable[[int], int], *, through: int, headroom_bytes: int
) -> Iterator[dict]:
    """For an accepted, resident, single-GPU text model in a dedicated process.

    The caller validates one fresh request and returns the actual number of tokens
    checked. Callbacks must raise on failure. Never feed in a component report.
    Keep weights, PLE placement, parallelism and chunk size fixed across stages.
    """
    if type(through) is not int or through not in STAGES:
        raise ValueError("expected a QW4-64 stage")
    if type(headroom_bytes) is not int or headroom_bytes <= 0:
        raise ValueError("reserve positive headroom_bytes for runtime overhead")
    if torch.version.hip is not None or not torch.cuda.is_available():
        raise RuntimeError("text measurement requires NVIDIA CUDA")

    gpu = torch.cuda.current_device()

    def snapshot():
        if torch.cuda.current_device() != gpu:
            raise RuntimeError("CUDA device changed during text measurement")
        torch.cuda.synchronize(gpu)
        free, total = torch.cuda.mem_get_info(gpu)
        reserved = torch.cuda.memory_reserved(gpu)
        return reserved, min(total, free + reserved) - headroom_bytes

    previous_length = previous_peak = previous_allocated = 0
    allocated_growth = 0
    growth = kv_bytes(1)["total"]
    for length in STAGES[: STAGES.index(through) + 1]:
        reserved, limit = snapshot()
        delta = length - previous_length
        # Cached blocks can mask rising allocations. Project the two peaks
        # independently so that reusable space is not counted twice.
        estimate = max(
            max(previous_peak, reserved) + growth * delta,
            previous_allocated + allocated_growth * delta,
        )
        if estimate > limit:
            raise MemoryError(f"{length} tokens need an estimated {estimate} bytes, limit {limit}")
        # Native reset starts the peak at the current reservation. Releasing cached
        # blocks during validation lowers the current counter but preserves that peak.
        torch.cuda.reset_peak_memory_stats(gpu)
        checked = validate_prefix(length)
        final_reserved, final_limit = snapshot()
        if type(checked) is not int or checked != length:
            raise ValueError(f"expected {length} validated tokens, got {checked!r}")
        peak = torch.cuda.max_memory_reserved(gpu)
        allocated = torch.cuda.max_memory_allocated(gpu)
        if not 0 < allocated <= peak <= min(limit, final_limit) or peak < max(
            reserved, final_reserved
        ):
            raise MemoryError(
                f"invalid or excessive CUDA peak at {length} tokens: "
                f"allocated={allocated}, reserved={peak}, limits={limit}/{final_limit}"
            )
        # From 32K on, account for the measured slope as well as logical KV growth.
        if previous_length:
            growth = max(growth, ceil((peak - previous_peak) / delta))
            allocated_growth = max(allocated_growth, ceil((allocated - previous_allocated) / delta))
        previous_length, previous_peak, previous_allocated = length, peak, allocated
        yield {
            "length": length,
            "estimated_bytes": estimate,
            "limit_bytes": limit,
            "end_limit_bytes": final_limit,
            "headroom_bytes": headroom_bytes,
            "cuda_device": gpu,
            "peak_allocated_bytes": allocated,
            "peak_reserved_bytes": peak,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--through", choices=STAGES[:2], type=int, default=STAGES[1])
    args = parser.parse_args()
    torch.set_num_threads(1)
    reports = [run(n, args.device) for n in STAGES[:2] if n <= args.through]
    print(json.dumps(reports, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
