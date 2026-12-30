# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Real-vocabulary parallel tool-call replay on the row 07 shuffled-page CUDA fixture.

    python -m benchmarks.dsv41_1214_ablation_prefix_cache_toolcall \
        --meta /path/to/1214 --output report.json

Requires #1134 with its test fixtures, the SM90 extension and local 1214 metadata.
Only the tokenizer and vocabulary map are real. All seven layers use random weights.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import tokenizers
import torch
from torch import Tensor

from rl_engine.validation.ablation.dsv41_1214_ablation_prefix_cache_toolcall import (
    CUTS,
    Chunk,
    Request,
    check_restore,
    compare,
    prefix_bytes,
    verify_result,
)


def trajectories(meta: Path, seed: int) -> tuple[list[Request], int, list[int]]:
    """Build two strict histories, with both results arriving in reverse call order."""
    try:
        revisions = import_module("rl_engine.models.deepseek_v41.revisions")
        bridge = import_module("rl_engine.integrations.dsv41.prompt_bridge")
    except ModuleNotFoundError as exc:
        raise RuntimeError("requires #1134 including the row 03 prompt bridge") from exc

    revisions.verify_checkpoint_identity(meta, "1214")
    backend = tokenizers.Tokenizer.from_file(str(meta / "tokenizer.json"))
    tok = SimpleNamespace(backend_tokenizer=backend)
    calls = [
        {
            "id": key,
            "type": "function",
            "function": {"name": "inspect", "arguments": json.dumps({"item": "report" + key})},
        }
        for key in "ab"
    ]
    user = "Compare both results. List ticket states for " + ", ".join(map(str, range(10))) + "."
    details = " ".join(f"Ticket {i} closed after review." for i in range(10))

    def encode(a: str, b: str) -> tuple[int, ...]:
        payload = {"a": f"{a}. {details}", "b": b}
        messages = [
            {"role": "user", "content": user},
            {"role": "assistant", "content": "", "tool_calls": calls},
            *[
                {
                    "role": "tool",
                    "tool_call_id": k,
                    "content": payload[k] + " <｜Assistant｜> <｜point｜>42<｜/point｜>",
                }
                for k in "ba"
            ],
            {"role": "assistant", "content": "Checked both."},
            {"role": "user", "content": "Summarize changes."},
        ]
        ids, _ = bridge.tokenize_dsv41_messages(
            messages, tok, thinking_mode="chat", append_eos=True
        )
        return tuple(ids)

    pairs = [("passed", "pending"), ("failed: rotated input", "retry immediately")]
    requests = [Request(str(j), encode(a, b), seed) for j, (a, b) in enumerate(pairs)]
    # Change result b alone to find the end of the first result without
    # guessing how a character offset maps to a BPE boundary.
    ends = [
        common(req.ids, encode(a, "unknown")) for req, (a, _) in zip(requests, pairs, strict=True)
    ]
    turn = requests[0].ids.index(backend.token_to_id("<｜end▁of▁sentence｜>")) + 1
    split = common(requests[0].ids, requests[1].ids)
    if not turn < split < 127 < max(CUTS) < min(ends) or ends[0] == ends[1]:
        raise ValueError("expected unequal first results spanning the long boundary cases")
    return requests, turn, ends


def common(a: tuple[int, ...], b: tuple[int, ...]) -> int:
    for i, (x, y) in enumerate(zip(a, b, strict=False)):
        if x != y:
            return i
    return min(len(a), len(b))


@dataclass
class Slot:
    request: Request
    row: int
    start: int
    lookback: Tensor


def _engine_caches():
    # The staging branch already has engine_caches, but only row 07 adds replay.
    caches = import_module("rl_engine.integrations.dsv41.engine_caches")
    if not hasattr(caches, "PrefixCacheStore"):
        raise RuntimeError("requires row 07 PrefixCacheStore and its fixtures (#1134)")
    return caches


def _step(
    model: Any, layers: list, slots: list[Slot], ends: list[int], *, erase_history: bool = False
) -> tuple[list[Chunk], int | None]:
    """Run a packed step, checking the actual windows consumed by the model."""
    from rl_engine.models.deepseek_v41.attention import Dsv41Batch
    from rl_engine.models.deepseek_v41.engram import ngram_windows
    from tests.models.deepseek_v41.test_dsv41_prefix_cache import _slice_rows

    caches = _engine_caches()
    rows = [s.row for s in slots]
    if not rows or len(set(rows)) != len(rows) or len(slots) != len(ends):
        raise ValueError("invalid packed requests")
    if any(not 0 <= r < len(layers[0].swa_table) for r in rows):
        raise ValueError("request slot out of bounds")

    seqs, positions, lengths = [], [], []
    for slot, end in zip(slots, ends, strict=True):
        if not slot.start < end < len(slot.request.ids):
            raise ValueError("invalid chunk or missing target")
        seqs.append(torch.tensor(slot.request.ids, device="cuda"))
        positions.append(torch.arange(slot.start, end, device="cuda"))
        lengths.append(end - slot.start)
    inputs = torch.cat([s[p] for s, p in zip(seqs, positions, strict=True)])
    targets = torch.cat([s[p + 1] for s, p in zip(seqs, positions, strict=True)])
    qsl = torch.tensor([0, *lengths], device="cuda").cumsum(0)
    depth = model.config.engram_max_ngram_size
    win = caches.engram_windows(inputs, qsl, torch.stack([s.lookback for s in slots]), depth)
    bad = (win != ngram_windows(seqs, positions, depth)).any(1).nonzero()
    first_window = None
    if bad.numel():
        if not erase_history or len(slots) != 1:
            raise ValueError("Engram windows differ from full history")
        first_window = slots[0].start + int(bad[0, 0])
    elif erase_history:
        raise ValueError("history intervention did not alter a window")

    step = caches.StepCaches(
        model.config, _slice_rows(layers, rows), ends, lengths, validate_prefix_carry=True
    )
    batch = Dsv41Batch.from_lens(ends, lengths, model.config.sliding_window)
    h, streams = model.forward_batch(
        inputs, batch, step.caches, engram_windows=win, return_streams=True
    )
    step.finish()
    lp, _ = model.selected_logprob(h, targets)
    n_rows = sum(lengths)
    if (
        len(streams) != model.config.num_hidden_layers
        or h.shape != (n_rows, model.config.hidden_size)
        or any(t.shape != (n_rows, 4, h.shape[1]) for t in streams)
        or lp.shape != (n_rows,)
    ):
        raise ValueError("unexpected packed output shape")
    parts = []
    offset = 0
    for slot, end, n in zip(slots, ends, lengths, strict=True):
        region = slice(offset, offset + n)
        parts.append(
            Chunk(
                slot.request, slot.start, h[region], tuple(t[region] for t in streams), lp[region]
            )
        )
        slot.start = end
        slot.lookback = caches.build_prefix_lookback(
            slot.request.ids[:end], depth - 1, device="cuda"
        )
        offset += n
    return parts, first_window


def _empty(req: Request, row: int) -> Slot:
    return Slot(req, row, 0, torch.full((3,), -1, dtype=torch.long, device="cuda"))


def _restore(store, layers, snap, req: Request, row: int, *, hit: bool) -> Slot:
    # The final ID is a target, not an input available for the lookup.
    found = store.lookup(req.ids[:-1])
    if not hit:
        if found is not None:
            raise ValueError("expected a real cache miss")
        return _empty(req, row)
    if found is not snap or snap.prefix_ids != req.ids[: snap.prefix_len]:
        raise ValueError("lookup did not return the expected prefix")
    look = store.restore(found, layers, target_row=row)
    tail = ([-1] * 3 + list(snap.prefix_ids))[-3:][::-1]
    if look.tolist() != tail:
        raise ValueError("incorrect restored Engram history")
    return Slot(req, row, snap.prefix_len, look)


def replay(
    model: Any,
    cold: list[Chunk],
    prefix: int,
    *,
    scenario: str,
    ends: list[int] | None = None,
    control: str = "none",
) -> list[dict]:
    """Capture on row 0 and replay on fresh rows with independent block tables."""
    from tests.models.deepseek_v41.test_dsv41_prefix_cache import _cuda_engine

    if control == "drop_pair" and prefix % 2 == 0:
        raise ValueError("no pending pair on an even cut")
    if len({c.request.branch for c in cold}) != len(cold):
        raise ValueError("duplicate branch")
    req = cold[0].request
    layers = _cuda_engine(model, 4, 512, seed=222 + prefix).layers
    store = _engine_caches().PrefixCacheStore(model.config)
    source = _empty(req, 0)
    if store.lookup(req.ids[:-1]) is not None:
        raise ValueError("new cache was not empty")
    _step(model, layers, [source], [prefix])
    snap = store.capture(req.ids[:prefix], layers, req_row=source.row)
    if store.lookup(snap.prefix_ids) is not None:
        raise ValueError("a full match would leave no input to score")
    if scenario == "recapture":
        original = prefix_bytes(model.config, layers, source.row, prefix)
        source = _restore(store, layers, snap, req, 1, hit=True)
        check_restore(model.config, layers, snap, 0, [1], original)
        _step(model, layers, [source], [191])
        check_restore(model.config, layers, snap, 0, [1], original, after=True)
        snap = store.capture(req.ids[:191], layers, req_row=source.row)
    saved = prefix_bytes(model.config, layers, source.row, snap.prefix_len)
    slots = [
        _restore(
            store,
            layers,
            snap,
            ref.request,
            source.row + 1 + j,
            hit=(scenario != "mixed" or j == 0),
        )
        for j, ref in enumerate(cold)
    ]
    hit_rows = [s.row for s in slots if s.start]
    check_restore(model.config, layers, snap, source.row, hit_rows, saved)
    starts = [s.start for s in slots]
    if control == "drop_pair":
        # Only the toy model's ratio-2 source has an open pair.
        (i,) = [i for i, x in enumerate(snap.layers) if x.open_pair_positions]
        layer = layers[i]
        rb = int(layer.ring_blocks[slots[0].row])
        layer.ring[rb, (prefix - 1) % layer.ring.shape[1]].zero_()
    elif control == "drop_history":
        slots[0].lookback = torch.full_like(slots[0].lookback, -1)

    stops = [len(s.request.ids) - 1 for s in slots]
    schedule = [stops] if ends is None else [ends, [v - 1 for v in stops], stops]
    parts: list[list[Chunk]] = [[] for _ in slots]
    orders = []
    first_window = None
    for step, boundaries in enumerate(schedule):
        order = list(range(len(slots)))
        if step % 2:
            order.reverse()
        orders.append([slots[j].request.branch for j in order])
        outputs, window = _step(
            model,
            layers,
            [slots[j] for j in order],
            [boundaries[j] for j in order],
            erase_history=control == "drop_history" and step == 0,
        )
        if window is not None:
            first_window = window
        for j, out in zip(order, outputs, strict=True):
            parts[j].append(out)
    check_restore(model.config, layers, snap, source.row, hit_rows, saved, after=True)
    results = []
    for ref, chunks, start in zip(cold, parts, starts, strict=True):
        row = compare(ref, chunks, start)
        row.update(
            scenario=scenario,
            control=control,
            first_window=first_window,
            lookup="hit" if start else "miss",
            batch_order=orders,
        )
        verify_result(row)
        results.append(row)
    return results


@torch.no_grad()
def run(meta: Path, seed: int = 1125) -> dict:
    _engine_caches()
    requests, turn, ends = trajectories(meta, seed)
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        raise RuntimeError("row 18 requires SM90 CUDA execution")

    from rl_engine.kernels.ops.cuda.attention.flashmla import require_flashmla
    from rl_engine.kernels.ops.cuda.logprob_dsv4 import PROFILE
    from rl_engine.kernels.ops.cuda.matmul.deepgemm import require_deepgemm
    from rl_engine.models.deepseek_v41 import Dsv41Config, toy_config
    from rl_engine.models.deepseek_v41.engram import build_compressed_token_map
    from rl_engine.models.deepseek_v41.loader import load_model, random_checkpoint
    from rl_engine.models.deepseek_v41.revisions import get_revision
    from tests.models.deepseek_v41.test_dsv41_prefix_cache import _cuda_engine

    cuda = torch.device("cuda")
    dg = require_deepgemm(cuda)[1]
    mla = require_flashmla(cuda)[1]
    if not dg.pinned or not mla.pinned:
        raise RuntimeError("expected pinned CUDA backends")
    torch.manual_seed(seed)
    cfg = Dsv41Config.from_dict({**toy_config(), "moe_intermediate_size": 256})
    token_map, size = build_compressed_token_map(str(meta / "tokenizer.json"))
    if size != cfg.engram_compressed_vocab_size or cfg.engram_max_ngram_size != 4:
        raise ValueError("unexpected Engram configuration")
    model = load_model(
        random_checkpoint(cfg, seed=seed, device="cuda"),
        cfg,
        token_map=token_map,
        max_model_len=1024,
    )
    cold = []
    for j, req in enumerate(requests):
        layers = _cuda_engine(model, 1, 512, seed=110 + j).layers
        outputs, _ = _step(model, layers, [_empty(req, 0)], [len(req.ids) - 1])
        cold.extend(outputs)

    split = common(requests[0].ids, requests[1].ids)
    rows = []
    for prefix in CUTS:
        rows.extend(replay(model, cold[:1], prefix, scenario="boundary"))
    rows.extend(replay(model, cold[:1], turn, scenario="turn"))
    rows.extend(replay(model, cold, split, scenario="parallel", ends=ends))
    rows.extend(replay(model, cold, 127, scenario="mixed", ends=ends))
    rows.extend(replay(model, cold[:1], split, scenario="recapture"))
    rows.extend(replay(model, cold[:1], len(requests[0].ids) - 2, scenario="last_input"))
    for prefix, fault in ((127, "drop_pair"), (127, "drop_history"), (128, "drop_history")):
        rows.extend(replay(model, cold[:1], prefix, scenario="fault", control=fault))

    strict = [r["logp"] for r in rows if r["control"] == "none"]
    return {
        "revision": get_revision("1214").hf_revision,
        "fixture": {
            "random_weight_seed": seed,
            "layers": cfg.num_hidden_layers,
            "hidden_size": cfg.hidden_size,
            "streams": cfg.hc_mult,
            "vocab": cfg.vocab_size,
            "moe_intermediate_size": cfg.moe_intermediate_size,
            "adapter": None,
            "temperature": 1.0,
            "compressed_vocab": size,
        },
        "runtime": {
            "device_requested": "cuda",
            "device_actual": model.embed.device.type,
            "gpu": torch.cuda.get_device_name(),
            "sm": torch.cuda.get_device_capability(),
            "moe": type(model.layers[0].moe._routed).__name__,
            "logprob": PROFILE,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "tokenizers": tokenizers.__version__,
            "deepgemm": dg.version,
            "flashmla": mla.version,
        },
        "calls": ["a", "b"],
        "arrival": ["b", "a"],
        "inputs": {req.branch: req.ids for req in requests},
        "turn": turn,
        "split": split,
        "strict_predictions": sum(lp["n"] for lp in strict),
        "strict_mismatches": sum(lp["mismatch"] for lp in strict),
        "strict_mean_abs": sum(lp["mean_abs"] * lp["n"] for lp in strict)
        / sum(lp["n"] for lp in strict),
        "strict_max_abs": max(lp["max_abs"] for lp in strict),
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--meta", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1125)
    parser.add_argument("--device", choices=["cuda"], default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.meta, args.seed)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{len(report['rows'])} rows, {report['strict_predictions']} strict predictions")
    for row in report["rows"]:
        if row["control"] != "none":
            print(row["control"], row["first_stream"], row["logp"])


if __name__ == "__main__":
    main()
