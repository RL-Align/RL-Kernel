# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""QW4-45 PLE ablations on QW4-10 hash IDs and QW4-11 forward operators."""

import argparse
import json
from importlib.util import find_spec
from typing import NamedTuple

import torch
from torch import Tensor

from rl_engine.contracts.numerical import load_contract, resolve_tolerance

SEED = 92345
EOS = 248044


class Observation(NamedTuple):
    lookup: Tensor  # [token, head, head_dim]
    residual: Tensor  # [token, stream, channel]
    history: Tensor  # [request, age (oldest first), stream, channel]


def _difference(before: Tensor, after: Tensor) -> dict:
    if before.shape != after.shape or before.dtype != after.dtype or before.dtype != torch.bfloat16:
        raise ValueError("expected matching BF16 tensors")
    if not before.numel() or not (before.isfinite().all() and after.isfinite().all()):
        raise ValueError("empty or non-finite PLE observation")
    changed = before.view(torch.int16) != after.view(torch.int16)
    count = int(changed.sum())
    delta = before.float() - after.float()
    return {
        "elements": before.numel(),
        "mismatches": count,
        "first_index": changed.nonzero()[0].tolist() if count else None,
        "max_abs": float(delta.abs().max()),
        "relative_l2": float(delta.norm() / before.float().norm().clamp_min(1e-12)),
    }


def _compare(
    name: str, baseline: Observation, actual: Observation, *, drift: tuple[str, ...] = ()
) -> dict:
    """Treat both silent controls and unexpected drift as failures."""
    metrics = {}
    for role, left, right in zip(Observation._fields, baseline, actual, strict=True):
        diff = _difference(left, right)
        passed = diff["max_abs"] > 0 if role in drift else diff["mismatches"] == 0
        if not passed:
            raise AssertionError(f"{name}.{role}: expected drift in {drift}, observed {diff}")
        metrics[role] = diff
    return metrics


def _accuracy(candidate: Tensor, reference: Tensor) -> dict:
    """Keep the FP32 reference unrounded, including at the history boundary."""
    if candidate.shape != reference.shape or (candidate.dtype, reference.dtype) != (
        torch.bfloat16,
        torch.float32,
    ):
        raise ValueError("expected a BF16 candidate and matching FP32 reference")
    spec = resolve_tolerance(
        load_contract(), judgment="forward_accuracy", op_class="reduction", dtype="bfloat16"
    )
    error = (candidate.float().cpu() - reference).abs()
    bad = ~error.isfinite() | (error > spec.atol + spec.rtol * reference.abs())
    relative = error / reference.abs().clamp_min(1e-12)
    peak = relative.argmax()
    metrics = {
        "elements": candidate.numel(),
        "violations": int(bad.sum()),
        "max_abs": float(error.max()),
        "max_rel": float(relative.max()),
        "reference_at_max_rel": float(reference.flatten()[peak]),
        "abs_at_max_rel": float(error.flatten()[peak]),
        "atol": spec.atol,
        "rtol": spec.rtol,
    }
    if metrics["violations"]:
        raise AssertionError(f"outside FP32 tolerance at {bad.nonzero()[0].tolist()}: {metrics}")
    return metrics


def _check_collision(pair: Tensor, row: int) -> None:
    # The tokens are distinct, with identical empty histories. The other 15
    # heads must remain distinct, even though head zero addresses the same row.
    if (
        pair.shape != (2, 16)
        or pair[:, 0].tolist() != [row, row]
        or (pair[0, 1:] == pair[1, 1:]).any()
    ):
        raise AssertionError(f"expected only a head-zero collision at row {row}")


def _ids(device: torch.device) -> tuple[Tensor, int]:
    from rl_engine.models.qwen4.ple import PleHashLayout, ple_ngram_hash

    def packed(base, tokens):
        layout = PleHashLayout.from_config(
            vocab_size=248320,
            eos_token_id=EOS,
            ngram_vocab_size_base=base,
            ple_layer_index=0,
            device=device,
        )
        rows = ple_ngram_hash(
            torch.tensor(tokens, device=device),
            torch.tensor([0, len(tokens) // 2, len(tokens)], device=device),
            torch.full((2, 2), EOS, device=device),
            layout,
        )
        return rows, int(layout.primes.sum())

    # Exercise the published vocabulary without materializing the 20B table.
    released, _ = packed(10_000_000, [190, 1467])
    _check_collision(released, 6_416_192)
    ids, size = packed(101, [2, *range(31, 40), 9, *range(71, 80)])
    _check_collision(ids[[0, 10]], 61)
    return ids, size


def _padded_shards(table: Tensor):
    from rl_engine.kernels.ops.pytorch.engram.qwen4_ple import PLECheckpointTable

    rows, width = table.shape
    # Logical checkpoint stride uses global 512-row padding. Extra per-shard
    # padding must never take part in the quotient/remainder calculation.
    span = ((rows + 511) // 512) * 512 // 128
    data = table.new_full((128, span + 3, width), float("nan"))
    for i, part in enumerate(table.split(span)):
        data[i, : len(part)] = part
    return PLECheckpointTable(tuple(data.unbind()), span, rows)


def _chunked(evaluate, table, ids, hidden, chunks) -> Observation:
    """Advance independent requests in lockstep and restore the original packed order."""
    order = torch.arange(len(ids), device=ids.device).reshape(-1, sum(chunks))
    requests = order.size(0)
    state = None
    parts = []
    for indices in order.split(chunks, dim=1):
        rows = indices.flatten()
        part = evaluate(table, ids[rows], hidden[rows], (indices.size(1),) * requests, state)
        state = part.history
        parts.append(part)

    def join(tensors):
        grouped = [t.unflatten(0, (requests, -1)) for t in tensors]
        return torch.cat(grouped, dim=1).flatten(0, 1)

    return Observation(
        join([p.lookup for p in parts]), join([p.residual for p in parts]), parts[-1].history
    )


def _handoff(evaluate, baseline, table, ids, hidden) -> dict:
    """Hold projection rows fixed. Split each 10-token request into prefix and decode."""
    lengths = (9, 1, 9, 1)
    prefix = evaluate(table, ids, hidden, lengths)
    initial = torch.zeros_like(prefix.history)
    initial[[1, 3]] = prefix.history[[0, 2]]
    results = {}
    for case, drift in {
        "resume": (),
        "reset": ("residual", "history"),
        "stale": ("history",),
    }.items():
        state = initial.clone()
        if case == "reset":
            state[3].zero_()
        if case == "stale":
            # Dilation 3 reads slots 0, 3, 6 now. Slot 8 survives as slot 7.
            state[3, 8].zero_()
        replay = evaluate(table, ids, hidden, lengths, state)
        replay = replay._replace(history=replay.history[[1, 3]])
        metrics = _compare(case, baseline, replay, drift=drift)
        # The exact bytes matter even on deliberately corrupted continuations.
        shifted = torch.cat((state[[1, 3], 1:], baseline.history[:, -1:]), dim=1)
        if _difference(shifted, replay.history)["mismatches"]:
            raise AssertionError(f"{case}: history did not shift by exactly one slot")
        if case == "reset" and metrics["residual"]["first_index"][0] != 19:
            raise AssertionError("reset leaked into the prefix or the other request")
        results[case] = metrics
    return results


def _missing_operator(device: str) -> str | None:
    modules = ["rl_engine.kernels.ops.pytorch.engram.qwen4_ple", "rl_engine.models.qwen4.ple"]
    if device == "cuda":
        modules.append("rl_engine.kernels.ops.cuda.engram.qwen4_ple")
    for module in modules:
        try:
            if find_spec(module) is None:
                return module
        except ModuleNotFoundError as exc:
            # find_spec imports parents. Only a missing part of this path is optional.
            if exc.name and module.startswith(exc.name + "."):
                return exc.name
            raise
    return None


@torch.no_grad()
def run_ablation(device: str = "cpu", *, width: int = 2048) -> dict:
    """Run local layer-2 controls. Only the embedding vocabulary is scaled down."""
    if device not in ("cpu", "cuda"):
        raise ValueError("expected cpu or cuda")
    if device == "cuda" and (torch.version.hip or not torch.cuda.is_available()):
        raise RuntimeError("QW4-45 CUDA checks require NVIDIA CUDA")
    if type(width) is not int or width <= 0 or width % 16:
        raise ValueError("width must be a positive multiple of 16")
    if missing := _missing_operator(device):
        raise RuntimeError(
            f"QW4-45 needs QW4-10 and QW4-11. Missing {missing}. "
            "See reports/experiments/qwen4-ple.md"
        )

    from rl_engine.kernels.ops.pytorch.engram.qwen4_ple import PLEWeights, lookup_rows, ple_forward

    if device == "cuda":
        from rl_engine.kernels.ops.cuda.engram.qwen4_ple import ple_forward_cuda, ple_lookup_cuda

    target = torch.device(device)
    ids, rows = _ids(target)
    rng = torch.Generator().manual_seed(SEED)

    def rand(*shape, scale=0.1):
        return (torch.randn(shape, generator=rng) * scale).bfloat16()

    host = rand(rows, width // 16)
    dense = host.to(target)
    hidden = rand(20, 4, width).to(target)
    params = (
        rand(4 * width, width, scale=width**-0.5).to(target),
        rand(width, width, scale=width**-0.5).to(target),
        *(rand(4, width).to(target) for _ in range(3)),
        rand(4, width, 4).to(target),
    )

    def evaluate(table, indices, x, lengths, state=None):
        if x.is_cuda and isinstance(table, Tensor) and table.is_cuda:
            embed = ple_lookup_cuda(table, indices)
        else:
            embed = lookup_rows(table, indices, device=x.device)
        weights = PLEWeights(table, *params)
        saved = None if state is None else state.clone()
        if x.is_cuda:
            # Wide arithmetic was the default before QW4-11 removed the public switch.
            residual, history = ple_forward_cuda(x, indices, weights, lengths, state=state)
        else:
            residual, history = ple_forward(x, indices, weights, lengths, state=state)
        if saved is not None and _difference(saved, state)["mismatches"]:
            raise AssertionError("forward mutated the supplied convolution history")
        lookup = embed.unflatten(1, (16, width // 16))
        if isinstance(table, Tensor):
            expected = table[indices.to(table.device)].to(x.device)
            if _difference(expected, lookup)["mismatches"]:
                raise AssertionError("lookup disagrees with direct table indexing")
        return Observation(lookup, residual, history)

    lengths = (10, 10)
    baseline = evaluate(dense, ids, hidden, lengths)
    controls = {"repeat": _compare("repeat", baseline, evaluate(dense, ids, hidden, lengths))}
    # Change only the first request, keeping the second at the same batch offset.
    other_ids, other_x = ids.clone(), hidden.clone()
    other_ids[:10] = ids[:10].flip(0)
    other_x[:10].neg_()
    neighbor = evaluate(dense, other_ids, other_x, lengths)

    def second(obs):
        return Observation(obs.lookup[10:], obs.residual[10:], obs.history[1:])

    controls["isolation"] = _compare("isolation", second(baseline), second(neighbor))
    packed = evaluate(dense, ids, hidden, (10, 0, 10))
    if packed.history[1].view(torch.int16).any():
        raise AssertionError("empty request acquired history")
    controls["empty_packed"] = _compare(
        "empty_packed", baseline, packed._replace(history=packed.history[[0, 2]])
    )
    if device == "cuda":
        controls["host"] = _compare("host", baseline, evaluate(host, ids, hidden, lengths))
    controls["shards"] = _compare(
        "shards", baseline, evaluate(_padded_shards(host), ids, hidden, lengths)
    )

    # Keep both inputs and the other 15 head IDs fixed. De-alias just the
    # second request's first bigram by assigning it a private row in head 0.
    pair = ids[[0, 10]]
    x = hidden[[0, 10]]
    shared = evaluate(dense, pair, x, (1, 1))
    private = pair.clone()
    private[1, 0] = 62
    split = evaluate(dense, private, x, (1, 1))
    controls["dealias"] = _compare("dealias", shared, split, drift=Observation._fields)
    changed = shared.lookup.view(torch.int16) != split.lookup.view(torch.int16)
    if changed.any(-1).nonzero().tolist() != [[1, 0]]:
        raise AssertionError("de-aliasing changed the wrong token/head")
    for role in ("residual", "history"):
        if controls["dealias"][role]["first_index"][0] != 1:
            raise AssertionError(f"de-aliasing leaked into the first request's {role}")

    # Unit-scale E4M3FN storage only. Decode before the BF16 lookup boundary.
    stored = host.to(torch.float8_e4m3fn)
    restored = stored.bfloat16()
    rounded = evaluate(restored.to(target), ids, hidden, lengths)
    controls["fp8_roundtrip"] = _compare(
        "fp8_roundtrip", baseline, rounded, drift=Observation._fields
    )
    controls["fp8_restored_shards"] = _compare(
        "fp8_restored_shards", rounded, evaluate(_padded_shards(restored), ids, hidden, lengths)
    )
    controls.update(_handoff(evaluate, baseline, dense, ids, hidden))
    split_batch = _chunked(evaluate, dense, ids, hidden, (9, 1))

    # Same-source inputs promoted before the eager operator. Run on the host
    # to exclude TF32 without changing the caller's CUDA math settings.
    with torch.autocast("cpu", enabled=False), torch.backends.mkldnn.flags(enabled=False):
        fp32 = PLEWeights(host.float(), *(p.cpu().float() for p in params))
        ref_out, ref_history = ple_forward(hidden.cpu().float(), ids.cpu(), fp32, lengths)
    report = {
        "device": baseline.residual.device.type,
        "backend": ple_forward_cuda.__name__ if hidden.is_cuda else ple_forward.__name__,
        "torch": str(torch.__version__),
        "seed": SEED,
        "width": width,
        "layer_id": 2,
        "logical_rows": rows,
        "collision_rows": {"released": 6_416_192, "reduced": 61},
        "controls": controls,
        "fp32_reference": {
            "residual": _accuracy(baseline.residual, ref_out),
            "history": _accuracy(baseline.history, ref_history),
        },
    }
    if device == "cuda":
        report["cuda"] = torch.version.cuda
        report["gpu"] = torch.cuda.get_device_name(target)
        report["wide"] = True
        controls["split_batch"] = _compare("split_batch", baseline, split_batch)
        controls["chunks"] = _compare(
            "chunks", baseline, _chunked(evaluate, dense, ids, hidden, (3, 4, 3))
        )
        controls["singleton"] = _compare(
            "singleton",
            second(baseline),
            _chunked(evaluate, dense, ids[10:], hidden[10:], (9, 1)),
        )
    else:
        # Eager CPU linear dispatch can change rounding with batch size.
        # Keep this measurement separate from the fixed-shape state controls.
        diagnostic = {
            role: _difference(left, right)
            for role, left, right in zip(Observation._fields, baseline, split_batch, strict=True)
        }
        if diagnostic["lookup"]["mismatches"]:
            raise AssertionError("split batch changed lookup order or values")
        _accuracy(split_batch.residual, ref_out)
        _accuracy(split_batch.history, ref_history)
        report["cpu_split_batch_diagnostic"] = diagnostic
    report["passed"] = True
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    print(json.dumps(run_ablation(parser.parse_args().device), indent=2, allow_nan=False))
