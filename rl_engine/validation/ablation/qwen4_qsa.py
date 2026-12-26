# SPDX-License-Identifier: Apache-2.0
"""QW4-42: isolate QSA block selection with fixed attention Q/K/V."""

import argparse
import json

import torch
from torch import Tensor
from torch.nn.functional import scaled_dot_product_attention

from rl_engine.kernels.ops.pytorch.topk import ordered_bits, stable_topk_per_row
from rl_engine.models.qwen4.spec import OFFICIAL_FINGERPRINT as SPEC
from rl_engine.models.qwen4.spec import TEXT_SEMANTICS

RATIO = SPEC["indexer_compress_ratio"]
BUDGET = TEXT_SEMANTICS["indexer_budget_blocks"]


def index_scores(query: Tensor, keys: Tensor) -> Tensor:
    """Score already-compressed MQA keys. Change only the stored key dtype."""
    dots = query.float() @ keys.float().T
    return dots.relu().sum(dim=1)


def select(scores: Tensor, positions: Tensor, budget: int, *, smaller_id=False) -> Tensor:
    """Request-local blocks, in score order. Exclude incomplete and future blocks."""
    ends = ((positions + 1) // RATIO).int()
    if budget <= 0 or (ends > scores.shape[1]).any():
        raise ValueError("expected a positive budget and scores for all complete blocks")
    if smaller_id:
        # Stable argsort keeps smaller IDs first on ties, so skip the larger-ID CUDA cross-check.
        columns = torch.arange(scores.shape[1], device=scores.device)
        keys = ordered_bits(scores).masked_fill(columns >= ends[:, None], -1)
        ids = keys.argsort(dim=1, descending=True, stable=True)[:, :budget]
        ids = ids.int().masked_fill(columns[:budget] >= ends[:, None], -1)
        return torch.nn.functional.pad(ids, (0, budget - ids.shape[1]), value=-1)

    starts = torch.zeros_like(ends)
    golden = stable_topk_per_row(scores, starts, ends, budget)
    if scores.is_cuda:
        from rl_engine.kernels.ops.cuda.topk.stable_topk import stable_topk_per_row_cuda

        actual = stable_topk_per_row_cuda(scores, starts, ends, budget)
        torch.testing.assert_close(actual, golden, atol=0, rtol=0)
        return actual
    return golden


def selected_tokens(ids: Tensor, positions: Tensor) -> Tensor:
    """Keep the current partial block even when reducing the complete-block budget."""
    offsets = torch.arange(RATIO, device=ids.device, dtype=ids.dtype)
    complete = (ids[..., None] * RATIO + offsets).flatten(1).clamp_min(-1)
    end = positions[:, None] + 1
    tail = end // RATIO * RATIO + offsets[:-1]
    tokens = torch.nn.functional.pad(complete, (0, RATIO - 1), value=-1)
    # Insert the tail immediately after the last real block, before top-k padding.
    column = (ids >= 0).sum(1, keepdim=True) * RATIO + offsets[:-1]
    return tokens.scatter(1, column, tail.masked_fill(tail >= end, -1).to(ids.dtype))


def _attention(q, k, v, tokens):
    # Group query heads by KV head. Padding has zero softmax mass.
    indices = tokens.clamp_min(0).long()
    grouped = q.float().unflatten(1, (k.shape[1], -1))
    out = scaled_dot_product_attention(
        grouped,
        k[indices].transpose(1, 2).float(),
        v[indices].transpose(1, 2).float(),
        attn_mask=(tokens >= 0)[:, None, None, :],
    )
    return out.flatten(1, 2)


def selection_drift(expected: Tensor, actual: Tensor) -> dict:
    """Distinguish a permutation from the first change in block membership."""
    rank_row = None
    for row, (left, right) in enumerate(zip(expected.tolist(), actual.tolist(), strict=True)):
        a = [i for i in left if i >= 0]
        b = [i for i in right if i >= 0]
        if a != b and rank_row is None:
            rank_row = row
        removed, added = sorted(set(a) - set(b)), sorted(set(b) - set(a))
        if removed or added:
            return {
                "first_order_row": rank_row,
                "first_set_row": row,
                "removed": removed,
                "added": added,
            }
    return {"first_order_row": rank_row, "first_set_row": None}


@torch.no_grad()
def run(device: str) -> dict:
    """Probe an exact tie, a BF16 gap lost in E4M3, and a random long-context row."""
    rng = torch.Generator().manual_seed(42)

    def sample(*shape):
        return torch.randn(*shape, generator=rng).bfloat16().to(device)

    blocks = BUDGET + 32
    positions = torch.tensor(
        [BUDGET * RATIO - 2, (BUDGET + 1) * RATIO, (BUDGET + 1) * RATIO + 2, blocks * RATIO + 2],
        device=device,
        dtype=torch.int32,
    )
    rows = len(positions)
    iq = sample(rows, SPEC["indexer_n_heads"], SPEC["indexer_head_dim"])
    ik = sample(blocks, SPEC["indexer_head_dim"])
    iq[1:3].zero_()
    iq[1, 0, 0] = iq[2, 0, 1] = 1
    ik[: BUDGET - 1, :2] = 2
    ik[BUDGET - 1 : BUDGET + 1, 0] = 0
    ik[BUDGET - 1, 1], ik[BUDGET, 1] = 1 + 2**-7, 1
    scores = index_scores(iq, ik)
    e4m3_scores = index_scores(iq, ik.to(torch.float8_e4m3fn))
    baseline = select(scores, positions, BUDGET)
    recorded = baseline.to("cpu", copy=True)
    q = sample(rows, SPEC["num_attention_heads"], SPEC["head_dim"])
    shape = (blocks * RATIO + RATIO - 1, SPEC["num_key_value_heads"], SPEC["head_dim"])
    k, v = sample(*shape), sample(*shape)

    def attend(ids):
        return _attention(q, k, v, selected_tokens(ids, positions))

    reference = attend(baseline)
    variants = {
        "e4m3_unit_scale_indexer_k": select(e4m3_scores, positions, BUDGET),
        "smaller_id": select(scores, positions, BUDGET, smaller_id=True),
        "budget_minus_one": select(scores, positions, BUDGET - 1),
    }
    report = {}
    for name, ids in variants.items():
        delta = (attend(ids) - reference).abs()
        if not torch.isfinite(delta).all():
            raise ValueError(f"non-finite output in {name}")
        report[name] = {**selection_drift(baseline, ids), "attention_max_abs": delta.max().item()}

    # These two planted cutoffs distinguish a key rounding change from a tie-policy change.
    e4m3_drift = report["e4m3_unit_scale_indexer_k"]
    if e4m3_drift["first_set_row"] != 2 or report["smaller_id"]["first_set_row"] != 1:
        raise AssertionError("QSA drift did not start at the planted cutoff")
    # Replay in reverse query order, keeping the recorded order within each row.
    replay_tokens = selected_tokens(recorded.flip(0).to(device), positions.flip(0))
    replay = _attention(q.flip(0), k, v, replay_tokens).flip(0)
    if not e4m3_drift["attention_max_abs"]:
        raise AssertionError("Unit-scale E4M3 recomputation did not perturb attention")
    replay_mismatches = int((reference.view(torch.int32) != replay.view(torch.int32)).sum())
    if replay_mismatches:
        raise AssertionError("ordered replay changed the fixed-QKV attention output")
    return {
        "device": device,
        "budget": BUDGET,
        "positions": positions.tolist(),
        "replay_mismatches": replay_mismatches,
        "recomputed": report,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    print(json.dumps(run(parser.parse_args().device), indent=2))
