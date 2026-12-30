# SPDX-License-Identifier: Apache-2.0
"""Offline TP2 readback of the unquantized vLLM 5a7d93702 CUDA layout."""

from __future__ import annotations

from collections.abc import Iterator

import torch
import torch.distributed as dist

from rl_engine.models.qwen4 import checkpoint as ck

# Per-rank output widths. Concatenating the two *packed* ranks would interleave
# unrelated projections. The QSA indexer, unlike Q/K/V, is fully replicated.
_GDN = (1024, 1024, 2048)
_QSA = (4096, 256, 256, 640)
_EXPERT_SHAPES = {"w13_weight": (256, 512, 2048), "w2_weight": (256, 2048, 256)}


def _replica(name, left, right):
    if not torch.equal(
        left.contiguous().unsqueeze(-1).view(torch.uint8),
        right.contiguous().unsqueeze(-1).view(torch.uint8),
    ):
        raise ValueError(f"{name}: divergent TP replicas")
    return left


def _experts(name, left, right) -> Iterator[ck.Weight]:
    parent, _, proj = name.rpartition(".mlp.experts.routed_experts.")
    if proj not in _EXPERT_SHAPES or left.shape != _EXPERT_SHAPES[proj]:
        raise ValueError(f"{name}: unexpected TP2 FlashInfer CUTLASS expert shape")
    if left.dtype != torch.bfloat16:
        raise ValueError(f"{name}: expected BF16 routed experts")
    for i, (a, b) in enumerate(zip(left, right, strict=True)):
        prefix = f"{parent}.mlp.experts.{i}."
        if proj == "w2_weight":
            yield prefix + "down_proj.weight", torch.cat((a, b), dim=1)
        else:
            # oracle/unquantized.py swaps w13 to [up, gate] after loading.
            up0, gate0 = a.chunk(2)
            up1, gate1 = b.chunk(2)
            yield prefix + "gate_proj.weight", torch.cat((gate0, gate1))
            yield prefix + "up_proj.weight", torch.cat((up0, up1))


def _restore(name: str, left: torch.Tensor, right: torch.Tensor) -> Iterator[ck.Weight]:
    """Recover logical weights from rank-ordered CPU views after finish_reload."""
    if left.shape != right.shape or left.dtype != right.dtype:
        raise ValueError(f"{name}: different TP shapes or dtypes")
    if ".mlp.experts.routed_experts." in name:
        yield from _experts(name, left, right)
    elif name.endswith((".linear_attn.in_proj_qkvz.weight", ".linear_attn.conv1d.weight")):
        is_conv = name.endswith(".conv1d.weight")
        widths = _GDN if is_conv else (*_GDN, 2048)
        parts = [
            torch.cat(pair) for pair in zip(left.split(widths), right.split(widths), strict=True)
        ]
        if is_conv:
            yield name, torch.cat(parts)
        else:
            parent = name.removesuffix("in_proj_qkvz.weight")
            yield parent + "in_proj_qkv.weight", torch.cat(parts[:3])
            yield parent + "in_proj_z.weight", parts[3]
    elif name.endswith(".self_attn.qkv_proj.weight"):
        parent = name.removesuffix("qkv_proj.weight")
        projections = ("q_proj", "k_proj", "v_proj")
        a, b = left.split(_QSA), right.split(_QSA)
        for i, part in enumerate(projections):
            yield parent + part + ".weight", torch.cat((a[i], b[i]))
        key = parent + "indexer.index_qk_proj.weight"
        yield key, _replica(key, a[3], b[3])
    elif name.endswith(
        (".linear_attn.in_proj_ba.weight", ".mlp.shared_expert.gate_up_proj.weight")
    ):
        parent, projection, _ = name.rsplit(".", 2)
        offset = 0
        for target, rows in ck._PACKED[projection]:
            end = offset + rows // 2
            yield f"{parent}.{target}.weight", torch.cat((left[offset:end], right[offset:end]))
            offset = end
        if left.shape[0] != offset:
            raise ValueError(f"{name}: unexpected TP2 projection size")
    elif (
        name.endswith((".linear_attn.A_log", ".linear_attn.dt_bias", ".embed_tokens.weight"))
        or name == "lm_head.weight"
    ):
        yield name, torch.cat((left, right))
    elif name.endswith(
        (
            ".linear_attn.out_proj.weight",
            ".self_attn.o_proj.weight",
            ".mlp.shared_expert.down_proj.weight",
        )
    ):
        yield name, torch.cat((left, right), dim=1)
    elif name.endswith("_hyper_connection.input_mix_weight_down_block_inject.weight"):
        # Twelve uninitialized alignment rows are outside the checkpoint.
        for (key, a), (_, b) in zip(
            ck._packed_views(name, left), ck._packed_views(name, right), strict=True
        ):
            yield key, _replica(key, a, b)
    else:
        # Includes replicated PLE KV, which WeightCapture splits after comparison.
        yield name, _replica(name, left, right)


def _table_records(embedding, weight, rank):
    """ETP2 splits the 128 complete HF shards evenly. Do not gather 41 GB."""
    count = len(ck._TABLES) // 2
    rows = count * ck._ROWS
    indices = embedding.shard_indices
    start, end = indices.org_vocab_start_index, indices.org_vocab_end_index
    if (start, end) != (rank * rows, (rank + 1) * rows):
        raise ValueError("expected ETP2 vocabulary ranges in TP rank order")
    if weight.shape != (rows, ck._WIDTH) or weight.dtype != torch.bfloat16 or weight.is_meta:
        raise ValueError("expected resident BF16 ETP2 table, disk-backed PLE is unsupported")
    return {
        ck._TABLES[rank * count + i]: ck._tensor_record(shard)
        for i, shard in enumerate(weight.split(ck._ROWS))
    }


def _inventory(model, rank):
    weights = {}
    tables = {}
    for raw, weight in model.named_parameters():
        name = ck._rollout_name(raw)
        if name.startswith(("model.visual.", "mtp.")):
            continue
        if name == ck._TABLE + "weight":
            if tables:
                raise ValueError("duplicate PLE table")
            module = model.get_submodule(raw.removesuffix(".weight"))
            tables = _table_records(module, weight, rank)
            continue
        if ".mlp.experts.routed_experts." in name:
            layer = model.get_submodule(raw.rsplit(".", 1)[0])
            backend = getattr(layer.quant_method, "unquantized_backend", None)
            if (
                getattr(backend, "name", None) != "FLASHINFER_CUTLASS"
                or not layer.moe_config.is_act_and_mul
            ):
                raise ValueError(f"{name}: expected gated unquantized FlashInfer CUTLASS")
        if (
            name in weights
            or weight.is_meta
            or not weight.ndim
            or not weight.numel()
            or weight.layout != torch.strided
        ):
            raise ValueError(f"{name}: duplicate or invalid parameter")
        weights[name] = weight
    for raw, buffer in model.named_buffers():
        name = ck._rollout_name(raw)
        if name in ck._BUFFERS:
            if (
                name in weights
                or buffer.is_meta
                or buffer.dtype != torch.int64
                or not buffer.ndim
                or not buffer.numel()
                or buffer.layout != torch.strided
            ):
                raise ValueError(f"{name}: invalid PLE buffer")
            weights[name] = buffer
    if not tables or not ck._BUFFERS.issubset(weights):
        raise ValueError("missing PLE table or persistent buffers")
    return weights, tables


def _exchange(group, value):
    results = [None, None]
    dist.all_gather_object(results, value, group=group)
    errors = [(rank, item) for rank, item in enumerate(results) if isinstance(item, str)]
    if errors:
        rank, error = errors[0]
        raise ValueError(f"TP rank {rank}: {error}")
    return results


@torch.no_grad()
def capture_rollout_tp2(
    model: torch.nn.Module,
    *,
    revision: str,
    moe_backend: str,
    cpu_group,
    fp32_a_log: bool = False,
) -> dict | None:
    """All TP ranks enter once after loading. Rank 0 returns the complete capture.

    Requires TP=ETP=2, DP=PP=EP=1, BF16, gated unquantized FlashInfer CUTLASS,
    no LoRA, shared-expert fusion, EPLB or quantization. Supply the actual Gloo
    TP group in the same order as the vLLM workers. Both ranks must opt in to
    FP32 storage for post-load GDN A_log vectors. This is a blocking audit.
    """
    if dist.get_world_size(cpu_group) != 2 or dist.get_backend(cpu_group) != "gloo":
        raise ValueError("expected a two-rank TP Gloo group")
    rank = dist.get_rank(cpu_group)
    # Report any local failure before the next collective so peers stay in sync.
    try:
        if moe_backend != "flashinfer_cutlass":
            raise ValueError("expected flashinfer_cutlass after finish_reload")
        capture = ck.WeightCapture("rollout", revision=revision, fp32_a_log=fp32_a_log)
        weights, tables = _inventory(model, rank)
        layout = {k: (v.shape, v.dtype) for k, v in weights.items()}
        local = ((revision, fp32_a_log, layout), tables)
    except Exception as exc:
        local = f"{type(exc).__name__}: {exc}"
    first, second = _exchange(cpu_group, local)
    if first[0] != second[0]:
        raise ValueError("inconsistent TP revisions, A_log profiles, names, shapes or dtypes")
    for _, records in (first, second):
        capture.tensors.update(records)
    src = dist.get_global_rank(cpu_group, 1)
    for name in sorted(weights):
        # Only the second rank sends, one parameter at a time. Use raw bytes
        # because Gloo dtype support varies. Synchronize failures before moving on.
        param = weights[name]
        error = None
        try:
            if rank:
                peer = param.detach().cpu().contiguous()
            else:
                peer = torch.empty(param.shape, dtype=param.dtype, device="cpu")
            raw = peer.unsqueeze(-1).view(torch.uint8)
        except Exception as exc:
            error = f"{name}: {type(exc).__name__}: {exc}"
        _exchange(cpu_group, error)
        dist.broadcast(raw, src=src, group=cpu_group)
        error = None
        if rank == 0:
            try:
                for key, part in _restore(name, param.detach().cpu(), peer):
                    capture.record(key, part)
                del part
            except Exception as exc:
                error = f"{name}: {type(exc).__name__}: {exc}"
        _exchange(cpu_group, error)
        del raw, peer
    return capture.to_dict() if rank == 0 else None
