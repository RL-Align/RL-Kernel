# SPDX-License-Identifier: Apache-2.0
"""Run the pinned vLLM DSV4.1 ROCm indexer on the actor's MXFP4 arithmetic and stable Top-K.

On gfx942 the pinned vLLM indexer keeps an FP8 key cache and AITER logits, while the
actor scores MXFP4 keys. Inside ``stable_indexer_selection`` the indexer instead:

* writes keys with the actor's RMSNorm, RoPE and ``v41_index_mxfp4.encode``; each
  68-byte row sits at the start of the existing per-token cache slot;
* builds queries the same way and scales the head weights as the actor does;
* scores with ``index_logits`` over the paged rows and selects with ``stable_topk``.

gfx942 monokernel hooks, DCP/PCP, speculative decode rows and vLLM's MXFP4 cache
are rejected.
"""

import inspect
import os
from contextlib import contextmanager
from pathlib import Path

import torch

from rl_engine.backends.rocm.attention import v41_index_mxfp4 as index_mxfp4
from rl_engine.backends.rocm.attention.v41_topk import (
    candidate_block_ids,
    candidate_mask,
    stable_topk,
)

RECORD_ENV = "RLK_DSV41_INDEXER_RECORD"

_FORWARD_HIP_ARGS = ("self", "hidden_states", "q_quant", "k", "weights")


def _local_rows(logits, starts, ends):
    """Each row's [start, end) moved to column 0, -inf elsewhere."""
    width = logits.shape[1]
    cols = torch.arange(width, device=logits.device)
    source = (starts[:, None] + cols).clamp_max(width - 1)
    rows = logits.float().gather(1, source)
    return rows.masked_fill(cols >= (ends - starts)[:, None], -torch.inf)


def _write(select, scores, k, out):
    out.fill_(-1)
    if scores.shape[1]:
        picked = select(scores, min(k, scores.shape[1]))
        out[:, : picked.shape[1]] = picked


def _slots(cache):
    """The paged index cache [blocks, block_size, slot_bytes] viewed as bytes."""
    if cache.dtype != torch.uint8:
        cache = cache.view(torch.uint8)
    if cache.ndim != 3 or cache.shape[2] < index_mxfp4.ROW_BYTES or cache.stride(2) != 1:
        raise RuntimeError(f"index cache slots cannot hold MXFP4 rows: {tuple(cache.shape)}")
    return cache


def store_keys(cache, slots, packed):
    cache = _slots(cache)
    block = cache.shape[1]
    cache[slots // block, slots % block, : index_mxfp4.ROW_BYTES] = packed


def gather_keys(cache, block_table, owner, offset):
    """Packed row of logical key ``offset[i]`` of block-table row ``owner[i]``."""
    cache = _slots(cache)
    block = cache.shape[1]
    ids = block_table[owner, offset // block].long()
    return cache[ids, offset % block, : index_mxfp4.ROW_BYTES]


def select_rows(op, q, weights, keys, starts, ends, rows):
    """Score rows against their [start, end) keys, then candidates and Top-K as the actor."""
    starts, ends = starts.long(), ends.long()
    scores = _local_rows(index_mxfp4.index_logits(q, keys, weights), starts, ends)
    if op.candidate_blocks is not None:
        picked = op.candidate_blocks[rows]
        block = op.candidate_block_size
        if op.candidate_write:

            def select(s, k):
                return candidate_block_ids(s, (ends - starts)[:, None], k, block)

            _write(select, scores, picked.shape[1], picked)
        else:
            scores = scores.masked_fill(~candidate_mask(picked, scores.shape[1], block), -torch.inf)
    _write(stable_topk, scores, op.topk_tokens, op.topk_indices_buffer[rows, : op.topk_tokens])


class Recorder:
    """Numbered per-call indexer IO files for actor replay; a no-op without a directory."""

    def __init__(self, directory):
        self.directory = Path(directory) if directory else None
        self.count = 0
        if self.directory:
            self.directory.mkdir(parents=True, exist_ok=True)

    def __call__(self, kind, **fields):
        if self.directory is None:
            return
        fields = {
            k: v.detach().cpu().clone() if isinstance(v, torch.Tensor) else v
            for k, v in fields.items()
        }
        torch.save({"kind": kind, **fields}, self.directory / f"{self.count:07d}-{kind}.pt")
        self.count += 1


def _mxfp4_methods(config, record=None):
    """Indexer methods on the actor arithmetic; ``config`` is the served DeepSeekV41Config."""
    from vllm.forward_context import get_forward_context
    from vllm.model_executor.layers.sparse_attn_indexer import SparseAttnIndexer
    from vllm.models.deepseek_v41.attention import DeepseekV4Indexer

    from rl_engine.models.deepseek_v41.attention import frequencies, index_keys, index_queries

    record = record or Recorder(None)

    def produce_k(self, latent, positions, rotary_emb):
        meta = get_forward_context().attn_metadata
        if not isinstance(meta, dict) or latent is None:
            return
        slots = meta[self.k_cache.prefix].slot_mapping
        n = slots.numel()
        ratio = self.compress_ratio
        pos = positions[:n]
        keep = ((slots >= 0) & ((pos + 1) % ratio == 0)).nonzero().squeeze(1)
        k_pre, _ = self.wk(latent)
        if not keep.numel():
            return
        starts = pos[keep] // ratio * ratio
        rows = k_pre[:n][keep]
        record("keys", cache=self.k_cache.prefix, starts=starts, k_pre=rows, ratio=ratio)
        packed = index_keys(config, ratio, rows[None], self.k_norm.weight, starts)[0]
        store_keys(self.k_cache.kv_cache, slots[keep], packed)

    def forward_q(self, qr, qr_scale, indexer_weights, positions, rotary_emb):
        if type(self) is not DeepseekV4Indexer or type(self.indexer_op) is not SparseAttnIndexer:
            raise RuntimeError(
                f"unvalidated DSV4.1 indexer {type(self).__name__}/"
                f"{type(self.indexer_op).__name__}"
            )
        q_pre = self._wq_b_proj(qr, qr_scale)
        pos = positions[: q_pre.shape[0]]
        if isinstance(get_forward_context().attn_metadata, dict):
            record(
                "queries",
                indexer=self.prefix,
                cache=self.k_cache.prefix,
                positions=pos,
                q_pre=q_pre,
                weights_pre=indexer_weights,
                ratio=self.compress_ratio,
            )
        self.indexer_op.rlk_prefix = self.prefix
        freqs = frequencies(config, self.compress_ratio, pos, 1)
        packed, weights = index_queries(config, q_pre[None], indexer_weights[None], freqs)
        return packed[0], None, weights[0]

    def forward_hip(self, hidden_states, q, k, weights):
        meta = get_forward_context().attn_metadata
        buffer = self.topk_indices_buffer
        if not isinstance(meta, dict):
            return buffer
        if not isinstance(q, torch.Tensor) or q.dtype != torch.uint8:
            raise RuntimeError("expected packed MXFP4 index queries")
        if k is not None or not self.skip_k_cache_insert:
            raise RuntimeError("index keys are written by the indexer, not the scoring op")
        if self.use_pcp or self.dcp_world_size != 1:
            raise RuntimeError("context-parallel indexing is not validated for DSV4.1 parity")
        m = meta[self.k_cache.prefix]
        cache = self.k_cache.kv_cache
        dev = q.device
        buffer[: hidden_states.shape[0]] = -1
        if m.num_decodes:
            d = m.decode
            n = m.num_decode_tokens
            lens = d.seq_lens.reshape(-1).long()
            if d.requires_padding or lens.numel() != n:
                raise RuntimeError("multi-token decode rows are not validated for DSV4.1 parity")
            cu = torch.nn.functional.pad(lens.cumsum(0), (1, 0))
            total = int(cu[-1])
            owner = torch.repeat_interleave(torch.arange(n, device=dev), lens, output_size=total)
            offset = torch.arange(total, device=dev) - cu[owner]
            keys = gather_keys(cache, d.block_table, owner, offset)
            select_rows(self, q[:n], weights[:n], keys, cu[:-1], cu[1:], slice(0, n))
        if m.num_prefills:
            for c in m.prefill.chunks:
                if c.pcp_deinterleave_idx is not None:
                    raise RuntimeError("PCP prefill chunks are not validated for DSV4.1 parity")
                owner = c.token_to_seq[: c.total_seq_lens].long()
                offset = torch.arange(c.total_seq_lens, device=dev) - c.cu_seq_lens.long()[owner]
                keys = gather_keys(cache, c.block_table, owner, offset)
                rows = slice(c.token_start, c.token_end)
                select_rows(
                    self, q[rows], weights[rows], keys, c.cu_seqlen_ks, c.cu_seqlen_ke, rows
                )
        t = hidden_states.shape[0]
        record(
            "selection",
            indexer=getattr(self, "rlk_prefix", None),
            topk=buffer[:t, : self.topk_tokens],
            candidates=None if self.candidate_blocks is None else self.candidate_blocks[:t],
            candidate_write=self.candidate_write,
        )
        return buffer

    return produce_k, forward_q, forward_hip


@contextmanager
def stable_indexer_selection(vllm_config):
    """Install the MXFP4 indexer and stable selections for the lifetime of a rollout engine."""
    from vllm.model_executor.layers.sparse_attn_indexer import SparseAttnIndexer
    from vllm.models.deepseek_v41.attention import DeepseekV4Indexer

    from rl_engine.models.deepseek_v41.config import DeepSeekV41Config

    if vllm_config.kernel_config.monokernel:
        raise RuntimeError("gfx942 monokernel top-k hooks are not validated for DSV4.1 parity")
    if vllm_config.parallel_config.decode_context_parallel_size != 1:
        raise RuntimeError("DCP indexer merge is not validated for DSV4.1 parity")
    if vllm_config.attention_config.resolve_indexer_kv_dtype("fp8") != "fp8":
        raise RuntimeError("only vLLM's FP8-sized index cache slots carry the RLK MXFP4 rows")
    params = tuple(inspect.signature(SparseAttnIndexer.forward_hip).parameters)
    if params != _FORWARD_HIP_ARGS:
        raise RuntimeError(f"unsupported SparseAttnIndexer.forward_hip ABI: {params}")
    config = DeepSeekV41Config.from_json(Path(vllm_config.model_config.model) / "config.json")
    produce_k, forward_q, forward_hip = _mxfp4_methods(config, Recorder(os.environ.get(RECORD_ENV)))

    patches = [
        (DeepseekV4Indexer, "_produce_k", produce_k),
        (DeepseekV4Indexer, "forward_q", forward_q),
        (SparseAttnIndexer, "forward_hip", forward_hip),
    ]
    originals = [(owner, name, vars(owner)[name]) for owner, name, _ in patches]
    for owner, name, value in patches:
        setattr(owner, name, value)
    try:
        yield
    finally:
        for owner, name, value in originals:
            setattr(owner, name, value)
