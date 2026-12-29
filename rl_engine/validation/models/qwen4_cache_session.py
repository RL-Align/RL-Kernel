# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""SP1 QW4-30 operator session. Synthetic projections, real operator interfaces.

The CPU path exercises schedule and address handling. CUDA requires QW4-24
and the QSA extension. A missing provider is an error, never a CPU fallback.
"""

from dataclasses import replace
from functools import partial

import torch

from rl_engine.contracts.operators.qsa_block_select import qwen4_qsa_block_select_contract
from rl_engine.distributed.algorithms.ulysses_sp import UlyssesSPTopology
from rl_engine.kernels.ops.pytorch.engram.qwen4_ple import PLEWeights, ple_forward
from rl_engine.kernels.ops.pytorch.indexer import qsa_indexer as index
from rl_engine.models.qwen4.ple import PleHashLayout, ple_ngram_hash
from rl_engine.models.qwen4.spec import OFFICIAL_FINGERPRINT as SPEC
from rl_engine.models.qwen4.ulysses_sp import Qwen4GDNSPLayout, Qwen4QSASPLayout
from rl_engine.ops.attention.qsa_block_select import expand_qsa_selected_tokens, qsa_select_blocks
from rl_engine.reference.linear_attn import CausalConv1dUpdateOp, gated_delta_rule_sequence
from rl_engine.reference.quant import nvfp4_kv_dequantize, nvfp4_kv_quantize
from rl_engine.validation.ablation.qwen4_kv import packed_rows, read_paged_rows, selected_gqa
from rl_engine.validation.models.qwen4_ws1_prefill_decode import HybridCache, StepOutput

QSA = qwen4_qsa_block_select_contract(SPEC)
PAGE = 16


def operator_factory(device, observe=None):
    """Share immutable BF16 weights across replays. Use a reduced PLE vocabulary."""
    device = torch.device(device)
    if device.type not in ("cpu", "cuda") or (device.type == "cuda" and torch.version.hip):
        raise ValueError("expected CPU or NVIDIA CUDA")
    layout = PleHashLayout.from_config(
        vocab_size=SPEC["vocab_size"],
        eos_token_id=SPEC["eos_token_id"],
        ngram_vocab_size_base=101,
        ple_layer_index=0,
        device=device,
    )
    rng = torch.Generator().manual_seed(92330)

    def rand(*shape):
        return (torch.randn(shape, generator=rng) * 0.1).to(device=device, dtype=torch.bfloat16)

    h, d = (2048, 128) if device.type == "cuda" else (4, 4)
    weights = PLEWeights(
        rand(int(layout.primes.sum()), d),
        rand(4 * h, 16 * d),
        rand(h, 16 * d),
        rand(4, h),
        rand(4, h),
        rand(4, h),
        rand(4, h, 4),
    )
    return partial(OperatorSession, layout=layout, weights=weights, observe=observe)


class OperatorSession:
    def __init__(self, batch, length, device, *, layout, weights, observe):
        self.cuda = device.type == "cuda"
        self.layout, self.weights, self.observe = layout, weights, observe
        self.single = batch == 1
        topology = UlyssesSPTopology(1, 0, (length,))
        self.contract = Qwen4GDNSPLayout(topology).local_contract()
        self.qsa = Qwen4QSASPLayout(topology)
        self.qsa.require_supported()
        self.lengths = [0] * batch

        def zeros(*shape, dtype=torch.float32):
            return torch.zeros(*shape, device=device, dtype=dtype)

        self.state = zeros(batch, 32, 128, 128)
        self.conv = zeros(batch, 8192, 3)
        self.filter = torch.full((8192, 4), 0.125, device=device)
        self.bias = zeros(32)
        self.tokens = torch.full((batch, 2), SPEC["eos_token_id"], device=device)
        self.history = zeros(batch, 9, 4, weights.value.size(0), dtype=torch.bfloat16)
        pages = (length + PAGE - 1) // PAGE
        self.table = (
            torch.arange(batch * pages, device=device, dtype=torch.int32)
            .flip(0)
            .view(pages, batch)
            .T.contiguous()
        )
        self.pool = zeros(2, batch * pages, PAGE, 2, 144, dtype=torch.uint8)
        self.keys = zeros(batch * pages, PAGE // 4, 1, 128, dtype=torch.bfloat16)
        self.tail = index.QsaCompressState(
            zeros(batch, 3, 1, 128, dtype=torch.bfloat16),
            zeros(batch, dtype=torch.int32),
            zeros(batch, dtype=torch.long),
        )
        self.channels = torch.arange(1, 8193, device=device)
        if self.cuda:
            from rl_engine.backends.cuda.quant.nvfp4_kv_quant import (
                nvfp4_kv_dequantize_cuda,
                nvfp4_kv_quantize_cuda,
            )
            from rl_engine.kernels.ops.cuda.engram.qwen4_ple import ple_forward_cuda
            from rl_engine.kernels.ops.cuda.indexer import qsa_indexer as gpu

            self.ple = ple_forward_cuda
            self.quant, self.dequant = nvfp4_kv_quantize_cuda, nvfp4_kv_dequantize_cuda
            self.compress = gpu.qsa_compress_keys_mean4_step_cuda
            self.packed, self.paged = (
                gpu.qsa_indexer_score_packed_cuda,
                gpu.qsa_indexer_score_paged_cuda,
            )
        else:
            self.ple = ple_forward
            self.quant, self.dequant = nvfp4_kv_quantize, nvfp4_kv_dequantize
            self.compress = index.qsa_compress_keys_mean4_step
            self.packed, self.paged = index.qsa_indexer_score_packed, index.qsa_indexer_score_paged

    def _logical_kv(self, row):
        pos = torch.arange(self.lengths[row], device=self.pool.device)
        slots = self.table[row, pos // PAGE] * PAGE + pos % PAGE
        return torch.stack([read_paged_rows(pool, slots, page_size=PAGE) for pool in self.pool], 1)

    def _completed_keys(self, row):
        return self.keys[self.table[row]].flatten(0, 1)[: self.lengths[row] // 4]

    def read_cache(self, row):
        n = self.lengths[row]
        data = self._logical_kv(row)
        full, rem = divmod(n, 4)
        if int(self.tail.tail_len[row]) != rem or (
            rem and int(self.tail.tail_first_pos[row]) != n - rem
        ):
            raise AssertionError(f"row={row} end={n} invalid QSA tail metadata")
        logical = self.keys.new_zeros((full + bool(rem), 3, 1, 128))
        logical[:full, 0] = self._completed_keys(row)
        if rem:
            logical[-1, :rem] = self.tail.tail_keys[row, :rem]
        return HybridCache(
            self.state[row],
            self.conv[row],
            data[..., :128],
            data[..., 128:],
            logical,
            self.tokens[row],
            self.history[row],
        )

    def _gdn(self, x, rows, cu, decode):
        a = x.new_full((len(x), 32), 0.2)
        b = x.new_full((len(x), 32), -0.1)
        if self.cuda:
            from rl_engine.ops.linear_attn import (
                causal_conv1d_sequence,
                gated_delta_rule_decode_,
                gated_delta_rule_recurrent,
            )

            y, self.conv = causal_conv1d_sequence(x, self.filter, self.conv, rows, cu)
            args = (y, a, b, self.bias, self.bias, self.state, rows)
            # QW4-18 training forward and QW4-17 use the same FP32 arithmetic
            # only with this explicit rollout profile. Keep pre-cast outputs.
            if self.single:
                from rl_engine.ops.linear_attn.qwen4_gdn_backward import POLICY, qwen4_gdn_training

                out, self.state = qwen4_gdn_training(
                    *args, cu, contract=self.contract, gradient_policy=POLICY
                )
                return out
            contract = replace(self.contract, profile="train_fp32_v1")
            if decode:
                return gated_delta_rule_decode_(*args, contract=contract, check_indices=True)
            out, self.state = gated_delta_rule_recurrent(*args, cu, contract=contract)
        else:
            bank = torch.cat([self.conv.new_zeros(1, 8192, 3), self.conv])
            y = torch.empty_like(x)
            for i, r in enumerate(rows):
                for t in range(int(cu[i]), int(cu[i + 1])):
                    output, bank = CausalConv1dUpdateOp()(
                        x[t : t + 1], bank, self.filter, r.view(1) + 1
                    )
                    y[t] = output[0]
            self.conv = bank[1:]
            out, self.state = gated_delta_rule_sequence(
                y, a, b, self.bias, self.bias, self.state, rows, cu, contract=self.contract
            )
        return out

    def _index(self, x, rows, cu, req, pos):
        raw = x[:, :128].reshape(-1, 1, 128).contiguous()
        q = x[:, :512].reshape(-1, 4, 128).contiguous()
        banks = (self.tail.tail_keys, self.tail.tail_len, self.tail.tail_first_pos)
        prior = index.QsaCompressState(*(t[rows] for t in banks))
        pooled, bcu, first, tail = self.compress(raw, cu, pos, prior)
        for bank, values in zip(
            banks, (tail.tail_keys, tail.tail_len, tail.tail_first_pos), strict=True
        ):
            bank[rows] = values
        owners = rows.repeat_interleave(bcu.diff().long())
        self.keys[self.table[owners, first // PAGE], first % PAGE // 4] = pooled
        visible = index.qsa_visible_blocks(pos)
        if self.single:
            # A fresh singleton stays independent of the page table. On
            # continuation the compressor emits only newly completed blocks,
            # while visibility counts from the beginning of the request.
            if self.lengths[0] > len(pos):
                pooled = self._completed_keys(0)
                bcu = cu.new_tensor([0, len(pooled)])
            scores = self.packed(q, pooled, cu, bcu, visible)
        else:
            counts = cu.new_tensor(self.lengths) // 4
            scores = self.paged(q, self.keys, self.table, counts, req, visible)
        return qsa_select_blocks(scores, pos, contract=QSA, impl="cuda" if self.cuda else "golden")

    def _attention(self, x, ids, req, pos):
        q = x.view(-1, self.qsa.local_q_heads, self.qsa.head_dim)
        gate = q.roll(1, -1)
        kv = torch.stack([q[:, ::8], q[:, 3::8]], 1)
        codes, scales = self.quant(kv)
        self.pool[:, self.table[req, pos // PAGE], pos % PAGE] = packed_rows(
            codes, scales
        ).transpose(0, 1)
        if self.single:
            # Packed attention also addresses the entire prefix, including
            # tokens in the incomplete indexer block.
            if self.lengths[0] > len(pos):
                data = self._logical_kv(0)
                codes, scales = data[..., :128], data[..., 128:]
            k, v = self.dequant(codes, scales, out_dtype=torch.bfloat16).unbind(1)
            if self.cuda:
                from rl_engine.ops.attention.qsa_sparse_attention import qwen4_qsa_sparse_attention

                return qwen4_qsa_sparse_attention(
                    q, k, v, gate, ids, pos.int(), seq_starts=torch.zeros_like(req)
                )
        else:
            k, v = self.dequant(
                self.pool[..., :128], self.pool[..., 128:], out_dtype=torch.bfloat16
            )
            if self.cuda:
                from rl_engine.ops.attention.qsa_sparse_attention import qwen4_qsa_paged_decode

                return qwen4_qsa_paged_decode(
                    q, k, v, gate, ids, pos.int(), page_table=self.table, request_ids=req
                )
            k, v = k.flatten(0, 1), v.flatten(0, 1)
        outputs, stats = [], []
        for i, tokens in enumerate(expand_qsa_selected_tokens(ids, pos, contract=QSA)):
            active = tokens[tokens >= 0]
            slots = active
            if not self.single:
                pages = self.table[req[i], active // PAGE]
                slots = pages * PAGE + active % PAGE
            raw, lse = selected_gqa(q[i : i + 1], k, v, slots[None])
            outputs.append((raw.bfloat16().float() * gate[i : i + 1].float().sigmoid()).bfloat16())
            stats.append(lse)
        return torch.cat(outputs), torch.cat(stats)

    def _run(self, step, phase):
        ids, pos = step.token_ids, step.positions
        offsets = step.cu_seqlens.tolist()
        live = [i for i in range(len(step.rows)) if offsets[i + 1] > offsets[i]]
        rows = ids.new_tensor([step.rows[i] for i in live])
        lengths = tuple(offsets[i + 1] - offsets[i] for i in live)
        bounds = torch.tensor([0, *[offsets[i + 1] for i in live]], dtype=torch.long)
        cu = bounds.to(ids.device)
        req = rows.repeat_interleave(cu.diff()).int()
        x = ((ids[:, None] * self.channels + pos[:, None]) % 251).float() / 128 - 1
        gdn = self._gdn(x, rows, bounds, phase == "decode")
        hashes = ple_ngram_hash(ids, cu, self.tokens[rows], self.layout)
        h = self.history.shape[-1]
        hidden = gdn.flatten(1)[:, :h].bfloat16()[:, None, :].expand(-1, 4, -1).contiguous()
        ple, self.history[rows] = self.ple(
            hidden, hashes, self.weights, lengths, state=self.history[rows]
        )
        for i in live:
            row = step.rows[i]
            segment = ids[offsets[i] : offsets[i + 1]]
            self.tokens[row] = torch.cat([self.tokens[row], segment])[-2:]
            self.lengths[row] += len(segment)
        features = (gdn.flatten(1) + ple[:, 0].float().repeat(1, 4096 // h)).bfloat16()
        blocks = self._index(features, rows, cu.int(), req, pos)
        out, lse = self._attention(features, blocks, req, pos)
        if self.observe and not self.single:
            self.observe(self, phase, step, gdn, ple, out, blocks)
        # Widen BF16 exactly to expose all components and FP32 LSE to the byte gate.
        return StepOutput(
            torch.cat([a.float().flatten(1) for a in (gdn, ple, out, lse)], 1), blocks
        )

    def prefill(self, step):
        return self._run(step, "prefill")

    def decode(self, step):
        return self._run(step, "decode")

    def mixed(self, step, *, num_decodes):
        if num_decodes != 1 or step.cu_seqlens[1] != 1:
            raise ValueError("expected one leading decode")
        return self._run(step, "mixed")
