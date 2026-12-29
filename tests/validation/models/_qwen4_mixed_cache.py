# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""QW4-30 test driver using GDN, PLE hashes, NVFP4 and QSA reference operators.

Small synthetic features, PLE filtering, indexer scores and attention exercise
cache routing without requiring trained weights or a paged cache allocator.
"""

import torch

from rl_engine.contracts.operators.gdn import GDNContract
from rl_engine.contracts.operators.qsa_block_select import qwen4_qsa_block_select_contract
from rl_engine.models.qwen4.ple import PleHashLayout, ple_ngram_hash
from rl_engine.models.qwen4.spec import OFFICIAL_FINGERPRINT
from rl_engine.ops.attention.qsa_block_select import expand_qsa_selected_tokens, qsa_select_blocks
from rl_engine.reference.linear_attn import (
    CausalConv1dUpdateOp,
    GatedDeltaRuleRecurrentStepOp,
    gated_delta_rule_sequence,
)
from rl_engine.reference.quant import nvfp4_kv_dequantize, nvfp4_kv_quantize
from rl_engine.validation.models.qwen4_ws1_prefill_decode import HybridCache, StepOutput

_GDN = GDNContract(1, 2, 3, 2, scale=3**-0.5)
_QSA = qwen4_qsa_block_select_contract(OFFICIAL_FINGERPRINT)
_BLOCK = _QSA.compress_ratio
_EOS = OFFICIAL_FINGERPRINT["eos_token_id"]


class MixedCacheFixture:
    selection_width = _QSA.block_topk

    def __init__(self, batch_size: int, max_length: int, device: torch.device):
        self.lengths = [0] * batch_size
        # Both legacy single-step references reserve physical slot zero.
        self.gdn_recurrent = torch.zeros(batch_size + 1, 2, 2, 3, device=device)
        self.gdn_conv = torch.zeros(batch_size + 1, 10, 3, dtype=torch.bfloat16, device=device)
        self.weight = torch.full((10, 4), 0.125, dtype=torch.bfloat16, device=device)
        self.bias = torch.zeros(2, device=device)
        self.channels = torch.arange(1, 11, device=device)
        # One NVFP4 group of 16 values for K and one for V per token.
        self.qsa_kv = torch.zeros(batch_size, max_length, 2, 8, dtype=torch.uint8, device=device)
        self.qsa_scales = torch.zeros(
            batch_size, max_length, 2, 1, dtype=torch.uint8, device=device
        )
        blocks = (max_length + _BLOCK - 1) // _BLOCK
        self.qsa_indexer = torch.zeros(batch_size, blocks, 4, device=device)
        self.ple_layout = PleHashLayout.from_config(
            vocab_size=OFFICIAL_FINGERPRINT["vocab_size"],
            eos_token_id=_EOS,
            ngram_vocab_size_base=OFFICIAL_FINGERPRINT["ngram_vocab_size_base"],
            ple_layer_index=0,
            device=device,
        )
        self.ple_tokens = torch.full((batch_size, 2), _EOS, device=device)
        self.ple_conv = torch.zeros(batch_size, 9, 1, 4, device=device)

    def read_cache(self, row: int) -> HybridCache:
        n = self.lengths[row]
        return HybridCache(
            self.gdn_recurrent[row + 1],
            self.gdn_conv[row + 1],
            self.qsa_kv[row, :n],
            self.qsa_scales[row, :n],
            self.qsa_indexer[row, : (n + _BLOCK - 1) // _BLOCK],
            self.ple_tokens[row],
            self.ple_conv[row],
        )

    def _ple(self, row, ids, x):
        previous = self.ple_tokens[row]
        hashes = ple_ngram_hash(ids, ids.new_tensor([0, len(ids)]), previous[None], self.ple_layout)
        previous.copy_(torch.cat((previous, ids))[-2:])
        # Fold all 16 bigram and trigram heads into a four-channel synthetic embedding.
        keys = hashes.reshape(len(ids), 4, 4).sum(1) % 127
        out = torch.empty_like(x)
        for t, key in enumerate(keys):
            feature = key.float() / 128 + x[t] / 4
            history = self.ple_conv[row, :, 0]
            # Four taps spaced three tokens apart. Retain inputs, not the filtered output.
            out[t] = feature + history[6] / 2 + history[3] / 4 + history[0] / 8
            self.ple_conv[row, :, 0] = torch.cat((history[1:], feature[None]))
        return x + out

    def _qsa(self, row, x):
        out = torch.empty_like(x)
        if not len(x):
            return out, x.new_empty((0, self.selection_width), dtype=torch.int32)
        start = self.lengths[row]
        end = start + len(x)
        key = torch.cat((x, -x, x / 2, x / 4), dim=1)
        packed, scales = nvfp4_kv_quantize(torch.stack((key, key.roll(1, dims=1)), dim=1))
        self.qsa_kv[row, start:end] = packed
        self.qsa_scales[row, start:end] = scales.view(torch.uint8)
        kv = nvfp4_kv_dequantize(
            self.qsa_kv[row, :end], self.qsa_scales[row, :end], out_dtype=torch.float32
        )
        # Carry unfinished block sums across chunks. Absolute query positions keep
        # later blocks invisible even when the entire prompt arrived in one call.
        index = self.qsa_indexer[row]
        for position, feature in enumerate(x, start):
            index[position // _BLOCK].add_(feature)
        scores = (x[:, None] * index[: end // _BLOCK]).sum(-1)
        positions = torch.arange(start, end, device=x.device)
        selected = qsa_select_blocks(scores, positions, contract=_QSA, impl="golden")
        expanded = expand_qsa_selected_tokens(selected, positions, contract=_QSA)
        for t, ids in enumerate(expanded):
            visible = kv.index_select(0, ids[ids >= 0])
            out[t] = (visible[:, 0, :4] * visible[:, 1, :4]).sum(0)
        return out, selected[:, : self.selection_width]

    def prefill(self, batch) -> StepOutput:
        return self._run(batch, prefill=True)

    def decode(self, batch) -> StepOutput:
        return self._run(batch, prefill=False)

    def mixed(self, batch, *, num_decodes: int) -> StepOutput:
        # One packed sequence call, with the cached single-token rows first.
        return self._run(batch, prefill=True)

    def _run(self, batch, *, prefill):
        tokens = batch.token_ids
        slots = torch.tensor(batch.rows, device=tokens.device, dtype=torch.long) + 1
        offsets = batch.cu_seqlens.tolist()
        packed = prefill and tokens.device.type == "cpu"
        mixed = self.weight.new_empty((len(tokens), 10))
        a = mixed.new_full((len(tokens), 2), 0.2)
        b = mixed.new_full((len(tokens), 2), -0.1)
        hidden = self.bias.new_empty((len(tokens), 4))
        for i in range(len(batch.rows)):
            slot = slots[i : i + 1]
            for t in range(offsets[i], offsets[i + 1]):
                token, pos = tokens[t], batch.positions[t]
                x = ((token * self.channels + pos) % 251).float() / 128 - 1
                conv, self.gdn_conv = CausalConv1dUpdateOp()(
                    x[None].bfloat16(), self.gdn_conv, self.weight, slot
                )
                mixed[t] = conv[0]
                # The packed sequence reference only runs on CPU. On CUDA use
                # the eager step reference for both phases on that same device.
                if not packed:
                    out, self.gdn_recurrent = GatedDeltaRuleRecurrentStepOp()(
                        conv,
                        a[t : t + 1],
                        b[t : t + 1],
                        self.bias,
                        self.bias,
                        self.gdn_recurrent,
                        slot,
                        scale=_GDN.scale,
                        num_k_heads=_GDN.num_k_heads,
                    )
                    hidden[t] = out.flatten().float()
        if packed:
            out, self.gdn_recurrent = gated_delta_rule_sequence(
                mixed,
                a,
                b,
                self.bias,
                self.bias,
                self.gdn_recurrent,
                slots,
                batch.cu_seqlens,
                contract=_GDN,
            )
            hidden = out.flatten(1).float()

        selected = tokens.new_full((len(tokens), self.selection_width), -1, dtype=torch.int32)
        for i, row in enumerate(batch.rows):
            span = slice(offsets[i], offsets[i + 1])
            x = self._ple(row, tokens[span], hidden[span])
            qsa, selected[span] = self._qsa(row, x)
            hidden[span] = x + qsa
            self.lengths[row] += len(x)
        return StepOutput(hidden, selected)


def _batch(device="cpu"):
    # Left and right padding, a hole, an empty request, and rows that finish early.
    tokens = torch.arange(5 * 21, device=device).reshape(5, 21) * 13 + 5
    tokens[0, 5] = 248044
    mask = torch.zeros_like(tokens, dtype=torch.bool)
    mask[0, 2:20] = True
    mask[2, :4] = True
    mask[2, 1] = False
    mask[3, :11] = True
    mask[4, -1] = True
    return tokens.masked_fill(~mask, -999), mask
