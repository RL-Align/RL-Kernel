# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Item 38 runtime: released-checkpoint weights and tokens for the item 37 chain.

The item 37 layout chain calls :func:`rank_state` and :func:`fixture_inputs` for
the ``k31_full93_ckpt`` fixture. One :class:`RankState` is alive per process: it
holds the rank's checkpoint slices (``CheckpointWeightBank``) and its routed
experts for the current cell, and is dropped when the next cell needs a
different slice of the model (other TP rank/size, stage or EP range).

Tokens: a fixture file (``configure(tokens=...)``) with packed ``input_ids``,
``targets`` and ``cu_seqlens``, or, without one, seeded ids below the special-token
range. Both are recorded by SHA-256 in the ledger.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

import torch

from rl_engine.validation.distributed import k31_tp_matrix as tpm
from rl_engine.validation.distributed.k31_checkpoint_bank import (
    EXPERT_KERNEL_ID,
    CheckpointBankError,
    CheckpointExperts,
    CheckpointReader,
    CheckpointWeightBank,
)

#: First special token id of the K3.1 tokenizer (bos 163584, eos 163586, pad 163839).
FIRST_SPECIAL_TOKEN = 163584


@dataclass
class FullModelConfig:
    checkpoint_dir: str = ""
    #: Device bytes of dense slices kept per rank (``None`` = keep all: resident cell).
    bank_budget_bytes: int | None = None
    #: Keep each rank's MXFP4 expert bytes on the device for the cell.
    experts_resident: bool = True
    dequant_chunk: int = 64
    tokens: str = ""
    hash_slices: bool = False


CONFIG = FullModelConfig()
_READER: CheckpointReader | None = None


def configure(**kw: Any) -> FullModelConfig:
    global _READER, _STATE
    for k, v in kw.items():
        if not hasattr(CONFIG, k):
            raise TypeError(f"unknown full-model option {k}")
        setattr(CONFIG, k, v)
    _READER, _STATE = None, None
    return CONFIG


def reader() -> CheckpointReader:
    global _READER
    if not CONFIG.checkpoint_dir:
        raise CheckpointBankError("no_checkpoint", "configure(checkpoint_dir=...) first")
    if _READER is None:
        _READER = CheckpointReader(CONFIG.checkpoint_dir)
    return _READER


@dataclass
class RankState:
    key: tuple[Any, ...]
    bank: CheckpointWeightBank
    device: torch.device
    _experts: dict[tuple[int, int, int], CheckpointExperts] = field(default_factory=dict)
    token_digest: str = ""

    def experts(self, layer: int, lo: int, hi: int) -> CheckpointExperts:
        k = (layer, lo, hi)
        e = self._experts.get(k)
        if e is None:
            e = CheckpointExperts(
                reader(), layer, lo, hi, self.device,
                resident=CONFIG.experts_resident, chunk=CONFIG.dequant_chunk,
            )  # fmt: skip
            self._experts[k] = e
        return e

    def ledger(self) -> dict[str, Any]:
        out = self.bank.ledger()
        out.update(
            experts_kernel=EXPERT_KERNEL_ID,
            experts_resident=CONFIG.experts_resident,
            expert_layers=len(self._experts),
            expert_ranges=sorted({(lo, hi) for _, lo, hi in self._experts}),
            dequantized_chunks=sum(e.dequantized_chunks for e in self._experts.values()),
            token_digest=self.token_digest,
            reader_bytes=reader().bytes_read,
        )
        return out


_STATE: RankState | None = None


def rank_state(mesh: Any) -> RankState:
    """This rank's checkpoint state for ``mesh``; rebuilt only if its model slice changes."""

    global _STATE
    lay, c = mesh.layout, mesh.coords
    stage = mesh.stage
    key = (lay.tp, c.tp, lay.ep, c.ep, stage.lo, stage.hi, torch.cuda.current_device())
    if _STATE is not None and _STATE.key == key:
        return _STATE
    _STATE = None
    torch.cuda.empty_cache()
    dev = torch.device("cuda", torch.cuda.current_device())
    bank = CheckpointWeightBank(
        reader(), dev, budget_bytes=CONFIG.bank_budget_bytes, hash_slices=CONFIG.hash_slices
    )
    _STATE = RankState(key, bank, dev)
    return _STATE


def current_ledger() -> dict[str, Any] | None:
    return None if _STATE is None else _STATE.ledger()


def _tokens(seqlens: tuple[int, ...], base_seed: int) -> dict[str, torch.Tensor]:
    if CONFIG.tokens:
        data = torch.load(CONFIG.tokens, weights_only=True)
        cu = [0]
        for n in seqlens:
            cu.append(cu[-1] + n)
        if [int(x) for x in data["cu_seqlens"]] != cu:
            raise CheckpointBankError(
                "token_fixture_layout", f"tokens file cu_seqlens != fixture {cu}"
            )
        return {"input_ids": data["input_ids"].long(), "targets": data["targets"].long()}
    g = torch.Generator().manual_seed(base_seed)
    ids, tgt = [], []
    for n in seqlens:
        seq = torch.randint(0, FIRST_SPECIAL_TOKEN, (n + 1,), generator=g)
        ids.append(seq[:-1])
        tgt.append(seq[1:])
    return {"input_ids": torch.cat(ids), "targets": torch.cat(tgt)}


def fixture_inputs(base: str, base_seed: int, state: RankState, *, first_stage: bool):
    """``(geometry, plan, cu, input_hidden | None, targets)``: real embeddings of real ids."""

    spec = tpm.FIXTURES[base]
    geometry = tpm.K31TPGeometry()
    plan = tpm.layer_plan(spec["num_layers"], geometry)
    seqlens = tuple(spec["seqlens"])
    cu = [0]
    for n in seqlens:
        cu.append(cu[-1] + n)
    tok = _tokens(seqlens, base_seed)
    if tok["input_ids"].shape != (cu[-1],) or tok["targets"].shape != (cu[-1],):
        raise CheckpointBankError("token_fixture_shape", "input_ids/targets must be [T]")
    if int(tok["input_ids"].max()) >= geometry.vocab or int(tok["targets"].max()) >= geometry.vocab:
        raise CheckpointBankError("token_out_of_vocab", "token id >= vocab")
    h = hashlib.sha256()
    h.update(tok["input_ids"].numpy().tobytes())
    h.update(tok["targets"].numpy().tobytes())
    state.token_digest = h.hexdigest()[:16]
    hidden = state.bank.embed(tok["input_ids"]) if first_stage else None
    return geometry, plan, cu, hidden, tok["targets"].to(state.device)
