# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Item 38 runtime: released-checkpoint weights and tokens for the item 37 chain.

The item 37 layout chain calls :func:`rank_state` and :func:`fixture_inputs` for
the ``k31_full93_ckpt`` fixture. One :class:`RankState` is alive per process: it
holds the rank's checkpoint slices (``CheckpointWeightBank``) and its routed
experts for the current cell, and is dropped when the next cell needs a
different slice of the model (other TP rank/size, stage or EP range).

Tokens: a fixture file (``configure(tokens=...)``): item 29's text fixture JSON
(``requests`` of BOS + token ids, 2304/416/128 tokens) or a ``.pt`` with packed
``input_ids``, ``targets`` and ``cu_seqlens``, or, without one, seeded ids below the special-token
range. Both are recorded by SHA-256 in the ledger.

Real-model semantics. On the released weights the chain follows the item 27
transcription of ``modeling_kimi_linear.py`` where item 37's synthetic chain differs:
MLA is NoPE (``mla_use_nope``: the 64 extra Q/K channels are not rotated), the
``q_a``/``kv_a`` norms use the ``KimiRMSNorm`` default eps 1e-6, and the DSA indexer
(item 27 ``ASSUMPTION``: the K3.1 indexer code is not public) quantizes q and k to
FP8 with power-of-two scales and scores ``sum_h w_h relu((q8_h . k8) k_scale)`` with
LayerNorm(eps 1e-6) keys.

Layer dumps (RFC #924 item 38, option C). The one-GPU reference can write the
input and output state of selected layers (``configure(dump_layers=..., dump_dir=...)``).
A per-layer cell (:func:`rl_engine.validation.distributed.k31_multinode_matrix.run_layer_cell`)
replays one layer from such a dump under a TP/CP/EP layout on a node that cannot hold
the whole checkpoint (4 x H100), optionally with the SM90 strict DSA operators
(``configure(sm90_dsa=True)``).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from rl_engine.validation.distributed import k31_tp_matrix as tpm
from rl_engine.validation.distributed.k31_checkpoint_bank import (
    CHECKPOINT_REVISION,
    EXPERT_KERNEL_ID,
    CheckpointBankError,
    CheckpointExperts,
    CheckpointReader,
    CheckpointWeightBank,
)

#: First special token id of the K3.1 tokenizer (bos 163584, eos 163586, pad 163839).
FIRST_SPECIAL_TOKEN = 163584
#: ``KimiRMSNorm`` default eps (modeling_kimi_linear.py:226): MLA ``q_a``/``kv_a`` norms.
SMALL_NORM_EPS = 1e-6
#: Item 27 ASSUMPTION: the indexer ``k_norm`` is LayerNorm(eps=1e-6) with bias.
INDEXER_LN_EPS = 1e-6
FP8_E4M3_MAX = 448.0
#: Layers the reference dumps for the per-layer cells: dense KDA, first MoE, first DSA,
#: last layer of block 0, first commit layer, the last two DSA layers (+ the head).
DUMP_LAYERS = (0, 1, 3, 11, 12, 91, 92)
DUMP_SCHEMA = "rlkernel.k31.full_model_layer_dump.v1"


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
    #: Reference only: layers whose input/output state is written to ``dump_dir``.
    dump_layers: tuple[int, ...] = ()
    dump_dir: str = ""
    #: DSA layers through the SM90 strict operators (#956 gated MLA, #957 indexer).
    sm90_dsa: bool = False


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


def _item29_tokens(path: str) -> dict[str, Any]:
    """Item 29's text fixture JSON: per request BOS + tokens (inputs ids[:-1], targets ids[1:])."""

    import json

    with open(path) as f:
        data = json.load(f)
    ids, tgt, cu = [], [], [0]
    for req, n in zip(data["requests"], data["lengths"], strict=True):
        seq = torch.tensor(req, dtype=torch.long)
        if seq.numel() != n + 1:
            raise CheckpointBankError("token_fixture_layout", f"request of {seq.numel()} != {n}+1")
        ids.append(seq[:-1])
        tgt.append(seq[1:])
        cu.append(cu[-1] + n)
    return {"input_ids": torch.cat(ids), "targets": torch.cat(tgt), "cu_seqlens": cu}


def _tokens(seqlens: tuple[int, ...], base_seed: int) -> dict[str, torch.Tensor]:
    if CONFIG.tokens:
        if CONFIG.tokens.endswith(".json"):
            data = _item29_tokens(CONFIG.tokens)
        else:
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


# ---------------------------------------------------------------------------
# DSA indexer FP8 payload (item 27 transcription)
# ---------------------------------------------------------------------------


def indexer_quantize_k(k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-key power-of-two scaled E4M3 keys and FP32 scales (the DeepGEMM cache bytes)."""

    kf = k.float()
    amax = kf.abs().amax(-1, keepdim=True).clamp(min=1e-4)
    scale = torch.exp2(torch.ceil(torch.log2(amax / FP8_E4M3_MAX)))
    return (kf / scale).to(torch.float8_e4m3fn).contiguous(), scale.squeeze(-1).contiguous()


def indexer_quantize_q(q: torch.Tensor, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token power-of-two scaled E4M3 queries ``[T, H, D]``; scale folded into ``w [T, H]``."""

    qf = q.float()
    amax = qf.abs().amax((-1, -2), keepdim=True).clamp(min=1e-4)
    scale = torch.exp2(torch.ceil(torch.log2(amax / FP8_E4M3_MAX)))
    return (qf / scale).to(torch.float8_e4m3fn).contiguous(), (w * scale[:, :, 0]).contiguous()


def indexer_scores(q8: torch.Tensor, w_eff: torch.Tensor, k8: torch.Tensor, k_scale: torch.Tensor):
    """``sum_h w_h relu((q8_h . k8) k_scale)`` in FP32, heads in ascending order ``[T, T]``."""

    kf = k8.float()
    scores = torch.zeros(q8.shape[0], k8.shape[0], dtype=torch.float32, device=q8.device)
    for h in range(q8.shape[1]):
        scores = (
            scores
            + torch.relu((q8[:, h].float() @ kf.t()) * k_scale[None, :]) * w_eff[:, h : h + 1]
        )
    return scores


# ---------------------------------------------------------------------------
# Layer dumps (per-layer cells)
# ---------------------------------------------------------------------------


def _digest(t: torch.Tensor) -> str:
    t = t.detach().contiguous().cpu()
    return hashlib.sha256(t.view(torch.uint8).numpy().tobytes() if t.numel() else b"").hexdigest()[
        :16
    ]


def dump_layers_for(layout: Any) -> frozenset[int]:
    """Layers to dump in this cell; dumps come only from the TP1/PP1/CP1/EP1 reference."""

    if not CONFIG.dump_layers:
        return frozenset()
    if any(getattr(layout, a) != 1 for a in ("tp", "pp", "cp", "ep", "sp")):
        raise CheckpointBankError(
            "dump_requires_reference", f"layer dumps come from the reference, not {layout}"
        )
    if not CONFIG.dump_dir:
        raise CheckpointBankError("dump_dir", "configure(dump_dir=...) with dump_layers")
    return frozenset(CONFIG.dump_layers)


def dump_path(layer: int, directory: str | None = None) -> Path:
    return Path(directory or CONFIG.dump_dir) / f"layer{layer:02d}.pt"


def write_dump(
    layer: int,
    *,
    h_in: torch.Tensor,
    blocks_in: torch.Tensor,
    h_out: torch.Tensor,
    blocks_out: torch.Tensor,
    cu: list[int],
    targets: torch.Tensor,
) -> dict[str, Any]:
    """Write one layer's state (reference run) and return its digests."""

    state = _STATE
    tensors = {
        "h_in": h_in,
        "blocks_in": blocks_in,
        "h_out": h_out,
        "blocks_out": blocks_out,
        "targets": targets,
    }
    meta = {
        "schema": DUMP_SCHEMA,
        "checkpoint_revision": CHECKPOINT_REVISION,
        "layer": layer,
        "cu": list(cu),
        "token_digest": state.token_digest if state is not None else "",
        "device": torch.cuda.get_device_name(),
        "capability": list(torch.cuda.get_device_capability()),
        "sm90_dsa": CONFIG.sm90_dsa,
        "digests": {k: _digest(v) for k, v in tensors.items()},
    }
    path = dump_path(layer)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"meta": meta, **{k: v.detach().cpu() for k, v in tensors.items()}}, tmp)
    tmp.replace(path)
    return meta


def write_head_dump(logp: torch.Tensor, lse: torch.Tensor) -> None:
    path = Path(CONFIG.dump_dir) / "head.pt"
    meta = {"schema": DUMP_SCHEMA, "checkpoint_revision": CHECKPOINT_REVISION,
            "digests": {"selected_logp": _digest(logp), "lse": _digest(lse)}}  # fmt: skip
    torch.save({"meta": meta, "selected_logp": logp.cpu(), "lse": lse.cpu()}, path)


def read_dump(path: str | Path) -> dict[str, Any]:
    """A layer dump, digests re-checked; raises ``CheckpointBankError`` on any mismatch."""

    data = torch.load(path, weights_only=False)
    meta = data.get("meta", {})
    if meta.get("schema") != DUMP_SCHEMA:
        raise CheckpointBankError("dump_schema", f"{path}: schema {meta.get('schema')!r}")
    if meta.get("checkpoint_revision") != CHECKPOINT_REVISION:
        raise CheckpointBankError("dump_revision", f"{path}: other checkpoint revision")
    for k, d in meta["digests"].items():
        if _digest(data[k]) != d:
            raise CheckpointBankError("dump_digest", f"{path}: {k} digest mismatch")
    return data
