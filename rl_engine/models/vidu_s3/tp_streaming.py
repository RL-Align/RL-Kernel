# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Full Vidu S3 Pro streaming session on a TP / EP layout (RFC #1015 row 54).

:class:`TPFixture` holds one rank's shard of every block
(:func:`~.tp_block.shard_block_weights`) and makes :func:`~.streaming.rollout` and
:func:`~.streaming.replay` run :class:`TPSession`: the same chunk loop, cache rules, noise
draws and ledger keys as the single-device session, with the strict blocks of
:mod:`.tp_block`. Streams enter a block as this rank's token slice and the KV cache holds
this rank's heads.

The ledger always records whole tensors: hidden states are gathered over tokens and KV over
heads before the digest. A TP4 ledger therefore has the entries of the TP1 ledger, shapes
included, and :func:`~rl_engine.validation.models.vidu_s3_trajectory.gate_report` compares
two layouts directly.

TP1 of a full Pro backbone does not fit one card. ``layer_devices`` places its blocks on
several cards, which changes where a block runs and nothing else.

Forward only: the strict GEMMs have no autograd, so replays run with ``grad=False``. The MoE
backward under TP / EP is row 36 (:mod:`.moe_grad`).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from rl_engine.models.vidu_s3 import parallel as par
from rl_engine.models.vidu_s3 import tp_block
from rl_engine.models.vidu_s3.config import ViduS3Config
from rl_engine.models.vidu_s3.parallel import TPGroup
from rl_engine.models.vidu_s3.streaming import AvatarFixture, _Session, build_fixture
from rl_engine.models.vidu_s3.tp_block import EPGroup
from rl_engine.reference.vidu_s3.block import GOLDEN


@dataclass
class TPFixture(AvatarFixture):
    """One rank's shard of a Pro backbone; ``blocks`` come from ``shard_block_weights``."""

    tp: TPGroup = par.SINGLE
    ep: EPGroup | None = None

    @property
    def session_type(self) -> type[_Session]:
        return TPSession

    def trainable(self, *, embed_head: bool = False) -> AvatarFixture:
        raise NotImplementedError("the TP / EP session is forward only")


def build_tp_fixture(
    cfg: ViduS3Config,
    load: Callable[[int], dict[str, Tensor]],
    globals_: dict[str, Tensor],
    *,
    layer_ids: Sequence[int],
    tp: TPGroup = par.SINGLE,
    ep: EPGroup | None = None,
    device: torch.device | str = "cpu",
    layer_devices: Sequence[torch.device | str] | None = None,
) -> TPFixture:
    """Shard one block at a time: ``load(layer)`` returns the whole block, wherever it likes."""
    if not cfg.is_pro:
        raise ValueError("the TP / EP session covers the Pro backbones")
    if layer_devices is not None and tp.size > 1:
        raise ValueError("block placement is for the TP1 reference only")
    if ep is not None and (ep.size, ep.rank) != (tp.size, tp.rank):
        raise ValueError("EP runs over the TP group: sizes and ranks must match")
    where = [torch.device(d) for d in (layer_devices or [device] * len(layer_ids))]
    if len(where) != len(layer_ids):
        raise ValueError(f"{len(where)} devices for {len(layer_ids)} blocks")
    shards = []
    for layer, dev in zip(layer_ids, where):
        whole = load(layer)
        shard = tp_block.shard_block_weights(cfg, whole, layer, tp, ep)
        # A view (the owned experts under EP) or an untouched tensor would keep the whole
        # block's memory alive: 8 GB per layer.
        held = {t.untyped_storage().data_ptr() for t in whole.values()}
        placed = {k: t.to(dev) for k, t in shard.items()}
        shards.append(
            {
                k: t.clone() if t.untyped_storage().data_ptr() in held else t
                for k, t in placed.items()
            }
        )
        del whole, shard, placed
    fx = build_fixture(
        cfg, shards, globals_, layer_ids=layer_ids, device=device, layer_devices=layer_devices
    )
    return TPFixture(
        fx.cfg,
        fx.layer_ids,
        fx.blocks,
        fx.globals,
        fx.tables,
        fx.final_scale,
        fx.device,
        fx.layer_devices,
        tp,
        ep,
    )


class TPSession(_Session):
    """The streaming session with strict TP / EP blocks."""

    fx: TPFixture

    def __init__(self, fx: TPFixture, inputs: Any, kernels: Any, ledger: Any, **kwargs: Any):
        if kernels is not GOLDEN:
            raise ValueError("the TP session brings its own strict kernels")
        if kwargs.get("graphs") is not None:
            raise ValueError("a CUDA Graph is captured on one device; the TP session spans ranks")
        # the TP block reads the raw per-chunk history of its own heads
        super().__init__(fx, inputs, kernels, ledger, **{**kwargs, "cache_history": False})

    def _record(self, t: Tensor, *, chunk: int, step: int, layer: int, stream: str, name: str):
        if stream == "kv":
            t = par.gather_heads(t, self.fx.tp)
        super()._record(t, chunk=chunk, step=step, layer=layer, stream=stream, name=name)

    def _shard(self, t: Tensor) -> Tensor:
        return par.split_sequence(t, self.fx.tp)

    def _whole(self, t: Tensor, total: int) -> Tensor:
        return par.gather_sequence(t, total, self.fx.tp)

    def _avatar_block(self, i: int, *streams: Any, totals: Sequence[int], **kv: Any) -> Any:
        fx = self.fx
        video, audio, refs, caption, step, pos, history = streams
        return tp_block.pro_avatar_block_tp(
            fx.cfg,
            fx.blocks[i],
            fx.layer_ids[i],
            fx.tables[i],
            video,
            audio,
            caption,
            step,
            pos,
            history,
            tp_block.StreamSizes(*totals),
            fx.tp,
            ep=fx.ep,
            refs=refs,
            **kv,
        )

    def _editing_prefill(self, i: int, refs: Tensor, caption: Tensor, pos: Any) -> Any:
        fx = self.fx
        return tp_block.pro_editing_prefill_tp(
            fx.cfg,
            fx.blocks[i],
            fx.layer_ids[i],
            fx.tables[i],
            refs,
            caption,
            pos,
            fx.tp,
            ep=fx.ep,
        )

    def _editing_source(self, i: int, source: Tensor, pos: Any) -> Any:
        fx = self.fx
        return tp_block.pro_editing_source_tp(
            fx.cfg, fx.blocks[i], fx.layer_ids[i], fx.tables[i], source, pos, fx.tp, ep=fx.ep
        )

    def _editing_target(self, i: int, *args: Any, cache_sink: bool) -> Any:
        fx = self.fx
        x, step, source_kv, conditions, history, pos = args
        return tp_block.pro_editing_block_tp(
            fx.cfg,
            fx.blocks[i],
            fx.layer_ids[i],
            fx.tables[i],
            x,
            step,
            source_kv,
            conditions,
            history,
            pos,
            fx.tp,
            cache_sink=cache_sink,
            ep=fx.ep,
        )
