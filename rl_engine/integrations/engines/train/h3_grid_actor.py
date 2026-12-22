# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""MiniMax-H3 LoRA training on the TP x CP grid (``h3-grid-train-v1``, RFC #420
``final_distributed_h3_run``).

``H3GridActor`` turns the weight-sharded model of ``h3_sharded_load`` with the LoRA of
``h3-parallel-lora-v1`` into something a training engine can step:

* **Parameters.** Every LoRA shard a block holds becomes an ``nn.Parameter`` in place (the block
  keeps reading the same storage), in a fixed order: block, target (``parallel_lora.TARGETS``),
  part (sorted). A whole LoRA on the token-refiner blocks (``h3_lora.attach_refiner_lora``) is
  added after them. The base stays frozen.
* **Gradients.** The grid makes a fresh gradient leaf of every shard on each call. Each leaf's
  gradient (already rounded once to the adapter dtype, BF16 for the recipe) is added to its
  parameter's ``.grad`` in the order passes run; base-shard gradients are dropped at once. That
  is the arithmetic of the recipe's FSDP2 actor, whose BF16 gradients take each backward's
  reduced gradient in turn. A pass in which a block LoRA shard gets no gradient is refused.
* **Refiner.** The refiner runs replicated, with the provider attention (``strict_boundaries=
  False``), whose backward need not repeat bit for bit across ranks; ``finish_grads`` therefore
  broadcasts global rank 0's refiner gradients, so every rank steps the same replicated tensors.
* **Clip and optimizer.** ``clip_grad_norm_`` is ``clip_grad_norm_exact_`` (integer-binned, the
  same float on every rank) with each replicated tensor counted once: ``parallel_lora.
  lora_counted`` for the blocks, global rank 0 for the refiner. ``make_optimizer`` is AdamW with
  the single-tensor kernels, elementwise, so a shard of the stepped full tensor equals the
  stepped shard and every replica stays equal.
* **Export.** ``export`` writes this rank's shards as ``<dir>/cp<c>/rank<t>.pt`` in the format
  the rollout's ``rlk_h3_load_lora`` installs (one-to-one, rollout TP rank ``t`` takes actor TP
  rank ``t``'s file), and checks that both CP replicas of every TP rank hold the same digests.
  DP replicas of a ``tp=1`` grid can feed rollout replicas of a larger TP size
  (``export(rollout_tp=T)``): every rank holds the whole LoRA and writes the cut of the rollout
  TP rank it shares a GPU with.

``Grid(1, 1)`` with a ``tp=1`` model is the canonical single-GPU run that every grid must equal.

With ``pipeline`` (an ``h3_pipeline.Layout``) the actor is one stage of ``h3-pipeline-v1``: it holds
the LoRA of its stage's blocks under their global indices (the refiner's on the first stage only),
and ``forward_backward_many`` pipelines the passes (serial, GPipe or 1F1B: the same bytes, since
every stage accumulates in pass order). Loss and outputs are on every rank; the clip counts over the
whole pipeline; ``export`` gathers the blocks of every stage to the first one, which writes the
files the rollout already reads.
"""

from __future__ import annotations

import dataclasses
import functools
import math
import os
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from typing import Any, Literal

import torch
import torch.distributed as dist
from torch import nn

from rl_engine.backends.cuda.model_specific.minimax_h3 import parallel_lora as pl
from rl_engine.integrations.engines.rollout.vllm.h3_omni_model import (
    sdpa_backends_enabled,
    tensor_digest,
    tensor_digests,
    torch_default_sdpa,
)
from rl_engine.ops.norm.reproducible import clip_grad_norm_exact_
from rl_engine.validation.models import h3_block as hb
from rl_engine.validation.models import h3_lora
from rl_engine.validation.models import h3_parallel_model as pm
from rl_engine.validation.models import h3_pipeline as pipe
from rl_engine.validation.models import h3_tp
from rl_engine.validation.models.h3_full_model import FullModelTrace

CONTRACT = "h3-grid-train-v1"


def _world(group) -> tuple[int, int]:
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank(group), dist.get_world_size(group)
    return 0, 1


def _as_param(tensor: torch.Tensor, *, requires_grad: bool) -> nn.Parameter:
    """``tensor`` as a parameter over the same storage."""

    if isinstance(tensor, nn.Parameter):
        tensor.requires_grad_(requires_grad)
        return tensor
    return nn.Parameter(tensor.detach(), requires_grad=requires_grad)


def _agree(holders: list[tuple[int, dict[str, str]]]) -> None:
    """Refuse ``(tp_rank, digests)`` of every writer whose CP replicas or refiner LoRA differ."""

    by_tp: dict[int, dict[str, str]] = {}
    refiner: dict[str, str] | None = None
    for tp_rank, digests in holders:
        blocks = {k: v for k, v in digests.items() if not k.startswith("refiner.")}
        ref = {k: v for k, v in digests.items() if k.startswith("refiner.")}
        if by_tp.setdefault(tp_rank, blocks) != blocks:
            raise RuntimeError(f"the CP / DP replicas of TP rank {tp_rank} hold different LoRA")
        if refiner is None:
            refiner = ref
        elif refiner != ref:
            raise RuntimeError("the ranks hold different refiner LoRA")


@dataclasses.dataclass(frozen=True)
class _GradLayout:
    """Where each gradient of one pass lies in the flat buffer the DP replicas exchange: the
    tensors in parameter order, then zeros up to ``dp`` equal chunks, one per replica."""

    active: tuple[int, ...]  # positions in the actor's parameter list, ascending
    dtype: torch.dtype
    counts: tuple[int, ...]  # elements of each
    chunk: int  # elements of one replica's chunk (a multiple of 16)
    dp: int

    @property
    def size(self) -> int:
        return self.chunk * self.dp

    @property
    def used(self) -> int:
        return sum(self.counts)


class H3GridActor:
    """One rank's trainable view of an H3 model whose blocks run on ``grid`` (see module doc)."""

    def __init__(
        self,
        model,
        grid: h3_tp.Grid,
        *,
        sp: bool | Literal["auto"],
        strict_boundaries: bool,
        ops: hb.CandidateOps | None = None,
        group: dist.ProcessGroup | None = None,
        pipeline: pipe.Layout | None = None,
    ):
        """``group`` holds every rank of the grid (default: the whole world; with ``pipeline`` every
        rank of every stage). The canonical ``Grid(1, 1)`` run of each rank passes a group of that
        rank alone. ``pipeline`` makes this rank a stage (``grid`` is then its stage's grid).
        ``sp="auto"`` decides sequence parallelism per sequence: on when every CP rank's rows split
        evenly over the TP ranks, off otherwise (both give the same bytes, ``h3-parallel-v2``); a
        trainer whose packed lengths vary with the prompt can then not be refused by ``sp=True``."""

        if not (isinstance(sp, bool) or sp == "auto"):
            raise ValueError(f"sp must be True, False or 'auto', got {sp!r}")
        if pipeline is not None:
            if sp == "auto":
                raise ValueError("sp='auto' is not supported with a pipeline")
            if pipeline.grid is not grid:
                raise ValueError("grid must be the pipeline layout's grid")
            if pipeline.stage.total != len(model.transformer_blocks):
                raise ValueError(
                    f"the pipeline splits {pipeline.stage.total} blocks, the model has "
                    f"{len(model.transformer_blocks)}"
                )
        self.pipeline = pipeline
        self.stage = None if pipeline is None else pipeline.stage
        if grid.dp > 1:
            if pipeline is not None:
                raise ValueError("a pipeline and data parallelism do not combine")
            if group is None:
                group = grid.group  # the collectives below are this replica's
            elif group is not grid.group:
                raise ValueError("with dp > 1 the group must be the grid's replica group")
        h3_lora.require_refiner_lora_supported(model, strict_boundaries=strict_boundaries)
        self.model, self.grid, self.sp = model, grid, sp
        self.strict_boundaries = strict_boundaries
        self._ops = ops  # resolved on the first pass (the CUDA kernel rows)
        self.group = group
        self.dp, self.dp_rank, self.dp_group = grid.dp, grid.dp_rank, grid.dp_group
        # The rollout replica this rank's export feeds (``cp<replica>/``): one per (DP, CP) pair.
        self.replica = grid.dp_rank * grid.cp + grid.cp_rank
        self.rank, self.world = _world(group)
        self.names: list[str] = []  # lora_digests keys, in parameter order
        self._params: list[nn.Parameter] = []
        self._by_leaf: dict[tuple[int, str], nn.Parameter] = {}
        self._counted: dict[int, bool] = {}
        self._refiner: list[nn.Parameter] = []
        self.scale: float | None = None
        for index, block in enumerate(model.transformer_blocks):
            lora = block.__dict__.get(pm.LORA_ATTR)
            if self.stage is not None and not self.stage.owns_block(index):
                if lora is not None:
                    raise ValueError(f"block {index} holds a LoRA but is on another stage")
                continue
            if lora is None:
                raise ValueError(f"block {index} holds no LoRA: attach or install one first")
            if (lora["tp"], lora["tp_rank"]) != (grid.tp, grid.tp_rank):
                raise ValueError(
                    f"block {index} holds the LoRA of tp={lora['tp']} rank {lora['tp_rank']}, "
                    f"the grid is tp={grid.tp} rank {grid.tp_rank}"
                )
            self._check_scale(lora["scale"])
            for target in pl.TARGETS:
                parts = lora["tensors"][target]
                for part in sorted(parts):
                    p = parts[part] = _as_param(parts[part], requires_grad=False)
                    self._add(f"{index}.{target}.{part}", p)
                    self._by_leaf[(index, f"lora.{target}.{part}")] = p
                    self._counted[id(p)] = pl.lora_counted(target, part, grid.tp_rank, grid.cp_rank)
        refiners = h3_lora.refiner_blocks(model)
        bare = [i for i, b in enumerate(refiners) if h3_lora.REFINER_ATTR not in b.__dict__]
        if self.stage is not None and not self.stage.first and len(bare) < len(refiners):
            raise ValueError("a refiner block holds a LoRA but the refiner is on the first stage")
        if 0 < len(bare) < len(refiners):  # state and names index the refiner blocks by position
            raise ValueError(f"refiner blocks {bare} hold no LoRA, the others do")
        for index, block in enumerate(refiners):
            lora = block.__dict__.get(h3_lora.REFINER_ATTR)
            if lora is None:
                continue
            self._check_scale(lora["scale"])
            for target in pl.TARGETS:
                parts = lora["tensors"][target]
                for part in sorted(parts):
                    p = parts[part] = _as_param(parts[part], requires_grad=True)
                    self._add(f"refiner.{index}.{target}.{part}", p)
                    self._refiner.append(p)
                    self._counted[id(p)] = self.rank == 0
        self._received: set[tuple[int, str]] = set()
        self._sunk: Counter[tuple[int, str]] = Counter()
        # Data parallelism: a deferred pass records its gradient contributions here, in the order
        # they arrive, instead of adding them; ``exchange`` replays every replica's in pass order.
        self._capture: list[tuple[tuple[Any, ...], torch.Tensor]] | None = None
        self._pending: list[tuple[int, list[tuple[tuple[Any, ...], torch.Tensor]]]] = []
        # The accumulation in progress: this replica's chunk of the flat gradient (``exchange``),
        # until ``gather_grads`` hands every replica the whole of it.
        self._where = {id(p): i for i, p in enumerate(self._params)}
        self._layout: _GradLayout | None = None
        self._acc: torch.Tensor | None = None
        if self.dp > 1:
            for i, p in enumerate(self._refiner):
                p.register_hook(functools.partial(self._refiner_hook, i))
        self._runner: pipe.Pipeline | None = None
        if pipeline is not None:
            self._runner = pipe.Pipeline(
                model, pipeline, sp=sp is True, strict_boundaries=strict_boundaries, ops=ops
            )

    @property
    def ops(self) -> hb.CandidateOps:
        if self._runner is not None:
            return self._runner.ops
        if self._ops is None:
            self._ops = hb.CandidateOps()
        return self._ops

    def _check_scale(self, scale: float) -> None:
        if self.scale is not None and scale != self.scale:
            raise ValueError(f"LoRA scales differ across blocks: {self.scale} and {scale}")
        self.scale = scale

    def _add(self, name: str, p: nn.Parameter) -> None:
        self.names.append(name)
        self._params.append(p)

    # --- passes -------------------------------------------------------------------------------

    def parameters(self) -> list[nn.Parameter]:
        """Every trainable tensor of this rank, in the fixed order of ``names``."""

        return list(self._params)

    def counted(self, p: torch.Tensor) -> bool:
        """Whether this rank counts ``p`` in the global gradient norm."""

        return self._counted[id(p)]

    @staticmethod
    def _accumulate(p: nn.Parameter, grad: torch.Tensor) -> None:
        """``p.grad += grad``, the first time a copy: every gradient takes this one path."""

        if p.grad is None:
            p.grad = grad.contiguous().clone()
        else:
            p.grad.add_(grad)

    def _sink(self, index: int, name: str, grad: torch.Tensor) -> None:
        p = self._by_leaf.get((index, name))
        if p is None:
            return  # a frozen base shard
        if grad.dtype != p.dtype:
            raise TypeError(f"{index}.{name}: gradient {grad.dtype} for a {p.dtype} shard")
        if self._capture is not None:  # ours alone: the hook took it from the leaf
            self._capture.append((("block", index, name), grad))
        else:
            self._accumulate(p, grad)
        self._received.add((index, name))  # distinct shards: a shard may sink more than once
        self._sunk[(index, name)] += 1

    def _refiner_hook(self, i: int, grad: torch.Tensor) -> None:
        """Every contribution autograd is about to add to refiner tensor ``i`` (DP actors only):
        recorded during a deferred pass, whose own accumulation is then discarded."""

        if self._capture is not None:
            self._capture.append((("refiner", i), grad.detach().contiguous().clone()))

    def _trainable(self, index: int, name: str) -> bool:
        return (index, name) in self._by_leaf

    def _configure(self, state) -> None:
        """Gradients go to the LoRA parameters (``_sink``); only their shards are gradient
        leaves, so the frozen base's weight gradients are not computed at all."""

        state.grad_sink = self._sink
        state.trainable = self._trainable

    def _execution(self):
        return pm.parallel_model_execution(
            self.model,
            self.grid,
            sp=self.sp,
            trace=FullModelTrace(),
            ops=self.ops,
            strict_boundaries=self.strict_boundaries,
            rows_through=True,
        )

    def forward(self, inputs: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        """A forward-only pass (the old log-prob replay): ``(video, audio)``, the same on every
        rank."""

        if self._runner is not None:
            with torch.no_grad(), torch_default_sdpa():
                return self._runner.run([inputs], trace=FullModelTrace())[0][0]
        with torch.no_grad(), torch_default_sdpa(), self._execution():
            return self.model(**inputs)

    def forward_backward(
        self,
        inputs: dict[str, Any],
        loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        *,
        defer: int | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """One pass: ``loss = loss_fn(video, audio)`` (already divided by the accumulation count),
        its backward, and each LoRA gradient added to its parameter. Returns the detached loss
        and outputs.

        ``defer=n`` (data parallelism): this is global pass ``n`` of the accumulation; its gradient
        contributions are kept, not added, until ``exchange`` adds every replica's passes in pass
        order. A DP actor's passes must be deferred."""

        if defer is not None:
            if self._runner is not None:
                raise ValueError("a pipeline does not defer passes")
            if any(n == defer for n, _ in self._pending):
                raise ValueError(f"pass {defer} is already pending")
            stash = [p.grad for p in self._refiner]
            for p in self._refiner:
                p.grad = None
            self._capture = []
            try:
                loss, out = self._pass(inputs, loss_fn)
                self._pending.append((defer, self._capture))
            finally:
                self._capture = None
                for p, g in zip(self._refiner, stash):  # autograd's own accumulation is dropped
                    p.grad = g
            return loss, out
        if self.dp > 1:
            raise RuntimeError("a DP actor's passes are deferred (defer=n, then exchange)")
        return self._pass(inputs, loss_fn)

    def _positions(self, entries) -> list[tuple[int, int]]:
        """``(position in the parameter list, index in entries)`` of a deferred pass's
        contributions, in parameter order."""

        found = []
        for i, (key, _) in enumerate(entries):
            p = self._refiner[key[1]] if key[0] == "refiner" else self._by_leaf[(key[1], key[2])]
            found.append((self._where[id(p)], i))
        return sorted(found)

    def _grad_layout(self, active: tuple[int, ...]) -> _GradLayout:
        """The flat layout of the gradients of the tensors at ``active``."""

        params = [self._params[i] for i in active]
        dtypes = {p.dtype for p in params}
        if len(dtypes) != 1:
            held = sorted(str(d) for d in dtypes)
            raise TypeError(f"the DP exchange adds tensors of one dtype, the LoRA holds {held}")
        counts = tuple(p.numel() for p in params)
        chunk = -(-sum(counts) // (self.dp * 16)) * 16
        return _GradLayout(active, dtypes.pop(), counts, chunk, self.dp)

    def _layout_of(self, active: tuple[int, ...]) -> _GradLayout:
        """The layout of the accumulation in progress, which must reach ``active``; a new one
        when none is in progress."""

        if self._layout is None or self._layout.active != active:
            if self._acc is not None:
                self._acc = None
                raise RuntimeError("the passes of one accumulation reached different LoRA tensors")
            self._layout = self._grad_layout(active)
        return self._layout

    def _flatten(self, entries, order, layout: _GradLayout) -> torch.Tensor:
        """One deferred pass's contributions as one tensor of ``layout``."""

        parts = []
        for (position, i), count in zip(order, layout.counts):
            grad = entries[i][1]
            if grad.dtype != layout.dtype or grad.numel() != count:
                raise TypeError(
                    f"{self.names[position]}: a {grad.dtype} gradient of {grad.numel()} elements "
                    f"for {count} of {layout.dtype}"
                )
            parts.append(grad.reshape(-1))
        if layout.size > layout.used:
            parts.append(parts[0].new_zeros(layout.size - layout.used))
        return torch.cat(parts)

    def exchange(self) -> int:
        """Collective over the DP replicas: every pending pass of every replica joins the
        accumulation in global pass order, exactly as one replica running all the passes in that
        order would add them. Returns the number of passes added. A no-op at ``dp=1``.

        One pass's gradients are one flat buffer in parameter order, cut into ``dp`` equal chunks;
        replica ``r`` owns chunk ``r``. Each replica sends every owner its chunk of the passes it
        ran, and the owner adds the chunks it gets in pass order (the first one is copied): the
        element-wise additions of ``_accumulate``, each element on one replica only. So a round
        moves one gradient per rank whatever ``dp`` is. The parameters' ``.grad`` are set by
        ``gather_grads`` (``finish_grads`` calls it), not here.

        Every pass of one accumulation must give each tensor it reaches exactly one gradient and
        reach the same tensors; anything else is refused on every replica.
        """

        if self.dp == 1:
            if self._pending:
                raise RuntimeError("deferred passes on a dp=1 actor")
            return 0
        mine, self._pending = self._pending, []
        # A replica that cannot send still joins the collectives, so that every replica learns of
        # it and raises, instead of the others waiting for a rank that left.
        error, active, flats = None, None, []
        try:
            for n, entries in mine:
                order = self._positions(entries)
                reached = tuple(position for position, _ in order)
                if len(set(reached)) != len(reached):
                    raise RuntimeError(f"pass {n} gave a LoRA tensor more than one gradient")
                if active is not None and reached != active:
                    raise RuntimeError(f"pass {n} reached other LoRA tensors than the pass before")
                active = reached
                if any(self._params[i].grad is not None for i in active):
                    raise RuntimeError("zero_grad before the passes of a new accumulation")
                flats.append(self._flatten(entries, order, self._layout_of(active)))
        except (RuntimeError, TypeError) as exc:  # reported to every replica, then raised there
            error = f"{type(exc).__name__}: {exc}"
        whole = active is not None and len(active) == len(self._params)
        head = ([n for n, _ in mine], "all" if whole else active, error)
        heads: list[Any] = [None] * self.dp
        dist.all_gather_object(heads, head, group=self.dp_group)
        failed = [(r, err) for r, (_, _, err) in enumerate(heads) if err is not None]
        if failed:
            self._acc = None
            raise RuntimeError(f"the gradient exchange failed on replicas {failed}")
        numbers = [n for ran, _, _ in heads for n in ran]
        if len(set(numbers)) != len(numbers):
            twice = sorted(n for n, k in Counter(numbers).items() if k > 1)
            raise RuntimeError(f"passes {twice} ran on more than one replica")
        if not numbers:
            return 0
        everything = tuple(range(len(self._params)))
        reached_by = {everything if got == "all" else got for ran, got, _ in heads if ran}
        if len(reached_by) != 1:
            self._acc = None
            raise RuntimeError("the replicas' passes reached different LoRA tensors")
        layout = self._layout_of(reached_by.pop())  # also on a replica without a pass this round
        device, width = self._params[0].device, layout.chunk * layout.dtype.itemsize
        if len(flats) == 1:
            send = flats[0]
        elif flats:  # chunk-major: every owner's chunks of this replica's passes, in pass order
            send = torch.stack(flats).view(len(flats), self.dp, layout.chunk).transpose(0, 1)
            send = send.contiguous().view(-1)
        else:
            send = torch.empty(0, dtype=layout.dtype, device=device)
        got = torch.empty(len(numbers) * layout.chunk, dtype=layout.dtype, device=device)
        dist.all_to_all_single(
            got.view(torch.uint8),
            send.view(torch.uint8),
            output_split_sizes=[len(ran) * width for ran, _, _ in heads],
            input_split_sizes=[len(flats) * width] * self.dp,
            group=self.dp_group,
        )
        chunks = dict(zip(numbers, got.view(len(numbers), layout.chunk)))
        for n in sorted(chunks):
            if self._acc is None:
                self._acc = chunks[n].clone()
            else:
                self._acc.add_(chunks[n])
        return len(numbers)

    def gather_grads(self) -> None:
        """Collective over the DP replicas: every replica takes the accumulated gradient of the
        passes ``exchange`` added (each owner's chunk) as its parameters' ``.grad``. A no-op without
        such passes, and at ``dp=1``."""

        if self._acc is None:
            return
        layout, acc, self._acc = self._layout, self._acc, None
        assert layout is not None
        whole = torch.empty(layout.size, dtype=layout.dtype, device=acc.device)
        dist.all_gather_into_tensor(
            whole.view(torch.uint8), acc.view(torch.uint8), group=self.dp_group
        )
        offset = 0
        for position, count in zip(layout.active, layout.counts):
            p = self._params[position]
            p.grad = whole[offset : offset + count].view(p.shape)
            offset += count

    def _pass(self, inputs, loss_fn):
        if self._runner is not None:
            losses, outputs = self.forward_backward_many(
                [inputs], lambda _, video, audio: loss_fn(video, audio), schedule="serial"
            )
            return losses[0], outputs[0]
        self._received = set()
        with torch_default_sdpa(), self._execution() as state:
            self._configure(state)
            video, audio = self.model(**inputs)
            loss = loss_fn(video, audio)
            if loss.dim() != 0:
                raise ValueError("loss_fn must return a scalar")
            loss.backward()
        if len(self._received) != len(self._by_leaf):
            raise RuntimeError(
                f"{len(self._received)} of {len(self._by_leaf)} block LoRA shards got a gradient"
            )
        return loss.detach(), (video.detach(), audio.detach())

    def forward_backward_many(
        self,
        passes: Sequence[dict[str, Any]],
        loss_fn: Callable[[int, torch.Tensor, torch.Tensor], torch.Tensor],
        *,
        schedule: str = "1f1b",
    ) -> tuple[list[torch.Tensor], list[tuple[torch.Tensor, torch.Tensor]]]:
        """``forward_backward`` of every pass, in pass order: the losses and the outputs.

        ``loss_fn(n, video, audio)`` is pass ``n``'s loss, already divided by the accumulation
        count. On a pipeline the passes are interleaved by ``schedule`` (one of
        ``h3_pipeline.SCHEDULES``) and ``loss_fn`` runs on the last stage only; without one they run
        one after the other. With ``dp > 1`` the replicas split them (``_forward_backward_dp``) and
        the gradients are the bytes one replica running them all in order would hold.
        """

        if self._runner is None and self.dp > 1:
            return self._forward_backward_dp(passes, loss_fn)
        if self._runner is None:
            losses, outputs = [], []
            for n, inputs in enumerate(passes):
                loss, out = self.forward_backward(inputs, functools.partial(loss_fn, n))
                losses.append(loss)
                outputs.append(out)
            return losses, outputs
        self._sunk = Counter()
        with torch_default_sdpa():
            outputs, losses = self._runner.run(
                passes,
                loss_fn,
                trace=FullModelTrace(),
                schedule=schedule,
                configure=self._configure,
            )
        short = sorted(k for k in self._by_leaf if self._sunk[k] < len(passes))
        # every rank must learn of it: the clip and the export that follow are collectives
        missing = {r: n for r, n in enumerate(self._everyone(len(short))) if n}
        if missing:
            raise RuntimeError(
                f"block LoRA shards without a gradient in every pass, per rank: {missing}"
                + (f" (here e.g. {short[:3]})" if short else "")
            )
        return losses, outputs

    def _forward_backward_dp(self, passes, loss_fn):
        """``forward_backward_many`` on ``dp`` replicas: replica ``r`` runs passes
        ``r, r + dp, ...``; after each round of ``dp`` passes ``exchange`` adds them in pass order.
        Every replica returns every pass's loss and outputs (gathered from the replica that ran
        it)."""

        local: dict[int, tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]] = {}
        for first in range(0, len(passes), self.dp):
            n = first + self.dp_rank
            if n < len(passes):
                local[n] = self.forward_backward(passes[n], functools.partial(loss_fn, n), defer=n)
            self.exchange()
        self.gather_grads()
        device = self._params[0].device
        cpu = {n: (loss.cpu(), tuple(t.cpu() for t in out)) for n, (loss, out) in local.items()}
        everyone: list[Any] = [None] * self.dp
        dist.all_gather_object(everyone, cpu, group=self.dp_group)
        merged = {n: v for got in everyone for n, v in got.items()}
        if sorted(merged) != list(range(len(passes))):
            raise RuntimeError(f"the replicas ran passes {sorted(merged)} of {len(passes)}")
        losses = [merged[n][0].to(device) for n in range(len(passes))]
        outputs = [tuple(t.to(device) for t in merged[n][1]) for n in range(len(passes))]
        return losses, outputs

    def _everyone(self, value: Any) -> list[Any]:
        """``value`` of every rank of the group."""

        if self.world == 1:
            return [value]
        out: list[Any] = [None] * self.world
        dist.all_gather_object(out, value, group=self.group)
        return out

    def finish_grads(self) -> None:
        """Before the clip: every rank takes global rank 0's refiner gradients (see module doc).

        On a pipeline only the first stage holds the refiner, so only its ranks exchange anything.
        """

        self.gather_grads()
        group, world = self.group, self.world
        if self.pipeline is not None:
            group, world = self.pipeline.grid.group, self.pipeline.stage_size
        if world > 1 and self._refiner:
            src = dist.get_global_rank(group, 0) if group is not None else 0
            # every rank must enter the same broadcasts: agree first on which refiner tensors
            # have a gradient, and refuse a disagreement instead of hanging in a collective
            device = self._refiner[0].device
            has = torch.tensor(
                [p.grad is not None for p in self._refiner], dtype=torch.int32, device=device
            )
            low, high = has.clone(), has.clone()
            dist.all_reduce(low, op=dist.ReduceOp.MIN, group=group)
            dist.all_reduce(high, op=dist.ReduceOp.MAX, group=group)
            if not torch.equal(low, high):
                split = [i for i, (a, b) in enumerate(zip(low.tolist(), high.tolist())) if a != b]
                raise RuntimeError(
                    f"refiner LoRA tensors {split} have a gradient on some ranks only"
                )
            for p, present in zip(self._refiner, has.tolist()):
                if present:
                    dist.broadcast(p.grad, src=src, group=group)

    def clip_grad_norm_(self, max_norm: float) -> float:
        """The exact global gradient norm, the same float on every rank; gradients are scaled to
        ``max_norm`` like ``torch.nn.utils.clip_grad_norm_``. A non-finite norm is returned with
        the gradients unchanged (skip the step)."""

        return clip_grad_norm_exact_(self._params, max_norm, counted=self.counted, group=self.group)

    def zero_grad(self) -> None:
        self._acc = None
        for p in self._params:
            p.grad = None

    # --- state ---------------------------------------------------------------------------------

    def digests(self) -> dict[str, str]:
        """SHA-256 of every LoRA tensor this rank holds (``h3_lora.lora_digests``)."""

        return h3_lora.lora_digests(self.model)

    def lora_state(self, cut: tuple[int, int] | None = None) -> dict[str, Any]:
        """This rank's LoRA on the CPU, in the rollout's file format (on a pipeline: its stage's
        blocks, starting at ``first_block``).

        ``cut = (tp, tp_rank)`` (a ``tp=1`` actor only) gives that TP rank's cut of the block
        LoRA instead (``parallel_lora.reshard_lora``; the refiner's stays whole), with its own
        digests: the file of a rollout replica whose TP size is not the actor's."""

        def cpu(t: torch.Tensor) -> torch.Tensor:
            return t.detach().to("cpu", copy=True)

        if cut is not None and (self.grid.tp != 1 or self.stage is not None):
            raise ValueError("only a tp=1 actor without a pipeline holds every cut of its LoRA")

        def held(target: str, parts: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
            return parts if cut is None else pl.reshard_lora(target, parts, *cut)

        shards = [
            {
                t: {p: cpu(v) for p, v in held(t, parts).items()}
                for t, parts in b.__dict__[pm.LORA_ATTR]["tensors"].items()
            }
            for i, b in enumerate(self.model.transformer_blocks)
            if self.stage is None or self.stage.owns_block(i)
        ]
        refiner = [
            {t: {p: cpu(v) for p, v in parts.items()} for t, parts in lo["tensors"].items()}
            for lo in (
                b.__dict__.get(h3_lora.REFINER_ATTR) for b in h3_lora.refiner_blocks(self.model)
            )
            if lo is not None
        ]
        digests = self.digests()
        if cut is not None:  # the cut tensors' digests; the refiner's are the held ones
            digests = {k: v for k, v in digests.items() if k.startswith("refiner.")}
            named = {
                f"{index}.{target}.{part}": t
                for index, by_target in enumerate(shards)
                for target, parts in by_target.items()
                for part, t in parts.items()
            }
            digests.update(zip(named, tensor_digests(list(named.values()))))
        tp, tp_rank = (self.grid.tp, self.grid.tp_rank) if cut is None else cut
        state: dict[str, Any] = {
            "tp": tp,
            "tp_rank": tp_rank,
            "shards": shards,
            "digests": digests,
            # alpha / r: the rollout's rlk_h3_load_lora refuses a file whose scale is not the one
            # it is asked to apply (the digests cover the tensors only)
            "scale": self.scale,
        }
        if refiner:
            state["refiner"] = refiner
        if self.stage is not None:
            state["first_block"] = self.stage.lo
        return state

    def load_lora_state(self, state: dict[str, Any]) -> None:
        """Copy a saved ``lora_state`` of this rank into the parameters in place (resume)."""

        mine = (self.grid.tp, self.grid.tp_rank)
        if (state.get("tp"), state.get("tp_rank")) != mine or set(state["digests"]) != set(
            self.names
        ):
            raise ValueError(
                f"the saved LoRA is tp={state.get('tp')} rank {state.get('tp_rank')}'s, "
                f"this rank is tp={mine[0]} rank {mine[1]}"
            )
        if "scale" in state and state["scale"] != self.scale:
            raise ValueError(f"the saved LoRA has scale {state['scale']}, this actor {self.scale}")
        sources: dict[str, torch.Tensor] = {}
        for index, parts_by_target in enumerate(state["shards"], state.get("first_block", 0)):
            for target, parts in parts_by_target.items():
                for part, t in parts.items():
                    sources[f"{index}.{target}.{part}"] = t
        for index, parts_by_target in enumerate(state.get("refiner", [])):
            for target, parts in parts_by_target.items():
                for part, t in parts.items():
                    sources[f"refiner.{index}.{target}.{part}"] = t
        for name, p in zip(self.names, self._params):
            src = sources[name]
            if src.shape != p.shape or src.dtype != p.dtype:
                raise ValueError(
                    f"{name}: saved {tuple(src.shape)} {src.dtype}, held {tuple(p.shape)} {p.dtype}"
                )
            with torch.no_grad():
                p.copy_(src)
        if self.digests() != state["digests"]:
            raise RuntimeError("the LoRA after loading differs from the saved digests")

    def rollout_position(self, rollout_tp: int | None = None) -> tuple[int, int, int]:
        """``(tp, replica, tp_rank)`` of the rollout replica this rank's export feeds.

        By default the rollout runs the actor's TP size: one replica per (DP replica, CP rank).
        With another ``rollout_tp`` (DP replicas of a ``tp=1`` grid only, ``dp`` a multiple of
        it), ``rollout_tp`` consecutive actor replicas feed one rollout replica, each the TP rank
        it shares a GPU with: actor replica ``d`` is rank ``d % rollout_tp`` of rollout replica
        ``d // rollout_tp``."""

        if rollout_tp is None or rollout_tp == self.grid.tp:
            return self.grid.tp, self.replica, self.grid.tp_rank
        if self.grid.tp != 1 or self.grid.cp != 1 or self.pipeline is not None:
            raise ValueError(
                f"rollout TP {rollout_tp} differs from the actor's TP {self.grid.tp}: only DP "
                "replicas of a tp=1, cp=1 grid hold every cut of the LoRA"
            )
        if rollout_tp < 1 or self.dp % rollout_tp:
            raise ValueError(
                f"{self.dp} actor replicas do not fill rollout replicas of TP {rollout_tp}"
            )
        return rollout_tp, self.dp_rank // rollout_tp, self.dp_rank % rollout_tp

    def export(self, directory: str, *, rollout_tp: int | None = None) -> dict[str, Any]:
        """Write this rank's LoRA to ``<directory>/cp<c>/rank<t>.pt`` (atomically) and check that
        every TP rank's CP (and DP) replicas hold the same digests and every rank the same refiner
        LoRA. ``rollout_tp``: the rollout replicas' TP size when it is not the actor's
        (``rollout_position``); the file then holds that TP rank's cut.

        The rollout engine fed by CP group ``c`` loads ``<directory>/cp<c>/rank{rank}.pt``; with
        ``dp > 1`` there is one such group per (DP replica, CP rank), ``c = dp_rank * cp + cp_rank``
        (``self.replica``). On a pipeline the first stage writes the files of all blocks
        (``_export_pipeline``).
        """

        tp, replica, tp_rank = self.rollout_position(rollout_tp)
        if self.pipeline is not None and self.pipeline.stage.pp > 1:
            return self._export_pipeline(directory)
        cut = None if tp == self.grid.tp else (tp, tp_rank)
        folder = os.path.join(directory, f"cp{replica}")
        path = os.path.join(folder, f"rank{tp_rank}.pt")
        # A rank whose write fails still joins the gather below, so every rank learns of it and
        # raises, instead of the others waiting in the collective for a rank that left.
        error = None
        try:
            state = self.lora_state(cut)
            os.makedirs(folder, exist_ok=True)
            torch.save(state, path + ".tmp")
            os.replace(path + ".tmp", path)
            digests_here = state["digests"]
        except Exception as exc:  # reported to every rank, then raised there
            error = f"{type(exc).__name__}: {exc}"
            digests_here = {}
        mine = (tp_rank, digests_here, error)
        everyone: list[Any] = [mine]
        # with DP the agreement spans every replica: the whole world
        group, world = (None, dist.get_world_size()) if self.dp > 1 else (self.group, self.world)
        if world > 1:
            everyone = [None] * world
            dist.all_gather_object(everyone, mine, group=group)
        failed = [(rank, err) for rank, (_, _, err) in enumerate(everyone) if err is not None]
        if failed:
            raise RuntimeError(f"the LoRA export failed on ranks {failed}")
        _agree([(tp_rank, digests) for tp_rank, digests, _ in everyone])
        return {
            "path": path,
            "rollout_source": os.path.join(folder, "rank{rank}.pt"),
            "digests": digests_here,
            "scale": self.scale,
        }

    # --- the export of a pipeline ---------------------------------------------------------------

    def _gather_stages(self, state: dict[str, Any]) -> list[dict[str, Any]] | None:
        """Every stage's ``lora_state`` of this ``(cp, tp)`` column, on the first stage's rank.

        The tensors travel as one buffer of bytes per stage (exact copies); the receiver cuts it by
        the sender's names, shapes and dtypes. ``None`` on the other stages.
        """

        assert self.pipeline is not None
        layout = self.pipeline
        flat = [
            (index, target, part, t)
            for index, by_target in enumerate(state["shards"])
            for target, parts in by_target.items()
            for part, t in parts.items()
        ]
        head = {k: v for k, v in state.items() if k not in ("shards", "refiner")}
        head["blocks"] = len(state["shards"])
        head["tensors"] = [(i, g, p, tuple(t.shape), t.dtype) for i, g, p, t in flat]
        heads: list[Any] = [None] * layout.stage.pp
        dist.all_gather_object(heads, head, group=layout.column)
        ranks, device = layout.column_ranks(), self._params[0].device
        if not layout.stage.first:
            buffer = torch.cat([t.contiguous().view(torch.uint8).reshape(-1) for *_, t in flat])
            dist.send(buffer.to(device), dst=ranks[0], group=layout.column)
            return None
        states = [state]
        for s in range(1, layout.stage.pp):
            sizes = [
                math.prod(shape) * torch.empty(0, dtype=dtype).element_size()
                for *_, shape, dtype in heads[s]["tensors"]
            ]
            buffer = torch.empty(sum(sizes), dtype=torch.uint8, device=device)
            dist.recv(buffer, src=ranks[s], group=layout.column)
            buffer, offset = buffer.cpu(), 0
            shards: list[dict[str, dict[str, torch.Tensor]]] = [
                {} for _ in range(heads[s]["blocks"])
            ]
            for (index, target, part, shape, dtype), size in zip(heads[s]["tensors"], sizes):
                piece = buffer[offset : offset + size].clone()
                shards[index].setdefault(target, {})[part] = piece.view(dtype).view(shape)
                offset += size
            states.append({**heads[s], "shards": shards})
        return states

    @staticmethod
    def merge_stages(states: Sequence[dict[str, Any]], total: int) -> dict[str, Any]:
        """The rollout's file from the stages' states: every block once, in order, one refiner.

        Refuses stages of another ``(tp, tp_rank)`` or scale, a gap or an overlap of blocks, a
        refiner outside the first stage, and tensors whose digests are not the sender's.
        """

        first = states[0]
        shards: list[dict[str, dict[str, torch.Tensor]]] = []
        digests: dict[str, str] = {}
        for s, state in enumerate(states):
            if (state["tp"], state["tp_rank"], state["scale"]) != (
                first["tp"],
                first["tp_rank"],
                first["scale"],
            ):
                raise ValueError(f"stage {s} holds another rank's LoRA or scale")
            if state["first_block"] != len(shards):
                raise ValueError(
                    f"stage {s} starts at block {state['first_block']}, expected {len(shards)}"
                )
            if s and "refiner" in state:
                raise ValueError(f"stage {s} holds a refiner LoRA")
            for index, by_target in enumerate(state["shards"], state["first_block"]):
                for target, parts in by_target.items():
                    for part, t in parts.items():
                        name = f"{index}.{target}.{part}"
                        digests[name] = tensor_digest(t)
                        if digests[name] != state["digests"].get(name):
                            raise ValueError(f"{name} arrived changed from stage {s}")
            for name, value in state["digests"].items():
                if name.startswith("refiner."):
                    digests[name] = value
                elif name not in digests:
                    raise ValueError(f"stage {s} reports {name} but sent no such tensor")
            shards += state["shards"]
        if len(shards) != total:
            raise ValueError(f"the stages hold {len(shards)} blocks of {total}")
        out: dict[str, Any] = {
            "tp": first["tp"],
            "tp_rank": first["tp_rank"],
            "shards": shards,
            "digests": digests,
            "scale": first["scale"],
        }
        if "refiner" in first:
            out["refiner"] = first["refiner"]
        return out

    def _export_pipeline(self, directory: str) -> dict[str, Any]:
        """``export`` of a pipeline: merge on the first stage, write beside, agree, then replace.

        No file is replaced before every rank knows that every file was written, read back with the
        right digests, and that the CP replicas and the refiner LoRA agree. The replacement itself
        is one rename per file: a rank that fails there makes every rank raise, with the files of
        the other ranks already replaced.
        """

        assert self.pipeline is not None
        folder = os.path.join(directory, f"cp{self.grid.cp_rank}")
        path = os.path.join(folder, f"rank{self.grid.tp_rank}.pt")
        error, merged = None, None
        state = self.lora_state()
        states = self._gather_stages(state)
        try:
            if states is not None:
                merged = self.merge_stages(states, self.pipeline.stage.total)
                os.makedirs(folder, exist_ok=True)
                torch.save(merged, path + ".tmp")
                back = torch.load(path + ".tmp", weights_only=True)
                if back["digests"] != merged["digests"] or len(back["shards"]) != len(
                    merged["shards"]
                ):
                    raise RuntimeError("the written file does not read back")
        except Exception as exc:  # reported to every rank, then raised there
            error = f"{type(exc).__name__}: {exc}"
        digests = None if merged is None or error else merged["digests"]
        everyone = self._everyone((self.grid.tp_rank, self.grid.cp_rank, digests, error))
        failed = [(rank, e) for rank, (*_, e) in enumerate(everyone) if e is not None]
        if failed:
            raise RuntimeError(f"the LoRA export failed on ranks {failed}")
        _agree([(t, d) for t, _, d, _ in everyone if d is not None])
        try:
            if merged is not None:
                os.replace(path + ".tmp", path)
        except OSError as exc:
            error = f"{type(exc).__name__}: {exc}"
        failed = [(rank, e) for rank, e in enumerate(self._everyone(error)) if e is not None]
        if failed:
            raise RuntimeError(f"the LoRA export failed on ranks {failed}")
        mine = next(
            d
            for t, c, d, _ in everyone
            if d is not None and (t, c) == (self.grid.tp_rank, self.grid.cp_rank)
        )
        return {
            "path": path,
            "rollout_source": os.path.join(folder, "rank{rank}.pt"),
            "digests": mine,
            "scale": self.scale,
        }

    def checkpoint_state(self, optimizer: torch.optim.Optimizer | None = None) -> dict[str, Any]:
        """This rank's LoRA, optimizer and RNG state (the engine saves one file per rank)."""

        out: dict[str, Any] = {
            "contract": CONTRACT,
            "grid": (self.grid.tp, self.grid.cp, self.grid.tp_rank, self.grid.cp_rank),
            "lora": self.lora_state(),
            "rng": {
                "cpu": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
            },
        }
        if optimizer is not None:
            out["optimizer"] = optimizer.state_dict()
        if self.stage is not None:
            out["stage"] = self._stage_key()
        return out

    def _stage_key(self) -> tuple[int, int, int, int] | None:
        """``(pp, pp_rank, lo, hi)``, or ``None`` without a pipeline."""

        s = self.stage
        return None if s is None else (s.pp, s.pp_rank, s.lo, s.hi)

    def load_checkpoint_state(
        self, state: dict[str, Any], optimizer: torch.optim.Optimizer | None = None
    ) -> None:
        grid = (self.grid.tp, self.grid.cp, self.grid.tp_rank, self.grid.cp_rank)
        if state.get("contract") != CONTRACT or tuple(state["grid"]) != grid:
            raise ValueError(
                f"checkpoint of {state.get('contract')} {state.get('grid')}, not {grid}"
            )
        saved = state.get("stage")  # absent without a pipeline
        if (None if saved is None else tuple(saved)) != self._stage_key():
            raise ValueError(f"checkpoint of pipeline stage {saved}, not {self._stage_key()}")
        self.load_lora_state(state["lora"])
        if optimizer is not None:
            optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"]["cpu"])
        if state["rng"]["cuda"] is not None:
            torch.cuda.set_rng_state(state["rng"]["cuda"])

    def readback(self) -> dict[str, Any]:
        """What this actor runs, for the per-step evidence."""

        return {
            "contract": CONTRACT,
            "parallel_lora": pl.GEMMS[self.grid.lora_gemm],
            "parallel_model": pm.CONTRACT,
            "grid": pm.grid_readback(self.grid, sp=self.sp, ops=self.ops),
            "strict_boundaries": self.strict_boundaries,
            "lora_tensors": len(self._params),
            "refiner_lora_tensors": len(self._refiner),
            "lora_scale": self.scale,
            **({} if self.dp == 1 else {"dp": self.dp, "dp_rank": self.dp_rank}),
            "sdpa_backends_outside_the_call": sdpa_backends_enabled(),
            **({} if self._runner is None else {"pipeline": self._runner.readback()}),
        }


def make_optimizer(
    params: Iterable[nn.Parameter],
    *,
    lr: float,
    weight_decay: float,
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
) -> torch.optim.AdamW:
    """AdamW with the single-tensor (elementwise) kernels; states take the parameters' dtype."""

    return torch.optim.AdamW(
        list(params),
        lr=lr,
        betas=betas,
        eps=eps,
        weight_decay=weight_decay,
        foreach=False,
        fused=False,
    )
