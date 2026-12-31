# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""LoRA and selected full-parameter gradients of MiniMax-H3-Image on H3 grids (RFC #738
``h3_image_lora_gradient_gate``, ``h3-image-grad-v1``).

One training step at denoising step ``k``: the strict image transformer runs the step's inputs
with PDD head ``k`` on an H3 TP / CP grid (``h3_image_parallel.ParallelImageTransformer`` with
``GridTraining``), the loss is ``<velocity, upstream>`` and every requested gradient comes back.
What can train (``TrainSpec``):

* **LoRA** on the six targets of every image block (the verl-omni H3 recipe: ``r = 64``,
  ``alpha = 128``, ``A`` normal with std ``1 / r``, ``B`` zero or normal), drawn per block from
  a seed (``h3_lora.make_block_lora``) and cut per TP rank (``h3-parallel-lora-v2``);
* the **projection shards** of selected blocks (Q, K, V, O, FFN hidden / gate / down);
* the step's **PDD head** (weight, bias), the replicated **boundary** (``proj_in``, the text
  projection and token refiner) and the **inputs** (``image_rows``, ``prompt_embeds``).

Refused, with a code (``REFUSAL_CODES``), before anything runs: parameters whose gradient comes
through the time embedding (``time_embedder``, ``norm_out``, a block's AdaLN projection or norm
weights). Their gradient sums every row of the sequence through a table each rank computes
itself, which the grid does not reduce canonically.

On every grid each gradient must equal the same step on ``Grid(1, 1)`` (one GPU) bit for bit:
replicated tensors whole, sharded ones as this rank's cut of the single-GPU gradient
(``cut``). The single-GPU run records every cut for TP 1 / 2 / 4 / 8 as SHA-256 digests
(``cut_digests``), so a grid run compares without holding the reference.

The contract covers one request per call. Across requests and data-parallel ranks a trainer
keeps the bits only if the sum does not depend on placement: it upcasts each request's
gradients to FP32 (exact for the BF16 LoRA gradients), adds them in a fixed pairwise tree over
the request's index in the global batch (the same tree for every DP size and on every rank),
and moves them between DP ranks with ``all_gather`` (each rank folds the same tree), never with
an NCCL ``all_reduce``, whose order depends on the ring and the message size.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

import torch

from rl_engine.backends.cuda.model_specific.minimax_h3 import parallel as par
from rl_engine.backends.cuda.model_specific.minimax_h3 import parallel_lora as pl
from rl_engine.models.minimax_h3_image import packed_layout as pk
from rl_engine.models.minimax_h3_image import pdd_head as ph
from rl_engine.validation.models import h3_full_model as hfm
from rl_engine.validation.models import h3_image_parallel as hp
from rl_engine.validation.models import h3_image_step as hs
from rl_engine.validation.models import h3_lora, h3_tp

CONTRACT = "h3-image-grad-v1"
RFC_ROW = "h3_image_lora_gradient_gate"
INPUTS = ("image_rows", "prompt_embeds")
# replicated modules whose parameters may train: every rank runs them on the whole sequence
BOUNDARY = ("proj_in.", "context_embedder.", "token_refiner.", "pdd_proj_out.")
# the gradient of these comes through the time embedding table, summed over the rank's rows
TEMB_PATH = ("time_embedder.", "time_proj.", "norm_out.")
# the projection shards a block in ``train_blocks`` trains (``run_tp_block_rows`` leaf names)
BLOCK_SHARDS = (
    "attn.to_q.weight",
    "attn.to_k.weight",
    "attn.to_v.weight",
    "attn.to_out.0.weight",
    "ff.hidden",
    "ff.gate",
    "ff.net.2.weight",
)
COLUMN_CUT = ("attn.to_out.0.weight", "ff.net.2.weight")  # row-parallel: cut by K columns
TP_SIZES = (1, 2, 4, 8)

REFUSAL_CODES = {
    "temb_path": "the gradient comes through the time embedding (time_embedder, norm_out, AdaLN)",
    "block_parameter": "a block parameter: train a block's projections with train_blocks",
    "unknown_parameter": "not a parameter of the transformer or an input",
    "block_index": "a train_blocks index outside the transformer's blocks",
    "lora_rank": "the LoRA rank must be positive",
    "nothing_trains": "no LoRA, no block, no parameter and no input to train",
}


@dataclass(frozen=True)
class TrainSpec:
    """What trains in one step (``h3-image-grad-v1``)."""

    trainable: tuple[str, ...] = ()  # boundary / head parameter names and INPUTS
    train_blocks: frozenset[int] = field(default_factory=frozenset)
    lora: bool = True
    lora_rank: int = h3_lora.RANK
    lora_alpha: int = h3_lora.ALPHA
    lora_seed: int = 0
    lora_b_zero: bool = False
    lora_b_std: float = 0.02
    checkpoint_blocks: bool = True

    @property
    def lora_scale(self) -> float:
        return self.lora_alpha / self.lora_rank

    def artifact(self) -> dict[str, Any]:
        out = asdict(self)
        out["trainable"] = list(self.trainable)
        out["train_blocks"] = sorted(self.train_blocks)
        return out


@dataclass(frozen=True)
class Refusal:
    code: str
    detail: str


def check_spec(spec: TrainSpec, weight_names: Iterable[str], num_layers: int) -> list[Refusal]:
    """Every rule ``spec`` breaks for a transformer with these weights (empty: accepted)."""

    names = set(weight_names)
    out = []
    for name in spec.trainable:
        if name in INPUTS:
            continue
        if name.startswith(TEMB_PATH):
            out.append(Refusal("temb_path", name))
        elif name.startswith(hs.BLOCKS + "."):
            out.append(Refusal("block_parameter", name))
        elif name not in names or not name.startswith(BOUNDARY):
            out.append(Refusal("unknown_parameter", name))
    bad = sorted(b for b in spec.train_blocks if not 0 <= b < num_layers)
    if bad:
        out.append(Refusal("block_index", f"{bad} of {num_layers} blocks"))
    if spec.lora and spec.lora_rank < 1:
        out.append(Refusal("lora_rank", f"got {spec.lora_rank}"))
    if not (spec.lora or spec.train_blocks or spec.trainable):
        out.append(Refusal("nothing_trains", "empty spec"))
    return out


class GradientSpecError(ValueError):
    """A training spec the gate refuses (before anything runs)."""


def make_lora(spec: TrainSpec, num_layers: int, device: Any = "cuda") -> list[dict] | None:
    """Every block's full LoRA from the seed (``h3_lora.make_block_lora``), BF16."""

    if not spec.lora:
        return None
    return [
        h3_lora.make_block_lora(
            block,
            rank=spec.lora_rank,
            seed=spec.lora_seed,
            b_zero=spec.lora_b_zero,
            b_std=spec.lora_b_std,
            device=device,
        )
        for block in range(num_layers)
    ]


def shard_lora(full: list[dict] | None, spec: TrainSpec, tp: int, tp_rank: int) -> list | None:
    """This TP rank's ``GridTraining.lora`` of a full per-block LoRA."""

    if full is None:
        return None
    return [
        {"tensors": h3_lora.shard_block_lora(block, tp, tp_rank), "scale": spec.lora_scale}
        for block in full
    ]


def cut(name: str, grad: torch.Tensor, tp: int, rank: int) -> torch.Tensor:
    """TP rank ``rank``'s cut of the single-GPU gradient ``grad`` of ``name``.

    ``name`` is ``block.<i>.<leaf>`` for a block leaf, else a boundary / head / input name
    (replicated: returned whole). The cut follows the shard: a row-parallel weight (O, down) and
    the ``A`` of a row-parallel LoRA target by K columns; a column-parallel weight (Q, K, V,
    FFN hidden / gate) and the ``B`` of a column-parallel target by output rows; the other LoRA
    tensors are held whole.
    """

    if not name.startswith("block."):
        return grad
    leaf = name.split(".", 2)[2]
    if leaf.startswith("lora."):
        rest = leaf[len("lora.") :]
        target, part = (
            ("ff.net.0.proj", rest[len("ff.net.0.proj.") :])
            if rest.startswith("ff.net.0.proj.")
            else rest.rsplit(".", 1)
        )
        row = pl.TARGETS[target] == "row"
        if part == "A":
            return par.shard_cols(grad, tp, rank) if row else grad
        return grad if row else par.shard_rows(grad, tp, rank)
    if leaf in COLUMN_CUT:
        return par.shard_cols(grad, tp, rank)
    return par.shard_rows(grad, tp, rank)


def digest(t: torch.Tensor) -> str:
    """SHA-256 of a tensor's dtype, shape and bytes."""

    t = t.detach().contiguous().cpu()
    h = hashlib.sha256(f"{t.dtype}{tuple(t.shape)}".encode())
    h.update(t.view(torch.uint8).numpy().tobytes() if t.numel() else b"")
    return h.hexdigest()


def cut_digests(grads: Mapping[str, torch.Tensor], tps: Iterable[int] = TP_SIZES) -> dict:
    """``{"tp<t>.<rank>.<name>": sha256}`` of every cut of every single-GPU gradient."""

    out = {}
    for name, grad in grads.items():
        for t in tps:
            for r in range(t if name.startswith("block.") else 1):
                out[f"tp{t}.{r}.{name}"] = digest(cut(name, grad, t, r))
    return out


def rank_digests(grads: Mapping[str, torch.Tensor], tp: int, tp_rank: int) -> dict:
    """This rank's gradients under the keys ``cut_digests`` gives their cut."""

    return {
        f"tp{tp}.{tp_rank if name.startswith('block.') else 0}.{name}": digest(g)
        for name, g in grads.items()
    }


def finite_and_nonzero(grads: Mapping[str, torch.Tensor]) -> dict[str, dict[str, bool]]:
    return {
        n: {"finite": bool(torch.isfinite(g).all()), "nonzero": bool((g != 0).any())}
        for n, g in grads.items()
    }


def expected_names(spec: TrainSpec, step: int) -> set[str]:
    """The gradients a step of ``spec`` must return (the selected head only: head ``step``)."""

    out = {n for n in spec.trainable if not n.startswith("pdd_proj_out.")}
    out |= {n for n in spec.trainable if n.startswith(f"pdd_proj_out.{step}.")}
    return out


def allowed_names(spec: TrainSpec, step: int, num_layers: int) -> set[str]:
    """Every gradient a step of ``spec`` may return: ``expected_names``, the LoRA leaves of every
    block and the projection shards of ``train_blocks``. A key outside it is a base weight that
    trained."""

    out = expected_names(spec, step)
    if spec.lora:
        out |= {
            f"block.{b}.{leaf}"
            for b in range(num_layers)
            for target in pl.TARGETS
            for leaf in h3_lora.leaf_names(target)
        }
    out |= {f"block.{b}.{s}" for b in spec.train_blocks for s in BLOCK_SHARDS}
    return out


def input_digests(inputs: hs.StepInputs, upstream: torch.Tensor) -> dict[str, str]:
    """SHA-256 of the step's inputs and cotangent, so two runs show they trained the same step."""

    return {
        "image_rows": digest(inputs.image_rows),
        "prompt_embeds": digest(inputs.prompt_embeds),
        "unique_timesteps": digest(inputs.unique_timesteps),
        "timestep_indices": digest(inputs.timestep_indices),
        "upstream": digest(upstream),
    }


def generated_upstream(inputs: hs.StepInputs, seed: int) -> torch.Tensor:
    """A seeded FP32 cotangent on the generated rows; zero on the reference rows.

    The velocity lists the reference rows first (``ImageSelection.packed``); a trainer's loss
    sees only the generated rows, the references are fixed conditioning.
    """

    rows = inputs.image_rows.shape[1]
    g = torch.Generator().manual_seed(seed)
    upstream = torch.randn((1, rows, ph.HEAD_WIDTH), generator=g)
    upstream[:, : inputs.layout.num_reference_rows] = 0
    return upstream


def train_step(
    strict: hs.StrictImageTransformer,
    grid: h3_tp.Grid,
    inputs: hs.StepInputs,
    spec: TrainSpec,
    upstream: torch.Tensor,
    *,
    sp: bool = False,
    lora: list[dict] | None = None,
    trace: hs.StepTrace | None = None,
) -> dict[str, Any]:
    """One forward and backward of ``inputs`` on ``grid``; the velocity and every gradient.

    ``lora`` is the full per-block LoRA (``make_lora``); this rank takes its cut. Block leaves
    come back as ``block.<i>.<leaf>``; parameters and inputs under their names. A head other
    than ``inputs.step``'s never gets a gradient (its key is absent).
    """

    refusals = check_spec(spec, strict.weights, strict.num_layers)
    if refusals:
        reasons = "; ".join(f"{r.code}: {r.detail}" for r in refusals)
        raise GradientSpecError(f"refused before any collective: {reasons}")
    leaves: dict[str, torch.Tensor] = {}
    weights = {name: t.detach() for name, t in strict.weights.items()}
    for name in spec.trainable:
        if name not in INPUTS:
            leaves[name] = weights[name] = weights[name].detach().clone().requires_grad_()
    bank = strict.heads
    # a head that does not train is detached like the base weights: a live model's heads would
    # otherwise collect a .grad the step never returns
    heads = ph.PDDHeads(
        [leaves.get(f"pdd_proj_out.{i}.weight", w.detach()) for i, w in enumerate(bank.weights)],
        [leaves.get(f"pdd_proj_out.{i}.bias", b.detach()) for i, b in enumerate(bank.biases)],
        sealed=bank.sealed,
        schedule=bank.schedule,
    )
    rows, embeds = inputs.image_rows, inputs.prompt_embeds
    if "image_rows" in spec.trainable:
        rows = leaves["image_rows"] = rows.detach().clone().requires_grad_()
    if "prompt_embeds" in spec.trainable:
        embeds = leaves["prompt_embeds"] = embeds.detach().float().clone().requires_grad_()
    step_inputs = hs.StepInputs(
        rows, embeds, inputs.layout, inputs.unique_timesteps, inputs.timestep_indices, inputs.step
    )
    bound = hs.StrictImageTransformer(
        weights,
        heads,
        num_layers=strict.num_layers,
        num_refiner_layers=strict.num_refiner_layers,
        ops=strict.ops,
    )
    parallel = hp.ParallelImageTransformer(bound, grid, sp=sp)
    block_grads: dict[str, torch.Tensor] = {}

    def sink(block: int, name: str, grad: torch.Tensor) -> None:
        key = f"block.{block}.{name}"
        if key in block_grads:
            raise RuntimeError(f"{key}: a second gradient (two leaves of one tensor)")
        block_grads[key] = grad

    training = hp.GridTraining(
        lora=shard_lora(lora, spec, grid.tp, grid.tp_rank),
        train_blocks=frozenset(spec.train_blocks),
        grad_sink=sink,
        checkpoint_blocks=spec.checkpoint_blocks,
    )
    # the keyed FP32 rows reduce their parameter gradients in a canonical session
    with hfm._canonical_session(True):
        velocity = parallel(step_inputs, trace=trace, training=training)
        velocity.backward(upstream.to(velocity))
    grads = {name: leaf.grad for name, leaf in leaves.items() if leaf.grad is not None}
    grads.update(block_grads)
    return {
        "velocity": velocity.detach(),
        "grads": grads,
        # as the rollout records it: the selection and the projection it ran on
        "head": bound.heads.bind(inputs.step, bound.head_projection).artifact(),
        "plan": parallel.plan,
        # every gradient is one the spec asks for: no base weight, no other head, no other block
        "base_frozen": grads.keys() <= allowed_names(spec, inputs.step, strict.num_layers),
    }


def structure(inputs: hs.StepInputs, head: Mapping[str, Any]) -> dict[str, Any]:
    """The artifacts a training step and the rollout must share: head, timesteps, layout."""

    return {
        "head": dict(head),
        "step": int(inputs.step),
        "unique_timesteps": digest(inputs.unique_timesteps),
        "timestep_indices": digest(inputs.timestep_indices),
        "layout_sha256": pk.layout_digest(inputs.layout),
        "num_reference_rows": int(inputs.layout.num_reference_rows),
    }
