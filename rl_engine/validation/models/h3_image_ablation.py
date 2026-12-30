# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""MiniMax-H3-Image ablation overlay (RFC #738 ``h3_image_ablation_overlay``).

RFC #738 section 7 is a diagnostic matrix: each arm changes one declared factor of the strict
image pipeline while prompt, image bytes, weights, initial noise and topology stay sealed, and
the report names where the run first moves. This module is that overlay for the image path.

**Rows.** :data:`ROWS` holds the image probes I1-I24 (section 7.2) and the reused H3 rows
A0-A7 / C0-C2 of RFC #420 (section 7.1). Each row names its single changed factor, the strict
arm, the expected first drift and its probe arms. An arm either *runs* (the chain runs with the
perturbation) or is a *guard* (the strict contract is expected to refuse it, and the overlay
records the refusal). Rows that need a component the stack does not have are listed with the
reason and have no arms; H3 rows that other evidence already covers name it.

**One ablation at a time.** :meth:`ImageAblation.parse` takes ``"<row>:<arm>"`` and refuses an
empty arm, an unknown row or arm, a row without arms and any combination of ablations. ``None``
(or an empty spec) is the strict run. A run under an ablation is labelled
``ablation(<row>:<arm>)`` with ``case_id`` ``"ablation"``, never ``R/R``.

**Runner.** :func:`run` drives the same stages as ``full_chain.run_chain`` (request, canvas,
text, reference encode, conditioning, packed layout, schedule, six steps, unpack, decode,
resize) with one hook per factor, and records an ordered list of named checkpoints (digest and
CPU tensor). It does not call ``run_chain``, and ``run_chain`` is not changed: with no ablation
:func:`run` must reproduce the strict trajectory bit for bit (``A0``), which
:func:`strict_equal` checks against a ``run_chain`` artifact. The strict contract checks the
chain would apply (canvas profile, draw order, fixed reference rows, the trajectory recorder,
tag table, layout validation) run as *guards*: on the strict run every guard must pass, under
an ablation each refusal is recorded and the run continues, so the report shows both that the
strict path refuses the arm and what the arm moves.

**Report.** :func:`compare` lists every checkpoint that changed and the first one in pipeline
order (stage, step, kind, and for row tensors the first differing image row with its source
kind, reference index and modality tag), with per-step velocity and latent distances and the
decoded-image distance. :func:`trace_step` reruns one step of a run on the strict transformer
with a node trace, so ``h3_image_step.first_drift`` can name the first differing operator.

Transformer-internal arms (PDD head bank, native H3 nodes, gather before head) need the strict
transformer; :class:`AblatedImageTransformer` is a view of it that changes one of those and
leaves the strict object untouched.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Mapping, Sequence

import torch

from rl_engine.models.minimax_h3.trajectory import tensor_digest
from rl_engine.models.minimax_h3_image import canvas as cv
from rl_engine.models.minimax_h3_image import fingerprint as fp
from rl_engine.models.minimax_h3_image import full_chain as fc
from rl_engine.models.minimax_h3_image import image_vae as iv
from rl_engine.models.minimax_h3_image import output_gather as og
from rl_engine.models.minimax_h3_image import packed_layout as pl
from rl_engine.models.minimax_h3_image import patch_pack as pp
from rl_engine.models.minimax_h3_image import pdd_head as ph
from rl_engine.models.minimax_h3_image import pdd_schedule as ps
from rl_engine.models.minimax_h3_image import position_grid as pg
from rl_engine.models.minimax_h3_image import reference_conditioning as rc
from rl_engine.models.minimax_h3_image import trajectory as tj
from rl_engine.models.minimax_h3_image import velocity_step as vs
from rl_engine.validation.models import h3_block
from rl_engine.validation.models import h3_image_step as hs

SCHEMA_VERSION = "rlkernel.h3_image.ablation.v1"
CONTRACT_ID = "h3-image-ablation-overlay-v1"
STRICT_LABEL = "R/R"
STEP_KINDS = ("timestep_table", "velocity", "generated_velocity", "reference_rows", "latent")


class AblationError(ValueError):
    """An ablation spec that names no single, known, runnable arm."""


class NotApplicable(AblationError):
    """The arm does not apply to this request (e.g. a reference probe on a T2I request)."""


# --- registry ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Arm:
    """One probe arm of a row."""

    probe: str
    kind: str = "run"  # "run": the chain runs perturbed; "guard": the strict contract refuses it
    tasks: tuple[str, ...] = ("t2i", "edit")
    needs: str = ""  # "strict": the strict transformer; "text": a text variant from the caller


@dataclass(frozen=True)
class Row:
    """One row of RFC #738 section 7: a single changed factor and its arms."""

    factor: str
    strict_arm: str
    expected_first_drift: str
    arms: Mapping[str, Arm] = field(default_factory=dict)
    taxonomy: str = "image"  # "image" (section 7.2) or "h3" (RFC #420 A0-A7 / C0-C2)
    not_runnable: str = ""  # why no arm runs here
    covered_by: str = ""  # evidence elsewhere in the stack


_E = ("edit",)
ROWS: dict[str, Row] = {
    "I1": Row(
        "PDD head index",
        "head i for loop step i",
        "PDD output projection",
        {
            "previous": Arm("step i runs head max(i - 1, 0)"),
            "next": Arm("step i runs head min(i + 1, 5)"),
            "shared": Arm("every step runs head 0"),
        },
    ),
    "I2": Row(
        "PDD head artifact",
        "exact six-head safetensor",
        "checkpoint load or output projection",
        {
            "cast": Arm("each head rounded through BF16 (unsealed bank)", needs="strict"),
            "missing": Arm("head 5 absent from the bank", kind="guard"),
            "reordered": Arm("heads 0 and 1 swapped in the bank", kind="guard"),
        },
    ),
    "I3": Row(
        "Sigma grid",
        "exact seven-point grid",
        "scheduler setup or first step",
        {
            "generic": Arm("linspace(1, 0, 7) six-step grid"),
            "shifted": Arm("released grid shifted by 3: 3s / (1 + 2s)"),
        },
    ),
    "I4": Row(
        "Euler form",
        "velocity form in FP32",
        "scheduler step",
        {
            "x0_blend": Arm("x0 = x + s v, noise = x - (1 - s) v, x' = (1 - s') x0 + s' noise"),
            "sample_dtype": Arm("update in BF16 (the transformer dtype), stored back as FP32"),
        },
    ),
    "I5": Row(
        "Canvas rounding",
        "canvas sides rounded to 32",
        "latent geometry/layout",
        {
            "round16": Arm("canvas sides rounded to 16"),
            "round64": Arm("canvas sides rounded to 64"),
        },
    ),
    "I6": Row(
        "Minimum generation area",
        "sealed area and aspect-ratio scale",
        "canvas or VAE decode",
        {"no_min_area": Arm("generate at the requested size (no minimum-area upscale)")},
    ),
    "I7": Row(
        "Image patch order",
        "frame-major row-major (1,2,2)",
        "patch projection or unpack",
        {"channel_last": Arm("rows packed (ph, pw, c) instead of (c, ph, pw), unpacked back")},
    ),
    "I8": Row(
        "Spatial position grid",
        "float64 NumPy grid scaled by 32",
        "MM-RoPE input",
        {
            "torch_grid": Arm("spatial axes from torch.linspace (float64)"),
            "unscaled": Arm("spatial coordinates not scaled by 32"),
        },
    ),
    "I9": Row(
        "Reference order",
        "prompt labels and VAE rows aligned",
        "text tags, position or image rows",
        {"swap_vae": Arm("VAE inputs of references 1 and 2 swapped, text unchanged", tasks=_E)},
    ),
    "I10": Row(
        "Reference geometry",
        "each reference keeps its own grid",
        "position grid or packed row count",
        {"target_geometry": Arm("every reference resized to the target canvas", tasks=_E)},
    ),
    "I11": Row(
        "Reference posterior cast",
        "sample -> FP16 -> FP32",
        "reference latent rows",
        {"fp32_sample": Arm("posterior sample kept in FP32", tasks=_E)},
    ),
    "I12": Row(
        "Reference noise order",
        "target noise then refs in list order",
        "reference conditioning",
        {"refs_first": Arm("reference noise drawn before the target noise", tasks=_E)},
    ),
    "I13": Row(
        "Reference noise level",
        "t=0.999 held for all steps",
        "reference rows",
        {"clean": Arm("references not noised (t = 1)", tasks=_E)},
    ),
    "I14": Row(
        "Reference write-back",
        "update generated suffix only",
        "first scheduler step",
        {"all_rows": Arm("the Euler update writes every image row", tasks=_E)},
    ),
    "I15": Row(
        "VAE latent normalization",
        "per-channel mean/std",
        "transformer input",
        {
            "scalar": Arm("one scale for all channels (mean std), no shift"),
            "none": Arm("no latent normalization"),
        },
    ),
    "I16": Row(
        "VAE tiling",
        "default tile size/overlap and blend",
        "VAE latent or decoded image",
        {
            "untiled": Arm("VAE encode and decode untiled"),
            "overlap_half": Arm("tile overlap halved"),
        },
    ),
    "I17": Row(
        "Pixel normalization",
        "ImageNet mean/std",
        "VAE encode",
        {"minus1_1": Arm("pixels mapped to [-1, 1] at encode, back from [-1, 1] at decode")},
    ),
    "I18": Row(
        "Output conversion",
        "clamp, truncate to uint8, then resize",
        "decoded bytes",
        {
            "round": Arm("round instead of truncate"),
            "resize_float": Arm("resize the FP32 image (bicubic, antialias), then truncate"),
        },
    ),
    "I19": Row(
        "Text presentation",
        "labels, vision blocks and prompt order",
        "layer-50 hidden state",
        {
            "truncate64": Arm("prompt truncated to 64 tokens", needs="text"),
            "no_labels": Arm(
                "edit presentation without the Picture labels", tasks=_E, needs="text"
            ),
        },
    ),
    "I20": Row(
        "Modality tag",
        "image=0 and text=1",
        "first AdaLN gather",
        {
            "flip_text_row": Arm("first text row tagged image"),
            "flip_vision_row": Arm("first vision-block row tagged text", tasks=_E),
        },
    ),
    "I21": Row(
        "Per-row timestep table",
        "target schedule, refs at 0.999",
        "AdaLN modulation",
        {
            "shared": Arm("reference rows get the step timestep", tasks=_E),
            "next_index": Arm("step i reads the timestep table of step min(i + 1, 5)"),
        },
    ),
    "I22": Row(
        "PDD/CP gather",
        "global image indices after gather",
        "output selection",
        {
            "gather_before_head": Arm("image rows gathered before norm_out + head", needs="strict"),
            "local_indices": Arm("selection built for a CP rank's local slice", kind="guard"),
        },
    ),
    "I23": Row(
        "T2I/Edit branch",
        "branch identity matches inputs",
        "packed sequence construction",
        {
            "edit_as_t2i": Arm("edit request run on the T2I branch", tasks=_E, needs="text"),
            "t2i_as_edit": Arm("T2I request given the edit presentation", "guard", ("t2i",)),
        },
    ),
    "I24": Row(
        "Prompt expander",
        "expander disabled or separately sealed",
        "text input artifact",
        {"rewrite": Arm("prompt rewritten before presentation (simulated)", needs="text")},
        not_runnable="the pinned pipeline has no prompt expander; the arm is a simulated rewrite",
    ),
    # RFC #420 section 7 rows, as they apply to the image path.
    "A0": Row(
        "Strict shared replay",
        "identical weights, rows, positions, timesteps, schedule, strict operators",
        "none (byte-equal)",
        taxonomy="h3",
        covered_by="the strict run of this overlay against full_chain.run_chain (strict_equal)",
    ),
    "A1": Row(
        "Position / RoPE",
        "sealed position grid",
        "first affected attention layer",
        {"bump_target_h": Arm("h coordinate of the first target row + 1")},
        taxonomy="h3",
    ),
    "A2": Row(
        "Q/K preprocessing",
        "strict Q/K RMSNorm rows",
        "Q/K norm or QK",
        {"native_qk_norm": Arm("q_norm and k_norm on provider arithmetic", needs="strict")},
        taxonomy="h3",
    ),
    "A3": Row(
        "Mask / sequence boundary",
        "one packed document, full attention",
        "attention",
        taxonomy="h3",
        not_runnable="the image path packs one document per request with no mask; a split or "
        "merged document is a different layout (packed_layout refuses it)",
    ),
    "A4": Row(
        "TP/CP logical ownership",
        "rows, heads and metadata owned by their logical rank",
        "rejected as non-comparable",
        taxonomy="h3",
        not_runnable="needs the TP/CP runner (h3_image_parallel), outside this overlay",
        covered_by="ws2_image_arbitrary_geometry / output gather ownership tests",
    ),
    "A5": Row(
        "KV-cache identity / layout",
        "no KV cache",
        "n/a",
        taxonomy="h3",
        not_runnable="the released image path has no KV cache",
    ),
    "A6": Row(
        "Precision / rounding policy",
        "strict FP32 modules, accumulators and cast points",
        "changed boundary",
        {
            "native_ffn_down": Arm("ffn_down on the provider GEMM", needs="strict"),
            "native_attention": Arm("attention on the provider kernel", needs="strict"),
        },
        taxonomy="h3",
    ),
    "A7": Row(
        "KV block plan / merge order",
        "CP attention block plan and merge order",
        "drift when order changes",
        taxonomy="h3",
        not_runnable="needs the CP runner (h3_image_pdd_cp), outside this overlay",
        covered_by="ws2 CP grids (I-C8)",
    ),
    "C0": Row(
        "TP partition preserving head mapping",
        "TP1",
        "none (byte-equal)",
        taxonomy="h3",
        not_runnable="a topology control, not a single-process ablation",
        covered_by="I-C7 in the TP/CP grids",
    ),
    "C1": Row(
        "Sample alone vs packed batch row",
        "request alone",
        "none (byte-equal)",
        taxonomy="h3",
        not_runnable="a batching control, not an ablation",
        covered_by="I-C1 / I-C5 in ws1_full controls",
    ),
    "C2": Row(
        "Prefill tail vs decode tail",
        "no autoregressive cache",
        "n/a",
        taxonomy="h3",
        not_runnable="no autoregressive cache handoff in the released image path",
    ),
}
IMAGE_ROWS = tuple(f"I{i}" for i in range(1, 25))
H3_ROWS = ("A0", "A1", "A2", "A3", "A4", "A5", "A6", "A7", "C0", "C1", "C2")


@dataclass(frozen=True)
class ImageAblation:
    """Exactly one arm of one row."""

    row: str
    arm: str

    def __post_init__(self) -> None:
        spec = ROWS.get(self.row)
        if spec is None:
            raise AblationError(f"unknown ablation row {self.row!r}; rows are {sorted(ROWS)}")
        if not spec.arms:
            reason = spec.not_runnable or f"covered by {spec.covered_by}"
            raise AblationError(f"row {self.row} has no runnable arm: {reason}")
        if self.arm not in spec.arms:
            raise AblationError(f"row {self.row} has arms {sorted(spec.arms)}, got {self.arm!r}")

    @classmethod
    def parse(cls, spec: str | None) -> ImageAblation | None:
        """``"I5:round64"`` -> that ablation; ``None`` or ``""`` -> the strict run."""

        if spec is None or not spec.strip():
            return None
        items = [part.strip() for part in spec.replace(";", ",").split(",") if part.strip()]
        if len(items) != 1:
            raise AblationError(f"one ablation at a time, got {items}")
        row, sep, arm = items[0].partition(":")
        if not sep or not arm:
            raise AblationError(f"an ablation is <row>:<arm>, got {items[0]!r}")
        return cls(row.strip(), arm.strip())

    @property
    def spec(self) -> Row:
        return ROWS[self.row]

    @property
    def arm_spec(self) -> Arm:
        return self.spec.arms[self.arm]

    @property
    def label(self) -> str:
        return f"ablation({self.row}:{self.arm})"

    def is_(self, row: str, arm: str | None = None) -> bool:
        return self.row == row and (arm is None or self.arm == arm)

    def check_task(self, task: str) -> None:
        if task not in self.arm_spec.tasks:
            raise NotApplicable(f"{self.row}:{self.arm} applies to {self.arm_spec.tasks}")

    def artifact(self) -> dict[str, Any]:
        row, arm = self.spec, self.arm_spec
        return {
            "row": self.row,
            "arm": self.arm,
            "label": self.label,
            "taxonomy": row.taxonomy,
            "factor": row.factor,
            "strict_arm": row.strict_arm,
            "probe_arm": arm.probe,
            "kind": arm.kind,
            "expected_first_drift": row.expected_first_drift,
        }


def all_arms(task: str | None = None, *, kind: str | None = None) -> list[ImageAblation]:
    """Every arm of every row (optionally for one task and one kind), in registry order."""

    out = []
    for row, spec in ROWS.items():
        for arm, a in spec.arms.items():
            if (task is None or task in a.tasks) and (kind is None or a.kind == kind):
                out.append(ImageAblation(row, arm))
    return out


def registry() -> dict[str, Any]:
    """The whole matrix as data: every row, its arms, and why a row has none."""

    body = {
        "contract_id": CONTRACT_ID,
        "rows": {
            name: {
                "taxonomy": r.taxonomy,
                "factor": r.factor,
                "strict_arm": r.strict_arm,
                "expected_first_drift": r.expected_first_drift,
                "arms": {k: dataclasses.asdict(a) for k, a in r.arms.items()},
                "not_runnable": r.not_runnable,
                "covered_by": r.covered_by,
            }
            for name, r in ROWS.items()
        },
    }
    body["sha256"] = _sha256_json(body)
    return body


# --- transformer view ----------------------------------------------------------------------


class AblatedImageTransformer(hs.StrictImageTransformer):
    """The strict transformer with one transformer-internal change; the original is untouched.

    Built by :meth:`view`: it shares the strict object's weights and resolved operators.
    """

    provider_nodes: frozenset[str] = frozenset()
    gather_before_head: bool = False

    @classmethod
    def view(
        cls,
        strict: hs.StrictImageTransformer,
        *,
        heads: ph.PDDHeads | None = None,
        provider_nodes: Sequence[str] = (),
        gather_before_head: bool = False,
    ) -> AblatedImageTransformer:
        if provider_nodes:
            # The node names are the RFC #420 overlay's (``runtime.AblationOverlay`` validates).
            from rl_engine.models.minimax_h3.runtime import AblationOverlay

            AblationOverlay(native_nodes=frozenset(provider_nodes))
        out = cls.__new__(cls)
        out.__dict__.update(strict.__dict__)
        out.heads = heads if heads is not None else strict.heads
        out.provider_nodes = frozenset(provider_nodes)
        out.gather_before_head = bool(gather_before_head)
        out.bindings = {k: dict(v) for k, v in strict.bindings.items()}
        for node in out.provider_nodes:
            out.bindings[f"block.{node}"].update(status="provider", backend="provider replay")
        if gather_before_head:
            out.bindings["norm_out"]["order"] = "image rows gathered first"
        return out

    def _run_block(self, index, hidden, temb, adaln, rope, trace):
        if not self.provider_nodes:
            return super()._run_block(index, hidden, temb, adaln, rope, trace)
        ctx = dict(
            weights=self._block_weights[index],
            hidden=hidden,
            temb=temb,
            index=adaln,
            rope=rope,
            parameter_prefix=f"{hs.BLOCKS}.{index}",
            provider_nodes=tuple(sorted(self.provider_nodes)),
        )
        values = h3_block.run_graph("candidate", ctx, self.ops)
        if trace is not None and index in trace.detail_blocks:
            for node in h3_block.NODES:
                trace.add(f"block.{index}.{node.name}", values[node.name])
        return values[h3_block.OUTPUT]

    def head_rows(self, hidden, temb, timestep_indices, step, held, trace=None):
        if not self.gather_before_head:
            return super().head_rows(hidden, temb, timestep_indices, step, held, trace)
        seq = hidden.shape[1]
        image = torch.arange(seq - self._image_rows, seq, device=hidden.device)
        rows = hidden.index_select(1, image).contiguous()
        normed = self.final_norm(
            rows,
            self._w("norm_out.norm.weight"),
            temb,
            self._w("norm_out.linear.weight"),
            self._w("norm_out.linear.bias"),
            timestep_indices.index_select(0, image).contiguous(),
            hs.NORM_EPS,
        )
        bound = self.heads.bind(step, self.head_projection)
        image_out = og.run_head(bound, normed.float(), og.RowOwnership.single(len(image)))
        out = image_out.new_zeros((hidden.shape[0], seq, image_out.shape[-1]))
        out[:, seq - self._image_rows :] = image_out
        if trace is not None:
            full = hidden.new_zeros(hidden.shape)
            full[:, seq - self._image_rows :] = normed
            trace.add("norm_out", full)
            trace.add("pdd_proj_out", out)
        return out, bound

    def forward(self, inputs, *, trace=None, checkpoint_blocks=False):
        self._image_rows = int(inputs.layout.image_indices.numel())
        return super().forward(inputs, trace=trace, checkpoint_blocks=checkpoint_blocks)

    __call__ = forward


def cast_heads(heads: ph.PDDHeads) -> ph.PDDHeads:
    """I2 ``cast``: every head rounded through BF16 and back (an unsealed bank)."""

    return ph.PDDHeads(
        [w.detach().to(torch.bfloat16).float() for w in heads.weights],
        [b.detach().to(torch.bfloat16).float() for b in heads.biases],
        sealed=False,
    )


def _guard_error(ablation: ImageAblation) -> type[Exception]:
    """The error of the strict contract a guard arm must be refused by."""

    if ablation.is_("I2"):
        return ph.HeadArtifactError
    if ablation.is_("I22"):
        return og.OutputGatherError
    from rl_engine.models.minimax_h3.qwen3vl_text import PresentationError

    return PresentationError


def guard_refusal(ablation: ImageAblation, heads: ph.PDDHeads | None = None) -> dict[str, Any]:
    """Run the strict contract a guard arm is expected to be refused by; return the refusal.

    Only that contract's own error is a refusal; any other error is a defect and propagates.
    """

    expected = _guard_error(ablation)
    try:
        if ablation.is_("I2", "missing"):
            if heads is None:
                raise NotApplicable("needs the released heads")
            mapping = {f"pdd_proj_out.{i}.weight": w for i, w in enumerate(heads.weights)}
            mapping.update({f"pdd_proj_out.{i}.bias": b for i, b in enumerate(heads.biases)})
            del mapping["pdd_proj_out.5.weight"], mapping["pdd_proj_out.5.bias"]
            ph.from_diffusers(mapping)
        elif ablation.is_("I2", "reordered"):
            if heads is None:
                raise NotApplicable("needs the released heads")
            order = [1, 0, 2, 3, 4, 5]
            ph.PDDHeads([heads.weights[i] for i in order], [heads.biases[i] for i in order])
        elif ablation.is_("I22", "local_indices"):
            # CP2, rank 1: a selection built for its local half instead of the whole sequence
            from rl_engine.backends.cuda.model_specific.minimax_h3 import parallel as par

            seq = 64
            og.gather(
                torch.zeros(1, seq // 2, og.HEAD_WIDTH),
                og.ImageSelection.packed(0, seq // 2, 0),
                og.RowOwnership(par.SeqShard(seq, 2, 1)),
            )
        elif ablation.is_("I23", "t2i_as_edit"):
            from rl_engine.models.minimax_h3_image import text_presentation as tp

            tp.present_edit(_NullTokenizer(), "a prompt", [])
        else:
            raise AblationError(f"{ablation.label} is not a guard arm")
    except expected as exc:  # the refusal is the outcome
        return {"refused": True, "by": type(exc).__name__, "message": str(exc)[:300]}
    return {"refused": False}


class _NullTokenizer:
    """The guard for I23 is refused before any token is produced."""

    def __call__(self, *args: Any, **kwargs: Any) -> Any:  # pragma: no cover - never reached
        raise AssertionError("tokenizer used")


# --- runner --------------------------------------------------------------------------------

# What the strict checks behind ``AblationRun.guard`` raise.
GUARD_ERRORS = (ValueError, rc.DrawOrderError, rc.ReferenceRowsChanged)

# The run arms the chain itself may stop, and the strict refusal that stops them (error type,
# text in its message). Any other error in an ablated run is a defect of the overlay or of the
# machine (a wrong shape, an out-of-memory error), not a refusal, and propagates.
RUN_REFUSALS: dict[tuple[str, str], tuple[type[Exception], str]] = {
    ("I5", "round16"): (ValueError, "is not divisible by the 2x2 spatial patch"),
}


def is_run_refusal(ablation: ImageAblation, exc: Exception) -> bool:
    """Whether ``exc`` is the strict refusal declared for this run arm."""

    declared = RUN_REFUSALS.get((ablation.row, ablation.arm))
    return declared is not None and type(exc) is declared[0] and declared[1] in str(exc)


@dataclass
class AblationContext:
    """What one process holds for every run: the VAE contract, the denoiser and the sampler."""

    vae_contract: iv.ImageVAEContract
    denoiser: fc.ImageDenoiser
    device: torch.device | str
    sampler_factory: Callable[[Any], vs.ImageVelocitySampler] | None = None
    strict: hs.StrictImageTransformer | None = None  # for transformer-internal arms and traces

    def sampler(self, schedule: Any = None) -> vs.ImageVelocitySampler:
        if self.sampler_factory is not None:
            return self.sampler_factory(schedule)
        return vs.ImageVelocitySampler(schedule, device=self.device)


@dataclass
class Checkpoint:
    name: str
    stage: str
    digest: str
    step: int | None = None
    kind: str | None = None
    shape: list[int] | None = None

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class AblationRun:
    """One run of the overlay: ordered checkpoints, kept tensors, guards, provenance."""

    label: str
    ablation: ImageAblation | None
    checkpoints: list[Checkpoint] = field(default_factory=list)
    tensors: dict[str, torch.Tensor] = field(default_factory=dict)
    guards: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)
    refused: dict[str, Any] | None = None
    layout: pl.PackedLayout | None = None
    step_inputs: list[dict[str, Any]] = field(default_factory=list)
    prompt_embeds: torch.Tensor | None = None
    output: torch.Tensor | None = None
    trajectory: dict[str, Any] | None = None  # sealed only for the strict run

    @property
    def case_id(self) -> str:
        return STRICT_LABEL if self.ablation is None else "ablation"

    def add(
        self,
        name: str,
        value: Any,
        stage: str,
        *,
        step: int | None = None,
        kind: str | None = None,
    ) -> None:
        if any(c.name == name for c in self.checkpoints):
            raise ValueError(f"checkpoint {name} recorded twice")
        if isinstance(value, torch.Tensor):
            tensor = value.detach().cpu().contiguous().clone()
            digest, shape = tensor_digest(tensor), list(tensor.shape)
            self.tensors[name] = tensor
        else:
            digest, shape = _sha256_json(value), None
        self.checkpoints.append(Checkpoint(name, stage, digest, step, kind, shape))

    def guard(self, name: str, fn: Callable[[], Any]) -> None:
        """Run one strict check; the strict run may not fail it, an ablated run records it.

        Only the errors the strict checks raise are recorded; anything else propagates.
        """

        try:
            fn()
        except GUARD_ERRORS as exc:
            if self.ablation is None:
                raise
            if self.guards.get(name, "pass") == "pass":  # keep the first refusal
                self.guards[name] = f"{type(exc).__name__}: {str(exc)[:240]}"
            return
        self.guards.setdefault(name, "pass")

    def artifact(self) -> dict[str, Any]:
        body = {
            "schema_version": SCHEMA_VERSION,
            "contract_id": CONTRACT_ID,
            "label": self.label,
            "case_id": self.case_id,
            "ablation": self.ablation.artifact() if self.ablation is not None else None,
            "checkpoints": [c.to_dict() for c in self.checkpoints],
            "guards": dict(self.guards),
            "refused": self.refused,
            "provenance": dict(self.provenance),
            "final_trajectory_sha256": (self.trajectory or {}).get("artifact_sha256"),
        }
        body["artifact_sha256"] = _sha256_json(body)
        return body


def _sha256_json(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


# --- hooks ---------------------------------------------------------------------------------


def _canvas_profile(ablation: ImageAblation | None) -> str:
    if ablation is None:
        return "released"
    return {("I5", "round16"): "round16", ("I5", "round64"): "round64"}.get(
        (ablation.row, ablation.arm), "no_min_area" if ablation.is_("I6") else "released"
    )


class _ChannelLastPacker(pp.ImagePatchPacker):
    """I7: rows hold ``(ph, pw, c)`` instead of ``(c, ph, pw)``; unpack inverts it."""

    def pack_image(self, latents: torch.Tensor) -> torch.Tensor:
        rows = super().pack_image(latents)
        b, n, _ = rows.shape
        return rows.view(b, n, pp.CHANNELS, 4).transpose(-1, -2).reshape(b, n, pp.WIDTH)

    def unpack_image(self, rows: torch.Tensor, latent_hw: tuple[int, int]) -> torch.Tensor:
        b, n, _ = rows.shape
        back = rows.reshape(b, n, 4, pp.CHANNELS).transpose(-1, -2).reshape(b, n, pp.WIDTH)
        return super().unpack_image(back.contiguous(), latent_hw)

    def provenance(self) -> dict[str, Any]:
        return {**super().provenance(), "ablation": "I7:channel_last"}


def _packer(ablation: ImageAblation | None) -> pp.ImagePatchPacker:
    if ablation is not None and ablation.is_("I7"):
        return _ChannelLastPacker()
    return pp.ImagePatchPacker()


@contextlib.contextmanager
def _swap(module: Any, name: str, value: Any) -> Iterator[None]:
    old = getattr(module, name)
    setattr(module, name, value)
    try:
        yield
    finally:
        setattr(module, name, old)


def _minus1_1_normalize(pixels: torch.Tensor) -> torch.Tensor:
    if pixels.dtype != torch.uint8:
        raise TypeError("pixels must be uint8 RGB")
    return pixels.float() / 127.5 - 1.0


def _minus1_1_denormalize(decoded: torch.Tensor) -> torch.Tensor:
    return ((decoded.float() + 1.0) / 2.0).clamp(0, 1)


def _round_uint8(unit: torch.Tensor) -> torch.Tensor:
    return (unit * 255).round().clamp(0, 255).to(torch.uint8)


@contextlib.contextmanager
def vae_variant(
    contract: iv.ImageVAEContract, ablation: ImageAblation | None
) -> Iterator[iv.ImageVAEContract]:
    """The VAE contract a run uses: the given one, or a probe contract for I15-I18.

    Changes to the shared VAE module (tiling) and to the contract's module functions (pixel
    normalization, output quantization) are undone on exit.
    """

    if ablation is None or ablation.row not in ("I15", "I16", "I17", "I18"):
        yield contract
        return
    vae = contract.vae
    if ablation.is_("I15"):
        probe = iv.ImageVAEContract(vae, tiled=contract.tiled, require_release=False)
        if ablation.arm == "none":
            probe.mean, probe.std = torch.zeros_like(contract.mean), torch.ones_like(contract.std)
        else:
            probe.mean = torch.zeros_like(contract.mean)
            probe.std = torch.full_like(contract.std, float(contract.std.mean()))
        yield probe
        return
    if ablation.is_("I16"):
        saved = {
            k: getattr(vae, k)
            for k in (
                "use_tiling",
                "tile_sample_min_height",
                "tile_sample_min_width",
                "tile_sample_min_overlap_height",
                "tile_sample_min_overlap_width",
            )
        }
        try:
            if ablation.arm == "untiled":
                vae.use_tiling = False
                yield iv.ImageVAEContract(vae, tiled=False, require_release=False)
            else:
                vae.tile_sample_min_overlap_height = saved["tile_sample_min_overlap_height"] // 2
                vae.tile_sample_min_overlap_width = saved["tile_sample_min_overlap_width"] // 2
                yield iv.ImageVAEContract(vae, tiled=True, require_release=False)
        finally:
            for k, v in saved.items():
                setattr(vae, k, v)
            contract.check_state()
        return
    if ablation.is_("I17"):
        with (
            _swap(iv, "normalize_pixels", _minus1_1_normalize),
            _swap(iv, "denormalize_pixels", _minus1_1_denormalize),
        ):
            yield contract
        return
    if ablation.is_("I18", "round"):
        with _swap(iv, "quantize_uint8", _round_uint8):
            yield contract
        return
    yield contract  # I18 resize_float acts after decode


def _shifted_grid(shift: float = 3.0) -> list[float]:
    grid = ps.config_sigmas()
    return [shift * s / (1 + (shift - 1) * s) for s in grid]


def schedule_for(ablation: ImageAblation | None) -> Any:
    if ablation is not None and ablation.is_("I3", "generic"):
        return ps.build_schedule([1 - i / 6 for i in range(6)] + [0.0])
    if ablation is not None and ablation.is_("I3", "shifted"):
        return ps.build_schedule(_shifted_grid())
    return ps.released_schedule()


def head_for(ablation: ImageAblation | None, step: int) -> int:
    """The PDD head step ``step`` runs under I1 (the step itself otherwise)."""

    if ablation is None or not ablation.is_("I1"):
        return step
    last = fp.NUM_PDD_HEADS - 1
    return {"previous": max(step - 1, 0), "next": min(step + 1, last), "shared": 0}[ablation.arm]


def _row_plan(layout: pl.PackedLayout, schedule: Any, ablation: ImageAblation | None) -> list:
    plan = ps.row_timestep_plan(layout, schedule)
    if ablation is not None and ablation.is_("I21", "shared"):
        out = []
        for t in schedule.timesteps.cpu():
            rows = torch.full((layout.sequence_length,), float(t), dtype=torch.float32)
            out.append(torch.unique(rows, sorted=True, return_inverse=True))
        return out
    if ablation is not None and ablation.is_("I21", "next_index"):
        return [plan[min(i + 1, len(plan) - 1)] for i in range(len(plan))]
    return plan


def _probe_layout(layout: pl.PackedLayout, ablation: ImageAblation | None) -> pl.PackedLayout:
    if ablation is None:
        return layout
    if ablation.is_("I8", "torch_grid"):
        positions = pg.packed_positions(
            layout.num_text_tokens,
            list(layout.reference_grids),
            layout.target_grid,
            layout.patch_size,
            axis="torch",
        )
        return dataclasses.replace(layout, position_ids=positions.position_ids)
    if ablation.is_("I8", "unscaled"):
        position_ids = layout.position_ids.clone()
        position_ids[layout.image_indices, 1:] /= pg.SPATIAL_SCALE
        return dataclasses.replace(layout, position_ids=position_ids)
    if ablation.is_("A1"):
        position_ids = layout.position_ids.clone()
        first_target = int(layout.image_indices[layout.num_reference_rows])
        position_ids[first_target, 1] += 1.0
        return dataclasses.replace(layout, position_ids=position_ids)
    if ablation.is_("I20"):
        tags = layout.token_tags.clone()
        text = layout.text_indices
        want = pl.TEXT_TAG if ablation.arm == "flip_text_row" else pl.IMAGE_TAG
        hits = (tags[text] == want).nonzero().flatten()
        if not hits.numel():
            raise NotApplicable(f"no text-sequence row carries tag {want}")
        row = int(text[hits[0]])
        tags[row] = pl.IMAGE_TAG if want == pl.TEXT_TAG else pl.TEXT_TAG
        return dataclasses.replace(layout, token_tags=tags)
    return layout


def _prepare(
    request: fc.ImageRequest,
    prepared: Sequence[fc.PreparedReference],
    plan: cv.CanvasPlan,
    ablation: ImageAblation | None,
) -> list[fc.PreparedReference]:
    out = list(prepared)
    if ablation is None:
        return out
    if ablation.is_("I9"):
        if len(out) < 2:
            raise NotApplicable("I9 needs two references")
        a, b = out[0], out[1]
        out[0] = dataclasses.replace(a, vae_image=b.vae_image)
        out[1] = dataclasses.replace(b, vae_image=a.vae_image)
    if ablation.is_("I10"):
        from PIL import Image

        height, width = plan.canvas
        out = [
            dataclasses.replace(
                r,
                vae_image=r.vae_image.resize(
                    (width, height), resample=Image.Resampling.LANCZOS, reducing_gap=None
                ),
            )
            for r in out
        ]
    return out


def _update(
    sampler: vs.ImageVelocitySampler,
    step: int,
    velocity: torch.Tensor,
    image_rows: torch.Tensor,
    r: int,
    ablation: ImageAblation | None,
) -> torch.Tensor:
    if ablation is not None and ablation.is_("I14"):
        return sampler.step(step, velocity, image_rows, 0, pdd_head=step)
    if ablation is None or not ablation.is_("I4"):
        return sampler.step(step, velocity, image_rows, r, pdd_head=step)
    sigma, sigma_next = sampler.sigma_pair(step, image_rows.device)
    v = (velocity[0] if velocity.ndim == 3 else velocity)[r:].float()
    x = image_rows[r:]
    if ablation.arm == "x0_blend":
        # the released velocity is v = x0 - noise (x' = x + (s - s') v), so
        x0 = x + sigma * v
        noise = x - (1 - sigma) * v
        image_rows[r:] = (1 - sigma_next) * x0 + sigma_next * noise
    else:
        dt = (sigma - sigma_next).to(torch.bfloat16)
        image_rows[r:] = (x.to(torch.bfloat16) + dt * v.to(torch.bfloat16)).float()
    sampler.step_index += 1
    return image_rows


def _resize(decoded: Any, plan: cv.CanvasPlan, ablation: ImageAblation | None) -> torch.Tensor:
    if ablation is not None and ablation.is_("I18", "resize_float") and plan.needs_resize:
        unit = torch.nn.functional.interpolate(
            decoded.unit.float(), size=plan.requested, mode="bicubic", antialias=True
        )
        return iv.quantize_uint8(unit.clamp(0, 1))
    return cv.resize_output(decoded.pixels, plan)


def _denoiser(ctx: AblationContext, ablation: ImageAblation | None) -> Any:
    """The denoiser of a run; transformer-internal arms get a view of the strict transformer."""

    if ablation is None or ablation.arm_spec.needs != "strict":
        return ctx.denoiser
    if ctx.strict is None:
        raise NotApplicable(f"{ablation.label} needs the strict transformer")
    return hs.StrictImageDenoiser(transformer_for(ctx.strict, ablation))


def transformer_for(
    strict: hs.StrictImageTransformer, ablation: ImageAblation | None
) -> hs.StrictImageTransformer:
    """The strict transformer, or the view an internal arm runs on."""

    if ablation is None or ablation.arm_spec.needs != "strict":
        return strict
    if ablation.is_("I2", "cast"):
        return AblatedImageTransformer.view(strict, heads=cast_heads(strict.heads))
    if ablation.is_("I22", "gather_before_head"):
        return AblatedImageTransformer.view(strict, gather_before_head=True)
    nodes = {
        ("A2", "native_qk_norm"): ("q_norm", "k_norm"),
        ("A6", "native_ffn_down"): ("ffn_down",),
        ("A6", "native_attention"): ("attention",),
    }[(ablation.row, ablation.arm)]
    return AblatedImageTransformer.view(strict, provider_nodes=nodes)


# --- the run -------------------------------------------------------------------------------


@torch.no_grad()
def run(
    request: fc.ImageRequest,
    text: fc.TextConditions,
    ctx: AblationContext,
    ablation: ImageAblation | None = None,
    *,
    prepared: Sequence[fc.PreparedReference] | None = None,
    label: str | None = None,
) -> AblationRun:
    """The chain under one ablation (``None``: strict); a declared refusal ends the run.

    A refusal is one of ``RUN_REFUSALS``; every other error propagates.

    ``text`` is the text stage output for this run: the strict presentation, or the caller's
    variant for the arms that need one (``Arm.needs == "text"``). Guard arms do not run here
    (:func:`guard_refusal`).
    """

    if ablation is not None:
        if ablation.arm_spec.kind != "run":
            raise AblationError(f"{ablation.label} is a guard arm; use guard_refusal")
        ablation.check_task(request.task)
    if text.prompt != request.prompt and not (ablation is not None and ablation.is_("I24")):
        raise ValueError("text conditions were computed for another prompt")
    out = AblationRun(label or (ablation.label if ablation else STRICT_LABEL), ablation)
    out.provenance["ablation"] = ablation.artifact() if ablation is not None else None
    out.provenance["case_id"] = out.case_id
    try:
        denoiser = _denoiser(ctx, ablation)
        with vae_variant(ctx.vae_contract, ablation) as contract:
            _run(request, text, ctx, ablation, prepared, contract, denoiser, out)
    except Exception as exc:
        if ablation is None or not is_run_refusal(ablation, exc):
            raise
        stage = out.checkpoints[-1].stage if out.checkpoints else "request"
        out.refused = {
            "after": stage,
            "after_checkpoint": out.checkpoints[-1].name if out.checkpoints else None,
            "by": type(exc).__name__,
            "message": str(exc)[:300],
        }
    return out


def _run(request, text, ctx, ablation, prepared, contract, denoiser, out: AblationRun) -> None:
    device = torch.device(ctx.device)
    edit_branch = request.task == "edit" and not (ablation and ablation.is_("I23", "edit_as_t2i"))
    base = (
        list(prepared)
        if prepared is not None
        else [fc.prepare_reference(r) for r in request.references]
    )
    out.add("request", fc._request_fields(request, [r.source_sha256 for r in base]), "request")
    plan = cv.resolve_canvas(
        request.height,
        request.width,
        request.min_generation_area,
        profile=_canvas_profile(ablation),
    )
    out.guard("canvas_contract", lambda: cv.check_strict(plan))
    refs = _prepare(request, base, plan, ablation) if edit_branch else []
    out.add(
        "media_preprocess",
        {
            "canvas": list(plan.canvas),
            "latent": list(plan.latent),
            "reference_vae_images": [fc.image_digest(r.vae_image) for r in refs],
            "reference_vision_images": [fc.image_digest(r.vision_image) for r in refs],
        },
        "media_preprocess",
    )
    out.add("text.token_ids", torch.tensor(text.token_ids, dtype=torch.long), "text_conditions")
    out.add("text.token_tags", text.text_token_tags.cpu().long(), "text_conditions")
    out.add("text.prompt_embeds", text.prompt_embeds, "text_conditions")

    generator = request.generator()
    ledger = rc.DrawLedger(generator)
    latents: list[torch.Tensor] = []
    records: list[dict[str, Any]] = []
    round_fp16 = not (ablation and ablation.is_("I11"))
    for i, prep in enumerate(refs):
        enc = contract.encode(
            fc.pil_to_uint8(prep.vae_image).unsqueeze(0), generator=generator, round_fp16=round_fp16
        )
        (draw,) = enc.record["generator"]["draws"]
        ledger.record(
            "posterior",
            i,
            (1, 24, *enc.record["geometry"]["latent"]),
            draw["before"],
            draw["after"],
        )
        latents.append(enc.tensor)
        records.append(enc.record)
        out.add(f"reference_encode.{i}", enc.tensor, "reference_encode")
    out.provenance["vae_tiling"] = records[0]["tiling"] if records else None

    refs_first = bool(ablation and ablation.is_("I12"))
    early_noise = (
        [ledger.draw("reference_noise", i, tuple(z.shape), device) for i, z in enumerate(latents)]
        if refs_first
        else None
    )
    target = rc.draw_target_noise(ledger, plan.latent, device)
    packer = _packer(ablation)
    target_rows = packer.pack_image(target)[0]
    tags = text.text_token_tags.cpu().long()
    grids = [(int(z.shape[-2]), int(z.shape[-1])) for z in latents]
    layout = pl.build_layout(tags, grids, plan.latent)
    cond = None
    if latents:
        level = 1.0 if ablation and ablation.is_("I13", "clean") else rc.REFERENCE_NOISE_LEVEL
        cond = rc.condition_references(
            latents,
            ledger=None if refs_first else ledger,
            noise=early_noise,
            layout=layout,
            device=device,
            packer=packer,
            level=level,
        )
    out.guard("draw_order", lambda: ledger.check_order(len(latents)))
    image_rows = cond.image_rows(target_rows) if cond is not None else target_rows
    out.add("reference_conditioning.target_noise", target, "reference_conditioning")
    if cond is not None:
        out.add("reference_conditioning.reference_rows", cond.rows, "reference_conditioning")
    out.add("reference_conditioning.image_rows", image_rows, "reference_conditioning")

    layout = _probe_layout(layout, ablation)
    out.layout = layout
    out.guard("layout_contract", lambda: pl.validate(layout))
    if text.source == "contract":  # tags derived from real token ids (not synthetic features)
        out.guard("token_tags_from_ids", lambda: _check_tags(layout, text.token_ids))
    for key in ("position_ids", "token_tags", "image_indices", "text_indices"):
        out.add(f"packed_layout.{key}", getattr(layout, key), "packed_layout")

    schedule = schedule_for(ablation)
    sampler = ctx.sampler(schedule if ablation is not None and ablation.is_("I3") else None)
    if ablation is not None and ablation.is_("I3"):
        out.guard("released_schedule", lambda: _same_schedule(schedule))
    row_plan = _row_plan(layout, sampler.schedule, ablation)
    out.add("schedule.sigmas", sampler.schedule.sigmas.cpu(), "schedule")
    out.add("schedule.timesteps", sampler.schedule.timesteps.cpu(), "schedule")

    recorder = _shadow_recorder(
        out, request, plan, text, refs, latents, cond, layout, target, contract
    )
    r = layout.num_reference_rows
    embeds = text.prompt_embeds.to(device)
    out.prompt_embeds = text.prompt_embeds.cpu()
    heads_run = []
    for i in range(sampler.schedule.num_model_evals):
        unique, indices = row_plan[i]
        head = head_for(ablation, i)
        heads_run.append(head)
        out.step_inputs.append(
            {
                "image_rows": image_rows.detach().cpu().clone(),
                "unique": unique,
                "indices": indices,
                "head": head,
            }
        )
        velocity = denoiser(image_rows, embeds, layout, unique, indices, head)
        image_rows = _update(sampler, i, velocity, image_rows, r, ablation)
        if cond is not None:
            out.guard("fixed_reference_rows", lambda: cond.check_fixed(image_rows, step=i))
        table = torch.cat([unique.float().cpu().view(-1), indices.float().cpu().view(-1)])
        out.add(f"step.{i}.timestep_table", table, "denoise", step=i, kind="timestep_table")
        v = velocity[0] if velocity.ndim == 3 else velocity
        out.add(f"step.{i}.velocity", v, "denoise", step=i, kind="velocity")
        out.add(f"step.{i}.generated_velocity", v[r:], "denoise", step=i, kind="generated_velocity")
        if r:
            out.add(
                f"step.{i}.reference_rows", image_rows[:r], "denoise", step=i, kind="reference_rows"
            )
        out.add(f"step.{i}.latent", image_rows[r:], "denoise", step=i, kind="latent")
        if recorder is not None:
            out.guard(
                "trajectory_recorder",
                lambda: recorder.record_step(
                    i,
                    pdd_head=head,
                    timestep_values=unique,
                    timestep_indices=indices,
                    velocity=velocity if velocity.ndim == 3 else velocity[None],
                    image_latents=image_rows[None],
                ),
            )
            if out.guards.get("trajectory_recorder", "pass") != "pass":
                recorder = None
    out.provenance["pdd_heads_run"] = heads_run
    out.provenance["denoiser"] = getattr(denoiser, "backend_id", type(denoiser).__name__)
    out.provenance["sampler"] = sampler.provenance()
    out.provenance["packer"] = packer.provenance()
    latents_out = packer.unpack_target(image_rows[None], r, plan.latent)
    out.add("unpack.latents", latents_out, "unpack")
    decoded = contract.decode(latents_out.float())
    out.add("decode.canvas_uint8", decoded.pixels, "decode")
    output = _resize(decoded, plan, ablation)
    out.add("resize.output_uint8", output, "resize")
    out.output = output
    # only the strict run seals a trajectory: an ablated run is never an R/R artifact
    if ablation is None and recorder is not None and len(recorder.records) == fp.NUM_PDD_HEADS:
        recorder.record_decoded(output, output_size=list(plan.requested))
        out.trajectory = recorder.seal()


def _same_schedule(schedule: Any) -> None:
    released = ps.released_schedule()
    if not (
        torch.equal(schedule.sigmas.cpu(), released.sigmas.cpu())
        and torch.equal(schedule.timesteps.cpu(), released.timesteps.cpu())
    ):
        raise ps.OffGridTimestep("sigma grid differs from the sealed PDD grid")


def _check_tags(layout: pl.PackedLayout, token_ids: Sequence[int]) -> None:
    from rl_engine.models.minimax_h3_image import text_presentation as tp

    expected = tp.expected_tags(token_ids)
    got = layout.token_tags[layout.text_indices].tolist()
    if got != expected:
        row = next(i for i, (a, b) in enumerate(zip(got, expected)) if a != b)
        raise ValueError(
            f"text row {row} carries tag {got[row]}, its token id gives {expected[row]}"
        )


def _shadow_recorder(out, request, plan, text, refs, latents, cond, layout, target, contract):
    """The trajectory recorder the strict chain would use; its refusal is a guard."""

    refs_block = []
    noise_digests: list[str] = []
    if cond is not None:
        for i, prep in enumerate(refs):
            refs_block.append(
                {
                    "source_sha256": prep.source_sha256,
                    "vae_input_shape": [3, prep.vae_image.size[1], prep.vae_image.size[0]],
                    "latent": list(latents[i].shape[-2:]),
                    "posterior_fp16_sha256": cond.digests["latents"][i],
                    "conditioned_rows_sha256": cond.digests["per_reference_rows"][i],
                }
            )
        noise_digests = list(cond.digests["noise"])
    holder: dict[str, Any] = {}

    def build() -> None:
        holder["recorder"] = tj.ImageTrajectoryRecorder(
            label=out.label,
            inputs=fc._trajectory_inputs(
                request,
                plan,
                text,
                refs_block,
                fc._vae_block(contract.mean, contract.std, contract.tiled),
                layout,
                cond.rows if cond is not None else None,
                target,
                noise_digests,
            ),
            provenance={"overlay": CONTRACT_ID},
        )

    out.guard("trajectory_inputs", build)
    return holder.get("recorder")


# --- comparison ----------------------------------------------------------------------------


def _relative(error: torch.Tensor, base: torch.Tensor) -> float:
    norm = float(base.norm())
    return float(error.norm()) / norm if norm else float(error.norm())


def _rows(t: torch.Tensor) -> torch.Tensor:
    return t[0] if t.ndim == 3 and t.shape[0] == 1 else t


def _row_identity(layout: pl.PackedLayout | None, image_row: int) -> dict[str, Any]:
    if layout is None:
        return {"image_row": image_row}
    packed = int(layout.image_indices[image_row])
    kind = int(layout.source_kind[packed])
    return {
        "image_row": image_row,
        "packed_row": packed,
        "source_kind": {v: k for k, v in pl.SOURCE_KINDS.items()}[kind],
        "reference_index": int(layout.reference_index[packed]),
        "modality_tag": int(layout.token_tags[packed]),
    }


def _first_row(a: torch.Tensor, b: torch.Tensor) -> int | None:
    rows = (_rows(a) != _rows(b)).flatten(1).any(-1).nonzero().flatten()
    return int(rows[0]) if rows.numel() else None


def compare(base: AblationRun, probe: AblationRun) -> dict[str, Any]:
    """What ``probe`` changed against ``base``: checkpoints, first drift, distances."""

    probe_by = {c.name: c for c in probe.checkpoints}
    base_by = {c.name: c for c in base.checkpoints}
    changed: list[str] = []
    first: dict[str, Any] | None = None
    for c in base.checkpoints:
        other = probe_by.get(c.name)
        if other is not None and other.digest == c.digest:
            continue
        changed.append(c.name)
        if first is None:
            first = {"checkpoint": c.name, "stage": c.stage, "step": c.step, "kind": c.kind}
            if other is None:
                first["missing_in_probe"] = True
            elif c.shape != other.shape:
                first["shape"] = {"strict": c.shape, "probe": other.shape}
            else:
                a, b = probe.tensors.get(c.name), base.tensors.get(c.name)
                if a is not None and b is not None:
                    first["max_abs"] = float((a.double() - b.double()).abs().max())
                    if c.kind in ("velocity", "reference_rows") or c.name.endswith("image_rows"):
                        row = _first_row(a, b)
                        if row is not None:
                            first["row"] = _row_identity(probe.layout, row)
                    elif c.kind in ("generated_velocity", "latent"):
                        row = _first_row(a, b)
                        if row is not None and probe.layout is not None:
                            r = probe.layout.num_reference_rows
                            first["row"] = _row_identity(probe.layout, r + row)
    extra = [c.name for c in probe.checkpoints if c.name not in base_by]
    steps = []
    for i in range(fp.NUM_PDD_HEADS):
        entry: dict[str, Any] = {"step": i}
        for kind in ("generated_velocity", "latent", "reference_rows"):
            key = f"step.{i}.{kind}"
            a, b = probe.tensors.get(key), base.tensors.get(key)
            if a is None or b is None:
                continue
            if a.shape != b.shape:
                entry[kind] = None
                continue
            err = a.double() - b.double()
            entry[kind] = _relative(err, b.double())
            entry[f"{kind}_max_abs"] = float(err.abs().max())
            entry[f"{kind}_bitwise"] = bool(torch.equal(a, b))
        steps.append(entry)
    decoded: dict[str, Any] = {}
    for key in ("unpack.latents", "resize.output_uint8"):
        a, b = probe.tensors.get(key), base.tensors.get(key)
        if a is None or b is None or a.shape != b.shape:
            decoded[key] = None if a is None or b is None else {"shape": list(a.shape)}
            continue
        err = a.double() - b.double()
        stats: dict[str, Any] = {
            "bitwise": bool(torch.equal(a, b)),
            "max_abs": float(err.abs().max()),
        }
        if a.dtype == torch.uint8:
            mse = float(err.pow(2).mean())
            stats["psnr_db"] = math.inf if mse == 0 else 10 * math.log10(255.0**2 / mse)
            stats["mean_abs"] = float(err.abs().mean())
        else:
            stats["rel_l2"] = _relative(err, b.double())
        decoded[key] = stats
    refused = {k: v for k, v in probe.guards.items() if v != "pass"}
    return {
        "label": probe.label,
        "ablation": probe.ablation.artifact() if probe.ablation is not None else None,
        "case_id": probe.case_id,
        "ran_to_end": probe.refused is None,
        "refused": probe.refused,
        "changed": changed,
        "probe_only": extra,
        "first_drift": first,
        "per_step": steps,
        "final": decoded,
        "strict_guards_refusing": refused,
        "pdd_heads_run": probe.provenance.get("pdd_heads_run"),
    }


def strict_equal(run_: AblationRun, chain_artifact: Mapping[str, Any]) -> dict[str, Any]:
    """A0: the overlay's strict run against a ``full_chain.run_chain`` artifact."""

    if run_.ablation is not None or run_.trajectory is None:
        raise AblationError("A0 compares the strict run, which seals a trajectory")
    drift = tj.first_drift(run_.trajectory, chain_artifact["trajectory"])
    return {
        "equal": drift is None,
        "first_drift": drift,
        "final_latent_sha256": run_.trajectory["final_latent_sha256"],
        "decoded_sha256": (run_.trajectory["decoded"] or {}).get("sha256"),
    }


def trace_step(
    ctx: AblationContext, run_: AblationRun, step: int, *, detail_blocks: Sequence[int] = (0,)
) -> hs.StepTrace:
    """Step ``step`` of ``run_`` again on its transformer with a kept node trace."""

    if ctx.strict is None:
        raise NotApplicable("node traces need the strict transformer")
    if run_.layout is None or step >= len(run_.step_inputs) or run_.prompt_embeds is None:
        raise ValueError(f"run {run_.label} did not reach step {step}")
    s = run_.step_inputs[step]
    inputs = hs.StepInputs(
        s["image_rows"][None].to(ctx.strict.device),
        run_.prompt_embeds,
        run_.layout,
        s["unique"],
        s["indices"],
        int(s["head"]),
    )
    transformer = transformer_for(ctx.strict, run_.ablation)
    _, trace = hs.run_strict(
        transformer,
        inputs,
        label=run_.label,
        keep_tensors=True,
        detail_blocks=frozenset(detail_blocks),
    )
    return trace


def node_first_drift(
    ctx: AblationContext, base: AblationRun, probe: AblationRun, step: int
) -> dict[str, Any] | None:
    """First operator where ``probe`` differs from ``base`` at ``step`` (strict traces)."""

    a = trace_step(ctx, base, step)
    b = trace_step(ctx, probe, step)
    drift = hs.first_drift(a, b, probe.layout)
    if drift is None:
        return None
    node = drift.get("node")
    if node and node in a.tensors and node in b.tensors:
        x, y = b.tensors[node], a.tensors[node]
        if x.shape == y.shape:
            drift["rel_l2"] = _relative(x.double() - y.double(), y.double())
    drift["step"] = step
    return drift
