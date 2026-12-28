# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Fixed image+text prompts, embedding rows and sampling context of the item-60 RL chain.

Prompts follow the K3.1 processor (``kimi_k3_vision_processing.py::make_image_prompt``): every image
is ``<|media_begin|> image WxH <|media_content|> <|media_pad|> <|media_end|>`` with ONE
``<|media_pad|>`` placeholder (id 163605) that the merge expands to the image's soft tokens. Images
go through the item-58 processor transcription (``prepare_image``: bicubic resize, pad, patch grid).

STAND-INS: the tokenizer files are not in the cache, so the text tokens (and the tokens of the
``image WxH`` string) are seeded draws from the fetched embedding window [2048, 6144); the media
special tokens use their REAL ids and REAL embedding rows (range-fetched into a separate cache,
see ``fetch_special_rows``). Sampling is restricted to the same window (a documented sampling
context), the selected-token logp is the full-vocabulary raw logp of the item-26 stand-in.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch import Tensor

from rl_engine.contracts.operators.k31_vision_merge import K31VisionMergeContract
from rl_engine.ops.multimodal.k31_vision_merge import expand_placeholders
from rl_engine.reference.multimodal.moonvit3d import MediaProcConfig, PreparedImage, prepare_image
from rl_engine.validation.k31_chain.weights import ChainWeights
from rl_engine.validation.k31_vision.moonvit_trace import synth_image

CONTRACT = K31VisionMergeContract()
BOS_ID, MEDIA_BEGIN, MEDIA_CONTENT, MEDIA_END, MEDIA_PAD = 163584, 163602, 163603, 163604, 163605
SPECIAL_WINDOW = (163584, 163606)
ENV_SPECIAL_DIR = "K31_MMRL_SPECIAL_ROWS"
DEFAULT_SPECIAL_DIR = "/root/autodl-tmp/work/scratch-k31-mmrl/mm_embed"
EMBED_NAME = "language_model.model.embed_tokens.weight.rows"

#: image sizes (height, width) of the #973 set used here; the processor decides the grid.
IMAGE_HW: Dict[str, Tuple[int, int]] = {
    "sq448": (448, 448),
    "sq448b": (448, 448),  # same grid as sq448, different pixels (the image-order swap ablation)
    "vga480x640": (480, 640),
    "odd37x100": (37, 100),
    "odd513x1023": (513, 1023),
    "wide100x20000": (100, 20000),
}
IMAGE_SEED = {n: 3000 + i for i, n in enumerate(IMAGE_HW)}


def special_dir() -> str:
    return os.environ.get(ENV_SPECIAL_DIR, DEFAULT_SPECIAL_DIR)


def special_available() -> Tuple[bool, str]:
    p = os.path.join(special_dir(), "special_rows.safetensors")
    m = os.path.join(special_dir(), "manifest.json")
    if not (os.path.isfile(p) and os.path.isfile(m)):
        return (
            False,
            f"special embedding rows missing in {special_dir()} (fetch_tensors --embed-rows)",
        )
    return True, ""


class MMEmbedder:
    """Embedding lookup over the two fetched row windows (text window + media specials)."""

    def __init__(self, weights: ChainWeights, device: str = "cuda"):
        from safetensors import safe_open

        ok, why = special_available()
        if not ok:
            raise FileNotFoundError(why)
        self.device = device
        self.text_window = tuple(weights.embed_window)
        self.text_rows = weights.embed_rows
        with safe_open(
            os.path.join(special_dir(), "special_rows.safetensors"), framework="pt"
        ) as f:
            self.special_rows = f.get_tensor(EMBED_NAME).to(device)
        self.manifest = json.load(open(os.path.join(special_dir(), "manifest.json")))
        ent = self.manifest["tensors"][EMBED_NAME]
        if tuple(ent["row_window"]) != SPECIAL_WINDOW:
            raise ValueError("special-rows window differs from the expected media-token window")
        self.table = torch.cat([self.text_rows, self.special_rows], dim=0)  # [4096 + 22, H]
        lo, hi = self.text_window
        self._n_text = hi - lo

    def index(self, ids: Tensor) -> Tensor:
        lo, hi = self.text_window
        slo, shi = SPECIAL_WINDOW
        ids = ids.to(torch.int64)
        in_text = (ids >= lo) & (ids < hi)
        in_spec = (ids >= slo) & (ids < shi)
        if not bool((in_text | in_spec).all()):
            raise ValueError("token id outside the fetched embedding windows")
        return torch.where(in_text, ids - lo, ids - slo + self._n_text)

    def __call__(self, ids: Tensor) -> Tensor:
        return self.table[self.index(ids.to(self.device))]


# --------------------------------------------------------------------------- prompts


@dataclass(frozen=True)
class PromptSpec:
    """Interleaved text / image segments; ``("t", n)`` = n text tokens, ``("i", name)`` = image."""

    name: str
    segments: Tuple[Tuple[str, object], ...]


@dataclass
class Prompt:
    spec: PromptSpec
    ids: Tensor  # int64 [S] unexpanded (one placeholder per image), CPU
    images: List[PreparedImage]
    grids: List[Tuple[int, int, int]]
    image_names: List[str]
    soft_counts: List[int]

    @property
    def expanded_len(self) -> int:
        return int(self.ids.numel()) - len(self.images) + sum(self.soft_counts)


def build_prompt(
    spec: PromptSpec,
    window: Tuple[int, int],
    seed: int,
    media: MediaProcConfig = MediaProcConfig(),
    image_cache: Optional[Dict[str, PreparedImage]] = None,
) -> Prompt:
    g = torch.Generator().manual_seed(seed)
    lo, hi = window

    def text(n: int) -> List[int]:
        return torch.randint(lo, hi, (n,), generator=g).tolist()

    cache = image_cache if image_cache is not None else {}
    ids: List[int] = [BOS_ID]
    images, grids, names, counts = [], [], [], []
    for kind, val in spec.segments:
        if kind == "t":
            ids += text(int(val))
        elif kind == "i":
            name = str(val)
            h, w = IMAGE_HW[name]
            if name not in cache:
                cache[name] = prepare_image(synth_image(h, w, IMAGE_SEED[name]), media)
            im = cache[name]
            ids += [MEDIA_BEGIN, *text(3), MEDIA_CONTENT, MEDIA_PAD, MEDIA_END]
            images.append(im)
            grids.append(im.grid_thw)
            names.append(name)
            counts.append(im.num_soft_tokens)
        else:
            raise ValueError(f"unknown segment kind {kind!r}")
    return Prompt(spec, torch.tensor(ids, dtype=torch.int64), images, grids, names, counts)


# fixtures -----------------------------------------------------------------------------------
#: WS1 fixture: three requests, one with > 2048 expanded tokens (the DSA layer really selects).
WS1_SPECS = (
    PromptSpec("A_vga", (("t", 30), ("i", "vga480x640"), ("t", 10))),
    PromptSpec("B_two", (("t", 20), ("i", "odd37x100"), ("t", 6), ("i", "sq448"), ("t", 12))),
    PromptSpec(
        "C_long",
        (("t", 40), ("i", "odd513x1023"), ("t", 20), ("i", "wide100x20000"), ("t", 30),
         ("i", "sq448"), ("t", 24), ("i", "sq448b"), ("t", 8)),
    ),  # fmt: skip
)
#: RL fixture: two prompts, G samples each.
RL_SPECS = (
    PromptSpec("P0_sq", (("t", 24), ("i", "sq448"), ("t", 12))),
    PromptSpec("P1_two", (("t", 16), ("i", "odd37x100"), ("t", 8), ("i", "vga480x640"), ("t", 8))),
)
TEXT_ONLY_SPECS = (
    PromptSpec("T0", (("t", 300),)),
    PromptSpec("T1", (("t", 460),)),
)


# --------------------------------------------------------------------------- sampling context


@dataclass(frozen=True)
class SamplingContext:
    """Fixed sampling context shared by every rollout (recorded in the results)."""

    temperature: float = 1.0
    top_p: float = 0.95
    window: Tuple[int, int] = (2048, 6144)  # sampled ids are restricted to the fetched rows
    base_seed: int = 20261207
    gen_tokens: int = 12

    def seed_of(self, seq: int) -> int:
        return self.base_seed + 7919 * (seq + 1)

    def describe(self) -> dict:
        return {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "vocab_window": list(self.window),
            "base_seed": self.base_seed,
            "per_sequence_seed": "base_seed + 7919 * (seq + 1)",
            "gen_tokens": self.gen_tokens,
            "logp_semantics": "raw model logp (T=1, no top-p renorm) of the sampled token",
        }


@dataclass
class Seq:
    """One request/sample: prompt + the tokens sampled for it."""

    index: int  # canonical sequence index
    prompt: Prompt
    group: int  # prompt id (advantage group)
    gen: List[int] = field(default_factory=list)

    @property
    def ids(self) -> Tensor:
        return torch.cat([self.prompt.ids, torch.tensor(self.gen, dtype=torch.int64)])

    @property
    def input_len(self) -> int:
        """Rows fed to the model (the last generated token is never an input)."""
        return self.prompt.expanded_len + max(len(self.gen), 1) - 1


def make_seqs(prompts: Sequence[Prompt], samples_per_prompt: int) -> List[Seq]:
    out = []
    for gi, p in enumerate(prompts):
        for _ in range(samples_per_prompt):
            out.append(Seq(len(out), p, gi))
    return out


def merged_labels(seq: Seq, n_gen: int) -> Tensor:
    """Contract RL labels of the input rows of ``seq`` (CPU int64): the sampled token on the rows
    that predict it, ``-100`` on prompt rows and soft tokens (the merge writes -100 on soft rows).
    """
    lp = seq.prompt.expanded_len
    n_rows = lp + n_gen - 1
    lab = torch.full((n_rows,), -100, dtype=torch.int64)
    gen = torch.tensor(seq.gen[:n_gen], dtype=torch.int64)
    lab[lp - 1 : lp - 1 + n_gen] = gen
    return lab


def expand_to_rows(ids_unexpanded: Tensor, prompt: Prompt) -> Tuple[Tensor, Tensor]:
    """Expanded input ids and soft mask (CPU) of an unexpanded id vector (one placeholder each)."""
    e = expand_placeholders(ids_unexpanded, prompt.grids, CONTRACT)
    return e.input_ids, e.image_ids >= 0


__all__ = [
    "CONTRACT",
    "IMAGE_HW",
    "MMEmbedder",
    "Prompt",
    "PromptSpec",
    "RL_SPECS",
    "SamplingContext",
    "Seq",
    "TEXT_ONLY_SPECS",
    "WS1_SPECS",
    "build_prompt",
    "make_seqs",
    "merged_labels",
    "special_available",
]
