# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Caption contract helpers for Vidu S3 (RFC #1015 row 30).

The released engine encodes a caption with the encoder half of
``google/t5gemma-9b-9b-prefixlm-it`` (``transformers`` ``T5GemmaEncoderModel``,
SDPA attention, bf16, ``max_length`` 4096, right padding), keeps the hidden
states of the non-pad tokens (3584 wide), and the backbone's caption embedding
``y_proj`` maps them to the 4096-wide caption stream. Encoded captions are
cached by prompt text. This module holds the pieces the row 30 gate and tests
share: a tiny random-weight T5Gemma-config encoder (same classes and attention
path as the released one), batch / padding placements, the float64 reference
for the projection, and a prompt-keyed caption-state cache with counters.

No released weight, tokenizer or vocabulary is used here; text is tokenized by
a hash tokenizer so the fixture stays plain text.
"""

from __future__ import annotations

import contextlib
import pathlib
import zlib
from collections import OrderedDict
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import Tensor

from rl_engine.validation.models.vidu_s3_trajectory import tensor_digest

PROMPT_FIXTURE = (
    pathlib.Path(__file__).resolve().parents[3]
    / "tests"
    / "fixtures"
    / "vidu_s3"
    / "row30_prompts.txt"
)

# Released contract (engine commit 8bbc0e7fa769, ``engine/text_encoder/t5gemma.py``,
# ``configs/engine/*_infer.yaml``, ``CaptionEmbedding`` in the transformer layers).
RELEASED = {
    "encoder": "google/t5gemma-9b-9b-prefixlm-it (encoder half, T5GemmaEncoderModel)",
    "dtype": "bf16",
    "attn_implementation": "sdpa",
    "max_length": 4096,
    "tokenizer_padding_side": "right",
    "padding": "only for a list of captions (a single string is not padded)",
    "truncation": True,
    "encoder_layers": 42,
    "encoder_hidden": 3584,
    "text_dim": 3584,
    "caption_hidden": 4096,
    "caption_length": 4096,
    "pipeline_stages": 4,
}

PAD, EOS, BOS = 0, 1, 2


def released_pp4_split(num_layers: int = 42, stages: int = 4) -> list[range]:
    """Layer ranges of the released PP4 text encoder (same arithmetic as the engine).

    Contiguous stages; the first ``num_layers % stages`` stages hold one extra
    layer. Stage 0 also holds ``embed_tokens`` and ``rotary_emb``, the last stage
    ``norm``. Recorded here for the note; this module does not re-implement the
    pipeline itself.
    """
    count, extra = divmod(num_layers, stages)
    out = []
    for index in range(stages):
        first = index * count + min(index, extra)
        out.append(range(first, first + count + (index < extra)))
    return out


def load_prompts(path: pathlib.Path = PROMPT_FIXTURE) -> list[str]:
    lines = [ln.strip() for ln in path.read_text().splitlines()]
    return [ln for ln in lines if ln and not ln.startswith("#")]


# ----------------------------------------------------------------------------- tokenizer


class HashTokenizer:
    """Whitespace words -> ids by crc32; BOS first, right padding, truncation.

    Mirrors the released call shape (``truncation=True, max_length``, right
    padding) without a vocabulary file.
    """

    def __init__(self, vocab_size: int = 512):
        self.vocab_size = vocab_size

    def ids(self, text: str, max_length: int) -> list[int]:
        words = text.split()
        out = [BOS] + [3 + zlib.crc32(w.encode()) % (self.vocab_size - 3) for w in words]
        return out[:max_length]

    def __call__(
        self,
        texts: Sequence[str],
        *,
        max_length: int,
        padding: bool,
        pad_to: int | None = None,
    ) -> tuple[Tensor, Tensor]:
        rows = [self.ids(t, max_length) for t in texts]
        width = max(len(r) for r in rows) if padding else len(rows[0])
        if not padding and len(rows) != 1:
            raise ValueError("unpadded encoding takes one caption")
        if pad_to is not None:
            width = max(width, min(pad_to, max_length))
        ids = torch.zeros(len(rows), width, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, r in enumerate(rows):
            ids[i, : len(r)] = torch.tensor(r)
            mask[i, : len(r)] = 1
        return ids, mask


class HFTokenizer(HashTokenizer):
    """Released tokenizer (``AutoTokenizer``) behind the same call shape; right padding."""

    def __init__(self, path: str):
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(path)
        self.tok.padding_side = "right"
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else PAD

    def ids(self, text: str, max_length: int) -> list[int]:
        return list(self.tok(text, truncation=True, max_length=max_length)["input_ids"])

    def __call__(self, texts, *, max_length, padding, pad_to=None):
        ids, mask = super().__call__(texts, max_length=max_length, padding=padding, pad_to=pad_to)
        ids[mask == 0] = self.pad_id
        return ids, mask


# ----------------------------------------------------------------------------- encoder


def tiny_encoder(
    *,
    attn: str = "sdpa",
    layers: int = 4,
    hidden: int = 64,
    vocab: int = 512,
    seed: int = 0,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.bfloat16,
) -> torch.nn.Module:
    """Random-weight encoder half with the released encoder's classes and settings.

    Same ``T5GemmaEncoderModel`` code path, GQA, alternating sliding / full
    layers, logit softcapping and ``sliding_window`` 4096 as the 9B config; only
    sizes are small. Weights come from a seeded CPU generator so two attention
    implementations see identical parameters.
    """
    from transformers.models.t5gemma.configuration_t5gemma import T5GemmaConfig, T5GemmaModuleConfig
    from transformers.models.t5gemma.modeling_t5gemma import T5GemmaEncoderModel

    kinds = ["sliding_attention", "full_attention"]
    mc = dict(
        hidden_size=hidden,
        intermediate_size=2 * hidden,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=hidden // 4,
        vocab_size=vocab,
        query_pre_attn_scalar=hidden // 4,
        sliding_window=4096,
        max_position_embeddings=8192,
        attn_logit_softcapping=50.0,
        final_logit_softcapping=30.0,
        layer_types=[kinds[i % 2] for i in range(layers)],
    )
    cfg = T5GemmaConfig(
        encoder=T5GemmaModuleConfig(**mc),
        decoder=T5GemmaModuleConfig(**mc, is_decoder=True, cross_attention_hidden_size=hidden),
        is_encoder_decoder=False,
        pad_token_id=PAD,
    )
    model = T5GemmaEncoderModel._from_config(cfg, attn_implementation=attn, dtype=dtype)
    g = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim > 1:
                p.copy_((0.3 * torch.randn(p.shape, generator=g)).to(p.dtype))
    return model.encoder.eval().requires_grad_(False).to(device)


def load_encoder(
    path: str, *, device: str = "cuda", dtype: torch.dtype = torch.bfloat16, attn: str = "sdpa"
) -> torch.nn.Module:
    """Released loading recipe (encoder half of a T5Gemma checkpoint), single device."""
    from transformers import AutoConfig
    from transformers.models.t5gemma.modeling_t5gemma import T5GemmaEncoderModel

    class _EncoderOnly(T5GemmaEncoderModel):
        _keys_to_ignore_on_load_unexpected = [r"^(model\.)?(decoder|lm_head)\."]

    config = AutoConfig.from_pretrained(path)
    config.is_encoder_decoder = False
    model = _EncoderOnly.from_pretrained(path, config=config, dtype=dtype, attn_implementation=attn)
    return model.encoder.eval().requires_grad_(False).to(device)


@torch.inference_mode()
def encode(
    encoder: torch.nn.Module,
    ids: Tensor,
    mask: Tensor,
    *,
    with_layers: bool = False,
) -> tuple[Tensor, tuple[Tensor, ...]]:
    dev = next(encoder.parameters()).device
    out = encoder(
        input_ids=ids.to(dev), attention_mask=mask.to(dev), output_hidden_states=with_layers
    )
    return out.last_hidden_state, tuple(out.hidden_states or ())


def valid(hidden: Tensor, mask: Tensor, i: int) -> Tensor:
    """Non-pad rows of caption ``i`` (what the backbone receives: ``prompt[mask]``)."""
    return hidden[i][mask[i].to(hidden.device, torch.bool)]


@dataclass
class Placement:
    name: str
    texts: list[str]
    index: int  # row of the caption under test
    padding: bool = True
    pad_to: int | None = None


def placements(
    prompts: Sequence[str], target: int, *, bucket: int | None = None
) -> list[Placement]:
    """Alone, with a longer / shorter neighbour on either side, the whole fixture, a pad bucket."""
    t = prompts[target]
    others = [p for i, p in enumerate(prompts) if i != target]
    longest = max(others, key=lambda p: len(p.split()))
    shortest = min(others, key=lambda p: len(p.split()))
    rest = list(prompts)
    out = [
        Placement("alone", [t], 0, padding=False),
        Placement("pair_long_after", [t, longest], 0),
        Placement("pair_long_before", [longest, t], 1),
        Placement("pair_short_after", [t, shortest], 0),
        Placement("pair_short_before", [shortest, t], 1),
        Placement("fixture", rest, target),
        Placement("fixture_reversed", rest[::-1], len(rest) - 1 - target),
    ]
    if bucket:
        out.append(Placement("alone_bucket", [t], 0, padding=True, pad_to=bucket))
    return out


def encode_placement(
    encoder: torch.nn.Module,
    tok: HashTokenizer,
    pl: Placement,
    *,
    max_length: int,
    with_layers: bool = False,
) -> tuple[Tensor, tuple[Tensor, ...]]:
    ids, mask = tok(pl.texts, max_length=max_length, padding=pl.padding, pad_to=pl.pad_to)
    hidden, layers = encode(encoder, ids, mask, with_layers=with_layers)
    n = int(mask[pl.index].sum())
    return hidden[pl.index, :n], tuple(h[pl.index, :n] for h in layers)


@contextlib.contextmanager
def sdpa_calls() -> Iterator[list[dict]]:
    """Record every ``scaled_dot_product_attention`` call (mask present, shapes) in the block."""
    seen: list[dict] = []
    original = F.scaled_dot_product_attention

    def spy(q, k, v, attn_mask=None, *args, **kwargs):
        seen.append(
            {
                "mask": attn_mask is not None,
                "gqa": bool(kwargs.get("enable_gqa", False)),
                "q": list(q.shape),
                "k": list(k.shape),
            }
        )
        return original(q, k, v, attn_mask, *args, **kwargs)

    F.scaled_dot_product_attention = spy  # type: ignore[assignment]
    try:
        yield seen
    finally:
        F.scaled_dot_product_attention = original  # type: ignore[assignment]


def sdpa_call_kinds(
    encoder: torch.nn.Module, tok: HashTokenizer, texts: Sequence[str], *, max_length: int
) -> dict:
    """Whether the attention calls of caption ``texts[0]`` alone vs batched carry a mask."""
    out = {}
    for name, batch, padding in (("alone", texts[:1], False), ("batched", texts, True)):
        ids, mask = tok(batch, max_length=max_length, padding=padding)
        with sdpa_calls() as calls:
            encode(encoder, ids, mask)
        out[name] = {
            "calls": len(calls),
            "with_mask": sum(c["mask"] for c in calls),
            "enable_gqa": sum(c["gqa"] for c in calls),
            "q_shape": calls[0]["q"] if calls else None,
        }
    return out


def same_bytes(a: Tensor, b: Tensor) -> bool:
    """Byte equality; ``torch.equal`` would call ``+0`` and ``-0`` the same."""
    return a.dtype == b.dtype and a.shape == b.shape and tensor_digest(a) == tensor_digest(b)


def first_divergence(a: Sequence[Tensor], b: Sequence[Tensor]) -> dict | None:
    """First hidden-state index (0 = embeddings) where two layer stacks differ in bytes."""
    for i, (x, y) in enumerate(zip(a, b)):
        if not same_bytes(x, y):
            return {"hidden_index": i, "max_abs_diff": float((x.float() - y.float()).abs().max())}
    return None


def invariance(
    encoder: torch.nn.Module,
    tok: HashTokenizer,
    prompts: Sequence[str],
    *,
    max_length: int,
    bucket: int | None = None,
) -> list[dict]:
    """Per caption and placement: bytes of the caption states vs the caption alone."""
    rows = []
    for target, text in enumerate(prompts):
        pls = placements(prompts, target, bucket=bucket)
        ref, ref_layers = encode_placement(
            encoder, tok, pls[0], max_length=max_length, with_layers=True
        )
        for pl in pls[1:]:
            got, layers = encode_placement(
                encoder, tok, pl, max_length=max_length, with_layers=True
            )
            same = same_bytes(ref, got)
            rows.append(
                {
                    "caption": target,
                    "tokens": ref.shape[0],
                    "placement": pl.name,
                    "padded_to": int(
                        tok(pl.texts, max_length=max_length, padding=pl.padding, pad_to=pl.pad_to)[
                            0
                        ].shape[1]
                    ),
                    "equal": same,
                    "alone_digest": tensor_digest(ref),
                    "digest": tensor_digest(got),
                    "first_divergence": None if same else first_divergence(ref_layers, layers),
                }
            )
    return rows


# ----------------------------------------------------------------------------- projection


def project(x: Tensor, weight: Tensor, bias: Tensor | None) -> Tensor:
    """``y_proj``: ``nn.Linear(text_dim, hidden)`` in the weight dtype."""
    return F.linear(x, weight, bias)


def projection_check(y: Tensor, x: Tensor, weight: Tensor, bias: Tensor | None) -> dict:
    """Compare ``y`` with the float64 evaluation of the same bf16 operands.

    Allowed error per element: half a bf16 ulp of the result (``2**-8`` relative,
    covers the final rounding with margin) plus the worst-case fp32 accumulation
    bound ``n * 2**-24 * sum_k |x_k w_k|``. ``max_ulp`` is the observed error in
    bf16 units of the reference magnitude.
    """
    x64, w64 = x.double().cpu(), weight.double().cpu()
    ref = x64 @ w64.T
    spread = x64.abs() @ w64.abs().T
    if bias is not None:
        ref = ref + bias.double().cpu()
        spread = spread + bias.double().cpu().abs()
    n = x.shape[-1]
    allowed = 2.0**-8 * ref.abs() + n * 2.0**-24 * spread
    err = (y.double().cpu() - ref).abs()
    scale = ref.abs().clamp_min(torch.finfo(torch.float64).tiny)
    return {
        "elements": int(err.numel()),
        "max_abs_err": float(err.max()),
        "max_rel_err": float((err / scale).max()),
        "max_err_over_allowed": float((err / allowed).max()),
        "within_tolerance": bool((err <= allowed).all()),
    }


# ----------------------------------------------------------------------------- cache


@dataclass
class CaptionStateCache:
    """Caption states by prompt text (the released ``PromptUpdates`` cache, bounded LRU).

    ``encode`` runs only for text not held; a changed prompt is a different key, so
    its states are encoded afresh and the old entry is left for a later return.
    """

    encode: Callable[[str], Tensor]
    capacity: int = 8
    entries: OrderedDict[str, Tensor] = field(default_factory=OrderedDict)
    encodes: int = 0
    hits: int = 0
    log: list[tuple[str, str]] = field(default_factory=list)

    def get(self, text: str) -> Tensor:
        if text in self.entries:
            self.entries.move_to_end(text)
            self.hits += 1
            self.log.append(("hit", text))
            return self.entries[text]
        states = self.encode(text)
        self.encodes += 1
        self.log.append(("encode", text))
        self.entries[text] = states
        if len(self.entries) > self.capacity:
            self.entries.popitem(last=False)
        return states


# ----------------------------------------------------------------------------- driver


class CountingConditionCache:
    """Wraps the row 13 ``ConditionCache``; counts caption KV hits and stores."""

    def __init__(self) -> None:
        from rl_engine.models.vidu_s3.kv_cache import ConditionCache

        self.inner = ConditionCache()
        self.lookups = 0
        self.hits = 0
        self.stores: list[dict] = []

    def caption_kv(self, prompt_key):
        self.lookups += 1
        kv = self.inner.caption_kv(prompt_key)
        self.hits += kv is not None
        return kv

    def store_caption(self, prompt_key, kv) -> None:
        self.inner.store_caption(prompt_key, kv)
        self.stores.append(
            {
                "prompt_key": prompt_key,
                "digest": tensor_digest(torch.cat([torch.cat([k, v]).flatten() for k, v in kv])),
            }
        )

    def __getattr__(self, name):  # reference_kv / store_references and the rest
        return getattr(self.inner, name)


def run_driver(
    texts: dict[int, str],
    states: CaptionStateCache,
    weight: Tensor,
    bias: Tensor | None,
    *,
    chunks: int = 5,
    variant: str = "avatar-pro",
    device: torch.device | str = "cpu",
) -> dict:
    """Stream a tiny Avatar session whose prompts are ``texts`` (chunk -> text).

    Caption states come from ``states`` (encoder run only on a miss) and go
    through ``y_proj`` into the caption stream. Returns the row 13 caption-KV
    counters and the final-latent digest.
    """
    from dataclasses import replace

    from rl_engine.models.vidu_s3 import streaming as S

    cfg = S.tiny_config(variant)
    fx = S.random_fixture(cfg, seed=2, device=device)
    base = S.random_inputs(cfg, chunks=chunks, seed=5, device=device)
    prompts: list[Tensor | None] = [None] * (chunks + 1)
    for chunk, text in sorted(texts.items()):
        prompts[chunk] = project(states.get(text), weight, bias).to(device)
    inputs = replace(base, prompts=tuple(prompts))
    holder: list[CountingConditionCache] = []

    def factory() -> CountingConditionCache:
        holder.append(CountingConditionCache())
        return holder[0]

    original = S.ConditionCache
    S.ConditionCache = factory  # type: ignore[assignment,misc]
    try:
        ro = S.rollout(fx, inputs, record_layers=False)
    finally:
        S.ConditionCache = original  # type: ignore[misc]
    cond = holder[0]
    return {
        "lookups": cond.lookups,
        "hits": cond.hits,
        "stores": cond.stores,
        "final_latent": tensor_digest(ro.latents[-1]),
    }
