# SPDX-License-Identifier: Apache-2.0
"""Checkpoint-name views of the tensors SGLang loaded, without copies.

The strict model reads weights by their HF checkpoint names. SGLang renames a few
tensors and packs six attention projections into one ``qkvr`` weight
(``Inkling2ForConditionalGeneration.load_weights``); every packed shard is a
contiguous row range, so it is returned as a view. Online updates go through the
same ``load_weights`` and write these storages in place.

``post_load_weights`` keeps raw tensors raw for this profile: AttnRes queries are
scaled into a separate cache (``Inkling2AttnRes._scaled_queries``) and the loop
controllers are re-pointed at rows of a stacked tensor. ``verify_against_checkpoint``
checks every view against the checkpoint bits, so a layout change is caught rather
than assumed.

Under tensor parallelism a view is this rank's shard, except for the tensors every rank
reads whole (``parallel.WholeTensors``).
"""

from collections.abc import Callable, Iterable, Mapping

import torch

PROJECTIONS = ("wq_du", "wk_dv", "wv_dv", "wr_du", "gate_attn", "attn_sink_proj")


def sglang_param_name(checkpoint_name: str) -> tuple[str, int | None]:
    """The SGLang parameter a checkpoint tensor loads into, and its qkvr shard."""
    name = checkpoint_name.removeprefix("model.")
    name = name.replace(".embed.weight", ".embed_tokens.weight")
    name = name.replace(".unembed.weight", ".lm_head.weight")
    name = name.replace(".embed_tokens.embed_norm.", ".embed_norm.")
    name = name.replace(".embed.embed_norm.", ".embed_norm.")
    shard = None
    for i, projection in enumerate(PROJECTIONS):
        if f".attn.{projection}." in name:
            name = name.replace(f".{projection}.", ".qkvr.")
            shard = i
            break
    for leaf in ("w13_weight", "w2_weight"):
        name = name.replace(f".mlp.{leaf}", f".mlp.experts.{leaf}")
    return name, shard


class SGLangWeightViews:
    """``get(checkpoint_name)`` over the SGLang model's parameters as they are now.

    The parameter table is read once; ``storage_signature()`` tells whether any
    parameter has since been given new storage (then the views must be rebuilt).

    ``whole`` (tensor parallelism, by SGLang parameter name): read instead of the shard.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        whole: Mapping[str, torch.Tensor] | None = None,
        rank: int = 0,
        size: int = 1,
    ):
        self.model = model
        self.whole = whole or {}
        self.rank, self.size = rank, size
        self.params = dict(model.named_parameters())
        self.signature = self.storage_signature()
        self.handed: list[torch.Tensor] = []

    def mark_updated(self) -> None:
        """Bump the version counter of every view handed out (no data change).

        SGLang's loaders write ``param.data.copy_(...)``; ``param.data`` is a new tensor
        object with its own version counter, so the views the strict model holds would
        keep their version, and caches keyed on it (FP32 norm weights, concatenated
        projections) would serve the old weights after an online update."""
        from torch.autograd.graph import increment_version

        for tensor in self.handed:
            try:
                increment_version(tensor)
            except RuntimeError:  # inference tensors have no version counter (and no cache)
                pass

    def storage_signature(self) -> tuple:
        return tuple(
            (name, p.data.data_ptr(), tuple(p.data.shape)) for name, p in self.params.items()
        )

    def current(self) -> bool:
        """True while every parameter object and storage is the one these views read."""
        now = dict(self.model.named_parameters())
        if now.keys() != self.params.keys() or any(now[k] is not v for k, v in self.params.items()):
            return False
        return self.storage_signature() == self.signature

    def _qkvr_rows(self, param_name: str, shard: int) -> tuple[int, int]:
        attn = self.model.get_submodule(param_name.rsplit(".qkvr.", 1)[0])
        sizes: list[int] = list(attn.split_sizes)  # type: ignore[arg-type]
        return sum(sizes[:shard]), sizes[shard]

    def get(self, checkpoint_name: str) -> torch.Tensor:
        name, shard = sglang_param_name(checkpoint_name)
        if name not in self.params:
            raise KeyError(f"{checkpoint_name}: no SGLang parameter {name}")
        data = self.whole[name] if name in self.whole else self.params[name].data
        if shard is not None:
            if not name.endswith(".weight"):
                raise KeyError(f"{checkpoint_name}: packed bias shards are not in this profile")
            start, size = self._qkvr_rows(name, shard)
            data = data.narrow(0, start, size)
        self.handed.append(data)
        return data

    def expected(self, checkpoint_name: str, tensor: torch.Tensor) -> torch.Tensor:
        """The part of a checkpoint tensor that ``get`` should return on this rank."""
        name, shard = sglang_param_name(checkpoint_name)
        if self.size == 1 or name in self.whole:
            return tensor
        if shard is not None:
            return tensor.chunk(self.size)[self.rank]
        from rl_engine.integrations.common.inkling2_weight_sync import SGLangPlacement, sglang_local

        return sglang_local(name, tensor, SGLangPlacement.for_tp_rank(self.rank, self.size))


def strict_weights_from(config, get: Callable[[str], torch.Tensor]):
    """The strict model's weight tree over ``get(name)`` (names without ``model.llm.``)."""
    from rl_engine.models.inkling2.strict.weights import build_weights

    return build_weights(config, get)


def _bytes(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().reshape(-1).view(torch.uint8)


def verify_against_checkpoint(
    views: SGLangWeightViews, model_dir: str, names: Iterable[str] | None = None
) -> dict:
    """Bitwise compare each view with the checkpoint tensor; returns a summary."""
    import json

    from safetensors import safe_open

    index = json.load(open(f"{model_dir}/model.safetensors.index.json"))["weight_map"]
    wanted = (
        sorted(names)
        if names is not None
        else sorted(n for n in index if n.startswith("model.llm."))
    )
    by_file: dict = {}
    for n in wanted:
        by_file.setdefault(index[n], []).append(n)
    mismatched, checked = [], 0
    for file, group in sorted(by_file.items()):
        with safe_open(f"{model_dir}/{file}", "pt", device="cpu") as f:
            for n in group:
                ref = views.expected(n, f.get_tensor(n))
                got = views.get(n)
                same = (
                    got.shape == ref.shape
                    and got.dtype == ref.dtype
                    and torch.equal(_bytes(got.cpu()), _bytes(ref))
                )
                checked += 1
                if not same:
                    mismatched.append(
                        {
                            "name": n,
                            "got": [list(got.shape), str(got.dtype)],
                            "ref": [list(ref.shape), str(ref.dtype)],
                        }
                    )
    return {"checked": checked, "mismatched": mismatched}
