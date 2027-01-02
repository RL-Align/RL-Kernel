# SPDX-License-Identifier: Apache-2.0
"""SGLang ``EntryClass`` override for ``Inkling2LoopForConditionalGeneration``.

SGLang's registry keys model classes by ``__name__``, so the subclass keeps the
architecture name the checkpoint declares.

``passthrough``: the native SGLang model, unchanged (proves the package loads
with Miles' flags and is bitwise neutral).

``strict``: SGLang still builds, loads and updates its own parameters and owns
scheduling, paging and sampling; the forward runs the shared strict model
(``rl_engine.models.inkling2.strict``) on views of those parameters and of
SGLang's per-visit KV / conv-state slots, and the returned logprobs come from
the strict head (``logprob.py``). Prefill CUDA graphs are off in this mode; decode
CUDA graphs stay on only with ``RL_KERNEL_INKLING2_SGLANG_DECODE_GRAPH=1`` under
ARITH v2/v3 (the graph-safe decode), and are off otherwise. ``--tp-size N`` splits
attention heads and experts over N ranks with the bits of one GPU (``parallel.py``);
data, pipeline and context parallelism are refused.

Both modes fill SGLang's ``--enable-return-routed-experts`` rows with one route per logical
visit (``route_capture.py``).
"""

import itertools
import json
import logging
import os
from typing import TYPE_CHECKING

import torch
from sglang.srt.models.inkling2 import Inkling2LoopForConditionalGeneration as _NativeInkling2Loop

if TYPE_CHECKING:
    from rl_engine.models.inkling2.strict import StrictInkling2Model

logger = logging.getLogger(__name__)


def _restrict_cuda_graphs(keep_decode: bool) -> None:
    """Prefill graphs off always; decode graphs off unless the graph-safe decode is on."""
    from sglang.srt.model_executor.cuda_graph_config import Backend
    from sglang.srt.runtime_context import get_exec

    cfg = get_exec().graph.cuda_graph_config
    if cfg is None:
        return
    phases = (cfg.prefill,) if keep_decode else (cfg.decode, cfg.prefill)
    for phase in phases:
        if phase.backend != Backend.DISABLED:
            phase.backend = Backend.DISABLED
    logger.info(
        "strict Inkling2: prefill CUDA graphs disabled, decode CUDA graphs %s",
        "kept (graph-safe decode)" if keep_decode else "disabled",
    )


def _save_captures(directory: str, input_ids, positions, out, full=None) -> None:
    os.makedirs(directory, exist_ok=True)
    n = next(_CAPTURE_COUNTER)
    torch.save(
        {
            "input_ids": input_ids.cpu(),
            "positions": positions.cpu(),
            "hidden": out.hidden.cpu(),
            "captures": {v: t.cpu() for v, t in out.captures.items()},
            "full_captures": (
                None if full is None else {v: t.cpu() for v, t in full.captures.items()}
            ),
        },
        os.path.join(directory, f"capture-{os.getpid()}-{n:06d}.pt"),
    )


_CAPTURE_COUNTER = itertools.count()
VERIFY_ENV_NAME = "RL_KERNEL_INKLING2_SGLANG_VERIFY_WEIGHTS"


def _save_weight_layout(directory: str, views) -> None:
    """Diagnostics: how each weight view the strict model reads is laid out."""
    path = os.path.join(directory, "weight_layout.json")
    if os.path.exists(path):
        return
    rows = []
    for t in views.handed:
        rows.append(
            {
                "shape": list(t.shape),
                "dtype": str(t.dtype),
                "stride": list(t.stride()),
                "offset": t.storage_offset(),
                "align": t.data_ptr() % 256,
                "inference": t.is_inference(),
                "contiguous": t.is_contiguous(),
            }
        )
    flags = {
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "bf16_reduced": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        "fp16_reduced": torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "default_dtype": str(torch.get_default_dtype()),
        "env": {
            k: v
            for k, v in os.environ.items()
            if k.startswith(("TRITON", "CUDA", "TORCH", "NVIDIA", "PYTORCH", "NCCL", "OMP"))
        },
    }
    try:
        import triton.knobs as knobs

        for group in ("compilation", "runtime", "nvidia", "language"):
            obj = getattr(knobs, group, None)
            if obj is not None:
                flags[f"knobs.{group}"] = {
                    k: repr(getattr(obj, k))[:120]
                    for k in dir(obj)
                    if not k.startswith("_") and not callable(getattr(obj, k, None))
                }
    except Exception as exc:  # diagnostics only
        flags["knobs_error"] = repr(exc)
    recheck = None
    if os.environ.get(VERIFY_ENV_NAME):  # do the views still hold the checkpoint bits now?
        from .weights import verify_against_checkpoint

        recheck = verify_against_checkpoint(views, os.environ[VERIFY_ENV_NAME])
    with open(path, "w") as f:
        json.dump({"flags": flags, "views": rows, "recheck": recheck}, f)


def _checkpoint_config(config):
    """The served checkpoint's config.json (SGLang's config object may drop fields)."""
    from sglang.srt.runtime_context import get_model

    path = getattr(get_model(), "model_path", None) or getattr(config, "_name_or_path", "")
    if path and os.path.isfile(os.path.join(path, "config.json")):
        return path
    return config.to_dict()


class Inkling2LoopForConditionalGeneration(_NativeInkling2Loop):
    """Native SGLang model in ``passthrough`` mode; RL-Kernel strict forward in ``strict``."""

    def __init__(self, config, quant_config=None, prefix: str = ""):
        super().__init__(config, quant_config=quant_config, prefix=prefix)
        from sglang.srt.runtime_context import get_exec

        from . import env
        from .route_capture import capture_native, size_by_visits

        self.rlk_mode = env.selected_mode()
        logger.info("RL-Kernel Inkling2 SGLang model package active, mode=%s", self.rlk_mode)
        self.rlk_strict: StrictInkling2Model | None = None
        self.rlk_loads = 0
        if get_exec().features.enable_return_routed_experts:
            size_by_visits(Inkling2LoopForConditionalGeneration)
            if self.rlk_mode == "passthrough":
                capture_native(self.llm.layers, config.text_config)
        if self.rlk_mode == "strict":
            from rl_engine.models.inkling2.strict import StrictInkling2Config

            from . import env, images
            from .cache import CHECK_SLOTS
            from .logprob import install_sampler_hook, set_check_ranks
            from .parallel import WholeTensors, tensor_parallel

            if self.visual is not None:
                images.require_supported()
            self.rlk_config = StrictInkling2Config.from_hf(_checkpoint_config(config))
            if self.rlk_config.num_visits != config.text_config.num_layer_visits:
                raise RuntimeError("strict and SGLang visit schedules disagree")
            if env.decode_graph() and os.environ.get(CHECK_SLOTS) == "1":
                raise RuntimeError(f"{CHECK_SLOTS}=1 syncs the host: not with decode graphs")
            env.pin_arith()
            self.rlk_parallel = tp = tensor_parallel()
            # plain attributes, not buffers: SGLang's weights checker reports its own tensors
            self.rlk_whole = None if tp is None else WholeTensors(self, tp.rank, tp.size)
            if tp is not None and os.environ.get(env.CHECK_RANKS) == "1":
                set_check_ranks(tp.check_same)
                logger.info(
                    "strict Inkling2: comparing sampled ids and logprobs across %d ranks", tp.size
                )
            # the packed projections are refreshed in load_weights, which a direct
            # update skips: SGLang rejects such updates for a model that says so
            self._direct_weight_update_error = (
                "RL-Kernel strict Inkling2 does not support load_format=direct: its packed "
                "projection weights are refreshed only through load_weights"
            )
            logger.info("strict Inkling2 ptxas (Blackwell): %s", env.pin_ptxas())
            install_sampler_hook()
            _restrict_cuda_graphs(keep_decode=env.decode_graph())

    # ------------------------------------------------------------------ weights
    def load_weights(self, weights):
        whole = self.rlk_whole if self.rlk_mode == "strict" else None
        loaded = super().load_weights(weights if whole is None else whole.tee(weights))
        if whole is not None:
            whole.check()
        if self.rlk_mode == "strict":
            self._rlk_bind_weights()
        return loaded

    def _rlk_bind_weights(self) -> None:
        """Build the strict model over views of SGLang's parameters on the first load.

        Online updates (``update_weights_from_tensor``) copy into the same storages, so
        the views stay valid and nothing is rebuilt; if a load ever gives a parameter new
        storage, the views and the strict model are rebuilt.
        """
        from rl_engine.models.inkling2.strict import StrictInkling2Model

        from . import env
        from .logprob import set_head, swap_logits_processor
        from .weights import SGLangWeightViews, strict_weights_from, verify_against_checkpoint

        self.rlk_loads += 1
        views = getattr(self, "rlk_views", None)
        if views is not None and views.current():
            views.mark_updated()  # the in-place update must invalidate weight-derived caches
            self.rlk_strict.refresh_packed_weights()
            return
        tp, whole = self.rlk_parallel, self.rlk_whole
        views = self.rlk_views = (
            SGLangWeightViews(self)
            if tp is None or whole is None  # set together
            else SGLangWeightViews(self, whole=whole.buffers, rank=tp.rank, size=tp.size)
        )
        strict_weights = strict_weights_from(self.rlk_config, lambda n: views.get("model.llm." + n))
        # the strict model follows RL_KERNEL_INKLING2_ARITH (and its per-op overrides) at
        # every forward, exactly as the trainer does; nothing is pinned here
        self.rlk_strict = StrictInkling2Model(strict_weights, parallel=tp)
        self.rlk_strict.pack_query_projections()
        if env.decode_graph():
            if getattr(self, "rlk_side_stream", None) is None:
                self.rlk_side_stream = torch.cuda.Stream()
            self.rlk_strict.side_stream = self.rlk_side_stream
        logger.info("strict Inkling2 arithmetic: %s", json.dumps(env.backend_names()))
        self.rlk_builds = getattr(self, "rlk_builds", 0) + 1
        logger.info(
            "strict Inkling2: weight views built (load %d, build %d)",
            self.rlk_loads,
            self.rlk_builds,
        )
        if self.rlk_builds == 1:
            swap_logits_processor(
                self.llm.logits_processor, self._rlk_head(), tensor_parallel=tp is not None
            )
            if os.environ.get(env.VERIFY_WEIGHTS):
                report = verify_against_checkpoint(views, os.environ[env.VERIFY_WEIGHTS])
                logger.info("strict Inkling2 weight views vs checkpoint: %s", json.dumps(report))
                if report["mismatched"]:
                    raise RuntimeError(
                        f"weight views differ from the checkpoint: {report['mismatched'][:4]}"
                    )
        else:
            set_head(self.llm.logits_processor, self._rlk_head())

    def _rlk_head(self):
        """The strict model's own head: ``logits`` for sampling, and ``selected_logprob``,
        the function ``forward_full`` reports, for every returned logprob."""
        from .logprob import StrictHead

        strict = self.rlk_strict
        return StrictHead(
            strict.logits,
            strict.selected_logprob,
            *strict.weights.unembed.shape,
            strict.sampling_logits,
            strict.sampled_logprob,
        )

    def get_image_feature(self, items):
        if self.rlk_mode != "strict":
            return super().get_image_feature(items)
        from .images import encode_items

        return encode_items(self.visual, items)

    # ------------------------------------------------------------------ forward
    def forward(self, input_ids, positions, forward_batch, input_embeds=None, **kwargs):
        from .inspect_batch import maybe_inspect

        maybe_inspect(forward_batch, self)
        if self.rlk_mode == "passthrough":
            return super().forward(input_ids, positions, forward_batch, input_embeds, **kwargs)
        return self._rlk_forward(input_ids, positions, forward_batch, input_embeds)

    @torch.no_grad()
    def _rlk_forward(self, input_ids, positions, forward_batch, input_embeds):
        from . import env, images
        from .cache import SGLangStrictCache
        from .recorder import record_forward, replay_emitter
        from .route_capture import store_routes

        if input_embeds is not None:
            raise RuntimeError("strict Inkling2 serves token ids and images, not input_embeds")
        if self.rlk_strict is None:
            raise RuntimeError("strict Inkling2 has no weights bound")
        rows = images.decoder_input(self, input_ids, forward_batch)
        capturing = torch.cuda.is_current_stream_capturing()
        graph_decode = env.decode_graph() and forward_batch.forward_mode.is_decode()
        if capturing and not graph_decode:
            raise RuntimeError("strict Inkling2 is captured only in graph-safe decode")
        if graph_decode:
            # no host values: the same code serves eager decode and graph capture/replay
            cache = SGLangStrictCache(forward_batch, self.text_config, decode_positions=positions)
            out = self.rlk_strict.forward_cached(input_ids, positions, cache, decode=True)
        else:
            cache = SGLangStrictCache(forward_batch, self.text_config)
            # forward_cached checks that positions are prefix_len + 0, 1, ... per request
            capture_dir = os.environ.get(env.CAPTURE_DIR)
            out = self.rlk_strict.forward_cached(
                input_ids, positions, cache, capture=bool(capture_dir), decoder_input=rows
            )
            if capture_dir:  # diagnostics: per-visit partial residuals of eager forwards
                full = None
                if len(cache.requests) == 1 and cache.requests[0].prefix_len == 0:
                    # the same rows through forward_full on the engine's own weight views
                    full = self.rlk_strict.forward_full(
                        input_ids, positions, capture=True, decoder_input=rows
                    )
                _save_captures(capture_dir, input_ids, positions, out, full)
                if full is not None:  # and on cloned (fresh, contiguous) copies of the weights
                    from rl_engine.models.inkling2.strict import StrictInkling2Model

                    from .weights import strict_weights_from

                    views = self.rlk_views
                    clone = StrictInkling2Model(
                        strict_weights_from(
                            self.rlk_config, lambda n: views.get("model.llm." + n).clone()
                        ),
                        parallel=self.rlk_parallel,
                    )
                    cloned = clone.forward_full(
                        input_ids, positions, capture=True, decoder_input=rows
                    )
                    torch.save(
                        {v: t.cpu() for v, t in cloned.captures.items()},
                        os.path.join(capture_dir, "cloned_weights_full.pt"),
                    )
                    del clone, cloned
                _save_weight_layout(capture_dir, self.rlk_views)
        store_routes(out.routes)
        # evidence is checked when the forward runs in Python (eager, or at capture); a
        # replay emits its readback line from the sampler hook, outside the graph
        record_forward(forward_batch, cache, out, emit=not capturing)
        processor = self.llm.logits_processor
        processor.rlk_emit = replay_emitter(out) if capturing else None
        try:
            return processor(input_ids, out.hidden, self.llm.lm_head, forward_batch)
        finally:
            processor.rlk_emit = None


EntryClass = [Inkling2LoopForConditionalGeneration]
