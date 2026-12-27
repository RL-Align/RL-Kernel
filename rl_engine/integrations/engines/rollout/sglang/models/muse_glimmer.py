# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""SGLang ``EntryClass`` overrides of the native Muse Glimmer classes (plan 6.2, W4).

Ported from [I] origin/test-Inkling ae646522b
``rl_engine/integrations/engines/rollout/sglang/inkling2_strict/model.py`` (same-``__name__``
subclass of the native class; ``passthrough`` = native; ``strict`` = SGLang keeps loading,
scheduling, paging and sampling, the forward runs the shared strict model on views of SGLang's
parameters and KV pool; weight views rebuilt only when a load gives a parameter new storage).

Muse specifics ([SM] 0a126aaf ``models/muse_glimmer.py``): both ``MuseGlimmerForCausalLM`` and
``MuseGlimmerForConditionalGeneration`` keep their ``__name__`` (arch-keyed SGLang behavior,
L0 ``check_runtime_binding``); strict sets ``checkpoint_norms_are_absolute = True`` (:824-826,
:911-914; the four offset norms keep raw checkpoint bits on every load, incl. Miles updates),
refuses a quant config, rebuilds ``lm_head`` with ``padding_size=2048`` (202048 -> 202752
zero-padded rows, [SM] ``layers/vocab_parallel_embedding.py:55-57,286-303``), swaps the
logits processor and installs the sampler / admission / LoRA hooks. The native decoder and
RadixAttention never run in strict mode. TP>1 raises before weights load (plan item 23).
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import torch
from sglang.srt.models.muse_glimmer import (
    MuseGlimmerForCausalLM as _NativeCausalLM,
)
from sglang.srt.models.muse_glimmer import (
    MuseGlimmerForConditionalGeneration as _NativeConditional,
)

from .. import api_check, env

logger = logging.getLogger(__name__)
LM_HEAD_PADDING = 2048


def _checkpoint_dir() -> str:
    from sglang.srt.runtime_context import get_server_args

    path = getattr(get_server_args(), "model_path", None)
    if not path or not os.path.isfile(os.path.join(path, "config.json")):
        raise RuntimeError(f"strict Muse Glimmer needs a local checkpoint dir, got {path!r}")
    return path


def _weight_source(path: str):
    """L0 identity of the served checkpoint: pinned snapshot or a provenance-checked cut."""
    from rl_engine.models.muse_glimmer.loader import PROVENANCE_FILE, open_weight_source
    from rl_engine.models.muse_glimmer.workload import detect_variant

    prov = Path(path) / PROVENANCE_FILE
    if prov.is_file():
        variant = json.loads(prov.read_text())["variant"]
    else:
        variant = detect_variant(path)
    return open_weight_source(path, variant)


class _StrictMuse:
    """Mixin; ``self`` is a native Muse Glimmer SGLang model."""

    rlk_strict = False
    rlk_contract: str | None = None
    rlk_mode = "unset"

    def _rlk_init(self, config, quant_config, prefix: str) -> None:
        self.rlk_mode = env.selected_mode()
        self.rlk_api = api_check.verify()
        self.rlk_l1 = None
        self.rlk_views = None
        self.rlk_loads = 0
        self.rlk_builds = 0
        if self.rlk_mode == "passthrough":
            self.rlk_strict = False
            logger.info(
                "RLK passthrough MuseGlimmer (native SGLang) class=%s.%s api=%s",
                type(self).__module__, type(self).__qualname__, self.rlk_api,
            )
            # the rollout marker of a passthrough (NC-B) server: native forward, no contract, so the
            # run verdict can show the rollout side read native (M's check_markers, expect_strict=False)
            from sglang.srt.distributed.parallel_state import (
                get_tensor_model_parallel_rank,
                get_tensor_model_parallel_world_size,
            )

            from .. import recorder

            recorder.write_line({
                "kind": "marker", "mode": "passthrough", "engine": "sglang", "side": "rollout",
                "model_module": type(self).__module__, "model_class": type(self).__qualname__,
                "strict_marker": False, "contract": None, "api": self.rlk_api,
                "tp_rank": int(get_tensor_model_parallel_rank()),
                "tp_world": int(get_tensor_model_parallel_world_size()),
                "tree": env.git_tree(),
                "gen2": {k: os.environ.get(k) for k in (env.OVERLAY, env.GEN2, env.GEN2_OPS, env.OVERLAY_OPS)},
            })
            return
        from rl_engine.models.muse_glimmer.model import MuseConfig
        from sglang.srt.layers.utils.common import add_prefix
        from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead
        from sglang.srt.runtime_context import get_server_args

        from .. import graphs, guards, logprob, parallel

        self.rlk_tp = parallel.tp_context_from_sglang()  # TP>1 raises here, before any load
        if quant_config is not None:
            raise RuntimeError("strict Muse Glimmer refuses a quantization config")
        if getattr(self, "vision_tower", None) is not None:
            raise RuntimeError("strict Muse Glimmer serves text only: start with --language-model-only")
        source = _weight_source(_checkpoint_dir())
        self.rlk_source = source
        from rl_engine.models.muse_glimmer.workload import get_variant

        self.rlk_variant = get_variant(source.variant).name
        self.rlk_config = MuseConfig.from_text_config(source.text_config, source.variant, layers=source.layers)
        if int(config.num_hidden_layers) != self.rlk_config.num_layers:
            raise RuntimeError("SGLang and L1 disagree on the layer count")
        self.rlk_graph_mode = graphs.require_graph_config()  # the effective mode: eager | decode
        guards.check_server_args(get_server_args(), variant=self.rlk_variant, graph_mode=self.rlk_graph_mode)
        self.rlk_graph = None
        graphs.STATE["model"] = self
        self.rlk_lora_enabled = bool(get_server_args().enable_lora)
        guards.SERVER["lora"] = self.rlk_lora_enabled
        env.l1_switches()  # gen-2 / overlay switches must exist in this L1, or raise
        from rl_engine.integrations.common import muse_strict

        muse_strict.install_fixed_leaf_tripwire()
        muse_strict.install_layer_counter()
        self.rlk_trip_seen = muse_strict.fixed_leaf_calls()
        env.backend()
        self.checkpoint_norms_are_absolute = True
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            padding_size=LM_HEAD_PADDING,
            quant_config=None,
            prefix=add_prefix("lm_head", prefix),
        )
        logprob.install_sampler_hook()
        if self.rlk_lora_enabled:
            from .. import lora_intercept

            lora_intercept.install(env.lora_mode())
        self.rlk_strict = True

    # ------------------------------------------------------------------ weights
    def load_weights(self, weights):
        loaded = super().load_weights(weights)
        if self.rlk_strict:
            self._rlk_bind_weights()
        return loaded

    def _rlk_bind_weights(self, *, same_base: str | None = None) -> None:
        from rl_engine.models.muse_glimmer.model import MuseModel, MuseWeights

        from .. import logprob
        from ..muse_glimmer.names import MuseGeometry, sglang_slice
        from ..weights_view import SGLangWeightViews, verify_against_checkpoint

        self.rlk_loads += 1
        views = self.rlk_views
        if views is not None and views.current():
            before = views.base_sha256()
            views.mark_updated()
            views.compute_digests()
            if self.rlk_lora_enabled and views.base_sha256() != before:
                # a LoRA run never changes the base: a changed digest is refused (review lens failclosed 14)
                raise RuntimeError(f"base weights changed by an in-place load in a LoRA run: {before[:16]} -> "
                                   f"{views.base_sha256()[:16]}")
            logger.info("RLK sglang-strict: in-place load %d, base digest %s", self.rlk_loads, views.base_sha256()[:16])
            return
        cfg = self.rlk_config
        t_bind = [("start", time.perf_counter())]  # phase times of the bind, logged with the views check
        geo = MuseGeometry(cfg.q_heads, cfg.kv_heads, cfg.head_dim, cfg.intermediate, cfg.vocab, self.rlk_tp.world)
        views = SGLangWeightViews(self, lambda n: sglang_slice(n, geo))
        weights = MuseWeights.from_getter(
            views.get, cfg, self.rlk_tp,
            provenance={"kind": "sglang_views", "closeout_eligible": False},
            local_shards=self.rlk_tp.world > 1,
        )
        t_bind.append(("l1_weights", time.perf_counter()))
        backend = env.backend()
        l1 = MuseModel(weights, backend=backend)
        if self.rlk_l1 is not None and self.rlk_l1.lora is not None:
            l1.lora = self.rlk_l1.lora  # installed adapters survive a base rebuild
        self.rlk_views, self.rlk_l1 = views, l1
        self.rlk_builds += 1
        t_bind.append(("l1_model", time.perf_counter()))
        views.compute_digests()
        t_bind.append(("digests", time.perf_counter()))
        if same_base is not None and views.base_sha256() != same_base:
            raise RuntimeError("SGLang parameters were re-wrapped AND their bytes changed outside a load")
        self.rlk_contract = env.contract_id(l1, lora=self.rlk_lora_enabled)
        one_pass = l1.head.one_pass
        head = logprob.StrictHead(
            l1.head.logits, l1.selected_logprob, cfg.vocab,
            sample=l1.head.sample if one_pass else None,
            sampled_logprob=l1.head.sampled_logprob if one_pass else None,
        )
        if self.rlk_builds == 1:
            logprob.swap_logits_processor(self.logits_processor, head)
            t_bind.append(("contract_head", time.perf_counter()))
            ckpt = env.verify_weights_dir()
            if ckpt:
                ref = MuseWeights.from_checkpoint(ckpt, self.rlk_variant, layers=cfg.num_layers, device="cpu")
                t_bind.append(("ckpt_ref", time.perf_counter()))
                ref_get = _ref_getter(ref)
                report = verify_against_checkpoint(views, ref_get, list(views.handed), vocab=cfg.vocab)
                t_bind.append(("verify", time.perf_counter()))
                logger.info("RLK sglang-strict: bind phases (s): %s", json.dumps(
                    {name: round(t - prev, 2) for (_, prev), (name, t) in zip(t_bind, t_bind[1:])}))
                logger.info("RLK sglang-strict: weight views vs checkpoint: %s", json.dumps(report))
                if report["mismatched"] or report["checked"] != len(views.handed):
                    raise RuntimeError(f"weight views differ from the checkpoint: {report['mismatched'][:4]}")
                self.rlk_verify = report
        else:
            logprob.set_head(self.logits_processor, head)
        detail = (
            f"class={type(self).__module__}.{type(self).__qualname__} api={self.rlk_api} layers={cfg.num_layers} "
            f"backend={backend} base={views.base_sha256()[:16]} build={self.rlk_builds}"
        )
        if self.rlk_builds == 1:
            # the Gate 7 strict marker (probes/tpgate/strict_marker.py): exactly one per rank
            logger.info(
                "RLK strict MuseGlimmer contract=%s tree=%s variant=%s tp=%d/%d %s graphs=%s",
                self.rlk_contract, env.git_tree(), self.rlk_variant, self.rlk_tp.rank, self.rlk_tp.world, detail,
                self.rlk_graph_mode,
            )
            # the readback line (own line, never the marker prefix); TP1: no collective, 0 calls
            from ..parallel import collective_readback

            backend_id, calls = collective_readback(self.rlk_tp)
            logger.info(
                "RLK MuseGlimmer collective=%s calls=%d tp=%d/%d", backend_id, calls, self.rlk_tp.rank, self.rlk_tp.world,
            )
        else:
            logger.info("RLK sglang-strict: rebind contract=%s %s", self.rlk_contract, detail)

    # ------------------------------------------------------------------ forward
    def forward(self, input_ids, positions, forward_batch, input_embeds=None, **kwargs):
        if not self.rlk_strict:
            return super().forward(input_ids, positions, forward_batch, input_embeds, **kwargs)
        if kwargs:
            raise RuntimeError(f"strict Muse Glimmer: unexpected forward arguments {sorted(kwargs)}")
        return self._rlk_forward(input_ids, positions, forward_batch, input_embeds)

    @torch.no_grad()
    def _rlk_forward(self, input_ids, positions, forward_batch, input_embeds):
        from .. import graphs, guards, recorder
        from ..muse_glimmer import kv as muse_kv
        from ..paged_kv import SGLangPagedKV

        if graphs.capturing():
            return self._rlk_forward_graph(input_ids, positions, forward_batch, input_embeds)
        graphs.refuse_capture()
        if input_embeds is not None or forward_batch.contains_mm_inputs():
            raise RuntimeError("strict Muse Glimmer serves token ids only")
        l1 = self.rlk_l1
        if l1 is None or self.rlk_views is None:
            raise RuntimeError("strict Muse Glimmer has no weights bound")
        if not self.rlk_views.current():
            # e.g. SGLang's LoRA manager wrapped the projections (``.base_layer``) after the
            # load: rebuild the views, which must still hold the same bytes
            self._rlk_bind_weights(same_base=self.rlk_views.base_sha256())
            l1 = self.rlk_l1
        adapter_id = guards.check_forward(
            forward_batch, lora_enabled=self.rlk_lora_enabled,
            installed_id=getattr(self, "rlk_lora_id", None) if l1.lora is not None else None,
        )
        # a base batch on a LoRA server runs with the adapters off (L1 ``lora=None``)
        lora_kw = {} if adapter_id is not None or not self.rlk_lora_enabled else {"lora": None}
        cfg = self.rlk_config
        # a step that samples nothing has no place to read the flags: it checks on the host
        defer = graphs.defer_checks() and not forward_batch.is_prefill_only
        if defer:
            graphs.require_flags_read()
        kv = SGLangPagedKV(
            forward_batch,
            defer_checks=defer,
            layer_types=cfg.layer_types,
            layer_ids=muse_kv.layer_ids(cfg.num_layers),
            kv_heads_local=muse_kv.kv_heads_local(cfg.kv_heads, self.rlk_tp.world),
            check_slots=env.check_slots(),
        )
        if env.check_slots() and not torch.equal(positions.to(torch.int64), kv.layout.positions):
            raise RuntimeError("SGLang positions disagree with the strict layout")
        from rl_engine.integrations.common import muse_strict
        from rl_engine.ops.attention.gated_attention import graph_safe_slots

        layers_before = muse_strict.layer_calls()
        if defer:
            with graph_safe_slots():
                hidden = l1.forward_paged(input_ids, kv.layout, kv.layer_kv, **lora_kw)
            graphs.STATE["step_flag"] = kv.flag
        else:
            hidden = l1.forward_paged(input_ids, kv.layout, kv.step_kv, **lora_kw)
        layers_ran = muse_strict.layer_calls() - layers_before
        trip_now = muse_strict.fixed_leaf_calls()
        fixed_leaf = trip_now - self.rlk_trip_seen  # since the last record: this forward + the last sampling
        self.rlk_trip_seen = trip_now
        if kv.mode == "DECODE":
            mode = "decode"
        elif any(r.prefix_len for r in kv.requests):
            mode = "chunked_prefill"
        else:
            mode = "prefill"
        recorder.record_forward(
            l1, mode=mode, rows=kv.num_rows, expected_layers=cfg.num_layers, lora_kw=lora_kw,
            layers_ran=layers_ran, fixed_leaf_calls=fixed_leaf,
            extra={
                "base_sha256": self.rlk_views.base_sha256(),
                "contract": self.rlk_contract,
                "model_class": type(self).__qualname__,
                "model_module": type(self).__module__,
                "strict_marker": True,
                "api": self.rlk_api,
                "requests": len(kv.requests),
                "adapter_id": adapter_id,
                "tp_rank": self.rlk_tp.rank,
                "tp_world": self.rlk_tp.world,
                # marker fields M's check_markers compares across sides (same form as T's marker)
                "tree": env.git_tree(),
                "gen2": {k: os.environ.get(k) for k in (env.OVERLAY, env.GEN2, env.GEN2_OPS, env.OVERLAY_OPS)},
                "graph": {"mode": self.rlk_graph_mode, "replay": False},
            },
        )
        return self.logits_processor(input_ids, hidden, self.lm_head, forward_batch)

    # ------------------------------------------------------------------ strict decode graphs (item 25)
    def _rlk_graph_begin_capture(self, runner) -> None:
        from .. import graphs, logprob
        from ..muse_glimmer import kv as muse_kv
        from ..paged_kv import StrictDecodeGraph

        cfg, head = self.rlk_config, logprob.strict_head()
        max_bs = int(runner.max_bs)
        if self.rlk_graph is None or self.rlk_graph.max_bs < max_bs:
            self.rlk_graph = StrictDecodeGraph(
                max_bs=max_bs,
                layer_types=cfg.layer_types,
                layer_ids=muse_kv.layer_ids(cfg.num_layers),
                kv_heads_local=muse_kv.kv_heads_local(cfg.kv_heads, self.rlk_tp.world),
                rope_rows=int(self.rlk_l1.kernels.cos.shape[0]),
                check_slots=env.check_slots(),
                pool=runner.model_runner.token_to_kv_pool,
                sample_vocab=cfg.vocab if head is not None and head.sample is not None else None,
                req_to_token=runner.model_runner.req_to_token_pool.req_to_token,
            )
        self.rlk_graph.reset_for_capture()
        graphs.STATE["captured_l1"] = self.rlk_l1
        graphs.STATE["captured_lora"] = self.rlk_l1.lora
        graphs.STATE["captured_views"] = self.rlk_views.storage_signature() if hasattr(
            self.rlk_views, "storage_signature") else None

    def _rlk_graph_end_capture(self, runner) -> None:
        from .. import graphs

        self.rlk_graph.reset_for_capture()
        # the gen-2 LoRA operand cache entries the captured kernels read stay alive with the graphs
        from rl_engine.models.muse_glimmer import gen2_lora

        graphs.STATE["pinned_operands"] = gen2_lora.cache_entries()
        if not graphs.STATE["captured_bs"]:
            raise RuntimeError("strict decode graphs: the capture ran no strict forward")

    def _rlk_graph_refusal(self, forward_batch) -> str | None:
        """Why this decode batch must run eager (``None``: the captured graph serves it)."""
        from .. import graphs

        if self.rlk_l1 is None or self.rlk_l1 is not graphs.STATE["captured_l1"]:
            return "L1 model rebound after capture"
        if self.rlk_views is None or not self.rlk_views.current():
            return "weight views re-wrapped after capture"
        ids = forward_batch.lora_ids
        adapter = bool(ids) and any(i is not None for i in ids)
        captured = graphs.STATE["captured_lora"]
        if adapter:
            if captured is None:
                return "adapter batch, base-model graphs"
            if self.rlk_l1.lora is not captured and os.environ.get(graphs.NC_STALE_ENV) != "1":
                # (NC only: the stale captured slots replay, the gate must show mismatches)
                return "adapter slots replaced after capture"
        elif captured is not None:
            return "base batch, adapter graphs"
        return None

    def _rlk_graph_pre_replay(self, forward_batch) -> None:
        """Host side of one replay: guards, the CPU-metadata check + static fill, the evidence record."""
        from rl_engine.integrations.common import muse_strict

        from .. import graphs, guards, recorder

        reason = self._rlk_graph_refusal(forward_batch)
        if reason is not None:  # can_run_graph admitted it: the state changed in between
            raise RuntimeError(f"strict decode graph replay refused: {reason}")
        l1 = self.rlk_l1
        adapter_id = guards.check_forward(
            forward_batch, lora_enabled=self.rlk_lora_enabled,
            installed_id=getattr(self, "rlk_lora_id", None) if l1.lora is not None else None,
        )
        lora_kw = {} if adapter_id is not None or not self.rlk_lora_enabled else {"lora": None}
        rows = self.rlk_graph.fill(forward_batch)
        trip_now = muse_strict.fixed_leaf_calls()
        fixed_leaf = trip_now - self.rlk_trip_seen
        self.rlk_trip_seen = trip_now
        cfg = self.rlk_config
        recorder.record_forward(
            l1, mode="decode", rows=rows, expected_layers=cfg.num_layers, lora_kw=lora_kw,
            layers_ran=cfg.num_layers,  # the captured graph ran every layer (counted at capture)
            fixed_leaf_calls=fixed_leaf,
            extra={
                "base_sha256": self.rlk_views.base_sha256(),
                "contract": self.rlk_contract,
                "model_class": type(self).__qualname__,
                "model_module": type(self).__module__,
                "strict_marker": True,
                "api": self.rlk_api,
                "requests": rows,
                "adapter_id": adapter_id,
                "tp_rank": self.rlk_tp.rank,
                "tp_world": self.rlk_tp.world,
                "tree": env.git_tree(),
                "gen2": {k: os.environ.get(k) for k in (env.OVERLAY, env.GEN2, env.GEN2_OPS, env.OVERLAY_OPS)},
                "graph": {"mode": self.rlk_graph_mode, "replay": True, "replays": graphs.STATE["replays"] + 1},
            },
        )

    def _rlk_forward_graph(self, input_ids, positions, forward_batch, input_embeds):
        """The captured strict decode forward: device-only, over ``StrictDecodeGraph``'s buffers."""
        from rl_engine.integrations.common import muse_strict
        from rl_engine.ops.attention.gated_attention import graph_safe_slots

        from .. import graphs, guards

        if not graphs.decode_graphs_on():
            raise RuntimeError("strict decode graph forward outside the decode-graph mode")
        if input_embeds is not None:
            raise RuntimeError("strict Muse Glimmer serves token ids only")
        if guards.forward_mode_name(forward_batch) != "DECODE":
            raise RuntimeError("strict decode graphs capture pure-decode batches only")
        bs = int(forward_batch.batch_size)
        if input_ids.ndim != 1 or input_ids.shape[0] != bs:
            raise RuntimeError(f"strict decode graph: {tuple(input_ids.shape)} ids for {bs} rows")
        l1 = self.rlk_l1
        if l1 is None or l1 is not graphs.STATE["captured_l1"]:
            raise RuntimeError("strict decode graph capture: the L1 model changed during capture")
        layout, layer_kv = self.rlk_graph.capture_step(bs)
        lora_kw = {} if graphs.STATE["captured_lora"] is not None else {"lora": None}
        layers_before = muse_strict.layer_calls()
        trip_before = muse_strict.fixed_leaf_calls()
        with graph_safe_slots():
            hidden = l1.forward_paged(input_ids, layout, layer_kv, **lora_kw)
        layers_ran = muse_strict.layer_calls() - layers_before
        fixed_leaf = muse_strict.fixed_leaf_calls() - trip_before
        if layers_ran != self.rlk_config.num_layers:
            raise RuntimeError(f"strict decode graph capture ran {layers_ran} of {self.rlk_config.num_layers} layers")
        if fixed_leaf and muse_strict.gen2_requested():
            raise RuntimeError(f"strict decode graph capture: {fixed_leaf} gen-1 fixed-leaf GEMMs under gen 2")
        graphs.STATE["captured_bs"].append(bs)
        return self.logits_processor(input_ids, hidden, self.lm_head, forward_batch)


def _ref_getter(ref) -> Any:
    from rl_engine.models.muse_glimmer.model import _LAYER_NAMES, _PREFIX

    table = {f"{_PREFIX}embed_tokens.weight": ref.embed_tokens, f"{_PREFIX}norm.weight": ref.norm, "lm_head.weight": ref.lm_head}
    for layer in ref.layers:
        for attr, suffix in _LAYER_NAMES.items():
            table[f"{_PREFIX}layers.{layer.index}.{suffix}"] = getattr(layer, attr)
    return table.__getitem__


class MuseGlimmerForCausalLM(_StrictMuse, _NativeCausalLM):
    def __init__(self, config, quant_config=None, prefix: str = ""):
        super().__init__(config, quant_config=quant_config, prefix=prefix)
        self._rlk_init(config, quant_config, prefix)


class MuseGlimmerForConditionalGeneration(_StrictMuse, _NativeConditional):
    def __init__(self, config, quant_config=None, prefix: str = ""):
        super().__init__(config, quant_config=quant_config, prefix=prefix)
        self._rlk_init(config, quant_config, prefix)


EntryClass = [MuseGlimmerForCausalLM, MuseGlimmerForConditionalGeneration]
