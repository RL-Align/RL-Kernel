# SPDX-License-Identifier: Apache-2.0
"""INK-25 / INK-60: ``--enable-return-routed-experts`` for the looped Inkling 2 model.

SGLang returns a request's routes from its own ``RoutedExpertsCapturer`` (device rows, host
rows by KV slot, one lookup when the request finishes). For this model the native code never
writes to it, and it is sized for the 24 physical layers, so every returned id is zero. This
module sizes it for the 48 logical visits (execution order) and fills it:

* ``strict``: from the routes the strict forward returns (:func:`store_routes`), eager and in
  decode CUDA graphs;
* ``passthrough``: from the ids the native router computes anyway (:func:`capture_native`).

Prefix-cache hits, chunked prefill, retraction and the response format stay SGLang's own.
"""

from types import SimpleNamespace

import torch
from sglang.srt.state_capturer import routed_experts

from rl_engine.models.inkling2.routing_replay import logical_visit


def size_by_visits(model_class: type) -> None:
    """SGLang's capturer gets one layer row per logical visit when it serves ``model_class``."""
    capturer = routed_experts.RoutedExpertsCapturer
    native_create = capturer.create
    if getattr(native_create, "rlk_visits", False):
        return

    def create(*, model, model_config, **kwargs):
        if isinstance(model, model_class):
            text = model_config.hf_text_config
            # the only two fields the capturer reads
            model_config = SimpleNamespace(
                hf_text_config=SimpleNamespace(
                    num_experts_per_tok=text.num_experts_per_tok,
                    num_hidden_layers=text.num_layer_visits,
                )
            )
        return native_create(model=model, model_config=model_config, **kwargs)

    create.rlk_visits = True  # type: ignore[attr-defined]
    capturer.create = staticmethod(create)


def _capturer():
    """The active capturer on a rank that keeps rows, else None (feature off, other ranks)."""
    capturer = routed_experts.get_global_experts_capturer()
    return None if capturer is None or capturer.device_cache is None else capturer


def store_routes(routes: torch.Tensor) -> None:
    """Write one strict forward's ``[rows, 48, 8]`` routes; a device copy, so graph-safe."""
    capturer = _capturer()
    if capturer is None:
        return
    buffer = capturer.device_cache.buffer
    if routes.shape[1:] != buffer.shape[1:]:
        raise RuntimeError(
            f"strict routes {tuple(routes.shape)} do not fit SGLang's capture buffer "
            f"{tuple(buffer.shape)}"
        )
    buffer[: routes.shape[0]] = routes


def capture_native(layers, config) -> None:
    """Hook the native layers: each router call's ids go to the capturer at its logical visit.

    The hooks only read the ids the router returns; the native computation is unchanged.
    """
    core, num_passes = config.loop_core_layers, config.loop_config["num_passes"]

    def enter(layer, args, kwargs):
        layer.mlp.gate.rlk_visit = logical_visit(
            layer.layer_id,
            kwargs.get("pass_idx", 0),
            core_start=core.start,
            core_end=core.stop,
            num_passes=num_passes,
        )

    def partial_rows(mlp, args, kwargs):
        if _capturer() is not None and kwargs.get("total_tokens") is not None:
            raise RuntimeError(
                "routed-experts capture needs every token's route on this rank, but SGLang "
                "split the MoE input over the expert-parallel ranks"
            )

    def routed(gate, args, output):
        capturer = _capturer()
        if capturer is not None:
            capturer.capture(gate.rlk_visit, output[1])

    for layer in layers:
        layer.register_forward_pre_hook(enter, with_kwargs=True)
        layer.mlp.register_forward_pre_hook(partial_rows, with_kwargs=True)
        layer.mlp.gate.register_forward_hook(routed)
