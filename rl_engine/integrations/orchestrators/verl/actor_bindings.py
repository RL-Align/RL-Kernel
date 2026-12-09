# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Individual Contributor
"""ROCm operator binding migrated from RL-Align/verl PRs #1, #4 and #5."""


def bind_actor_operators(model, *, sparse_workspace_bytes=1 << 30):
    from rl_engine.integrations.engines.train.megatron.native_combine import bind_native_combine
    from rl_engine.integrations.engines.train.megatron.native_compressor import (
        bind_native_compressor,
    )
    from rl_engine.integrations.engines.train.megatron.native_compressor_projection import (
        bind_compressor_projection,
    )
    from rl_engine.integrations.engines.train.megatron.native_hash_route import (
        bind_native_hash_route,
    )
    from rl_engine.integrations.engines.train.megatron.native_inverse_rope import (
        bind_native_inverse_rope,
    )
    from rl_engine.integrations.engines.train.megatron.native_learned_route import (
        bind_native_learned_route,
    )
    from rl_engine.integrations.engines.train.megatron.native_router_projection import (
        bind_native_router_projection,
    )
    from rl_engine.integrations.engines.train.megatron.native_sparse import bind_native_sparse
    from rl_engine.integrations.engines.train.megatron.native_w4a16 import bind_native_w4a16

    for layer in model.decoder.layers[::2]:
        attention = layer.inner_layer.self_attention
        bind_native_sparse(attention.core_attention, max_workspace_bytes=sparse_workspace_bytes)
        bind_native_inverse_rope(attention)
        if getattr(attention.core_attention, "compressor", None) is not None:
            bind_compressor_projection(attention.core_attention.compressor)
            bind_native_compressor(
                attention.core_attention.compressor, attention._rlk_qkv_preprocess
            )
        if getattr(attention.core_attention, "indexer", None) is not None:
            bind_compressor_projection(attention.core_attention.indexer.compressor)
            from rl_engine.integrations.engines.train.megatron.native_compressor_projection import (
                bind_indexer_weights_proj,
            )

            bind_indexer_weights_proj(attention.core_attention.indexer)
            from rl_engine.integrations.engines.train.megatron.native_indexer import (
                bind_production_indexer,
            )

            bind_production_indexer(attention.core_attention, attention._rlk_qkv_preprocess)
    for layer in model.decoder.layers[1::2]:
        mlp = layer.inner_layer.mlp
        bind_native_router_projection(mlp.router)
        binder = bind_native_hash_route if mlp.router.is_hash_layer else bind_native_learned_route
        binder(mlp.router)
        bind_native_w4a16(mlp)
        bind_native_combine(mlp)
