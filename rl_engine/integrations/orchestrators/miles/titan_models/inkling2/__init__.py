# SPDX-License-Identifier: Apache-2.0
"""INK-56: the Inkling2 TorchTitan model package Miles loads as ``inkling2``.

``RL_KERNEL_INKLING2_STRICT=1`` builds the strict model; the diagnostic
``RL_KERNEL_INKLING2_TRAIN_MODE`` overrides it
(``rl_engine.integrations.common.inkling2_strict_env``):

``passthrough`` (without the strict switch)
    Exactly the Miles model: the config comes from Miles' own
    ``build_model_config`` and is returned unchanged. Used to prove that the
    loading seam itself changes nothing (bitwise-equal trainer replay).
``strict``
    The same module tree, parameter names and FSDP2/EP layout, with each
    submodule's forward routed through RL-Kernel strict operators
    (``strict.py``).

The Miles parameter tree is never changed, so the state-dict adapter, the HF
export and the weight sync to SGLang are the Miles ones.
"""

import sys

from miles.backends.torchtitan_utils.models.inkling2 import (
    build_model_config as _miles_build_model_config,
)
from miles.backends.torchtitan_utils.models.inkling2 import dist_muon_layouts

from rl_engine.integrations.common.inkling2_strict_env import TRAIN_MODE as MODE_ENV
from rl_engine.integrations.common.inkling2_strict_env import train_mode

__all__ = ["MODE_ENV", "build_model_config", "dist_muon_layouts", "train_mode"]


def build_model_config(
    flavor: str, *, parallelism, seq_len: int, attn_backend: str = "flex", hf_config
):
    """Same signature as Miles' builder, which Miles inspects for ``hf_config``."""
    mode = train_mode()
    config = _miles_build_model_config(
        flavor,
        parallelism=parallelism,
        seq_len=seq_len,
        attn_backend=attn_backend,
        hf_config=hf_config,
    )
    degrees = ""
    if mode == "strict":
        from rl_engine.integrations.orchestrators.miles.titan_models.inkling2.strict import (
            strict_model_config,
        )
        from rl_engine.models.inkling2.strict.topology import check_trainer

        # FSDP2 + EP only; TP / CP / PP would hand whole-tensor strict operators a shard
        degrees = f" parallel={check_trainer(parallelism)}"
        config = strict_model_config(config, hf_config)
    print(
        f"[rlk-inkling2] {__name__} mode={mode} model={type(config).__qualname__}{degrees}",
        file=sys.stderr,
        flush=True,
    )
    return config
