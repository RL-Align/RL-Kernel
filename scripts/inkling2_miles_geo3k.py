#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""INK-70: Inkling-2-Mini image-text GRPO on Geometry3K, one 8-GPU node.

Runs ``execute`` of Miles' unchanged ``scripts/run_inkling2_mini.py`` and swaps only its data
arguments for those of Miles' own ``run_inkling2.py --task geo3k``: structured image prompts
(no chat template), the ``math`` reward and ``--sglang-enable-multimodal``.

    RLK=<RL-Kernel>
    export PYTHONPATH=$RLK/rl_engine/integrations/orchestrators/miles/titan_bootstrap:$RLK
    export RL_KERNEL_INKLING2_IMAGES=1            # both arms
    export RL_KERNEL_INKLING2_STRICT=1 RL_KERNEL_INKLING2_ARITH=v3    # strict arm only
    cd /root/miles && python $RLK/scripts/inkling2_miles_geo3k.py \\
        --num-rollout 1 --model-dir <models> --data-dir <datasets> --output-dir <out>

``<datasets>/geo3k`` comes from Miles' ``tools/convert_geo3k_to_messages.py``.
"""

import argparse
import os
import shlex
import sys
from unittest import mock


def geo3k_train_args(train_args: str, data_dir: str) -> str:
    words = shlex.split(train_args)
    words.remove("--apply-chat-template")  # the processor renders the messages with their images
    words[words.index("--prompt-data") + 1] = f"{data_dir}/geo3k/geo3k_train.jsonl"
    words[words.index("--rm-type") + 1] = "math"
    return shlex.join([*words, "--sglang-enable-multimodal"])


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--num-rollout", type=int, required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--extra-args", default="", help="appended to the Miles arguments")
    a = ap.parse_args()
    if os.environ.get("RL_KERNEL_INKLING2_IMAGES") != "1":
        raise SystemExit("set RL_KERNEL_INKLING2_IMAGES=1: the pinned Miles drops image inputs")
    sys.path.insert(0, os.getcwd())
    from scripts import run_inkling2_mini as recipe

    native = recipe.U.execute_train

    def execute_train(train_args: str, **kwargs):
        return native(train_args=geo3k_train_args(train_args, a.data_dir), **kwargs)

    with mock.patch.object(recipe.U, "execute_train", execute_train):
        recipe.execute(
            recipe.ScriptArgs(
                num_nodes=1,
                num_gpus_per_node=8,
                num_rollout=a.num_rollout,
                model_dir=a.model_dir,
                data_dir=a.data_dir,
                output_dir=a.output_dir,
                extra_args=a.extra_args,
            )
        )


if __name__ == "__main__":
    main()
