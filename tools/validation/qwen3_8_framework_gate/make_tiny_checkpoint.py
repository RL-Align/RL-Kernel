# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Build a 4-layer (3 GDN + 1 gated attention) random-weight Qwen3.5-architecture checkpoint.

A smoke-test input only: it carries no Qwen3.8 weights.
"""

import json
import shutil
import sys
from pathlib import Path


def copy_metadata(meta, out):
    """Tokenizer and processor files. A weight index would name shards that are not there."""
    for path in meta.iterdir():
        if path.is_file() and path.name != "config.json" and not path.name.endswith(".index.json"):
            shutil.copy(path, out / path.name)


def main():
    import torch
    from transformers import AutoConfig, Qwen3_5ForConditionalGeneration

    meta, out, seed = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
    config = json.loads((meta / "config.json").read_text())
    text = config["text_config"]
    text.update(
        num_hidden_layers=4,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        hidden_size=256,
        intermediate_size=512,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        mtp_num_hidden_layers=0,
    )
    text["rope_parameters"]["mrope_section"] = [3, 3, 2]
    config["vision_config"].update(
        depth=1,
        hidden_size=64,
        num_heads=4,
        intermediate_size=128,
        out_hidden_size=256,
        deepstack_visual_indexes=[],
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(config, indent=2))
    torch.manual_seed(seed)
    model = Qwen3_5ForConditionalGeneration(AutoConfig.from_pretrained(out)).to(torch.bfloat16)
    model.save_pretrained(out)
    copy_metadata(meta, out)
    saved = json.loads((out / "config.json").read_text())
    print("saved", out.name, saved["architectures"], saved["text_config"]["layer_types"])


if __name__ == "__main__":
    main()
