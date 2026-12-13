# SPDX-License-Identifier: Apache-2.0
"""Serve a reduced DeepSeek-V4.1 slice with the pinned vLLM engine under the RLK contract.

Writes generated token IDs, their raw FP32 logprobs (bit patterns as hex) and the
contract provenance. Every unsigned feature is switched off explicitly; the
plugin rejects the run if any of them is on.
"""

import argparse
import json
import os
import struct
import sys
import tempfile
from pathlib import Path

PROMPTS = [
    "DeepSeek V4.1 ROCm model test.",
    "Deterministic forward and backward on AMD GPUs.",
    "你好，世界。模型训练与推理一致性测试。",
    "Explain why byte-identical log probabilities between training and inference matter "
    "for reinforcement learning, and list three sources of nondeterminism on GPUs.",
]


def f32_hex(value: float) -> str:
    return struct.pack("<f", value).hex()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    args = parser.parse_args()

    from rl_engine.integrations.engines.rollout.vllm import dsv41_plugin

    plugin_dir = Path(tempfile.mkdtemp(prefix="rlk-dsv41-plugin-"))
    dsv41_plugin.write_plugin_metadata(plugin_dir)
    os.environ["PYTHONPATH"] = os.pathsep.join(
        p for p in (str(plugin_dir), os.environ.get("PYTHONPATH")) if p
    )
    sys.path.insert(0, str(plugin_dir))
    os.environ[dsv41_plugin.ENV] = "1"
    args.out.mkdir(parents=True, exist_ok=True)
    for stale in args.out.glob("provenance-[0-9]*.json"):
        stale.unlink()
    os.environ[dsv41_plugin.PROVENANCE_ENV] = str(args.out.resolve())

    from vllm import LLM, SamplingParams

    llm = LLM(
        model=str(args.model),
        tokenizer=str(args.model),
        enforce_eager=True,
        enable_prefix_caching=False,
        swa_bounded_replay=False,
        limit_mm_per_prompt={"image": 0},
        logprobs_mode="raw_logprobs",
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        seed=0,
    )
    params = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, logprobs=0)
    outputs = llm.generate(PROMPTS, params)
    records = []
    for prompt, out in zip(PROMPTS, outputs, strict=True):
        sample = out.outputs[0]
        chosen = [step[token].logprob for token, step in zip(sample.token_ids, sample.logprobs)]
        records.append(
            {
                "prompt": prompt,
                "prompt_token_ids": list(out.prompt_token_ids),
                "token_ids": list(sample.token_ids),
                "text": sample.text,
                "logprobs_f32_hex": [f32_hex(v) for v in chosen],
                "logprobs": chosen,
            }
        )
    provenance = sorted(args.out.glob("provenance-[0-9]*.json"))
    if not provenance:
        raise RuntimeError("no worker ran the RLK contract preflight")
    (args.out / "outputs.json").write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n")
    (args.out / "provenance.json").write_text(
        json.dumps(
            {
                "workers": [json.loads(p.read_text()) for p in provenance],
                "env": {
                    k: v
                    for k, v in os.environ.items()
                    if k.startswith(("HIP_", "VLLM_", "RLK_", "TRITON_", "AITER_"))
                },
            },
            indent=2,
        )
        + "\n"
    )
    for r in records:
        print(json.dumps({k: r[k] for k in ("prompt", "token_ids", "text")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
