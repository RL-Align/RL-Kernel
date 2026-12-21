# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Import-level checks of the modules each capability goes through. CPU only."""

import importlib
import sys
import traceback

CHECKS = [
    ("vime_plugins.models.qwen3_5", "get_qwen3_5_spec"),
    ("vime_plugins.models.qwen3_5_native", "Qwen3_5NativeAttention"),
    ("vime.backends.megatron_utils.hf_to_megatron", "qwen3_5_hf_tensor"),
    ("vime.backends.megatron_utils.megatron_to_hf.qwen3_5", "convert_qwen3_5_to_hf"),
    ("megatron.core.ssm.gated_delta_net.gdn", "GatedDeltaNet"),
    ("fla.ops.gated_delta_rule", "chunk_gated_delta_rule"),
    ("transformers.models.qwen3_5.modeling_qwen3_5", "Qwen3_5ForConditionalGeneration"),
    ("vllm.model_executor.models.qwen3_5", "Qwen3_5ForConditionalGeneration"),
    ("vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn", "QwenGatedDeltaNetAttention"),
    ("vllm.distributed.weight_transfer.nccl_engine", None),
]


def main():
    failed = False
    for module, name in CHECKS:
        try:
            obj = importlib.import_module(module)
            if name:
                getattr(obj, name)
            print(f"OK   {module} {name or ''}")
        except Exception as exc:
            failed = True
            print(f"FAIL {module} {name or ''}: {type(exc).__name__}: {exc}")
            traceback.print_exc(limit=3)

    try:
        registry = importlib.import_module("vllm.model_executor.models.registry").ModelRegistry
        archs = registry.get_supported_archs()
    except Exception as exc:
        print(f"FAIL vllm registry: {type(exc).__name__}: {exc}")
        return 1
    for arch in ["Qwen3_5ForConditionalGeneration", "Qwen3_5MTP"]:
        if arch in archs:
            print("vllm registry", arch, True)
        else:
            failed = True
            print(f"FAIL vllm registry {arch}: not registered")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
