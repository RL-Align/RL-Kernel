# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Single-GPU vLLM 0.19.1 replay probe with an explicit local Qwen2.5 model."""

import json
import os
import subprocess
import sys
from functools import wraps
from importlib.metadata import version
from pathlib import Path

import pytest

ARMS = ("observe", "strict-no-attention", "full-strict-rollout")


@pytest.mark.parametrize("arm", ARMS)
def test_vllm_0191_decode_graph_ffn_readback(tmp_path, arm):
    model = os.getenv("RLK_VLLM_GRAPH_TEST_MODEL")
    if not model:
        pytest.skip("set RLK_VLLM_GRAPH_TEST_MODEL to a local Qwen2.5 checkpoint")

    log = tmp_path / "run.log"
    with log.open("w", encoding="utf-8") as output:
        subprocess.run(
            [sys.executable, __file__, model, str(tmp_path), arm],
            stdout=output,
            stderr=subprocess.STDOUT,
            timeout=480,
            check=True,
        )

    probe = json.loads((tmp_path / "probe.json").read_text())
    (readback_path,) = (tmp_path / "readbacks").glob("vllm-rollout-*.json")
    worker = json.loads(readback_path.read_text())
    assert worker["operators"]["ffn"] == probe["operators_after"]["ffn"]
    assert worker["fallbacks"] == []


def run_probe(model: Path, directory: Path, arm: str) -> None:
    import torch

    from rl_engine.integrations.orchestrators.areal.config import (
        CANONICAL_TP_FIELD,
        CANONICAL_VOCAB_FIELD,
        MODE_FIELD,
        READBACK_FIELD,
        REAL_VOCAB_FIELD,
        VARIANT_FIELD,
        ArealConfig,
    )
    from rl_engine.integrations.orchestrators.areal.install import export_rollout_environment

    assert version("vllm") == "0.19.1"
    model_config = json.loads((model / "config.json").read_text())
    vocab = model_config["vocab_size"]
    config = ArealConfig.from_mapping(
        {
            MODE_FIELD: "observe" if arm == "observe" else "strict",
            VARIANT_FIELD: "strict-no-attention" if arm == "strict-no-attention" else "default",
            READBACK_FIELD: str(directory / "readbacks"),
            CANONICAL_TP_FIELD: 1,
            CANONICAL_VOCAB_FIELD: vocab,
            REAL_VOCAB_FIELD: vocab,
        }
    )
    os.environ.update(export_rollout_environment(config))
    os.environ["VLLM_ATTENTION_BACKEND"] = "FLASH_ATTN"
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

    from vllm import LLM, SamplingParams
    from vllm.config import CompilationConfig, CompilationMode, CUDAGraphMode
    from vllm.forward_context import get_forward_context

    from rl_engine.integrations.engines.rollout.vllm.runtime import get_active_integration

    engine = LLM(
        model=str(model),
        dtype="bfloat16",
        enforce_eager=False,
        enable_sleep_mode=False,
        max_model_len=512,
        gpu_memory_utilization=0.30,
        tensor_parallel_size=1,
        seed=1,
        generation_config="vllm",
        max_num_seqs=4,
        max_num_batched_tokens=512,
        compilation_config=CompilationConfig(
            mode=CompilationMode.VLLM_COMPILE,
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
            cudagraph_capture_sizes=[1, 2, 4],
        ),
    )
    integration = get_active_integration("vllm")
    assert integration is not None

    def ffn_count() -> int:
        return integration.readback()["operators"].get("ffn", {}).get("call_count", 0)

    operators_before = integration.readback()["operators"]
    replays = []
    replay = torch.cuda.CUDAGraph.replay

    @wraps(replay)
    def audit_replay(graph, *args, **kwargs):
        context = get_forward_context()
        before = ffn_count()
        result = replay(graph, *args, **kwargs)
        replays.append(
            {
                "mode": context.cudagraph_runtime_mode.name,
                "before": before,
                "after": ffn_count(),
            }
        )
        return result

    torch.cuda.CUDAGraph.replay = audit_replay
    try:
        (request,) = engine.generate(
            ["What is 2 + 3?"],
            SamplingParams(temperature=1.0, ignore_eos=True, max_tokens=6, logprobs=1, seed=1),
            use_tqdm=False,
        )
    finally:
        torch.cuda.CUDAGraph.replay = replay

    (completion,) = request.outputs
    readback = integration.readback()
    probe = {
        "arm": arm,
        "token_ids": list(completion.token_ids),
        "replays": replays,
        "operators_before": operators_before,
        "operators_after": readback["operators"],
        "fallbacks": readback["fallbacks"],
    }
    (directory / "probe.json").write_text(json.dumps(probe, indent=2, allow_nan=False) + "\n")
    assert "ffn" not in operators_before
    assert len(completion.token_ids) == 6
    assert len(replays) == 5
    assert all(item["mode"] == "FULL" for item in replays)
    expected_calls = model_config["num_hidden_layers"]
    assert all(item["after"] - item["before"] == expected_calls for item in replays)
    ffn = readback["operators"]["ffn"]
    assert ffn["call_count"] == expected_calls * len(replays)
    assert ffn["case_id"] == ("P/P" if arm == "observe" else "R/R")
    assert ffn["implementation"] == ("production" if arm == "observe" else "rl_kernel")
    assert ffn["execution_mode"] == "compiled_cuda_graph"
    assert not readback["fallbacks"]


if __name__ == "__main__":
    run_probe(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
