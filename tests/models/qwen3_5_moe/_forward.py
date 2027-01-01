# SPDX-License-Identifier: Apache-2.0
"""Model loading and token-only smoke diagnostics in a dedicated process group."""

from __future__ import annotations

import json
import math
import os
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

from rl_engine.validation.fixtures.qwen3_6_checkpoint import (
    ARCHITECTURE,
    DIAGNOSTIC_LAYER_TYPES,
    FixtureError,
)
from rl_engine.validation.fixtures.qwen3_6_layout import VISUAL_PREFIX


def _transformers_forward(
    model_dir: Path, device: Any, ids: list[int], include_visual: bool
) -> tuple[int, dict[str, Any]]:
    import torch

    guard = (
        patch.dict(sys.modules, {"causal_conv1d": None, "fla": None})
        if device.type == "cpu"
        else nullcontext()
    )
    with guard:
        from transformers import Qwen3_5MoeForConditionalGeneration

        model, loading = cast(
            tuple[Qwen3_5MoeForConditionalGeneration, dict[str, Any]],
            Qwen3_5MoeForConditionalGeneration.from_pretrained(
                model_dir,
                local_files_only=True,
                dtype=torch.float32 if device.type == "cpu" else "auto",
                attn_implementation="eager",
                output_loading_info=True,
            ),
        )
        missing = [
            name
            for name in loading["missing_keys"]
            if include_visual or not name.startswith(VISUAL_PREFIX)
        ]
        if missing or loading["unexpected_keys"] or loading["mismatched_keys"]:
            raise FixtureError(f"Transformers did not load the fixture tensors exactly: {loading}")
        model.eval().to(device)
        inputs = torch.tensor([ids], device=device)
        with torch.inference_mode():
            logits = model(input_ids=inputs, use_cache=False).logits.float()
            if not torch.isfinite(logits).all().item():
                raise FixtureError("Transformers produced nonfinite logits")
            return logits[0, -1].argmax().item(), {
                "logits_shape": list(logits.shape),
                "logits_min": logits.min().item(),
                "logits_max": logits.max().item(),
                "first_token_logprobs": logits[0, -1].log_softmax(-1).tolist(),
            }


def _sglang_forward(
    model_dir: Path, device: Any, ids: list[int], include_visual: bool
) -> tuple[int, dict[str, Any]]:
    if device.type != "cuda":
        raise FixtureError("The SGLang diagnostic requires a CUDA device")

    import sglang
    from sglang.srt.server_args import ServerArgs

    supported = getattr(ServerArgs, "LANGUAGE_MODEL_ONLY_ARCHITECTURES", None)
    if not include_visual and supported is not None and ARCHITECTURE not in supported:
        # Verified on sglang 0.5.22: model_hook validates language_model_only against
        # ServerArgs.LANGUAGE_MODEL_ONLY_ARCHITECTURES, which lists only
        # DeepseekV4ForCausalLM, MuseGlimmerForConditionalGeneration,
        # Cosmos3ForConditionalGeneration, and Cosmos3EdgeForConditionalGeneration.
        # Qwen3_5MoeForConditionalGeneration is not in the allowlist, so the
        # text-only diagnostic appends it before engine startup.
        ServerArgs.LANGUAGE_MODEL_ONLY_ARCHITECTURES = (*supported, ARCHITECTURE)

    engine = sglang.Engine(
        model_path=str(model_dir),
        device="cuda",
        base_gpu_id=device.index or 0,
        tp_size=1,
        dtype="bfloat16",
        context_length=128,
        max_running_requests=1,
        max_total_tokens=256,
        max_mamba_cache_size=8,
        attention_backend="triton",
        sampling_backend="pytorch",
        disable_cuda_graph=True,
        skip_tokenizer_init=True,
        enable_multimodal=False,
        language_model_only=not include_visual,
        log_level="warning",
    )
    try:
        result = engine.generate(
            input_ids=ids,
            sampling_params={"temperature": 0.0, "max_new_tokens": 2, "ignore_eos": True},
            return_logprob=True,
        )
        entries = result["meta_info"]["output_token_logprobs"]
        token_ids = result["output_ids"]
        if (
            not entries
            or len(entries) != len(token_ids)
            or any(
                len(row) < 2 or row[1] != token_id
                for row, token_id in zip(entries, token_ids, strict=True)
            )
        ):
            raise FixtureError("SGLang output_token_logprobs do not align with output_ids")
        logprobs = [float(row[0]) for row in entries]
        if not all(map(math.isfinite, logprobs)):
            raise FixtureError("SGLang did not return finite logprobs for the generated tokens")
        return token_ids[0], {"output_ids": token_ids, "output_token_logprobs": logprobs}
    finally:
        engine.shutdown()


def _main() -> None:
    path, backend, device, visual = sys.argv[1:]
    model_dir = Path(path)
    include_visual = visual == "1"
    ids = [3, 4, 5, 6]
    forward = _transformers_forward if backend == "transformers" else _sglang_forward

    # Redirect native backend logs as well as Python output, leaving stdout for JSON.
    with os.fdopen(os.dup(sys.stdout.fileno()), "w") as result_stream:
        sys.stdout.flush()
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        import torch

        target = torch.device(device)
        token, details = forward(model_dir, target, ids, include_visual)
        json.dump(
            {
                "backend": backend,
                "device": str(target),
                "include_visual": include_visual,
                "layers": len(DIAGNOSTIC_LAYER_TYPES),
                "input_ids": ids,
                "finite": True,
                "next_token_id": token,
                "details": details,
            },
            result_stream,
            allow_nan=False,
        )
        result_stream.write("\n")


if __name__ == "__main__":
    _main()
