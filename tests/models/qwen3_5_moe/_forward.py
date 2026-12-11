# SPDX-License-Identifier: Apache-2.0
"""Model loading and token-only smoke diagnostics in a dedicated process group."""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any, cast

from tests.models.qwen3_5_moe._tensor_layout import VISUAL_PREFIX
from tests.models.qwen3_5_moe.fixture import _ARCHITECTURE, FixtureError


def _transformers_forward(
    model_dir: Path, device: Any, ids: list[int], include_visual: bool
) -> tuple[int, dict[str, Any]]:
    import torch

    if device.type == "cpu":
        for name in ("causal_conv1d", "fla"):
            sys.modules[name] = None  # type: ignore[assignment]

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
        }


def _sglang_forward(
    model_dir: Path, device: Any, ids: list[int], include_visual: bool
) -> tuple[int, dict[str, Any]]:
    if device.type != "cuda":
        raise FixtureError("The SGLang diagnostic requires a CUDA device")

    import sglang
    from sglang.srt.server_args import ServerArgs

    supported = getattr(ServerArgs, "LANGUAGE_MODEL_ONLY_ARCHITECTURES", None)
    if not include_visual and supported is not None and _ARCHITECTURE not in supported:
        # The model implements the text-only path before SGLang registers it in this allowlist.
        ServerArgs.LANGUAGE_MODEL_ONLY_ARCHITECTURES = (*supported, _ARCHITECTURE)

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
        logprobs = [float(row[0]) for row in entries]
        token_ids = result["output_ids"]
        if not logprobs or len(logprobs) != len(token_ids) or not all(map(math.isfinite, logprobs)):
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
                "layers": 4,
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
