# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #924 row 55: equal-work rollouts for a timing comparison.

``generate`` is a Miles ``--custom-generate-function-path``: Miles' own single-turn generation
with ``ignore_eos``, so every response has exactly ``--rollout-max-response-len`` tokens. Both
arms of a timing run then generate and train on the same number of tokens with the same sequence
shapes, whatever they sample. ``scripts/kimi_k31_miles_perf_arm.py --fixed-response-len`` selects
it.

A response of another length raises Miles' ``NonRetryableError``: Miles logs any other exception
of a generation task and submits a new one, so the run would continue on unequal work.
"""

from __future__ import annotations

from typing import Any

PATH = f"{__name__}.generate"


async def generate(input: Any) -> Any:
    from miles.rollout.generate_hub.single_turn import generate as native
    from miles.utils.retry_utils import NonRetryableError

    if input.evaluation:
        return await native(input)
    expected = int(input.sampling_params["max_new_tokens"])
    input.sampling_params["ignore_eos"] = True
    output = await native(input)
    samples = output.samples if isinstance(output.samples, list) else [output.samples]
    for sample in samples:
        if sample.status == type(sample).Status.ABORTED:
            continue
        if int(sample.response_length) != expected:
            raise NonRetryableError(
                f"fixed-length rollout: sample {sample.index} has {sample.response_length} "
                f"response tokens, expected {expected}"
            )
    return output


__all__ = ["PATH", "generate"]
