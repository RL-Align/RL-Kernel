# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #924 item 39: the strict score-centering logp under tensor parallelism.

``torchrun --nproc-per-node <TP> -m rl_engine.validation.kimi_k31.score_centering_tp_check``

Each rank holds its vocabulary shard ``[R, V/TP]`` of the same logits, as Megatron's LM head
leaves them (with or without sequence parallelism, the loss sees every row on every TP rank).
The strict operator and Miles' own ``score_centering.selected_log_probs_and_entropy`` score the
same ``[R, 1 + 128]`` ids (``-1`` padded) with Miles' arguments (true vocabulary, chunk 512).
Reports, from rank 0:

* forward and per-shard gradient drift of strict vs Miles at this TP;
* strict run-to-run bitwise equality (forward and gradient);
* strict TP-n vs strict TP-1 bitwise equality of the forward (the WS2 merge runs in global
  shard order, so the logp must not depend on TP) and of the gathered gradient;
* the readback visit count of the score-centering entry.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any

import torch
import torch.distributed as dist

VOCAB = 163840
ROWS = 1024
CANDIDATES = 128
CHUNK = 512


def main() -> int:
    # the module path, not the package: the package re-exports a function of the same name
    from miles.backends.training_utils.loss.hub.score_centering.selected_log_probs import (
        selected_log_probs_and_entropy as miles_selected_logp,
    )

    from rl_engine.integrations.common import kimi_k31_strict_env as env
    from rl_engine.integrations.orchestrators.miles.kimi_k31_megatron import strict_ops
    from rl_engine.integrations.orchestrators.miles.kimi_k31_megatron.readback import Readback

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", rank)))
    dist.init_process_group("nccl")
    group: Any = dist.new_group(list(range(world)))
    width = VOCAB // world

    gen = torch.Generator(device="cuda").manual_seed(7)
    full = (torch.randn(ROWS, VOCAB, device="cuda", generator=gen) * 4).bfloat16()
    start = torch.randint(0, VOCAB, (ROWS, 1), device="cuda", generator=gen)
    ids = (start + torch.arange(1 + CANDIDATES, device="cuda") * 1283) % VOCAB
    ids[:64, CANDIDATES - 27 :] = -1
    weights = torch.randn(ROWS, 1 + CANDIDATES, device="cuda", generator=gen)
    shard = full[:, rank * width : (rank + 1) * width]

    rb = Readback("trainer", mode="strict", backends=env.backend_names({}), out_dir=None)
    strict = strict_ops.make_selected_log_probs_and_entropy(
        "cuda", rb, num_vocab_tiles=env.ARITH_PARAMS["v1"]["logp_num_vocab_tiles"]
    )
    tp = group if world > 1 else None
    kwargs = {"group": tp, "vocab_size": VOCAB, "chunk_size": CHUNK}

    def run(fn, tensor_parallel=True):
        x = (shard if tensor_parallel else full).clone().requires_grad_()
        out, _ = fn(
            x, ids, **(kwargs if tensor_parallel else {"vocab_size": VOCAB, "chunk_size": CHUNK})
        )
        (out * weights).sum().backward()
        return out.detach(), x.grad.detach()

    s_out, s_grad = run(strict)
    s2_out, s2_grad = run(strict)
    m_out, m_grad = run(miles_selected_logp)
    one_out, one_grad = run(strict, tensor_parallel=False)  # TP 1 on the full vocabulary

    gathered = [torch.empty_like(s_grad) for _ in range(world)]
    dist.all_gather(gathered, s_grad.contiguous(), group=group)
    full_grad = torch.cat(gathered, dim=-1)
    valid = ids >= 0
    report = {
        "tp": world,
        "rows": ROWS,
        "ids_per_row": 1 + CANDIDATES,
        "strict_vs_miles_logp_max_abs": float((s_out - m_out)[valid].abs().max()),
        "strict_vs_miles_grad_max_abs": float((s_grad.float() - m_grad.float()).abs().max()),
        "strict_run_to_run_logp_bitwise": bool(torch.equal(s_out, s2_out)),
        "strict_run_to_run_grad_bitwise": bool(torch.equal(s_grad, s2_grad)),
        "strict_tp_vs_tp1_logp_bitwise": bool(torch.equal(s_out, one_out)),
        "strict_tp_vs_tp1_logp_mismatched": int((s_out != one_out).sum()),
        "strict_tp_vs_tp1_grad_bitwise": bool(torch.equal(full_grad, one_grad)),
        "strict_tp_vs_tp1_grad_mismatched": int((full_grad != one_grad).sum()),
        "padded_ids_zero": bool((s_out[~valid] == 0).all()),
        "readback_entry_visits": rb.snapshot()["ops"]["logp"]["entries"],
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
    }
    flags = torch.tensor(
        [report["strict_run_to_run_logp_bitwise"], report["strict_tp_vs_tp1_logp_bitwise"]],
        device="cuda",
        dtype=torch.int32,
    )
    dist.all_reduce(flags, op=dist.ReduceOp.MIN, group=group)
    report["all_ranks_bitwise_logp"] = bool(flags.all())
    if rank == 0:
        print(json.dumps(report, indent=1, sort_keys=True))
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    sys.exit(main())
