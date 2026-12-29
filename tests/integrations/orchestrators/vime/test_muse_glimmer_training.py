# SPDX-License-Identifier: Apache-2.0
"""Opt-in, one node. See the Muse VIME integration guide for prerequisites."""

import os
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist


@pytest.mark.skipif(not os.getenv("MUSE_HF_CHECKPOINT"), reason="requires pinned 30B checkpoint")
def test_packed_actor_step(monkeypatch):
    from megatron.core import parallel_state
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from vime.backends.megatron_utils import checkpoint, loss, model

    from rl_engine.integrations.engines.train.megatron.muse_weights import logical_weights
    from rl_engine.integrations.orchestrators.vime.providers import muse_glimmer as muse

    root = os.environ["MUSE_HF_CHECKPOINT"]
    args = SimpleNamespace(
        hf_checkpoint=root,
        custom_model_provider_path=muse.MODEL,
        linear_logp_provider=muse.SCORER,
        linear_logp_provider_mode="strict",
        megatron_to_hf_mode="bridge",
        vocab_size=202048,
        padded_vocab_size=202752,
        tensor_model_parallel_size=int(os.environ["WORLD_SIZE"]),
        pipeline_model_parallel_size=1,
        context_parallel_size=1,
        allgather_cp=False,
        fp16=False,
        bf16=True,
        log_probs_chunk_size=0,
        entropy_coef=0.0,
        rollout_temperature=1.0,
    )
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    try:
        parallel_state.initialize_model_parallel(
            tensor_model_parallel_size=args.tensor_model_parallel_size
        )
        model_parallel_cuda_manual_seed(123)
        monkeypatch.setattr("megatron.training.get_args", lambda: args)
        actor = model.get_model_provider_func(args, "actor")().bfloat16().cuda()
        weights = logical_weights(actor)
        optimizer = torch.optim.SGD(weights.values(), lr=0.001, foreach=False)
        model._install_linear_logp_capture([actor], args)
        checkpoint._load_checkpoint_hf([actor], None, args, root)
        assert all(
            a is b for a, b in zip(weights.values(), logical_weights(actor).values(), strict=True)
        )

        def reject_native(*args, **kwargs):
            raise AssertionError("unexpected fallback")

        monkeypatch.setattr(loss, "calculate_log_probs_and_entropy", reject_native)

        # An appended suffix changes the GEMM shapes. The last prefix row also
        # gains a next-token target, so only compare the shared predictions.
        def prefix_predictions(tokens, rows):
            logits = actor(tokens)
            context = model._take_linear_logp_context(actor)
            return logits[0, :rows].detach().clone(), context.logp[:rows].detach().clone()

        stream = torch.arange(1, 257, device="cuda").unsqueeze(0)
        prefix = stream[:, :96]
        shared = prefix.size(1) - 1
        short_logits, short_scores = prefix_predictions(prefix, shared)
        long_logits, long_scores = prefix_predictions(stream, shared)
        assert torch.equal(short_logits, long_logits)
        assert torch.equal(short_scores, long_scores)

        def score(tokens):
            n = len(tokens)
            cu = torch.arange(0, tokens.numel() + 1, 4, device="cuda", dtype=torch.int32)
            logits = actor(
                tokens.reshape(1, -1), packed_seq_params=SimpleNamespace(cu_seqlens_q=cu)
            )
            context = model._take_linear_logp_context(actor)
            batch = dict(
                unconcat_tokens=list(tokens), total_lengths=[4] * n, response_lengths=[3] * n
            )
            value, _ = loss.sft_loss_function(
                args, batch, logits, torch.mean, linear_logp_context=context
            )
            assert torch.isfinite(value)
            valid = context.logp.view(n, 4)[:, :3]
            assert torch.equal(value, -valid.contiguous().mean())
            return value, valid.detach()

        ids = torch.tensor([[4, 517, 72001, 9], [202047, 3, 8, 4]], device="cuda")
        value, baseline = score(ids)
        value.backward()
        assert len(weights) == 627 and all(w.grad is not None for w in weights.values())
        assert torch.stack([torch.isfinite(w.grad).all() for w in weights.values()]).all()
        if dist.get_rank() == dist.get_world_size() - 1:
            for name in ("lm_head.weight", "model.language_model.embed_tokens.weight"):
                assert not weights[name].grad[-704:].count_nonzero()
        with torch.no_grad():
            assert torch.equal(score(ids[1:])[1], baseline[1:])
            assert torch.equal(score(ids.flip(0))[1], baseline.flip(0))
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            assert not torch.equal(score(ids)[1], baseline)
    finally:
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()
