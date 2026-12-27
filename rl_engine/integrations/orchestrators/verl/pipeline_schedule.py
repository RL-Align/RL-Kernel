# Copyright 2026 Individual Contributor
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Non-interleaved pipeline training schedule with one microbatch in flight per stage.

Megatron's 1F1B (``forward_backward_pipelining_without_interleaving``) runs
``total_stages - current_stage - 1`` warmup forwards, so PP stage 0 of a PP2 run
holds the activations of two microbatches. This schedule runs, on every stage,
forward(i) then backward(i) for i = 0 .. N-1: the same per-microbatch Megatron
``forward_step`` / ``backward_step`` calls with the same arguments, the same
backward (gradient accumulation) order 0 .. N-1, grad sync enabled before the last
backward, and one ``finalize_model_grads_func`` call with the same token count.
Only the interleaving of forwards and backwards on stages other than the last
changes. Every send pairs with exactly one receive on the neighbour stage
(no grouped send/receive), as in Megatron's single-microbatch schedule.
"""

import contextlib

import torch
from megatron.core import parallel_state
from megatron.core.pipeline_parallel import schedules
from megatron.core.pipeline_parallel.p2p_communication import P2PCommunicator
from megatron.core.utils import get_model_config


def _require_supported(config):
    """Refuse the Megatron features whose handling this schedule does not reproduce."""
    unsupported = dict(
        overlap_p2p_comm=bool(getattr(config, "overlap_p2p_comm", False)),
        grad_sync_func=getattr(config, "grad_sync_func", None) is not None,
        param_sync_func=getattr(config, "param_sync_func", None) is not None,
        num_microbatches_with_partial_activation_checkpoints=getattr(
            config, "num_microbatches_with_partial_activation_checkpoints", None
        )
        is not None,
        moe_paged_stash=bool(getattr(config, "moe_paged_stash", False)),
        fine_grained_activation_offloading=bool(
            getattr(config, "fine_grained_activation_offloading", False)
        ),
        cuda_graph_impl_local=getattr(config, "cuda_graph_impl", None) == "local",
    )
    enabled = sorted(name for name, value in unsupported.items() if value)
    if enabled:
        raise ValueError(f"one-microbatch-in-flight schedule does not support: {enabled}")


def forward_backward_one_microbatch_in_flight(
    *,
    forward_step_func,
    data_iterator,
    model,
    num_microbatches: int,
    seq_length: int,
    micro_batch_size: int,
    decoder_seq_length=None,
    forward_only: bool = False,
    collect_non_loss_data: bool = False,
    first_val_step=None,
    p2p_communicator=None,
    pg_collection=None,
):
    """Drop-in for Megatron's non-interleaved training schedule; returns the forward data store."""
    if forward_only:
        raise ValueError("use Megatron's schedule for forward-only passes")
    if isinstance(model, list):
        if len(model) != 1:
            raise ValueError("non-interleaved schedule does not support model chunking")
        model = model[0]
    if isinstance(data_iterator, list):
        if len(data_iterator) != 1:
            raise ValueError("non-interleaved schedule does not support model chunking")
        data_iterator = data_iterator[0]
    config = get_model_config(model)
    _require_supported(config)
    if (p2p_communicator is None) != (pg_collection is None):
        raise ValueError("provide both p2p_communicator and pg_collection, or neither")
    if p2p_communicator is None:
        # Megatron's default single-module path (schedules.py, non-interleaved entry).
        p2p_communicator = P2PCommunicator(
            pp_group=parallel_state.get_pipeline_model_parallel_group(), config=config
        )
        pg_collection = schedules._build_default_pg_collection()
    tp_group, cp_group = pg_collection.tp, pg_collection.cp
    cp_size = cp_group.size()
    first_stage = p2p_communicator.is_pp_first_stage
    last_stage = p2p_communicator.is_pp_last_stage

    embedding_module = None
    if config.finalize_model_grads_func is not None:
        embedding_module = schedules.clear_embedding_activation_buffer(config, model, last_stage)
    if config.timers is not None:
        config.timers("forward-backward", log_level=1).start(barrier=config.barrier_with_L1_time)

    no_sync_func = (
        config.no_sync_func if config.no_sync_func is not None else contextlib.nullcontext
    )
    no_sync_context = no_sync_func()
    no_sync_context.__enter__()

    tensor_shapes = schedules.get_tensor_shapes(
        seq_length=seq_length,
        micro_batch_size=micro_batch_size,
        decoder_seq_length=decoder_seq_length,
        config=config,
        tp_group=tp_group,
        cp_group=cp_group,
    )
    total_num_tokens = torch.zeros([], dtype=torch.int, device="cuda")
    forward_data_store: list = []
    for microbatch in range(num_microbatches):
        input_tensor = p2p_communicator.recv_forward(tensor_shapes, first_stage)
        output_tensor, num_tokens = schedules.forward_step(
            forward_step_func,
            data_iterator,
            model,
            num_microbatches,
            input_tensor,
            forward_data_store,
            config,
            cp_group_size=cp_size,
            collect_non_loss_data=collect_non_loss_data,
            checkpoint_activations_microbatch=None,
            is_first_microbatch=schedules.check_first_val_step(
                first_val_step, False, microbatch == 0
            ),
            current_microbatch=microbatch,
            is_last_stage=last_stage,
        )
        p2p_communicator.send_forward(output_tensor, last_stage)
        total_num_tokens += num_tokens
        schedules.deallocate_output_tensor(output_tensor, config.deallocate_pipeline_outputs)
        output_tensor_grad = p2p_communicator.recv_backward(tensor_shapes, last_stage)
        if microbatch == num_microbatches - 1:
            # Megatron enables grad sync before the last backward of the step.
            no_sync_context.__exit__(None, None, None)
            no_sync_context = None
        input_tensor_grad = schedules.backward_step(
            input_tensor, output_tensor, output_tensor_grad, config
        )
        p2p_communicator.send_backward(input_tensor_grad, first_stage)
    if no_sync_context is not None:  # num_microbatches == 0
        no_sync_context.__exit__(None, None, None)

    if config.finalize_model_grads_func is not None:
        schedules.finish_embedding_wgrad_compute(config, embedding_module, last_stage, tp_group)
        config.finalize_model_grads_func(
            [model],
            total_num_tokens if config.calculate_per_token_loss else None,
            pg_collection=pg_collection,
            force_all_reduce=False,
        )
    if config.timers is not None:
        config.timers("forward-backward").stop()
    return forward_data_store
