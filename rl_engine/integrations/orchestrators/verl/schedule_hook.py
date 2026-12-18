# SPDX-License-Identifier: Apache-2.0
"""Run the actor update with one microbatch in flight per pipeline stage.

Official verl cc35929b picks the pipeline schedule inside MegatronEngine.forward_backward_batch with
`get_forward_backward_func()` (workers/engine/megatron/transformer_impl.py:930). Megatron's 1F1B keeps PP - s
microbatches of activations on stage s, so stage 0 of a PP2 run holds two, which can exceed memory on long
sequences.
`pipeline_schedule.py` is the schedule of the DSV4 verl branch, which keeps the same layout
(PP2, EP8, dense DP8) inside memory; it runs the same per-microbatch forward and backward calls in the
same order and only changes how forwards and backwards interleave on the stages other than the last.
"""


def install_one_microbatch_in_flight(engine_config):
    """Replace the schedule getter in verl's Megatron engine for training passes of a PP>=2 non-interleaved layout."""
    pipeline = getattr(engine_config, "pipeline_model_parallel_size", 1)
    virtual = getattr(engine_config, "virtual_pipeline_model_parallel_size", None)
    if pipeline < 2 or virtual not in (None, 1):
        return False
    from verl.workers.engine.megatron import transformer_impl

    from .pipeline_schedule import forward_backward_one_microbatch_in_flight

    current = transformer_impl.get_forward_backward_func
    if getattr(current, "_rlk_one_microbatch_in_flight", False):
        return True

    def get_forward_backward_func():
        megatron_schedule = current()

        def schedule(*args, **kwargs):
            if kwargs.get("forward_only"):
                return megatron_schedule(*args, **kwargs)
            return forward_backward_one_microbatch_in_flight(*args, **kwargs)

        return schedule

    get_forward_backward_func._rlk_one_microbatch_in_flight = True
    transformer_impl.get_forward_backward_func = get_forward_backward_func
    return True
