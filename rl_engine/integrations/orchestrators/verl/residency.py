# SPDX-License-Identifier: Apache-2.0
"""Packed-buffer residency alongside official Megatron parameter offload."""

import torch


def move_model_buffers(models, device):
    """Move registered buffers once per object, preserving aliases and original dtype.

    The native parameter/optimizer mover remains responsible for DDP storages.
    Buffers are resolved by their modules at execution/export, never by stale
    captured tensor references. Call only between completed engine operations.
    """
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    moved = {}
    count = size = 0
    with torch.no_grad():
        for model in models:
            for module in model.modules():
                for name, tensor in module._buffers.items():
                    if tensor is None:
                        continue
                    if tensor.requires_grad:
                        raise ValueError("native packed buffers must not require gradients")
                    if id(tensor) not in moved:
                        moved[id(tensor)] = tensor.to(device, non_blocking=False)
                        if tensor.device != device:
                            count += 1
                            size += tensor.numel() * tensor.element_size()
                    module._buffers[name] = moved[id(tensor)]
    return dict(tensors=count, bytes=size, device=str(device))


def clear_qnorm_activations(models):
    """Release saved last-microbatch activations only at the completed phase boundary."""
    from rl_engine.backends.rocm.norm.qnorm_fp8 import FusedQNorm

    for model in models:
        for module in model.modules():
            if isinstance(module, FusedQNorm):
                module._activation = None
                module._raw_input = None
