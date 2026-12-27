# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Devices, attention stand-ins and shared setup of the LongCat-Video-Avatar 1.6 model tests."""

import contextlib
import functools
import importlib
import os
import sys
import types
from itertools import accumulate

import pytest
import torch

from rl_engine.models.longcat_video_avatar import head_attention
from rl_engine.validation.models.longcat_video_avatar.reference_runs import (
    fp32_attention,
    fp32_attention_varlen,
)
from rl_engine.validation.models.longcat_video_avatar.strict_profile import (
    StrictProfileError,
    current_profile_id,
)


@pytest.fixture(scope="session", autouse=True)
def _discard_first_cos_and_sin():
    """On the CPU, the first vector-math call of a process with several threads can be partly wrong.

    It was seen for ``cos`` (off by 1.5e-4) with PyTorch 2.7.1 and 2.13 and for ``sqrt`` with 2.7.1,
    and only in some processes, so a test cannot prove that this call is needed.
    """
    x = torch.ones(1 << 20)
    x.cos(), x.sin()


@pytest.fixture
def card():
    """Any CUDA card. A strict record also needs a profile entry for it."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    return torch.device("cuda")


@pytest.fixture
def profile_id(card):
    """The strict profile of the card."""
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":  # cuBLAS has read it by now
        pytest.skip("start pytest with CUBLAS_WORKSPACE_CONFIG=:4096:8")
    try:
        return current_profile_id()
    except StrictProfileError as error:
        pytest.skip(str(error))


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    """The CPU, and the card if there is one."""
    if request.param == "cuda":
        return request.getfixturevalue("card")
    return torch.device("cpu")


def _softmax(q, k, v, dropout_p=0.0, softmax_scale=None, deterministic=False):
    """``flash_attn_func`` as FP32 softmax attention, rounded once to the dtype of its inputs."""
    assert q.dtype == k.dtype == v.dtype
    wide = (x.float() for x in (q, k, v))
    with torch.autocast(q.device.type, enabled=False):
        return fp32_attention(*wide, dropout_p, softmax_scale).to(q.dtype)


def _softmax_varlen(
    q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, deterministic=False
):
    """The same for ``flash_attn_varlen_func``."""
    assert q.dtype == k.dtype == v.dtype
    lengths = cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k
    with torch.autocast(q.device.type, enabled=False):
        return fp32_attention_varlen(*(x.float() for x in (q, k, v)), *lengths).to(q.dtype)


@pytest.fixture
def softmax_attention(monkeypatch):
    """Both FlashAttention calls of ``head_attention`` as FP32 softmax, on any device.

    For modules in FP32, which FlashAttention refuses. In BF16 it shows nothing about the accuracy
    of FlashAttention.
    """

    def varlen(q, k, v, q_lens, k_lens):
        ends = (torch.tensor([0, *accumulate(n)], dtype=torch.int32) for n in (q_lens, k_lens))
        return _softmax_varlen(q, k, v, *ends, max(q_lens), max(k_lens))

    monkeypatch.setattr(head_attention, "flash_attention", _softmax)
    monkeypatch.setattr(head_attention, "flash_attention_varlen", varlen)


@pytest.fixture
def pinned_attention(device, monkeypatch, request):
    """One attention kernel for our modules and the pinned ones, so that their bits can be equal.

    On the card it is FlashAttention 2 with ``deterministic=True``, which the released code does not
    pass. On the CPU it is FP32 softmax, and ``flash_attn`` is a stub package.
    """
    # With the stub in place, the pinned DiT cannot be imported.
    with contextlib.suppress(ImportError):
        importlib.import_module("longcat_video.modules.avatar.longcat_video_dit_avatar")
    if device.type == "cpu":
        request.getfixturevalue("softmax_attention")
        package = types.ModuleType("flash_attn")
        package.flash_attn_func = _softmax
        package.flash_attn_varlen_func = _softmax_varlen
        monkeypatch.setitem(sys.modules, "flash_attn", package)
        return
    package = pytest.importorskip("flash_attn")
    for name in ("flash_attn_func", "flash_attn_varlen_func"):
        call = functools.partial(getattr(package, name), deterministic=True)
        monkeypatch.setattr(package, name, call)
