# SPDX-License-Identifier: Apache-2.0
"""Muse-Glimmer-30B architecture fingerprint, strict loading and operator trace (RFC #501).

The torch-dependent weight-sync policy is available in the `weight_sync` submodule. The
engine-neutral strict L1 model is in the torch-dependent `model` (weights, decoder layer,
train and paged forwards), `paged` (token layout, paged KV), `head` (selected log-probability),
`lora` (strict unmerged adapters) and `serving` (strict rollout settings) submodules.
"""
