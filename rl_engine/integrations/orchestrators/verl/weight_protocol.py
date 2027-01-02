# SPDX-License-Identifier: Apache-2.0
"""Versioned original-dtype tensors over verl's unmodified bucketed transport."""

import hashlib
import json
from pathlib import Path

import torch

from rl_engine.integrations.engines.rollout.vllm.checkpoint_sync import digest

HEADER = "__rlk_dsv4_header__"
TRAILER = "__rlk_dsv4_trailer__"
SCHEMA = 1


def descriptor(tensor):
    return dict(shape=list(tensor.shape), dtype=str(tensor.dtype), sha256=digest(tensor))


def checkpoint_identity(directory):
    """Hash original files, including frozen packed codes/scales, on both engines."""
    root = Path(directory)
    files = sorted(root.glob("*.safetensors"))
    if not files or not (root / "config.json").is_file():
        raise ValueError("original safetensors checkpoint and config.json are required")
    files += sorted(root.glob("*.index.json")) + [root / "config.json"]
    files += sorted(path for path in root.glob("*token*") if path.is_file())
    records = {}
    for path in files:
        sha = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 << 20), b""):
                sha.update(block)
        records[path.name] = sha.hexdigest()
    return hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()


def encode_metadata(value, device):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return torch.tensor(list(raw), dtype=torch.uint8, device=device)


def decode_metadata(tensor):
    if tensor.dtype != torch.uint8 or tensor.ndim != 1 or not 0 < tensor.numel() <= 64 << 20:
        raise ValueError("invalid IPC metadata tensor")

    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate metadata key: {key}")
            result[key] = value
        return result

    try:
        result = json.loads(bytes(tensor.cpu().tolist()), object_pairs_hook=unique)
    except (UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("invalid IPC metadata JSON") from error
    if not isinstance(result, dict):
        raise ValueError("IPC metadata must be an object")
    return result


def validate_header(header):
    if set(header) != {"schema", "version", "checkpoint", "manifest"}:
        raise ValueError("invalid weight header fields")
    if (
        type(header["schema"]) is not int
        or header["schema"] != SCHEMA
        or type(header["version"]) is not int
        or header["version"] < 0
    ):
        raise ValueError("invalid weight schema/version")
    sha = header["checkpoint"]
    if not isinstance(sha, str) or len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
        raise ValueError("invalid checkpoint SHA256")
    manifest = header["manifest"]
    if not isinstance(manifest, dict) or not manifest:
        raise ValueError("nonempty weight manifest required")
    for name, item in manifest.items():
        if not isinstance(name, str) or not name or name in (HEADER, TRAILER):
            raise ValueError("invalid tensor name")
        if not isinstance(item, dict) or set(item) != {"shape", "dtype", "sha256"}:
            raise ValueError(f"invalid tensor descriptor: {name}")
        shape, dtype, sha = item["shape"], item["dtype"], item["sha256"]
        if not isinstance(shape, list) or any(type(n) is not int or n < 0 for n in shape):
            raise ValueError(f"invalid tensor shape: {name}")
        if not isinstance(dtype, str) or not isinstance(
            getattr(torch, dtype.removeprefix("torch."), None), torch.dtype
        ):
            raise ValueError(f"invalid tensor dtype: {name}")
        if (
            not isinstance(sha, str)
            or len(sha) != 64
            or any(c not in "0123456789abcdef" for c in sha)
        ):
            raise ValueError(f"invalid tensor SHA256: {name}")
    return header


def weight_stream(tensors, *, manifest, version, checkpoint, device):
    """Frame a standard named-tensor stream; no changes to verl's sender or IPC ABI."""
    header = validate_header(
        dict(schema=SCHEMA, version=version, checkpoint=checkpoint, manifest=manifest)
    )
    yield HEADER, encode_metadata(header, device)
    seen = set()
    for name, tensor in tensors:
        if name in seen or name not in manifest:
            raise ValueError(f"duplicate/unexpected exported tensor: {name}")
        if descriptor(tensor) != manifest[name]:
            raise ValueError(f"export changed after manifest creation: {name}")
        seen.add(name)
        yield name, tensor
    if seen != set(manifest):
        raise ValueError(f"missing exported tensors: {set(manifest) - seen}")
    yield TRAILER, encode_metadata(dict(version=version, tensors=len(seen)), device)


class WeightTransaction:
    """Consume borrowed IPC views within callbacks, and verify real loader readback.

    The caller holds the P1 update scope across *all* buckets. A failed transaction
    leaves that worker unavailable. Version zero verifies without overwriting the
    independently loaded original checkpoint. Nothing retains an IPC tensor view.
    """

    def __init__(self, wrapper, *, checkpoint, version, initial=False, expected_names=None):
        self.wrapper, self.checkpoint = wrapper, checkpoint
        self.version, self.initial = version, initial
        self.header = None
        self.seen, self.checked = set(), {}
        self.ended = False
        self.expected_names = expected_names

    def consume(self, weights, is_last):
        from rl_engine.integrations.engines.rollout.vllm.checkpoint_sync import (
            readback_original_tensor,
            verify_loaded_update,
        )

        local, manifest, before = {}, {}, {}
        parameters = set()
        for name, tensor in weights:
            if self.ended:
                raise ValueError("tensor after transaction trailer")
            if self.header is None:
                if name != HEADER:
                    raise ValueError("weight stream must start with metadata")
                header = validate_header(decode_metadata(tensor))
                if header["version"] != self.version or header["checkpoint"] != self.checkpoint:
                    raise ValueError("weight version/checkpoint mismatch")
                if (
                    self.expected_names is not None
                    and set(header["manifest"]) != self.expected_names
                ):
                    raise ValueError("weight manifest names changed after initial synchronization")
                self.header = header
                continue
            if name == TRAILER:
                trailer = decode_metadata(tensor)
                if trailer != dict(version=self.version, tensors=len(self.seen)):
                    raise ValueError("invalid weight transaction trailer")
                if self.seen != set(self.header["manifest"]):
                    raise ValueError("missing weight tensors")
                self.ended = True
                continue
            if name in self.seen or name not in self.header["manifest"]:
                raise ValueError(f"duplicate/unexpected received tensor: {name}")
            declared = self.header["manifest"][name]
            if descriptor(tensor) != declared:
                raise ValueError(f"received tensor differs from manifest: {name}")
            self.seen.add(name)
            # The PP filter is explicit. Nonlocal tensors are still checked above.
            from rl_engine.integrations.common.dsv4_checkpoint_partition import (
                DSV4CheckpointPartition,
            )

            model = self.wrapper.model
            stage = DSV4CheckpointPartition(
                tuple(range(model.start_layer, model.end_layer)),
                hasattr(model.embed_tokens, "weight"),
                hasattr(model.norm, "weight") and hasattr(self.wrapper.lm_head, "weight"),
                self.wrapper.config.num_hidden_layers,
            )
            if not stage.owns(name):
                continue
            local[name], manifest[name] = tensor, declared
            parameter, _, current = readback_original_tensor(self.wrapper, name, tensor)
            parameters.add(parameter)
            before[name] = digest(current)
        if local:
            if self.initial:
                loaded = parameters
            else:
                # vLLM's loader walks the whole model in each call, so it gets the whole bucket.
                loaded = self.wrapper.load_weights(local.items())
            payload = dict(weights=local, manifest=manifest)
            checked = verify_loaded_update(self.wrapper, payload, loaded)
            for name, record in checked.items():
                record.update(prior_sha256=before[name], changed=before[name] != record["sha256"])
            self.checked.update(checked)
        if is_last and (not self.ended or not self.checked):
            raise ValueError("incomplete or empty local weight transaction")
        if self.ended and not is_last:
            raise ValueError("weight trailer must be in the final IPC bucket")
