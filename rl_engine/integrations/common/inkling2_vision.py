# SPDX-License-Identifier: Apache-2.0
"""INK-62 / INK-65: the frozen Inkling-2-Mini vision tower, shared by trainer and rollout.

Both sides run SGLang's own ``Inkling2VisionEncoder`` on the checkpoint's BF16
``model.visual.*`` tensors. The encoder is not batch invariant: its dense layers use cuBLAS
kernels chosen by shape, and its attention gets a ``max_seqlen`` summed over all images of
the call. The strict arm therefore encodes **one image per call** (:func:`encode_images`),
so an image's rows depend on that image and the weights only.

``RL_KERNEL_INKLING2_IMAGES=1`` turns the image path on, for the native and the strict arm.
With ``RL_KERNEL_INKLING2_READBACK_DIR`` set, :func:`record_images` writes one JSON line per
encoded image (digest of its input, digest of its rows) to ``<dir>/<side>-<pid>.images``
(not ``*.jsonl``: those files hold one line per forward);
:func:`compare_records` checks that every input has one feature digest over all processes.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
from collections.abc import Iterable, Sequence
from typing import Any

import torch

IMAGES = "RL_KERNEL_INKLING2_IMAGES"
READBACK_DIR = "RL_KERNEL_INKLING2_READBACK_DIR"
VISUAL_PREFIX = "model.visual."


def images_enabled(env=None) -> bool:
    value = (os.environ if env is None else env).get(IMAGES, "0")
    if value not in ("0", "1"):
        raise ValueError(f"{IMAGES}={value!r}; expected 0 or 1")
    return value == "1"


def load_tower(checkpoint: str, device: torch.device | str) -> torch.nn.Module:
    """SGLang's vision encoder with the checkpoint's weights: BF16, frozen, eval mode.

    Every parameter must come from the checkpoint with its stored dtype, and every
    ``model.visual.*`` tensor must be used.
    """
    from safetensors import safe_open
    from sglang.srt.models.inkling2_vision import Inkling2VisionEncoder

    with open(os.path.join(checkpoint, "config.json")) as f:
        config = json.load(f)
    if config.get("vision_config") is None:
        raise ValueError(f"{checkpoint} has no vision_config: it cannot encode images")
    with open(os.path.join(checkpoint, "model.safetensors.index.json")) as f:
        index = json.load(f)["weight_map"]
    names = [name for name in index if name.startswith(VISUAL_PREFIX)]
    tower = Inkling2VisionEncoder(config["vision_config"], config["text_config"]["hidden_size"])
    params = dict(tower.named_parameters())
    wanted = {VISUAL_PREFIX + name for name in params}
    if wanted != set(names):
        raise ValueError(f"vision tensors differ: {sorted(wanted ^ set(names))[:4]}")
    for file in sorted({index[name] for name in names}):
        with safe_open(os.path.join(checkpoint, file), "pt", device="cpu") as f:
            for name in names:
                if index[name] != file:
                    continue
                param, value = params[name.removeprefix(VISUAL_PREFIX)], f.get_tensor(name)
                if value.dtype != param.dtype or value.shape != param.shape:
                    raise ValueError(
                        f"{name}: checkpoint {value.dtype} {tuple(value.shape)}, "
                        f"encoder {param.dtype} {tuple(param.shape)}"
                    )
                param.data.copy_(value)
    return tower.requires_grad_(False).eval().to(device)


@torch.no_grad()
def encode_images(
    tower: torch.nn.Module, patches: torch.Tensor, grids: torch.Tensor
) -> list[torch.Tensor]:
    """BF16 decoder rows of each image, one encoder call per image.

    ``patches`` are the images' ``[N, 2, 40, 40, 3]`` BF16 patches in ``grids`` order;
    ``grids`` is ``[num_images, 3]``.
    """
    if patches.dtype != torch.bfloat16:
        raise TypeError(f"image patches must be BF16, got {patches.dtype}")
    grids = grids.cpu()
    counts = grids.prod(dim=1).tolist()
    if sum(counts) != patches.shape[0]:
        raise ValueError(f"{patches.shape[0]} patches for image grids {grids.tolist()}")
    rows = []
    for index, image in enumerate(patches.split(counts)):
        # a fresh, contiguous input: a slice's storage offset must not reach the kernels
        out = tower(image.clone(memory_format=torch.contiguous_format), grids[index : index + 1])
        if out.dtype != torch.bfloat16 or out.shape[0] != counts[index]:
            raise RuntimeError(f"unexpected vision rows {out.dtype} {tuple(out.shape)}")
        rows.append(out)
    return rows


def tensor_digest(*tensors: torch.Tensor) -> str:
    """SHA-256 over dtype, shape and bytes (copies to the host)."""
    digest = hashlib.sha256()
    for tensor in tensors:
        value = tensor.detach().cpu().contiguous()
        digest.update(f"{value.dtype}{tuple(value.shape)}".encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()[:32]


def record_images(
    side: str, patches: torch.Tensor, grids: torch.Tensor, features: Sequence[torch.Tensor]
) -> None:
    """Append one digest line per encoded image when the readback directory is set."""
    root = os.environ.get(READBACK_DIR)
    if not root:
        return
    grids = grids.cpu()
    os.makedirs(root, exist_ok=True)
    images = patches.split(grids.prod(dim=1).tolist())
    with open(os.path.join(root, f"{side}-{os.getpid()}.images"), "a") as f:
        for image, grid, rows in zip(images, grids, features, strict=True):
            line = {
                "side": side,
                "input": tensor_digest(image, grid),
                "features": tensor_digest(rows),
                "rows": int(rows.shape[0]),
            }
            f.write(json.dumps(line) + "\n")


def read_records(root: str) -> list[dict[str, Any]]:
    records = []
    for path in sorted(glob.glob(os.path.join(root, "*.images"))):
        with open(path) as f:
            records += [json.loads(line) for line in f]
    return records


def compare_records(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Per input digest: which sides encoded it, and whether all feature digests agree."""
    seen: dict[str, dict[str, set[str]]] = {}
    encoded = 0
    for record in records:
        encoded += 1
        seen.setdefault(record["input"], {}).setdefault(record["side"], set()).add(
            record["features"]
        )
    sides = sorted({side for by_side in seen.values() for side in by_side})
    return {
        "encodings": encoded,
        "images": len(seen),
        "images_on_all_sides": sum(set(by_side) == set(sides) for by_side in seen.values()),
        "mismatched_images": sum(len(set().union(*by.values())) != 1 for by in seen.values()),
        "sides": sides,
    }
