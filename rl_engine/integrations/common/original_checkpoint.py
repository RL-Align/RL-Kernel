# SPDX-License-Identifier: Apache-2.0
"""Original safetensors access shared by native Actor and rollout bindings."""

import json
from pathlib import Path

import torch


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate checkpoint index key: {key}")
        result[key] = value
    return result


class OriginalCheckpointSource:
    """Lazy, context-owned original-dtype reads from a file or indexed shards.

    ``stack`` owns every safetensors handle. A tensor and its scale may reside
    in different files. No floating-point conversion or layer renumbering occurs.
    """

    def __init__(self, model_path, stack):
        from safetensors import safe_open

        self._safe_open, self._stack = safe_open, stack
        path = Path(model_path)
        self._root = path.parent if path.is_file() else path
        self._handles = {}
        index = self._root / "model.safetensors.index.json"
        if path.is_file():
            self._files = None
            self._single = path.name
        elif index.is_file():
            metadata = json.loads(index.read_text(), object_pairs_hook=_unique_object)
            self._files = metadata.get("weight_map")
            if not isinstance(self._files, dict) or not self._files:
                raise ValueError("checkpoint index requires a nonempty weight_map")
            for name, filename in self._files.items():
                if (
                    not isinstance(name, str)
                    or not name
                    or not isinstance(filename, str)
                    or Path(filename).name != filename
                    or not filename.endswith(".safetensors")
                ):
                    raise ValueError("invalid original checkpoint index entry")
                if not (self._root / filename).is_file():
                    raise FileNotFoundError(self._root / filename)
        else:
            paths = sorted(self._root.glob("*.safetensors"))
            if len(paths) != 1:
                raise ValueError("checkpoint requires an index or one safetensors file")
            self._files, self._single = None, paths[0].name

    def _handle(self, name=None):
        filename = self._single if self._files is None else self._files[name]
        if filename not in self._handles:
            handle = self._stack.enter_context(
                self._safe_open(str(self._root / filename), framework="pt", device="cpu")
            )
            if self._files is not None:
                expected = {n for n, f in self._files.items() if f == filename}
                if set(handle.keys()) != expected:
                    raise ValueError(f"checkpoint shard/index tensor names disagree: {filename}")
            self._handles[filename] = handle
        return self._handles[filename]

    def keys(self):
        return self._handle().keys() if self._files is None else self._files.keys()

    def get_tensor(self, name):
        return self._handle(name).get_tensor(name)

    def get_slice(self, name):
        return self._handle(name).get_slice(name)

    def shape(self, name):
        return tuple(self.get_slice(name).get_shape())

    def rows(self, name, start, stop):
        value = self.get_slice(name)[start:stop]
        if value.element_size() != 1:
            raise ValueError(f"original one-byte expert code/scale required: {name}")
        return value.view(torch.uint8)
