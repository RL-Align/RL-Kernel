# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Inspect pinned QW4-11 checkpoint metadata without downloading weight payloads.

Read config/index JSON, safetensors headers and the small n-gram size/offset
buffers by default. The optional sample callback can read bounded BF16 ranges.
"""

import argparse
import json
import math
import re
import struct
import urllib.request


def inspect(revision: str, *, sample=None) -> dict:
    if re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise ValueError("revision must be a pinned 40-character commit SHA")
    root = f"https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/{revision}"

    def read_json(name):
        with urllib.request.urlopen(f"{root}/{name}", timeout=45) as response:
            return json.load(response)

    def read_range(name, start, size):
        # Unique range query avoids caches serving a previous byte range.
        url = f"{root}/{name}?ple_range={start}-{start + size - 1}"
        request = urllib.request.Request(
            url, headers={"Range": f"bytes={start}-{start + size - 1}"}
        )
        with urllib.request.urlopen(request, timeout=45) as response:
            expected = f"bytes {start}-{start + size - 1}/"
            if response.status != 206 or not response.headers.get("Content-Range", "").startswith(
                expected
            ):
                raise RuntimeError(
                    "server did not honor the requested range; refusing full download"
                )
            data = response.read(size)
            if len(data) != size:
                raise RuntimeError("truncated range response")
            return data

    config = read_json("config.json")["text_config"]
    index = read_json("model.safetensors.index.json")["weight_map"]
    layer = config["ple_layer_ids"]
    if len(layer) != 1:
        raise ValueError("this QW4-11 inspector expects one PLE layer")
    prefix = f"model.language_model.layers.{layer[0] - 1}.ple."
    names = {key: value for key, value in index.items() if key.startswith(prefix)}
    headers = {}
    for filename in sorted(set(names.values())):
        length = struct.unpack("<Q", read_range(filename, 0, 8))[0]
        if not 0 < length <= 16 * 1024 * 1024:
            raise ValueError("unexpected safetensors header size")
        headers[filename] = (length, json.loads(read_range(filename, 8, length)))

    def entry(name):
        return headers[names[name]][1][name]

    def integer_buffer(suffix):
        name = prefix + "ple_embedding." + suffix
        info = entry(name)
        if info["dtype"] != "I64":
            raise ValueError(f"unexpected dtype for {name}")
        start, end = info["data_offsets"]
        if end - start != math.prod(info["shape"]) * 8 or end - start > 4096:
            raise ValueError("unexpected metadata buffer size")
        data = read_range(names[name], 8 + headers[names[name]][0] + start, end - start)
        return list(struct.unpack("<" + "q" * ((end - start) // 8), data))

    sizes = integer_buffer("ngram_heads_vocab_sizes")
    offsets = integer_buffer("ngram_heads_offsets")
    expected_offsets, total = [], 0
    for size in sizes:
        if size <= 0:
            raise ValueError("nonpositive vocabulary size")
        expected_offsets.append(total)
        total += size
    if offsets != expected_offsets:
        raise ValueError("non-cumulative head offsets")
    heads = (config["ngram_size"] - 1) * config["heads_per_ngram"]
    parts = config["split_ngram_parts"]
    divisor = config["make_ngram_vocab_size_divisible_by"]
    padded = ((total + divisor - 1) // divisor) * divisor
    if len(sizes) != heads or padded % parts or config["ple_embed_dim"] % heads:
        raise ValueError("incompatible head/shard geometry")
    span = padded // parts
    physical = ((span + divisor - 1) // divisor) * divisor
    width = config["ple_embed_dim"] // heads
    pattern = re.compile(re.escape(prefix) + r"ple_embedding\.ngram_embedding\.shard_(\d+)\.weight")
    shard_names = {int(m[1]): name for name in names if (m := pattern.fullmatch(name))}
    if set(shard_names) != set(range(parts)):
        raise ValueError("checkpoint shard IDs are missing or unexpected")
    stored_heights = set()
    for name in shard_names.values():
        info = entry(name)
        # VeOmni runtime may allocate divisor padding which export crops away.
        if info["shape"] not in ([span, width], [physical, width]) or info["dtype"] != "BF16":
            raise ValueError(f"unexpected table shape/dtype: {name}: {info}")
        stored_heights.add(info["shape"][0])
    report = {
        "model": "Qwen/Qwen4-35B-A3B",
        "revision": revision,
        "layer_prefix": prefix,
        "logical_rows": total,
        "global_padded_rows": padded,
        "rows_per_shard": span,
        "runtime_padded_rows_per_shard": physical,
        "checkpoint_rows_per_shard": sorted(stored_heights),
        "shard_count": parts,
        "head_count": heads,
        "head_dim": width,
        "head_vocab_sizes": sizes,
        "head_offsets": offsets,
        "convolution_dilation": config["ngram_size"],
        "convolution_history": (config["ple_conv_kernel_size"] - 1) * config["ngram_size"],
        "non_table_tensors": {
            name: {"shape": entry(name)["shape"], "dtype": entry(name)["dtype"]}
            for name in sorted(names)
            if not pattern.fullmatch(name)
        },
        "evidence": "config/index, headers and size/offset buffers only; no weight verification",
    }

    if sample is not None:
        report["multipliers"] = integer_buffer("layer_multipliers")

        def fetch(name, offset, size):
            info = entry(name)
            start, end = info["data_offsets"]
            if (
                info["dtype"] != "BF16"
                or end - start != math.prod(info["shape"]) * 2
                or offset < 0
                or not 0 < size <= 4194304
                or offset + size > end - start
            ):
                raise ValueError("invalid BF16 range")
            return read_range(names[name], 8 + headers[names[name]][0] + start + offset, size)

        sample(report, shard_names, fetch)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True)
    print(json.dumps(inspect(parser.parse_args().revision), indent=2))
