# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Natural-text token fixture for the full 93-layer Kimi-K3.1 chain (RFC #924 item 29).

    python tools/validation/kimi_k31_text_fixture.py --ckpt CKPT --out tokens.json \\
        [--lengths 2304,416,128]

Tokenizes files of this repository (``LICENSE``, ``README.md``, ``docs/...``; their SHA-256 is
recorded) with the released ``tiktoken.model`` and the split pattern of the released
``tokenization_kimi.py`` (copied below as data; the downloaded Python file is not imported).
Every request is ``[BOS] + text tokens`` cut to ``length + 1`` ids (inputs ``[:-1]``, next-token
targets ``[1:]``). Natural text makes the selected-token logprobs a sanity check that the chain
is the model (a correct forward gives a low NLL; uniform random ids give about ln(163840) = 12).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path

#: ``TikTokenTokenizer.pat_str`` of the released tokenization_kimi.py (rev 80aff651)
PAT_STR = "|".join(
    [
        r"""[\p{Han}]+""",
        r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",  # noqa: E501
        r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",  # noqa: E501
        r"""\p{N}{1,3}""",
        r""" ?[^\s\p{L}\p{N}]+[\r\n]*""",
        r"""\s*[\r\n]+""",
        r"""\s+(?!\S)""",
        r"""\s+""",
    ]
)
BOS_ID = 163584  # tokenizer_config bos_token "[BOS]" (item 01 manifest token_ids)
REPO = Path(__file__).resolve().parents[2]
SOURCES = (
    ("LICENSE", "README.md"),
    ("docs/contracts/k31_router.md",),
    ("docs/contracts/k31_operator_trace.md",),
)


def load_ranks(path: str) -> dict:
    ranks = {}
    with open(path, "rb") as f:
        for line in f:
            if line.strip():
                tok, rank = line.split()
                ranks[base64.b64decode(tok)] = int(rank)
    return ranks


def main() -> None:
    import tiktoken

    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lengths", default="2304,416,128")
    a = ap.parse_args()
    lengths = [int(x) for x in a.lengths.split(",")]
    model = os.path.join(a.ckpt, "tiktoken.model")
    enc = tiktoken.Encoding(
        name="kimi_k31", pat_str=PAT_STR, mergeable_ranks=load_ranks(model), special_tokens={}
    )
    requests, sources = [], []
    for n, files in zip(lengths, SOURCES * (1 + len(lengths) // len(SOURCES))):
        text = ""
        for f in files:
            text += (REPO / f).read_text(encoding="utf-8") + "\n"
        ids = [BOS_ID] + enc.encode_ordinary(text)
        if len(ids) < n + 1:
            raise SystemExit(f"{files} give {len(ids)} tokens, need {n + 1}")
        requests.append(ids[: n + 1])
        sources.append(
            {
                "files": list(files),
                "sha256": [hashlib.sha256((REPO / f).read_bytes()).hexdigest() for f in files],
            }
        )
    tok_sha = hashlib.sha256(open(model, "rb").read()).hexdigest()
    out = {
        "tokenizer": {"file": "tiktoken.model", "sha256": tok_sha, "bos_id": BOS_ID},
        "sources": sources,
        "lengths": lengths,
        "requests": requests,
    }
    Path(a.out).write_text(json.dumps(out))
    print(f"wrote {a.out}: lengths {[len(r) - 1 for r in requests]}, tokenizer {tok_sha[:12]}")


if __name__ == "__main__":
    main()
