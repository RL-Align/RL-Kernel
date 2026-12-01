# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Prepare DAPO-Math-17k (training) and the held-out benchmarks of the #872 protocol.

Layout written under ``--out``::

    dapo-math-17k/train.jsonl     deduplicated by extra_info.index, decontaminated against
                                  AIME 2024 and MATH500; nothing else lives in this directory
    heldout/math500.jsonl         HuggingFaceH4/MATH-500 test (500)
    heldout/aime2024.jsonl        Maxwell-Jia/AIME_2024 (30)
    heldout/gsm8k.jsonl           openai/gsm8k test (1319, smoke only)
    manifest.json                 sources, row counts, removed rows and sha256 of every file

Every row has ``prompt_text`` (the DAPO user content plus the protocol's
``data.prompt_suffix``; the protocol uses no chat template), ``prompt`` (the DAPO user
content as one user message), ``label`` and ``source_index``. The DAPO conversion is the
VIME dense experiment's ``prepare_dapo_data.convert``.

Decontamination (protocol ``data.train.decontamination``): a training prompt is removed when
its normalised problem text equals a held-out problem, or shares a 13-gram with one that is
not stock phrasing (13-grams found in at least
``data.train.decontamination_ignore_grams_in_min_prompts`` training prompts are ignored).

    python -m rl_engine.integrations.orchestrators.areal.experiments.outcome.prepare_data \\
        --out <data root> --download
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import urllib.request
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

SCHEMA = "rlkernel.areal.outcome.data_manifest.v2"
# The VIME script's default URL (data/train-00000-of-00001.parquet) no longer exists.
SOURCES = {
    "dapo": (
        "https://huggingface.co/datasets/BytedTsinghua-SIA/DAPO-Math-17k/"
        "resolve/main/data/dapo-math-17k.parquet",
        "dapo-math-17k.parquet",
    ),
    "math500": (
        "https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/main/test.jsonl",
        "math500.jsonl",
    ),
    "aime2024": (
        "https://huggingface.co/datasets/Maxwell-Jia/AIME_2024/resolve/main/"
        "aime_2024_problems.parquet",
        "aime_2024.parquet",
    ),
    "gsm8k": (
        "https://huggingface.co/datasets/openai/gsm8k/resolve/main/main/"
        "test-00000-of-00001.parquet",
        "gsm8k_test.parquet",
    ),
}
EXPECTED_ROWS = {"math500": 500, "aime2024": 30, "gsm8k": 1319}
DECONTAMINATE_AGAINST = ("aime2024", "math500")
NGRAM = 13

# DAPO-Math-17k's own instruction, verbatim.
DAPO_PREFIX = (
    "Solve the following math problem step by step. The last line of your response should "
    "be of the form Answer: $Answer (without quotes) where $Answer is the answer to the "
    "problem.\n\n"
)
DAPO_SUFFIX = '\n\nRemember to put your answer on its own line after "Answer:".'


def dapo_prompt_text(problem: str) -> str:
    return f"{DAPO_PREFIX}{problem.strip()}{DAPO_SUFFIX}"


def problem_of(prompt_text: str) -> str:
    """The problem inside a DAPO prompt (the whole text if the template is absent)."""

    text = prompt_text
    if text.startswith(DAPO_PREFIX):
        text = text[len(DAPO_PREFIX) :]
    if text.endswith(DAPO_SUFFIX):
        text = text[: -len(DAPO_SUFFIX)]
    return text


def normalize_problem(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())


def ngrams(text: str, n: int = NGRAM) -> set[tuple[str, ...]]:
    words = text.split()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


class Decontaminator:
    """Exact normalised match, or any shared n-gram, against the held-out problems.

    ``ignored_grams`` drops boilerplate n-grams (stock competition phrasing shared by many
    training prompts; protocol ``decontamination_ignore_grams_in_min_prompts``).
    """

    def __init__(
        self,
        benchmarks: Mapping[str, Iterable[str]],
        ignored_grams: Iterable[tuple[str, ...]] = (),
    ) -> None:
        ignored = set(ignored_grams)
        self.exact: dict[str, str] = {}
        self.grams: dict[tuple[str, ...], str] = {}
        for name, problems in benchmarks.items():
            for problem in problems:
                norm = normalize_problem(problem)
                self.exact[norm] = name
                for gram in ngrams(norm) - ignored:
                    self.grams[gram] = name

    def match(self, problem: str) -> str | None:
        norm = normalize_problem(problem)
        if norm in self.exact:
            return self.exact[norm]
        for gram in ngrams(norm):
            if gram in self.grams:
                return self.grams[gram]
        return None


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".partial")
    with urllib.request.urlopen(url) as response, partial.open("wb") as output:
        while chunk := response.read(8 * 1024 * 1024):
            output.write(chunk)
    partial.replace(destination)


def _field(row: Mapping[str, Any], *names: str) -> Any:
    for name in names:
        if name in row and row[name] is not None:
            return row[name]
    return None


def heldout_records(
    name: str, rows: Iterable[Mapping[str, Any]], prompt_suffix: str = ""
) -> list[dict[str, Any]]:
    """Held-out rows in the training format (DAPO answer-line prompt, label)."""

    records: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        problem = _field(row, "problem", "Problem", "question")
        answer = _field(row, "answer", "Answer")
        if not isinstance(problem, str) or not problem.strip():
            raise ValueError(f"{name} row {index}: missing problem")
        if answer is None or not str(answer).strip():
            raise ValueError(f"{name} row {index}: missing answer")
        answer = str(answer).strip()
        if name == "gsm8k":  # reference solution ending in "#### <number>"
            answer = answer.rsplit("####", 1)[-1].strip().replace(",", "")
        text = dapo_prompt_text(problem)
        record: dict[str, Any] = {
            "prompt_text": text + prompt_suffix,
            "prompt": [{"role": "user", "content": text}],
            "problem": problem.strip(),
            "label": answer,
            "data_source": name,
            "source_index": str(_field(row, "unique_id", "ID", "id") or index),
        }
        for key in ("subject", "level"):
            if key in row:
                record[key] = row[key]
        records.append(record)
    ids = [record["source_index"] for record in records]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{name}: duplicate problem ids")
    return records


def write_jsonl(path: Path, records: Iterable[Mapping[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".partial")
    count = 0
    with partial.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
            count += 1
    partial.replace(path)
    return count


def read_rows(path: Path) -> list[dict[str, Any]]:
    if path.suffix == ".parquet":
        import pyarrow.parquet as parquet

        return list(parquet.read_table(path).to_pylist())
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def frequent_grams(converted: Path, min_prompts: int) -> set[tuple[str, ...]]:
    """n-grams that occur in at least ``min_prompts`` training prompts (boilerplate)."""

    from collections import Counter

    counts: Counter[tuple[str, ...]] = Counter()
    with converted.open(encoding="utf-8") as handle:
        for line in handle:
            text = json.loads(line)["prompt"][0]["content"]
            counts.update(ngrams(normalize_problem(problem_of(text))))
    return {gram for gram, count in counts.items() if count >= min_prompts}


def decontaminated_training(
    converted: Path, output: Path, decontaminator: Decontaminator, prompt_suffix: str = ""
) -> tuple[int, list[dict[str, str]]]:
    removed: list[dict[str, str]] = []

    def rows() -> Iterable[dict[str, Any]]:
        with converted.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                text = row["prompt"][0]["content"]
                hit = decontaminator.match(problem_of(text))
                if hit is not None:
                    removed.append({"source_index": row["source_index"], "matched": hit})
                    continue
                row["prompt_text"] = text + prompt_suffix
                yield row

    kept = write_jsonl(output, rows())
    return kept, removed


def prepare(
    out: Path,
    sources: Mapping[str, Path],
    *,
    check_counts: bool = True,
    prompt_suffix: str = "",
    boilerplate_min_prompts: int | None = None,
    protocol_label: str | None = None,
) -> dict[str, Any]:
    from rl_engine.integrations.orchestrators.vime.experiments.dense.prepare_dapo_data import (
        convert,
    )

    out.mkdir(parents=True, exist_ok=True)
    files: dict[str, Any] = {}
    heldout: dict[str, list[dict[str, Any]]] = {}
    for name in EXPECTED_ROWS:
        records = heldout_records(name, read_rows(sources[name]), prompt_suffix)
        if check_counts and len(records) != EXPECTED_ROWS[name]:
            raise ValueError(f"{name}: expected {EXPECTED_ROWS[name]} rows, found {len(records)}")
        path = out / "heldout" / f"{name}.jsonl"
        write_jsonl(path, records)
        heldout[name] = records
        files[f"heldout/{name}.jsonl"] = {
            "rows": len(records),
            "sha256": sha256(path),
            "source_sha256": sha256(sources[name]),
        }
    staging = out / "staging" / "dapo-converted.jsonl"
    dapo = convert(sources["dapo"], staging)
    ignored = frequent_grams(staging, boilerplate_min_prompts) if boilerplate_min_prompts else set()
    decontaminator = Decontaminator(
        {name: [r["problem"] for r in heldout[name]] for name in DECONTAMINATE_AGAINST},
        ignored_grams=ignored,
    )
    train = out / "dapo-math-17k" / "train.jsonl"
    kept, removed = decontaminated_training(staging, train, decontaminator, prompt_suffix)
    staging.unlink()
    staging.parent.rmdir()
    stray = sorted(p.name for p in train.parent.iterdir() if p != train)
    if stray:
        raise RuntimeError(f"unexpected files next to the training data: {stray}")
    files["dapo-math-17k/train.jsonl"] = {
        "rows": kept,
        "rows_read": dapo["rows_read"],
        "duplicates_removed": dapo["duplicates_removed"],
        "decontaminated_removed": len(removed),
        "sha256": sha256(train),
        "source_sha256": dapo["source_sha256"],
    }
    manifest = {
        "schema": SCHEMA,
        "sources": {name: url for name, (url, _) in SOURCES.items()},
        "protocol": protocol_label,
        "prompt_template": {
            "name": "dapo_answer_line",
            "prefix": DAPO_PREFIX,
            "suffix": DAPO_SUFFIX,
            "prompt_suffix": prompt_suffix,
            "chat_template": None,
        },
        "decontamination": {
            "against": list(DECONTAMINATE_AGAINST),
            "rule": f"normalized_problem_text_exact_or_{NGRAM}gram",
            "boilerplate_min_prompts": boilerplate_min_prompts,
            "ignored_grams": len(ignored),
            "removed_count": len(removed),
            "removed": removed,
        },
        "files": files,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--raw", type=Path, help="source files (default: <out>/raw)")
    parser.add_argument("--download", action="store_true", help="fetch missing sources")
    parser.add_argument(
        "--boilerplate-min-prompts",
        type=int,
        help="override data.train.decontamination_ignore_grams_in_min_prompts (0 = none)",
    )
    parser.add_argument("--protocol", type=Path, help="default: protocol_v0.yaml")
    args = parser.parse_args(argv)
    from rl_engine.integrations.orchestrators.areal.experiments.outcome.protocol_view import (
        load_view,
    )

    view = load_view(args.protocol)
    threshold = (
        view.decontamination_min_prompts
        if args.boilerplate_min_prompts is None
        else args.boilerplate_min_prompts
    )
    raw = args.raw or args.out / "raw"
    paths = {name: raw / filename for name, (_, filename) in SOURCES.items()}
    for name, path in paths.items():
        if not path.is_file():
            if not args.download:
                raise SystemExit(f"missing {path}; pass --download or place it there")
            download(SOURCES[name][0], path)
    manifest = prepare(
        args.out,
        paths,
        prompt_suffix=view.prompt_suffix,
        boilerplate_min_prompts=threshold or None,
        protocol_label=view.label,
    )
    summary = {k: {f: v[f] for f in ("rows", "sha256")} for k, v in manifest["files"].items()}
    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"decontaminated: {len(manifest['decontamination']['removed'])} training prompts removed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
