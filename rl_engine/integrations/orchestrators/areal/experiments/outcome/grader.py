# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""The pinned graders of the #872 protocol.

``dapo_answer_line_v1`` (protocol ``data.reward.grader``) scores the training reward
(+1 / -1). It is DAPO's answer-line grader (verl ``math_dapo``, Minerva-style
normalisation): take the last ``Answer: ...`` line of the response (searched in its last
300 characters), normalise it and the reference the same way, and compare the strings.

``dapo_answer_line_math_verify_v1`` (protocol ``evaluation.grader``) scores the held-out
evaluation (1 / 0 per sample): the same extraction; correct if the strict rule matches OR
math-verify (pinned ``math-verify==0.8.0``, as AReaL pins it) finds the extracted answer
equivalent to the reference. The strict ``dapo_answer_line_v1`` score is reported alongside.

The grader ids and ``implementation_sha256()`` go into every evaluation file, so a change
of this file is visible in the artefacts.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

GRADER_ID = "dapo_answer_line_v1"
EVAL_GRADER_ID = "dapo_answer_line_math_verify_v1"
MATH_VERIFY_VERSION = "0.8.0"
CORRECT_REWARD = 1.0
INCORRECT_REWARD = -1.0
SEARCH_TAIL_CHARS = 300
ANSWER_PATTERN = re.compile(r"(?i)Answer\s*:\s*([^\n]+)")
INVALID = "[INVALID]"

SUBSTITUTIONS = (
    ("an ", ""),
    ("a ", ""),
    (".$", "$"),
    ("\\$", ""),
    (r"\ ", ""),
    (" ", ""),
    ("mbox", "text"),
    (",\\text{and}", ","),
    ("\\text{and}", ","),
    ("\\text{m}", "\\text{}"),
)
REMOVED_EXPRESSIONS = (
    "square", "ways", "integers", "dollars", "mph", "inches", "hours", "km", "units",
    "\\ldots", "sue", "points", "feet", "minutes", "digits", "cents", "degrees", "cm", "gm",
    "pounds", "meters", "meals", "edges", "students", "childrentickets", "multiples",
    "\\text{s}", "\\text{.}", "\\text{\ns}", "\\text{}^2", "\\text{}^3", "\\text{\n}",
    "\\text{}", r"\mathrm{th}", r"^\circ", r"^{\circ}", r"\;", r",\!", "{,}", '"', "\\dots",
)  # fmt: skip


def normalize_final_answer(final_answer: str) -> str:
    """Minerva / DAPO normalisation of a final answer string."""

    final_answer = final_answer.split("=")[-1]
    for before, after in SUBSTITUTIONS:
        final_answer = final_answer.replace(before, after)
    for expression in REMOVED_EXPRESSIONS:
        final_answer = final_answer.replace(expression, "")
    final_answer = re.sub(r"(.*?)(\$)(.*?)(\$)(.*)", "$\\3$", final_answer)
    final_answer = re.sub(r"(\\text\{)(.*?)(\})", "\\2", final_answer)
    final_answer = re.sub(r"(\\textbf\{)(.*?)(\})", "\\2", final_answer)
    final_answer = re.sub(r"(\\overline\{)(.*?)(\})", "\\2", final_answer)
    final_answer = re.sub(r"(\\boxed\{)(.*)(\})", "\\2", final_answer)
    final_answer = re.sub(r"(frac)([^{])(.)", "frac{\\2}{\\3}", final_answer)
    final_answer = re.sub(r"(sqrt)([^{])", "sqrt{\\2}", final_answer)
    final_answer = final_answer.replace("$", "")
    if final_answer.replace(",", "").isdigit():
        final_answer = final_answer.replace(",", "")
    return final_answer.strip()


def extract_answer(response: str) -> str:
    """The last ``Answer:`` line of the response tail, or ``[INVALID]``."""

    matches = ANSWER_PATTERN.findall(response[-SEARCH_TAIL_CHARS:])
    return matches[-1] if matches else INVALID


def is_correct(response: str, reference: str) -> tuple[bool, str]:
    predicted = normalize_final_answer(extract_answer(response))
    return predicted == normalize_final_answer(str(reference)), predicted


def score(response: str, reference: str) -> float:
    """Held-out score of one sample: 1.0 correct, 0.0 otherwise."""

    return 1.0 if is_correct(response, reference)[0] else 0.0


def reward(response: str, reference: str) -> float:
    """Training reward of one sample: +1 correct, -1 otherwise."""

    return CORRECT_REWARD if is_correct(response, reference)[0] else INCORRECT_REWARD


def _latex(text: str) -> str:
    """math-verify reads LaTeX only inside math delimiters."""

    text = text.strip()
    if text.startswith("$") or "\\boxed" in text:
        return text
    return f"${text}$"


def math_verify_equivalent(predicted: str, reference: str) -> bool:
    """math-verify equivalence of an extracted answer and the reference (False on errors)."""

    from math_verify import parse, verify

    try:
        gold = parse(_latex(str(reference)))
        guess = parse(_latex(predicted))
        return bool(gold and guess and verify(gold, guess))
    except Exception:  # malformed LaTeX or a parser timeout counts as not equivalent
        return False


def math_verify_version() -> str | None:
    import importlib.metadata

    try:
        return importlib.metadata.version("math-verify")
    except importlib.metadata.PackageNotFoundError:
        return None


def eval_grade(response: str, reference: str) -> dict[str, float]:
    """Held-out scores of one sample: ``score`` (EVAL_GRADER_ID) and ``score_strict``."""

    extracted = extract_answer(response)
    if extracted == INVALID:
        return {"score": 0.0, "score_strict": 0.0}
    strict = normalize_final_answer(extracted) == normalize_final_answer(str(reference))
    correct = strict or math_verify_equivalent(extracted, reference)
    return {"score": 1.0 if correct else 0.0, "score_strict": 1.0 if strict else 0.0}


def dapo_reward_fn(
    prompt: str,
    completions: str,
    prompt_ids: Any,
    completion_ids: Any,
    answer: str,
    **_: Any,
) -> float:
    """AReaL ``RLVRWorkflow`` reward function (positional signature of the workflow)."""

    return reward(completions, answer)


def implementation_sha256() -> str:
    """Hash of this file, recorded next to ``GRADER_ID``."""

    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


__all__ = [
    "EVAL_GRADER_ID",
    "GRADER_ID",
    "MATH_VERIFY_VERSION",
    "eval_grade",
    "math_verify_equivalent",
    "dapo_reward_fn",
    "extract_answer",
    "implementation_sha256",
    "is_correct",
    "normalize_final_answer",
    "reward",
    "score",
]
