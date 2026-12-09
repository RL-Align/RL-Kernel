# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""One-command synthetic smoke of the fixed-input ablation harness."""

from __future__ import annotations

import dataclasses
import hashlib
import shutil
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import torch

from rl_engine.validation.ablation.fixed_input import (
    FixedInputManifest,
    FixedInputModel,
    FixedInputParallelLayout,
    FixedInputProbability,
    VocabContract,
    dump_fixed_input,
)
from rl_engine.validation.ablation.report import (
    AblationReport,
    build_matrix_report,
    verify_matrix_reproducibility,
    write_report,
)
from rl_engine.validation.ablation.runner import run_matrix
from rl_engine.validation.ablation.scoring import ReferenceTorchScorer, ScoringContext, SideScore
from rl_engine.validation.ablation.selection import (
    AblationCase,
    GroupSelection,
    build_default_matrix,
)
from rl_engine.validation.cross_config.artifacts import ArtifactStore
from rl_engine.validation.cross_config.schema import (
    CanonicalScoringBatch,
    ScoreSide,
    SemanticIdentitySpec,
)

__all__ = [
    "DivergentSmokeScorer",
    "SMOKE_EXPERIMENT_ID",
    "SmokeCausalLM",
    "SmokeResult",
    "run_smoke",
]

SMOKE_EXPERIMENT_ID = "fixed-input-smoke"


class SmokeCausalLM(torch.nn.Module):
    """Deterministic tiny causal model with a fixed seed and no parameters."""

    def __init__(self, vocab: int = 32, dim: int = 16, seed: int = 7):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.register_buffer(
            "embed", torch.randn(vocab, dim, generator=generator).to(torch.float32)
        )
        self.register_buffer("head", torch.randn(dim, vocab, generator=generator).to(torch.float32))

    def forward(self, input_ids, attention_mask=None, position_ids=None):
        del attention_mask, position_ids
        hidden = torch.nn.functional.embedding(input_ids, self.embed)
        return SimpleNamespace(logits=hidden @ self.head)


class DivergentSmokeScorer(ReferenceTorchScorer):
    """Adds a deterministic labeled perturbation whenever a selection is not strict."""

    perturbation: float = 1e-2

    @property
    def implementation_fingerprint(self) -> str:
        return "smoke.divergent.v1"

    def execution_identity(self) -> dict[str, Any]:
        identity = super().execution_identity()
        identity["engine"] = "divergent-smoke"
        identity["synthetic"] = True
        identity["construction_options"] = {
            **dict(identity.get("construction_options", {})),
            "perturbation": float(self.perturbation),
            "synthetic_model": True,
        }
        return identity

    def score(
        self,
        batch: CanonicalScoringBatch,
        selection: GroupSelection,
        *,
        context: Optional[ScoringContext] = None,
    ) -> SideScore:
        score = super().score(batch, selection, context=context)
        evidence = {
            **dict(score.provenance.evidence),
            "synthetic_smoke": True,
            "synthetic_model": True,
        }
        metadata = {
            **dict(score.metadata),
            "synthetic_smoke": True,
            "synthetic_model": True,
        }
        if selection.is_strict():
            provenance = dataclasses.replace(
                score.provenance,
                implementation_fingerprint=self.implementation_fingerprint,
                evidence=evidence,
            )
            return SideScore(
                selected_logprobs=score.selected_logprobs,
                active_mask=score.active_mask,
                scorer=score.scorer,
                provenance=provenance,
                metadata=metadata,
            )

        count = score.selected_logprobs.numel()
        noise = (torch.arange(count, device=score.selected_logprobs.device) % 7).float() + 1.0
        noise = (noise / 8.0 * self.perturbation).reshape(score.selected_logprobs.shape)
        perturbed = (score.selected_logprobs + noise).to(score.selected_logprobs.dtype)
        actual = dict(score.provenance.actual)
        actual["logp"] = f"{actual['logp']}+simulated-divergence"
        provenance = dataclasses.replace(
            score.provenance,
            actual=actual,
            implementation_fingerprint=self.implementation_fingerprint,
            evidence=evidence,
        )
        return SideScore(
            selected_logprobs=perturbed,
            active_mask=score.active_mask,
            scorer=score.scorer,
            provenance=provenance,
            metadata=metadata,
        )


@dataclass(frozen=True)
class SmokeResult:
    report: AblationReport
    output_dir: Path
    reproducibility: Optional[dict[str, Any]]
    strict_row_zero: bool
    reproducible: Optional[bool]
    granularity: str = "unit"
    kind: str = "synthetic_smoke"

    def summary_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "experiment_id": self.report.experiment_id,
            "granularity": self.granularity,
            "output_dir": str(self.output_dir),
            "strict_row_zero": self.strict_row_zero,
            "reproducible": self.reproducible,
            "row_count": len(self.report.rows),
            "reproducibility": self.reproducibility,
        }


def run_smoke(
    root: str | Path,
    *,
    device: str = "cpu",
    seed: int = 7,
    repeat: bool = True,
    simulate_divergence: bool = False,
    experiment_id: str = SMOKE_EXPERIMENT_ID,
    granularity: str = "unit",
) -> SmokeResult:
    """Dump one fixed input, run the matrix, report, and optionally re-verify."""

    root = Path(root)
    for subdir in ("run-a", "run-b"):
        stale_store = ArtifactStore(root / subdir)
        shutil.rmtree(stale_store.experiment_dir(experiment_id), ignore_errors=True)

    cases = build_default_matrix(granularity=granularity)
    manifest, batch = _smoke_input(seed=seed, experiment_id=experiment_id)
    model = SmokeCausalLM(seed=seed).to(device=torch.device(device))
    report = _run_once(
        root / "run-a",
        manifest,
        batch,
        model,
        device,
        simulate_divergence,
        cases=cases,
    )
    strict_row = report.strict_row
    strict_row_zero = bool(
        strict_row is not None
        and strict_row.present
        and not strict_row.invalid_metrics
        and strict_row.mismatch_bits == 0
        and strict_row.mismatch_count == 0
        and not strict_row.fallback_detected
    )
    reproducibility: Optional[dict[str, Any]] = None
    reproducible: Optional[bool] = None
    if repeat:
        second = _run_once(
            root / "run-b",
            manifest,
            batch,
            model,
            device,
            simulate_divergence,
            cases=cases,
        )
        store_a = ArtifactStore(root / "run-a")
        store_b = ArtifactStore(root / "run-b")
        repro_report = verify_matrix_reproducibility(
            store_a,
            store_b,
            experiment_id,
            cases=cases,
        )
        reproducibility = repro_report.to_dict()
        reproducible = repro_report.reproducible
        if reproducible:
            report = second
    paths = write_report(report, root)
    return SmokeResult(
        report=report,
        output_dir=paths["markdown"].parent,
        reproducibility=reproducibility,
        strict_row_zero=strict_row_zero,
        reproducible=reproducible,
        granularity=granularity,
    )


def _run_once(
    root: Path,
    manifest: FixedInputManifest,
    batch: CanonicalScoringBatch,
    model: torch.nn.Module,
    device: str,
    simulate_divergence: bool,
    *,
    cases: tuple[AblationCase, ...],
) -> AblationReport:
    store = ArtifactStore(root)
    dump_fixed_input(store, manifest, batch)
    rollout = ReferenceTorchScorer(
        side=ScoreSide.ROLLOUT, model=model, model_id="smoke-tiny", device=device
    )
    training_cls = DivergentSmokeScorer if simulate_divergence else ReferenceTorchScorer
    training = training_cls(
        side=ScoreSide.TRAINING, model=model, model_id="smoke-tiny", device=device
    )
    run_matrix(
        store,
        manifest=manifest,
        batch=batch,
        rollout_scorer=rollout,
        training_scorer=training,
        cases=cases,
    )
    return build_matrix_report(store, manifest.experiment_id, cases=cases)


def _smoke_input(
    *, seed: int, experiment_id: str
) -> tuple[FixedInputManifest, CanonicalScoringBatch]:
    generator = torch.Generator().manual_seed(seed + 1)
    vocab = 32
    rows = 2
    columns = 8
    full_ids = torch.randint(0, vocab, (rows, columns + 1), generator=generator)
    input_ids = full_ids[:, :-1].contiguous()
    selected = full_ids[:, 1:].contiguous()
    active = torch.zeros((rows, columns), dtype=torch.bool)
    active[:, 3:] = True
    attention = torch.ones((rows, columns), dtype=torch.bool)
    position_ids = (
        torch.arange(columns, dtype=torch.long).unsqueeze(0).expand(rows, columns).contiguous()
    )
    identity = SemanticIdentitySpec(
        checkpoint_id=f"smoke-seed-{seed}",
        model_version="v0",
        tokenizer_policy=f"smoke-vocab-{vocab}",
        token_ids=tuple(tuple(int(v) for v in row) for row in input_ids.tolist()),
        selected_token_ids=tuple(tuple(int(v) for v in row) for row in selected.tolist()),
        active_mask=tuple(tuple(bool(v) for v in row) for row in active.tolist()),
        attention_mask=tuple(tuple(bool(v) for v in row) for row in attention.tolist()),
        position_ids=tuple(tuple(int(v) for v in row) for row in position_ids.tolist()),
        pre_update_state="smoke",
    )
    batch = CanonicalScoringBatch(
        identity=identity,
        input_ids=input_ids,
        selected_token_ids=selected,
        active_mask=active,
        attention_mask=attention,
        position_ids=position_ids,
    )
    digest = hashlib.sha256(f"smoke-seed-{seed}".encode("utf-8")).hexdigest()
    vocab_contract = VocabContract.resolve(vocab)
    manifest = FixedInputManifest(
        identity=identity,
        experiment_id=experiment_id,
        model=FixedInputModel(
            model_id="smoke-tiny",
            checkpoint_digest=digest,
            real_vocab_size=vocab_contract.real_vocab_size,
            padded_vocab_size=vocab_contract.padded_vocab_size,
        ),
        scenario_id="smoke",
        probability=FixedInputProbability(temperature=1.0, score_dtype="float32"),
        parallel=FixedInputParallelLayout(tp=1, cp=1),
    )
    return manifest, batch
