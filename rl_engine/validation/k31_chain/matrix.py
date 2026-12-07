# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Consistency matrix of the item-27 chain (#230 taxonomy): A0, C0-C2, backward B0-B2, A1-A5, HF.

``run_matrix`` runs every row against one fixture and returns a JSON-able dict; rows are computed
lazily so tests / the benchmark can ask for a subset. A row is *bitwise zero* when every traced
boundary row and the selected-token logp are identical; an ablation row is *detected* when it is
not, and carries the first divergent (layer, op, token, element) plus the drift growth.
"""

from __future__ import annotations

import gc
from typing import Callable, Dict, Optional, Sequence

import torch

from rl_engine.contracts.diagnostics.k31_chain import expected_first_drift
from rl_engine.runtime.k31_trace import compare_k31_traces
from rl_engine.validation.k31_chain.boundaries import DriftReport, compare_stores, emit_trace
from rl_engine.validation.k31_chain.chain import (
    ABLATIONS,
    Fixture,
    HFOps,
    K31Chain,
    RunResult,
    StrictOps,
)
from rl_engine.validation.k31_chain.config import layer_schedule
from rl_engine.validation.k31_chain.weights import ChainWeights

#: Where each injected ablation must be first seen: (layer, set of op names). Layers are 0-based;
#: layer 0 is KDA + dense, 1-2 KDA + MoE, 3 DSA + MoE.
EXPECTED_FIRST_DRIFT = expected_first_drift()


def _row_mask(fx: Fixture, reqs: Sequence[int], device) -> torch.Tensor:
    m = torch.zeros(fx.total, dtype=torch.bool, device=device)
    for r in reqs:
        m[fx.cu[r] : fx.cu[r + 1]] = True
    return m


def _logp_equal(a: torch.Tensor, b: torch.Tensor, mask=None) -> bool:
    if mask is not None:
        a, b = a[mask], b[mask]
    return bool(torch.equal(a.view(torch.int32), b.view(torch.int32)))


def _summary(rep: DriftReport, logp_equal: bool) -> dict:
    d = rep.to_dict()
    d["logp_bitwise_equal"] = logp_equal
    d["bitwise_zero"] = rep.bitwise_zero and logp_equal
    return d


class Matrix:
    """Holds the baseline runs (strict train + strict rollout) and evaluates rows against them."""

    def __init__(
        self,
        weights: ChainWeights,
        fx: Fixture,
        *,
        chunk: int = 512,
        decode_tokens: int = 16,
        log: Callable[[str], None] = lambda s: None,
        ablations: Optional[dict] = None,
        expected: Optional[dict] = None,
        chain_kwargs: Optional[dict] = None,
    ):
        self.w, self.fx, self.chunk, self.decode_tokens, self.log = (
            weights,
            fx,
            chunk,
            decode_tokens,
            log,
        )
        self.ablations = ABLATIONS if ablations is None else ablations
        self.expected = EXPECTED_FIRST_DRIFT if expected is None else expected
        self.chain_kwargs = dict(chain_kwargs or {})
        self.strict = K31Chain(weights, StrictOps(), **self.chain_kwargs)
        self.dev = weights.device
        self.base_train: Optional[RunResult] = None
        self.base_roll: Optional[RunResult] = None
        self.rows: Dict[str, dict] = {}

    # --------------------------------------------------------------------------- baselines
    def baselines(self, rollout: bool = True) -> None:
        if self.base_train is None:
            self.base_train = self.strict.run_train(self.fx)
            self.log(f"train baseline {self.base_train.seconds:.2f}s")
        if rollout and self.base_roll is None:
            self.base_roll = self.strict.run_rollout(
                self.fx, chunk=self.chunk, decode_tokens=self.decode_tokens
            )
            self.log(f"rollout baseline {self.base_roll.seconds:.2f}s")

    def _cmp(self, a: RunResult, b: RunResult, reqs=None) -> dict:
        mask = None if reqs is None else _row_mask(self.fx, reqs, self.dev)
        rep = compare_stores(a.store, b.store, self.fx.cu, mask)
        return _summary(rep, _logp_equal(a.logp, b.logp, mask))

    # --------------------------------------------------------------------------- rows
    def A0(self) -> dict:
        self.baselines()
        row = self._cmp(self.base_train, self.base_roll)
        sched = layer_schedule(self.strict.num_layers)
        t_tr = emit_trace(self.base_train.store, sched, role="train")
        t_ro = emit_trace(self.base_roll.store, sched, role="rollout")
        rep = compare_k31_traces(t_tr, t_ro)
        row["trace_events"] = rep.total_events_compared
        row["trace_identical"] = rep.identical
        row["trace_first_divergence"] = (
            None if rep.first_divergence is None else rep.first_divergence.to_dict()
        )
        row["train_tokens_per_s_recorded"] = self.base_train.tokens / self.base_train.seconds
        row["rollout"] = self.base_roll.extra
        self.rows["A0"] = row
        return row

    def C0(self) -> dict:
        """Batch composition: sequence alone / subset in train and rollout, other chunk schedule."""
        self.baselines()
        fx, out = self.fx, {}
        for name, reqs in (("train_alone_req1", [1]), ("train_subset_req0_req2", [0, 2])):
            r = self.strict.run_train(fx, order=reqs)
            out[name] = self._cmp(r, self.base_train, reqs)
            del r
        for name, reqs in (("rollout_alone_req0", [0]), ("rollout_subset_req1_req2", [1, 2])):
            r = self.strict.run_rollout(
                fx, requests=reqs, chunk=self.chunk, decode_tokens=self.decode_tokens
            )
            out[name] = self._cmp(r, self.base_roll, reqs)
            del r
        r = self.strict.run_rollout(fx, chunk=300, decode_tokens=self.decode_tokens + 5)
        out["rollout_other_chunk_decode"] = self._cmp(r, self.base_roll)
        out["train_vs_rollout_other_chunk"] = self._cmp(self.base_train, r)
        del r
        row = {"cases": out, "bitwise_zero": all(c["bitwise_zero"] for c in out.values())}
        self.rows["C0"] = row
        return row

    def C1(self) -> dict:
        """Request reorder: packing order, request / slot / page assignment order."""
        self.baselines()
        fx = self.fx
        order = [2, 0, 1]
        out = {}
        r = self.strict.run_train(fx, order=order)
        out["train_reordered"] = self._cmp(r, self.base_train)
        del r
        r = self.strict.run_rollout(
            fx, requests=[2, 1, 0], chunk=self.chunk, decode_tokens=self.decode_tokens, seed=11
        )
        out["rollout_reordered_new_pages_slots"] = self._cmp(r, self.base_roll)
        del r
        row = {"cases": out, "bitwise_zero": all(c["bitwise_zero"] for c in out.values())}
        self.rows["C1"] = row
        return row

    def C2(self) -> dict:
        """Run-to-run: the identical train and rollout runs again."""
        self.baselines()
        out = {}
        r = self.strict.run_train(self.fx)
        out["train_rerun"] = self._cmp(r, self.base_train)
        del r
        r = self.strict.run_rollout(self.fx, chunk=self.chunk, decode_tokens=self.decode_tokens)
        out["rollout_rerun"] = self._cmp(r, self.base_roll)
        del r
        row = {"cases": out, "bitwise_zero": all(c["bitwise_zero"] for c in out.values())}
        self.rows["C2"] = row
        return row

    def backward_rows(self) -> dict:
        """B0-B2: grad of the selected-token logp sum w.r.t. every layer input and hidden state."""
        fx = self.fx
        base, gbase = self.strict.run_train_backward(fx)
        base.store = None  # only logp and the gradients are compared; free the 30 GB forward store
        out = {"B2_run_to_run": None, "B0_composition": {}, "B1_reorder": None}
        self.log(f"backward baseline {base.seconds:.2f}s")
        r, g = self.strict.run_train_backward(fx)
        r.store = None
        out["B2_run_to_run"] = _summary(
            compare_stores(g, gbase, fx.cu), _logp_equal(r.logp, base.logp)
        )
        del r, g
        for name, reqs in (("alone_req1", [1]), ("subset_req0_req2", [0, 2])):
            r, g = self.strict.run_train_backward(fx, order=reqs)
            r.store = None
            mask = _row_mask(fx, reqs, self.dev)
            out["B0_composition"][name] = _summary(
                compare_stores(g, gbase, fx.cu, mask), _logp_equal(r.logp, base.logp, mask)
            )
            del r, g
        r, g = self.strict.run_train_backward(fx, order=[2, 0, 1])
        r.store = None
        out["B1_reorder"] = _summary(
            compare_stores(g, gbase, fx.cu), _logp_equal(r.logp, base.logp)
        )
        del r, g
        out["grad_boundaries"] = len(gbase.order)
        out["train_backward_seconds"] = base.seconds
        out["train_backward_tokens_per_s"] = base.tokens / base.seconds
        zero = (
            out["B2_run_to_run"]["bitwise_zero"]
            and out["B1_reorder"]["bitwise_zero"]
            and all(v["bitwise_zero"] for v in out["B0_composition"].values())
        )
        out["bitwise_zero"] = zero
        self.rows["B"] = out
        return out

    def ablation(self, key: str) -> dict:
        """Run one ablation row; the ablated operator replaces the strict one in the ROLLOUT run
        (A3 changes both sides: native GEMM in train and rollout)."""
        self.baselines(rollout=False)
        ops = self.ablations[key]()
        chain = K31Chain(self.w, ops, **self.chain_kwargs)
        if ops.rollout_only:
            roll = chain.run_rollout(self.fx, chunk=self.chunk, decode_tokens=self.decode_tokens)
            rep = compare_stores(self.base_train.store, roll.store, self.fx.cu)
            lp_eq = _logp_equal(self.base_train.logp, roll.logp)
            ref = "strict train vs ablated rollout"
        else:
            # host RAM: the ablated train + rollout stores plus both strict baselines do not
            # fit on a 13-layer chain; the strict rollout baseline is deterministic and recomputed
            # lazily by baselines() when a later row needs it.
            if self.strict.offload:
                self.base_roll = None
                gc.collect()
            train = chain.run_train(self.fx)
            roll = chain.run_rollout(self.fx, chunk=self.chunk, decode_tokens=self.decode_tokens)
            rep = compare_stores(train.store, roll.store, self.fx.cu)
            lp_eq = _logp_equal(train.logp, roll.logp)
            ref = "native-GEMM train vs native-GEMM rollout"
            del train
        row = _summary(rep, lp_eq)
        row["comparison"] = ref
        row["detected"] = not row["bitwise_zero"]
        a_keys, b_keys = set(self.base_train.store.order), set(roll.store.order)
        row["boundaries_only_in_strict"] = sorted(str(k) for k in a_keys - b_keys)
        row["boundaries_only_in_ablated"] = sorted(str(k) for k in b_keys - a_keys)
        lay, ops_ok = self.expected[key]
        f = rep.first
        row["expected_first_drift"] = {"layer": lay, "ops": sorted(ops_ok)}
        row["first_drift_correct"] = bool(f is not None and f.layer == lay and f.name in ops_ok)
        lp_diff = (self.base_train.logp - roll.logp).abs()
        row["logp_max_abs_diff_vs_strict_train"] = float(lp_diff.max())
        row["logp_mean_abs_diff_vs_strict_train"] = float(lp_diff.mean())
        row["logp_rows_differing"] = int((lp_diff > 0).sum())
        del roll
        gc.collect()
        torch.cuda.empty_cache()
        self.rows[key] = row
        return row

    def hf_reference(self) -> dict:
        """Strict train chain vs the HF-transcription reference chain (different contracts)."""
        self.baselines(rollout=False)
        ref = K31Chain(self.w, HFOps(), **self.chain_kwargs).run_train(self.fx)
        rep = compare_stores(self.base_train.store, ref.store, self.fx.cu)
        d = rep.to_dict()
        diff = (self.base_train.logp - ref.logp).abs()
        d["logp_max_abs_diff"] = float(diff.max())
        d["logp_mean_abs_diff"] = float(diff.mean())
        d["logp_bitwise_equal_rows"] = int((diff == 0).sum())
        d["rows"] = int(diff.numel())
        d["note"] = (
            "different contracts (HF: default cuBLAS bf16, torch fp32 norm/softmax, token-serial "
            "fp32 KDA reference, dense masked DSA with an ASSUMED indexer); reported, not claimed 0"
        )
        d["reference_seconds"] = ref.seconds
        self.rows["HF"] = d
        del ref
        gc.collect()
        torch.cuda.empty_cache()
        return d


def run_matrix(
    weights: ChainWeights, fx: Fixture, rows: Sequence[str] = ("A0", "C0", "C1", "C2"), **kw
) -> dict:
    m = Matrix(weights, fx, **kw)
    for r in rows:
        if r in ("A0", "C0", "C1", "C2"):
            getattr(m, r)()
        elif r == "B":
            m.backward_rows()
        elif r == "HF":
            m.hf_reference()
        else:
            m.ablation(r)
    return m.rows
