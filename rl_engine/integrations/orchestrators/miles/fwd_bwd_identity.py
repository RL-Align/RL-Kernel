# SPDX-License-Identifier: Apache-2.0
"""Vendored from ~/rlk-muse/probes/m2/fwd_bwd_identity.py (sha256 7a560bfd39c484f8...), the M2 referee's own record
format (probes/m2/m2_invariants.py reads these records with that file's check_step). Changes: the header, the
example env name below, and ``every_microbatch=False`` also limits ``fwd_nograd`` to its first digest (the
full-weight checksum per no-grad microbatch costs ~0.2 s at L16); the counts ``n`` still count every event;
``fsdp2_local_shards`` names FSDP-managed tensors by their root-prefixed fqn and never adds their unsharded
module attribute (see the comment there); ``checksum_digest`` computes the same (s1, s2, s3) per tensor with
``tensor_checksums`` (one Triton launch per device, exact modular integer sums: the same digests, ~3 s less per
step at L16 than the chunked int64 torch passes).
Attached by ``hooks.patch_titan_actor`` when ``RL_KERNEL_MUSE_M2_DIR`` is set.

Trainer forward -> backward weight-identity hook (RL-kernel plan items 26-27, item 3, binding).

For every training step: the weights (frozen base AND the LoRA adapter) that the forward of the step used are
byte-identical to the ones its backward and its optimizer.step() see. Digests are taken EAGERLY (the value is hashed at
the hook, never a reference kept for later) at:
  fwd_nograd  every forward pre-hook under torch.no_grad (the trainer's logprob recompute / old-logprob pass of the step)
  fwd         every forward pre-hook with grad enabled (each microbatch of the update)
  bwd         the start of each backward (a grad hook on the model output: it fires before any parameter gradient is
              computed)
  opt_pre     the optimizer step pre-hook (torch.optim.Optimizer.register_step_pre_hook): what optimizer.step() reads
  opt_post    the optimizer step post-hook (the weights the next step must start from)
Pass rule per step (and per rank): every digest in fwd_nograd + fwd + bwd + opt_pre is the same value, for the whole
weight set and for the adapter set separately; >= 1 fwd, >= 1 bwd and >= 1 opt_pre (verify fix ~18:40Z: without an
opt_pre digest the "before optimizer.step()" leg was skipped and an optimizer the hooks never saw passed); neither set is
empty (verify fix ~18:40Z: an empty params_fn / lora_filter result, e.g. fsdp2_local_shards finding no FSDP state, gave
the same empty-set digest at every hook, so every mutation passed); and the first forward of step k sees the opt_post
digest of step k-1 (nothing changed the trainer's weights between steps except the optimizer). The number of optimizer
steps in the step (n_opt) is recorded too: it is the evidence for the "exactly 1 update per rollout step" invariant
(m2_invariants.py one_update); this module does not judge it (2 steps fail here anyway when they move the weights).

Digest modes:
  sha256    exact: sha256 over (name, dtype, shape, raw bytes) per tensor in sorted-name order, the same definition as
            adapter_digest_gate.digest_state_dict (a LoRA digest here equals the export digest when the names match).
            Copies every tensor to the host: use it for the adapter (small).
  checksum  device-side (default for the full weight set): per tensor, the bytes as uint32 words w_i (tail bytes as single
            words) -> s1 = sum w_i mod P1, s3 = sum w_i mod P2, s2 = sum (w_i mod P2) * (i mod P2 + 1) mod P2, P1 = 2^31-1,
            P2 = 2147483629 (both prime), integer arithmetic only (order independent, so deterministic on any device);
            then sha256 over (name, dtype, shape, s1, s2, s3). Any change of a single word is detected with certainty (a
            word delta is < 2^32 and cannot be a multiple of P1 * P2); a multi-word change or a permutation escapes only
            if it cancels in both moduli and in the position-weighted sum (~2^-31 for unstructured changes). One host
            transfer per digest (3 int64 per tensor), ~1 read of the weights.

Use (TODO(bundle): attach points; the bundle imports this module with PYTHONPATH=probes/m2):
  from fwd_bwd_identity import WeightIdentityTracker
  wid = WeightIdentityTracker(model, optimizers, rank=dist.get_rank(), log_dir=<M2 dir>/weight_identity)
  wid.attach()                       # once, after the model is wrapped (FSDP2) and the optimizer exists
  ...
  wid.begin_step(step)               # TODO(bundle): Miles TorchNativeTrainRayActor.train() entry (torch_native/actor.py:209,
                                     #   rollout_id + 1); verl ActorRolloutRefWorker.update_actor (engine_workers.py:770)
                                     #   AND before compute_log_prob of the same step (ray_trainer.py old_log_prob), i.e.
                                     #   at the start of the trainer's work for global step `step`
  metrics.update(wid.end_step())     # after the last optimizer step of the step, before the adapter export / weight sync;
                                     #   logs rlk/wid/* + rlk/optimizer_step + rlk/optimizer_steps_in_step, and appends
                                     #   one JSON line per rank to <log_dir>/rank<r>.jsonl (the referee's evidence)
  rlk/optimizer_step is the optimizer's own state['step'] (restored with the optimizer state, so a resumed run continues
  the count, as m2_invariants.one_update and the RS case require), falling back to this tracker's hook count when the
  optimizer keeps no 'step' (verify fix ~18:40Z: it was the hook count, which restarts at 1 in a resumed process, so a
  correct restore failed one_update and RS). TODO(bundle): pass the optimizers that hold the state (TorchTitan's
  OptimizersContainer keeps it in its inner optimizers; with its optimizer CUDA graph on, optim.py:111-141, the step hooks
  may not fire on replay: attach outside the graphed update or disable it for M2).
  params_fn: FSDP2 swaps a module's registered parameters between the sharded DTensor and the unsharded tensor during
  forward/backward, so named_parameters() can change representation between two hooks. The default params_fn digests
  DTensor local shards and plain tensors as they are; under FSDP2 pass params_fn=fsdp2_local_shards(model) (the
  FSDPParam sharded storage, stable through forward/backward), TODO(bundle) verify on GPU with the M2 baseline (every
  step must be ok; a clean baseline that fails here is a representation problem, not a mutation).

  fwd_bwd_identity.py selftest                  (CPU: toy LoRA model, clean steps PASS, every mutation FAILs)
  fwd_bwd_identity.py check RUN/weight_identity [--steps N] [--world-size W]   (exit 0 ok, 1 violation, 2 missing records)
"""

import argparse
import glob
import hashlib
import json
import os
import sys

P1 = 2 ** 31 - 1
P2 = 2147483629
CHUNK = 1 << 24
EVENTS = ("fwd_nograd", "fwd", "bwd", "opt_pre")   # must all carry the same digest within a step
# the digest of an EMPTY tensor set in either mode (sha256 / checksum): never a valid weight or adapter digest
EMPTY_DIGESTS = (hashlib.sha256(b"").hexdigest(), "ck:" + hashlib.sha256(b"").hexdigest())


# --------------------------------------------------------------------------------------- digests
def _local(t):
    t = t.detach()
    if hasattr(t, "to_local"):        # DTensor: the local shard (no collective inside a hook)
        t = t.to_local()
    return t


def tensor_checksum(t):
    """(s1, s2, s3) as an int64 tensor on t's device (see the module docstring)."""
    import torch

    b = _local(t).contiguous().reshape(-1).view(torch.uint8)
    if b.storage_offset() % 4:   # verify fix ~18:40Z: a 2-byte view at an odd element offset (a slice of a flat buffer)
        b = b.clone()            # cannot be viewed as int32 in place (RuntimeError inside the hook): hash a copy
    n = b.numel()
    n4 = n - n % 4
    dev = b.device
    s = torch.zeros(3, dtype=torch.int64, device=dev)
    parts = []
    if n4:
        parts.append(b[:n4].view(torch.int32))
    if n % 4:
        parts.append(b[n4:])
    base = 0
    for words in parts:
        nw = words.numel()
        for start in range(0, nw, CHUNK):
            w = words[start:start + CHUNK].to(torch.int64) & 0xFFFFFFFF
            idx = torch.arange(base + start, base + start + w.numel(), dtype=torch.int64, device=dev)
            wp2 = w % P2
            s[0] = (s[0] + (w % P1).sum()) % P1
            s[1] = (s[1] + (wp2 * (idx % P2 + 1) % P2).sum()) % P2
            s[2] = (s[2] + wp2.sum()) % P2
        base += nw
    return s


def _word_view(t):
    """The tensor's bytes as (int32 words or None, tail uint8 or None), as ``tensor_checksum`` reads them."""
    import torch

    b = _local(t).contiguous().reshape(-1).view(torch.uint8)
    if b.storage_offset() % 4:
        b = b.clone()
    n = b.numel()
    n4 = n - n % 4
    return (b[:n4].view(torch.int32) if n4 else None), (b[n4:] if n % 4 else None)


_KERNEL = None
_BLOCK = 2048
_PROGRAMS = 264


def _build_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def _mod_p1(x):  # x in [0, 2^32): x mod (2^31 - 1)
        y = (x & 0x7FFFFFFF) + (x >> 31)
        return tl.where(y >= 2147483647, y - 2147483647, y)

    @triton.jit
    def _mod_p2(x):  # x in [0, 2^62): x mod 2147483629 (2^31 = 19 mod P2)
        y = (x >> 31) * 19 + (x & 0x7FFFFFFF)  # < 2^31 * 19 + 2^31
        y = (y >> 31) * 19 + (y & 0x7FFFFFFF)  # < 2^31 + 20 * 19
        return tl.where(y >= 2147483629, y - 2147483629, y)

    @triton.jit
    def _sums(ptrs, words, out, BLOCK: tl.constexpr, PROGRAMS: tl.constexpr):
        pid = tl.program_id(0)
        t = tl.program_id(1)
        base = tl.load(ptrs + t).to(tl.pointer_type(tl.int32))
        n = tl.load(words + t)
        offs = tl.arange(0, BLOCK).to(tl.int64)
        a1 = tl.zeros([BLOCK], dtype=tl.int64)
        a2 = tl.zeros([BLOCK], dtype=tl.int64)
        a3 = tl.zeros([BLOCK], dtype=tl.int64)
        for lo in range(pid.to(tl.int64) * BLOCK, n, PROGRAMS * BLOCK):
            idx = lo + offs
            m = idx < n
            w = tl.load(base + idx, mask=m, other=0).to(tl.int64) & 0xFFFFFFFF
            wp2 = _mod_p2(w)
            t2 = _mod_p2(wp2 * (_mod_p2(idx) + 1))
            a1 = _mod_p1(a1 + tl.where(m, _mod_p1(w), 0))  # each lane residue stays < P1
            a2 = _mod_p2(a2 + tl.where(m, t2, 0))
            a3 = _mod_p2(a3 + tl.where(m, wp2, 0))
        # residues < 2^31: BLOCK * PROGRAMS of them sum below 2^51 (exact); the caller reduces mod P
        tl.atomic_add(out + 3 * t, tl.sum(a1, axis=0))
        tl.atomic_add(out + 3 * t + 1, tl.sum(a2, axis=0))
        tl.atomic_add(out + 3 * t + 2, tl.sum(a3, axis=0))

    return _sums


def tensor_checksums(tensors):
    """``[tensor_checksum(t) for t in tensors]`` as one ``[T, 3]`` int64 tensor: the same (s1, s2, s3), exact
    modular integer sums, one read of the words per tensor and one launch per device for all CUDA tensors
    (CPU tensors and the < 4 tail bytes keep ``tensor_checksum``'s definition)."""
    import torch

    global _KERNEL
    if not tensors:
        return torch.zeros(0, 3, dtype=torch.int64)
    rows = [None] * len(tensors)
    by_dev = {}
    for i, t in enumerate(tensors):
        words, tail = _word_view(t)
        if words is None or not words.is_cuda or tail is not None:
            rows[i] = tensor_checksum(t)
        else:
            by_dev.setdefault(words.device, []).append((i, words))
    for dev, items in by_dev.items():
        if _KERNEL is None:
            _KERNEL = _build_kernel()
        ptrs = torch.tensor([w.data_ptr() for _, w in items], dtype=torch.int64, device=dev)
        nws = torch.tensor([w.numel() for _, w in items], dtype=torch.int64, device=dev)
        out = torch.zeros(len(items), 3, dtype=torch.int64, device=dev)
        with torch.cuda.device(dev):
            _KERNEL[(_PROGRAMS, len(items))](ptrs, nws, out, BLOCK=_BLOCK, PROGRAMS=_PROGRAMS)
        out = out % torch.tensor([P1, P2, P2], dtype=torch.int64, device=dev)
        for j, (i, _) in enumerate(items):
            rows[i] = out[j]
    return rows


def sha256_digest(named):
    """adapter_digest_gate.digest_state_dict on (name, tensor) pairs, local shards (same bytes definition)."""
    import torch

    h = hashlib.sha256()
    for n, v in sorted(named, key=lambda x: x[0]):
        t = _local(v).to("cpu").contiguous()
        h.update(n.encode() + b"\0" + str(t.dtype).encode() + b"\0" + json.dumps(list(t.shape)).encode() + b"\0")
        h.update(t.view(torch.uint8).numpy().tobytes() if t.numel() else b"")
    return h.hexdigest()


def checksum_digest(named):
    import torch

    items = sorted(named, key=lambda x: x[0])
    if not items:
        return "ck:" + hashlib.sha256(b"").hexdigest()
    sums = tensor_checksums([v for _, v in items])
    vals = torch.stack([x.to("cpu") for x in sums]).tolist()   # one host copy per device
    h = hashlib.sha256()
    for (n, v), (a, b, c) in zip(items, vals):
        t = _local(v)
        h.update(n.encode() + b"\0" + str(t.dtype).encode() + b"\0" + json.dumps(list(t.shape)).encode() + b"\0")
        h.update(f"{a}:{b}:{c}".encode())
    return "ck:" + h.hexdigest()


def digest(named, mode):
    return sha256_digest(named) if mode == "sha256" else checksum_digest(named)


def default_params(model):
    return [(n, p) for n, p in model.named_parameters()]


def fsdp2_local_shards(model):
    """params_fn for FSDP2 (TODO(bundle): torch 2.15 internals, verify on GPU): every FSDPParam's sharded parameter
    (a DTensor whose local tensor is the sharded storage, unchanged by unshard/reshard); parameters outside FSDP as
    they are."""
    def fn():
        out, seen, managed = [], set(), set()
        for mname, mod in model.named_modules():
            st = getattr(mod, "_get_fsdp_state", None)
            groups = list(getattr(st(), "_fsdp_param_groups", None) or []) if callable(st) else []
            for fp in [fp for pg in groups for fp in (getattr(pg, "fsdp_params", None) or [])]:
                sp = fp.sharded_param
                fqn = getattr(fp, "_param_fqn", None)
                if not fqn:
                    raise RuntimeError(f"FSDPParam under {mname!r} without _param_fqn (torch internals changed)")
                out.append((fqn, sp))
                seen.add(id(sp))
                managed.add(fqn)
        # RLK change (M2 GPU run 12-24 21:43Z): while FSDP2 has a parameter unsharded, the module attribute is the
        # unsharded plain Parameter (torch _fsdp_param.py:1011-1031 to_unsharded/_setattr_on_modules), so the
        # fallback below picked it up as an extra "non-FSDP" tensor in grad-mode forwards and the weight set
        # changed between hooks without any mutation. Managed names (root-prefixed _param_fqn) are excluded.
        if not managed:
            raise RuntimeError("fsdp2_local_shards: no FSDP-managed parameter found (torch internals changed?)")
        for n, p in model.named_parameters():
            if n in managed:
                continue
            if id(p) not in seen and not hasattr(p, "_local_tensor"):
                out.append((n, p))
        return out
    return fn


def optimizer_step_count(optimizer):
    """Cumulative optimizer steps from the optimizer state (Adam/AdamW keep state['step'] per parameter): the max over
    parameters. 0 before the first step. Restored with the optimizer state (a resume that drops it restarts at 0)."""
    m = 0
    for st in getattr(optimizer, "state", {}).values():
        s = st.get("step") if isinstance(st, dict) else None
        if s is None:
            continue
        m = max(m, int(s.item()) if hasattr(s, "item") else int(s))
    return m


def _first_grad_tensor(out):
    import torch

    if isinstance(out, torch.Tensor):
        return out if out.requires_grad else None
    if isinstance(out, dict):
        out = list(out.values())
    elif hasattr(out, "__dataclass_fields__"):
        out = [getattr(out, f) for f in out.__dataclass_fields__]
    if isinstance(out, (list, tuple)):
        for x in out:
            t = _first_grad_tensor(x)
            if t is not None:
                return t
    return None


# --------------------------------------------------------------------------------------- tracker
class WeightIdentityTracker:
    def __init__(self, model, optimizers=(), *, params_fn=None, lora_filter=None, base_mode="checksum",
                 lora_mode="sha256", rank=0, log_dir=None, every_microbatch=True):
        import torch

        self.model = model
        self.optimizers = list(optimizers) if isinstance(optimizers, (list, tuple)) else [optimizers]
        self.params_fn = params_fn or (lambda: default_params(model))
        self.lora_filter = lora_filter or (lambda name, p: bool(getattr(p, "requires_grad", False)))
        self.base_mode, self.lora_mode = base_mode, lora_mode
        self.rank, self.log_dir, self.every = rank, log_dir, every_microbatch
        self._hooks = []
        self._torch = torch
        self.step = None
        self.prev_post = None      # (all, lora) after the previous step's last optimizer step
        self.total_opt = 0
        self._reset()

    def _reset(self):
        self.ev = {e: [] for e in EVENTS + ("opt_post",)}
        self.lev = {e: [] for e in EVENTS + ("opt_post",)}
        self.n = {e: 0 for e in EVENTS + ("opt_post",)}

    def _snap(self, event):
        self.n[event] += 1
        if not self.every and event in ("fwd_nograd", "fwd", "bwd") and self.n[event] > 1:
            return
        named = list(self.params_fn())
        self.ev[event].append(digest(named, self.base_mode))
        self.lev[event].append(digest([(n, p) for n, p in named if self.lora_filter(n, p)], self.lora_mode))

    # hooks
    def _pre_fwd(self, module, args):
        self._snap("fwd" if self._torch.is_grad_enabled() else "fwd_nograd")

    def _post_fwd(self, module, args, out):
        if not self._torch.is_grad_enabled():
            return
        t = _first_grad_tensor(out)
        if t is not None:
            t.register_hook(self._on_bwd)

    def _on_bwd(self, grad):
        self._snap("bwd")
        return None

    def _pre_opt(self, opt, args, kwargs):
        self._snap("opt_pre")

    def _post_opt(self, opt, args, kwargs):
        self._snap("opt_post")
        self.total_opt += 1

    def attach(self):
        self._hooks.append(self.model.register_forward_pre_hook(self._pre_fwd))
        self._hooks.append(self.model.register_forward_hook(self._post_fwd))
        for o in self.optimizers:
            self._hooks.append(o.register_step_pre_hook(self._pre_opt))
            self._hooks.append(o.register_step_post_hook(self._post_opt))
        return self

    def detach(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []

    def begin_step(self, step):
        self._reset()
        self.step = int(step)

    def end_step(self):
        rec = {"step": self.step, "rank": self.rank, "mode": [self.base_mode, self.lora_mode],
               "n": dict(self.n), "digests": {e: v for e, v in self.ev.items()},
               "lora_digests": {e: v for e, v in self.lev.items()},
               "prev_post": list(self.prev_post) if self.prev_post else None,
               "optimizer_step": self.total_opt,
               "optimizer_state_step": max([optimizer_step_count(o) for o in self.optimizers], default=None)}
        rec["ok"], rec["reasons"] = judge(rec)
        if self.ev["opt_post"]:
            self.prev_post = (self.ev["opt_post"][-1], self.lev["opt_post"][-1])
        if self.log_dir:
            os.makedirs(self.log_dir, exist_ok=True)
            with open(os.path.join(self.log_dir, f"rank{self.rank}.jsonl"), "a") as f:
                f.write(json.dumps(rec) + "\n")
        return metrics(rec)


def judge(rec):
    """-> (ok, reasons) for one step record of one rank (the referee re-runs this on the logged records)."""
    reasons = []
    n = rec["n"]
    if n.get("fwd", 0) < 1:
        reasons.append("no forward with grad enabled in the step")
    if n.get("bwd", 0) < 1:
        reasons.append("no backward observed (no grad hook fired on the model output)")
    if n.get("opt_pre", 0) < 1:
        reasons.append("no optimizer.step() observed in the step (the step hooks did not fire: wrong optimizer object, "
                       "a graphed update, or a skipped step): the weights the optimizer read were not digested")
    for key, label in (("digests", "weights"), ("lora_digests", "adapter")):
        d = rec[key]
        vals = [(e, i, v) for e in EVENTS for i, v in enumerate(d.get(e) or [])]
        if any(v in EMPTY_DIGESTS for _, _, v in vals):
            reasons.append(f"{label}: the digested tensor set is EMPTY (params_fn / lora_filter returned no tensor): "
                           f"the identity check would be vacuous")
        distinct = sorted({v for _, _, v in vals})
        if len(distinct) > 1:
            first = vals[0]
            bad = next(x for x in vals if x[2] != first[2])
            reasons.append(f"{label} changed within the step: {first[0]}[{first[1]}] {first[2][:19]} != "
                           f"{bad[0]}[{bad[1]}] {bad[2][:19]} ({len(distinct)} distinct digests)")
        pp = rec.get("prev_post")
        if pp and vals:
            want = pp[0] if key == "digests" else pp[1]
            if vals[0][2] != want:
                reasons.append(f"{label} changed between steps: the previous step's post-optimizer digest {want[:19]} != "
                               f"this step's first forward {vals[0][2][:19]}")
    return (not reasons), reasons


def metrics(rec, prefix="rlk/wid/"):
    d, ld, n = rec["digests"], rec["lora_digests"], rec["n"]

    def first(lst):
        return lst[0] if lst else None

    def last(lst):
        return lst[-1] if lst else None

    alld = {v for e in EVENTS for v in d.get(e) or []}
    alll = {v for e in EVENTS for v in ld.get(e) or []}
    return {prefix + "ok": int(bool(rec["ok"])), prefix + "n_fwd": n.get("fwd", 0), prefix + "n_fwd_nograd": n.get("fwd_nograd", 0),
            prefix + "n_bwd": n.get("bwd", 0), prefix + "n_opt": n.get("opt_pre", 0),
            prefix + "fwd_digest": first(d.get("fwd")), prefix + "bwd_digest": last(d.get("bwd")),
            prefix + "opt_digest": last(d.get("opt_pre")), prefix + "post_digest": last(d.get("opt_post")),
            prefix + "n_distinct": len(alld),
            prefix + "lora_fwd_digest": first(ld.get("fwd")), prefix + "lora_bwd_digest": last(ld.get("bwd")),
            prefix + "lora_opt_digest": last(ld.get("opt_pre")), prefix + "lora_post_digest": last(ld.get("opt_post")),
            prefix + "lora_n_distinct": len(alll),
            # the optimizer's own count (restored with its state) when it keeps one, else this tracker's hook count
            prefix + "optimizer_step_hooks": rec["optimizer_step"],
            "rlk/optimizer_step": rec.get("optimizer_state_step") or rec["optimizer_step"],
            "rlk/optimizer_steps_in_step": n.get("opt_pre", 0)}


# --------------------------------------------------------------------------------------- records (referee side)
def read_records(path):
    """RUN/weight_identity (dir of rank<r>.jsonl) or one file -> {step: {rank: rec}}; a later line for the same
    (step, rank) replaces an earlier one (a restarted step logs again)."""
    files = sorted(glob.glob(os.path.join(path, "*.jsonl"))) if os.path.isdir(path) else ([path] if os.path.exists(path) else [])
    out = {}
    for fn in files:
        for line in open(fn, errors="replace"):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("step") is None:
                continue
            out.setdefault(int(r["step"]), {})[int(r.get("rank", 0))] = r
    return out


def check_step(recs_by_rank, world_size=None):
    """-> (ok True/False/None, detail) for one step from the per-rank records (None = no records)."""
    if not recs_by_rank:
        return None, "no weight-identity record for this step"
    if world_size and sorted(recs_by_rank) != list(range(world_size)):
        return None, f"records for ranks {sorted(recs_by_rank)}, expected 0..{world_size - 1}"
    bad = {}
    for r, rec in sorted(recs_by_rank.items()):
        ok, why = judge(rec)
        if rec.get("ok") is not None and bool(rec["ok"]) != ok:
            why = why + [f"the record's own ok={rec['ok']} disagrees with the recomputation"]
            ok = False
        if not ok:
            bad[r] = why
    nf = {r: rec["n"].get("fwd", 0) for r, rec in recs_by_rank.items()}
    return (not bad), ({"bad_ranks": bad} if bad else {"ranks": len(recs_by_rank), "n_fwd": nf})


def cmd_check(a):
    recs = read_records(a.path)
    steps = list(range(1, a.steps + 1)) if a.steps else sorted(recs)
    if not steps:
        print("WID INPUT-ERROR: no records")
        return 2
    rc = 0
    for k in steps:
        ok, det = check_step(recs.get(k, {}), a.world_size)
        print(f"step {k}: {'ok' if ok else ('MISSING' if ok is None else 'FAIL')} {json.dumps(det)[:300]}")
        if ok is None:
            rc = max(rc, 2) if rc != 1 else 1
        elif not ok:
            rc = 1
    print("WID " + {0: "PASS", 1: "FAIL", 2: "INPUT-ERROR"}[rc])
    return rc


# --------------------------------------------------------------------------------------- self-test (CPU)
def selftest():
    import tempfile

    import torch

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import adapter_digest_gate as adg

    bad = []

    def check(name, got, want):
        print(f"--- {name}: {got} (must be {want})")
        if got != want:
            bad.append(name)

    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            g = torch.Generator().manual_seed(0)
            self.base = torch.nn.Linear(16, 16, bias=False)
            self.head = torch.nn.Linear(16, 8)
            with torch.no_grad():
                self.base.weight.copy_(torch.randn(16, 16, generator=g) / 4)
                self.head.weight.copy_(torch.randn(8, 16, generator=g) / 4)
            for p in list(self.base.parameters()) + list(self.head.parameters()):
                p.requires_grad_(False)
            self.lora_A = torch.nn.Parameter(torch.randn(4, 16, generator=g) / 8)
            self.lora_B = torch.nn.Parameter(torch.randn(16, 4, generator=g) / 8)

        def forward(self, x):
            h = self.base(x) + (x @ self.lora_A.t()) @ self.lora_B.t()
            return self.head(torch.tanh(h))

    def run(steps=3, mb=1, mutate=None, base_mode="checksum", opt_steps=1, nograd=True, log_dir=None, params_fn=None,
            hooked_opt=True, state=None, first=1):
        """mutate(step, phase, model) with phase in after_fwd:<i> | after_bwd | after_opt. hooked_opt=False: the tracker is
        given another optimizer than the one that steps. state: (model, opt) to continue (a resumed process: new tracker)."""
        torch.manual_seed(0)
        m, opt = state if state else (Toy(), None)
        opt = opt or torch.optim.AdamW([m.lora_A, m.lora_B], lr=1e-2, weight_decay=0.01)
        hopt = opt if hooked_opt else torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=0.1)
        w = WeightIdentityTracker(m, [hopt], base_mode=base_mode, log_dir=log_dir, params_fn=params_fn).attach()
        x = torch.randn(4 * mb, 16, generator=torch.Generator().manual_seed(1))
        out = []
        raised = None
        for k in range(first, first + steps):
            w.begin_step(k)
            if nograd:
                with torch.no_grad():
                    m(x)
            for i in range(mb):
                y = m(x[4 * i:4 * i + 4])
                loss = y.logsumexp(-1).mean() * (0.5 + k)
                if mutate:
                    mutate(k, f"after_fwd:{i}", m)
                try:
                    loss.backward()
                except RuntimeError as e:   # autograd's version counter (an in-place op on a saved tensor)
                    raised = str(e)[:80]
                    return out, raised
            if mutate:
                mutate(k, "after_bwd", m)
            for _ in range(opt_steps):
                opt.step()
            opt.zero_grad()
            if mutate:
                mutate(k, "after_opt", m)
            out.append(w.end_step())
        w.detach()
        run.last = (m, opt)
        return out, raised

    def oks(res):
        return [x["rlk/wid/ok"] for x in res[0]]

    def ulp(m_attr):
        def f(k, ph, m):
            if k == 2 and ph == m_attr[0]:
                t = getattr(m, m_attr[1]) if not m_attr[1].startswith("base") else m.base.weight
                v = t.data.view(-1)[5:6]
                v.copy_(torch.nextafter(v, torch.full_like(v, 1e9)))   # one ulp, through .data: autograd cannot see it
        return f

    r = run()
    check("clean, 3 steps, nograd recompute + 1 microbatch: ok every step", oks(r), [1, 1, 1])
    check("clean: n_fwd / n_bwd / n_opt per step", [(x["rlk/wid/n_fwd"], x["rlk/wid/n_bwd"], x["rlk/wid/n_opt"]) for x in r[0]],
          [(1, 1, 1)] * 3)
    check("clean: cumulative optimizer step counter", [x["rlk/optimizer_step"] for x in r[0]], [1, 2, 3])
    check("clean, 4 microbatches (gradient accumulation)", oks(run(mb=4)), [1, 1, 1])
    check("clean, sha256 mode for the full weight set", oks(run(base_mode="sha256")), [1, 1, 1])
    r = run(mutate=ulp(("after_fwd:0", "base")))
    check("MUTATION: base weight +1 ulp (via .data) between forward and backward of step 2 -> FAIL at step 2", oks(r), [1, 0, 1])
    check("  ... and autograd's version counter did not see it", r[1], None)
    r = run(mutate=ulp(("after_fwd:0", "lora_B")))
    check("MUTATION: LoRA B +1 ulp between forward and backward of step 2 -> FAIL", oks(r), [1, 0, 1])
    r = run(mutate=ulp(("after_bwd", "base")))
    check("MUTATION: base weight +1 ulp between backward and optimizer.step -> FAIL", oks(r), [1, 0, 1])
    r = run(mb=4, mutate=ulp(("after_fwd:2", "base")))
    check("MUTATION: 4 microbatches, base +1 ulp between forward 3 and backward 3 -> FAIL", oks(r), [1, 0, 1])
    r = run(mutate=ulp(("after_opt", "base")))
    check("MUTATION: base +1 ulp after the optimizer step of step 2 (between steps) -> FAIL at step 3", oks(r), [1, 1, 0])

    def swap(k, ph, m):
        if k == 2 and ph == "after_fwd:0":
            v = m.base.weight.data.view(-1)
            a, b = v[3].clone(), v[200].clone()
            v[3], v[200] = b, a
    check("MUTATION: two base elements swapped between forward and backward (checksum mode) -> FAIL", oks(run(mutate=swap)), [1, 0, 1])

    def inplace_saved(k, ph, m):
        if k == 2 and ph == "after_fwd:0":
            with torch.no_grad():
                m.lora_B.add_(1e-3)   # bumps the version counter of a tensor saved for backward
    r = run(mutate=inplace_saved)
    check("in-place on a saved tensor without .data: autograd raises (the hook is for what it cannot see)", r[1] is not None, True)
    r = run(opt_steps=2)
    check("two optimizer.step() per step: n_opt recorded as 2 (one_update judges it)", [x["rlk/wid/n_opt"] for x in r[0]], [2, 2, 2])
    check("  ... and the identity FAILs too: the 2nd optimizer.step sees the weights after the 1st, not the forward's",
          oks(r), [0, 0, 0])
    # verify fixes ~18:40Z: vacuous passes
    r = run(params_fn=lambda: [], mutate=ulp(("after_fwd:0", "base")))
    check("VACUOUS: empty weight set (params_fn found nothing, e.g. no FSDP state) -> FAIL every step, not a pass",
          oks(r), [0, 0, 0])
    r = run(hooked_opt=False)
    check("VACUOUS: the optimizer that steps is not the hooked one (no opt_pre digest) -> FAIL every step",
          (oks(r), [x["rlk/wid/n_opt"] for x in r[0]]), ([0, 0, 0], [0, 0, 0]))
    run(steps=3)
    r = run(steps=2, state=run.last, first=4)   # a resumed process: optimizer state kept, the tracker is new
    check("resume: rlk/optimizer_step continues the optimizer's own count (4, 5), not the new tracker's hook count (1, 2)",
          ([x["rlk/optimizer_step"] for x in r[0]], [x["rlk/wid/optimizer_step_hooks"] for x in r[0]], oks(r)),
          ([4, 5], [1, 2], [1, 1]))
    # eager hashing: the forward digest is the pre-mutation value, the backward digest the post-mutation value
    tmp = tempfile.mkdtemp(prefix="wid-")
    run(steps=2, mutate=ulp(("after_fwd:0", "base")), log_dir=tmp)
    recs = read_records(tmp)
    clean = tempfile.mkdtemp(prefix="wid-clean-")
    run(steps=2, log_dir=clean)
    rc = read_records(clean)
    check("eager hashing: mutated run's step-2 forward digest == the clean run's (taken before the mutation)",
          recs[2][0]["digests"]["fwd"][0] == rc[2][0]["digests"]["fwd"][0], True)
    check("eager hashing: mutated run's step-2 backward digest != its forward digest",
          recs[2][0]["digests"]["bwd"][0] != recs[2][0]["digests"]["fwd"][0], True)
    # the sha256 definition equals adapter_digest_gate.digest_state_dict (adapter digests comparable with exports)
    m = Toy()
    named = [(n, p) for n, p in m.named_parameters() if p.requires_grad]
    check("sha256 digest == adapter_digest_gate.digest_state_dict", sha256_digest(named) == adg.digest_state_dict(dict(named)), True)
    # checksum sensitivity: 300 random single-bit flips in a 1M-element bf16 tensor, all detected
    g = torch.Generator().manual_seed(3)
    t = torch.randn(1 << 20, generator=g).to(torch.bfloat16)
    d0 = checksum_digest([("t", t)])
    miss = 0
    for _ in range(300):
        i = int(torch.randint(0, t.numel(), (1,), generator=g))
        bit = int(torch.randint(0, 16, (1,), generator=g))
        u = t.view(torch.int16)
        old = u[i].clone()
        u[i] = old ^ (1 << bit) if bit < 15 else old ^ -32768
        miss += checksum_digest([("t", t)]) == d0
        u[i] = old
    check("checksum: 300 random single-bit flips in a 1M bf16 tensor detected", miss, 0)
    fb = torch.arange(9, dtype=torch.bfloat16)
    check("checksum: a bf16 view at an odd element offset (flat-buffer slice) digests, == its copy's digest",
          checksum_digest([("v", fb[1:])]) == checksum_digest([("v", fb[1:].clone())]), True)
    check("checksum: odd byte count (tail bytes) and 0-dim tensors digest", len(checksum_digest([("a", torch.zeros(3, dtype=torch.uint8)), ("b", torch.tensor(1.5))])) > 3, True)
    # the checker CLI on the logged records
    ns = argparse.Namespace
    check("check: clean records -> 0", cmd_check(ns(path=clean, steps=2, world_size=None)), 0)
    check("check: mutated records -> 1", cmd_check(ns(path=tmp, steps=2, world_size=None)), 1)
    check("check: step 3 missing -> 2", cmd_check(ns(path=clean, steps=3, world_size=None)), 2)
    check("check: rank 1 missing with --world-size 2 -> 2", cmd_check(ns(path=clean, steps=2, world_size=2)), 2)
    forged = tempfile.mkdtemp(prefix="wid-forged-")
    lines = [json.loads(l) for l in open(os.path.join(tmp, "rank0.jsonl"))]
    for x in lines:
        x["ok"] = True
    open(os.path.join(forged, "rank0.jsonl"), "w").write("".join(json.dumps(x) + "\n" for x in lines))
    check("check: a record that says ok=true over differing digests -> 1 (recomputed, not trusted)",
          cmd_check(ns(path=forged, steps=2, world_size=None)), 1)
    print("SELFTEST " + ("PASS" if not bad else f"FAIL {bad}"))
    return 0 if not bad else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    c = sub.add_parser("check")
    c.add_argument("path")
    c.add_argument("--steps", type=int)
    c.add_argument("--world-size", type=int)
    a = ap.parse_args()
    return selftest() if a.cmd == "selftest" else cmd_check(a)


if __name__ == "__main__":
    sys.exit(main())
