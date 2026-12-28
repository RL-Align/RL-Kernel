"""Exercise the evidence gate using real CUDA projection and adapter updates."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path


def run(root):
    import torch
    import triton

    from rl_engine.backends.shared.triton.logprob.linear_logp import (
        triton_deterministic_linear_logp,
    )
    from rl_engine.reference.logprob.linear_logp import NativeLinearLogpOp
    from tools.validation.kimi_k31_multiupdate import check_run, compare_tokens

    if torch.version.hip or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one H100 to this probe")
    gpu = torch.cuda.get_device_name()
    if "H100" not in gpu:
        raise RuntimeError("Expose exactly one H100 to this probe")
    torch.manual_seed(924)
    tokens, hidden, vocab, rank = 16, 128, 4096, 8
    x = torch.randn(tokens, hidden, device="cuda")
    base = torch.randn(vocab, hidden, device="cuda") / hidden**0.5
    a = torch.randn(rank, hidden, device="cuda") / hidden**0.5
    adapter = torch.nn.Parameter(torch.zeros(vocab, rank, device="cuda"))
    targets = torch.randint(vocab, (tokens,), device="cuda")
    order = torch.arange(tokens - 1, -1, -1, device="cuda")
    optimizer = torch.optim.SGD([adapter], lr=0.5)
    rollout_adapter = adapter.detach().clone()

    def digest(tensor):
        return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()

    def rows(values, source, policy, backend):
        bits = values.detach().contiguous().view(torch.int32).tolist()
        return [
            dict(
                source=source,
                sample_id="projection",
                position=i,
                token_id=token,
                policy_digest=policy,
                backend_id=backend,
                fallback=False,
                independent_recompute=source == "trainer",
                logp_bits=f"{bit & 0xffffffff:08x}",
            )
            for i, (token, bit) in enumerate(zip(targets.tolist(), bits))
        ]

    backend = "triton_deterministic_linear_logp"
    rollouts, cross_backend = [], []
    for step in range(4):
        policy = digest(adapter)
        base_before = digest(base)
        train_weight = (base + adapter @ a).to(torch.bfloat16)
        train, _ = triton_deterministic_linear_logp(x.bfloat16(), train_weight, targets)
        train_rows = rows(train, "trainer", policy, backend)
        with torch.no_grad():
            rollout_weight = (base + rollout_adapter @ a).to(torch.bfloat16)
            chunks = list(order.split(5))
            rollout = torch.cat(
                [
                    triton_deterministic_linear_logp(
                        x[part].bfloat16(), rollout_weight, targets[part]
                    )[0]
                    for part in chunks
                ]
            )[torch.argsort(order)]
            native = NativeLinearLogpOp()(x.bfloat16(), train_weight, targets)
        captures = {
            "trainer": train_rows,
            "rollout": rows(rollout, "rollout", digest(rollout_adapter), backend),
            "native": rows(native, "rollout", policy, "NativeLinearLogpOp"),
        }
        cross_backend.append(compare_tokens(train_rows, captures["native"], policy))
        record = {"step": step, "policy_digest": policy}
        for source, capture in captures.items():
            name = f"step-{step}-{source}.jsonl"
            (root / name).write_text(
                "".join(json.dumps(row) + "\n" for row in capture),
                encoding="utf-8",
            )
            if source != "native":
                record[f"{source}_file"] = name
        if step < 3:
            optimizer.zero_grad(set_to_none=True)
            (-train.mean()).backward()
            grad = adapter.grad.norm().item()
            optimizer.step()
            rollout_adapter.copy_(adapter.detach())
            record["update"] = dict(
                grad_norm=grad,
                before_digest=policy,
                after_digest=digest(adapter),
                rollout_ack_digest=digest(rollout_adapter),
                base_before_digest=base_before,
                base_after_digest=digest(base),
            )
        rollouts.append(record)
    manifest = dict(schema="kimi-k31.multiupdate.v1", run_id="h100-projection", rollouts=rollouts)
    (root / "steps.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    report = {
        "scope": "projection-only CUDA SGD and local tensor copy; no model or RL loop",
        "gpu": gpu,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "triton": triton.__version__,
        "seed": 924,
        "dtype": "bfloat16",
        "base_revision": subprocess.run(
            ["git", "merge-base", "HEAD", "origin/test-kimi-k31"],
            text=True, capture_output=True, check=False,
        ).stdout.strip() or None,
        "shape": [tokens, hidden, vocab],
        "rank": rank,
        "train_rows": tokens,
        "rollout_rows_per_call": [len(part) for part in chunks],
        "strict": check_run(root, manifest, 3),
        "native_vs_strict": cross_backend,
    }
    return report


def plot(report, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(11, 4), layout="constrained")
    strict = report["strict"]["rollouts"]
    native = report["native_vs_strict"]
    for ax, key, title in zip(
        axes,
        ("mismatched_tokens", "mean_abs_diff", "max_abs_diff"),
        (
            "Bitwise mismatched tokens",
            "Mean absolute log-prob difference",
            "Max absolute log-prob difference",
        ),
    ):
        ax.plot(
            range(len(strict)),
            [row[key] for row in strict],
            "o-",
            color="#16847c",
            label="Strict vs strict",
        )
        ax.plot(
            range(len(native)),
            [row[key] for row in native],
            "s--",
            color="#526b80",
            label="Native vs strict",
        )
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xticks(range(len(strict)))
        ax.set_xlabel("Projection step")
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False)
    fig.suptitle(
        f'{report["gpu"]} | CUDA {report["cuda"]} | PyTorch {report["torch"]} | '
        f'Triton {report["triton"]}\nBF16 projection, shape {tuple(report["shape"])}, batch 1'
    )
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    result = args.out / "summary.json"
    if args.plot_only:
        report = json.loads(result.read_text(encoding="utf-8"))
    else:
        if result.exists():
            parser.error("Use a fresh output directory")
        args.out.mkdir(parents=True, exist_ok=True)
        report = run(args.out)
        with result.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2)
            stream.write("\n")
    plot(report, args.out / "h100.png")
    return 0 if report["strict"]["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
