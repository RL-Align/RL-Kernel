# Blog

Release notes and engineering writeups for RL-Kernel.

<div class="grid cards" markdown>

-   **[RL-Kernel x verl-omni: Zero Mismatch RL on MiniMax-H3](2026-12-23-rl-kernel-verl-omni-h3-zero-mismatch.md)**

    ---

    100 FlowGRPO steps on the MiniMax-H3 video and audio model, on H100 and
    B200, with bitwise-equal rollout and training velocities. With a narrated
    video.

-   **[RL-Kernel x verl x AMD: Zero Mismatch RL on DeepSeek-V4-Flash](2026-12-18-rl-kernel-verl-amd-dsv4-zero-mismatch.md)**

    ---

    Zero raw FP32 mismatches on the full 43-layer DeepSeek-V4-Flash across
    three two-node ROCm layouts with different rollout TP and actor EP.

-   **[RL-Kernel x verl: Zero Mismatch RL on DeepSeek-V4.1-Flash](2026-12-02-rl-kernel-verl-dsv41-zero-mismatch.md)**

    ---

    Zero-mismatch GRPO on the full 40-layer DeepSeek-V4.1-Flash on 8 x H200,
    and the few kernels V4.1 needed on top of the DeepSeek-V4 set.

-   **[RL-Kernel x verl: Zero Mismatch RL on DeepSeek-V4-Flash](2026-12-02-rl-kernel-verl-dsv4-zero-mismatch.md)**

    ---

    100 GRPO steps on the full 43-layer DeepSeek-V4-Flash with bitwise-equal
    rollout and training log-probs, against 616k mismatched tokens per step.

-   **[RL-Kernel Train–Rollout Consistency: A Practical Guide](2026-11-02-rl-kernel-practical-guide.md)**

    ---

    Why exact training/rollout agreement matters in RL post-training, with
    commands to configure Qwen3-8B on H100 or MI300X, check consistency, and
    compare native execution.

-   **[RL-Kernel v0.1.0: Achieving Bitwise Consistency Between Training and Rollout](2026-09-18-rl-kernel-amd-vime-qwen3-8b-train-rollout-bitwise-consistency.md)**

    ---

    How vime and RL-Kernel align numerical execution between training and
    rollout, with operator ablations and 200-step ROCm and CUDA results.

-   **[DSV4 Flash MoE Train-Inference Consistency Roadmap](2026-08-09-dsv4-flash-moe-consistency-roadmap.md)**

    ---

    A roadmap for DeepSeek-V4-Flash MoE consistency, covering expert routing,
    tensor layouts, and reduction order across training and inference.

-   **[Announcing RL-Kernel for vime: Faster and Leaner `linear_logp` for Full RL Rollouts](2026-07-08-announcing-rl-kernel-linear-logp-for-vime.md)**

    ---

    Introducing the fused tensor-parallel `linear_logp` integration for vime
    to reduce CUDA time and memory use in full RL rollout training.

</div>
