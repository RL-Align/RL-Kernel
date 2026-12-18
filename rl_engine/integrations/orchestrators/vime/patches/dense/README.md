# CUDA companion source

Apply vime.patch to a separate clean VIME checkout at the base in sources.json, using git apply --check then git apply --index. The patch contains the H100 sampling, reference KL, weight export and train-offload changes used in the two-step validation. The tested commit and tested tree identify the earlier H100 run. The current tree also carries
the provider selection and worker identity changes for the TP4/CP2 runner. The launcher consumes
`RL_KERNEL_LINEAR_LOGP_PROVIDER` and forwards its value with the strict mode to Vime's worker CLI.
The dispatcher reports the loaded provider path, mode, backend, and contract after scoring. CUDA uses vLLM 0.16.0. ROCm has separate companion sources in the ROCm example.

Do not mix these framework revisions or apply the CUDA patch on top of the ROCm companion. Configure paths once in .rlk-profile.json. See docs/usage/h100-configurable.md for validation scope.
