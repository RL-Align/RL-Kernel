# SPDX-License-Identifier: Apache-2.0
# Source like a VIME scripts/models/*.sh file, then pass "${MODEL_ARGS[@]}".
muse=rl_engine.integrations.orchestrators.vime.providers.muse_glimmer
MODEL_ARGS=(
    --custom-model-provider-path "$muse.model_provider"
    --linear-logp-provider "$muse.linear_logp_provider"
    --linear-logp-provider-mode strict
    --megatron-to-hf-mode bridge
    --num-layers 52 --hidden-size 6656 --ffn-hidden-size 19968
    --num-attention-heads 32 --group-query-attention --num-query-groups 2 --kv-channels 128
    --normalization RMSNorm --norm-epsilon 1e-5 --qk-layernorm
    --use-rotary-position-embeddings --rotary-base 500000 --rotary-percent 1.0
    --untie-embeddings-and-output-weights --disable-bias-linear --swiglu
    --vocab-size 202048 --padded-vocab-size 202752 --bf16
    --attention-dropout 0 --hidden-dropout 0 --rollout-temperature 1 --entropy-coef 0
)
unset muse
