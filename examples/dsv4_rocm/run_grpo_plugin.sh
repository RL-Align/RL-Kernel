#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Inspect the pinned full-model profile; execution fails while its gates are blocked.
set -euo pipefail

: "${CHECKPOINT:?Set CHECKPOINT to the original full 43-layer checkpoint}"
: "${TRAIN_DATA:?Set TRAIN_DATA to native DAPO parquet}"
: "${VALIDATION_DATA:?Set VALIDATION_DATA to validation parquet}"

exec "${PYTHON:-python}" -m rl_engine.integrations.orchestrators.verl.plugin_launch \
  --profile "${PROFILE:-M2F-1}" \
  --checkpoint "$CHECKPOINT" --train "$TRAIN_DATA" --validation "$VALIDATION_DATA" "$@"
