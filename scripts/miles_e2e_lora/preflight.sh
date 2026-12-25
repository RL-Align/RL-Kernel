#!/usr/bin/env bash
# RELEASE v1 8x preflight (plan 0.1 item 23: 4 strict SGLang TP1 engines + TorchTitan FSDP2 DP4 trainer).
#   scripts/miles_e2e_lora/preflight.sh --out DIR [--variant 1.0|1.5|both] [--model DIR] [--data-set m10|m15|both]
#                                       [--steps N] [--layout 8x|2x] [--no-hash-shards] [--bitcheck always|sku|never]
#                                       [--gpu-run PATH] [--dry-run]
# Exit 0 only when every check passes (PREFLIGHT PASS); a failure prints the check id (P01-P16) and the reason.
# --dry-run: the checks that need the 8x hardware or a GPU are skipped, the rest run; exit 0, verdict WOULD REFUSE
# when something would fail. The checks are listed in preflight.py and in
# docs/integrations/orchestrators/miles/muse-glimmer.md ("Preflight").
# Environment: RLK_ROOT (default ~/rlk-muse), MILES_ENV (default $RLK_ROOT/miles-env), RLK_MILES_ROOT (pinned Miles
# checkout, default $RLK_ROOT/miles-v021), GATE7_STATE_DIR, RLK_BITCHECK_REF_DIR, RLK_BITCHECK_GPU (default 0).
set -euo pipefail
HERE=$(cd "$(dirname "$0")/../.." && pwd)
R=${RLK_ROOT:-$HOME/rlk-muse}
MILES_ENV=${MILES_ENV:-$R/miles-env}
if [ ! -f "$R/envs/miles-env/env.sh" ] || [ ! -x "$MILES_ENV/bin/python" ]; then
  echo "[preflight] P00 env          FAIL $R/envs/miles-env/env.sh or $MILES_ENV/bin/python missing (restore miles-env first)"
  echo "[preflight] PREFLIGHT REFUSE (failed: P00)"
  exit 1
fi
# env.sh reads $1 as the venv dir: pass it explicitly (the script's own args would leak in)
source "$R/envs/miles-env/env.sh" "$MILES_ENV"
exec "$PY" -s "$HERE/scripts/miles_e2e_lora/preflight.py" "$@"
