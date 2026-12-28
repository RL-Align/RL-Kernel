#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

exec bash "$(dirname "$0")/common.sh" rlkernel "$@"
