#!/usr/bin/env bash
set -Eeuo pipefail

KB3_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# TPE from the HPO-owned pretrained recipe; no automatic test evaluation.
exec bash "$KB3_DIR/run_quality_kb3.sh" --stage all "$@"
