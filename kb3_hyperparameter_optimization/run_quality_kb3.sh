#!/usr/bin/env bash
set -Eeuo pipefail
KB3_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd -- "$KB3_DIR/.." && pwd)"
if [[ -x "$REPO_DIR/.venv-ubuntu/bin/python" ]]; then
  PYTHON="$REPO_DIR/.venv-ubuntu/bin/python"
elif [[ -x "$REPO_DIR/.venv/bin/python" ]]; then
  PYTHON="$REPO_DIR/.venv/bin/python"
elif [[ -x "$REPO_DIR/.venv/Scripts/python.exe" ]]; then
  PYTHON="$REPO_DIR/.venv/Scripts/python.exe"
else
  echo "TPE-HPO requires repository .venv-ubuntu or .venv Python." >&2
  exit 1
fi
export PYTHONIOENCODING=utf-8
export NO_ALBUMENTATIONS_UPDATE=1
cd "$REPO_DIR"
exec "$PYTHON" -u -m kb3_hyperparameter_optimization.quality.tpe_pipeline "$@"
