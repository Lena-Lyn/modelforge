#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# One-command environment setup and verification for ModelForge (macOS / Linux).
set -euo pipefail

CHECK_ONLY=0
EXTRAS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --check-only)
      CHECK_ONLY=1
      shift
      ;;
    --extra)
      EXTRAS+=("--extra" "$2")
      shift 2
      ;;
    -h|--help)
      echo "Usage: bash scripts/bootstrap.sh [--check-only] [--extra mlx] [--extra torch]"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if ! command -v uv >/dev/null 2>&1; then
  if [[ "$CHECK_ONLY" -eq 1 ]]; then
    echo "ERROR: uv is not installed. Run: curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
    exit 1
  fi
  echo "[bootstrap] Installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

if [[ "$CHECK_ONLY" -eq 0 ]]; then
  echo "[bootstrap] Syncing locked Python dependencies..."
  if [[ -f "uv.lock" ]]; then
    uv sync --all-groups --frozen "${EXTRAS[@]}"
  else
    uv sync --all-groups "${EXTRAS[@]}"
  fi
fi

echo "[bootstrap] Checking optional runtime tools..."
if command -v google-chrome >/dev/null 2>&1 || command -v chromium >/dev/null 2>&1 || [[ -x "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" ]]; then
  echo "  [OK] Chrome/Chromium found (for PDF report export)."
else
  echo "  [INFO] Chrome/Chromium not found (optional; needed only for mf report PDF export)."
fi

echo "[bootstrap] Running CLI smoke test and unit test suite..."
uv run mf --help >/dev/null
uv run pytest -q
echo "[bootstrap] Ready. Next: uv run mf inspect --model /path/to/model --hardware rtx5090_sm120"
