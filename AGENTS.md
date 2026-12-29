# AGENTS.md — ModelForge

Instructions for AI coding assistants working in this repository.

## Setup (First Time)
- macOS / Linux: `bash scripts/bootstrap.sh` (add `--extra mlx` or `--extra torch` for live weight/activation evaluation)
- Windows (PowerShell): `powershell -ExecutionPolicy Bypass -File scripts\bootstrap.ps1`
- Check-only verification: `bash scripts/bootstrap.sh --check-only`

## Key Entry Points
- CLI: `uv run mf --help`
- Detailed skill guide: [`.agents/skills/modelforge/SKILL.md`](.agents/skills/modelforge/SKILL.md)
- Companion GPU kernel tool: `https://github.com/Lena-Lyn/kernelforge`

## Verification Rules
1. Keep offline estimates (`verification_mode="offline_analytical"`, `estimated_kl_proxy`, `estimated_recall_proxy`) strictly separated from live measurements (`verification_mode="live_measured"`, `kl_delta`, `needle_recall`).
2. Run `uv run mf verify --dossier <dossier.json> --model <checkpoint_dir>` on every generated dossier (add `--endpoint <url> --endpoint-model <id> --require-live` when testing a running server).
3. Test quantized KV caches with needle recall beyond any sliding-window size, not only short-context KL.
4. Before committing, run `uv run ruff check src tests scripts` and `uv run pytest -q`. Never commit `reports/local/`, credentials, or personal paths.
5. Never pass output-truncation or thinking-budget parameters during live checks.
