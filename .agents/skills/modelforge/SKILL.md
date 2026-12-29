---
name: modelforge
description: Model checkpoint inspection, streaming safetensors forensics, quantization/KV/steering/routing/speculation analysis, live Apple Silicon MLX and OpenAI-compatible HTTP evaluation, mechanical `mf verify` auditing, and PDF reporting. Use when inspecting a checkpoint, running KV/quant experiments with KL/PPL/needle gates, or extracting masked steering vectors.
---

# ModelForge

## Quick Setup

- macOS / Linux: `bash scripts/bootstrap.sh` (add `--extra mlx` for Apple Silicon live evaluation, or `--extra torch` for PyTorch probes)
- Windows: `powershell -ExecutionPolicy Bypass -File scripts\bootstrap.ps1`

## Workflow

1. Header-only inspection (no GPU memory): `uv run mf inspect --model /path/to/checkpoint --hardware rtx5090_sm120,m3_ultra_80c --out anatomy.json`
2. Full offline dossier + engine recipes + PDF report: `uv run mf run-all --model /path/to/checkpoint --hardware <profile_or_measured.md> --out-dir ./reports/local/run --sections auto`
3. Live Apple Silicon MLX evaluation (merges `live_measured` trials into `dossier.json`):
   - KV cache (hybrid global `KVCache` + BF16 `RotatingKVCache`): `uv run mf kv --model /path/to/mlx-model --live-mlx --needle-ctx 2048 --merge-dossier ./reports/local/run/dossier.json --out kv_live.json`
   - Quantization (auto-selects `uniform_3bit,mixed_3_4` for 4-bit checkpoints or `uniform_4bit,mixed_4_6_8` for dense): `uv run mf quant --model /path/to/mlx-model --live-mlx --merge-dossier ./reports/local/run/dossier.json --out quant_live.json`
   - Masked hidden states + orthogonal Gram-Schmidt steering `.npz`: `uv run mf signal --model /path/to/mlx-model --live-mlx --pos-prompts pos.txt --neg-prompts neg.txt --export-npz steering.npz --merge-dossier ./reports/local/run/dossier.json --out signal_live.json`
4. Mechanical audit: `uv run mf verify --dossier ./reports/local/run/dossier.json --model /path/to/checkpoint` (add `--endpoint <url> --endpoint-model <id> --require-live` for live serving verification)
5. Export KernelForge handoffs: `uv run mf bridge --model /path/to/checkpoint --hardware m3_ultra_80c --with-weights --out-dir ./reports/local/kf_handoffs`

## Rules

- Offline analytical proxies never prove lossless accuracy; always label them `offline_analytical`.
- Always check quantized KV recall beyond any sliding-window boundary.
- Never silently up-quantize low-bit weights to fake higher precision.
- Never send output-truncation or thinking-budget parameters during live evaluations.
- Before committing changes, run `uv run ruff check src tests scripts` and `uv run pytest -q`.
