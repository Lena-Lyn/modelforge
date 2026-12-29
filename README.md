# ModelForge

**English** | [简体中文](README.zh-CN.md)

[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)

ModelForge is a Python command-line tool for inspecting HuggingFace model checkpoints without loading weights into GPU memory, streaming safetensors shards on CPU for weight statistics, searching post-training configuration tradeoffs (quantization, KV cache, activation steering, layer/expert routing, and speculative draft width), and auditing results with an explicit boundary between offline estimates and live measurements.

Its companion repository is **[KernelForge](https://github.com/Lena-Lyn/kernelforge)** for GPU kernel measurement and optimization.

## What This Tool Does — And Does Not Do

**What it does:**
- Reads `config.json`, `model.safetensors.index.json`, and raw safetensors binary headers to calculate exact stored bytes, logical parameter counts (including packed `U8` quantized weights), active bytes/FLOPs per decode token, KV cache size across context lengths, prefill chunk scaling curves, and MoE speculative expert-fanout amplification.
- Streams safetensors shards on CPU to measure per-tensor RMS, kurtosis, outlier ratio (`max|W| / rms`), and analytical SQNR (dB) across `FP8_E4M3`, `MXFP4`, `NVFP4`, `INT4_G64`, `INT4_G32`, `INT3_G32`, and `INT2_G32`.
- Provides five configuration search modules: `quant` (mixed-precision knapsack + Hadamard flags), `kv` (per-layer KV bits/window/sparse Top-K), `signal` (contrastive SVD/PCA + modified Gram-Schmidt steering vectors), `route` (low-cosine-velocity layers + adaptive MoE `top-k`), and `spec` (draft width vs MoE expert-fanout bandwidth cost).
- Enforces separate labels for offline estimates (`verification_mode="offline_analytical"`, keys `estimated_kl_proxy` and `estimated_recall_proxy`) and live measurements (`verification_mode="live_measured"`, keys `kl_delta` and `needle_recall`).
- Includes `mf verify` to cross-check dossier totals against disk safetensors headers, catch mislabeled offline proxy metrics, and optionally run live endpoint checks (math, determinism across two `temperature=0.0` runs, JSON schema, repetition loops, refusals, randomized-nonce needle recall, and top-5 logprob entropy).
- Exports structured recipe files (`lumenfold`, `oMLX`, `splash`, `mlx-serve`, `Basalt`), `kernelforge.campaign.v1` YAML handoffs, and dynamic HTML5/PDF reports (`mf report`).

**What it does not do:**
- Offline analytical scores (`estimated_kl_proxy`, `estimated_recall_proxy`) do **not** prove a model stays lossless after quantization, KV compression, pruning, or steering. Live evaluation against the modified model is required.
- It does not train model weights from scratch or run fine-tuning.
- Optional activation probing (`mlx`, `torch`) requires installing the corresponding runtime extra (`--extra mlx` or `--extra torch`).

## Workflow

![ModelForge workflow](docs/assets/architecture.png)

## Quick Start (One Command)

Requirements: **Python 3.11+**. Google Chrome or Chromium is optional (needed only for `mf report` PDF output).

### macOS / Linux

```bash
git clone https://github.com/Lena-Lyn/modelforge.git
cd modelforge
bash scripts/bootstrap.sh
```

### Windows (PowerShell)

```powershell
git clone https://github.com/Lena-Lyn/modelforge.git
cd modelforge
powershell -ExecutionPolicy Bypass -File scripts\bootstrap.ps1
```

Optional extras: `bash scripts/bootstrap.sh --extra mlx` or `bash scripts/bootstrap.sh --extra torch`.

### Prompt You Can Paste Into an AI Coding Assistant

```text
Clone https://github.com/Lena-Lyn/modelforge.git, run `bash scripts/bootstrap.sh` (or `scripts/bootstrap.ps1` on Windows), run `uv run mf run-all --model <path-to-my-hf-model> --hardware rtx5090_sm120,m3_ultra_80c --out-dir ./runs/my-model --lang en`, then run `uv run mf verify --dossier ./runs/my-model/dossier.json --model <path-to-my-hf-model>` and summarize which sections are offline estimates vs live measurements.
```

## Common Commands

```bash
# 1. Inspect checkpoint headers and compute memory/roofline numbers (no GPU needed)
uv run mf inspect --model /path/to/checkpoint --hardware rtx5090_sm120,m3_ultra_80c --out anatomy.json

# You can also pass a KernelForge measured.md or calibration_report.json directly:
uv run mf inspect --model /path/to/checkpoint --hardware /path/to/measured.md --out anatomy.json

# 2. Run inspection, weight streaming, search modules, recipe exports, and PDF report
uv run mf run-all \
  --model /path/to/checkpoint \
  --hardware rtx5090_sm120,m3_ultra_80c \
  --out-dir ./runs/my-model \
  --lang en \
  --sections auto

# 3. Verify dossier totals, proxy labeling, and (optionally) a live OpenAI-compatible server
uv run mf verify \
  --dossier ./runs/my-model/dossier.json \
  --model /path/to/checkpoint \
  --endpoint http://127.0.0.1:8080 \
  --endpoint-model your-model-id \
  --require-live \
  --out ./runs/my-model/audit_certificate.json

# 4. Generate KernelForge YAML handoff files
uv run mf bridge --model /path/to/checkpoint --hardware m3_ultra_80c --with-weights --out-dir ./runs/kf_handoffs
```

Built-in hardware profiles (`src/modelforge/config.py`): `rtx5090_sm120`, `rtx4090`, `a100_80g`, `b200_sxm`, `h100_sxm`, `m3_ultra_80c`, `m4_max_40c`, `mi300x` (plus custom YAML, KernelForge `measured.md`, or `calibration_report.json`).

## Analytical Roofline & Verification Boundary

![Analytical roofline and MoE fanout](docs/assets/roofline_and_fanout.png)

![Offline proxy vs live verification](docs/assets/verification_workflow.png)

## Repository Layout

```text
src/modelforge/
├── schema.py              # Pydantic v2 data schemas (including verification_mode)
├── config.py              # Hardware presets, YAML loader, and KernelForge measured.md/JSON loader
├── anatomy/
│   ├── inspector.py       # Header-only architecture, KV, roofline, and fanout calculation
│   └── probes.py          # Streaming safetensors stats + optional mlx/torch/http probes
├── forges/
│   ├── quant_forge.py     # Mixed-precision knapsack + Hadamard rotation flags
│   ├── kv_forge.py        # Per-layer KV precision, window, and sparse Top-K search
│   ├── signal_forge.py    # Contrastive SVD/PCA + Gram-Schmidt steering vectors
│   ├── route_forge.py     # Low-velocity layers & adaptive MoE top-k thresholds
│   └── spec_forge.py      # Speculative draft width vs MoE expert-fanout cost
├── judges/
│   ├── eval_suite.py      # KL, perplexity, repetition loop, needle, refusal, JSON schema, SSE client
│   ├── gate.py            # ZeroRegressionGate (separates offline proxies vs live checks)
│   ├── ledger.py          # Append-only JSONL ledger & Pareto dominance helpers
│   └── verify.py          # Standalone mechanical auditor (`mf verify`)
├── exporters/
│   └── engines.py         # Config exporters for lumenfold, oMLX, splash, mlx-serve, Basalt
├── bridge/
│   └── kf_bridge.py       # KernelForge campaign YAML generator
├── reporting/
│   ├── charts.py          # Pure-Python SVG chart functions
│   └── manual_pdf.py      # Dynamic modular HTML5/CSS -> Chrome PDF report generator
└── cli.py                 # `mf` command-line entry point
```

## Documentation

- [`docs/deployment.md`](docs/deployment.md) — installation, optional extras, and Chrome setup
- [`docs/architecture.md`](docs/architecture.md) — module responsibilities and data flow
- [`docs/verification.md`](docs/verification.md) — using `mf verify` and failure rules

## Development and Verification

```bash
uv run ruff check src tests scripts
uv run pytest -v
bash scripts/bootstrap.sh --check-only
```

Regenerate README figures from repository formulas:

```bash
uv run python scripts/generate_readme_assets.py
```

## License

Licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) and [CONTRIBUTING.md](CONTRIBUTING.md).
