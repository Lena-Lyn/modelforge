# Deployment Guide

ModelForge runs on Python 3.11 or newer on macOS, Linux, and Windows.

## Option 1: One-Command Install

macOS / Linux:

```bash
git clone https://github.com/Lena-Lyn/modelforge.git
cd modelforge
bash scripts/bootstrap.sh
```

Windows (PowerShell):

```powershell
git clone https://github.com/Lena-Lyn/modelforge.git
cd modelforge
powershell -ExecutionPolicy Bypass -File scripts\bootstrap.ps1
```

Optional runtime extras:

- Apple Silicon activation probing: `bash scripts/bootstrap.sh --extra mlx`
- PyTorch activation probing: `bash scripts/bootstrap.sh --extra torch`

## Option 2: Manual Install with `uv`

```bash
uv sync --all-groups --frozen
uv run mf --help
```

## Optional System Dependency: PDF Rendering

`mf report` renders HTML5/SVG to PDF using Google Chrome or Chromium. If Chrome/Chromium is not installed, `mf report` writes the self-contained HTML file and reports the missing binary.

- macOS: install Google Chrome or `brew install --cask chromium`
- Ubuntu/Debian: `sudo apt-get install -y chromium`
- Windows: install Google Chrome or Microsoft Edge/Chromium

## Using Calibrated Hardware Files from KernelForge

Pass a KernelForge `measured.md` or `calibration_report.json` file directly via `--hardware`:

```bash
uv run mf inspect --model /path/to/checkpoint --hardware /path/to/measured.md --out anatomy.json
```

Built-in datasheet/calibrated presets are also available: `rtx5090_sm120`, `rtx4090`, `a100_80g`, `b200_sxm`, `h100_sxm`, `m3_ultra_80c`, `m4_max_40c`, `mi300x`.
