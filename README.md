# ModelForge

**Autonomous post-training model anatomy, zero-OOM streaming forensics, five-pillar training-free optimization, and publication-grade technical manual PDF factory.**

Sibling repository to **[KernelForge](https://github.com/Lena-Lyn/kernelforge)** (silicon & GPU kernel optimization factory). Together, `ModelForge` eliminates architectural bloat, quantization damage, KV memory waste, and misaligned internal signals *above* the kernel boundary, while `KernelForge` drives the remaining necessary math to the physical hardware roofline *below* it.

---

## Why ModelForge?

Modern local-inference optimization is usually fragmented hand-crafted folklore: one script for imatrix calibration, another for abliteration, hand-tuned speculative draft widths, and spreadsheets of KV cache math. ModelForge unifies those workflows into a single probe-driven, gate-enforced engineering loop:

1. **Zero-OOM Architecture X-Ray (`mf inspect`)** — Parses HuggingFace `config.json`, `model.safetensors.index.json`, and raw safetensors binary headers without loading weights into RAM. Supports Dense, MoE (with shared experts), Hybrid GDN/Linear-Attention, MLA/Sparse-Attention, Engram/N-gram lookup tables, VLMs, and MTP/DFlash draft heads. Computes exact parameter/byte budgets, active FLOPs/token, KV cache scaling up to `1M` context, wired-memory overflow detection, prefill chunk-scaling curves (`256..4096`), speculative MoE expert-fanout amplification $E_{\text{eff}}(M) = E(1 - (1 - k/E)^M)$, and hardware-coupled **Brilliance / Bloat / Bottleneck** verdicts.
2. **Streaming Weight & Activation Forensics (`mf probe`)** — Streams safetensors shards one at a time via offset seeks and `safe_open` (handling 700B+ checkpoints on CPU without OOM) to measure per-tensor RMS, kurtosis, outlier ratio (`max|W| / rms`), and analytical SQNR simulations across `FP8_E4M3`, `MXFP4`, `NVFP4`, `INT4_G64`, `INT4_G32`, `INT3_G32`, and `INT2_G32`. Pluggable live probe backends (`mlx`, `torch`, `http`) capture layer cosine velocity, activation outliers, per-head attention entropy / retrieval-head scores, and MoE router entropy/Gini profiles.
3. **Five Autonomous Post-Training Optimization Pillars**:
   - **`QuantForge`** — Sensitivity-weighted multiple-choice knapsack (exact bucketed DP for `<=64` items, upper-hull marginal-gain greedy for larger models) assigning per-tensor precision, automatic Hadamard rotation flags on high-outlier tensors, and Engram table compression under strict byte/bpw & wired-memory ceilings. Optional strong-model proposal hook via `agy` (high-reasoning models only).
   - **`KVForge`** — Uses attention entropy, sink-mass, and retrieval-head scores to synthesize heterogeneous per-layer KV precisions, sliding-window lengths, and sparse Top-K budgets under exact memory ceilings.
   - **`SignalForge`** — Contrastive residual-stream SVD/PCA + two-pass modified Gram-Schmidt orthogonal direction extraction and closed-loop search over layer intervals and strengths (directional steering, refusal elimination, repetition suppression), exported as `.npz` + JSON metadata.
   - **`RouteForge`** — Identifies redundant high-cosine layers and computes token-adaptive dynamic `top-k` thresholds and early-exit Pareto frontiers.
   - **`SpecForge`** — Co-optimizes speculative draft tree width `M`, vocab shortlist coverage, tap layers, and adaptive `tpr_ema` promotion thresholds against the real MoE expert-fanout penalty.
4. **Anti-Self-Deception Multi-Axis Judge & Pareto Ledger** — Every candidate trial is gated by `ZeroRegressionGate` (KL divergence, randomized-nonce needle-in-a-haystack recall, deterministic `T=0.0` math/code/JSON tool validity, n-gram repetition-loop detection, refusal-rate audit, and hard memory ceilings) and appended to an immutable `ParetoLedger` JSONL keeping **both accepted wins and honest rejections**.
5. **Co-Design Bridge to KernelForge (`mf bridge`) & 5 Engine Exporters** — Emits parseable `kernelforge.campaign.v1` YAML specs whenever an architectural or layout bottleneck warrants a custom CUDA/Metal/ROCm kernel, and exports verified recipes for `lumenfold`, `oMLX`, `splash`, `mlx-serve`, and `Basalt`.
6. **Manual-Grade 6-Chapter Technical Report PDF (`mf report`)** — Pure-Python crisp vector SVG scientific charts + HTML5/CSS `@page` Paged Media rendered via headless Chrome into bilingual (`en` / `zh`) reference-manual PDFs complete with DNA cover card, executive verdict cards, Roofline & chunk-scaling plots, expert-fanout curves, SQNR/outlier heatmaps, bloat/entropy panels, Pareto frontiers, engine recipes, and honest accepted/rejected ledgers.

---

## Core Design Invariants

- **Full reasoning & zero truncation**: Evaluation and HTTP probing utilities enforce a strict payload allowlist and never inject output-length or reasoning-effort truncation caps.
- **No fabricated metrics**: Static-only probes explicitly mark synthesized priors rather than disguising them as measured activations; missing backend packages fail cleanly with actionable errors.
- **Twin-repo cleanliness**: Zero hardcoded personal paths, IPs, hostnames, or private checkpoints; enforced continuously by `tests/test_oss_hygiene.py`.

---

## Quick Start

```bash
uv sync --dev

# 1. Zero-GPU architecture X-ray + streaming safetensors forensics + PDF manual
uv run mf run-all \
  --model /path/to/huggingface-checkpoint \
  --hardware rtx5090_sm120,m3_ultra_80c \
  --out-dir ./runs/my-model \
  --lang en

# 2. Emit standalone KernelForge co-design YAML handoffs
uv run mf bridge --anatomy ./runs/my-model/dossier.json --out ./runs/kf_handoffs.yaml

# 3. Inspect CLI subcommands
uv run mf --help
```

Subcommands: `inspect`, `probe`, `quant`, `kv`, `signal`, `route`, `spec`, `bridge`, `report`, `run-all`.

Preset hardware profiles (`src/modelforge/config.py`): `rtx5090_sm120`, `m3_ultra_80c`, `h100_sxm`, `mi300x` (plus custom YAML profiles).

---

## Architecture Overview

```text
src/modelforge/
├── schema.py              # Pydantic v2 contract shared across all modules
├── config.py              # Preset & YAML hardware ceilings (CUDA / Metal 4 / ROCm)
├── anatomy/
│   ├── inspector.py       # Zero-GPU HF/safetensors-header X-ray & verdicts
│   └── probes.py          # Streaming safetensors forensics + MLX/Torch/HTTP probes
├── judges/
│   ├── eval_suite.py      # KL, perplexity, repetition, nonce-needle, JSON/tool, HTTP client
│   ├── gate.py            # ZeroRegressionGate
│   └── ledger.py          # Append-only ParetoLedger & non-dominated envelope
├── forges/
│   ├── quant_forge.py     # Mixed-precision MCKP + Hadamard + Engram compression
│   ├── kv_forge.py        # Heterogeneous retrieval-head KV synthesis
│   ├── signal_forge.py    # Contrastive SVD/PCA + Gram-Schmidt directional steering
│   ├── route_forge.py     # Cosine-velocity bloat & dynamic top-k routing
│   └── spec_forge.py      # Expert-fanout-aware speculative co-optimizer
├── exporters/
│   └── engines.py         # lumenfold, oMLX, splash, mlx-serve, Basalt recipes
├── bridge/
│   └── kf_bridge.py       # KernelForge campaign YAML handoff generator
├── reporting/
│   ├── charts.py          # Pure-Python XML-safe vector SVG scientific plots
│   └── manual_pdf.py      # 6-chapter HTML5/@page -> headless Chrome PDF engine
└── cli.py                 # `mf` entry point
```

---

## Development & Verification

```bash
uv run ruff check src tests
uv run pytest -v
```

Licensed under the [Apache License 2.0](LICENSE).
