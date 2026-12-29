# Architecture

ModelForge separates **static inspection**, **weight/activation probing**, **offline/live optimization**, **independent verification**, and **reporting**:

1. **`anatomy/inspector.py`**: Reads `config.json`, `model.safetensors.index.json`, and raw safetensors binary headers without loading weight matrices into memory. Produces exact byte counts, logical parameter counts (handling packed `U8` quantized tensors), active FLOPs/token, KV cache size by context length, prefill chunk scaling curves, and MoE expert-fanout curves.
2. **`anatomy/probes.py`**: Streams safetensors shards one at a time on CPU to compute RMS, kurtosis, outlier ratio (`max|W| / rms`), and analytical quantization SQNR (dB). Optional live probes (`mlx`, `torch`, `http`) collect hidden-state cosine velocity, attention head entropy, and routing statistics when those runtimes are installed.
3. **`forges/`**: Five independent search modules:
   - `quant_forge.py`: Mixed-precision multiple-choice knapsack (exact DP for up to 64 items; convex-hull marginal-gain greedy above 64 items) plus Hadamard rotation flags for heavy-tail tensors.
   - `kv_forge.py`: Per-layer KV precision, sliding-window, and sparse Top-K allocation driven by retrieval-head and sink-mass profiles.
   - `signal_forge.py`: Contrastive SVD/PCA with two-pass modified Gram-Schmidt orthogonalization for directional steering.
   - `route_forge.py`: Redundant-layer identification (low cosine velocity) and entropy/Gini-based adaptive MoE `top-k` thresholds.
   - `spec_forge.py`: Speculative draft-width selection accounting for MoE expert-fanout bandwidth cost and acceptance-rate break-even points.
4. **`judges/gate.py` & `judges/verify.py`**: Enforces a hard distinction between `offline_analytical` estimates (`estimated_kl_proxy`, `estimated_recall_proxy`) and `live_measured` evaluations (`kl_delta`, `needle_recall`).
5. **`exporters/engines.py` & `bridge/kf_bridge.py`**: Emits structured recipe files (`lumenfold`, `oMLX`, `splash`, `mlx-serve`, `Basalt`) and `kernelforge.campaign.v1` YAML handoffs.
6. **`reporting/charts.py` & `reporting/manual_pdf.py`**: Renders pure-Python SVG charts and a dynamic modular HTML5/PDF report (`--sections auto|all|<list>`) that omits empty sections automatically and always ends with a 5-point verification audit table.
