# ModelForge

[English](README.md) | **简体中文**

[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)

ModelForge 是一个 Python 命令行工具，用于在不加载权重到显存的前提下解析 HuggingFace 模型结构、在 CPU 上逐分片流式统计 safetensors 权重分布、搜索后训练配置权衡（量化位宽、KV 缓存、激活方向投影、层与专家路由、投机解码树宽），并严格区分**离线解析估算**与**实机运行测量**。

配套 GPU 核函数实测与优化仓库为 **[KernelForge](https://github.com/Lena-Lyn/kernelforge)**。

## 这个工具能做什么、不能做什么

**能做的事：**
- 仅读取 `config.json`、`model.safetensors.index.json` 与 safetensors 二进制文件头，计算精确存储字节、逻辑参数量（支持打包 `U8` 量化权重）、单 token 激活字节与 FLOPs、不同上下文长度的 KV 缓存占用、Prefill Chunk 缩放曲线及 MoE 投机验证专家扇出倍率。
- 在 CPU 上流式读取 safetensors 分片，计算每个张量的 RMS、峰度、离群比（`max|W| / rms`）以及 `FP8_E4M3`、`MXFP4`、`NVFP4`、`INT4_G64`、`INT4_G32`、`INT3_G32`、`INT2_G32` 的解析 SQNR（dB）。
- 提供 5 个配置搜索模块：`quant`（混合精度背包 + Hadamard 旋转标记）、`kv`（逐层 KV 位宽/滑窗/稀疏 Top-K）、`signal`（对比残差流 SVD/PCA + 修正 Gram-Schmidt 方向向量）、`route`（低余弦速度冗余层 + 动态 MoE `top-k`）与 `spec`（草稿树宽与 MoE 专家扇出带宽权衡）。
- 内置真实实机评估后端（Apple Silicon `--live-mlx`：`mx.eval` 同步、全词表精确 KL/PPL、混合 `KVCache` + BF16 `RotatingKVCache` 异构量化、混合精度权重导出以及带因果+滑窗掩码的隐藏态方向提取；`--live-http`：通过对齐 `top_logprobs` 对 OpenAI 兼容服务做实测 A/B）。
- 强制隔离离线估算与实测结果：离线试次标记 `verification_mode="offline_analytical"` 并使用 `estimated_kl_proxy` / `estimated_recall_proxy` 字段；唯有经真实评估器或服务接口运行后，才可标记 `live_measured` 并输出 `kl_delta` / `needle_recall`。
- 提供 `mf verify` 机械审计命令：核对磁盘 safetensors 头部与报告是否完全一致、拦截将离线估算冒充为实测指标的条目，并可连接 OpenAI 兼容服务执行无截断实时测试（数学、两次 `temperature=0.0` 输出一致性、JSON Schema、重复循环检测、拒答检测、随机 nonce 长文捞针及 top-5 logprob 熵）。
- 导出 `lumenfold`、`oMLX`、`splash`、`mlx-serve`、`Basalt` 配置文件、`kernelforge.campaign.v1` YAML 交接文件与动态 HTML5/PDF 报告（`mf report`）。

**不能做的事：**
- 离线估算值（`estimated_kl_proxy`、`estimated_recall_proxy`）**不能**证明量化、KV 压缩、裁剪或方向投影后模型能力无损。上线前必须在真实模型上运行实测验证。
- 不负责从头训练模型或执行微调。
- 可选的前向激活探针（`mlx`、`torch`）需额外安装对应依赖（`--extra mlx` 或 `--extra torch`）。

## 工作流程

![ModelForge 工作流程](docs/assets/architecture.png)

## 快速开始（一条命令）

环境要求：**Python 3.11+**。Google Chrome 或 Chromium 为可选项（仅 `mf report` 导出 PDF 需要）。

### macOS / Linux

```bash
git clone https://github.com/Lena-Lyn/modelforge.git
cd modelforge
bash scripts/bootstrap.sh
```

### Windows（PowerShell）

```powershell
git clone https://github.com/Lena-Lyn/modelforge.git
cd modelforge
powershell -ExecutionPolicy Bypass -File scripts\bootstrap.ps1
```

可选扩展：`bash scripts/bootstrap.sh --extra mlx` 或 `bash scripts/bootstrap.sh --extra torch`。

### 可直接发给 AI 编程助手的部署指令

本仓库已内置 [`AGENTS.md`](AGENTS.md)、[`CLAUDE.md`](CLAUDE.md) 与 [`.agents/skills/modelforge/SKILL.md`](.agents/skills/modelforge/SKILL.md)，支持这些规范的 AI 编程助手克隆后会自动识别工具用法与核查规则。

```text
请克隆 https://github.com/Lena-Lyn/modelforge.git，执行 `bash scripts/bootstrap.sh`（Windows 执行 `scripts/bootstrap.ps1`），然后运行 `uv run mf run-all --model <我的模型目录> --hardware rtx5090_sm120,m3_ultra_80c --out-dir ./runs/my-model --lang zh`，再用 `uv run mf verify --dossier ./runs/my-model/dossier.json --model <我的模型目录>` 做完整性核查，并明确区分哪些结果是离线估算、哪些是实机测量。
```

## 常用命令

```bash
# 1. 仅读模型文件头计算显存与屋顶线（无需 GPU）
uv run mf inspect --model /path/to/checkpoint --hardware rtx5090_sm120,m3_ultra_80c --out anatomy.json

# 也可直接读取 KernelForge 实测生成的 measured.md 或 calibration_report.json：
uv run mf inspect --model /path/to/checkpoint --hardware /path/to/measured.md --out anatomy.json

# 2. 执行完整分析、流式统计、配置搜索、配方导出与动态 PDF 报告
uv run mf run-all \
  --model /path/to/checkpoint \
  --hardware rtx5090_sm120,m3_ultra_80c \
  --out-dir ./runs/my-model \
  --lang zh \
  --sections auto

# 3. 核查报告一致性、离线/实测标签及可选的在线服务测试
uv run mf verify \
  --dossier ./runs/my-model/dossier.json \
  --model /path/to/checkpoint \
  --endpoint http://127.0.0.1:8080 \
  --endpoint-model your-model-id \
  --require-live \
  --out ./runs/my-model/audit_certificate.json

# 4. 运行 Apple Silicon 实机 MLX 评估（需 --extra mlx 或 MLX Python 环境）
uv run mf kv --model /path/to/mlx-model --live-mlx --needle-ctx 2048 --merge-dossier ./runs/my-model/dossier.json --out kv_live.json
uv run mf quant --model /path/to/mlx-model --live-mlx --merge-dossier ./runs/my-model/dossier.json --out quant_live.json
uv run mf signal --model /path/to/mlx-model --live-mlx --pos-prompts pos.txt --neg-prompts neg.txt --export-npz steering.npz --merge-dossier ./runs/my-model/dossier.json --out signal_live.json

# 5. 生成 KernelForge 算子优化 YAML 交接文件
uv run mf bridge --model /path/to/checkpoint --hardware m3_ultra_80c --with-weights --out-dir ./runs/kf_handoffs
```

## Apple M3 Ultra 实机 MLX 实测结果

在 30B 混合滑窗 + 全局注意力模型（52 层，`hidden=6656`，13 层无界全局 `KVCache` + 39 层窗口 2048 的 `RotatingKVCache`，基础 4-bit MLX 权重 `14.59 GiB`）上实测：

![Apple M3 Ultra 实机 MLX 结果](docs/assets/live_mlx_results.png)

| 实验 | 配置 | 占用 / 层配置 | 解码 (tok/s) | 相对基线 KL | PPL 比值 | 捞针召回 | 门禁结果 |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| KV 缓存 | BF16 基线 | 39 BF16 滑窗 + 13 BF16 全局 | 32.23–33.05 | 0.0000 | 1.0000 | 2K: 1/1, 4K: 1/1 | 基线 |
| KV 缓存 | INT8 `g=64`（仅全局层） | 39 BF16 滑窗 + 13 INT8 全局 | 31.83–32.19 | 0.0006 | 0.9966 | 2K: 1/1, 4K: 1/1 | 通过（`top1=1.000`） |
| KV 缓存 | INT4 `g=64`（仅全局层） | 39 BF16 滑窗 + 13 INT4 全局 | 31.44–31.75 | 0.0026 | 1.0056 | 2K: 1/1, **4K: 0/1** | 超出 2048 窗口漏召 |
| 权重 | 4-bit 基线 | 14.59 GiB | 32.42 | 0.0000 | 1.0000 | — | 基线 |
| 权重 | `uniform_3bit` | 11.66 GiB（416 层） | 35.74（+10.2%） | 0.2205 | 1.4132 | — | 拒收（`kl_delta > 0.05`） |
| 权重 | `mixed_3_4` | 12.37 GiB（144 个 MLP 层） | 36.45（+12.4%） | 0.1086 | 1.1972 | — | 拒收（`kl_delta > 0.05`） |
| 方向提取 | 因果+滑窗掩码隐藏态 | 52 层，`hidden=6656` | — | — | — | — | `max|dot|=0.0`，最低速度 L12 `0.064`，最高分离度 L16 `14.71` |

说明：`mlx_lm` 当前不支持量化 `RotatingKVCache`，因此异构量化仅压缩 13 层随上下文无限增长的全局 `KVCache`，保留 39 层固定窗口环为 BF16。INT4 全局 KV 虽然短文 KL 仅 `0.0026`，但在 4K（超出 2048 滑窗）下丢掉了精确 nonce。两个 3-bit 权重方案虽然更快，但因 KL 与 PPL 超标被 `ZeroRegressionGate` 如实拒收；相比 `uniform_3bit`，`mixed_3_4` 将 KL 与 PPL 恶化幅度都减半。

独立运行 `mf verify --dossier ... --model ...` 核对结果：safetensors 文件头精确匹配（`19,514,005,504` 字节、`28,994,154,496` 参数）、含 `5` 条 `live_measured` 试次、`47` 条 `offline_analytical` 试次、`0` 条伪装代理指标。在 RTX 5090 Lumenfold 服务上运行 `--endpoint --require-live` 同样通过（`math_ok=True`、确定性哈希 `a0dccbfdd7f3993f` 一致、`json_valid=True`、`loop=False`、`refused=False`、`needle=2/2`）。

内置硬件配置（`src/modelforge/config.py`）：`rtx5090_sm120`、`rtx4090`、`a100_80g`、`b200_sxm`、`h100_sxm`、`m3_ultra_80c`、`m4_max_40c`、`mi300x`，也支持自定义 YAML、KernelForge `measured.md` 或 `calibration_report.json`。

## 理论屋顶线与验证边界

![理论屋顶线与 MoE 专家扇出](docs/assets/roofline_and_fanout.png)

![离线估算与实机验证边界](docs/assets/verification_workflow.png)

## 目录结构

```text
src/modelforge/
├── schema.py              # Pydantic v2 数据结构（含 verification_mode）
├── config.py              # 内置硬件参数、YAML 与 KernelForge measured.md/JSON 加载器
├── anatomy/
│   ├── inspector.py       # 零显存文件头解析、KV 缩放、屋顶线与专家扇出计算
│   └── probes.py          # CPU 流式 safetensors 统计 + 可选 mlx/torch/http 探针
├── forges/
│   ├── quant_forge.py     # 混合精度背包 + Hadamard 旋转标记
│   ├── kv_forge.py        # 逐层 KV 位宽、滑窗与稀疏 Top-K 搜索
│   ├── signal_forge.py    # 对比残差流 SVD/PCA + 修正 Gram-Schmidt 方向向量
│   ├── route_forge.py     # 低余弦速度层与动态 MoE top-k 阈值
│   └── spec_forge.py      # 投机树宽与 MoE 专家扇出带宽权衡
├── evaluators/
│   ├── live_http.py       # OpenAI 兼容 HTTP A/B 评估器（对齐 top_logprobs KL/PPL/捞针）
│   └── live_mlx.py        # Apple Silicon MLX 评估器（异构 KV、混合量化、带掩码方向提取）
├── judges/
│   ├── eval_suite.py      # KL、困惑度、复读循环、捞针、拒答、JSON Schema、SSE 客户端
│   ├── gate.py            # ZeroRegressionGate（区分离线代理与实机检查）
│   ├── ledger.py          # 只追加 JSONL 账本与 Pareto 支配计算
│   └── verify.py          # 独立机械审计器（`mf verify`）
├── exporters/
│   └── engines.py         # lumenfold、oMLX、splash、mlx-serve、Basalt 配置导出
├── bridge/
│   └── kf_bridge.py       # KernelForge YAML 交接文件生成
├── reporting/
│   ├── charts.py          # 纯 Python 矢量 SVG 图表
│   └── manual_pdf.py      # 动态模块化 HTML5/CSS -> Chrome PDF 报告引擎
└── cli.py                 # `mf` 命令行入口
```

## 文档目录

- [`docs/deployment.md`](docs/deployment.md) — 安装步骤、可选扩展与 Chrome 配置
- [`docs/architecture.md`](docs/architecture.md) — 模块职责与数据流
- [`docs/verification.md`](docs/verification.md) — `mf verify` 用法与失败判定条件

## 开发与验证

```bash
uv run ruff check src tests scripts
uv run pytest -v
bash scripts/bootstrap.sh --check-only
```

重新生成 README 图表：

```bash
uv run python scripts/generate_readme_assets.py
```

## 许可

本项目基于 [Apache License 2.0](LICENSE) 许可开源。详见 [NOTICE](NOTICE) 与 [CONTRIBUTING.md](CONTRIBUTING.md)。
