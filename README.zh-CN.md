# ModelForge

**免训练大模型内部解剖、零 OOM 流式取证、五柱闭环优化与参考手册级技术报告 PDF 工厂。**

与 **[KernelForge](https://github.com/Lena-Lyn/kernelforge)**（硅片与 GPU 算子优化工厂）互为兄弟开源仓库：`ModelForge` 在算子边界**之上**切除架构臃肿、量化损伤、KV 显存浪费与内部信号偏差；`KernelForge` 在算子边界**之下**把剩余必要计算推向芯片物理 Roofline 天花板。

---

## 核心能力

1. **零 OOM 全尺度架构 X 光（`mf inspect`）** — 仅解析 `config.json`、`model.safetensors.index.json` 与 safetensors 二进制文件头（无需载入权重），支持 Dense、MoE（含共享专家）、Hybrid GDN 线性注意力、MLA/稀疏注意力、Engram/N-gram 查表层、VLM 及 MTP/DFlash 草稿头。自动计算参数与字节分布、单 token 激活 FLOPs/字节、直到 `1M` 上下文的 KV 显存缩放、统一内存 wired 上限溢出检测、Prefill Chunk 缩放曲线（`256..4096`）、投机解码 MoE 专家扇出放大 $E_{\text{eff}}(M) = E(1 - (1 - k/E)^M)$，并耦合目标硬件输出 **优秀 / 臃肿 / 瓶颈** 定量裁决。
2. **流式权重与前向激活取证（`mf probe`）** — 通过文件偏移与 `safe_open` 逐分片流式读取（CPU 即可分析 `700B+` 级权重不 OOM），测算每层每张量 RMS、峰度、异常值比（`max|W| / rms`）以及 `FP8_E4M3`、`MXFP4`、`NVFP4`、`INT4_G64`、`INT4_G32`、`INT3_G32`、`INT2_G32` 解析 SQNR（dB）。并提供可插拔的 `mlx`、`torch`、`http` 前向探针接口，采集层间余弦速度、注意力熵/检索头得分与 MoE 路由偏斜度。
3. **五柱免训练闭环优化**：
   - **`QuantForge`**：敏感度加权多重选择背包（小规模精确 DP、大规模边际收益上凸包贪心），自动分配逐张量位宽、高异常值 Hadamard 旋转标记与 Engram 压缩策略；支持 `agy` 高推理模型候选提议钩子。
   - **`KVForge`**：依据注意力熵、sink 质量与检索头评分，合成逐层异构 KV 位宽、滑窗与稀疏 Top-K 预算。
   - **`SignalForge`**：基于正负对比残差流激活的 SVD/PCA + 两遍修正 Gram-Schmidt 正交方向提取与闭环层区间/强度寻优（去误拒答、防复读、格式引导），导出 `.npz` 与 JSON 元数据。
   - **`RouteForge`**：识别高余弦相似度冗余层，生成动态 `top-k` 与早退帕累托前沿。
   - **`SpecForge`**：联合 MoE 专家扇出惩罚、芯片带宽与接受率曲线，自动寻优草稿树宽 `M`、词表裁剪覆盖、特征提取层与 `tpr_ema` 升档阈值。
4. **防自欺零退化裁判与双账本**：`ZeroRegressionGate` 统一硬卡 KL 散度、随机 nonce 长文捞针、确定性 `T=0.0` 数学/代码/JSON 工具调用、n-gram 复读检测、拒答率与显存红线；`ParetoLedger` 以只追加 JSONL 记录全部晋升与打回实验。
5. **`KernelForge` 协同桥接（`mf bridge`）与五引擎导出器**：自动输出 `kernelforge.campaign.v1` YAML 算子定制规格，并导出 `lumenfold`、`oMLX`、`splash`、`mlx-serve`、`Basalt` 可部署配方。
6. **6 章出版级技术剖析手册 PDF（`mf report`）**：纯 Python 生成 6 张 XML 校验矢量 SVG 科学图 + HTML5/CSS `@page` 分页排版，经无头 Chrome 渲染为中英双语手册 PDF（封面 DNA 卡、目录、裁决卡、架构剖析、Roofline 与 chunk 缩放、SQNR 异常值热图、冗余/熵面板、帕累托前沿、五引擎配方、正反双账本）。

---

## 核心不变量与快速上手

- **全思考零截断**：评测与 HTTP 探针采用严格字段白名单，绝不注入任何输出长度或思考降档截断参数。
- **诚实可证伪**：无前向激活时明确标注先验推断，绝不伪装实测；开源卫生与零截断由 `tests/test_oss_hygiene.py` 强制门禁。

```bash
uv sync --dev

uv run mf run-all \
  --model /path/to/huggingface-checkpoint \
  --hardware rtx5090_sm120,m3_ultra_80c \
  --out-dir ./runs/my-model \
  --lang zh

uv run ruff check src tests && uv run pytest -v
```

采用 [Apache License 2.0](LICENSE) 许可开源。
