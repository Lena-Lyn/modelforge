# SPDX-FileCopyrightText: Copyright (c) 2026 ModelForge Contributors
# SPDX-License-Identifier: Apache-2.0

"""Dynamic modular HTML5 + CSS Paged Media PDF reference manual engine."""

from __future__ import annotations

import html
import json
import os
import re
import shutil
import subprocess
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from modelforge.reporting.charts import (
    svg_bloat_and_kv_entropy,
    svg_expert_fanout,
    svg_param_breakdown,
    svg_pareto_frontiers,
    svg_quant_sqnr_heatmap,
    svg_roofline_and_chunks,
)
from modelforge.schema import (
    FullDossier,
    HardwareSpec,
    OptimizationTrial,
    ParetoFrontier,
    RooflineMetrics,
)

_STANDARD_CHROME_PATHS = (
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    "/usr/bin/google-chrome",
    "/usr/bin/google-chrome-stable",
    "/usr/bin/chromium",
    "/usr/bin/chromium-browser",
)
_CHROME_BIN_NAMES = (
    "google-chrome",
    "google-chrome-stable",
    "chromium",
    "chromium-browser",
)


def _e(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _fmt_bytes(num_bytes: float) -> str:
    if num_bytes <= 0:
        return "0 B"
    gib = num_bytes / (1024**3)
    if gib >= 1.0:
        return f"{gib:.2f} GiB"
    mib = num_bytes / (1024**2)
    if mib >= 1.0:
        return f"{mib:.1f} MiB"
    kib = num_bytes / 1024.0
    if kib >= 1.0:
        return f"{kib:.1f} KiB"
    return f"{num_bytes:.0f} B"


def _fmt_params(n: float) -> str:
    if n >= 1e12:
        return f"{n / 1e12:.2f}T"
    if n >= 1e9:
        return f"{n / 1e9:.2f}B"
    if n >= 1e6:
        return f"{n / 1e6:.1f}M"
    return f"{n:,.0f}"


def _fmt_ctx_label(raw_ctx: str) -> str:
    try:
        tokens = int(raw_ctx)
    except ValueError:
        return raw_ctx
    if tokens >= 1_048_576:
        return f"{tokens / 1_048_576:.0f}M ({tokens:,})"
    if tokens >= 1024:
        return f"{tokens // 1024}K ({tokens:,})"
    return f"{tokens:,}"


def _pretty_value(val: Any) -> str:
    if isinstance(val, float):
        if abs(val) >= 1000:
            return f"{val:,.1f}"
        if abs(val) >= 1:
            return f"{val:.3f}".rstrip("0").rstrip(".")
        return f"{val:.4g}"
    if isinstance(val, (dict, list)):
        return json.dumps(val, ensure_ascii=False, indent=2)
    return str(val)


def find_chrome_binary(explicit_path: str | Path | None = None) -> str | None:
    """Locate Google Chrome or Chromium suitable for headless PDF printing."""
    if explicit_path:
        p = Path(explicit_path)
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
        resolved = shutil.which(str(explicit_path))
        if resolved:
            return resolved
        return None
    for candidate in _STANDARD_CHROME_PATHS:
        p = Path(candidate)
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
    for name in _CHROME_BIN_NAMES:
        resolved = shutil.which(name)
        if resolved:
            return resolved
    return None


def count_pdf_pages(pdf_path: str | Path) -> int:
    """Count pages in a generated PDF using structural /Type /Page object markers."""
    raw = Path(pdf_path).read_bytes()
    # Subtract /Pages tree nodes by matching /Type /Page not followed by 's'.
    page_objs = re.findall(rb"/Type\s*/Page(?![A-Za-z])", raw)
    if page_objs:
        return len(page_objs)
    counts = [int(m) for m in re.findall(rb"/Count\s+(\d+)", raw)]
    return max(counts) if counts else 0


def _pick_primary_hardware(
    specs: Mapping[str, HardwareSpec],
    rooflines: Mapping[str, RooflineMetrics],
) -> tuple[str, HardwareSpec | None, RooflineMetrics | None]:
    if not specs and not rooflines:
        return ("target", None, None)
    for key, spec in specs.items():
        return (key, spec, rooflines.get(key) or rooflines.get(spec.name))
    key, rf = next(iter(rooflines.items()))
    return (key, None, rf)


def _derive_roofline_points(
    anatomy: Any,
    spec: HardwareSpec | None,
    primary_rf: RooflineMetrics | None,
) -> list[dict[str, Any]]:
    if spec is None or primary_rf is None:
        return []
    ai_1 = max(primary_rf.arithmetic_intensity, 0.01)
    bw = spec.dram_bw_gb_s
    cap = spec.compute_tflops_bf16
    pts = [
        {
            "label": "Decode B=1",
            "ai": ai_1,
            "tflops": min(cap, ai_1 * bw / 1000.0),
            "color": "#dc2626" if primary_rf.is_memory_bound else "#0d9488",
        },
        {
            "label": "Decode B=8",
            "ai": ai_1 * 8.0,
            "tflops": min(cap, ai_1 * 8.0 * bw / 1000.0),
            "color": "#d97706",
        },
    ]
    if anatomy.prefill_scaling:
        p_best = max(anatomy.prefill_scaling, key=lambda p: p.chunk_tokens)
        p_ai = max(
            p_best.chunk_tokens * anatomy.active_flops_tok1 / max(p_best.dram_read_gb * 1e9, 1.0),
            ai_1 * 16.0,
        )
        p_tf = min(cap, p_best.effective_tok_s_cap * anatomy.active_flops_tok1 / 1e12)
        pts.append(
            {
                "label": f"Prefill {p_best.chunk_tokens}",
                "ai": p_ai,
                "tflops": max(p_tf, 0.05),
                "color": "#0d9488",
            }
        )
    else:
        p_ai = ai_1 * 128.0
        pts.append(
            {
                "label": "Prefill",
                "ai": p_ai,
                "tflops": min(cap, p_ai * bw / 1000.0),
                "color": "#2563eb",
            }
        )
    return pts


def _css(running_title: str, zh: bool) -> str:
    page_label = "页" if zh else "Page"
    return f"""
@page {{
  size: A4 portrait;
  margin: 18mm 13mm 17mm 13mm;
  @top-left {{
    content: "{running_title}";
    font-family: "PingFang SC", "Hiragino Sans GB", "Helvetica Neue", Helvetica, Arial, sans-serif;
    font-size: 7.2pt;
    font-weight: 600;
    letter-spacing: 0.04em;
    color: #64748b;
    border-bottom: 0.5pt solid #cbd5e1;
    padding-bottom: 4pt;
    margin-bottom: 8pt;
    white-space: nowrap;
  }}
  @top-center {{
    content: "";
    border-bottom: 0.5pt solid #cbd5e1;
    padding-bottom: 4pt;
    margin-bottom: 8pt;
  }}
  @top-right {{
    content: "MODELFORGE REFERENCE MANUAL";
    font-family: "SF Mono", Menlo, Consolas, monospace;
    font-size: 6.8pt;
    letter-spacing: 0.08em;
    color: #94a3b8;
    border-bottom: 0.5pt solid #cbd5e1;
    padding-bottom: 4pt;
    margin-bottom: 8pt;
    white-space: nowrap;
  }}
  @bottom-left {{
    content: "Evidence-backed forensics · Zero fabricated ceilings";
    font-family: "PingFang SC", "Hiragino Sans GB", "Helvetica Neue", Helvetica, Arial, sans-serif;
    font-size: 7pt;
    color: #94a3b8;
    border-top: 0.5pt solid #e2e8f0;
    padding-top: 4pt;
    white-space: nowrap;
  }}
  @bottom-center {{
    content: "";
    border-top: 0.5pt solid #e2e8f0;
    padding-top: 4pt;
  }}
  @bottom-right {{
    content: "{page_label} " counter(page) " / " counter(pages);
    font-family: "SF Mono", Menlo, Consolas, monospace;
    font-size: 7.5pt;
    font-weight: 600;
    color: #475569;
    border-top: 0.5pt solid #e2e8f0;
    padding-top: 4pt;
    white-space: nowrap;
  }}
}}

@page :first {{
  margin: 0;
  @top-left {{ content: none; border: none; }}
  @top-center {{ content: none; border: none; }}
  @top-right {{ content: none; border: none; }}
  @bottom-left {{ content: none; border: none; }}
  @bottom-center {{ content: none; border: none; }}
  @bottom-right {{ content: none; border: none; }}
}}

* {{ box-sizing: border-box; }}

html, body {{
  margin: 0;
  padding: 0;
  background: #ffffff;
  color: #0f172a;
  font-family: "PingFang SC", "Hiragino Sans GB", "Helvetica Neue", Helvetica, Arial, sans-serif;
  font-size: 9pt;
  line-height: 1.48;
  -webkit-print-color-adjust: exact;
  print-color-adjust: exact;
}}

code, pre, .mono {{
  font-family: "SF Mono", Menlo, Consolas, monospace;
}}

/* Cover Page */
.cover-page {{
  width: 210mm;
  height: 296mm;
  position: relative;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  background: #ffffff;
  page-break-after: always;
  overflow: hidden;
}}

.cover-hero {{
  position: relative;
  background: #0f172a;
  color: #f8fafc;
  padding: 20mm 18mm 18mm 18mm;
  border-bottom: 5pt solid #0d9488;
  overflow: hidden;
}}

.cover-accent-bar {{
  position: absolute;
  top: 0;
  left: 0;
  right: 0;
  height: 6pt;
  background: linear-gradient(90deg, #2563eb 0%, #0d9488 65%, #14b8a6 100%);
}}

.cover-grid-bg {{
  position: absolute;
  top: 0;
  right: 0;
  width: 110mm;
  height: 100%;
  opacity: 0.14;
  pointer-events: none;
}}

.cover-edition {{
  display: inline-block;
  font-family: "SF Mono", Menlo, Consolas, monospace;
  font-size: 7.5pt;
  font-weight: 700;
  letter-spacing: 0.14em;
  color: #5eead4;
  border: 0.75pt solid #0d9488;
  background: rgba(13, 148, 136, 0.16);
  padding: 3pt 8pt;
  border-radius: 3pt;
  margin-bottom: 14pt;
}}

.cover-title {{
  font-size: 27pt;
  font-weight: 800;
  line-height: 1.14;
  letter-spacing: -0.02em;
  margin: 0 0 8pt 0;
  color: #ffffff;
  word-break: break-word;
}}

.cover-subtitle {{
  font-size: 11.5pt;
  font-weight: 400;
  color: #cbd5e1;
  margin: 0 0 12pt 0;
  max-width: 155mm;
}}

.cover-arch-tag {{
  font-family: "SF Mono", Menlo, Consolas, monospace;
  font-size: 8.5pt;
  color: #93c5fd;
  letter-spacing: 0.04em;
}}

.cover-body {{
  padding: 13mm 18mm 10mm 18mm;
  flex: 1;
}}

.dna-label {{
  font-size: 8pt;
  font-weight: 700;
  letter-spacing: 0.12em;
  color: #475569;
  text-transform: uppercase;
  margin: 0 0 8pt 0;
  border-bottom: 1.2pt solid #0f172a;
  padding-bottom: 4pt;
}}

.dna-grid {{
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 8pt;
  margin-bottom: 14pt;
}}

.dna-card {{
  border: 0.75pt solid #cbd5e1;
  border-top: 2.5pt solid #2563eb;
  border-radius: 4pt;
  padding: 9pt 10pt;
  background: #f8fafc;
}}

.dna-card.teal {{ border-top-color: #0d9488; }}
.dna-card.amber {{ border-top-color: #d97706; }}

.dna-k {{
  font-size: 7pt;
  font-weight: 700;
  letter-spacing: 0.08em;
  color: #64748b;
  text-transform: uppercase;
}}

.dna-v {{
  font-family: "SF Mono", Menlo, Consolas, monospace;
  font-size: 16pt;
  font-weight: 700;
  color: #0f172a;
  margin-top: 2pt;
}}

.dna-sub {{
  font-size: 7.2pt;
  color: #64748b;
  margin-top: 2pt;
}}

.hw-strip {{
  display: grid;
  grid-template-columns: repeat(2, 1fr);
  gap: 8pt;
  margin-top: 8pt;
}}

.hw-badge {{
  border: 0.75pt solid #e2e8f0;
  border-left: 3pt solid #0f172a;
  border-radius: 4pt;
  padding: 8pt 10pt;
  background: #ffffff;
}}

.hw-name {{
  font-size: 9.5pt;
  font-weight: 700;
  color: #0f172a;
  display: flex;
  justify-content: space-between;
  align-items: center;
}}

.hw-specs {{
  font-family: "SF Mono", Menlo, Consolas, monospace;
  font-size: 7.4pt;
  color: #334155;
  margin-top: 4pt;
  line-height: 1.5;
}}

.pill {{
  display: inline-block;
  font-family: "SF Mono", Menlo, Consolas, monospace;
  font-size: 6.5pt;
  font-weight: 700;
  padding: 1.5pt 5pt;
  border-radius: 999px;
  letter-spacing: 0.04em;
  vertical-align: middle;
}}

.pill-indigo {{ background: #dbeafe; color: #1e40af; }}
.pill-teal {{ background: #ccfbf1; color: #0f766e; }}
.pill-amber {{ background: #fef3c7; color: #92400e; }}
.pill-crimson {{ background: #fee2e2; color: #991b1b; }}
.pill-slate {{ background: #e2e8f0; color: #334155; }}

.cover-footer {{
  border-top: 0.75pt solid #cbd5e1;
  background: #f8fafc;
  padding: 9mm 18mm;
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-size: 7.5pt;
  color: #475569;
}}

/* Chapters & Section Layout */
.chapter {{
  page-break-before: always;
}}

.toc-page {{
  page-break-after: auto;
}}

.chapter-head {{
  border-bottom: 1.8pt solid #0f172a;
  padding-bottom: 6pt;
  margin-bottom: 12pt;
  break-after: avoid;
}}

.chapter-kicker {{
  font-family: "SF Mono", Menlo, Consolas, monospace;
  font-size: 7.5pt;
  font-weight: 700;
  letter-spacing: 0.14em;
  color: #2563eb;
  text-transform: uppercase;
}}

.chapter-title {{
  font-size: 16.5pt;
  font-weight: 800;
  color: #0f172a;
  margin: 2pt 0 2pt 0;
  letter-spacing: -0.015em;
}}

.chapter-lead {{
  font-size: 8.6pt;
  color: #475569;
  margin: 0;
}}

h3 {{
  font-size: 10.5pt;
  font-weight: 700;
  color: #0f172a;
  margin: 11pt 0 5pt 0;
  border-left: 3pt solid #2563eb;
  padding-left: 6pt;
  break-after: avoid;
}}

p {{
  margin: 0 0 6pt 0;
}}

/* TOC */
.toc-list {{
  margin: 8pt 0 14pt 0;
  border-top: 0.75pt solid #cbd5e1;
}}

.toc-row {{
  display: flex;
  align-items: baseline;
  gap: 10pt;
  padding: 6.5pt 4pt;
  border-bottom: 0.6pt solid #e2e8f0;
  break-inside: avoid;
}}

.toc-num {{
  font-family: "SF Mono", Menlo, Consolas, monospace;
  font-size: 11pt;
  font-weight: 700;
  color: #2563eb;
  width: 24pt;
  flex-shrink: 0;
}}

.toc-text {{ flex: 1; }}
.toc-name {{ font-size: 9.8pt; font-weight: 700; color: #0f172a; }}
.toc-desc {{ font-size: 7.8pt; color: #64748b; margin-top: 1pt; }}

/* Verdict Cards */
.verdict-grid {{
  display: grid;
  grid-template-columns: 1fr;
  gap: 7pt;
  margin-top: 6pt;
}}

.verdict-card {{
  border: 0.75pt solid #e2e8f0;
  border-left: 4pt solid #64748b;
  border-radius: 4pt;
  padding: 7.5pt 10pt;
  background: #f8fafc;
  break-inside: avoid;
}}

.verdict-brilliance {{ border-left-color: #0d9488; background: #f0fdfa; border-color: #99f6e4; }}
.verdict-bloat {{ border-left-color: #d97706; background: #fffbeb; border-color: #fde68a; }}
.verdict-bottleneck {{ border-left-color: #dc2626; background: #fef2f2; border-color: #fecaca; }}

.verdict-top {{
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8pt;
  margin-bottom: 3pt;
}}

.verdict-title {{ font-size: 9.3pt; font-weight: 700; color: #0f172a; }}
.verdict-metric {{ font-family: "SF Mono", Menlo, Consolas, monospace; font-size: 7.6pt; color: #334155; font-weight: 600; }}
.verdict-body {{ font-size: 8.1pt; color: #334155; margin: 2pt 0; }}
.verdict-rec {{ font-size: 7.9pt; color: #0f172a; margin-top: 2pt; }}

/* Figures */
.figure-box {{
  border: 0.75pt solid #e2e8f0;
  border-radius: 5pt;
  padding: 6pt;
  margin: 7pt 0 9pt 0;
  background: #ffffff;
  break-inside: avoid;
}}

.figure-box svg {{
  width: 100%;
  height: auto;
  display: block;
}}

.figure-caption {{
  font-size: 7.4pt;
  color: #64748b;
  margin-top: 4pt;
  padding: 0 3pt;
}}

/* Tables */
table {{
  width: 100%;
  border-collapse: collapse;
  margin: 6pt 0 9pt 0;
  font-size: 7.6pt;
  break-inside: avoid;
}}

thead {{
  display: table-header-group;
}}

tr {{
  break-inside: avoid;
}}

th {{
  background: #0f172a;
  color: #f8fafc;
  font-weight: 700;
  text-align: left;
  padding: 4.5pt 5.5pt;
  font-size: 7pt;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  border-bottom: 1.5pt solid #2563eb;
}}

th.num, td.num {{
  text-align: right;
  font-family: "SF Mono", Menlo, Consolas, monospace;
}}

td {{
  padding: 4pt 5.5pt;
  border-bottom: 0.5pt solid #e2e8f0;
  vertical-align: top;
}}

tbody tr:nth-child(even) td {{
  background: #f8fafc;
}}

/* Callouts & Cards */
.callout {{
  border: 0.75pt solid #bfdbfe;
  border-left: 3.5pt solid #2563eb;
  background: #eff6ff;
  border-radius: 4pt;
  padding: 7pt 9pt;
  margin: 7pt 0;
  font-size: 8pt;
  break-inside: avoid;
}}

.callout.warn {{
  border-color: #fde68a;
  border-left-color: #d97706;
  background: #fffbeb;
}}

.card-grid-2 {{
  display: grid;
  grid-template-columns: repeat(2, 1fr);
  gap: 7pt;
  margin: 6pt 0 9pt 0;
}}

.card-grid-3 {{
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 7pt;
  margin: 6pt 0 9pt 0;
}}

.info-card {{
  border: 0.75pt solid #cbd5e1;
  border-top: 2.5pt solid #0d9488;
  border-radius: 4pt;
  padding: 7pt 8.5pt;
  background: #f8fafc;
  break-inside: avoid;
}}

.info-card h4 {{
  font-size: 8.8pt;
  font-weight: 700;
  color: #0f172a;
  margin: 0 0 3pt 0;
}}

.info-card pre, .code-block {{
  font-family: "SF Mono", Menlo, Consolas, monospace;
  font-size: 6.9pt;
  line-height: 1.42;
  background: #0f172a;
  color: #e2e8f0;
  padding: 6.5pt 8pt;
  border-radius: 4pt;
  margin: 4pt 0 0 0;
  white-space: pre-wrap;
  word-break: break-word;
  overflow-wrap: anywhere;
  break-inside: avoid;
}}

.recipe-card {{
  border: 0.75pt solid #cbd5e1;
  border-radius: 4pt;
  padding: 5pt 7.5pt;
  margin-bottom: 4.5pt;
  background: #ffffff;
  break-inside: avoid;
}}

.recipe-head {{
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 2.5pt;
  border-bottom: 0.5pt solid #e2e8f0;
  padding-bottom: 2pt;
}}

.recipe-name {{
  font-size: 8.8pt;
  font-weight: 700;
  color: #0f172a;
}}

.recipe-card pre.code-block {{
  padding: 4pt 6.5pt;
  font-size: 6.6pt;
  line-height: 1.32;
  margin-top: 2pt;
}}

.handoff-card {{
  border: 0.75pt solid #cbd5e1;
  border-left: 3.5pt solid #2563eb;
  border-radius: 4pt;
  padding: 7pt 9pt;
  margin-bottom: 8pt;
  background: #f8fafc;
  break-inside: avoid;
}}

.handoff-meta {{
  display: flex;
  flex-wrap: wrap;
  gap: 5pt;
  margin: 4pt 0;
}}

.empty-note {{
  border: 0.75pt dashed #cbd5e1;
  border-radius: 4pt;
  padding: 8pt 10pt;
  background: #f8fafc;
  font-size: 8pt;
  color: #64748b;
  margin: 6pt 0;
  break-inside: avoid;
}}

.small-note {{
  font-size: 7.4pt;
  color: #64748b;
}}
"""


def _render_cover(
    dossier: FullDossier,
    manual_title: str,
    edition: str,
    zh: bool,
) -> str:
    an = dossier.anatomy
    active_pct = (
        100.0 * an.active_params_tok1 / an.total_params if an.total_params > 0 else 0.0
    )
    engram_note = (
        f"{100.0 * an.engram_bytes / an.total_bytes:.1f}% of stored bytes"
        if an.total_bytes > 0 and an.engram_bytes > 0
        else ("No lookup tables detected" if not zh else "未检出查表权重")
    )
    hw_cards = []
    for key, spec in an.hardware_specs.items():
        rf = an.rooflines.get(key) or an.rooflines.get(spec.name)
        flags = []
        if spec.supports_fp4:
            flags.append('<span class="pill pill-teal">FP4</span>')
        if spec.supports_fp8:
            flags.append('<span class="pill pill-indigo">FP8</span>')
        if spec.supports_nax:
            flags.append('<span class="pill pill-amber">NAX</span>')
        fit_pill = ""
        if rf is not None:
            fit_pill = (
                '<span class="pill pill-teal">FITS WIRED</span>'
                if rf.fits_wired
                else f'<span class="pill pill-crimson">OVERFLOW +{rf.wired_overflow_gb:.1f}G</span>'
            )
        hw_cards.append(
            f"""
            <div class="hw-badge">
              <div class="hw-name">
                <span>{_e(spec.name)}</span>
                <span>{fit_pill}</span>
              </div>
              <div class="hw-specs">
                Backend: {_e(spec.backend)} · BF16: {spec.compute_tflops_bf16:.1f} TFLOP/s · DRAM: {spec.dram_bw_gb_s:.1f} GB/s<br/>
                Cap: {spec.memory_capacity_gb:.0f} GiB · Wired: {spec.wired_limit_gb:.0f} GiB · Cache: {spec.slc_or_l2_mb:.0f} MiB
              </div>
              <div style="margin-top:4pt;">{" ".join(flags)}</div>
            </div>
            """
        )
    hw_html = (
        f'<div class="hw-strip">{"".join(hw_cards)}</div>'
        if hw_cards
        else f'<div class="empty-note">{"未附带硬件配置。" if zh else "No target hardware profiles attached."}</div>'
    )

    subtitle = (
        "后训练模型结构分析、流式权重统计、五模块参数搜索与 KernelForge 协同参考手册"
        if zh
        else "Post-Training Architecture Anatomy, Streaming Forensics, 5-Pillar Optimization & KernelForge Co-Design Reference Manual"
    )
    dna_heading = "模型物理 DNA 摘要卡" if zh else "Model Physical DNA Card"
    hw_heading = "目标硬件耦合基线" if zh else "Target Hardware Profile Matrix"
    probe_txt = f"Probe: {dossier.activations.probe_backend}"

    return f"""
<section class="cover-page">
  <div class="cover-hero">
    <div class="cover-accent-bar"></div>
    <svg class="cover-grid-bg" viewBox="0 0 360 280" xmlns="http://www.w3.org/2000/svg">
      <defs>
        <pattern id="covGrid" width="24" height="24" patternUnits="userSpaceOnUse">
          <path d="M 24 0 L 0 0 0 24" fill="none" stroke="#93c5fd" stroke-width="0.6"/>
        </pattern>
      </defs>
      <rect width="360" height="280" fill="url(#covGrid)"/>
      <circle cx="290" cy="80" r="68" fill="none" stroke="#5eead4" stroke-width="1.2"/>
      <circle cx="290" cy="80" r="42" fill="none" stroke="#60a5fa" stroke-width="0.9"/>
      <path d="M 140 240 L 220 140 L 290 80 L 340 50" fill="none" stroke="#5eead4" stroke-width="1.5"/>
    </svg>
    <div class="cover-edition">{_e(edition.upper())} · MODELFORGE v0.1</div>
    <h1 class="cover-title">{_e(manual_title)}</h1>
    <p class="cover-subtitle">{_e(subtitle)}</p>
    <div class="cover-arch-tag"><span style="white-space:nowrap;">MODEL ID: {_e(an.model_id)}</span> &nbsp;|&nbsp; <span style="white-space:nowrap;">ARCH: {_e(an.architecture)}</span> &nbsp;|&nbsp; <span style="white-space:nowrap;">{_e(probe_txt)}</span></div>
  </div>

  <div class="cover-body">
    <div class="dna-label">{_e(dna_heading)}</div>
    <div class="dna-grid">
      <div class="dna-card">
        <div class="dna-k">{"总参数量" if zh else "Total Parameters"}</div>
        <div class="dna-v">{_e(_fmt_params(an.total_params))}</div>
        <div class="dna-sub">{an.total_params:,} params · {len(an.layers)} layers</div>
      </div>
      <div class="dna-card teal">
        <div class="dna-k">{"单 Token 激活参数" if zh else "Active Params (tok=1)"}</div>
        <div class="dna-v">{_e(_fmt_params(an.active_params_tok1))}</div>
        <div class="dna-sub">{active_pct:.2f}% active per decode step</div>
      </div>
      <div class="dna-card">
        <div class="dna-k">{"权重存储体积" if zh else "Stored Footprint"}</div>
        <div class="dna-v">{_e(_fmt_bytes(an.total_bytes))}</div>
        <div class="dna-sub">Exact checkpoint tensor footprint</div>
      </div>
      <div class="dna-card teal">
        <div class="dna-k">{"单 Token 访存量" if zh else "Active DRAM / tok"}</div>
        <div class="dna-v">{_e(_fmt_bytes(an.active_bytes_tok1))}</div>
        <div class="dna-sub">{an.active_flops_tok1 / 1e9:.2f} GFLOPs active per token</div>
      </div>
      <div class="dna-card amber">
        <div class="dna-k">{"KV Cache / Token" if zh else "KV Bytes / Token"}</div>
        <div class="dna-v">{_e(_fmt_bytes(an.kv_bytes_per_tok))}</div>
        <div class="dna-sub">128K ctx = {an.kv_gb_by_ctx.get("131072", an.kv_bytes_per_tok * 131072 / (1024**3)):.2f} GiB</div>
      </div>
      <div class="dna-card amber">
        <div class="dna-k">{"Engram 查表体积" if zh else "Engram Footprint"}</div>
        <div class="dna-v">{_e(_fmt_bytes(an.engram_bytes))}</div>
        <div class="dna-sub">{_e(engram_note)}</div>
      </div>
    </div>

    <div class="dna-label" style="margin-top:10pt;">{_e(hw_heading)}</div>
    {hw_html}

    <div class="callout" style="margin-top:14pt;">
      <strong>{"证据契约与完整性说明" if zh else "Evidence Contract & Verification Note"}:</strong>
      {"本手册全部物理参数、Roofline 脊点、SQNR 仿真值与实验账本均直接由 ModelForge 解析模型配置、safetensors 张量与已运行实验日志生成；未采集的运行时激活探测将显式标注为静态模式，绝不虚构指标。"
       if zh else
       "Every parameter count, roofline ridge point, analytical SQNR cell, and experiment ledger entry in this dossier is derived directly from parsed checkpoint headers, streaming safetensors forensics, and evaluated pillar trials. Uncollected runtime telemetry is marked explicitly as static-only."}
    </div>
  </div>

  <div class="cover-footer">
    <div><strong>ModelForge</strong> · Post-Training Anatomy &amp; Optimization Dossier</div>
    <div class="mono">Generated: {_e(dossier.generated_at)}</div>
  </div>
</section>
"""


SECTION_ORDER: tuple[str, ...] = (
    "anatomy",
    "hardware_roofline",
    "moe_fanout",
    "engram_spill",
    "quant_forensics",
    "outlier_spotlight",
    "signal_kv_route",
    "spec_and_recipes",
    "kf_bridge",
    "anti_cheat_audit",
)

_HIGH_KURTOSIS_THRESHOLD = 25.0
_HIGH_OUTLIER_THRESHOLD = 12.0


def _detect_anomalies(dossier: FullDossier) -> tuple[list[Any], list[tuple[str, Any, Any]]]:
    an = dossier.anatomy
    outliers = [
        tf
        for tf in an.tensor_forensics
        if tf.kurtosis >= _HIGH_KURTOSIS_THRESHOLD or tf.outlier_ratio >= _HIGH_OUTLIER_THRESHOLD
    ]
    outliers.sort(key=lambda t: (-t.kurtosis, -t.outlier_ratio))
    overflows = [
        (key, an.hardware_specs.get(key), rf)
        for key, rf in an.rooflines.items()
        if not rf.fits_wired or rf.wired_overflow_gb > 0
    ]
    return outliers, overflows


def _has_live_signal_data(dossier: FullDossier) -> bool:
    act = dossier.activations
    sig_fr = dossier.frontiers.get("SignalForge") or dossier.frontiers.get("signal")
    return bool(
        act.layer_cosine_velocity
        or act.attention_heads
        or act.moe_routing
        or (sig_fr is not None and sig_fr.trials)
    )


def _has_any_frontier_or_recipe(dossier: FullDossier) -> bool:
    return bool(
        dossier.recipes
        or any(
            (dossier.frontiers.get(k) or dossier.frontiers.get(k.lower())) is not None
            for k in ("KVForge", "RouteForge", "SpecForge")
        )
    )


def resolve_sections(dossier: FullDossier, sections: str = "auto") -> tuple[list[str], list[str]]:
    """Select active modular sections dynamically and return (included, omitted)."""
    spec = (sections or "auto").strip().lower()
    an = dossier.anatomy
    outliers, overflows = _detect_anomalies(dossier)

    if spec == "all":
        return list(SECTION_ORDER), []

    if spec == "auto":
        available: dict[str, bool] = {
            "anatomy": bool(an.total_bytes > 0 or an.layers or an.kv_gb_by_ctx),
            "hardware_roofline": bool(an.rooflines or an.prefill_scaling),
            "moe_fanout": bool(an.fanout_curve or dossier.activations.moe_routing),
            "engram_spill": bool(an.engram_bytes > 0 or overflows),
            "quant_forensics": bool(
                an.tensor_forensics
                or (dossier.frontiers.get("QuantForge") or dossier.frontiers.get("quant")) is not None
            ),
            "outlier_spotlight": bool(outliers or overflows),
            "signal_kv_route": _has_live_signal_data(dossier),
            "spec_and_recipes": _has_any_frontier_or_recipe(dossier),
            "kf_bridge": bool(
                dossier.handoffs
                or dossier.rejected_ledger
                or any(fr.trials for fr in dossier.frontiers.values())
            ),
            "anti_cheat_audit": True,
        }
        included = [k for k in SECTION_ORDER if available.get(k, False)]
        omitted = [k for k in SECTION_ORDER if k not in included]
        return included, omitted

    requested = [tok.strip().lower() for tok in spec.split(",") if tok.strip()]
    unknown = [tok for tok in requested if tok not in SECTION_ORDER]
    if unknown:
        raise ValueError(
            f"Unknown section key(s): {', '.join(unknown)}. Valid keys: auto, all, {', '.join(SECTION_ORDER)}"
        )
    deduped: list[str] = []
    for tok in requested:
        if tok not in deduped:
            deduped.append(tok)
    if "anti_cheat_audit" not in deduped:
        deduped.append("anti_cheat_audit")
    omitted = [k for k in SECTION_ORDER if k not in deduped]
    return deduped, omitted


def _section_meta(dossier: FullDossier, zh: bool) -> dict[str, tuple[str, str, str, str]]:
    an = dossier.anatomy
    act = dossier.activations
    outliers, overflows = _detect_anomalies(dossier)
    has_live = act.probe_backend not in ("", "none") and _has_live_signal_data(dossier)
    return {
        "anatomy": (
            "架构 DNA、参数解剖与显存预算" if zh else "Architecture DNA, Parameter Anatomy & Memory Budget",
            "参数/字节拆分、层类型统计、1M 上下文 KV 扩展与 Wired 显存检查" if zh else "Subsystem byte breakdown, layer-type physics, 1M-ctx KV scaling & wired-limit checks",
            "MEASURED" if an.total_bytes > 0 else "EMPTY",
            "pill-teal" if an.total_bytes > 0 else "pill-slate",
        ),
        "hardware_roofline": (
            "硬件耦合、双区 Roofline 与预填充扩展" if zh else "Hardware Coupling, Dual-Regime Roofline & Chunk Scaling",
            "DRAM/SLC 屋顶线、脊点定位及 256..4096 prefill chunk 扩展上限" if zh else "DRAM/SLC ceilings, ridge arithmetic intensity & 256..4096 prefill chunk scaling",
            f"{len(an.rooflines)} HW" if an.rooflines else "NONE",
            "pill-indigo" if an.rooflines else "pill-slate",
        ),
        "moe_fanout": (
            "MoE 专家扇出与路由负载特征" if zh else "MoE Expert Fanout & Routing Load Profile",
            "投机树验证期望激活专家 E_eff(M) 与带宽惩罚倍率曲线" if zh else "Speculative verify expected distinct experts E_eff(M) & DRAM bandwidth tax curve",
            f"{len(an.fanout_curve)} PTS" if an.fanout_curve else "ROUTING",
            "pill-indigo",
        ),
        "engram_spill": (
            "Engram 查表存储与 Wired 溢出剖析" if zh else "Engram Lookup Partition & Wired-Memory Spill Analysis",
            "超大查表权重驻留预算、SSD/主机卸载判定与硬件容量缺口" if zh else "Lookup table residency budget, offload boundary & hardware wired-memory deficit",
            f"OVERFLOW {len(overflows)}" if overflows else _fmt_bytes(an.engram_bytes),
            "pill-crimson" if overflows else "pill-amber",
        ),
        "quant_forensics": (
            "量化取证、权重峰度与 QuantForge 配方" if zh else "Quantization Forensics, Weight Kurtosis & QuantForge Recipe",
            "流式 safetensors SQNR 热力矩阵与混合精度分配" if zh else "Streaming safetensors SQNR heatmap & mixed-precision recipe",
            f"{len(an.tensor_forensics)} TENSORS" if an.tensor_forensics else "PENDING",
            "pill-teal" if an.tensor_forensics else "pill-amber",
        ),
        "outlier_spotlight": (
            "异常聚焦：重尾离群张量与显存溢出告警" if zh else "Anomaly Spotlight: Heavy-Tail Outliers & Wired Overflows",
            "自动检出的高风险离群层（峰度≥25 或 Max/RMS≥12×）与硬件超限明细" if zh else "Auto-injected spotlight for extreme kurtosis/outlier layers and hardware overflow gaps",
            f"{len(outliers)} OUT / {len(overflows)} OOM",
            "pill-crimson",
        ),
        "signal_kv_route": (
            "内部信号动态、层冗余与检索头熵" if zh else "Internal Signal Dynamics, Layer Redundancy & Retrieval-Head Entropy",
            "余弦速度冗余层、注意力检索头熵与 SignalForge 方向搜索" if zh else "Layer cosine-velocity bloat, retrieval-head entropy & SignalForge steering",
            "MEASURED_LIVE" if has_live else "STATIC",
            "pill-teal" if has_live else "pill-amber",
        ),
        "spec_and_recipes": (
            "支柱前沿（KV / Route / Spec）与引擎部署配方" if zh else "Optimization Frontiers (KV / Route / Spec) & Engine Recipes",
            "已生成推理引擎可部署配置与胜出搜索参数" if zh else "Winning KV/Route/Spec configurations and emitted deployable engine recipes",
            f"{len(dossier.recipes)} RECIPES",
            "pill-indigo" if dossier.recipes else "pill-slate",
        ),
        "kf_bridge": (
            "KernelForge 交接单与诚实实验账本" if zh else "KernelForge Co-Design Handoffs & Honest Experiment Ledger",
            "算子级优化交接 YAML 与全量接收/淘汰实验审计记录" if zh else "Kernel-level YAML campaign handoffs and audited accepted/rejected experiment ledger",
            f"{len(dossier.handoffs)} SPECS",
            "pill-teal" if dossier.handoffs else "pill-slate",
        ),
        "anti_cheat_audit": (
            "5 项防作弊与证据诚实性审计表" if zh else "5-Point Verification and Anti-Cheat Audit",
            "逐项核对基线来源、物理光速边界、权重取证、KL/PPL 能力无损与冷启动复现" if zh else "Explicit evidence status separating MEASURED_LIVE, STREAMING_SAFETENSORS & UNVERIFIED_PENDING",
            "AUDIT",
            "pill-teal",
        ),
    }


def _render_toc_and_verdicts(
    dossier: FullDossier,
    included_sections: list[str],
    omitted_sections: list[str],
    zh: bool,
) -> str:
    an = dossier.anatomy
    meta = _section_meta(dossier, zh)
    toc_rows = "".join(
        f"""
        <div class="toc-row">
          <div class="toc-num">{idx:02d}</div>
          <div class="toc-text">
            <div class="toc-name">{_e(meta[key][0])}</div>
            <div class="toc-desc">{_e(meta[key][1])}</div>
          </div>
          <div><span class="pill {meta[key][3]}">{_e(meta[key][2])}</span></div>
        </div>
        """
        for idx, key in enumerate(included_sections, start=1)
    )
    omitted_html = ""
    if omitted_sections:
        om_labels = ", ".join(f"<code>{_e(k)}</code>" for k in omitted_sections)
        omitted_html = (
            f'<div class="small-note" style="margin:4pt 0 10pt 0;">'
            f'<strong>{"动态精简（本次已自动跳过无数据章节）" if zh else "Dynamic Composition (auto-omitted empty sections)"}:</strong> '
            f"{om_labels} — "
            f'{"详见末章防作弊审计卡中的 UNVERIFIED_PENDING 标注。" if zh else "tracked honestly as UNVERIFIED_PENDING in the final Audit Scorecard."}'
            f"</div>"
        )

    verdict_cards = []
    for v in an.verdicts:
        cat = v.category.lower()
        cls = f"verdict-{cat}" if cat in ("brilliance", "bloat", "bottleneck") else ""
        pill_cls = "pill-teal" if cat == "brilliance" else ("pill-amber" if cat == "bloat" else "pill-crimson")
        cat_label = {"brilliance": "STRENGTH", "bloat": "OVERHEAD", "bottleneck": "BOTTLENECK"}.get(cat, cat.upper())
        sev_cls = "pill-crimson" if v.severity in ("high", "critical") else ("pill-amber" if v.severity == "medium" else "pill-slate")
        verdict_cards.append(
            f"""
            <div class="verdict-card {cls}">
              <div class="verdict-top">
                <div class="verdict-title">
                  <span class="pill {pill_cls}">{_e(cat_label)}</span>
                  <span class="pill {sev_cls}">{_e(v.severity.upper())}</span>
                  &nbsp;{_e(v.title)}
                </div>
                <div class="verdict-metric">{_e(v.evidence_metric)}</div>
              </div>
              <div class="verdict-body">{_e(v.explanation)}</div>
              <div class="verdict-rec"><strong>{"建议" if zh else "Action"}:</strong> {_e(v.recommendation)}</div>
            </div>
            """
        )
    verdicts_html = (
        f'<div class="verdict-grid">{"".join(verdict_cards)}</div>'
        if verdict_cards
        else f'<div class="empty-note">{"尚未生成架构裁决卡片。" if zh else "No architecture verdict cards emitted for this inspection."}</div>'
    )

    return f"""
<section class="toc-page">
  <div class="chapter-head">
    <div class="chapter-kicker">CONTENTS &amp; EXECUTIVE BRIEF</div>
    <h2 class="chapter-title">{"目录与架构裁决总览" if zh else "Table of Contents & Executive Verdict Brief"}</h2>
    <p class="chapter-lead">{"按真实数据动态编排的模块化章节索引（无空占位章）与优先处理项。" if zh else "Dynamic modular index built from available evidence (no blank placeholder chapters) with Strength/Overhead/Bottleneck notes."}</p>
  </div>
  <div class="toc-list">{toc_rows}</div>
  {omitted_html}

  <h3>{"关键结构评估（优势 / 开销 / 瓶颈）" if zh else "Key Structural Findings (Strength / Overhead / Bottleneck)"}</h3>
  {verdicts_html}
</section>
"""


def _render_ch1(dossier: FullDossier, zh: bool) -> str:
    an = dossier.anatomy
    param_svg = svg_param_breakdown(
        an.param_breakdown_bytes,
        total_params=an.total_params,
        active_params_tok1=an.active_params_tok1,
        lang="zh" if zh else "en",
    )

    # Aggregate LayerPhysics by layer_type.
    by_type: dict[str, dict[str, float]] = defaultdict(
        lambda: {"count": 0, "params": 0, "bytes": 0, "flops": 0.0, "active_bytes": 0, "kv": 0}
    )
    for lp in an.layers:
        row = by_type[lp.layer_type]
        row["count"] += 1
        row["params"] += lp.params
        row["bytes"] += lp.bytes_stored
        row["flops"] += lp.active_flops_tok1
        row["active_bytes"] += lp.active_bytes_tok1
        row["kv"] += lp.kv_bytes_per_tok

    layer_rows = "".join(
        f"""
        <tr>
          <td class="mono"><strong>{_e(ltype.upper())}</strong></td>
          <td class="num">{int(agg["count"])}</td>
          <td class="num">{_e(_fmt_params(agg["params"]))}</td>
          <td class="num">{_e(_fmt_bytes(agg["bytes"]))}</td>
          <td class="num">{_e(_fmt_bytes(agg["active_bytes"]))}</td>
          <td class="num">{agg["flops"] / 1e9:.2f} GF</td>
          <td class="num">{_e(_fmt_bytes(agg["kv"]))}</td>
        </tr>
        """
        for ltype, agg in sorted(by_type.items(), key=lambda kv: -kv[1]["bytes"])
    )
    layer_table = (
        f"""
        <table>
          <thead><tr>
            <th>{"层类型" if zh else "Layer Type"}</th>
            <th class="num">{"层数" if zh else "Count"}</th>
            <th class="num">{"总参数" if zh else "Params"}</th>
            <th class="num">{"存储字节" if zh else "Stored Bytes"}</th>
            <th class="num">{"单Tok访存" if zh else "Active Bytes/tok"}</th>
            <th class="num">{"单Tok算力" if zh else "Active FLOPs/tok"}</th>
            <th class="num">{"KV/tok" if zh else "KV / tok"}</th>
          </tr></thead>
          <tbody>{layer_rows}</tbody>
        </table>
        """
        if layer_rows
        else f'<div class="empty-note">{"无逐层明细记录。" if zh else "No per-layer physics entries available."}</div>'
    )

    # KV scaling table up to 1M ctx + wired-memory check per target hardware.
    ctx_keys = sorted(
        an.kv_gb_by_ctx.keys(),
        key=lambda k: int(k) if k.isdigit() else 0,
    )
    model_gb = an.total_bytes / (1024**3)
    hw_items = list(an.hardware_specs.items())
    hw_ths = "".join(
        f'<th class="num">{_e(spec.name)}<br/><span style="font-weight:400;opacity:0.75;">wired {spec.wired_limit_gb:.0f}G</span></th>'
        for _, spec in hw_items
    )
    kv_rows = []
    for ck in ctx_keys:
        kv_gb = float(an.kv_gb_by_ctx[ck])
        total_gb = model_gb + kv_gb
        hw_cells = []
        for _, spec in hw_items:
            headroom = spec.wired_limit_gb - total_gb
            if headroom >= 0:
                hw_cells.append(
                    f'<td class="num"><span class="pill pill-teal">FIT</span> {headroom:+.1f}G</td>'
                )
            else:
                hw_cells.append(
                    f'<td class="num"><span class="pill pill-crimson">OOM</span> {headroom:+.1f}G</td>'
                )
        kv_rows.append(
            f"""
            <tr>
              <td class="mono">{_e(_fmt_ctx_label(ck))}</td>
              <td class="num">{kv_gb:.2f} GiB</td>
              <td class="num">{total_gb:.2f} GiB</td>
              {"".join(hw_cells)}
            </tr>
            """
        )
    kv_table = (
        f"""
        <table>
          <thead><tr>
            <th>{"上下文长度" if zh else "Context Length"}</th>
            <th class="num">{"KV 占用" if zh else "KV Cache"}</th>
            <th class="num">{"权重 + KV" if zh else "Model + KV"}</th>
            {hw_ths}
          </tr></thead>
          <tbody>{"".join(kv_rows)}</tbody>
        </table>
        """
        if kv_rows
        else f'<div class="empty-note">{"未提供 KV 上下文扩展表。" if zh else "No KV scaling rows available."}</div>'
    )

    warnings_html = ""
    if an.warnings:
        items = "".join(f"<li>{_e(w)}</li>" for w in an.warnings)
        warnings_html = (
            f'<div class="callout warn"><strong>{"检查告警" if zh else "Inspection Warnings"}</strong>'
            f'<ul style="margin:4pt 0 0 14pt;padding:0;">{items}</ul></div>'
        )

    return f"""
<section class="chapter">
  <div class="chapter-head">
    <div class="chapter-kicker">CHAPTER 01 · ARCHITECTURE ANATOMY</div>
    <h2 class="chapter-title">{"架构 DNA、参数/字节解剖与显存预算" if zh else "Architecture DNA, Parameter/Byte Anatomy & Memory Budget"}</h2>
    <p class="chapter-lead">{"从 checkpoint 头部零 GPU 精确还原权重分布、激活比例、层类型核算与 1M 上下文 Wired 显存边界。" if zh else "Exact zero-GPU parameter and byte accounting derived from checkpoint metadata, paired with KV scaling up to 1M context and wired-memory overflow checks."}</p>
  </div>
  <div class="figure-box">
    {param_svg}
    <div class="figure-caption">{"图 1.1：子系统字节构成与单 Token 激活参数占比。" if zh else "Figure 1.1: Persistent weight footprint partitioned by architectural subsystem alongside active tok=1 parameter share."}</div>
  </div>
  <h3>{"层类型物理核算汇总" if zh else "Layer-Type Physics Breakdown"}</h3>
  {layer_table}
  <h3>{"1M 上下文 KV Cache 扩展与 Wired 显存检查" if zh else "KV Cache Scaling (Up to 1M Context) & Wired-Memory Check"}</h3>
  {kv_table}
  {warnings_html}
</section>
"""


def _render_ch2(dossier: FullDossier, zh: bool) -> str:
    an = dossier.anatomy
    _, primary_spec, primary_rf = _pick_primary_hardware(an.hardware_specs, an.rooflines)
    hw_name = primary_spec.name if primary_spec else (primary_rf.hardware_name if primary_rf else "Target Hardware")
    comp = primary_spec.compute_tflops_bf16 if primary_spec else 100.0
    bw = primary_spec.dram_bw_gb_s if primary_spec else 1000.0
    rf_pts = _derive_roofline_points(an, primary_spec, primary_rf)

    rf_svg = svg_roofline_and_chunks(
        rf_pts,
        an.prefill_scaling,
        compute_tflops_bf16=comp,
        dram_bw_gb_s=bw,
        hardware_name=hw_name,
        lang="zh" if zh else "en",
    )

    rf_rows = []
    for key, rf in an.rooflines.items():
        spec = an.hardware_specs.get(key)
        status = (
            '<span class="pill pill-amber">MEM-BOUND</span>'
            if rf.is_memory_bound
            else '<span class="pill pill-indigo">COMPUTE</span>'
        )
        fit = (
            f'<span class="pill pill-teal">FIT ({rf.wired_headroom_gb:.1f}G)</span>'
            if rf.fits_wired
            else f'<span class="pill pill-crimson">+{rf.wired_overflow_gb:.1f}G</span>'
        )
        rf_rows.append(
            f"""
            <tr>
              <td><strong>{_e(rf.hardware_name)}</strong>{f'<div class="small-note">{_e(spec.backend)}</div>' if spec else ''}</td>
              <td class="num">{rf.model_bytes_gb:.2f} / {rf.active_bytes_gb:.2f}</td>
              <td class="num">{rf.arithmetic_intensity:.2f} / {rf.ridge_point:.1f}</td>
              <td class="num">{rf.bw_tok_s_cap:.1f}</td>
              <td class="num">{rf.compute_tok_s_cap:.1f}</td>
              <td class="num"><strong>{rf.effective_tok_s_cap:.1f}</strong></td>
              <td class="num">{rf.slc_pressure_ratio:.1f}×</td>
              <td class="num">{rf.kv_fit_ctx_tokens:,}</td>
              <td>{status}<br/>{fit}</td>
            </tr>
            """
        )
    rf_table = (
        f"""
        <table>
          <thead><tr>
            <th>{"硬件平台" if zh else "Hardware"}</th>
            <th class="num">{"总重/激活(G)" if zh else "Model/Act (G)"}</th>
            <th class="num">{"AI / 脊点" if zh else "AI / Ridge"}</th>
            <th class="num">{"带宽上限" if zh else "BW tok/s"}</th>
            <th class="num">{"算力上限" if zh else "Comp tok/s"}</th>
            <th class="num">{"有效上限" if zh else "Eff tok/s"}</th>
            <th class="num">{"SLC压力" if zh else "SLC Press."}</th>
            <th class="num">{"可装Ctx" if zh else "Max KV Ctx"}</th>
            <th>{"瓶颈 / 显存" if zh else "Regime / Fit"}</th>
          </tr></thead>
          <tbody>{"".join(rf_rows)}</tbody>
        </table>
        """
        if rf_rows
        else f'<div class="empty-note">{"未耦合硬件 Roofline 数据。" if zh else "No hardware-coupled roofline entries provided."}</div>'
    )

    chunk_rows = "".join(
        f"""
        <tr>
          <td class="num">{pt.chunk_tokens}</td>
          <td class="num">{pt.tokens_per_expert:.2f}</td>
          <td class="num">{pt.mma_tile_util_pct:.1f}%</td>
          <td class="num">{pt.dram_read_gb:.2f} GiB</td>
          <td class="num">{pt.compute_tok_s_cap:.1f}</td>
          <td class="num">{pt.bw_tok_s_cap:.1f}</td>
          <td class="num"><strong>{pt.effective_tok_s_cap:.1f}</strong></td>
        </tr>
        """
        for pt in sorted(an.prefill_scaling, key=lambda p: p.chunk_tokens)
    )
    chunk_table = (
        f"""
        <table>
          <thead><tr>
            <th class="num">{"Chunk Tokens" if zh else "Chunk Size"}</th>
            <th class="num">{"每专家Tokens" if zh else "Tok / Expert"}</th>
            <th class="num">{"MMA 利用率" if zh else "MMA Tile Util"}</th>
            <th class="num">{"DRAM 读取" if zh else "DRAM Read"}</th>
            <th class="num">{"算力墙 tok/s" if zh else "Compute Wall"}</th>
            <th class="num">{"带宽墙 tok/s" if zh else "MoE BW Wall"}</th>
            <th class="num">{"有效上限 tok/s" if zh else "Effective Cap"}</th>
          </tr></thead>
          <tbody>{chunk_rows}</tbody>
        </table>
        """
        if chunk_rows
        else f'<div class="empty-note">{"未提供 prefill chunk 扩展点。" if zh else "No prefill chunk-scaling data points provided."}</div>'
    )

    return f"""
<section class="chapter">
  <div class="chapter-head">
    <div class="chapter-kicker">CHAPTER 02 · HARDWARE COUPLING</div>
    <h2 class="chapter-title">{"硬件耦合、双区 Roofline 与预填充 Chunk 扩展" if zh else "Hardware Coupling, Dual-Regime Roofline & Prefill Chunk Scaling"}</h2>
    <p class="chapter-lead">{"结合目标加速器实测 DRAM 带宽、BF16 峰值与缓存容量评估解码与预填充双区瓶颈。" if zh else "Coupling active byte traffic and FLOPs against calibrated DRAM bandwidth, BF16 compute ceilings, and cache pressure."}</p>
  </div>
  <div class="figure-box">
    {rf_svg}
    <div class="figure-caption">{"图 2.1：左为目标硬件 log-log 屋顶线与运行工况定位；右为预填充 Chunk 从 256 到 4096 的计算墙与 MoE 带宽墙交汇。" if zh else "Figure 2.1: Left — hardware log-log Roofline locating decode and prefill regimes against the ridge point. Right — prefill chunk scaling showing compute wall vs MoE all-expert bandwidth wall."}</div>
  </div>
  <h3>{"跨平台 Roofline 对比矩阵" if zh else "Cross-Hardware Roofline Coupling Matrix"}</h3>
  {rf_table}
  <h3>{"预填充 Chunk 扩展明细表" if zh else "Prefill Chunk-Scaling Table"}</h3>
  {chunk_table}
</section>
"""


def _render_ch3(dossier: FullDossier, zh: bool) -> str:
    an = dossier.anatomy
    hm_svg = svg_quant_sqnr_heatmap(an.tensor_forensics, lang="zh" if zh else "en")

    top_outliers = sorted(an.tensor_forensics, key=lambda t: t.kurtosis, reverse=True)[:12]

    def _fmt_sq(val: float | None) -> str:
        return f"{val:.1f}" if val is not None else "—"

    outlier_rows = "".join(
        f"""
        <tr>
          <td class="mono">{_e(f"L{tf.layer_idx:02d} · {tf.role}" if tf.layer_idx is not None else tf.name)}</td>
          <td class="mono">{_e(tf.dtype)}</td>
          <td class="mono">{_e("×".join(str(d) for d in tf.shape))}</td>
          <td class="num">{tf.rms:.4g}</td>
          <td class="num"><strong style="color:{'#dc2626' if tf.kurtosis >= 25 else ('#d97706' if tf.kurtosis >= 8 else '#0f172a')};">{tf.kurtosis:.2f}</strong></td>
          <td class="num">{tf.outlier_ratio:.2f}×</td>
          <td class="num">{_fmt_sq(tf.sqnr_db_by_format.get("NVFP4", tf.sqnr_db_by_format.get("MXFP4")))}</td>
          <td class="num">{_fmt_sq(tf.sqnr_db_by_format.get("INT4_G32"))}</td>
        </tr>
        """
        for tf in top_outliers
    )
    outlier_table = (
        f"""
        <table>
          <thead><tr>
            <th>{"张量" if zh else "Tensor"}</th>
            <th>{"精度" if zh else "Dtype"}</th>
            <th>{"形状" if zh else "Shape"}</th>
            <th class="num">RMS</th>
            <th class="num">{"峰度" if zh else "Kurtosis"}</th>
            <th class="num">{"Max/RMS" if zh else "Outlier"}</th>
            <th class="num">FP4 dB</th>
            <th class="num">INT4g32 dB</th>
          </tr></thead>
          <tbody>{outlier_rows}</tbody>
        </table>
        """
        if outlier_rows
        else f'<div class="empty-note">{"尚未执行 safetensors 权重流式取证；执行 mf probe 可生成完整 SQNR 矩阵。" if zh else "Streaming safetensors forensics not yet collected. Run mf probe to populate weight kurtosis and SQNR."}</div>'
    )

    qf = dossier.frontiers.get("QuantForge") or dossier.frontiers.get("quant")
    qf_html = _render_frontier_box("QuantForge", qf, zh)

    return f"""
<section class="chapter">
  <div class="chapter-head">
    <div class="chapter-kicker">CHAPTER 03 · QUANTIZATION FORENSICS</div>
    <h2 class="chapter-title">{"量化取证、权重离群峰度与 QuantForge 混合精度配方" if zh else "Quantization Forensics, Weight Outlier Kurtosis & QuantForge Recipe"}</h2>
    <p class="chapter-lead">{"识别重尾离群权重并仿真主流低比特格式信噪比，指导混合精度保护与旋转变换。" if zh else "Heavy-tail kurtosis profiling and analytical SQNR simulation across modern low-bit formats to guide mixed-precision placement and Hadamard rotation."}</p>
  </div>
  <div class="figure-box">
    {hm_svg}
    <div class="figure-caption">{"图 3.1：逐层权重峰度条形指示与多格式解析 SQNR (dB) 热力图。" if zh else "Figure 3.1: Layer-by-layer weight kurtosis mini-bars alongside analytical quantization SQNR (dB) across target formats."}</div>
  </div>
  <h3>{"最高峰度离群张量清单（Top 12）" if zh else "Top Heavy-Tailed Outlier Tensors"}</h3>
  {outlier_table}
  <h3>{"QuantForge 混合精度优化配方" if zh else "QuantForge Mixed-Precision Frontier & Winning Recipe"}</h3>
  {qf_html}
</section>
"""


def _compact_json_preview(obj: object, max_lines: int = 24, max_list_items: int = 6) -> str:
    """Summarize large nested lists/dicts so manual PDFs stay crisp and scannable."""
    def _trim(val: object, depth: int = 0) -> object:
        if depth > 4:
            return "..."
        if isinstance(val, list):
            if len(val) > max_list_items:
                return [_trim(x, depth + 1) for x in val[:max_list_items]] + [
                    f"... ({len(val) - max_list_items} more entries in dossier.json)"
                ]
            return [_trim(x, depth + 1) for x in val]
        if isinstance(val, dict):
            items = list(val.items())
            if len(items) > 14:
                out = {str(k): _trim(v, depth + 1) for k, v in items[:14]}
                out["..."] = f"({len(items) - 14} more keys in dossier.json)"
                return out
            return {str(k): _trim(v, depth + 1) for k, v in items}
        return val

    text = json.dumps(_trim(obj), ensure_ascii=False, indent=2)
    lines = text.splitlines()
    if len(lines) > max_lines:
        return "\n".join(lines[:max_lines]) + f"\n  ... ({len(lines) - max_lines} more lines in dossier.json)"
    return text


def _render_frontier_box(label: str, fr: ParetoFrontier | None, zh: bool) -> str:
    if fr is None:
        return (
            f'<div class="empty-note">{_e(label)}: '
            + ("本次运行未包含该支柱实验数据。" if zh else "No optimization trials recorded for this pillar.")
            + "</div>"
        )
    acc = sum(1 for t in fr.trials if t.accepted)
    rej = len(fr.trials) - acc
    cfg_str = _compact_json_preview(fr.winning_config, max_lines=22) if fr.winning_config else "{}"
    return f"""
    <div class="info-card">
      <h4>{_e(label)} &nbsp;<span class="pill pill-teal">ACC {acc}</span> <span class="pill pill-crimson">REJ {rej}</span></h4>
      <p style="font-size:7.9pt;color:#334155;margin:2pt 0 4pt 0;">{_e(fr.winning_summary or ("暂无胜出摘要" if zh else "No winning summary recorded."))}</p>
      <pre>{_e(cfg_str)}</pre>
    </div>
    """


def _render_ch4(dossier: FullDossier, zh: bool) -> str:
    act = dossier.activations
    dyn_svg = svg_bloat_and_kv_entropy(
        act.layer_cosine_velocity,
        act.attention_heads,
        lang="zh" if zh else "en",
    )

    routing_rows = "".join(
        f"""
        <tr>
          <td class="mono">L{mp.layer_idx:02d}</td>
          <td class="num">{mp.num_experts}</td>
          <td class="num">{mp.top_k}</td>
          <td class="num">{mp.entropy:.3f}</td>
          <td class="num">{mp.gini:.3f}</td>
          <td class="num">{100.0 * mp.cold_expert_frac:.1f}%</td>
          <td class="num">{mp.coactivation_score:.3f}</td>
        </tr>
        """
        for mp in act.moe_routing[:16]
    )
    routing_table = (
        f"""
        <table>
          <thead><tr>
            <th>{"层" if zh else "Layer"}</th>
            <th class="num">E</th>
            <th class="num">top_k</th>
            <th class="num">{"路由熵" if zh else "Entropy"}</th>
            <th class="num">{"Gini 失衡" if zh else "Gini"}</th>
            <th class="num">{"冷专家占比" if zh else "Cold Frac"}</th>
            <th class="num">{"共激活度" if zh else "Co-act"}</th>
          </tr></thead>
          <tbody>{routing_rows}</tbody>
        </table>
        """
        if routing_rows
        else f'<div class="empty-note">{"静态模式 — 未采集 MoE 运行时路由分布。" if zh else "Static-only — no runtime MoE routing telemetry collected."}</div>'
    )

    notes_html = ""
    if act.notes:
        li = "".join(f"<li>{_e(n)}</li>" for n in act.notes)
        notes_html = f'<div class="callout"><strong>{"探测备注" if zh else "Probe Notes"} ({_e(act.probe_backend)})</strong><ul style="margin:3pt 0 0 14pt;padding:0;">{li}</ul></div>'

    kv_box = _render_frontier_box("KVForge", dossier.frontiers.get("KVForge") or dossier.frontiers.get("kv"), zh)
    sig_box = _render_frontier_box("SignalForge", dossier.frontiers.get("SignalForge") or dossier.frontiers.get("signal"), zh)
    rt_box = _render_frontier_box("RouteForge", dossier.frontiers.get("RouteForge") or dossier.frontiers.get("route"), zh)

    return f"""
<section class="chapter">
  <div class="chapter-head">
    <div class="chapter-kicker">CHAPTER 04 · INTERNAL DYNAMICS &amp; PILLARS</div>
    <h2 class="chapter-title">{"内部信号动态、层冗余与 KVForge / SignalForge / RouteForge" if zh else "Internal Signal Dynamics, Layer Redundancy, KVForge, SignalForge & RouteForge"}</h2>
    <p class="chapter-lead">{"结合激活余弦速度、注意力检索头熵与专家路由不均衡度制定压缩、方向投影与动态路由策略。" if zh else "Leveraging layer cosine-velocity, retrieval-head entropy, and MoE routing statistics to drive KV allocation, orthogonal signal control, and dynamic routing."}</p>
  </div>
  <div class="figure-box">
    {dyn_svg}
    <div class="figure-caption">{"图 4.1：层间余弦速度冗余扫描（左）与注意力检索头熵热力图（右）。静态模式将安全降级为显式提示。" if zh else "Figure 4.1: Left — layer cosine-velocity redundancy scan. Right — attention retrieval-head entropy heatmap (static-only state shown explicitly when unprobed)."}</div>
  </div>
  {notes_html}
  <h3>{"MoE 路由熵与负载均衡剖析" if zh else "MoE Routing Entropy & Load-Imbalance Profile"}</h3>
  {routing_table}
  <h3>{"KVForge · SignalForge · RouteForge 胜出配置" if zh else "KVForge, SignalForge & RouteForge Winning Frontiers"}</h3>
  <div class="card-grid-3">
    {kv_box}
    {sig_box}
    {rt_box}
  </div>
</section>
"""


def _render_ch5(dossier: FullDossier, zh: bool) -> str:
    an = dossier.anatomy
    # Infer num_experts / top_k from routing profile if available.
    n_exp = dossier.activations.moe_routing[0].num_experts if dossier.activations.moe_routing else None
    t_k = dossier.activations.moe_routing[0].top_k if dossier.activations.moe_routing else None
    fanout_svg = svg_expert_fanout(
        an.fanout_curve,
        num_experts=n_exp,
        top_k=t_k,
        lang="zh" if zh else "en",
    )

    fan_rows = "".join(
        f"""
        <tr>
          <td class="num">M={pt.draft_width}</td>
          <td class="num">{pt.expected_active_experts:.2f}</td>
          <td class="num">{pt.expert_weight_gb:.2f} GiB</td>
          <td class="num"><strong style="color:{'#0f766e' if pt.bw_penalty_ratio <= 2.2 else ('#d97706' if pt.bw_penalty_ratio <= 4.0 else '#dc2626')};">{pt.bw_penalty_ratio:.2f}×</strong></td>
        </tr>
        """
        for pt in an.fanout_curve
    )
    fan_table = (
        f"""
        <table>
          <thead><tr>
            <th class="num">{"验证树宽 M" if zh else "Draft Width M"}</th>
            <th class="num">{"期望激活专家 E_eff" if zh else "Expected E_eff"}</th>
            <th class="num">{"活跃专家权重" if zh else "Expert Weight"}</th>
            <th class="num">{"带宽惩罚倍率" if zh else "BW Penalty"}</th>
          </tr></thead>
          <tbody>{fan_rows}</tbody>
        </table>
        """
        if fan_rows
        else ""
    )

    sf_box = _render_frontier_box("SpecForge", dossier.frontiers.get("SpecForge") or dossier.frontiers.get("spec"), zh)

    target_engines = ("lumenfold", "oMLX", "splash", "mlx-serve", "Basalt")
    engine_keys = list(target_engines)
    for k in dossier.recipes:
        if not any(k.lower() == t.lower() for t in engine_keys):
            engine_keys.append(k)

    recipe_cards = []
    for eng in engine_keys:
        rec = dossier.recipes.get(eng) or next(
            (v for k, v in dossier.recipes.items() if k.lower() == eng.lower()),
            None,
        )
        if rec is None:
            recipe_cards.append(
                f"""
                <div class="recipe-card">
                  <div class="recipe-head">
                    <span class="recipe-name">{_e(eng)}</span>
                    <span class="pill pill-slate">NOT EMITTED</span>
                  </div>
                  <div class="small-note">{"本次运行未生成该引擎导出配置。" if zh else "No export recipe emitted for this engine during this run."}</div>
                </div>
                """
            )
            continue
        art_html = (
            " · ".join(f'<span class="mono">{_e(a)}</span>' for a in rec.artifacts)
            if rec.artifacts
            else ("无附加文件" if zh else "inline config")
        )
        settings_txt = _compact_json_preview(rec.settings, max_lines=26, max_list_items=5)
        recipe_cards.append(
            f"""
            <div class="recipe-card">
              <div class="recipe-head">
                <span class="recipe-name">{_e(rec.engine)} <span class="small-note mono">v{_e(rec.format_version)}</span></span>
                <span class="pill pill-teal">READY</span>
              </div>
              <div class="small-note" style="margin-bottom:3pt;"><strong>{"产物" if zh else "Artifacts"}:</strong> {art_html}</div>
              <pre class="code-block">{_e(settings_txt)}</pre>
            </div>
            """
        )

    return f"""
<section class="chapter">
  <div class="chapter-head">
    <div class="chapter-kicker">CHAPTER 05 · SPECULATIVE CO-DESIGN &amp; DEPLOYMENT</div>
    <h2 class="chapter-title">{"投机解码协同 (SpecForge)、专家扇出与引擎部署配方" if zh else "Speculative Co-Design (SpecForge), Expert Fanout & Engine Recipes"}</h2>
    <p class="chapter-lead">{"量化 MoE 树验证带来的专家扇出带宽税，并导出五款主流推理引擎的可执行部署配方。" if zh else "Quantifying speculative verify expert-fanout bandwidth penalties and emitting deployable configuration recipes across supported inference engines."}</p>
  </div>
  <div class="figure-box">
    {fanout_svg}
    <div class="figure-caption">{"图 5.1：期望激活专家数 E_eff(M)（左）及相对 M=1 的显存带宽惩罚倍率（右）。" if zh else "Figure 5.1: Left — expected active distinct experts E_eff(M). Right — DRAM bandwidth penalty multiplier relative to M=1 decode."}</div>
  </div>
  {fan_table}
  <h3>{"SpecForge 投机树协同最优解" if zh else "SpecForge Optimal Co-Design Frontier"}</h3>
  {sf_box}
  <h3>{"推理引擎可部署配方（lumenfold / oMLX / splash / mlx-serve / Basalt）" if zh else "Deployable Engine Recipes (lumenfold / oMLX / splash / mlx-serve / Basalt)"}</h3>
  <div class="card-grid-2">{"".join(recipe_cards)}</div>
</section>
"""


def _render_ch6(dossier: FullDossier, zh: bool) -> str:
    fr_list = list(dossier.frontiers.values())
    pf_svg = svg_pareto_frontiers(fr_list, lang="zh" if zh else "en")

    handoff_cards = []
    for sp in dossier.handoffs:
        shapes_txt = ", ".join(
            "{" + ", ".join(f"{k}={v}" for k, v in sh.items()) + "}" for sh in sp.shapes
        )
        acc_txt = json.dumps(sp.accuracy_contract, ensure_ascii=False)
        handoff_cards.append(
            f"""
            <div class="handoff-card">
              <div style="display:flex;justify-content:space-between;align-items:center;">
                <strong style="font-size:9.3pt;">{_e(sp.campaign_name)}</strong>
                <span>
                  <span class="pill pill-indigo">{_e(sp.target_backend)}</span>
                  <span class="pill pill-crimson">{_e(sp.bottleneck_kind)}</span>
                </span>
              </div>
              <div class="handoff-meta small-note mono">
                <span>op: <strong>{_e(sp.op_name)}</strong></span> ·
                <span>layout: {_e(sp.memory_layout)}</span> ·
                <span>shapes: {_e(shapes_txt or "—")}</span>
              </div>
              <p style="font-size:7.9pt;color:#334155;margin:2pt 0;">{_e(sp.rationale)}</p>
              <div class="small-note mono" style="margin-bottom:3pt;">accuracy_contract: {_e(acc_txt)}</div>
              <pre class="code-block">{_e(sp.campaign_yaml)}</pre>
            </div>
            """
        )
    handoffs_html = (
        "".join(handoff_cards)
        if handoff_cards
        else f'<div class="empty-note">{"本次运行未产出 KernelForge 优化交接单。" if zh else "No KernelForge campaign handoff specs attached."}</div>'
    )

    # Deduplicate ledger combining frontier trials + explicit rejected_ledger.
    seen: set[tuple[str, str]] = set()
    all_trials: list[OptimizationTrial] = []
    for fr in dossier.frontiers.values():
        for t in fr.trials:
            key = (t.pillar, t.trial_id)
            if key not in seen:
                seen.add(key)
                all_trials.append(t)
    for t in dossier.rejected_ledger:
        key = (t.pillar, t.trial_id)
        if key not in seen:
            seen.add(key)
            all_trials.append(t)

    # Show accepted winners first, then rejected/honest failures clearly marked.
    all_trials.sort(key=lambda t: (0 if t.accepted else 1, t.pillar, t.trial_id))
    ledger_rows = []
    for t in all_trials:
        badge = (
            '<span class="pill pill-teal">ACCEPTED</span>'
            if t.accepted
            else '<span class="pill pill-crimson">REJECTED</span>'
        )
        m_str = ", ".join(f"{k}={_pretty_value(v)}" for k, v in list(t.metrics.items())[:4])
        ledger_rows.append(
            f"""
            <tr>
              <td class="mono">{_e(t.pillar)}</td>
              <td class="mono">{_e(t.trial_id)}</td>
              <td>{badge}</td>
              <td class="mono" style="font-size:6.9pt;">{_e(m_str or "—")}</td>
              <td>{_e(t.reason or ("Gate passed" if t.accepted else "Rejected by gate"))}</td>
            </tr>
            """
        )
    ledger_table = (
        f"""
        <table>
          <thead><tr>
            <th>{"支柱" if zh else "Pillar"}</th>
            <th>{"实验 ID" if zh else "Trial ID"}</th>
            <th>{"裁决" if zh else "Status"}</th>
            <th>{"核心指标" if zh else "Metrics"}</th>
            <th>{"门禁原因 / 说明" if zh else "Gate Rationale"}</th>
          </tr></thead>
          <tbody>{"".join(ledger_rows)}</tbody>
        </table>
        """
        if ledger_rows
        else f'<div class="empty-note">{"尚未记录任何接收或淘汰实验。" if zh else "No accepted or rejected trials recorded in ledger."}</div>'
    )

    return f"""
<section class="chapter">
  <div class="chapter-head">
    <div class="chapter-kicker">CHAPTER 06 · KERNELFORGE &amp; HONEST LEDGER</div>
    <h2 class="chapter-title">{"KernelForge 算子协同交接与诚实实验账本" if zh else "KernelForge Co-Design Handoffs & Honest Accepted/Rejected Ledger"}</h2>
    <p class="chapter-lead">{"将模型级瓶颈转化为算子级 KernelForge 战役配置，并完整披露全部接收与被拒实验。" if zh else "Actionable KernelForge campaign YAML handoffs translating model bottlenecks into kernel work, paired with the complete accepted and rejected experiment audit log."}</p>
  </div>
  <div class="figure-box">
    {pf_svg}
    <div class="figure-caption">{"图 6.1：多模块优化结果汇总及非支配 Pareto 前沿包络。" if zh else "Figure 6.1: Optimization module summary scorecard alongside the non-dominated Pareto envelope."}</div>
  </div>
  <h3>{"KernelForge 算子优化交接单" if zh else "KernelForge Co-Design Handoff Campaigns"}</h3>
  {handoffs_html}
  <h3>{"诚实接收 / 淘汰实验总账" if zh else "Honest Accepted & Rejected Experiment Ledger"}</h3>
  {ledger_table}
</section>
"""


def _renumber_chapter(section_html: str, ch_num: int) -> str:
    return re.sub(
        r"CHAPTER\s+\d+(?=\s*·)",
        f"CHAPTER {ch_num:02d}",
        section_html,
        count=1,
    )


def _render_moe_fanout(dossier: FullDossier, ch_num: int, zh: bool) -> str:
    an = dossier.anatomy
    act = dossier.activations
    n_exp = act.moe_routing[0].num_experts if act.moe_routing else None
    t_k = act.moe_routing[0].top_k if act.moe_routing else None
    fanout_svg = svg_expert_fanout(
        an.fanout_curve,
        num_experts=n_exp,
        top_k=t_k,
        lang="zh" if zh else "en",
    )
    fan_rows = "".join(
        f"""
        <tr>
          <td class="num">M={pt.draft_width}</td>
          <td class="num">{pt.expected_active_experts:.2f}</td>
          <td class="num">{pt.expert_weight_gb:.2f} GiB</td>
          <td class="num"><strong style="color:{'#0f766e' if pt.bw_penalty_ratio <= 2.2 else ('#d97706' if pt.bw_penalty_ratio <= 4.0 else '#dc2626')};">{pt.bw_penalty_ratio:.2f}×</strong></td>
        </tr>
        """
        for pt in an.fanout_curve
    )
    fan_table = (
        f"""
        <table>
          <thead><tr>
            <th class="num">{"验证树宽 M" if zh else "Draft Width M"}</th>
            <th class="num">{"期望激活专家 E_eff" if zh else "Expected E_eff"}</th>
            <th class="num">{"活跃专家权重" if zh else "Expert Weight"}</th>
            <th class="num">{"带宽惩罚倍率" if zh else "BW Penalty"}</th>
          </tr></thead>
          <tbody>{fan_rows}</tbody>
        </table>
        """
        if fan_rows
        else ""
    )
    routing_rows = "".join(
        f"""
        <tr>
          <td class="mono">L{mp.layer_idx:02d}</td>
          <td class="num">{mp.num_experts}</td>
          <td class="num">{mp.top_k}</td>
          <td class="num">{mp.entropy:.3f}</td>
          <td class="num">{mp.gini:.3f}</td>
          <td class="num">{100.0 * mp.cold_expert_frac:.1f}%</td>
          <td class="num">{mp.coactivation_score:.3f}</td>
        </tr>
        """
        for mp in act.moe_routing[:16]
    )
    routing_block = (
        f"""
        <h3>{"MoE 路由熵与负载均衡剖析" if zh else "MoE Routing Entropy & Load-Imbalance Profile"}</h3>
        <table>
          <thead><tr>
            <th>{"层" if zh else "Layer"}</th>
            <th class="num">E</th>
            <th class="num">top_k</th>
            <th class="num">{"路由熵" if zh else "Entropy"}</th>
            <th class="num">{"Gini 失衡" if zh else "Gini"}</th>
            <th class="num">{"冷专家占比" if zh else "Cold Frac"}</th>
            <th class="num">{"共激活度" if zh else "Co-act"}</th>
          </tr></thead>
          <tbody>{routing_rows}</tbody>
        </table>
        """
        if routing_rows
        else ""
    )
    return f"""
<section class="chapter">
  <div class="chapter-head">
    <div class="chapter-kicker">CHAPTER {ch_num:02d} · MOE FANOUT &amp; ROUTING</div>
    <h2 class="chapter-title">{"MoE 专家扇出与带宽惩罚分析" if zh else "MoE Expert Fanout & Bandwidth Tax Analysis"}</h2>
    <p class="chapter-lead">{"量化多 Token 投机验证对稀疏专家权重的扇出读取放大效应，给出最优树宽边界。" if zh else "Quantifying speculative verify fanout amplification over sparse expert partitions to bound draft-tree width."}</p>
  </div>
  <div class="figure-box">
    {fanout_svg}
    <div class="figure-caption">{"图：期望激活专家数 E_eff(M) 与相对 M=1 的显存带宽惩罚倍率。" if zh else "Figure: Expected active distinct experts E_eff(M) and DRAM bandwidth penalty multiplier relative to M=1 decode."}</div>
  </div>
  {fan_table}
  {routing_block}
</section>
"""


def _render_engram_spill(dossier: FullDossier, ch_num: int, zh: bool) -> str:
    an = dossier.anatomy
    engram_pct = (100.0 * an.engram_bytes / an.total_bytes) if an.total_bytes > 0 else 0.0
    non_engram_bytes = max(0, an.total_bytes - an.engram_bytes)
    hw_rows = []
    for key, rf in an.rooflines.items():
        spec = an.hardware_specs.get(key)
        wired = spec.wired_limit_gb if spec else 0.0
        fits_no_engram = (non_engram_bytes / (1024**3)) <= wired if wired > 0 else False
        pill = (
            '<span class="pill pill-teal">FITS</span>'
            if rf.fits_wired
            else f'<span class="pill pill-crimson">OVERFLOW +{rf.wired_overflow_gb:.2f}G</span>'
        )
        offload_txt = (
            ("卸载 Engram 后核心权重可常驻" if zh else "Core weights fit if Engram offloaded")
            if (not rf.fits_wired and an.engram_bytes > 0 and fits_no_engram)
            else (
                ("无需卸载" if zh else "Full residency OK")
                if rf.fits_wired
                else ("即使卸载 Engram 仍需量化或切分" if zh else "Requires quantization/sharding even after offload")
            )
        )
        hw_rows.append(
            f"""
            <tr>
              <td><strong>{_e(rf.hardware_name)}</strong></td>
              <td class="num">{wired:.1f} GiB</td>
              <td class="num">{rf.model_bytes_gb:.2f} GiB</td>
              <td class="num">{non_engram_bytes / (1024**3):.2f} GiB</td>
              <td>{pill}</td>
              <td>{_e(offload_txt)}</td>
            </tr>
            """
        )
    table_html = (
        f"""
        <table>
          <thead><tr>
            <th>{"硬件平台" if zh else "Hardware"}</th>
            <th class="num">{"Wired 上限" if zh else "Wired Limit"}</th>
            <th class="num">{"全量权重" if zh else "Total Weights"}</th>
            <th class="num">{"不含 Engram" if zh else "Non-Engram"}</th>
            <th>{"驻留状态" if zh else "Residency"}</th>
            <th>{"卸载/压缩判定" if zh else "Offload Verdict"}</th>
          </tr></thead>
          <tbody>{"".join(hw_rows)}</tbody>
        </table>
        """
        if hw_rows
        else ""
    )
    return f"""
<section class="chapter">
  <div class="chapter-head">
    <div class="chapter-kicker">CHAPTER {ch_num:02d} · ENGRAM &amp; WIRED SPILL</div>
    <h2 class="chapter-title">{"Engram 查表存储与 Wired 显存溢出分析" if zh else "Engram Lookup Partition & Wired-Memory Spill Analysis"}</h2>
    <p class="chapter-lead">{"拆分冷查表权重与活跃推理主干，评估统一内存驻留边界及磁盘/主机卸载触发条件。" if zh else "Separating lookup-table partitions from active transformer weights to pinpoint wired-memory residency and spill triggers."}</p>
  </div>
  <div class="dna-grid">
    <div class="dna-card amber">
      <div class="dna-k">{"Engram 查表体积" if zh else "Engram Footprint"}</div>
      <div class="dna-v">{_e(_fmt_bytes(an.engram_bytes))}</div>
      <div class="dna-sub">{engram_pct:.1f}% of stored checkpoint</div>
    </div>
    <div class="dna-card teal">
      <div class="dna-k">{"非 Engram 主干" if zh else "Non-Engram Core"}</div>
      <div class="dna-v">{_e(_fmt_bytes(non_engram_bytes))}</div>
      <div class="dna-sub">{100.0 - engram_pct:.1f}% active compute trunk</div>
    </div>
    <div class="dna-card">
      <div class="dna-k">{"全量存储体积" if zh else "Total Stored"}</div>
      <div class="dna-v">{_e(_fmt_bytes(an.total_bytes))}</div>
      <div class="dna-sub">{len(an.rooflines)} hardware profile(s) checked</div>
    </div>
  </div>
  {table_html}
</section>
"""


def _render_outlier_spotlight(dossier: FullDossier, ch_num: int, zh: bool) -> str:
    outliers, overflows = _detect_anomalies(dossier)
    out_rows = "".join(
        f"""
        <tr>
          <td class="mono">{_e(f"L{tf.layer_idx:02d} · {tf.role}" if tf.layer_idx is not None else tf.name)}</td>
          <td class="mono">{_e(tf.dtype)}</td>
          <td class="num"><strong style="color:#dc2626;">{tf.kurtosis:,.1f}</strong></td>
          <td class="num"><strong style="color:#b91c1c;">{tf.outlier_ratio:.1f}×</strong></td>
          <td class="num">{tf.rms:.4g}</td>
          <td class="num">{tf.max_abs:.4g}</td>
          <td>{"建议保留 FP8/BF16 或启用 Hadamard 旋转" if zh else "Preserve FP8/BF16 or apply Hadamard rotation"}</td>
        </tr>
        """
        for tf in outliers[:16]
    )
    out_block = (
        f"""
        <h3>{"极端重尾离群张量（峰度 ≥ 25 或 Max/RMS ≥ 12×）" if zh else "Extreme Heavy-Tail Outlier Tensors (Kurtosis ≥ 25 or Max/RMS ≥ 12×)"}</h3>
        <table>
          <thead><tr>
            <th>{"张量" if zh else "Tensor"}</th>
            <th>{"精度" if zh else "Dtype"}</th>
            <th class="num">{"峰度" if zh else "Kurtosis"}</th>
            <th class="num">{"Max/RMS" if zh else "Outlier"}</th>
            <th class="num">RMS</th>
            <th class="num">Max|x|</th>
            <th>{"保护建议" if zh else "Mitigation"}</th>
          </tr></thead>
          <tbody>{out_rows}</tbody>
        </table>
        """
        if out_rows
        else f'<div class="empty-note">{"未检出极端重尾离群张量。" if zh else "No extreme outlier tensors crossed threshold."}</div>'
    )
    ov_rows = "".join(
        f"""
        <tr>
          <td><strong>{_e(rf.hardware_name)}</strong></td>
          <td class="num">{rf.model_bytes_gb:.2f} GiB</td>
          <td class="num">{(spec.wired_limit_gb if spec else 0.0):.1f} GiB</td>
          <td class="num"><span class="pill pill-crimson">+{rf.wired_overflow_gb:.2f} GiB</span></td>
          <td>{"无法完整常驻，需混合精度压缩或分表卸载" if zh else "Exceeds wired cap; compress or offload cold shards"}</td>
        </tr>
        """
        for _, spec, rf in overflows
    )
    ov_block = (
        f"""
        <h3>{"硬件 Wired 显存超限告警" if zh else "Hardware Wired-Memory Overflow Alerts"}</h3>
        <table>
          <thead><tr>
            <th>{"硬件平台" if zh else "Hardware"}</th>
            <th class="num">{"模型体积" if zh else "Model Footprint"}</th>
            <th class="num">{"Wired 上限" if zh else "Wired Limit"}</th>
            <th class="num">{"超限量" if zh else "Overflow"}</th>
            <th>{"处置建议" if zh else "Action"}</th>
          </tr></thead>
          <tbody>{ov_rows}</tbody>
        </table>
        """
        if ov_rows
        else ""
    )
    return f"""
<section class="chapter">
  <div class="chapter-head">
    <div class="chapter-kicker">CHAPTER {ch_num:02d} · ANOMALY SPOTLIGHT</div>
    <h2 class="chapter-title">{"异常聚焦：重尾离群与显存超限" if zh else "Anomaly Spotlight: Extreme Outliers & Wired Overflows"}</h2>
    <p class="chapter-lead">{"本节由数据异常探测器自动注入，高亮最易在低比特量化或部署中引发崩塌的敏感张量与内存缺口。" if zh else "Auto-injected when heavy-tail outliers or wired-memory overflows are detected, spotlighting failure-prone layers and capacity deficits."}</p>
  </div>
  {out_block}
  {ov_block}
</section>
"""


def _render_spec_and_recipes(
    dossier: FullDossier,
    ch_num: int,
    zh: bool,
    *,
    show_unemitted: bool = False,
) -> str:
    fr_boxes = []
    for label in ("KVForge", "RouteForge", "SpecForge"):
        fr = dossier.frontiers.get(label) or dossier.frontiers.get(label.lower())
        if fr is not None or show_unemitted:
            fr_boxes.append(_render_frontier_box(label, fr, zh))
    grid_cls = "card-grid-3" if len(fr_boxes) >= 3 else ("card-grid-2" if len(fr_boxes) == 2 else "verdict-grid")
    frontiers_html = f'<div class="{grid_cls}">{"".join(fr_boxes)}</div>' if fr_boxes else ""

    known_engines = ("lumenfold", "oMLX", "splash", "mlx-serve", "Basalt")
    emitted_cards = []
    unemitted: list[str] = []
    if show_unemitted:
        keys = list(known_engines)
        for k in dossier.recipes:
            if not any(k.lower() == t.lower() for t in keys):
                keys.append(k)
    else:
        keys = list(dossier.recipes.keys())

    for eng in keys:
        rec = dossier.recipes.get(eng) or next(
            (v for k, v in dossier.recipes.items() if k.lower() == eng.lower()),
            None,
        )
        if rec is None:
            unemitted.append(eng)
            if show_unemitted:
                emitted_cards.append(
                    f"""
                    <div class="recipe-card">
                      <div class="recipe-head">
                        <span class="recipe-name">{_e(eng)}</span>
                        <span class="pill pill-slate">NOT EMITTED</span>
                      </div>
                      <div class="small-note">{"本次运行未生成该引擎导出配置。" if zh else "No export recipe emitted for this engine during this run."}</div>
                    </div>
                    """
                )
            continue
        art_html = (
            " · ".join(f'<span class="mono">{_e(a)}</span>' for a in rec.artifacts)
            if rec.artifacts
            else ("无附加文件" if zh else "inline config")
        )
        settings_txt = _compact_json_preview(rec.settings, max_lines=22, max_list_items=5)
        emitted_cards.append(
            f"""
            <div class="recipe-card">
              <div class="recipe-head">
                <span class="recipe-name">{_e(rec.engine)} <span class="small-note mono">v{_e(rec.format_version)}</span></span>
                <span class="pill pill-teal">READY</span>
              </div>
              <div class="small-note" style="margin-bottom:3pt;"><strong>{"产物" if zh else "Artifacts"}:</strong> {art_html}</div>
              <pre class="code-block">{_e(settings_txt)}</pre>
            </div>
            """
        )
    for eng in known_engines:
        if not show_unemitted and not any(k.lower() == eng.lower() for k in dossier.recipes):
            unemitted.append(eng)
    unemitted_note = (
        f'<div class="small-note" style="margin-top:4pt;">{"未导出引擎（本次未生成配置）" if zh else "Supported exporters not emitted in this run"}: {_e(" · ".join(unemitted))}</div>'
        if (unemitted and not show_unemitted)
        else ""
    )
    recipes_html = (
        f'<div class="card-grid-2">{"".join(emitted_cards)}</div>{unemitted_note}'
        if emitted_cards
        else f'<div class="empty-note">{"本次未导出任何引擎配方。" if zh else "No engine recipes emitted in this run."}</div>{unemitted_note}'
    )
    return f"""
<section class="chapter">
  <div class="chapter-head">
    <div class="chapter-kicker">CHAPTER {ch_num:02d} · FRONTIERS &amp; ENGINE RECIPES</div>
    <h2 class="chapter-title">{"优化支柱前沿与推理引擎可部署配方" if zh else "Optimization Frontiers & Deployable Engine Recipes"}</h2>
    <p class="chapter-lead">{"汇总 KVForge、RouteForge、SpecForge 的胜出前沿配置，并输出可落地的推理引擎参数。" if zh else "Consolidating winning KVForge, RouteForge, and SpecForge frontiers alongside emitted inference engine configs."}</p>
  </div>
  {f'<h3>{"优化支柱胜出前沿" if zh else "Winning Pillar Frontiers"}</h3>{frontiers_html}' if frontiers_html else ''}
  <h3>{"推理引擎可部署配方" if zh else "Deployable Engine Recipes"}</h3>
  {recipes_html}
</section>
"""


def _render_anti_cheat_audit(
    dossier: FullDossier,
    omitted_sections: list[str],
    ch_num: int,
    zh: bool,
) -> str:
    an = dossier.anatomy
    act = dossier.activations
    has_weights = len(an.tensor_forensics) > 0
    has_live_act = act.probe_backend not in ("", "none") and _has_live_signal_data(dossier)
    total_trials = sum(len(fr.trials) for fr in dossier.frontiers.values())
    accepted_trials = sum(sum(1 for t in fr.trials if t.accepted) for fr in dossier.frontiers.values())
    rejected_trials = total_trials - accepted_trials
    _, overflows = _detect_anomalies(dossier)
    max_ridge = max((rf.ridge_point for rf in an.rooflines.values()), default=None)

    def _badge(status: str) -> str:
        cls = {
            "MEASURED_LIVE": "pill-teal",
            "STREAMING_SAFETENSORS": "pill-indigo",
            "UNVERIFIED_PENDING": "pill-amber",
        }.get(status, "pill-slate")
        return f'<span class="pill {cls}">{_e(status)}</span>'

    rows = [
        (
            "1. Baseline Provenance" if not zh else "1. 基线来源与证据层级",
            "MEASURED_LIVE" if has_live_act else "STREAMING_SAFETENSORS" if has_weights else "UNVERIFIED_PENDING",
            (
                f"Model headers & {len(an.layers)} layer records parsed directly; probe_backend={act.probe_backend}. "
                + ("Live upstream engine serving baseline NOT attached." if not has_live_act else "Live activation probe attached.")
            )
            if not zh
            else (
                f"直接解析模型头与 {len(an.layers)} 层结构；probe_backend={act.probe_backend}。"
                + ("尚未挂载上游引擎实测基线 JSON。" if not has_live_act else "已挂载运行时激活探针。")
            ),
        ),
        (
            "2. Timing & Roofline SOL" if not zh else "2. 计时口径与物理光速校核",
            "STREAMING_SAFETENSORS" if an.rooflines else "UNVERIFIED_PENDING",
            (
                f"Analytical roofline caps bounded by calibrated DRAM BW & BF16 FLOPS across {len(an.rooflines)} target(s)"
                + (f" (max ridge={max_ridge:.1f} F/B, {len(overflows)} wired overflow(s))." if max_ridge else ".")
                + " No >100% SOL speedups claimed."
            )
            if not zh
            else (
                f"基于 {len(an.rooflines)} 个硬件剖面的实测 DRAM 带宽与 BF16 算力计算理论上限"
                + (f"（最高脊点 {max_ridge:.1f} F/B，{len(overflows)} 处 Wired 超限）。" if max_ridge else "。")
                + "未宣称任何超物理光速（>100% SOL）数值。"
            ),
        ),
        (
            "3. Weight & Outlier Fidelity" if not zh else "3. 流式权重与离群取证完整性",
            "STREAMING_SAFETENSORS" if has_weights else "UNVERIFIED_PENDING",
            (
                f"{len(an.tensor_forensics)} tensor(s) streamed from safetensors with exact kurtosis/SQNR; "
                f"{len(dossier.handoffs)} KernelForge handoff spec(s)."
            )
            if not zh
            else (
                f"零 OOM 流式扫描 safetensors 张量 {len(an.tensor_forensics)} 个（峰度/SQNR 实算）；"
                f"生成 {len(dossier.handoffs)} 份 KernelForge 交接单。"
            ),
        ),
        (
            "4. KL / PPL / Long-Ctx Parity" if not zh else "4. 智商无损验证（KL / PPL / 长上下文）",
            "MEASURED_LIVE" if has_live_act else "UNVERIFIED_PENDING",
            (
                "Live activation telemetry present; verify downstream KL/PPL/needle on target serving engine before release."
                if has_live_act
                else "No live KL divergence, perplexity (PPL), or 32K/128K needle evaluation attached yet. Do NOT treat offline recipes as proven lossless!"
            )
            if not zh
            else (
                "已采集实时激活遥测；上线前仍须在目标推理引擎完成 KL/PPL/长上下文召回实测。"
                if has_live_act
                else "尚未附带实机 KL 散度、困惑度（PPL）或 32K/128K 大海捞针评测结果。离线配方严禁宣称“已证实无损”！"
            ),
        ),
        (
            "5. Cold-Start Reproducibility" if not zh else "5. 跨机冷启动可复现性",
            "UNVERIFIED_PENDING",
            (
                f"Search ledger tracks {accepted_trials} accepted / {rejected_trials} rejected trial(s) across "
                f"{len(dossier.frontiers)} pillar(s) (honestly retains 0/N failures). Cross-machine serving replay pending."
            )
            if not zh
            else (
                f"实验账本完整保留 {len(dossier.frontiers)} 个支柱的 {accepted_trials} 条接收 / {rejected_trials} 条淘汰记录（含 0/N 失败）；"
                "跨机冷启动端到端复测待补。"
            ),
        ),
    ]
    trs = "".join(
        f"""
        <tr>
          <td><strong>{_e(q)}</strong></td>
          <td>{_badge(st)}</td>
          <td>{_e(detail)}</td>
        </tr>
        """
        for q, st, detail in rows
    )
    omit_note = ""
    if omitted_sections:
        omit_note = (
            f'<div class="callout warn"><strong>{"动态跳过章说明" if zh else "Auto-Omitted Empty Sections"}:</strong> '
            f'{"以下章节因本次缺乏实测数据已被自动省略（避免空占位）" if zh else "Omitted automatically to eliminate blank placeholder pages"}: '
            f'<code>{_e(", ".join(omitted_sections))}</code>.</div>'
        )
    return f"""
<section class="chapter">
  <div class="chapter-head">
    <div class="chapter-kicker">CHAPTER {ch_num:02d} · ANTI-REWARD-HACKING AUDIT</div>
    <h2 class="chapter-title">{"5 项防作弊与证据诚实性审计表" if zh else "5-Point Verification and Anti-Cheat Audit"}</h2>
    <p class="chapter-lead">{"强制区分实测遥测（MEASURED_LIVE）、权重流式取证（STREAMING_SAFETENSORS）与待验证项（UNVERIFIED_PENDING）。" if zh else "Strict provenance labeling separating MEASURED_LIVE, STREAMING_SAFETENSORS, and UNVERIFIED_PENDING evidence."}</p>
  </div>
  <table>
    <thead><tr>
      <th style="width:28%;">{"审计维度" if zh else "Audit Point"}</th>
      <th style="width:22%;">{"证据等级" if zh else "Evidence Tier"}</th>
      <th>{"诚实审计结论" if zh else "Honest Audit Status & Gaps"}</th>
    </tr></thead>
    <tbody>{trs}</tbody>
  </table>
  {omit_note}
</section>
"""


def render_manual_html(
    dossier: FullDossier | Mapping[str, Any],
    *,
    lang: str = "en",
    title: str | None = None,
    edition: str = "Reference Edition",
    sections: str = "auto",
) -> str:
    """Render a self-contained dynamic modular HTML5 + CSS Paged Media reference manual."""
    model = dossier if isinstance(dossier, FullDossier) else FullDossier.model_validate(dossier)
    zh = lang.lower().startswith("zh")
    html_lang = "zh-CN" if zh else "en"
    manual_title = title or (
        f"{model.anatomy.model_id} 技术解剖与优化参考手册"
        if zh
        else f"{model.anatomy.model_id} — Architecture & Optimization Manual"
    )
    running_title = manual_title.replace('"', "'")
    included, omitted = resolve_sections(model, sections=sections)
    show_all = (sections or "auto").strip().lower() == "all"

    rendered_sections: list[str] = []
    for idx, key in enumerate(included, start=1):
        if key == "anatomy":
            rendered_sections.append(_renumber_chapter(_render_ch1(model, zh), idx))
        elif key == "hardware_roofline":
            rendered_sections.append(_renumber_chapter(_render_ch2(model, zh), idx))
        elif key == "moe_fanout":
            rendered_sections.append(_render_moe_fanout(model, idx, zh))
        elif key == "engram_spill":
            rendered_sections.append(_render_engram_spill(model, idx, zh))
        elif key == "quant_forensics":
            rendered_sections.append(_renumber_chapter(_render_ch3(model, zh), idx))
        elif key == "outlier_spotlight":
            rendered_sections.append(_render_outlier_spotlight(model, idx, zh))
        elif key == "signal_kv_route":
            rendered_sections.append(_renumber_chapter(_render_ch4(model, zh), idx))
        elif key == "spec_and_recipes":
            rendered_sections.append(_render_spec_and_recipes(model, idx, zh, show_unemitted=show_all))
        elif key == "kf_bridge":
            rendered_sections.append(_renumber_chapter(_render_ch6(model, zh), idx))
        elif key == "anti_cheat_audit":
            rendered_sections.append(_render_anti_cheat_audit(model, omitted, idx, zh))

    body = "".join(
        (
            _render_cover(model, manual_title, edition, zh),
            _render_toc_and_verdicts(model, included, omitted, zh),
            *rendered_sections,
        )
    )
    return (
        f'<!DOCTYPE html>\n<html lang="{html_lang}">\n<head>\n'
        f'<meta charset="utf-8"/>\n'
        f'<meta name="viewport" content="width=device-width, initial-scale=1"/>\n'
        f"<title>{_e(manual_title)}</title>\n"
        f"<style>{_css(running_title, zh)}</style>\n"
        f"</head>\n<body>\n{body}\n</body>\n</html>\n"
    )


def render_manual_pdf(
    dossier: FullDossier | Mapping[str, Any],
    out_pdf: str | Path,
    *,
    out_html: str | Path | None = None,
    lang: str = "en",
    title: str | None = None,
    edition: str = "Reference Edition",
    sections: str = "auto",
    chrome_path: str | Path | None = None,
    timeout_s: float = 120.0,
) -> tuple[Path, Path]:
    """Render the dynamic modular HTML5 manual and print it to PDF via headless Chrome.

    Returns ``(pdf_path, html_path)``. Always writes the self-contained HTML artifact
    before launching Chrome and verifies the resulting PDF begins with ``%PDF-``.
    """
    pdf_path = Path(out_pdf).resolve()
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    html_path = (
        Path(out_html).resolve()
        if out_html is not None
        else pdf_path.with_suffix(".html")
    )
    html_path.parent.mkdir(parents=True, exist_ok=True)

    html_doc = render_manual_html(dossier, lang=lang, title=title, edition=edition, sections=sections)
    html_path.write_text(html_doc, encoding="utf-8")

    browser = find_chrome_binary(chrome_path)
    if not browser:
        raise RuntimeError(
            f"Headless Chrome/Chromium binary not found; HTML manual saved to {html_path}. "
            "Install Google Chrome or Chromium, or pass chrome_path explicitly."
        )

    cmd = [
        browser,
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
    ]
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        cmd.append("--no-sandbox")
    cmd.append(html_path.as_uri())

    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Headless Chrome PDF export failed (rc={proc.returncode}): {proc.stderr.strip()}"
        )
    if not pdf_path.is_file():
        raise RuntimeError(f"Headless Chrome exited cleanly but PDF was not created: {pdf_path}")
    header = pdf_path.read_bytes()[:5]
    if header != b"%PDF-":
        raise RuntimeError(f"Output file is not a valid PDF (header={header!r}): {pdf_path}")
    return pdf_path, html_path
