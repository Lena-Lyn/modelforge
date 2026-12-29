#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate real formula-driven SVG and PNG figures for ModelForge READMEs."""

from __future__ import annotations

import argparse
import html
import json
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from modelforge.config import PRESET_HARDWARE
from modelforge.forges.spec_forge import expected_active_experts

REPO_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = REPO_ROOT / "docs" / "assets"
FONT_SANS = '"PingFang SC", "Helvetica Neue", Helvetica, Arial, sans-serif'
FONT_MONO = '"SF Mono", Menlo, Monaco, Consolas, monospace'


def _esc(val: object) -> str:
    return html.escape(str(val), quote=True)


def _find_chrome() -> Path:
    for name in ("google-chrome", "chromium", "chromium-browser"):
        found = shutil.which(name)
        if found:
            return Path(found)
    for fixed in (
        Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
        Path("/Applications/Chromium.app/Contents/MacOS/Chromium"),
        Path("/usr/bin/google-chrome"),
        Path("/usr/bin/chromium"),
    ):
        if fixed.is_file():
            return fixed
    raise RuntimeError("Chrome/Chromium binary not found; cannot rasterize SVG to PNG.")


def _svg_to_png(svg_path: Path, png_path: Path, width: int, height: int) -> None:
    chrome = _find_chrome()
    html_doc = (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<style>html,body{margin:0;padding:0;background:#ffffff;overflow:hidden;}"
        f"svg{{display:block;width:{width}px;height:{height}px;}}</style></head>"
        f"<body>{svg_path.read_text(encoding='utf-8')}</body></html>"
    )
    with tempfile.TemporaryDirectory(prefix="mf_asset_") as td:
        hp = Path(td) / "fig.html"
        hp.write_text(html_doc, encoding="utf-8")
        cmd = [
            str(chrome),
            "--headless=new",
            "--disable-gpu",
            f"--window-size={width},{height}",
            "--force-device-scale-factor=2",
            f"--user-data-dir={td}/profile",
            f"--screenshot={png_path}",
            hp.as_uri(),
        ]
        if hasattr(os, "geteuid") and os.geteuid() == 0:
            cmd.insert(1, "--no-sandbox")
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=60)
        if proc.returncode != 0 or not png_path.is_file():
            raise RuntimeError(f"Chrome screenshot failed for {svg_path.name}: {proc.stderr}")


def _build_architecture_svg() -> tuple[str, int, int]:
    w, h = 1120, 390
    boxes = [
        (36, 112, 185, 114, "#0f172a", "#f8fafc", "1. Inspect", ["config.json +", "safetensors headers", "0 GPU memory used"]),
        (256, 112, 185, 114, "#0f766e", "#f0fdfa", "2. Probe", ["CPU shard streaming:", "RMS, kurtosis, SQNR", "Optional mlx/torch/http"]),
        (476, 112, 200, 114, "#1d4ed8", "#eff6ff", "3. Search Modules", ["Quantization · KV cache", "Activation steering · Routing", "Speculative draft width"]),
        (711, 112, 185, 114, "#b45309", "#fffbeb", "4. Verify (mf verify)", ["Header match check", "Proxy vs live separation", "Math/JSON/needle/loop"]),
        (931, 112, 152, 114, "#0f766e", "#f0fdfa", "5. Export", ["Engine recipes", "KernelForge YAML", "Dynamic PDF report"]),
    ]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" style="background:#ffffff;font-family:{FONT_SANS};">',
        f'<rect x="1" y="1" width="{w-2}" height="{h-2}" rx="12" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>',
        '<text x="36" y="46" font-size="22" font-weight="700" fill="#0f172a">ModelForge Workflow: Inspection, Search, Verification, and Export</text>',
        '<text x="36" y="72" font-size="13" fill="#475569">Offline analytical estimates are labeled separately from live measurements and cannot pass live verification checks.</text>',
    ]
    for x, y, bw, bh, stroke, fill, title, lines in boxes:
        parts.append(f'<rect x="{x}" y="{y}" width="{bw}" height="{bh}" rx="8" fill="{fill}" stroke="{stroke}" stroke-width="2"/>')
        parts.append(f'<rect x="{x}" y="{y}" width="{bw}" height="32" rx="7" fill="{stroke}"/>')
        parts.append(f'<rect x="{x}" y="{y+20}" width="{bw}" height="12" fill="{stroke}"/>')
        parts.append(f'<text x="{x + bw/2}" y="{y+21}" text-anchor="middle" font-size="13" font-weight="700" fill="#ffffff">{_esc(title)}</text>')
        for i, ln in enumerate(lines):
            parts.append(f'<text x="{x + bw/2}" y="{y + 57 + i * 19}" text-anchor="middle" font-size="12" fill="#1e293b">{_esc(ln)}</text>')
    for x1, x2 in ((221, 256), (441, 476), (676, 711), (896, 931)):
        parts.append(f'<line x1="{x1}" y1="169" x2="{x2-8}" y2="169" stroke="#334155" stroke-width="2.2"/>')
        parts.append(f'<polygon points="{x2},169 {x2-10},163 {x2-10},175" fill="#334155"/>')

    notes = [
        (
            36,
            268,
            512,
            86,
            "Offline Analytical Mode (No Running Server)",
            "Computes exact byte budgets, roofline bounds, and proxy scores",
            "(estimated_kl_proxy, estimated_recall_proxy) before GPU deployment.",
        ),
        (
            572,
            268,
            512,
            86,
            "Live Measured Mode (With Running Endpoint / Evaluator)",
            "Runs streaming inference with zero truncation: deterministic math,",
            "JSON schema, repetition loops, refusals, and nonce needle recall.",
        ),
    ]
    for x, y, bw, bh, title, l1, l2 in notes:
        parts.append(f'<rect x="{x}" y="{y}" width="{bw}" height="{bh}" rx="8" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.5"/>')
        parts.append(f'<text x="{x+16}" y="{y+26}" font-size="12.5" font-weight="700" fill="#0f172a">{_esc(title)}</text>')
        parts.append(f'<text x="{x+16}" y="{y+49}" font-size="11.5" fill="#475569">{_esc(l1)}</text>')
        parts.append(f'<text x="{x+16}" y="{y+67}" font-size="11.5" fill="#475569">{_esc(l2)}</text>')
    parts.append("</svg>")
    return "\n".join(parts), w, h


def _build_roofline_and_fanout_svg() -> tuple[str, int, int]:
    w, h = 1120, 430
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" style="background:#ffffff;font-family:{FONT_SANS};">',
        f'<rect x="1" y="1" width="{w-2}" height="{h-2}" rx="12" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.5"/>',
        '<text x="36" y="42" font-size="20" font-weight="700" fill="#0f172a">Analytical Roofline &amp; MoE Speculative Fanout (Exact Formulas)</text>',
        '<text x="36" y="64" font-size="12.5" fill="#475569">Computed directly from modelforge.config.PRESET_HARDWARE and expected_active_experts(E, k, M) = E * (1 - (1 - k/E)^M).</text>',
    ]

    # Left: Log-log Roofline comparing RTX 5090 SM120 vs M3 Ultra 80c
    lx, ly, lw, lh = 56, 108, 470, 260
    parts.append(f'<text x="{lx}" y="{ly-14}" font-size="13.5" font-weight="700" fill="#0f172a">BF16 Decode/Prefill Roofline (Log-Log)</text>')
    parts.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" fill="#f8fafc" stroke="#e2e8f0"/>')
    ai_min, ai_max = 0.5, 512.0
    tf_min, tf_max = 0.5, 512.0
    def rx_px(ai: float) -> float:
        return lx + 44 + (math.log10(ai) - math.log10(ai_min)) / (math.log10(ai_max) - math.log10(ai_min)) * (lw - 64)
    def ry_px(tf: float) -> float:
        return ly + lh - 30 - (math.log10(tf) - math.log10(tf_min)) / (math.log10(tf_max) - math.log10(tf_min)) * (lh - 48)
    for tick in (1, 4, 16, 64, 256):
        tx = rx_px(tick)
        parts.append(f'<line x1="{tx:.1f}" y1="{ly+12}" x2="{tx:.1f}" y2="{ly+lh-30}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{tx:.1f}" y="{ly+lh-12}" text-anchor="middle" font-size="9.5" fill="#64748b" font-family="{FONT_MONO}">{tick}</text>')
    for tick in (1, 10, 100):
        ty = ry_px(tick)
        parts.append(f'<line x1="{lx+44}" y1="{ty:.1f}" x2="{lx+lw-16}" y2="{ty:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{lx+38}" y="{ty+4:.1f}" text-anchor="end" font-size="9.5" fill="#64748b" font-family="{FONT_MONO}">{tick}</text>')
    ais = [ai_min * ((ai_max / ai_min) ** (i / 60.0)) for i in range(61)]
    for key, color, _lbl in (("rtx5090_sm120", "#1d4ed8", "RTX 5090"), ("m3_ultra_80c", "#0f766e", "M3 Ultra")):
        hw = PRESET_HARDWARE[key]
        pts = [(rx_px(a), ry_px(max(tf_min, min(hw.compute_tflops_bf16, a * hw.dram_bw_gb_s / 1000.0)))) for a in ais]
        d = " ".join(f"{'M' if i==0 else 'L'} {px:.1f} {py:.1f}" for i, (px, py) in enumerate(pts))
        parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2.5"/>')
        ridge = hw.compute_tflops_bf16 * 1000.0 / hw.dram_bw_gb_s
        parts.append(f'<circle cx="{rx_px(ridge):.1f}" cy="{ry_px(hw.compute_tflops_bf16):.1f}" r="4.2" fill="{color}"/>')
        if key == "m3_ultra_80c":
            parts.append(f'<text x="{rx_px(ridge)+8:.1f}" y="{ry_px(hw.compute_tflops_bf16)+18:.1f}" text-anchor="start" font-size="10" font-weight="700" fill="{color}" font-family="{FONT_MONO}">ridge {ridge:.1f}</text>')
        else:
            parts.append(f'<text x="{rx_px(ridge)-6:.1f}" y="{ry_px(hw.compute_tflops_bf16)-10:.1f}" text-anchor="end" font-size="10" font-weight="700" fill="{color}" font-family="{FONT_MONO}">ridge {ridge:.1f}</text>')
    parts.append(f'<text x="{lx+lw/2}" y="{ly+lh+20}" text-anchor="middle" font-size="10.5" fill="#475569">Arithmetic Intensity (FLOP / Byte) — BF16 Compute vs DRAM BW</text>')
    parts.append(f'<rect x="{lx+54}" y="{ly+18}" width="12" height="3" fill="#1d4ed8"/><text x="{lx+72}" y="{ly+23}" font-size="10.5" fill="#334155">rtx5090_sm120 (datasheet)</text>')
    parts.append(f'<rect x="{lx+54}" y="{ly+35}" width="12" height="3" fill="#0f766e"/><text x="{lx+72}" y="{ly+40}" font-size="10.5" fill="#334155">m3_ultra_80c (measured DRAM)</text>')

    # Right: MoE Expert Fanout Penalty E_eff(M) / k
    rx, ry, rw, rh = 585, 108, 490, 260
    parts.append(f'<text x="{rx}" y="{ry-14}" font-size="13.5" font-weight="700" fill="#0f172a">MoE Speculative Verify Bandwidth Multiplier (E_eff(M) / k)</text>')
    parts.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" fill="#f8fafc" stroke="#e2e8f0"/>')
    ms = [1, 2, 3, 4, 6, 8, 12, 16]
    max_mult = 16.5
    def fx(idx: int) -> float:
        return rx + 48 + (idx / (len(ms) - 1)) * (rw - 72)
    def fy(val: float) -> float:
        return ry + rh - 30 - (val / max_mult) * (rh - 50)
    for tick in (0, 4, 8, 12, 16):
        ty = fy(tick)
        parts.append(f'<line x1="{rx+44}" y1="{ty:.1f}" x2="{rx+rw-16}" y2="{ty:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{rx+38}" y="{ty+4:.1f}" text-anchor="end" font-size="9.5" fill="#64748b" font-family="{FONT_MONO}">{tick}x</text>')
    for i, m in enumerate(ms):
        parts.append(f'<text x="{fx(i):.1f}" y="{ry+rh-12}" text-anchor="middle" font-size="9.5" fill="#64748b" font-family="{FONT_MONO}">M={m}</text>')
    for e_cnt, top_k, col, lbl, x_off, y_off in (
        (384, 6, "#dc2626", "E=384, k=6", -6, -12),
        (128, 8, "#d97706", "E=128, k=8", -6, 20),
        (64, 8, "#0f766e", "E=64, k=8", -6, 22),
    ):
        coords = [(fx(i), fy(expected_active_experts(e_cnt, top_k, m) / top_k)) for i, m in enumerate(ms)]
        d = " ".join(f"{'M' if i==0 else 'L'} {cx:.1f} {cy:.1f}" for i, (cx, cy) in enumerate(coords))
        parts.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="2.4"/>')
        for cx, cy in coords:
            parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.2" fill="{col}"/>')
        lx_end, ly_end = coords[-1]
        val_end = expected_active_experts(e_cnt, top_k, ms[-1]) / top_k
        parts.append(
            f'<rect x="{lx_end - 116:.1f}" y="{ly_end + y_off - 11:.1f}" width="114" height="15" rx="3" fill="#ffffff" fill-opacity="0.88"/>'
            f'<text x="{lx_end + x_off:.1f}" y="{ly_end + y_off:.1f}" text-anchor="end" font-size="10" font-weight="700" fill="{col}" font-family="{FONT_MONO}">{lbl}: {val_end:.1f}x</text>'
        )
    parts.append(f'<text x="{rx+rw/2}" y="{ry+lh+20}" text-anchor="middle" font-size="10.5" fill="#475569">Draft Verify Width M (independent uniform routing lower-bound intuition)</text>')
    parts.append(f'<text x="36" y="{h-16}" font-size="11" fill="#64748b">Reference formula plots for open MoE geometries; real routing skew lowers effective fanout and must be measured with live probes.</text>')
    parts.append("</svg>")
    return "\n".join(parts), w, h


def _build_verification_workflow_svg() -> tuple[str, int, int]:
    w, h = 1120, 340
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" style="background:#ffffff;font-family:{FONT_SANS};">',
        f'<rect x="1" y="1" width="{w-2}" height="{h-2}" rx="12" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.5"/>',
        '<text x="36" y="44" font-size="20" font-weight="700" fill="#0f172a">Verification Boundary: Offline Proxy Estimates vs Live Checks</text>',
        '<text x="36" y="68" font-size="12.5" fill="#475569">mf verify fails any dossier where an offline_analytical trial reports live metric keys (kl_delta or needle_recall).</text>',
    ]
    cols = [
        (36, 96, 505, 206, "#d97706", "#fffbeb", "offline_analytical (Planning Only)", [
            "Metric keys: estimated_kl_proxy, estimated_recall_proxy",
            "Gate message: 'offline_analytical_candidate (NOT verified)'",
            "Requires: checkpoint headers / safetensors files only",
            "Does NOT prove: lossless accuracy, PPL, KL, or needle recall",
            "Flagged by mf verify if live keys appear in JSON",
        ]),
        (578, 96, 505, 206, "#0f766e", "#f0fdfa", "live_measured (mf verify --endpoint ... --require-live)", [
            "Metric keys: kl_delta, needle_recall, math_ok, json_valid",
            "Gate message: 'live_verified: all zero-regression gates passed'",
            "Checks: 2x temperature=0.0 determinism, strict JSON schema",
            "Checks: randomized-nonce needle recall + decoy rejection",
            "Checks: n-gram repetition loop, refusal, top-5 logprob entropy",
        ]),
    ]
    for x, y, bw, bh, stroke, fill, title, items in cols:
        parts.append(f'<rect x="{x}" y="{y}" width="{bw}" height="{bh}" rx="9" fill="{fill}" stroke="{stroke}" stroke-width="2"/>')
        parts.append(f'<rect x="{x}" y="{y}" width="{bw}" height="36" rx="8" fill="{stroke}"/>')
        parts.append(f'<rect x="{x}" y="{y+22}" width="{bw}" height="14" fill="{stroke}"/>')
        parts.append(f'<text x="{x+18}" y="{y+23}" font-size="13.5" font-weight="700" fill="#ffffff">{_esc(title)}</text>')
        for i, item in enumerate(items):
            parts.append(f'<text x="{x+20}" y="{y+64 + i*28}" font-size="12.5" fill="#1e293b">• {_esc(item)}</text>')
    parts.append("</svg>")
    return "\n".join(parts), w, h


def _build_live_mlx_results_svg() -> tuple[str, int, int]:
    """Plot real Apple M3 Ultra live MLX benchmark JSONs (KV, mixed 3/4-bit quant, cosine velocity)."""
    data_dir = REPO_ROOT / "reports" / "local" / "muse_glimmer_15"
    kv2k = json.loads((data_dir / "live_mlx_kv.json").read_text(encoding="utf-8"))
    kv4k = json.loads((data_dir / "live_mlx_kv_4k.json").read_text(encoding="utf-8"))
    qres = json.loads((data_dir / "live_mlx_quant.json").read_text(encoding="utf-8"))
    sres = json.loads((data_dir / "live_mlx_signal.json").read_text(encoding="utf-8"))

    w, h = 1120, 440
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" style="background:#ffffff;font-family:{FONT_SANS};">',
        f'<rect x="1" y="1" width="{w-2}" height="{h-2}" rx="12" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.5"/>',
        '<text x="36" y="40" font-size="20" font-weight="700" fill="#0f172a">Live Apple M3 Ultra MLX Results (30B Hybrid SWA+Global Model, 52 Layers)</text>',
        '<text x="36" y="62" font-size="12.2" fill="#475569">Measured via mf kv / mf quant / mf signal --live-mlx with mx.eval synchronization and strict ZeroRegressionGate.</text>',
    ]

    # Panel 1: Heterogeneous KV Cache (13 global layers quantized, 39 RotatingKVCache kept BF16)
    p1x, p1y, p1w, p1h = 36, 98, 330, 278
    parts.append(f'<text x="{p1x}" y="{p1y-12}" font-size="13" font-weight="700" fill="#0f172a">1. Global KV Quant (13 Global, 39 BF16 SWA)</text>')
    parts.append(f'<rect x="{p1x}" y="{p1y}" width="{p1w}" height="{p1h}" rx="6" fill="#f8fafc" stroke="#e2e8f0"/>')
    kv4_map = {int(t["kv_bits"]): t for t in kv4k["trials"]}
    kv_rows = [
        ("BF16 (base)", 0.0, 1.0, 1.0, 1.0, kv2k["baseline"]["decode_tok_s"], "#64748b", "BASE"),
    ]
    for t in kv2k["trials"]:
        b = int(t["kv_bits"])
        hit4 = kv4_map.get(b, {}).get("needle_recall", 0.0)
        ok = (float(t["kl_delta"]) <= 0.05) and (float(t["needle_recall"]) >= 0.95) and (float(hit4) >= 0.95)
        kv_rows.append((
            f"INT{b} g64",
            float(t["kl_delta"]),
            float(t["perplexity_ratio"]),
            float(t["needle_recall"]),
            float(hit4),
            float(t["decode_tok_s"]),
            "#0f766e" if ok else "#d97706",
            "PASS" if ok else "4K MISS",
        ))
    for i, (lbl, kl, pplr, h2, h4, tps, col, badge) in enumerate(kv_rows):
        ry = p1y + 20 + i * 82
        parts.append(f'<rect x="{p1x+12}" y="{ry}" width="{p1w-24}" height="70" rx="6" fill="#ffffff" stroke="{col}" stroke-width="1.6"/>')
        parts.append(f'<text x="{p1x+24}" y="{ry+22}" font-size="12.5" font-weight="700" fill="#0f172a">{_esc(lbl)}</text>')
        parts.append(f'<rect x="{p1x+p1w-96}" y="{ry+9}" width="72" height="19" rx="4" fill="{col}"/>')
        parts.append(f'<text x="{p1x+p1w-60}" y="{ry+22}" text-anchor="middle" font-size="10" font-weight="700" fill="#ffffff">{_esc(badge)}</text>')
        parts.append(f'<text x="{p1x+24}" y="{ry+43}" font-size="10.8" fill="#334155" font-family="{FONT_MONO}">KL={kl:.4f}  PPLx={pplr:.4f}  {tps:.1f} t/s</text>')
        parts.append(f'<text x="{p1x+24}" y="{ry+60}" font-size="10.8" fill="#475569" font-family="{FONT_MONO}">2K needle={int(h2)}/1   4K needle={int(h4)}/1</text>')

    # Panel 2: Weight Re-Quantization (4-bit base vs uniform_3bit vs mixed_3_4)
    p2x, p2y, p2w, p2h = 388, 98, 330, 278
    parts.append(f'<text x="{p2x}" y="{p2y-12}" font-size="13" font-weight="700" fill="#0f172a">2. Weight Quant (KL &amp; Gate vs 4-bit Base)</text>')
    parts.append(f'<rect x="{p2x}" y="{p2y}" width="{p2w}" height="{p2h}" rx="6" fill="#f8fafc" stroke="#e2e8f0"/>')
    q_rows = [
        ("4-bit base", 0.0, 1.0, float(qres["baseline"]["memory_gb"]), float(qres["baseline"]["decode_tok_s"]), "#64748b", "BASE"),
    ]
    for t in qres["trials"]:
        q_rows.append((
            str(t["scheme"]),
            float(t["kl_delta"]),
            float(t["perplexity_ratio"]),
            float(t["memory_gb"]),
            float(t["decode_tok_s"]),
            "#dc2626" if float(t["kl_delta"]) > 0.05 else "#0f766e",
            "REJECT" if float(t["kl_delta"]) > 0.05 else "PASS",
        ))
    max_kl = 0.25
    for i, (lbl, kl, pplr, gb, tps, col, badge) in enumerate(q_rows):
        ry = p2y + 20 + i * 82
        parts.append(f'<rect x="{p2x+12}" y="{ry}" width="{p2w-24}" height="70" rx="6" fill="#ffffff" stroke="{col}" stroke-width="1.6"/>')
        parts.append(f'<text x="{p2x+24}" y="{ry+22}" font-size="12" font-weight="700" fill="#0f172a">{_esc(lbl)}</text>')
        parts.append(f'<rect x="{p2x+p2w-88}" y="{ry+9}" width="64" height="19" rx="4" fill="{col}"/>')
        parts.append(f'<text x="{p2x+p2w-56}" y="{ry+22}" text-anchor="middle" font-size="10" font-weight="700" fill="#ffffff">{_esc(badge)}</text>')
        parts.append(f'<text x="{p2x+24}" y="{ry+42}" font-size="10.6" fill="#334155" font-family="{FONT_MONO}">{gb:.2f} GiB  {tps:.1f} t/s  PPLx={pplr:.3f}</text>')
        bx, bw = p2x + 24, p2w - 128
        parts.append(f'<rect x="{bx}" y="{ry+52}" width="{bw}" height="8" rx="4" fill="#e2e8f0"/>')
        fill_w = min(bw, (kl / max_kl) * bw)
        if fill_w > 0:
            parts.append(f'<rect x="{bx}" y="{ry+52}" width="{fill_w:.1f}" height="8" rx="4" fill="{col}"/>')
        gate_x = bx + (0.05 / max_kl) * bw
        parts.append(f'<line x1="{gate_x:.1f}" y1="{ry+49}" x2="{gate_x:.1f}" y2="{ry+63}" stroke="#0f172a" stroke-width="1.5"/>')
        parts.append(f'<text x="{bx+bw+8}" y="{ry+60}" font-size="10" fill="#334155" font-family="{FONT_MONO}">KL={kl:.3f}</text>')

    # Panel 3: Masked Per-Layer Cosine Velocity & Separation Score (52 layers)
    p3x, p3y, p3w, p3h = 740, 98, 344, 278
    parts.append(f'<text x="{p3x}" y="{p3y-12}" font-size="13" font-weight="700" fill="#0f172a">3. Layer Cosine Velocity (Causal+SWA Mask)</text>')
    parts.append(f'<rect x="{p3x}" y="{p3y}" width="{p3w}" height="{p3h}" rx="6" fill="#f8fafc" stroke="#e2e8f0"/>')
    vels = [float(v) for v in sres["layer_cosine_velocities"]]
    seps = [float(v) for v in sres["separation_scores"]]
    gx, gy, gw, gh = p3x + 38, p3y + 24, p3w - 58, p3h - 62
    max_v = max(vels) * 1.1
    def vx(idx: int, n: int) -> float:
        return gx + (idx / max(n - 1, 1)) * gw
    def vy(val: float, hi: float) -> float:
        return gy + gh - (val / max(hi, 1e-6)) * gh
    for tick in (0.0, 0.2, 0.4, 0.6, 0.8):
        ty = vy(tick, max_v)
        parts.append(f'<line x1="{gx}" y1="{ty:.1f}" x2="{gx+gw}" y2="{ty:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{gx-6}" y="{ty+3:.1f}" text-anchor="end" font-size="9" fill="#64748b" font-family="{FONT_MONO}">{tick:.1f}</text>')
    for tick in (0, 10, 20, 30, 40, 50):
        tx = vx(tick, len(vels))
        parts.append(f'<text x="{tx:.1f}" y="{gy+gh+14}" text-anchor="middle" font-size="9" fill="#64748b" font-family="{FONT_MONO}">L{tick}</text>')
    vd = " ".join(f"{'M' if i==0 else 'L'} {vx(i, len(vels)):.1f} {vy(v, max_v):.1f}" for i, v in enumerate(vels))
    parts.append(f'<path d="{vd}" fill="none" stroke="#1d4ed8" stroke-width="2.1"/>')
    sd = " ".join(f"{'M' if i==0 else 'L'} {vx(i, len(seps)):.1f} {vy(s, max(seps)*1.12):.1f}" for i, s in enumerate(seps))
    parts.append(f'<path d="{sd}" fill="none" stroke="#0f766e" stroke-width="1.6" stroke-dasharray="4 3"/>')
    min_i = vels.index(min(vels))
    parts.append(f'<circle cx="{vx(min_i, len(vels)):.1f}" cy="{vy(vels[min_i], max_v):.1f}" r="3.5" fill="#d97706"/>')
    parts.append(f'<text x="{vx(min_i, len(vels))+6:.1f}" y="{vy(vels[min_i], max_v)+13:.1f}" font-size="9.5" font-weight="700" fill="#b45309" font-family="{FONT_MONO}">min L{min_i}={vels[min_i]:.3f}</text>')
    peak_s = seps.index(max(seps))
    parts.append(f'<circle cx="{vx(peak_s, len(seps)):.1f}" cy="{vy(seps[peak_s], max(seps)*1.12):.1f}" r="3.5" fill="#0f766e"/>')
    parts.append(f'<text x="{vx(peak_s, len(seps))+6:.1f}" y="{vy(seps[peak_s], max(seps)*1.12)-4:.1f}" font-size="9.5" font-weight="700" fill="#0f766e" font-family="{FONT_MONO}">sep L{peak_s}={seps[peak_s]:.1f}</text>')
    parts.append(f'<rect x="{gx+8}" y="{gy+4}" width="12" height="3" fill="#1d4ed8"/><text x="{gx+24}" y="{gy+9}" font-size="9.5" fill="#334155">1 - cos(h_l, h_l+1)</text>')
    parts.append(f'<line x1="{gx+146}" y1="{gy+5.5}" x2="{gx+158}" y2="{gy+5.5}" stroke="#0f766e" stroke-width="1.8" stroke-dasharray="3 2"/><text x="{gx+163}" y="{gy+9}" font-size="9.5" fill="#334155">separation (norm.)</text>')
    parts.append(f'<text x="{p3x+p3w/2}" y="{p3y+p3h-10}" text-anchor="middle" font-size="9.8" fill="#475569" font-family="{FONT_MONO}">Gram-Schmidt max|dot| = {float(sres["orthogonality_max_dot"]):.1e}</text>')

    parts.append(
        f'<text x="36" y="{h-18}" font-size="11" fill="#64748b">'
        'Black vertical line in Panel 2 marks max_kl_delta = 0.05 gate. Both 3-bit candidates are honestly rejected despite +10.2% to +12.4% speed.'
        '</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts), w, h


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate ModelForge README SVG/PNG figures.")
    parser.add_argument("--out-dir", type=Path, default=ASSETS_DIR)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for stem, builder in (
        ("architecture", _build_architecture_svg),
        ("roofline_and_fanout", _build_roofline_and_fanout_svg),
        ("verification_workflow", _build_verification_workflow_svg),
        ("live_mlx_results", _build_live_mlx_results_svg),
    ):
        svg_text, w, h = builder()
        svg_path = args.out_dir / f"{stem}.svg"
        png_path = args.out_dir / f"{stem}.png"
        svg_path.write_text(svg_text, encoding="utf-8")
        _svg_to_png(svg_path, png_path, w, h)
        print(f"wrote {svg_path.name} and {png_path.name} ({w}x{h})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
