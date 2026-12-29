# SPDX-FileCopyrightText: Copyright (c) 2026 ModelForge Contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-Python crisp vector SVG scientific chart generators for ModelForge manuals.

Every chart is self-contained XML with escaped text labels, explicit typography,
a colorblind-safe technical palette, and collision-resistant layout designed for
both screen viewing and headless Chrome CSS Paged Media PDF rendering.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any
from xml.sax.saxutils import escape

# Colorblind-safe technical palette.
INK = "#0f172a"
INK_SOFT = "#334155"
MUTED = "#64748b"
GRID = "#e2e8f0"
PANEL_BG = "#f8fafc"
WHITE = "#ffffff"
INDIGO = "#2563eb"
INDIGO_DARK = "#1d4ed8"
TEAL = "#0d9488"
TEAL_DARK = "#0f766e"
AMBER = "#d97706"
CRIMSON = "#dc2626"
VIOLET = "#7c3aed"
SLATE_BAR = "#475569"

FONT_SANS = (
    "'PingFang SC', 'Hiragino Sans GB', 'Helvetica Neue', Helvetica, Arial, sans-serif"
)
FONT_MONO = "'SF Mono', Menlo, Consolas, monospace"

_CATEGORY_ORDER = ("dense", "moe", "engram", "attention", "head", "draft", "other")
_CATEGORY_COLORS = {
    "dense": INDIGO,
    "moe": TEAL,
    "engram": AMBER,
    "attention": VIOLET,
    "head": SLATE_BAR,
    "draft": CRIMSON,
    "other": "#94a3b8",
}
_CATEGORY_LABELS = {
    "en": {
        "dense": "Dense MLP / Norm",
        "moe": "MoE (Routed + Shared)",
        "engram": "Engram / N-Gram Tables",
        "attention": "Attention / GDN / MLA",
        "head": "Embed & LM Head",
        "draft": "Draft / MTP Head",
        "other": "Other / Misc",
    },
    "zh": {
        "dense": "稠密 MLP / 归一化",
        "moe": "MoE 专家（路由+共享）",
        "engram": "Engram / N-Gram 查表",
        "attention": "注意力 / GDN / MLA",
        "head": "词嵌入与 LM Head",
        "draft": "Draft / MTP 投机头",
        "other": "其他张量",
    },
}

_CANONICAL_QUANT_FORMATS = (
    "FP8_E4M3",
    "MXFP4",
    "NVFP4",
    "INT4_G64",
    "INT4_G32",
    "INT3_G32",
    "INT2_G32",
)
_QUANT_SHORT_LABELS = {
    "FP8_E4M3": "FP8",
    "FP8": "FP8",
    "MXFP4": "MXFP4",
    "NVFP4": "NVFP4",
    "INT4_G64": "INT4 g64",
    "INT4_G32": "INT4 g32",
    "INT3_G32": "INT3 g32",
    "INT2_G32": "INT2 g32",
    "BF16": "BF16",
}


def _esc(text: Any) -> str:
    """Escape text safely for XML element bodies and attributes."""
    return escape(str(text), {'"': "&quot;", "'": "&apos;"})


def _get_field(obj: Any, key: str, default: Any = None) -> Any:
    """Read a field from either a Mapping or an attribute-bearing model."""
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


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


def _fmt_params(n: float | None) -> str:
    if n is None or n <= 0:
        return "—"
    if n >= 1e12:
        return f"{n / 1e12:.2f}T"
    if n >= 1e9:
        return f"{n / 1e9:.2f}B"
    if n >= 1e6:
        return f"{n / 1e6:.1f}M"
    return f"{n:,.0f}"


def _fmt_num(val: float) -> str:
    abs_v = abs(val)
    if abs_v >= 10000:
        return f"{val:,.0f}"
    if abs_v >= 1000:
        return f"{val:,.0f}"
    if abs_v >= 100:
        return f"{val:.0f}"
    if abs_v >= 10:
        return f"{val:.1f}"
    if abs_v >= 1:
        return f"{val:.2f}"
    if abs_v == 0:
        return "0"
    return f"{val:.2g}"


def _short_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[: max(1, max_chars - 1)] + "…"


def _svg_open(
    width: int,
    height: int,
    title: str,
    desc: str,
    *,
    defs: str = "",
) -> str:
    defs_block = f"<defs>{defs}</defs>" if defs else ""
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="100%" role="img" style="font-family:{FONT_SANS};background:{WHITE};'
        f'display:block;">'
        f"<title>{_esc(title)}</title>"
        f"<desc>{_esc(desc)}</desc>"
        f"{defs_block}"
        f'<rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" '
        f'rx="8" fill="{WHITE}" stroke="{GRID}" stroke-width="1"/>'
    )


def _header(x: float, y: float, title: str, subtitle: str = "", badge: str = "", width: float = 920) -> str:
    parts = [
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="14" font-weight="700" fill="{INK}">'
        f"{_esc(title)}</text>"
    ]
    if subtitle:
        parts.append(
            f'<text x="{x:.1f}" y="{y + 16:.1f}" font-size="10.5" fill="{MUTED}">'
            f"{_esc(subtitle)}</text>"
        )
    if badge:
        bw = max(68.0, len(badge) * 6.3 + 18.0)
        bx = x + width - bw
        parts.append(
            f'<rect x="{bx:.1f}" y="{y - 12:.1f}" width="{bw:.1f}" height="20" '
            f'rx="10" fill="{PANEL_BG}" stroke="{GRID}" stroke-width="1"/>'
            f'<text x="{bx + bw / 2:.1f}" y="{y + 1.5:.1f}" text-anchor="middle" '
            f'font-family="{FONT_MONO}" font-size="9.5" font-weight="600" fill="{INK_SOFT}">'
            f"{_esc(badge)}</text>"
        )
    return "".join(parts)


def _empty_panel(
    x: float,
    y: float,
    w: float,
    h: float,
    heading: str,
    detail: str,
) -> str:
    return (
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="6" '
        f'fill="{PANEL_BG}" stroke="{GRID}" stroke-dasharray="4 3" stroke-width="1"/>'
        f'<text x="{x + w / 2:.1f}" y="{y + h / 2 - 6:.1f}" text-anchor="middle" '
        f'font-size="12" font-weight="600" fill="{INK_SOFT}">{_esc(heading)}</text>'
        f'<text x="{x + w / 2:.1f}" y="{y + h / 2 + 12:.1f}" text-anchor="middle" '
        f'font-size="10" fill="{MUTED}">{_esc(detail)}</text>'
    )


def _nice_ticks(vmin: float, vmax: float, count: int = 5) -> list[float]:
    if not math.isfinite(vmin) or not math.isfinite(vmax):
        return [0.0, 1.0]
    if vmax <= vmin:
        return [vmin, vmin + 1.0]
    span = vmax - vmin
    raw_step = span / max(1, count - 1)
    mag = 10 ** math.floor(math.log10(raw_step))
    norm = raw_step / mag
    if norm <= 1.0:
        step = 1.0 * mag
    elif norm <= 2.0:
        step = 2.0 * mag
    elif norm <= 2.5:
        step = 2.5 * mag
    elif norm <= 5.0:
        step = 5.0 * mag
    else:
        step = 10.0 * mag
    start = math.floor(vmin / step) * step
    ticks: list[float] = []
    cur = start
    while cur <= vmax + step * 0.51 and len(ticks) <= count + 3:
        if cur >= vmin - step * 0.01:
            ticks.append(round(cur, 10))
        cur += step
    if not ticks:
        ticks = [vmin, vmax]
    return ticks


def _log_ticks(vmin: float, vmax: float) -> list[float]:
    lo = math.floor(math.log10(max(vmin, 1e-6)))
    hi = math.ceil(math.log10(max(vmax, vmin * 1.1, 1e-5)))
    return [10.0**p for p in range(lo, hi + 1)]


def _normalize_bucket(raw_key: str) -> str:
    k = raw_key.lower()
    if any(tok in k for tok in ("engram", "ngram", "n-gram", "lookup")):
        return "engram"
    if any(tok in k for tok in ("draft", "mtp", "dflash", "spec")):
        return "draft"
    if any(tok in k for tok in ("moe", "expert", "router", "routed")):
        return "moe"
    if any(tok in k for tok in ("attn", "attention", "gdn", "mla", "swa", "linear", "qkv", "kv")):
        return "attention"
    if any(tok in k for tok in ("embed", "head", "lm_head", "vocab", "vision", "vit")):
        return "head"
    if any(tok in k for tok in ("dense", "mlp", "ffn", "norm", "shared_mlp", "backbone")):
        return "dense"
    return "other"


def _sqnr_color(sqnr_db: float) -> tuple[str, str]:
    """Return (fill_hex, text_hex) for quantization SQNR in dB."""
    if not math.isfinite(sqnr_db):
        return (PANEL_BG, MUTED)
    if sqnr_db >= 36.0:
        return ("#1e40af", WHITE)
    if sqnr_db >= 30.0:
        return ("#2563eb", WHITE)
    if sqnr_db >= 25.0:
        return ("#0d9488", WHITE)
    if sqnr_db >= 20.0:
        return ("#5eead4", INK)
    if sqnr_db >= 16.0:
        return ("#fde68a", INK)
    if sqnr_db >= 12.0:
        return ("#f59e0b", INK)
    if sqnr_db >= 8.0:
        return ("#f87171", INK)
    return (CRIMSON, WHITE)


def _place_annotations(
    pts: Sequence[tuple[float, float, str, str]],
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
) -> list[tuple[float, float, str, str, str]]:
    """Assign collision-resistant text offsets (lx, ly, anchor, label, color) for scatter dots."""
    placed_boxes: list[tuple[float, float, float, float]] = []
    out: list[tuple[float, float, str, str, str]] = []
    candidates = [
        (9.0, -9.0, "start"),
        (9.0, 13.0, "start"),
        (-9.0, -9.0, "end"),
        (-9.0, 13.0, "end"),
        (0.0, -14.0, "middle"),
        (0.0, 20.0, "middle"),
        (12.0, 3.0, "start"),
        (-12.0, 3.0, "end"),
    ]
    for px, py, label, color in pts:
        est_w = max(36.0, len(label) * 5.8)
        est_h = 13.0
        best = (px + 8.0, py - 8.0, "start")
        best_cost = float("inf")
        for dx, dy, anchor in candidates:
            lx = px + dx
            ly = py + dy
            if anchor == "start":
                x0, x1 = lx, lx + est_w
            elif anchor == "end":
                x0, x1 = lx - est_w, lx
            else:
                x0, x1 = lx - est_w / 2, lx + est_w / 2
            y0, y1 = ly - est_h + 2, ly + 2
            cost = 0.0
            if x0 < xmin + 2:
                cost += (xmin + 2 - x0) * 5.0
            if x1 > xmax - 2:
                cost += (x1 - (xmax - 2)) * 5.0
            if y0 < ymin + 2:
                cost += (ymin + 2 - y0) * 5.0
            if y1 > ymax - 2:
                cost += (y1 - (ymax - 2)) * 5.0
            for bx0, by0, bx1, by1 in placed_boxes:
                ox = max(0.0, min(x1, bx1) - max(x0, bx0))
                oy = max(0.0, min(y1, by1) - max(y0, by0))
                if ox > 0 and oy > 0:
                    cost += ox * oy * 2.0 + 40.0
            for qx, qy, _, _ in pts:
                if x0 - 4 <= qx <= x1 + 4 and y0 - 4 <= qy <= y1 + 4:
                    cost += 25.0
            if cost < best_cost:
                best_cost = cost
                best = (lx, ly, anchor)
        lx, ly, anchor = best
        if anchor == "start":
            placed_boxes.append((lx, ly - est_h + 2, lx + est_w, ly + 2))
        elif anchor == "end":
            placed_boxes.append((lx - est_w, ly - est_h + 2, lx, ly + 2))
        else:
            placed_boxes.append((lx - est_w / 2, ly - est_h + 2, lx + est_w / 2, ly + 2))
        out.append((lx, ly, anchor, label, color))
    return out


# ---------------------------------------------------------------------------
# 1. Parameter / Byte Breakdown Stacked Horizontal Bar + Share Table
# ---------------------------------------------------------------------------


def svg_param_breakdown(
    breakdown_bytes: Mapping[str, float | int],
    *,
    total_params: int | None = None,
    active_params_tok1: int | None = None,
    lang: str = "en",
    title: str | None = None,
) -> str:
    """Render stacked horizontal byte-share bar plus aligned component table SVG."""
    zh = lang.lower().startswith("zh")
    labels = _CATEGORY_LABELS["zh" if zh else "en"]
    chart_title = title or ("参数与存储字节解剖" if zh else "Parameter & Stored-Byte Anatomy")
    subtitle = (
        "按子系统拆分的持久化权重字节占比"
        if zh
        else "Persistent weight footprint partitioned by architectural subsystem"
    )

    aggregated: dict[str, float] = {cat: 0.0 for cat in _CATEGORY_ORDER}
    for raw_k, val in breakdown_bytes.items():
        v = float(val or 0.0)
        if v <= 0:
            continue
        aggregated[_normalize_bucket(str(raw_k))] += v

    rows = [(cat, aggregated[cat]) for cat in _CATEGORY_ORDER if aggregated[cat] > 0]
    total_b = sum(v for _, v in rows)

    w = 920
    pad_x = 26
    bar_w = w - 2 * pad_x
    row_h = 26
    table_top = 176
    h = table_top + max(1, len(rows)) * row_h + 34

    parts = [
        _svg_open(
            w,
            h,
            chart_title,
            subtitle,
            defs=(
                f'<clipPath id="mf-bar-clip"><rect x="{pad_x}" y="76" '
                f'width="{bar_w}" height="32" rx="6"/></clipPath>'
            ),
        ),
        _header(pad_x, 30, chart_title, subtitle, badge=_fmt_bytes(total_b), width=bar_w),
    ]

    if total_b <= 0 or not rows:
        parts.append(
            _empty_panel(
                pad_x,
                72,
                bar_w,
                84,
                "暂无权重字节拆解数据" if zh else "No component byte breakdown available",
                "请先运行 mf inspect 生成架构字节解剖报告"
                if zh
                else "Run mf inspect on a checkpoint to populate subsystem bytes",
            )
        )
        parts.append("</svg>")
        return "".join(parts)

    # Stacked bar background + segments.
    parts.append(f'<rect x="{pad_x}" y="76" width="{bar_w}" height="32" rx="6" fill="{PANEL_BG}"/>')
    parts.append('<g clip-path="url(#mf-bar-clip)">')
    cursor = float(pad_x)
    for cat, val in rows:
        seg_w = (val / total_b) * bar_w
        pct = 100.0 * val / total_b
        color = _CATEGORY_COLORS[cat]
        parts.append(
            f'<rect x="{cursor:.2f}" y="76" width="{max(seg_w, 0.8):.2f}" height="32" '
            f'fill="{color}" stroke="{WHITE}" stroke-width="1"/>'
        )
        if seg_w >= 54:
            parts.append(
                f'<text x="{cursor + seg_w / 2:.2f}" y="96" text-anchor="middle" '
                f'font-family="{FONT_MONO}" font-size="10.5" font-weight="700" fill="{WHITE}">'
                f"{pct:.1f}%</text>"
            )
        cursor += seg_w
    parts.append("</g>")

    # Compact KPI strip between bar and table.
    active_ratio = (
        f"{100.0 * active_params_tok1 / total_params:.2f}%"
        if total_params and active_params_tok1 and total_params > 0
        else "—"
    )
    kpis = [
        ("总权重" if zh else "TOTAL BYTES", _fmt_bytes(total_b)),
        ("总参数" if zh else "TOTAL PARAMS", _fmt_params(total_params)),
        ("单Token激活" if zh else "ACTIVE (TOK=1)", _fmt_params(active_params_tok1)),
        ("激活占比" if zh else "ACTIVE SHARE", active_ratio),
    ]
    kpi_y = 136
    kpi_col = bar_w / len(kpis)
    parts.append(
        f'<rect x="{pad_x}" y="118" width="{bar_w}" height="28" rx="5" '
        f'fill="{PANEL_BG}" stroke="{GRID}" stroke-width="0.8"/>'
    )
    for i, (lbl, val_str) in enumerate(kpis):
        kx = pad_x + i * kpi_col + 12
        parts.append(
            f'<text x="{kx:.1f}" y="{kpi_y}" font-size="8.6" font-weight="600" '
            f'fill="{MUTED}">{_esc(lbl)}</text>'
            f'<text x="{kx + 96:.1f}" y="{kpi_y}" font-family="{FONT_MONO}" '
            f'font-size="10" font-weight="700" fill="{INK}">{_esc(val_str)}</text>'
        )

    # Table header rule.
    parts.append(f'<line x1="{pad_x}" y1="{table_top - 8}" x2="{w - pad_x}" y2="{table_top - 8}" stroke="{INK}" stroke-width="1"/>')
    headers = (
        (pad_x + 20, "start", "子系统" if zh else "SUBSYSTEM"),
        (pad_x + 410, "end", "字节数" if zh else "FOOTPRINT"),
        (pad_x + 505, "end", "占比" if zh else "SHARE"),
        (pad_x + 535, "start", "分布比例" if zh else "RELATIVE WEIGHT"),
    )
    for hx, anc, hlbl in headers:
        parts.append(
            f'<text x="{hx:.1f}" y="{table_top - 13}" text-anchor="{anc}" '
            f'font-size="9" font-weight="700" letter-spacing="0.04em" fill="{MUTED}">'
            f"{_esc(hlbl)}</text>"
        )

    spark_w = w - pad_x - (pad_x + 535)
    for idx, (cat, val) in enumerate(rows):
        ry = table_top + idx * row_h
        pct = 100.0 * val / total_b
        color = _CATEGORY_COLORS[cat]
        if idx % 2 == 1:
            parts.append(
                f'<rect x="{pad_x}" y="{ry - 3}" width="{bar_w}" height="{row_h}" '
                f'fill="{PANEL_BG}"/>'
            )
        parts.append(
            f'<rect x="{pad_x + 2}" y="{ry + 5}" width="10" height="10" rx="2" fill="{color}"/>'
            f'<text x="{pad_x + 20}" y="{ry + 14}" font-size="11" font-weight="500" fill="{INK}">'
            f"{_esc(labels[cat])}</text>"
            f'<text x="{pad_x + 410}" y="{ry + 14}" text-anchor="end" '
            f'font-family="{FONT_MONO}" font-size="10.5" fill="{INK}">{_esc(_fmt_bytes(val))}</text>'
            f'<text x="{pad_x + 505}" y="{ry + 14}" text-anchor="end" '
            f'font-family="{FONT_MONO}" font-size="10.5" font-weight="700" fill="{INK_SOFT}">'
            f"{pct:.2f}%</text>"
            f'<rect x="{pad_x + 535}" y="{ry + 6}" width="{spark_w:.1f}" height="8" rx="4" fill="{GRID}"/>'
            f'<rect x="{pad_x + 535}" y="{ry + 6}" width="{max(2.0, spark_w * val / total_b):.2f}" '
            f'height="8" rx="4" fill="{color}"/>'
        )
    end_y = table_top + len(rows) * row_h
    parts.append(f'<line x1="{pad_x}" y1="{end_y}" x2="{w - pad_x}" y2="{end_y}" stroke="{GRID}" stroke-width="1"/>')
    parts.append("</svg>")
    return "".join(parts)


# ---------------------------------------------------------------------------
# 2. Dual-Panel Hardware Roofline + Prefill Chunk-Scaling Curve
# ---------------------------------------------------------------------------


def svg_roofline_and_chunks(
    roofline_points: Sequence[Mapping[str, Any] | Any],
    prefill_chunks: Sequence[Mapping[str, Any] | Any],
    *,
    compute_tflops_bf16: float,
    dram_bw_gb_s: float,
    slc_or_l2_bw_gb_s: float | None = None,
    hardware_name: str = "Target Hardware",
    lang: str = "en",
    title: str | None = None,
) -> str:
    """Render dual-panel SVG: Roofline (left) and Prefill chunk-scaling curve (right)."""
    zh = lang.lower().startswith("zh")
    chart_title = title or (
        "双区屋顶线与预填充 Chunk 扩展曲线"
        if zh
        else "Dual-Regime Roofline & Prefill Chunk Scaling"
    )
    ridge = compute_tflops_bf16 * 1000.0 / max(dram_bw_gb_s, 1e-6)
    subtitle = (
        f"{hardware_name} · 脊点 {ridge:.1f} FLOP/B · DRAM {dram_bw_gb_s:.0f} GB/s · BF16 {compute_tflops_bf16:.1f} TFLOP/s"
        if zh
        else f"{hardware_name} · Ridge {ridge:.1f} FLOP/B · DRAM {dram_bw_gb_s:.0f} GB/s · BF16 {compute_tflops_bf16:.1f} TFLOP/s"
    )

    w, h = 960, 400
    parts = [
        _svg_open(
            w,
            h,
            chart_title,
            subtitle,
            defs=(
                '<clipPath id="mf-rf-clip"><rect x="64" y="88" width="388" height="240"/></clipPath>'
                '<clipPath id="mf-pc-clip"><rect x="536" y="88" width="396" height="240"/></clipPath>'
            ),
        ),
        _header(24, 30, chart_title, subtitle, badge=hardware_name, width=w - 48),
    ]

    # --- LEFT PANEL: Log-Log Roofline ---
    lx0, ly0, lw, lh = 64.0, 88.0, 388.0, 240.0
    parts.append(
        f'<text x="{lx0}" y="72" font-size="11.5" font-weight="700" fill="{INK}">'
        + ("A. 算术强度屋顶线 (log-log)" if zh else "A. Arithmetic-Intensity Roofline (log-log)")
        + "</text>"
    )
    parts.append(f'<rect x="{lx0}" y="{ly0}" width="{lw}" height="{lh}" fill="{PANEL_BG}" stroke="{GRID}"/>')

    parsed_rf: list[tuple[float, float, str, str]] = []
    palette_cycle = (TEAL, INDIGO, AMBER, CRIMSON, VIOLET)
    for idx, pt in enumerate(roofline_points):
        ai = float(_get_field(pt, "arithmetic_intensity", _get_field(pt, "ai", 0.0)) or 0.0)
        tf = float(_get_field(pt, "tflops", _get_field(pt, "attainable_tflops", _get_field(pt, "y", 0.0))) or 0.0)
        lbl = str(_get_field(pt, "label", _get_field(pt, "regime", f"P{idx + 1}")))
        if ai > 0 and tf > 0:
            col = str(_get_field(pt, "color", "") or palette_cycle[idx % len(palette_cycle)])
            parsed_rf.append((ai, tf, lbl, col))

    ai_vals = [p[0] for p in parsed_rf] + [ridge, 0.2, 500.0]
    tf_vals = [p[1] for p in parsed_rf] + [compute_tflops_bf16 * 1.45, max(0.05, compute_tflops_bf16 * 0.005)]
    log_x_min = math.floor(math.log10(max(min(ai_vals) * 0.7, 1e-2)))
    log_x_max = math.ceil(math.log10(max(max(ai_vals) * 1.5, 100.0)))
    log_y_min = math.floor(math.log10(max(min(tf_vals) * 0.6, 1e-3)))
    log_y_max = math.ceil(math.log10(max(max(tf_vals) * 1.4, 1.0)))
    if log_x_max <= log_x_min:
        log_x_max = log_x_min + 2
    if log_y_max <= log_y_min:
        log_y_max = log_y_min + 2

    def rx(val: float) -> float:
        return lx0 + (math.log10(max(val, 10.0**log_x_min)) - log_x_min) / (log_x_max - log_x_min) * lw

    def ry(val: float) -> float:
        return ly0 + lh - (math.log10(max(val, 10.0**log_y_min)) - log_y_min) / (log_y_max - log_y_min) * lh

    # Log grids + ticks.
    for tx in _log_ticks(10.0**log_x_min, 10.0**log_x_max):
        px = rx(tx)
        parts.append(f'<line x1="{px:.1f}" y1="{ly0}" x2="{px:.1f}" y2="{ly0 + lh}" stroke="{GRID}" stroke-width="0.8"/>')
        parts.append(
            f'<text x="{px:.1f}" y="{ly0 + lh + 14}" text-anchor="middle" '
            f'font-family="{FONT_MONO}" font-size="9" fill="{MUTED}">{_esc(_fmt_num(tx))}</text>'
        )
    for ty in _log_ticks(10.0**log_y_min, 10.0**log_y_max):
        py = ry(ty)
        parts.append(f'<line x1="{lx0}" y1="{py:.1f}" x2="{lx0 + lw}" y2="{py:.1f}" stroke="{GRID}" stroke-width="0.8"/>')
        parts.append(
            f'<text x="{lx0 - 6}" y="{py + 3:.1f}" text-anchor="end" '
            f'font-family="{FONT_MONO}" font-size="9" fill="{MUTED}">{_esc(_fmt_num(ty))}</text>'
        )

    # Shaded DRAM-bound region + Roofline curves.
    parts.append('<g clip-path="url(#mf-rf-clip)">')
    ridge_px = rx(ridge)
    parts.append(f'<rect x="{lx0}" y="{ly0}" width="{max(0.0, ridge_px - lx0):.1f}" height="{lh}" fill="{AMBER}" fill-opacity="0.06"/>')
    parts.append(f'<rect x="{ridge_px:.1f}" y="{ly0}" width="{max(0.0, lx0 + lw - ridge_px):.1f}" height="{lh}" fill="{INDIGO}" fill-opacity="0.04"/>')

    # Optional SLC / L2 ceiling.
    if slc_or_l2_bw_gb_s and slc_or_l2_bw_gb_s > dram_bw_gb_s:
        slc_pts = []
        for k in range(41):
            ai = 10.0 ** (log_x_min + (log_x_max - log_x_min) * k / 40.0)
            slc_pts.append(f"{rx(ai):.1f},{ry(min(compute_tflops_bf16, ai * slc_or_l2_bw_gb_s / 1000.0)):.1f}")
        parts.append(
            f'<polyline points="{" ".join(slc_pts)}" fill="none" stroke="{TEAL}" '
            f'stroke-width="1.5" stroke-dasharray="5 3" stroke-opacity="0.8"/>'
        )

    # Primary DRAM ceiling + BF16 compute cap.
    dram_pts = []
    for k in range(61):
        ai = 10.0 ** (log_x_min + (log_x_max - log_x_min) * k / 60.0)
        dram_pts.append(f"{rx(ai):.1f},{ry(min(compute_tflops_bf16, ai * dram_bw_gb_s / 1000.0)):.1f}")
    parts.append(f'<polyline points="{" ".join(dram_pts)}" fill="none" stroke="{INDIGO}" stroke-width="2.4"/>')
    parts.append(
        f'<line x1="{ridge_px:.1f}" y1="{ry(compute_tflops_bf16):.1f}" x2="{ridge_px:.1f}" y2="{ly0 + lh}" '
        f'stroke="{INDIGO_DARK}" stroke-width="1" stroke-dasharray="3 3" opacity="0.65"/>'
    )
    parts.append(
        f'<circle cx="{ridge_px:.1f}" cy="{ry(compute_tflops_bf16):.1f}" r="4" fill="{INDIGO_DARK}" stroke="{WHITE}" stroke-width="1.5"/>'
    )
    parts.append(
        f'<text x="{min(ridge_px + 7, lx0 + lw - 66):.1f}" y="{min(ly0 + lh - 10, ry(compute_tflops_bf16) + 16):.1f}" '
        f'font-family="{FONT_MONO}" font-size="8.6" font-weight="700" fill="{INDIGO_DARK}" '
        f'paint-order="stroke" stroke="{PANEL_BG}" stroke-width="3">'
        f'Ridge {ridge:.1f}</text>'
    )
    parts.append("</g>")

    # Plot points and collision-free labels.
    scatter_raw = [(rx(ai), ry(tf), lbl, col) for ai, tf, lbl, col in parsed_rf]
    ann = _place_annotations(scatter_raw, lx0, lx0 + lw, ly0, ly0 + lh)
    for (px, py, _lbl, col), (tx, ty, anchor, lbl, _c) in zip(scatter_raw, ann, strict=True):
        cpx = min(max(px, lx0 + 4), lx0 + lw - 4)
        cpy = min(max(py, ly0 + 4), ly0 + lh - 4)
        parts.append(f'<circle cx="{cpx:.1f}" cy="{cpy:.1f}" r="6.5" fill="{col}" fill-opacity="0.22"/>')
        parts.append(f'<circle cx="{cpx:.1f}" cy="{cpy:.1f}" r="4" fill="{col}" stroke="{WHITE}" stroke-width="1.4"/>')
        parts.append(
            f'<text x="{tx:.1f}" y="{ty:.1f}" text-anchor="{anchor}" '
            f'font-size="9.5" font-weight="700" fill="{INK}" '
            f'paint-order="stroke" stroke="{PANEL_BG}" stroke-width="3.5" stroke-linejoin="round">'
            f"{_esc(_short_text(lbl, 16))}</text>"
        )

    # Axes labels.
    parts.append(f'<rect x="{lx0}" y="{ly0}" width="{lw}" height="{lh}" fill="none" stroke="{INK_SOFT}" stroke-width="1"/>')
    parts.append(
        f'<text x="{lx0 + lw / 2:.1f}" y="{ly0 + lh + 32}" text-anchor="middle" '
        f'font-size="10" font-weight="600" fill="{INK_SOFT}">'
        + ("算术强度 (FLOP / Byte)" if zh else "Arithmetic Intensity (FLOP / Byte)")
        + "</text>"
    )
    parts.append(
        f'<text x="19" y="{ly0 + lh / 2:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 19 {ly0 + lh / 2:.1f})" font-size="10" font-weight="600" fill="{INK_SOFT}">'
        + ("吞吐量 (TFLOP/s)" if zh else "Throughput (TFLOP/s)")
        + "</text>"
    )

    # Left panel legend.
    ly_leg = h - 22
    parts.append(
        f'<line x1="{lx0}" y1="{ly_leg}" x2="{lx0 + 18}" y2="{ly_leg}" stroke="{INDIGO}" stroke-width="2.4"/>'
        f'<text x="{lx0 + 23}" y="{ly_leg + 3}" font-size="9" fill="{MUTED}">DRAM / BF16 Ceiling</text>'
    )
    if slc_or_l2_bw_gb_s and slc_or_l2_bw_gb_s > dram_bw_gb_s:
        parts.append(
            f'<line x1="{lx0 + 150}" y1="{ly_leg}" x2="{lx0 + 168}" y2="{ly_leg}" stroke="{TEAL}" stroke-width="1.6" stroke-dasharray="4 3"/>'
            f'<text x="{lx0 + 173}" y="{ly_leg + 3}" font-size="9" fill="{MUTED}">SLC / L2 ({slc_or_l2_bw_gb_s:.0f} GB/s)</text>'
        )

    # --- RIGHT PANEL: Prefill Chunk-Scaling Curve ---
    rx0, ry0, rw, rh = 536.0, 88.0, 396.0, 240.0
    parts.append(
        f'<text x="{rx0}" y="72" font-size="11.5" font-weight="700" fill="{INK}">'
        + ("B. 预填充 Chunk 扩展上限 (tok/s)" if zh else "B. Prefill Chunk-Scaling Ceilings (tok/s)")
        + "</text>"
    )
    if not prefill_chunks:
        parts.append(
            _empty_panel(
                rx0,
                ry0,
                rw,
                rh,
                "暂无 Chunk 扩展数据" if zh else "No prefill chunk data",
                "传入 prefill_scaling 列表以绘制计算墙/带宽墙"
                if zh
                else "Provide prefill_scaling points (256..4096)",
            )
        )
        parts.append("</svg>")
        return "".join(parts)

    chunks = sorted(
        prefill_chunks,
        key=lambda c: float(_get_field(c, "chunk_tokens", 0.0) or 0.0),
    )
    x_labels = [str(int(_get_field(c, "chunk_tokens", 0) or 0)) for c in chunks]
    comp_vals = [float(_get_field(c, "compute_tok_s_cap", 0.0) or 0.0) for c in chunks]
    bw_vals = [float(_get_field(c, "bw_tok_s_cap", 0.0) or 0.0) for c in chunks]
    eff_vals = [float(_get_field(c, "effective_tok_s_cap", 0.0) or 0.0) for c in chunks]
    y_max = max(max(comp_vals), max(bw_vals), max(eff_vals), 1.0) * 1.15
    y_ticks = _nice_ticks(0.0, y_max, 5)
    y_top = max(y_ticks[-1], y_max)

    def cx_i(idx: int) -> float:
        if len(chunks) == 1:
            return rx0 + rw / 2
        return rx0 + 28.0 + idx * (rw - 56.0) / (len(chunks) - 1)

    def cy_v(val: float) -> float:
        return ry0 + rh - min(max(val, 0.0), y_top) / max(y_top, 1e-6) * rh

    parts.append(f'<rect x="{rx0}" y="{ry0}" width="{rw}" height="{rh}" fill="{PANEL_BG}" stroke="{GRID}"/>')
    for yt in y_ticks:
        py = cy_v(yt)
        parts.append(f'<line x1="{rx0}" y1="{py:.1f}" x2="{rx0 + rw}" y2="{py:.1f}" stroke="{GRID}" stroke-width="0.8"/>')
        parts.append(
            f'<text x="{rx0 - 6}" y="{py + 3:.1f}" text-anchor="end" '
            f'font-family="{FONT_MONO}" font-size="9" fill="{MUTED}">{_esc(_fmt_num(yt))}</text>'
        )
    for i, xl in enumerate(x_labels):
        px = cx_i(i)
        parts.append(f'<line x1="{px:.1f}" y1="{ry0}" x2="{px:.1f}" y2="{ry0 + rh}" stroke="{GRID}" stroke-width="0.6"/>')
        parts.append(
            f'<text x="{px:.1f}" y="{ry0 + rh + 14}" text-anchor="middle" '
            f'font-family="{FONT_MONO}" font-size="9" fill="{MUTED}">{_esc(xl)}</text>'
        )

    parts.append('<g clip-path="url(#mf-pc-clip)">')
    # Area under effective cap.
    area_pts = [f"{cx_i(0):.1f},{ry0 + rh:.1f}"]
    area_pts += [f"{cx_i(i):.1f},{cy_v(v):.1f}" for i, v in enumerate(eff_vals)]
    area_pts.append(f"{cx_i(len(chunks) - 1):.1f},{ry0 + rh:.1f}")
    parts.append(f'<polygon points="{" ".join(area_pts)}" fill="{TEAL}" fill-opacity="0.12"/>')

    def _poly(vals: list[float], color: str, dash: str = "", sw: float = 2.0) -> str:
        pts_s = " ".join(f"{cx_i(i):.1f},{cy_v(v):.1f}" for i, v in enumerate(vals))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        return f'<polyline points="{pts_s}" fill="none" stroke="{color}" stroke-width="{sw}"{da}/>'

    parts.append(_poly(comp_vals, INDIGO, dash="5 3", sw=1.8))
    parts.append(_poly(bw_vals, AMBER, dash="5 3", sw=1.8))
    parts.append(_poly(eff_vals, TEAL_DARK, sw=2.5))

    for i, ev in enumerate(eff_vals):
        px, py = cx_i(i), cy_v(ev)
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.8" fill="{TEAL_DARK}" stroke="{WHITE}" stroke-width="1.2"/>')
        comp_py = cy_v(comp_vals[i])
        place_below = comp_vals[i] > ev * 1.01 and abs(comp_py - py) < 22.0
        label_y = min(ry0 + rh - 6.0, py + 15.0) if place_below else max(ry0 + 11.0, py - 9.0)
        parts.append(
            f'<text x="{px:.1f}" y="{label_y:.1f}" text-anchor="middle" '
            f'font-family="{FONT_MONO}" font-size="8.6" font-weight="700" fill="{TEAL_DARK}" '
            f'paint-order="stroke" stroke="{PANEL_BG}" stroke-width="3.5" stroke-linejoin="round">'
            f"{_esc(_fmt_num(ev))}</text>"
        )
    parts.append("</g>")

    parts.append(f'<rect x="{rx0}" y="{ry0}" width="{rw}" height="{rh}" fill="none" stroke="{INK_SOFT}" stroke-width="1"/>')
    parts.append(
        f'<text x="{rx0 + rw / 2:.1f}" y="{ry0 + rh + 32}" text-anchor="middle" '
        f'font-size="10" font-weight="600" fill="{INK_SOFT}">'
        + ("预填充 Chunk Tokens" if zh else "Prefill Chunk Size (tokens)")
        + "</text>"
    )
    parts.append(
        f'<text x="{rx0 - 44}" y="{ry0 + rh / 2:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 {rx0 - 44} {ry0 + rh / 2:.1f})" font-size="10" font-weight="600" fill="{INK_SOFT}">'
        + ("上限吞吐 (tok/s)" if zh else "Throughput Cap (tok/s)")
        + "</text>"
    )

    # Right legend.
    leg_items = [
        (INDIGO, "5 3", "Compute Wall"),
        (AMBER, "5 3", "MoE BW Wall"),
        (TEAL_DARK, "", "Effective Cap"),
    ]
    lx_cur = rx0
    for col, dash, lbl in leg_items:
        da = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(
            f'<line x1="{lx_cur:.1f}" y1="{ly_leg}" x2="{lx_cur + 16:.1f}" y2="{ly_leg}" '
            f'stroke="{col}" stroke-width="2.2"{da}/>'
            f'<text x="{lx_cur + 21:.1f}" y="{ly_leg + 3}" font-size="9" fill="{MUTED}">{_esc(lbl)}</text>'
        )
        lx_cur += 116.0

    parts.append("</svg>")
    return "".join(parts)


# ---------------------------------------------------------------------------
# 3. Speculative Decoding MoE Expert-Fanout Amplification
# ---------------------------------------------------------------------------


def svg_expert_fanout(
    fanout_points: Sequence[Mapping[str, Any] | Any],
    *,
    num_experts: int | None = None,
    top_k: int | None = None,
    lang: str = "en",
    title: str | None = None,
) -> str:
    """Render side-by-side MoE expert fanout E_eff(M) and BW penalty multiplier SVG."""
    zh = lang.lower().startswith("zh")
    chart_title = title or (
        "投机解码 MoE 专家扇出放大效应"
        if zh
        else "Speculative Decoding MoE Expert-Fanout Amplification"
    )
    meta = ""
    if num_experts and top_k:
        meta = f"E={num_experts}, top_k={top_k} · E_eff(M) = E·(1-(1-k/E)^M)"
    subtitle = (
        f"随验证树宽 M 增长的期望激活专家数与显存带宽惩罚 · {meta}".strip(" ·")
        if zh
        else f"Expected distinct active experts and DRAM bandwidth penalty vs tree width M · {meta}".strip(" ·")
    )

    w, h = 920, 344
    parts = [_svg_open(w, h, chart_title, subtitle), _header(24, 30, chart_title, subtitle, width=w - 48)]

    if not fanout_points:
        parts.append(
            _empty_panel(
                24,
                74,
                w - 48,
                220,
                "非 MoE 或暂无专家扇出曲线" if zh else "No MoE expert-fanout points available",
                "稠密模型不产生路由专家扇出膨胀" if zh else "Dense architectures do not exhibit routed-expert fanout",
            )
        )
        parts.append("</svg>")
        return "".join(parts)

    pts = sorted(fanout_points, key=lambda p: float(_get_field(p, "draft_width", 0) or 0))
    widths = [int(_get_field(p, "draft_width", i + 1) or (i + 1)) for i, p in enumerate(pts)]
    e_eff = [float(_get_field(p, "expected_active_experts", 0.0) or 0.0) for p in pts]
    pen = [float(_get_field(p, "bw_penalty_ratio", 1.0) or 1.0) for p in pts]
    gb_vals = [float(_get_field(p, "expert_weight_gb", 0.0) or 0.0) for p in pts]

    # Left panel: E_eff(M) bars.
    lx0, ly0, lw, lh = 60.0, 88.0, 376.0, 196.0
    e_max = max(max(e_eff), float(num_experts or 0) * 0.2, 1.0) * 1.18
    if num_experts and max(e_eff) >= 0.45 * num_experts:
        e_max = max(e_max, float(num_experts) * 1.08)
    e_ticks = _nice_ticks(0.0, e_max, 5)
    e_top = max(e_ticks[-1], e_max)

    parts.append(
        f'<text x="{lx0}" y="72" font-size="11.5" font-weight="700" fill="{INK}">'
        + ("A. 期望激活专家数 E_eff(M)" if zh else "A. Expected Distinct Experts E_eff(M)")
        + "</text>"
        f'<rect x="{lx0}" y="{ly0}" width="{lw}" height="{lh}" fill="{PANEL_BG}" stroke="{GRID}"/>'
    )
    for t in e_ticks:
        py = ly0 + lh - t / max(e_top, 1e-6) * lh
        parts.append(f'<line x1="{lx0}" y1="{py:.1f}" x2="{lx0 + lw}" y2="{py:.1f}" stroke="{GRID}" stroke-width="0.8"/>')
        parts.append(
            f'<text x="{lx0 - 6}" y="{py + 3:.1f}" text-anchor="end" '
            f'font-family="{FONT_MONO}" font-size="9" fill="{MUTED}">{_esc(_fmt_num(t))}</text>'
        )
    slot = lw / len(pts)
    bar_w = min(38.0, slot * 0.62)
    for i, (m, ee) in enumerate(zip(widths, e_eff, strict=True)):
        cx = lx0 + (i + 0.5) * slot
        bh = min(lh, max(1.0, ee / max(e_top, 1e-6) * lh))
        by = ly0 + lh - bh
        color = TEAL if pen[i] <= 2.2 else (AMBER if pen[i] <= 4.0 else CRIMSON)
        parts.append(f'<rect x="{cx - bar_w / 2:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="3" fill="{color}" fill-opacity="0.88"/>')
        parts.append(
            f'<text x="{cx:.1f}" y="{max(ly0 + 10, by - 5):.1f}" text-anchor="middle" '
            f'font-family="{FONT_MONO}" font-size="8.5" font-weight="700" fill="{INK}">{_esc(_fmt_num(ee))}</text>'
        )
        parts.append(
            f'<text x="{cx:.1f}" y="{ly0 + lh + 14}" text-anchor="middle" '
            f'font-family="{FONT_MONO}" font-size="9" fill="{MUTED}">M={m}</text>'
        )
    if top_k and top_k <= e_top:
        ky = ly0 + lh - top_k / e_top * lh
        parts.append(f'<line x1="{lx0}" y1="{ky:.1f}" x2="{lx0 + lw}" y2="{ky:.1f}" stroke="{TEAL}" stroke-width="1.2" stroke-dasharray="4 3"/>')
        tk_txt = f"tok=1 top_k={top_k}"
        tk_w = len(tk_txt) * 5.6 + 10
        parts.append(
            f'<rect x="{lx0 + 6:.1f}" y="{max(ly0 + 4, ky - 18):.1f}" width="{tk_w:.1f}" height="13" rx="3" '
            f'fill="{WHITE}" fill-opacity="0.95" stroke="{TEAL}" stroke-width="0.7"/>'
            f'<text x="{lx0 + 11:.1f}" y="{max(ly0 + 13, ky - 8.5):.1f}" '
            f'font-family="{FONT_MONO}" font-size="8.2" font-weight="700" fill="{TEAL_DARK}">{_esc(tk_txt)}</text>'
        )
    if num_experts and num_experts <= e_top:
        ny = ly0 + lh - num_experts / e_top * lh
        parts.append(f'<line x1="{lx0}" y1="{ny:.1f}" x2="{lx0 + lw}" y2="{ny:.1f}" stroke="{CRIMSON}" stroke-width="1.2" stroke-dasharray="4 3"/>')
        ne_txt = f"E={num_experts} saturation"
        ne_w = len(ne_txt) * 5.5 + 10
        parts.append(
            f'<rect x="{lx0 + lw - ne_w - 6:.1f}" y="{max(ly0 + 4, ny - 16):.1f}" width="{ne_w:.1f}" height="13" rx="3" '
            f'fill="{WHITE}" fill-opacity="0.95" stroke="{CRIMSON}" stroke-width="0.7"/>'
            f'<text x="{lx0 + lw - 11:.1f}" y="{max(ly0 + 13, ny - 6.5):.1f}" text-anchor="end" '
            f'font-family="{FONT_MONO}" font-size="8.2" font-weight="700" fill="{CRIMSON}">{_esc(ne_txt)}</text>'
        )
    parts.append(f'<rect x="{lx0}" y="{ly0}" width="{lw}" height="{lh}" fill="none" stroke="{INK_SOFT}" stroke-width="1"/>')
    parts.append(
        f'<text x="{lx0 + lw / 2:.1f}" y="{ly0 + lh + 32}" text-anchor="middle" font-size="10" font-weight="600" fill="{INK_SOFT}">'
        + ("投机验证树宽 M" if zh else "Draft / Verify Tree Width M")
        + "</text>"
    )

    # Right panel: Bandwidth Penalty Multiplier curve.
    rx0, ry0, rw, rh = 516.0, 88.0, 380.0, 196.0
    p_max = max(max(pen), 1.5) * 1.18
    p_ticks = _nice_ticks(0.0, p_max, 5)
    p_top = max(p_ticks[-1], p_max)
    parts.append(
        f'<text x="{rx0}" y="72" font-size="11.5" font-weight="700" fill="{INK}">'
        + ("B. 带宽惩罚倍率 (vs M=1)" if zh else "B. DRAM Bandwidth Penalty Ratio (vs M=1)")
        + "</text>"
        f'<rect x="{rx0}" y="{ry0}" width="{rw}" height="{rh}" fill="{PANEL_BG}" stroke="{GRID}"/>'
    )
    for t in p_ticks:
        py = ry0 + rh - t / max(p_top, 1e-6) * rh
        parts.append(f'<line x1="{rx0}" y1="{py:.1f}" x2="{rx0 + rw}" y2="{py:.1f}" stroke="{GRID}" stroke-width="0.8"/>')
        parts.append(
            f'<text x="{rx0 - 6}" y="{py + 3:.1f}" text-anchor="end" '
            f'font-family="{FONT_MONO}" font-size="9" fill="{MUTED}">{t:.1f}×</text>'
        )

    def rcx(i: int) -> float:
        return rx0 + (rw / 2 if len(pts) == 1 else 26.0 + i * (rw - 52.0) / (len(pts) - 1))

    def rcy(v: float) -> float:
        return ry0 + rh - min(max(v, 0.0), p_top) / max(p_top, 1e-6) * rh

    # Sweet-spot band (<= 2.5x).
    if p_top > 1.0:
        band_top = rcy(min(2.5, p_top))
        parts.append(
            f'<rect x="{rx0}" y="{band_top:.1f}" width="{rw}" height="{ry0 + rh - band_top:.1f}" '
            f'fill="{TEAL}" fill-opacity="0.07"/>'
        )
    poly_s = " ".join(f"{rcx(i):.1f},{rcy(v):.1f}" for i, v in enumerate(pen))
    parts.append(f'<polyline points="{poly_s}" fill="none" stroke="{INDIGO}" stroke-width="2.4"/>')
    for i, (m, pv, gb) in enumerate(zip(widths, pen, gb_vals, strict=True)):
        px, py = rcx(i), rcy(pv)
        dot_c = TEAL if pv <= 2.2 else (AMBER if pv <= 4.0 else CRIMSON)
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.2" fill="{dot_c}" stroke="{WHITE}" stroke-width="1.3"/>')
        lbl_top = f"{pv:.2f}×"
        parts.append(
            f'<text x="{px:.1f}" y="{max(ry0 + 11, py - 9):.1f}" text-anchor="middle" '
            f'font-family="{FONT_MONO}" font-size="8.6" font-weight="700" fill="{INK}">{lbl_top}</text>'
        )
        if gb > 0 and (len(pts) <= 8 or i % 2 == 0 or i == len(pts) - 1):
            parts.append(
                f'<text x="{px:.1f}" y="{min(ry0 + rh - 5, py + 15):.1f}" text-anchor="middle" '
                f'font-family="{FONT_MONO}" font-size="7.8" fill="{MUTED}">{gb:.1f}G</text>'
            )
        parts.append(
            f'<text x="{px:.1f}" y="{ry0 + rh + 14}" text-anchor="middle" '
            f'font-family="{FONT_MONO}" font-size="9" fill="{MUTED}">M={m}</text>'
        )
    parts.append(f'<rect x="{rx0}" y="{ry0}" width="{rw}" height="{rh}" fill="none" stroke="{INK_SOFT}" stroke-width="1"/>')
    parts.append(
        f'<text x="{rx0 + rw / 2:.1f}" y="{ry0 + rh + 32}" text-anchor="middle" font-size="10" font-weight="600" fill="{INK_SOFT}">'
        + ("投机验证树宽 M（下方标注活跃专家 GiB）" if zh else "Draft Tree Width M (active expert GiB below dot)")
        + "</text>"
    )
    parts.append("</svg>")
    return "".join(parts)


# ---------------------------------------------------------------------------
# 4. Quantization SQNR & Weight Outlier Kurtosis Heatmap Matrix
# ---------------------------------------------------------------------------


def svg_quant_sqnr_heatmap(
    tensor_forensics: Sequence[Mapping[str, Any] | Any],
    *,
    formats: Sequence[str] | None = None,
    max_rows: int = 24,
    lang: str = "en",
    title: str | None = None,
) -> str:
    """Render layer-by-layer weight kurtosis/outlier and quantization SQNR (dB) heatmap SVG."""
    zh = lang.lower().startswith("zh")
    chart_title = title or (
        "权重峰度异常值与量化 SQNR (dB) 热力矩阵"
        if zh
        else "Weight Kurtosis Outliers & Quantization SQNR (dB) Heatmap"
    )

    # Resolve format columns.
    if formats:
        cols = list(formats)
    else:
        present: list[str] = []
        for tf in tensor_forensics:
            sq = _get_field(tf, "sqnr_db_by_format", {}) or {}
            for k in sq:
                if k not in present:
                    present.append(k)
        cols = [f for f in _CANONICAL_QUANT_FORMATS if f in present]
        for k in present:
            if k not in cols:
                cols.append(k)
        if not cols:
            cols = list(_CANONICAL_QUANT_FORMATS)

    # Sample rows evenly while preserving extreme kurtosis outliers.
    all_items = list(tensor_forensics)
    sampled = all_items
    note = ""
    if len(all_items) > max_rows and max_rows > 0:
        ranked_outliers = sorted(
            range(len(all_items)),
            key=lambda i: float(_get_field(all_items[i], "kurtosis", 0.0) or 0.0),
            reverse=True,
        )[: max(2, max_rows // 4)]
        stride_idx = {
            int(round(j * (len(all_items) - 1) / max(1, max_rows - len(ranked_outliers) - 1)))
            for j in range(max(1, max_rows - len(ranked_outliers)))
        }
        chosen = sorted(stride_idx | set(ranked_outliers))[:max_rows]
        sampled = [all_items[i] for i in chosen]
        note = (
            f"采样显示 {len(sampled)} / {len(all_items)} 个张量（含最高峰度离群层）"
            if zh
            else f"Showing {len(sampled)} of {len(all_items)} tensors (extreme kurtosis layers pinned)"
        )

    subtitle = (
        "数值为解析仿真信噪比 SQNR (dB)，越高失真越小"
        if zh
        else "Cell values show analytical SQNR (dB); higher indicates lower quantization distortion"
    )
    if note:
        subtitle = f"{subtitle} · {note}"

    w = 960
    left_label_w = 212
    kurt_w = 104
    out_w = 68
    grid_x = 24 + left_label_w + kurt_w + out_w
    grid_w = w - 24 - grid_x
    col_w = grid_w / max(1, len(cols))
    row_h = 22
    header_y = 92
    n_rows = max(1, len(sampled))
    h = header_y + n_rows * row_h + 62

    parts = [_svg_open(w, h, chart_title, subtitle), _header(24, 30, chart_title, subtitle, width=w - 48)]

    if not sampled:
        parts.append(
            _empty_panel(
                24,
                70,
                w - 48,
                84,
                "暂无张量权重取证数据" if zh else "No tensor weight forensics available",
                "请先运行 mf probe --weights 对 safetensors 进行流式采样"
                if zh
                else "Run streaming safetensors forensics via mf probe to populate SQNR",
            )
        )
        parts.append("</svg>")
        return "".join(parts)

    # Column headers.
    parts.append(
        f'<text x="24" y="{header_y - 10}" font-size="9" font-weight="700" fill="{MUTED}">'
        + ("层 / 张量" if zh else "LAYER / TENSOR")
        + "</text>"
        f'<text x="{24 + left_label_w + 4}" y="{header_y - 10}" font-size="9" font-weight="700" fill="{MUTED}">'
        + ("峰度" if zh else "KURTOSIS")
        + "</text>"
        f'<text x="{24 + left_label_w + kurt_w + out_w - 8}" y="{header_y - 10}" text-anchor="end" font-size="9" font-weight="700" fill="{MUTED}">'
        + ("离群比" if zh else "MAX/RMS")
        + "</text>"
    )
    for ci, fmt in enumerate(cols):
        cx = grid_x + (ci + 0.5) * col_w
        short_f = _QUANT_SHORT_LABELS.get(fmt, fmt.replace("_", " "))
        parts.append(
            f'<text x="{cx:.1f}" y="{header_y - 10}" text-anchor="middle" '
            f'font-family="{FONT_MONO}" font-size="9" font-weight="700" fill="{INK_SOFT}">'
            f"{_esc(short_f)}</text>"
        )

    max_kurt = max(max(float(_get_field(tf, "kurtosis", 0.0) or 0.0) for tf in sampled), 10.0)
    for ri, tf in enumerate(sampled):
        ry = header_y + ri * row_h
        layer_idx = _get_field(tf, "layer_idx", None)
        role = str(_get_field(tf, "role", "") or "")
        name = str(_get_field(tf, "name", f"tensor_{ri}"))
        if layer_idx is not None and role:
            display = f"L{int(layer_idx):02d} · {role}"
        elif layer_idx is not None:
            display = f"L{int(layer_idx):02d} · {name.split('.')[-1]}"
        else:
            display = name
        display = _short_text(display, 30)

        kurt = float(_get_field(tf, "kurtosis", 0.0) or 0.0)
        outlier = float(_get_field(tf, "outlier_ratio", 0.0) or 0.0)
        sqnr_map = _get_field(tf, "sqnr_db_by_format", {}) or {}

        if ri % 2 == 1:
            parts.append(f'<rect x="20" y="{ry}" width="{w - 40}" height="{row_h}" fill="{PANEL_BG}"/>')

        parts.append(
            f'<text x="24" y="{ry + 14.5}" font-family="{FONT_MONO}" font-size="9" fill="{INK}">'
            f"{_esc(display)}</text>"
        )

        # Kurtosis micro-bar.
        kb_max = kurt_w - 44
        kb_w = max(2.0, min(1.0, math.log1p(max(kurt, 0.0)) / math.log1p(max_kurt)) * kb_max)
        kb_col = CRIMSON if kurt >= 25.0 else (AMBER if kurt >= 8.0 else TEAL)
        kx = 24 + left_label_w + 4
        parts.append(f'<rect x="{kx}" y="{ry + 6}" width="{kb_max}" height="10" rx="2" fill="{GRID}"/>')
        parts.append(f'<rect x="{kx}" y="{ry + 6}" width="{kb_w:.1f}" height="10" rx="2" fill="{kb_col}"/>')
        parts.append(
            f'<text x="{kx + kb_max + 36}" y="{ry + 14.5}" text-anchor="end" '
            f'font-family="{FONT_MONO}" font-size="8.4" fill="{INK_SOFT}">{kurt:.1f}</text>'
        )

        parts.append(
            f'<text x="{24 + left_label_w + kurt_w + out_w - 8}" y="{ry + 14.5}" text-anchor="end" '
            f'font-family="{FONT_MONO}" font-size="8.6" fill="{CRIMSON if outlier >= 10.0 else INK_SOFT}">'
            f"{outlier:.1f}×</text>"
        )

        for ci, fmt in enumerate(cols):
            val = sqnr_map.get(fmt)
            cx = grid_x + ci * col_w
            if val is None or not math.isfinite(float(val)):
                parts.append(
                    f'<rect x="{cx + 1:.1f}" y="{ry + 1}" width="{col_w - 2:.1f}" height="{row_h - 2}" rx="2" fill="{PANEL_BG}"/>'
                    f'<text x="{cx + col_w / 2:.1f}" y="{ry + 14.5}" text-anchor="middle" '
                    f'font-family="{FONT_MONO}" font-size="8.4" fill="{MUTED}">—</text>'
                )
            else:
                fv = float(val)
                fill_c, text_c = _sqnr_color(fv)
                parts.append(
                    f'<rect x="{cx + 1:.1f}" y="{ry + 1}" width="{col_w - 2:.1f}" height="{row_h - 2}" rx="2" fill="{fill_c}"/>'
                    f'<text x="{cx + col_w / 2:.1f}" y="{ry + 14.5}" text-anchor="middle" '
                    f'font-family="{FONT_MONO}" font-size="8.6" font-weight="600" fill="{text_c}">'
                    f"{fv:.1f}</text>"
                )

    # Bottom SQNR legend scale.
    leg_y = header_y + n_rows * row_h + 22
    swatches = [
        (CRIMSON, "< 8 dB"),
        ("#f87171", "8–12"),
        ("#f59e0b", "12–16"),
        ("#fde68a", "16–20"),
        ("#5eead4", "20–25"),
        (TEAL, "25–30"),
        (INDIGO, "30–36"),
        ("#1e40af", "≥ 36 dB"),
    ]
    sx = grid_x
    parts.append(
        f'<text x="{sx - 10}" y="{leg_y + 9}" text-anchor="end" font-size="9" font-weight="600" fill="{MUTED}">'
        "SQNR Scale:</text>"
    )
    sw_w = min(56.0, grid_w / len(swatches))
    for fill_c, label in swatches:
        parts.append(f'<rect x="{sx:.1f}" y="{leg_y}" width="{sw_w - 2:.1f}" height="12" rx="2" fill="{fill_c}"/>')
        parts.append(
            f'<text x="{sx + (sw_w - 2) / 2:.1f}" y="{leg_y + 24}" text-anchor="middle" '
            f'font-family="{FONT_MONO}" font-size="8" fill="{MUTED}">{_esc(label)}</text>'
        )
        sx += sw_w

    parts.append("</svg>")
    return "".join(parts)


# ---------------------------------------------------------------------------
# 5. Dual-Panel Layer Cosine-Velocity Redundancy + Attention Retrieval-Head Entropy
# ---------------------------------------------------------------------------


def svg_bloat_and_kv_entropy(
    layer_cosine_velocity: Sequence[float],
    attention_heads: Sequence[Mapping[str, Any] | Any] | None = None,
    *,
    bloat_threshold: float = 0.08,
    lang: str = "en",
    title: str | None = None,
) -> str:
    """Render dual-panel SVG: layer cosine-velocity bloat profile & KV head entropy heatmap."""
    zh = lang.lower().startswith("zh")
    chart_title = title or (
        "内部信号动态：层冗余度与检索头熵分布"
        if zh
        else "Internal Signal Dynamics: Layer Redundancy & Retrieval-Head Entropy"
    )
    subtitle = (
        "低余弦速度层为合并/跳层候选；低熵高检索分注意力头需保留高精度 KV"
        if zh
        else "Low cosine-velocity layers flag redundancy candidates; low-entropy retrieval heads demand high-bit KV protection"
    )

    w, h = 960, 368
    parts = [_svg_open(w, h, chart_title, subtitle), _header(24, 30, chart_title, subtitle, width=w - 48)]

    # --- LEFT PANEL: Layer Cosine-Velocity ---
    lx0, ly0, lw, lh = 58.0, 88.0, 404.0, 214.0
    parts.append(
        f'<text x="{lx0}" y="72" font-size="11.5" font-weight="700" fill="{INK}">'
        + ("A. 层间余弦速度（冗余检测）" if zh else "A. Layer Cosine-Velocity Profile")
        + "</text>"
    )
    if not layer_cosine_velocity:
        parts.append(
            _empty_panel(
                lx0,
                ly0,
                lw,
                lh,
                "静态模式 — 无运行时激活" if zh else "Static-only — no activation telemetry",
                "运行 mf probe --backend mlx|torch 采集层间余弦速度"
                if zh
                else "Run mf probe with live backend to measure layer velocity",
            )
        )
    else:
        vels = [max(0.0, float(v)) for v in layer_cosine_velocity]
        vmax = max(max(vels), bloat_threshold * 1.6, 0.2) * 1.15
        vticks = _nice_ticks(0.0, vmax, 5)
        vtop = max(vticks[-1], vmax)
        redundant_count = sum(1 for v in vels if v < bloat_threshold)

        parts.append(f'<rect x="{lx0}" y="{ly0}" width="{lw}" height="{lh}" fill="{PANEL_BG}" stroke="{GRID}"/>')
        for t in vticks:
            py = ly0 + lh - t / max(vtop, 1e-6) * lh
            parts.append(f'<line x1="{lx0}" y1="{py:.1f}" x2="{lx0 + lw}" y2="{py:.1f}" stroke="{GRID}" stroke-width="0.8"/>')
            parts.append(
                f'<text x="{lx0 - 6}" y="{py + 3:.1f}" text-anchor="end" '
                f'font-family="{FONT_MONO}" font-size="8.8" fill="{MUTED}">{t:.2f}</text>'
            )

        slot = lw / max(1, len(vels))
        bw = max(1.8, min(14.0, slot * 0.78))
        for i, v in enumerate(vels):
            cx = lx0 + (i + 0.5) * slot
            bh = min(lh, max(1.0, v / max(vtop, 1e-6) * lh))
            col = CRIMSON if v < bloat_threshold * 0.5 else (AMBER if v < bloat_threshold else INDIGO)
            parts.append(
                f'<rect x="{cx - bw / 2:.2f}" y="{ly0 + lh - bh:.2f}" width="{bw:.2f}" height="{bh:.2f}" '
                f'rx="1.5" fill="{col}" fill-opacity="0.88"/>'
            )

        # Threshold line.
        ty = ly0 + lh - min(bloat_threshold, vtop) / max(vtop, 1e-6) * lh
        parts.append(f'<line x1="{lx0}" y1="{ty:.1f}" x2="{lx0 + lw}" y2="{ty:.1f}" stroke="{CRIMSON}" stroke-width="1.3" stroke-dasharray="4 3"/>')
        badge_txt = (
            f"{redundant_count} redundant (< {bloat_threshold:.2f})"
            if not zh
            else f"{redundant_count} 冗余候选 (< {bloat_threshold:.2f})"
        )
        badge_w = max(108.0, len(badge_txt) * (8.6 if zh else 5.5) + 12.0)
        by_lbl = max(ly0 + 4.0, ty - 18.0)
        parts.append(
            f'<rect x="{lx0 + lw - badge_w - 5:.1f}" y="{by_lbl:.1f}" width="{badge_w:.1f}" height="14" rx="3" '
            f'fill="{WHITE}" fill-opacity="0.95" stroke="{CRIMSON}" stroke-width="0.6"/>'
            f'<text x="{lx0 + lw - 11:.1f}" y="{by_lbl + 10:.1f}" text-anchor="end" '
            f'font-family="{FONT_MONO}" font-size="8.3" font-weight="700" fill="{CRIMSON}">{_esc(badge_txt)}</text>'
        )

        # Sparse layer x-ticks.
        step = max(1, math.ceil(len(vels) / 8))
        for i in range(0, len(vels), step):
            cx = lx0 + (i + 0.5) * slot
            parts.append(
                f'<text x="{cx:.1f}" y="{ly0 + lh + 13}" text-anchor="middle" '
                f'font-family="{FONT_MONO}" font-size="8.6" fill="{MUTED}">L{i}</text>'
            )
        if (len(vels) - 1) % step != 0:
            cx = lx0 + (len(vels) - 0.5) * slot
            parts.append(
                f'<text x="{cx:.1f}" y="{ly0 + lh + 13}" text-anchor="middle" '
                f'font-family="{FONT_MONO}" font-size="8.6" fill="{MUTED}">L{len(vels) - 1}</text>'
            )

        parts.append(f'<rect x="{lx0}" y="{ly0}" width="{lw}" height="{lh}" fill="none" stroke="{INK_SOFT}" stroke-width="1"/>')
        parts.append(
            f'<text x="{lx0 + lw / 2:.1f}" y="{ly0 + lh + 32}" text-anchor="middle" font-size="10" font-weight="600" fill="{INK_SOFT}">'
            + ("Transformer 层索引" if zh else "Layer Index")
            + "</text>"
        )

    # --- RIGHT PANEL: Attention Retrieval-Head Entropy Heatmap ---
    rx0, ry0, rw, rh = 528.0, 88.0, 404.0, 214.0
    parts.append(
        f'<text x="{rx0}" y="72" font-size="11.5" font-weight="700" fill="{INK}">'
        + ("B. 注意力检索头熵热力图" if zh else "B. Attention Retrieval-Head Entropy")
        + "</text>"
    )
    heads = list(attention_heads or [])
    if not heads:
        parts.append(
            _empty_panel(
                rx0,
                ry0,
                rw,
                rh,
                "静态模式 — 未采集注意力头熵" if zh else "Static-only — no head-entropy profile",
                "需要实时前向探测 (mf probe --backend mlx|torch)"
                if zh
                else "Unlock via live forward probe (mf probe --backend mlx|torch)",
            )
        )
    else:
        layer_ids = sorted({int(_get_field(hd, "layer_idx", 0) or 0) for hd in heads})
        head_ids = sorted({int(_get_field(hd, "head_idx", 0) or 0) for hd in heads})
        # Bucket columns if > 32 heads for legibility.
        max_cols = 32
        col_buckets = min(max_cols, max(1, len(head_ids)))
        bucket_size = math.ceil(len(head_ids) / col_buckets)
        head_to_col = {hid: idx // bucket_size for idx, hid in enumerate(head_ids)}
        layer_to_row = {lid: idx for idx, lid in enumerate(layer_ids)}

        acc: dict[tuple[int, int], list[float]] = {}
        ent_vals: list[float] = []
        for hd in heads:
            lid = int(_get_field(hd, "layer_idx", 0) or 0)
            hid = int(_get_field(hd, "head_idx", 0) or 0)
            ent = float(_get_field(hd, "entropy", 0.0) or 0.0)
            ent_vals.append(ent)
            key = (layer_to_row[lid], head_to_col[hid])
            acc.setdefault(key, []).append(ent)

        e_min = min(ent_vals)
        e_max = max(ent_vals)
        if e_max <= e_min:
            e_max = e_min + 1.0

        cell_w = rw / col_buckets
        cell_h = rh / max(1, len(layer_ids))
        for r in range(len(layer_ids)):
            for c in range(col_buckets):
                vals = acc.get((r, c))
                if not vals:
                    col = PANEL_BG
                else:
                    norm = (sum(vals) / len(vals) - e_min) / (e_max - e_min)
                    # Low entropy (sharp retrieval/sink) -> deep indigo/teal; high entropy -> pale/amber.
                    if norm < 0.2:
                        col = "#1e3a8a"
                    elif norm < 0.4:
                        col = "#2563eb"
                    elif norm < 0.6:
                        col = "#0d9488"
                    elif norm < 0.8:
                        col = "#99f6e4"
                    else:
                        col = "#fde68a"
                parts.append(
                    f'<rect x="{rx0 + c * cell_w:.2f}" y="{ry0 + r * cell_h:.2f}" '
                    f'width="{max(cell_w - 0.6, 0.8):.2f}" height="{max(cell_h - 0.6, 0.8):.2f}" fill="{col}"/>'
                )

        # Layer y-ticks on right panel.
        r_step = max(1, math.ceil(len(layer_ids) / 7))
        for ri in range(0, len(layer_ids), r_step):
            cy = ry0 + (ri + 0.5) * cell_h
            parts.append(
                f'<text x="{rx0 - 5}" y="{cy + 3:.1f}" text-anchor="end" '
                f'font-family="{FONT_MONO}" font-size="8.2" fill="{MUTED}">L{layer_ids[ri]}</text>'
            )
        parts.append(f'<rect x="{rx0}" y="{ry0}" width="{rw}" height="{rh}" fill="none" stroke="{INK_SOFT}" stroke-width="1"/>')
        parts.append(
            f'<text x="{rx0 + rw / 2:.1f}" y="{ry0 + rh + 32}" text-anchor="middle" font-size="10" font-weight="600" fill="{INK_SOFT}">'
            + (
                f"注意力头索引 (0..{head_ids[-1]})"
                if zh
                else f"Attention Head Index (0..{head_ids[-1]})"
            )
            + "</text>"
        )
        # Entropy scale bar.
        sc_y = h - 22
        sc_colors = ("#1e3a8a", "#2563eb", "#0d9488", "#99f6e4", "#fde68a")
        parts.append(f'<text x="{rx0}" y="{sc_y + 4}" font-size="8.5" fill="{MUTED}">Low H (retrieval)</text>')
        bx = rx0 + 96
        for sc in sc_colors:
            parts.append(f'<rect x="{bx:.1f}" y="{sc_y - 5}" width="22" height="10" fill="{sc}"/>')
            bx += 23
        parts.append(f'<text x="{bx + 4:.1f}" y="{sc_y + 4}" font-size="8.5" fill="{MUTED}">High H (diffuse)</text>')

    parts.append("</svg>")
    return "".join(parts)


# ---------------------------------------------------------------------------
# 6. Multi-Pillar Pareto Frontier & Before/After Scorecard
# ---------------------------------------------------------------------------


def svg_pareto_frontiers(
    frontiers: Sequence[Mapping[str, Any] | Any],
    *,
    lang: str = "en",
    title: str | None = None,
) -> str:
    """Render multi-pillar Pareto frontier scatter and accepted/rejected scorecard SVG."""
    zh = lang.lower().startswith("zh")
    chart_title = title or (
        "多模块优化 Pareto 前沿与收益汇总"
        if zh
        else "Multi-Pillar Pareto Frontier & Optimization Scorecard"
    )
    subtitle = (
        "各优化支柱接收/淘汰实验分布及非支配前沿点"
        if zh
        else "Accepted vs rejected trials per pillar alongside the non-dominated Pareto envelope"
    )

    w, h = 960, 384
    parts = [_svg_open(w, h, chart_title, subtitle), _header(24, 30, chart_title, subtitle, width=w - 48)]

    if not frontiers:
        parts.append(
            _empty_panel(
                24,
                74,
                w - 48,
                260,
                "暂无优化支柱实验前沿" if zh else "No optimization frontier trials recorded",
                "运行 mf run-all 或各支柱命令以生成 Pareto 前沿"
                if zh
                else "Run QuantForge / KVForge / SignalForge / RouteForge / SpecForge to populate frontiers",
            )
        )
        parts.append("</svg>")
        return "".join(parts)

    # Left panel: Pillar scorecard rows.
    lx0, ly0, lw = 24.0, 86.0, 468.0
    parts.append(
        f'<text x="{lx0}" y="72" font-size="11.5" font-weight="700" fill="{INK}">'
        + _esc("A. 支柱胜出摘要与实验门禁" if zh else "A. Pillar Winning Summary & Gate Ledger")
        + "</text>"
    )
    card_h = min(52.0, 260.0 / max(1, len(frontiers)))
    scatter_trials: list[tuple[float, float, bool, str, str]] = []

    for i, fr in enumerate(frontiers[:6]):
        pillar = str(_get_field(fr, "pillar", f"pillar_{i + 1}"))
        summary = str(_get_field(fr, "winning_summary", "") or "")
        trials = list(_get_field(fr, "trials", []) or [])
        accepted = [t for t in trials if bool(_get_field(t, "accepted", False))]
        rejected = len(trials) - len(accepted)
        cy = ly0 + i * (card_h + 6)

        parts.append(
            f'<rect x="{lx0}" y="{cy:.1f}" width="{lw}" height="{card_h:.1f}" rx="5" '
            f'fill="{PANEL_BG}" stroke="{GRID}" stroke-width="1"/>'
            f'<rect x="{lx0}" y="{cy:.1f}" width="4" height="{card_h:.1f}" rx="2" '
            f'fill="{TEAL if accepted else AMBER}"/>'
            f'<text x="{lx0 + 14}" y="{cy + 18:.1f}" font-size="11.5" font-weight="700" fill="{INK}">'
            f"{_esc(pillar)}</text>"
        )
        acc_txt = f"ACC {len(accepted)}"
        rej_txt = f"REJ {rejected}"
        parts.append(
            f'<rect x="{lx0 + lw - 122}" y="{cy + 7:.1f}" width="54" height="17" rx="8.5" fill="#ccfbf1"/>'
            f'<text x="{lx0 + lw - 95}" y="{cy + 19:.1f}" text-anchor="middle" font-family="{FONT_MONO}" '
            f'font-size="8.5" font-weight="700" fill="{TEAL_DARK}">{acc_txt}</text>'
            f'<rect x="{lx0 + lw - 62}" y="{cy + 7:.1f}" width="54" height="17" rx="8.5" fill="#fee2e2"/>'
            f'<text x="{lx0 + lw - 35}" y="{cy + 19:.1f}" text-anchor="middle" font-family="{FONT_MONO}" '
            f'font-size="8.5" font-weight="700" fill="{CRIMSON}">{rej_txt}</text>'
        )
        summary_line = _short_text(summary or ("无胜出配置" if zh else "No winning config yet"), 68)
        parts.append(
            f'<text x="{lx0 + 14}" y="{cy + 36:.1f}" font-family="{FONT_MONO}" font-size="9.2" fill="{INK_SOFT}">'
            f"{_esc(summary_line)}</text>"
        )

        # Collect 2D (cost/savings vs quality) points for scatter plot.
        eff_keys = (
            "bytes_saved_pct",
            "compression_ratio",
            "speedup",
            "flops_saved_pct",
            "total_gb",
            "avg_bpw",
        )
        qual_keys = (
            "weighted_sqnr_db",
            "sqnr_db",
            "retrieval_recall",
            "quality_score",
            "expected_speedup",
            "retention",
            "kl_retention",
        )
        for t in trials:
            m = _get_field(t, "metrics", {}) or {}
            acc_flag = bool(_get_field(t, "accepted", False))
            x_val = next((m[k] for k in eff_keys if k in m and m[k] is not None), None)
            y_val = next((m[k] for k in qual_keys if k in m and m[k] is not None), None)
            if x_val is not None and y_val is not None:
                scatter_trials.append((float(x_val), float(y_val), acc_flag, pillar, str(_get_field(t, "trial_id", ""))))

    # Right panel: Pareto scatter.
    rx0, ry0, rw, rh = 550.0, 86.0, 384.0, 232.0
    parts.append(
        f'<text x="{rx0}" y="72" font-size="11.5" font-weight="700" fill="{INK}">'
        + ("B. Pareto 非支配前沿（接收 vs 淘汰）" if zh else "B. Pareto Envelope (Accepted vs Rejected)")
        + "</text>"
    )

    if not scatter_trials:
        parts.append(
            _empty_panel(
                rx0,
                ry0,
                rw,
                rh,
                "指标维度不足，仅展示左栏记分卡" if zh else "Scorecard summary mode",
                "需要 trials[].metrics 含成对收益与质量指标以绘散点前沿"
                if zh
                else "Provide paired efficiency & quality metrics per trial for 2D frontier",
            )
        )
        parts.append("</svg>")
        return "".join(parts)

    xs = [p[0] for p in scatter_trials]
    ys = [p[1] for p in scatter_trials]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    if xmax <= xmin:
        xmin -= 1.0
        xmax += 1.0
    if ymax <= ymin:
        ymin -= 1.0
        ymax += 1.0
    xpad = (xmax - xmin) * 0.12
    ypad = (ymax - ymin) * 0.15
    xticks = _nice_ticks(xmin - xpad, xmax + xpad, 5)
    yticks = _nice_ticks(ymin - ypad, ymax + ypad, 5)
    xlo, xhi = xticks[0], xticks[-1]
    ylo, yhi = yticks[0], yticks[-1]

    def sx(v: float) -> float:
        return rx0 + (v - xlo) / max(xhi - xlo, 1e-6) * rw

    def sy(v: float) -> float:
        return ry0 + rh - (v - ylo) / max(yhi - ylo, 1e-6) * rh

    parts.append(f'<rect x="{rx0}" y="{ry0}" width="{rw}" height="{rh}" fill="{PANEL_BG}" stroke="{GRID}"/>')
    for t in xticks:
        px = sx(t)
        parts.append(f'<line x1="{px:.1f}" y1="{ry0}" x2="{px:.1f}" y2="{ry0 + rh}" stroke="{GRID}" stroke-width="0.8"/>')
        parts.append(
            f'<text x="{px:.1f}" y="{ry0 + rh + 14}" text-anchor="middle" '
            f'font-family="{FONT_MONO}" font-size="8.6" fill="{MUTED}">{_esc(_fmt_num(t))}</text>'
        )
    for t in yticks:
        py = sy(t)
        parts.append(f'<line x1="{rx0}" y1="{py:.1f}" x2="{rx0 + rw}" y2="{py:.1f}" stroke="{GRID}" stroke-width="0.8"/>')
        parts.append(
            f'<text x="{rx0 - 6}" y="{py + 3:.1f}" text-anchor="end" '
            f'font-family="{FONT_MONO}" font-size="8.6" fill="{MUTED}">{_esc(_fmt_num(t))}</text>'
        )

    # Compute non-dominated frontier (maximize both efficiency x and quality y).
    accepted_pts = [(x, y, pil, tid) for x, y, a, pil, tid in scatter_trials if a]
    frontier_pts: list[tuple[float, float, str, str]] = []
    for x, y, pil, tid in sorted(accepted_pts, key=lambda p: (p[0], -p[1])):
        if not any(ox >= x and oy >= y and (ox > x or oy > y) for ox, oy, _, _ in accepted_pts):
            frontier_pts.append((x, y, pil, tid))

    if len(frontier_pts) >= 2:
        fpoly = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y, _, _ in frontier_pts)
        parts.append(f'<polyline points="{fpoly}" fill="none" stroke="{TEAL_DARK}" stroke-width="2.2"/>')

    frontier_set = {(x, y) for x, y, _, _ in frontier_pts}
    for x, y, a, _pil, _tid in scatter_trials:
        px, py = sx(x), sy(y)
        if not a:
            parts.append(
                f'<path d="M{px - 3.5:.1f},{py - 3.5:.1f} L{px + 3.5:.1f},{py + 3.5:.1f} '
                f'M{px - 3.5:.1f},{py + 3.5:.1f} L{px + 3.5:.1f},{py - 3.5:.1f}" '
                f'stroke="{CRIMSON}" stroke-width="1.6"/>'
            )
        elif (x, y) in frontier_set:
            parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="7" fill="{TEAL}" fill-opacity="0.22"/>')
            parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.2" fill="{TEAL_DARK}" stroke="{WHITE}" stroke-width="1.4"/>')
        else:
            parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.4" fill="{INDIGO}" stroke="{WHITE}" stroke-width="1"/>')

    parts.append(f'<rect x="{rx0}" y="{ry0}" width="{rw}" height="{rh}" fill="none" stroke="{INK_SOFT}" stroke-width="1"/>')
    parts.append(
        f'<text x="{rx0 + rw / 2:.1f}" y="{ry0 + rh + 31}" text-anchor="middle" font-size="10" font-weight="600" fill="{INK_SOFT}">'
        + ("效率 / 压缩 / 加速收益" if zh else "Efficiency / Compression / Speedup Metric")
        + "</text>"
    )
    parts.append(
        f'<text x="{rx0 - 40}" y="{ry0 + rh / 2:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 {rx0 - 40} {ry0 + rh / 2:.1f})" font-size="10" font-weight="600" fill="{INK_SOFT}">'
        + ("质量 / SQNR / 召回保留" if zh else "Quality / SQNR / Recall")
        + "</text>"
    )

    # Legend.
    ly = h - 18
    parts.append(
        f'<circle cx="{rx0 + 6}" cy="{ly - 3}" r="4" fill="{TEAL_DARK}"/>'
        f'<text x="{rx0 + 14}" y="{ly}" font-size="9" fill="{MUTED}">Pareto Frontier</text>'
        f'<circle cx="{rx0 + 116}" cy="{ly - 3}" r="3.5" fill="{INDIGO}"/>'
        f'<text x="{rx0 + 124}" y="{ly}" font-size="9" fill="{MUTED}">Accepted</text>'
        f'<path d="M{rx0 + 196},{ly - 6.5} L{rx0 + 203},{ly + 0.5} M{rx0 + 196},{ly + 0.5} L{rx0 + 203},{ly - 6.5}" stroke="{CRIMSON}" stroke-width="1.6"/>'
        f'<text x="{rx0 + 209}" y="{ly}" font-size="9" fill="{MUTED}">Rejected</text>'
    )
    parts.append("</svg>")
    return "".join(parts)
