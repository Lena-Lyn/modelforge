# SPDX-FileCopyrightText: Copyright (c) 2026 ModelForge Contributors
# SPDX-License-Identifier: Apache-2.0

"""Vector SVG scientific charts and 6-chapter HTML5/PDF reference manual engine."""

from modelforge.reporting.charts import (
    svg_bloat_and_kv_entropy,
    svg_expert_fanout,
    svg_param_breakdown,
    svg_pareto_frontiers,
    svg_quant_sqnr_heatmap,
    svg_roofline_and_chunks,
)
from modelforge.reporting.manual_pdf import (
    count_pdf_pages,
    find_chrome_binary,
    render_manual_html,
    render_manual_pdf,
)

__all__ = [
    "count_pdf_pages",
    "find_chrome_binary",
    "render_manual_html",
    "render_manual_pdf",
    "svg_bloat_and_kv_entropy",
    "svg_expert_fanout",
    "svg_param_breakdown",
    "svg_pareto_frontiers",
    "svg_quant_sqnr_heatmap",
    "svg_roofline_and_chunks",
]
