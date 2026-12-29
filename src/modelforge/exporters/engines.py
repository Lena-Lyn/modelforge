# SPDX-License-Identifier: Apache-2.0
"""Structured deployable engine recipe exporters for 5 inference runtimes."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from modelforge.schema import EngineRecipe, ModelAnatomyReport, ParetoFrontier

SUPPORTED_ENGINES: tuple[str, ...] = ("lumenfold", "oMLX", "splash", "mlx-serve", "Basalt")


def _extract_common(
    anatomy: ModelAnatomyReport,
    frontiers: Mapping[str, ParetoFrontier],
) -> dict[str, Any]:
    quant_cfg = frontiers["quant"].winning_config if "quant" in frontiers else {}
    kv_cfg = frontiers["kv"].winning_config if "kv" in frontiers else {}
    signal_cfg = frontiers["signal"].winning_config if "signal" in frontiers else {}
    route_cfg = frontiers["route"].winning_config if "route" in frontiers else {}
    spec_cfg = frontiers["spec"].winning_config if "spec" in frontiers else {}

    kv_layers = kv_cfg.get("layers", {})
    if kv_layers:
        min_kv_bits = min(int(v["bits"]) for v in kv_layers.values())
        windows = [int(v["sliding_window"]) for v in kv_layers.values() if v.get("sliding_window") is not None]
        topks = [int(v["sparse_topk"]) for v in kv_layers.values() if v.get("sparse_topk") is not None]
    else:
        min_kv_bits = 16
        windows = []
        topks = []

    fmt_counts: dict[str, int] = dict(quant_cfg.get("format_counts", {}))
    dominant_fmt = max(fmt_counts, key=fmt_counts.get) if fmt_counts else "BF16"
    engram_plan: dict[str, str] = dict(quant_cfg.get("engram_format_plan", {}))
    engram_fmt = next(iter(engram_plan.values()), "MXFP8") if anatomy.engram_bytes > 0 else "none"

    tree_width = int(spec_cfg.get("tree_width", 4))
    shortlist_cov = float(spec_cfg.get("shortlist_coverage", 1.0))
    tpr_policy = dict(spec_cfg.get("tpr_ema_policy", {}))
    tap_layers = list(spec_cfg.get("tap_layers", []))

    return {
        "dominant_fmt": dominant_fmt,
        "format_counts": fmt_counts,
        "hadamard_tensors": list(quant_cfg.get("hadamard_tensors", [])),
        "achieved_bpw": quant_cfg.get("achieved_bpw"),
        "engram_fmt": engram_fmt,
        "min_kv_bits": min_kv_bits,
        "kv_target_ctx": int(kv_cfg.get("target_ctx_tokens", 131072)),
        "kv_layers": kv_layers,
        "has_sliding_window": len(windows) > 0,
        "min_window": min(windows) if windows else None,
        "min_topk": min(topks) if topks else None,
        "skip_layers": list(route_cfg.get("skip_layers", [])),
        "early_exit_layer": route_cfg.get("early_exit_layer"),
        "dynamic_topk_policy": dict(route_cfg.get("dynamic_topk_policy", {})),
        "tree_width": tree_width,
        "shortlist_coverage": shortlist_cov,
        "tap_layers": tap_layers,
        "tpr_policy": tpr_policy,
        "signal_cfg": signal_cfg,
    }


def _export_lumenfold(
    anatomy: ModelAnatomyReport,
    common: dict[str, Any],
) -> EngineRecipe:
    kv_mode = "bf16" if common["min_kv_bits"] >= 16 else f"int{common['min_kv_bits']}"
    config_obj: dict[str, Any] = {
        "engine": "lumenfold",
        "model": anatomy.model_id,
        "architecture": anatomy.architecture,
        "precision": {
            "weight_format": common["dominant_fmt"],
            "hadamard_rotation": len(common["hadamard_tensors"]) > 0,
            "hadamard_tensors": common["hadamard_tensors"],
            "engram_format": common["engram_fmt"],
        },
        "kv_cache": {
            "mode": kv_mode,
            "heterogeneous_layers": common["kv_layers"],
            "target_context_tokens": common["kv_target_ctx"],
            "sparse_topk_floor": common["min_topk"],
        },
        "speculative": {
            "enabled": True,
            "draft_width": common["tree_width"],
            "shortlist_coverage": common["shortlist_coverage"],
            "tap_layers": common["tap_layers"],
            "exact_rejection_sampling": True,
            "tpr_ema": common["tpr_policy"],
        },
        "routing": {
            "skip_layers": common["skip_layers"],
            "dynamic_topk": common["dynamic_topk_policy"],
        },
        "serving": {
            "host": "127.0.0.1",
            "port": 8000,
            "streaming": True,
            "preserve_reasoning_stream": True,
        },
    }
    env = {
        "LUMENFOLD_ENABLE_CUDA_GRAPH": "1",
        "LUMENFOLD_KV_MODE": kv_mode,
        "LUMENFOLD_SPEC_WIDTH": str(common["tree_width"]),
        "LUMENFOLD_MOE_DYNAMIC_TOPK": "1" if common["dynamic_topk_policy"] else "0",
    }
    command = (
        f"# Exported recipe only; pass to your lumenfold build/launcher:\n"
        f"lumenfold --model {anatomy.model_id} --config lumenfold_recipe.yaml --port 8000"
    )
    return EngineRecipe(
        engine="lumenfold",
        model_id=anatomy.model_id,
        format_version="1.0",
        settings={
            "config_format": "yaml",
            "config": config_obj,
            "env": env,
            "command": command,
            "config_yaml": yaml.safe_dump(config_obj, sort_keys=False),
        },
        artifacts=["lumenfold_recipe.yaml", "run_lumenfold.sh"],
    )


def _export_omlx(
    anatomy: ModelAnatomyReport,
    common: dict[str, Any],
) -> EngineRecipe:
    bits = 4 if "4" in common["dominant_fmt"] else (8 if "8" in common["dominant_fmt"] else 16)
    hw_mac = next(
        (spec for spec in anatomy.hardware_specs.values() if spec.backend.lower() == "metal"),
        next(iter(anatomy.hardware_specs.values()), None),
    )
    wired_gb = hw_mac.wired_limit_gb if hw_mac else None
    config_obj: dict[str, Any] = {
        "engine": "oMLX",
        "model": anatomy.model_id,
        "quantization": {
            "weight_format": common["dominant_fmt"],
            "default_bits": bits,
            "achieved_bpw": common["achieved_bpw"],
            "hadamard_tensors": common["hadamard_tensors"],
            "engram_format": common["engram_fmt"],
        },
        "kv_cache": {
            "bits": common["min_kv_bits"],
            "target_context_tokens": common["kv_target_ctx"],
            "sliding_window_min": common["min_window"],
            "heterogeneous_layers": common["kv_layers"],
        },
        "memory": {
            "wired_limit_gb": wired_gb,
            "paged_kv": True,
        },
        "speculative": {
            "tree_width": common["tree_width"],
            "tap_layers": common["tap_layers"],
            "tpr_ema": common["tpr_policy"],
        },
        "server": {
            "host": "127.0.0.1",
            "port": 8080,
            "stream_enabled": True,
        },
    }
    env = {
        "OMLX_KV_BITS": str(common["min_kv_bits"]),
        "OMLX_WIRED_LIMIT_GB": "" if wired_gb is None else str(int(wired_gb)),
        "OMLX_SPEC_WIDTH": str(common["tree_width"]),
    }
    command = (
        f"omlx serve --model {anatomy.model_id} --port 8080"
        + (f" --max-memory {int(wired_gb)}GB" if wired_gb is not None else "")
    )
    return EngineRecipe(
        engine="oMLX",
        model_id=anatomy.model_id,
        format_version="1.0",
        settings={
            "config_format": "json",
            "config": config_obj,
            "env": env,
            "command": command,
            "config_json": json.dumps(config_obj, indent=2),
        },
        artifacts=["omlx_recipe.json", "run_omlx.sh"],
    )


def _export_splash(
    anatomy: ModelAnatomyReport,
    common: dict[str, Any],
) -> EngineRecipe:
    config_obj: dict[str, Any] = {
        "engine": "splash",
        "model": anatomy.model_id,
        "quantization": {
            "format": common["dominant_fmt"],
            "engram_format": common["engram_fmt"],
            "hadamard_rotation": len(common["hadamard_tensors"]) > 0,
        },
        "attention": {
            "kv_precision_bits": common["min_kv_bits"],
            "sparse_topk": common["min_topk"],
            "sliding_window_min": common["min_window"],
            "per_layer_kv": common["kv_layers"],
        },
        "speculative": {
            "draft_width": common["tree_width"],
            "shortlist_coverage": common["shortlist_coverage"],
            "tpr_ema": common["tpr_policy"],
        },
        "routing": {
            "skip_layers": common["skip_layers"],
            "early_exit_layer": common["early_exit_layer"],
        },
    }
    env = {
        "SPLASH_KV_BITS": str(common["min_kv_bits"]),
        "SPLASH_SPARSE_TOPK": "" if common["min_topk"] is None else str(common["min_topk"]),
    }
    command = f"splash serve --model {anatomy.model_id}"
    return EngineRecipe(
        engine="splash",
        model_id=anatomy.model_id,
        format_version="1.0",
        settings={
            "config_format": "yaml",
            "config": config_obj,
            "env": env,
            "command": command,
            "config_yaml": yaml.safe_dump(config_obj, sort_keys=False),
        },
        artifacts=["splash_recipe.yaml", "run_splash.sh"],
    )


def _export_mlx_serve(
    anatomy: ModelAnatomyReport,
    common: dict[str, Any],
) -> EngineRecipe:
    config_obj: dict[str, Any] = {
        "engine": "mlx-serve",
        "model": anatomy.model_id,
        "weights": {
            "format": common["dominant_fmt"],
            "achieved_bpw": common["achieved_bpw"],
            "format_counts": common["format_counts"],
            "hadamard_tensors": common["hadamard_tensors"],
            "engram_format": common["engram_fmt"],
        },
        "kv_cache": {
            "bits": common["min_kv_bits"],
            "group_size": 64,
            "target_context_tokens": common["kv_target_ctx"],
            "per_layer": common["kv_layers"],
        },
        "speculative": {
            "enabled": True,
            "num_draft_tokens": common["tree_width"],
            "tap_layers": common["tap_layers"],
            "tpr_ema": common["tpr_policy"],
        },
        "steering": common["signal_cfg"],
        "server": {
            "host": "127.0.0.1",
            "port": 8090,
            "stream": True,
        },
    }
    env = {
        "MLX_SERVE_KV_BITS": str(common["min_kv_bits"]),
        "MLX_SERVE_DRAFT_TOKENS": str(common["tree_width"]),
    }
    command = (
        f"mlx-serve --model {anatomy.model_id} --config mlx_serve_recipe.json "
        f"--kv-bits {common['min_kv_bits']} --port 8090"
    )
    return EngineRecipe(
        engine="mlx-serve",
        model_id=anatomy.model_id,
        format_version="1.0",
        settings={
            "config_format": "json",
            "config": config_obj,
            "env": env,
            "command": command,
            "config_json": json.dumps(config_obj, indent=2),
        },
        artifacts=["mlx_serve_recipe.json", "run_mlx_serve.sh"],
    )


def _export_basalt(
    anatomy: ModelAnatomyReport,
    common: dict[str, Any],
) -> EngineRecipe:
    hw_cuda = next(
        (spec for spec in anatomy.hardware_specs.values() if spec.backend.lower() == "cuda"),
        next(iter(anatomy.hardware_specs.values()), None),
    )
    gpu_budget_gb = hw_cuda.wired_limit_gb if hw_cuda else 28.0
    model_gb = anatomy.total_bytes / (1024**3)
    offload_needed = model_gb > gpu_budget_gb
    config_obj: dict[str, Any] = {
        "engine": "Basalt",
        "model": anatomy.model_id,
        "architecture": anatomy.architecture,
        "precision": {
            "dominant_format": common["dominant_fmt"],
            "achieved_bpw": common["achieved_bpw"],
            "hadamard_tensors": common["hadamard_tensors"],
            "engram_format": common["engram_fmt"],
        },
        "hybrid_offload": {
            "enabled": offload_needed,
            "gpu_budget_gb": round(gpu_budget_gb, 2),
            "estimated_model_gb": round(model_gb, 2),
            "cpu_expert_spill_gb": round(max(0.0, model_gb - gpu_budget_gb), 2),
            "decode_copies": True,
        },
        "kv_cache": {
            "bits": common["min_kv_bits"],
            "target_context_tokens": common["kv_target_ctx"],
            "sparse_topk_floor": common["min_topk"],
            "per_layer": common["kv_layers"],
        },
        "speculative": {
            "tree_width": common["tree_width"],
            "shortlist_coverage": common["shortlist_coverage"],
            "tap_layers": common["tap_layers"],
            "tpr_ema": common["tpr_policy"],
        },
        "routing": {
            "skip_layers": common["skip_layers"],
            "dynamic_topk": common["dynamic_topk_policy"],
        },
    }
    env = {
        "BASALT_GPU_BUDGET_GB": str(round(gpu_budget_gb, 2)),
        "BASALT_EXPERT_OFFLOAD": "1" if offload_needed else "0",
        "BASALT_SPEC_WIDTH": str(common["tree_width"]),
        "BASALT_KV_BITS": str(common["min_kv_bits"]),
    }
    command = (
        f"# Exported recipe only; pass to your Basalt build/launcher:\n"
        f"basalt --model {anatomy.model_id} --config basalt_recipe.yaml"
    )
    return EngineRecipe(
        engine="Basalt",
        model_id=anatomy.model_id,
        format_version="1.0",
        settings={
            "config_format": "yaml",
            "config": config_obj,
            "env": env,
            "command": command,
            "config_yaml": yaml.safe_dump(config_obj, sort_keys=False),
        },
        artifacts=["basalt_recipe.yaml", "run_basalt.sh"],
    )


def export_engine_recipe(
    engine: str,
    anatomy: ModelAnatomyReport,
    frontiers: Mapping[str, ParetoFrontier] | None = None,
) -> EngineRecipe:
    """Export a deployable ``EngineRecipe`` for one supported inference runtime."""
    common = _extract_common(anatomy, frontiers or {})
    builders = {
        "lumenfold": _export_lumenfold,
        "omlx": _export_omlx,
        "splash": _export_splash,
        "mlx-serve": _export_mlx_serve,
        "basalt": _export_basalt,
    }
    key = engine.strip().lower()
    if key not in builders:
        raise ValueError(f"Unsupported engine '{engine}'. Supported: {SUPPORTED_ENGINES}")
    return builders[key](anatomy, common)


def export_all_recipes(
    anatomy: ModelAnatomyReport,
    frontiers: Mapping[str, ParetoFrontier] | None = None,
    engines: tuple[str, ...] = SUPPORTED_ENGINES,
) -> dict[str, EngineRecipe]:
    """Export deployable recipes for all requested engines."""
    return {eng: export_engine_recipe(eng, anatomy, frontiers) for eng in engines}


def write_recipe_files(recipe: EngineRecipe, output_dir: str | Path) -> list[Path]:
    """Persist a recipe's config file and launch shell script into ``output_dir``."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    slug = recipe.engine.lower().replace("-", "_")
    cfg_format = str(recipe.settings.get("config_format", "yaml"))
    cfg_path = out / f"{slug}_recipe.{cfg_format}"
    if cfg_format == "json":
        cfg_content = str(
            recipe.settings.get("config_json") or json.dumps(recipe.settings.get("config", {}), indent=2)
        )
    else:
        cfg_content = str(
            recipe.settings.get("config_yaml") or yaml.safe_dump(recipe.settings.get("config", {}), sort_keys=False)
        )
    cfg_path.write_text(cfg_content, encoding="utf-8")

    env_lines = [f'export {k}="{v}"' for k, v in recipe.settings.get("env", {}).items()]
    cmd_line = str(recipe.settings.get("command", ""))
    sh_path = out / f"run_{slug}.sh"
    sh_body = "#!/usr/bin/env bash\nset -euo pipefail\n" + "\n".join(env_lines) + f"\nexec {cmd_line}\n"
    sh_path.write_text(sh_body, encoding="utf-8")
    return [cfg_path, sh_path]
