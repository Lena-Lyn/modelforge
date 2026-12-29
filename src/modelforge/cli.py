"""Command-line interface (`mf`) for ModelForge anatomy, probes, forges, and dossiers."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from modelforge.anatomy.inspector import inspect_model
from modelforge.anatomy.probes import (
    probe_http_endpoint,
    probe_mlx,
    probe_safetensors_weights,
    probe_torch,
)
from modelforge.bridge.kf_bridge import build_kf_handoffs, write_handoffs_yaml
from modelforge.config import load_hardware_profiles
from modelforge.schema import (
    ActivationForensics,
    EngineRecipe,
    FullDossier,
    HardwareSpec,
    ModelAnatomyReport,
    OptimizationTrial,
    ParetoFrontier,
)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _dump_model_or_print(obj: Any, out_path: str | None) -> None:
    data = obj.model_dump() if hasattr(obj, "model_dump") else obj
    if out_path:
        _write_json(Path(out_path), data)
    else:
        print(json.dumps(data, indent=2, ensure_ascii=False))


def _load_optional_attr(module_name: str, attr_names: Sequence[str]) -> Callable[..., Any]:
    mod = importlib.import_module(module_name)
    for attr in attr_names:
        fn = getattr(mod, attr, None)
        if callable(fn):
            return fn
    raise RuntimeError(
        f"Module '{module_name}' does not expose any callable in {list(attr_names)}."
    )


def _parse_prompts(prompts_arg: str | None) -> list[str] | None:
    if not prompts_arg:
        return None
    p = Path(prompts_arg)
    if p.exists():
        lines = [line.strip() for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        return lines or None
    return [prompts_arg]


def _pick_primary_hw(report: ModelAnatomyReport) -> HardwareSpec:
    if report.hardware_specs:
        return next(iter(report.hardware_specs.values()))
    return next(iter(load_hardware_profiles(None).values()))


def _load_activations_file(path: str | None) -> ActivationForensics:
    if not path:
        return ActivationForensics()
    p = Path(path)
    return ActivationForensics.model_validate_json(p.read_text(encoding="utf-8"))


def _cmd_inspect(args: argparse.Namespace) -> int:
    forensics = None
    if args.with_weights:
        forensics = probe_safetensors_weights(
            args.model,
            max_shards=args.max_shards,
            sample_elems=args.sample_elems,
        )
    report = inspect_model(args.model, hardware=args.hardware, tensor_forensics=forensics)
    _dump_model_or_print(report, args.out)
    return 0


def _cmd_probe(args: argparse.Namespace) -> int:
    backend = args.probe_backend
    prompts = _parse_prompts(args.prompts)
    if backend == "safetensors":
        stats = probe_safetensors_weights(
            args.model,
            max_shards=args.max_shards,
            sample_elems=args.sample_elems,
        )
        payload = [item.model_dump() for item in stats]
        if args.out:
            _write_json(Path(args.out), payload)
        else:
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0
    if backend == "mlx":
        act = probe_mlx(args.model, prompts=prompts)
    elif backend == "torch":
        act = probe_torch(args.model, prompts=prompts, device=args.device)
    elif backend == "http":
        if not args.endpoint or not args.endpoint_model:
            raise ValueError("--endpoint and --endpoint-model are required for --probe-backend http.")
        act = probe_http_endpoint(
            args.endpoint,
            model=args.endpoint_model,
            prompts=prompts,
            api_key=args.api_key,
        )
    else:
        raise ValueError(f"Unsupported probe backend: {backend}")
    _dump_model_or_print(act, args.out)
    return 0


def _run_quant(
    report: ModelAnatomyReport,
    *,
    target_bpw: float | None,
    budget_gb: float | None,
) -> ParetoFrontier:
    fn = _load_optional_attr(
        "modelforge.forges.quant_forge",
        ("run_quant_forge",),
    )
    hw = _pick_primary_hw(report)
    if budget_gb is not None:
        hw = hw.model_copy(update={"wired_limit_gb": budget_gb})
    kwargs: dict[str, Any] = {"hardware": hw}
    if target_bpw is not None:
        kwargs["target_bpw_candidates"] = (target_bpw,)
    return fn(report, **kwargs)


def _run_kv(
    report: ModelAnatomyReport,
    activations: ActivationForensics,
    *,
    kv_budget_gb: float | None,
) -> ParetoFrontier:
    fn = _load_optional_attr(
        "modelforge.forges.kv_forge",
        ("run_kv_forge",),
    )
    hw = _pick_primary_hw(report)
    budget = kv_budget_gb
    if budget is None:
        roof = report.rooflines.get(hw.name)
        budget = max(1.0, roof.wired_headroom_gb) if roof else hw.wired_limit_gb * 0.25
    return fn(report, activations, memory_ceiling_gb=budget)


def _run_signal(pos_acts: str | None, neg_acts: str | None) -> ParetoFrontier:
    import numpy as np

    if not pos_acts or not neg_acts:
        raise ValueError("--pos-acts and --neg-acts .npy files are required for signal forge.")
    fn = _load_optional_attr(
        "modelforge.forges.signal_forge",
        ("run_signal_forge",),
    )
    pos = np.load(pos_acts)
    neg = np.load(neg_acts)
    result = fn(pos, neg)
    return result[0] if isinstance(result, tuple) else result


def _run_route(report: ModelAnatomyReport, activations: ActivationForensics) -> ParetoFrontier:
    fn = _load_optional_attr(
        "modelforge.forges.route_forge",
        ("run_route_forge",),
    )
    return fn(report, activations)


def _run_spec(
    report: ModelAnatomyReport,
    activations: ActivationForensics | None = None,
) -> ParetoFrontier:
    fn = _load_optional_attr(
        "modelforge.forges.spec_forge",
        ("run_spec_forge",),
    )
    return fn(report, _pick_primary_hw(report), activations=activations)


def _export_recipes(
    report: ModelAnatomyReport, frontiers: dict[str, ParetoFrontier]
) -> dict[str, EngineRecipe]:
    fn = _load_optional_attr(
        "modelforge.exporters.engines",
        ("export_all_recipes",),
    )
    return fn(report, frontiers)


def _render_dossier_pdf(
    dossier: FullDossier,
    out_path: Path,
    lang: str,
    sections: str = "auto",
) -> Path:
    fn = _load_optional_attr(
        "modelforge.reporting.manual_pdf",
        ("render_manual_pdf",),
    )
    result = fn(dossier, out_path, lang=lang, sections=sections)
    pdf_path = result[0] if isinstance(result, tuple) else result
    return Path(pdf_path)


def _cmd_quant(args: argparse.Namespace) -> int:
    if args.live_mlx:
        from modelforge.evaluators.live_mlx import (
            evaluate_mlx_quant_plan,
            merge_live_mlx_into_dossier,
        )

        texts = _parse_prompts(args.eval_texts)
        kwargs: dict[str, Any] = {
            "export_dir": args.export_dir,
            "export_scheme": args.export_scheme,
        }
        if args.schemes:
            kwargs["schemes"] = [s.strip() for s in args.schemes.split(",") if s.strip()]
        if texts:
            kwargs["eval_texts"] = texts
        res = evaluate_mlx_quant_plan(args.model, **kwargs)
        if args.merge_dossier:
            merge_live_mlx_into_dossier(args.merge_dossier, "quant", res)
        _dump_model_or_print(res, args.out)
        return 0
    forensics = probe_safetensors_weights(
        args.model, max_shards=args.max_shards, sample_elems=args.sample_elems
    )
    report = inspect_model(args.model, hardware=args.hardware, tensor_forensics=forensics)
    frontier = _run_quant(report, target_bpw=args.target_bpw, budget_gb=args.memory_budget_gb)
    _dump_model_or_print(frontier, args.out)
    return 0


def _cmd_kv(args: argparse.Namespace) -> int:
    if args.live_mlx:
        from modelforge.evaluators.live_mlx import (
            evaluate_mlx_kv_plan,
            merge_live_mlx_into_dossier,
        )

        texts = _parse_prompts(args.eval_texts)
        kwargs: dict[str, Any] = {"needle_ctx": args.needle_ctx}
        if texts:
            kwargs["eval_texts"] = texts
        res = evaluate_mlx_kv_plan(args.model, **kwargs)
        if args.merge_dossier:
            merge_live_mlx_into_dossier(args.merge_dossier, "kv", res)
        _dump_model_or_print(res, args.out)
        return 0
    if args.live_http:
        from modelforge.evaluators.live_http import build_http_evaluator

        if not (args.endpoint and args.endpoint_model and args.baseline_endpoint and args.baseline_model):
            raise ValueError(
                "--live-http requires --baseline-endpoint, --baseline-model, --endpoint, and --endpoint-model."
            )
        report = inspect_model(args.model, hardware=args.hardware)
        activations = _load_activations_file(args.activations)
        fn = _load_optional_attr("modelforge.forges.kv_forge", ("run_kv_forge",))
        hw = _pick_primary_hw(report)
        budget = args.kv_budget_gb if args.kv_budget_gb is not None else max(1.0, hw.wired_limit_gb * 0.25)
        ev = build_http_evaluator(
            baseline_url=args.baseline_endpoint,
            baseline_model=args.baseline_model,
            cand_url=args.endpoint,
            cand_model=args.endpoint_model,
            needle_ctx=args.needle_ctx,
            api_key=args.api_key,
        )
        frontier = fn(report, activations, memory_ceiling_gb=budget, evaluator=ev)
        _dump_model_or_print(frontier, args.out)
        return 0
    report = inspect_model(args.model, hardware=args.hardware)
    activations = _load_activations_file(args.activations)
    frontier = _run_kv(report, activations, kv_budget_gb=args.kv_budget_gb)
    _dump_model_or_print(frontier, args.out)
    return 0


def _cmd_signal(args: argparse.Namespace) -> int:
    if args.live_mlx:
        from modelforge.evaluators.live_mlx import (
            extract_mlx_layer_metrics_and_steering,
            merge_live_mlx_into_dossier,
        )

        if not (args.model and args.pos_prompts and args.neg_prompts):
            raise ValueError("--live-mlx signal extraction requires --model, --pos-prompts, and --neg-prompts.")
        pos = _parse_prompts(args.pos_prompts) or []
        neg = _parse_prompts(args.neg_prompts) or []
        res = extract_mlx_layer_metrics_and_steering(
            args.model, pos, neg, export_npz=args.export_npz
        )
        if args.merge_dossier:
            merge_live_mlx_into_dossier(args.merge_dossier, "signal", res)
        _dump_model_or_print(res, args.out)
        return 0
    frontier = _run_signal(args.pos_acts, args.neg_acts)
    _dump_model_or_print(frontier, args.out)
    return 0


def _cmd_route(args: argparse.Namespace) -> int:
    if args.live_http:
        from modelforge.evaluators.live_http import build_http_evaluator

        if not (args.endpoint and args.endpoint_model and args.baseline_endpoint and args.baseline_model):
            raise ValueError(
                "--live-http requires --baseline-endpoint, --baseline-model, --endpoint, and --endpoint-model."
            )
        report = inspect_model(args.model, hardware=args.hardware)
        activations = _load_activations_file(args.activations)
        fn = _load_optional_attr("modelforge.forges.route_forge", ("run_route_forge",))
        ev = build_http_evaluator(
            baseline_url=args.baseline_endpoint,
            baseline_model=args.baseline_model,
            cand_url=args.endpoint,
            cand_model=args.endpoint_model,
            api_key=args.api_key,
        )
        frontier = fn(report, activations, evaluator=ev)
        _dump_model_or_print(frontier, args.out)
        return 0
    report = inspect_model(args.model, hardware=args.hardware)
    activations = _load_activations_file(args.activations)
    frontier = _run_route(report, activations)
    _dump_model_or_print(frontier, args.out)
    return 0


def _cmd_spec(args: argparse.Namespace) -> int:
    if args.live_http:
        from modelforge.evaluators.live_http import build_http_evaluator

        if not (args.endpoint and args.endpoint_model and args.baseline_endpoint and args.baseline_model):
            raise ValueError(
                "--live-http requires --baseline-endpoint, --baseline-model, --endpoint, and --endpoint-model."
            )
        report = inspect_model(args.model, hardware=args.hardware)
        fn = _load_optional_attr("modelforge.forges.spec_forge", ("run_spec_forge",))
        ev = build_http_evaluator(
            baseline_url=args.baseline_endpoint,
            baseline_model=args.baseline_model,
            cand_url=args.endpoint,
            cand_model=args.endpoint_model,
            api_key=args.api_key,
        )
        frontier = fn(report, _pick_primary_hw(report), evaluator=ev)
        _dump_model_or_print(frontier, args.out)
        return 0
    report = inspect_model(args.model, hardware=args.hardware)
    frontier = _run_spec(report)
    _dump_model_or_print(frontier, args.out)
    return 0


def _cmd_bridge(args: argparse.Namespace) -> int:
    forensics = None
    if args.with_weights:
        forensics = probe_safetensors_weights(
            args.model, max_shards=args.max_shards, sample_elems=args.sample_elems
        )
    report = inspect_model(args.model, hardware=args.hardware, tensor_forensics=forensics)
    activations = _load_activations_file(args.activations) if args.activations else None
    handoffs = build_kf_handoffs(report, activations=activations, target_backend=args.target_backend)
    if args.out_dir:
        written = write_handoffs_yaml(handoffs, args.out_dir)
        payload = {"written": [str(p) for p in written], "handoffs": [h.model_dump() for h in handoffs]}
        if args.out:
            _write_json(Path(args.out), payload)
        else:
            print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        payload_list = [h.model_dump() for h in handoffs]
        if args.out:
            _write_json(Path(args.out), payload_list)
        else:
            print(json.dumps(payload_list, indent=2, ensure_ascii=False))
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    dossier_path = Path(args.dossier)
    dossier = FullDossier.model_validate_json(dossier_path.read_text(encoding="utf-8"))
    out_pdf = Path(args.out)
    rendered = _render_dossier_pdf(dossier, out_pdf, lang=args.lang, sections=args.sections)
    print(str(rendered))
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    from modelforge.judges.verify import verify_dossier

    cert = verify_dossier(
        args.dossier,
        model_dir=args.model,
        endpoint=args.endpoint,
        endpoint_model=args.endpoint_model,
        baseline_endpoint=args.baseline_endpoint,
        baseline_model=args.baseline_model,
        api_key=args.api_key,
        needle_ctx=args.needle_ctx,
        needle_cases=args.needle_cases,
        require_live=args.require_live,
    )
    payload = cert.model_dump(mode="json")
    if args.out:
        _write_json(Path(args.out), payload)
    else:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0 if cert.passed else 1


def _cmd_run_all(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    forensics = probe_safetensors_weights(
        args.model,
        max_shards=args.max_shards,
        sample_elems=args.sample_elems,
    )
    report = inspect_model(args.model, hardware=args.hardware, tensor_forensics=forensics)

    activations = _load_activations_file(args.activations)
    if args.probe_backend == "mlx":
        activations = probe_mlx(args.model, prompts=_parse_prompts(args.prompts))
    elif args.probe_backend == "torch":
        activations = probe_torch(args.model, prompts=_parse_prompts(args.prompts), device=args.device)
    elif args.probe_backend == "http" and args.endpoint and args.endpoint_model:
        activations = probe_http_endpoint(
            args.endpoint,
            model=args.endpoint_model,
            prompts=_parse_prompts(args.prompts),
            api_key=args.api_key,
        )

    frontiers: dict[str, ParetoFrontier] = {}
    rejected_ledger: list[OptimizationTrial] = []

    for pillar_name, runner in (
        ("quant", lambda: _run_quant(report, target_bpw=args.target_bpw, budget_gb=args.memory_budget_gb)),
        ("kv", lambda: _run_kv(report, activations, kv_budget_gb=args.kv_budget_gb)),
        ("route", lambda: _run_route(report, activations)),
        ("spec", lambda: _run_spec(report, activations)),
    ):
        try:
            frontier = runner()
        except (ImportError, ModuleNotFoundError, RuntimeError) as exc:
            report.warnings.append(f"Skipped {pillar_name} forge: {exc}")
            continue
        frontiers[pillar_name] = frontier
        rejected_ledger.extend([t for t in frontier.trials if not t.accepted])

    if args.pos_acts and args.neg_acts:
        try:
            sig = _run_signal(args.pos_acts, args.neg_acts)
            frontiers["signal"] = sig
            rejected_ledger.extend([t for t in sig.trials if not t.accepted])
        except (ImportError, ModuleNotFoundError, RuntimeError) as exc:
            report.warnings.append(f"Skipped signal forge: {exc}")

    recipes: dict[str, EngineRecipe] = {}
    try:
        recipes = _export_recipes(report, frontiers)
    except (ImportError, ModuleNotFoundError, RuntimeError) as exc:
        report.warnings.append(f"Skipped engine exporters: {exc}")

    handoffs = build_kf_handoffs(report, activations=activations, target_backend=args.target_backend)
    write_handoffs_yaml(handoffs, out_dir / "kf_handoffs")

    dossier = FullDossier(
        anatomy=report,
        activations=activations,
        frontiers=frontiers,
        recipes=recipes,
        handoffs=handoffs,
        rejected_ledger=rejected_ledger,
    )
    dossier_path = out_dir / "dossier.json"
    _write_json(dossier_path, dossier.model_dump())

    if not args.no_pdf:
        pdf_path = out_dir / "manual.pdf"
        _render_dossier_pdf(dossier, pdf_path, lang=args.lang, sections=args.sections)
        print(str(pdf_path))
    else:
        print(str(dossier_path))
    return 0


def _add_model_hw_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", required=True, help="Path to HuggingFace checkpoint directory.")
    p.add_argument(
        "--hardware",
        default=None,
        help="Comma-separated preset hardware names or YAML profile paths.",
    )


def _add_probe_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--max-shards", type=int, default=None, help="Limit safetensors shards scanned.")
    p.add_argument(
        "--sample-elems",
        type=int,
        default=262144,
        help="Maximum sampled elements per tensor for streaming forensics.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mf",
        description="ModelForge: CPU model anatomy, static quantization/KV/routing/speculation analysis, and PDF reports.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_inspect = sub.add_parser("inspect", help="Parse config and safetensors headers into anatomy JSON.")
    _add_model_hw_args(p_inspect)
    _add_probe_args(p_inspect)
    p_inspect.add_argument("--with-weights", action="store_true", help="Include streaming tensor SQNR forensics.")
    p_inspect.add_argument("--out", default=None, help="Output JSON path (stdout if omitted).")
    p_inspect.set_defaults(func=_cmd_inspect)

    p_probe = sub.add_parser("probe", help="Run weight or live activation forensics.")
    p_probe.add_argument("--model", required=True, help="Checkpoint path or directory.")
    p_probe.add_argument(
        "--probe-backend",
        choices=("safetensors", "mlx", "torch", "http"),
        default="safetensors",
    )
    _add_probe_args(p_probe)
    p_probe.add_argument("--prompts", default=None, help="Prompt text or newline-delimited prompt file.")
    p_probe.add_argument("--device", default="cpu", help="Device for PyTorch probe backend.")
    p_probe.add_argument("--endpoint", default=None, help="OpenAI-compatible base URL for http probe.")
    p_probe.add_argument("--endpoint-model", default=None, help="Model name for http probe.")
    p_probe.add_argument("--api-key", default=None, help="Optional bearer token for http probe.")
    p_probe.add_argument("--out", default=None, help="Output JSON path.")
    p_probe.set_defaults(func=_cmd_probe)

    p_quant = sub.add_parser("quant", help="Run mixed-precision quantization budget analysis or live MLX quantization.")
    _add_model_hw_args(p_quant)
    _add_probe_args(p_quant)
    p_quant.add_argument("--target-bpw", type=float, default=None, help="Target average bits per weight.")
    p_quant.add_argument("--memory-budget-gb", type=float, default=None, help="Memory ceiling in GiB.")
    p_quant.add_argument("--live-mlx", action="store_true", help="Run real MLX quantization with exact logit KL/PPL/tok/s.")
    p_quant.add_argument("--schemes", default=None, help="Comma-separated MLX quantization schemes (auto-detected if omitted).")
    p_quant.add_argument("--merge-dossier", default=None, help="Optional dossier.json path to merge live_measured MLX trials.")
    p_quant.add_argument("--eval-texts", default=None, help="Prompt/text string or newline-delimited file for live eval.")
    p_quant.add_argument("--export-dir", default=None, help="Directory to save real quantized MLX checkpoint.")
    p_quant.add_argument("--export-scheme", default=None, help="Quantization scheme to export (e.g. mixed_4_6_8).")
    p_quant.add_argument("--out", default=None, help="Output JSON path.")
    p_quant.set_defaults(func=_cmd_quant)

    p_kv = sub.add_parser("kv", help="Run heterogeneous KV cache analysis or live MLX/HTTP evaluation.")
    _add_model_hw_args(p_kv)
    p_kv.add_argument("--activations", default=None, help="Path to ActivationForensics JSON.")
    p_kv.add_argument("--kv-budget-gb", type=float, default=None, help="KV memory budget in GiB.")
    p_kv.add_argument("--live-mlx", action="store_true", help="Run real MLX BF16 vs INT8/INT4 KV cache KL/PPL/needle.")
    p_kv.add_argument("--merge-dossier", default=None, help="Optional dossier.json path to merge live_measured MLX trials.")
    p_kv.add_argument("--live-http", action="store_true", help="Measure real OpenAI-compatible HTTP endpoint A/B.")
    p_kv.add_argument("--eval-texts", default=None, help="Text string or file for live KV KL/PPL eval.")
    p_kv.add_argument("--needle-ctx", type=int, default=2048, help="Approximate tokens per live needle recall test.")
    p_kv.add_argument("--baseline-endpoint", default=None, help="Baseline OpenAI-compatible URL for --live-http.")
    p_kv.add_argument("--baseline-model", default=None, help="Baseline model ID for --live-http.")
    p_kv.add_argument("--endpoint", default=None, help="Candidate OpenAI-compatible URL for --live-http.")
    p_kv.add_argument("--endpoint-model", default=None, help="Candidate model ID for --live-http.")
    p_kv.add_argument("--api-key", default=None, help="Optional bearer token for --live-http.")
    p_kv.add_argument("--out", default=None, help="Output JSON path.")
    p_kv.set_defaults(func=_cmd_kv)

    p_signal = sub.add_parser("signal", help="Run contrastive activation steering vector extraction.")
    p_signal.add_argument("--pos-acts", default=None, help="Path to positive activations .npy [L, N, D].")
    p_signal.add_argument("--neg-acts", default=None, help="Path to negative activations .npy [L, N, D].")
    p_signal.add_argument("--live-mlx", action="store_true", help="Extract real per-layer hidden states and steering vectors via MLX.")
    p_signal.add_argument("--merge-dossier", default=None, help="Optional dossier.json path to merge live_measured MLX trials.")
    p_signal.add_argument("--model", default=None, help="Checkpoint path for --live-mlx steering extraction.")
    p_signal.add_argument("--pos-prompts", default=None, help="Positive prompts string or file for --live-mlx.")
    p_signal.add_argument("--neg-prompts", default=None, help="Negative prompts string or file for --live-mlx.")
    p_signal.add_argument("--export-npz", default=None, help="Optional output .npz path for steering vectors.")
    p_signal.add_argument("--out", default=None, help="Output JSON path.")
    p_signal.set_defaults(func=_cmd_signal)

    p_route = sub.add_parser("route", help="Run MoE routing redundancy and dynamic top-k analysis.")
    _add_model_hw_args(p_route)
    p_route.add_argument("--activations", default=None, help="Path to ActivationForensics JSON.")
    p_route.add_argument("--live-http", action="store_true", help="Measure real OpenAI-compatible HTTP endpoint A/B.")
    p_route.add_argument("--baseline-endpoint", default=None, help="Baseline OpenAI-compatible URL for --live-http.")
    p_route.add_argument("--baseline-model", default=None, help="Baseline model ID for --live-http.")
    p_route.add_argument("--endpoint", default=None, help="Candidate OpenAI-compatible URL for --live-http.")
    p_route.add_argument("--endpoint-model", default=None, help="Candidate model ID for --live-http.")
    p_route.add_argument("--api-key", default=None, help="Optional bearer token for --live-http.")
    p_route.add_argument("--out", default=None, help="Output JSON path.")
    p_route.set_defaults(func=_cmd_route)

    p_spec = sub.add_parser("spec", help="Run speculative decoding draft-width analysis.")
    _add_model_hw_args(p_spec)
    p_spec.add_argument("--live-http", action="store_true", help="Measure real OpenAI-compatible HTTP endpoint A/B.")
    p_spec.add_argument("--baseline-endpoint", default=None, help="Baseline OpenAI-compatible URL for --live-http.")
    p_spec.add_argument("--baseline-model", default=None, help="Baseline model ID for --live-http.")
    p_spec.add_argument("--endpoint", default=None, help="Candidate OpenAI-compatible URL for --live-http.")
    p_spec.add_argument("--endpoint-model", default=None, help="Candidate model ID for --live-http.")
    p_spec.add_argument("--api-key", default=None, help="Optional bearer token for --live-http.")
    p_spec.add_argument("--out", default=None, help="Output JSON path.")
    p_spec.set_defaults(func=_cmd_spec)

    p_bridge = sub.add_parser("bridge", help="Emit KernelForge YAML campaign handoff specs.")
    _add_model_hw_args(p_bridge)
    _add_probe_args(p_bridge)
    p_bridge.add_argument("--with-weights", action="store_true", help="Include streaming tensor outliers.")
    p_bridge.add_argument("--activations", default=None, help="Optional ActivationForensics JSON.")
    p_bridge.add_argument("--target-backend", default=None, help="Override backend (cuda/metal/rocm).")
    p_bridge.add_argument("--out-dir", default=None, help="Directory to write campaign YAML files.")
    p_bridge.add_argument("--out", default=None, help="Output JSON manifest path.")
    p_bridge.set_defaults(func=_cmd_bridge)

    p_report = sub.add_parser("report", help="Render a FullDossier JSON into a PDF technical manual.")
    p_report.add_argument("--dossier", required=True, help="Path to FullDossier JSON.")
    p_report.add_argument("--out", required=True, help="Destination PDF path.")
    p_report.add_argument("--lang", choices=("zh", "en"), default="zh", help="Report language.")
    p_report.add_argument(
        "--sections",
        default="auto",
        help="Dynamic section composer: auto, all, or comma-separated keys.",
    )
    p_report.set_defaults(func=_cmd_report)

    p_verify = sub.add_parser("verify", help="Run mechanical verification on a dossier and optional live endpoint.")
    p_verify.add_argument("--dossier", required=True, help="Path to FullDossier JSON.")
    p_verify.add_argument("--model", default=None, help="Optional checkpoint dir to cross-check safetensors headers.")
    p_verify.add_argument("--endpoint", default=None, help="Optional OpenAI-compatible base URL for live checks.")
    p_verify.add_argument("--endpoint-model", default=None, help="Model ID for --endpoint.")
    p_verify.add_argument("--baseline-endpoint", default=None, help="Optional baseline endpoint URL.")
    p_verify.add_argument("--baseline-model", default=None, help="Optional baseline model ID.")
    p_verify.add_argument("--api-key", default=None, help="Optional bearer token.")
    p_verify.add_argument("--needle-ctx", type=int, default=2048, help="Approximate tokens per needle test.")
    p_verify.add_argument("--needle-cases", type=int, default=2, help="Number of randomized-nonce needle tests.")
    p_verify.add_argument("--require-live", action="store_true", help="Exit non-zero if no live endpoint is given.")
    p_verify.add_argument("--out", default=None, help="Optional output JSON certificate path.")
    p_verify.set_defaults(func=_cmd_verify)

    p_all = sub.add_parser("run-all", help="Execute anatomy, probes, forges, bridge, and PDF dossier.")
    _add_model_hw_args(p_all)
    _add_probe_args(p_all)
    p_all.add_argument("--out-dir", required=True, help="Directory for dossier.json, YAML handoffs, and PDF.")
    p_all.add_argument("--probe-backend", choices=("none", "mlx", "torch", "http"), default="none")
    p_all.add_argument("--activations", default=None, help="Precomputed ActivationForensics JSON.")
    p_all.add_argument("--prompts", default=None, help="Prompt text or file for live probes.")
    p_all.add_argument("--device", default="cpu", help="Device for PyTorch probe.")
    p_all.add_argument("--endpoint", default=None, help="OpenAI-compatible base URL.")
    p_all.add_argument("--endpoint-model", default=None, help="Model name for http probe.")
    p_all.add_argument("--api-key", default=None, help="Optional bearer token for http probe.")
    p_all.add_argument("--target-bpw", type=float, default=None)
    p_all.add_argument("--memory-budget-gb", type=float, default=None)
    p_all.add_argument("--kv-budget-gb", type=float, default=None)
    p_all.add_argument("--pos-acts", default=None)
    p_all.add_argument("--neg-acts", default=None)
    p_all.add_argument("--target-backend", default=None)
    p_all.add_argument("--lang", choices=("zh", "en"), default="zh")
    p_all.add_argument(
        "--sections",
        default="auto",
        help="Dynamic section composer: auto, all, or comma-separated keys.",
    )
    p_all.add_argument("--no-pdf", action="store_true", help="Skip Chrome PDF rendering.")
    p_all.set_defaults(func=_cmd_run_all)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as exc:
        print(f"mf error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
