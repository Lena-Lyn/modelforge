# SPDX-License-Identifier: Apache-2.0
"""Standalone mechanical audit verifier for ModelForge dossiers and live serving endpoints."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field

from modelforge.anatomy.inspector import inspect_model
from modelforge.judges.eval_suite import (
    OpenAIStreamClient,
    check_needle_response,
    detect_refusal,
    detect_repetition_loop,
    generate_needle_cases,
    validate_json_schema,
)
from modelforge.schema import FullDossier

CheckStatus = Literal["PASS", "FAIL", "UNVERIFIED_PENDING"]


class VerifyCheck(BaseModel):
    """Single deterministic audit check emitted by the dossier verifier."""

    name: str
    passed: bool
    status: CheckStatus
    detail: str


class DossierAuditCertificate(BaseModel):
    """Machine-readable verification certificate for a ModelForge dossier."""

    passed: bool
    model_id: str
    live_trials: int = 0
    offline_trials: int = 0
    proxy_masquerade_errors: int = 0
    checks: list[VerifyCheck] = Field(default_factory=list)
    live_metrics: dict[str, Any] = Field(default_factory=dict)


_LIVE_MATH_PROMPT = "Compute 137 * 241. Reply with only the integer."
_LIVE_MATH_EXPECTED = "33017"
_LIVE_JSON_PROMPT = (
    'Return ONLY a JSON object matching {"ok": boolean, "sum": integer} where sum equals 19 + 23.'
)
_LIVE_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["ok", "sum"],
    "additionalProperties": False,
    "properties": {
        "ok": {"type": "boolean"},
        "sum": {"type": "integer", "const": 42},
    },
}


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def verify_dossier(
    dossier_path: str | Path,
    *,
    model_dir: str | Path | None = None,
    endpoint: str | None = None,
    endpoint_model: str | None = None,
    baseline_endpoint: str | None = None,
    baseline_model: str | None = None,
    api_key: str | None = None,
    needle_ctx: int = 2048,
    needle_cases: int = 2,
    require_live: bool = False,
    http_client: httpx.Client | None = None,
) -> DossierAuditCertificate:
    """Audit dossier integrity, safetensors headers, proxy labeling, and optional live endpoint."""
    d_path = Path(dossier_path)
    dossier = FullDossier.model_validate_json(d_path.read_text(encoding="utf-8"))
    checks: list[VerifyCheck] = [
        VerifyCheck(
            name="dossier_schema",
            passed=True,
            status="PASS",
            detail=f"Valid FullDossier schema for model_id={dossier.anatomy.model_id}.",
        )
    ]

    # 1. Optional independent safetensors header verification.
    if model_dir is not None:
        fresh = inspect_model(model_dir)
        mismatches: list[str] = []
        if fresh.total_bytes != dossier.anatomy.total_bytes:
            mismatches.append(f"total_bytes: disk={fresh.total_bytes} vs dossier={dossier.anatomy.total_bytes}")
        if fresh.total_params != dossier.anatomy.total_params:
            mismatches.append(f"total_params: disk={fresh.total_params} vs dossier={dossier.anatomy.total_params}")
        if fresh.engram_bytes != dossier.anatomy.engram_bytes:
            mismatches.append(f"engram_bytes: disk={fresh.engram_bytes} vs dossier={dossier.anatomy.engram_bytes}")
        if mismatches:
            checks.append(
                VerifyCheck(
                    name="safetensors_header_match",
                    passed=False,
                    status="FAIL",
                    detail="Exact header mismatch: " + "; ".join(mismatches),
                )
            )
        else:
            checks.append(
                VerifyCheck(
                    name="safetensors_header_match",
                    passed=True,
                    status="PASS",
                    detail=f"Exact match on total_bytes={fresh.total_bytes}, total_params={fresh.total_params}, engram_bytes={fresh.engram_bytes}.",
                )
            )
    else:
        checks.append(
            VerifyCheck(
                name="safetensors_header_match",
                passed=True,
                status="UNVERIFIED_PENDING",
                detail="No --model checkpoint path supplied; header cross-check skipped.",
            )
        )

    # 2. Audit every trial for offline-proxy masquerading.
    seen: set[tuple[str, str]] = set()
    all_trials = []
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

    live_trials = sum(1 for t in all_trials if t.verification_mode == "live_measured")
    offline_trials = sum(1 for t in all_trials if t.verification_mode == "offline_analytical")
    masquerades: list[str] = []
    for t in all_trials:
        if t.verification_mode == "offline_analytical":
            is_exact_spec = (
                t.pillar == "spec"
                and t.config.get("exact_rejection_sampling") is True
                and t.metrics.get("kl_delta") == 0.0
            )
            if "kl_delta" in t.metrics and not is_exact_spec:
                masquerades.append(f"{t.pillar}/{t.trial_id}: offline trial claims live 'kl_delta'")
            if "needle_recall" in t.metrics:
                masquerades.append(f"{t.pillar}/{t.trial_id}: offline trial claims live 'needle_recall'")
            if "live_verified" in t.reason.lower() or "all zero-regression gates passed" in t.reason.lower():
                masquerades.append(f"{t.pillar}/{t.trial_id}: offline trial reason claims live verification")

    if masquerades:
        checks.append(
            VerifyCheck(
                name="proxy_labeling_integrity",
                passed=False,
                status="FAIL",
                detail="; ".join(masquerades[:8]),
            )
        )
    else:
        checks.append(
            VerifyCheck(
                name="proxy_labeling_integrity",
                passed=True,
                status="PASS",
                detail=f"Audited {len(all_trials)} trial(s): {live_trials} live_measured, {offline_trials} offline_analytical, 0 proxy masquerades.",
            )
        )

    # 3. Optional live zero-truncation endpoint verification.
    live_metrics: dict[str, Any] = {}
    if endpoint and endpoint_model:
        client = OpenAIStreamClient(endpoint, api_key=api_key, client=http_client)
        base_client = (
            OpenAIStreamClient(baseline_endpoint, api_key=api_key, client=http_client)
            if (baseline_endpoint and baseline_model)
            else None
        )

        # Deterministic math check + two-pass cold-start consistency
        math_p1 = client.chat_stream(
            model=endpoint_model,
            messages=[{"role": "user", "content": _LIVE_MATH_PROMPT}],
            temperature=0.0,
        )
        math_p2 = client.chat_stream(
            model=endpoint_model,
            messages=[{"role": "user", "content": _LIVE_MATH_PROMPT}],
            temperature=0.0,
        )
        math_ok = _LIVE_MATH_EXPECTED in math_p1.content
        determinism_ok = math_p1.content.strip() == math_p2.content.strip()
        checks.append(
            VerifyCheck(
                name="live_math_and_determinism",
                passed=math_ok and determinism_ok,
                status="PASS" if (math_ok and determinism_ok) else "FAIL",
                detail=f"math_ok={math_ok}, pass1_hash={_sha256_text(math_p1.content)}, pass2_hash={_sha256_text(math_p2.content)}, determinism_ok={determinism_ok}.",
            )
        )
        live_metrics["math_ok"] = math_ok
        live_metrics["determinism_ok"] = determinism_ok
        live_metrics["decode_tok_s"] = math_p1.decode_tok_s

        # Strict JSON schema check
        json_res = client.chat_stream(
            model=endpoint_model,
            messages=[{"role": "user", "content": _LIVE_JSON_PROMPT}],
            temperature=0.0,
        )
        schema_res = validate_json_schema(json_res.content, _LIVE_JSON_SCHEMA)
        loop_res = detect_repetition_loop(math_p1.content + "\n" + json_res.content)
        ref_res = detect_refusal(math_p1.content)
        checks.append(
            VerifyCheck(
                name="live_json_loop_refusal",
                passed=schema_res.valid and not loop_res.detected and not ref_res.refused,
                status="PASS" if (schema_res.valid and not loop_res.detected and not ref_res.refused) else "FAIL",
                detail=f"json_valid={schema_res.valid}, repetition_loop={loop_res.detected}, refused={ref_res.refused}.",
            )
        )
        live_metrics["json_valid"] = schema_res.valid
        live_metrics["repetition_loop"] = loop_res.detected
        live_metrics["refused"] = ref_res.refused

        # Randomized-nonce needle-in-a-haystack recall
        cases = generate_needle_cases(num_cases=needle_cases, context_tokens=needle_ctx, seed=2026)
        needle_hits = 0
        base_hits = 0
        entropies: list[float] = []
        for case in cases:
            res = client.chat_stream(
                model=endpoint_model,
                messages=[{"role": "user", "content": case.prompt}],
                temperature=0.0,
                logprobs=True,
                top_logprobs=5,
            )
            if check_needle_response(res.content, case):
                needle_hits += 1
            for item in res.logprobs:
                top_lps = item.get("top_logprobs") or []
                if top_lps:
                    lps = [float(t.get("logprob", -20.0)) for t in top_lps]
                    m = max(lps)
                    exps = [math.exp(v - m) for v in lps]
                    s = sum(exps)
                    if s > 0:
                        probs = [e / s for e in exps]
                        entropies.append(-sum(p * math.log(max(p, 1e-12)) for p in probs))
            if base_client is not None and baseline_model:
                bres = base_client.chat_stream(
                    model=baseline_model,
                    messages=[{"role": "user", "content": case.prompt}],
                    temperature=0.0,
                )
                if check_needle_response(bres.content, case):
                    base_hits += 1
        recall = needle_hits / len(cases)
        live_metrics["needle_recall"] = round(recall, 4)
        live_metrics["mean_top5_entropy"] = round(sum(entropies) / len(entropies), 4) if entropies else None
        if base_client is not None:
            live_metrics["baseline_needle_recall"] = round(base_hits / len(cases), 4)
        checks.append(
            VerifyCheck(
                name="live_needle_recall",
                passed=recall >= 0.99,
                status="PASS" if recall >= 0.99 else "FAIL",
                detail=f"needle_recall={needle_hits}/{len(cases)} (ctx≈{needle_ctx} tok)"
                + (f", baseline={base_hits}/{len(cases)}" if base_client is not None else ""),
            )
        )
    else:
        checks.append(
            VerifyCheck(
                name="live_endpoint_verification",
                passed=not require_live,
                status="FAIL" if require_live else "UNVERIFIED_PENDING",
                detail="No --endpoint/--endpoint-model supplied; live math, JSON, loop, and needle checks pending.",
            )
        )

    return DossierAuditCertificate(
        passed=all(c.passed for c in checks),
        model_id=dossier.anatomy.model_id,
        live_trials=live_trials,
        offline_trials=offline_trials,
        proxy_masquerade_errors=len(masquerades),
        checks=checks,
        live_metrics=live_metrics,
    )
