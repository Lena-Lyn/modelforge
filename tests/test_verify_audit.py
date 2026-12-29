# SPDX-License-Identifier: Apache-2.0
"""Tests for ModelForge standalone mechanical audit verifier (`mf verify`)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import httpx

from modelforge.cli import main as mf_main
from modelforge.judges.verify import verify_dossier
from modelforge.schema import FullDossier, ModelAnatomyReport, OptimizationTrial, ParetoFrontier


def _write_dossier(tmp_path: Path, trials: list[OptimizationTrial]) -> Path:
    anatomy = ModelAnatomyReport(
        model_id="test/model",
        architecture="TestForCausalLM",
        total_params=1000,
        active_params_tok1=1000,
        total_bytes=2000,
        engram_bytes=0,
        kv_bytes_per_tok=64,
        active_bytes_tok1=2000,
        active_flops_tok1=2000.0,
    )
    dossier = FullDossier(
        anatomy=anatomy,
        frontiers={"quant": ParetoFrontier(pillar="quant", trials=trials)},
        rejected_ledger=[t for t in trials if not t.accepted],
    )
    p = tmp_path / "dossier.json"
    p.write_text(dossier.model_dump_json(indent=2), encoding="utf-8")
    return p


def test_verify_dossier_catches_proxy_masquerading(tmp_path: Path) -> None:
    clean_p = _write_dossier(
        tmp_path,
        [
            OptimizationTrial(
                pillar="quant",
                trial_id="q1",
                accepted=True,
                verification_mode="offline_analytical",
                metrics={"estimated_kl_proxy": 0.01},
                reason="offline_analytical_candidate: passed offline analytical bounds",
            )
        ],
    )
    cert_ok = verify_dossier(clean_p)
    assert cert_ok.passed is True
    assert cert_ok.offline_trials == 1
    assert cert_ok.live_trials == 0
    assert cert_ok.proxy_masquerade_errors == 0

    strict = verify_dossier(clean_p, require_live=True)
    assert strict.passed is False

    bad_p = tmp_path / "bad.json"
    bad_p.write_text(
        FullDossier(
            anatomy=ModelAnatomyReport(
                model_id="test/bad",
                architecture="TestForCausalLM",
                total_params=1,
                active_params_tok1=1,
                total_bytes=2,
                engram_bytes=0,
                kv_bytes_per_tok=0,
                active_bytes_tok1=2,
                active_flops_tok1=2.0,
            ),
            frontiers={
                "quant": ParetoFrontier(
                    pillar="quant",
                    trials=[
                        OptimizationTrial(
                            pillar="quant",
                            trial_id="fake-kl",
                            accepted=True,
                            verification_mode="offline_analytical",
                            metrics={"kl_delta": 0.001, "needle_recall": 1.0},
                            reason="accepted: all zero-regression gates passed",
                        )
                    ],
                )
            },
        ).model_dump_json(),
        encoding="utf-8",
    )
    cert_bad = verify_dossier(bad_p)
    assert cert_bad.passed is False
    assert cert_bad.proxy_masquerade_errors >= 2


def test_verify_dossier_live_endpoint_with_mock_transport(tmp_path: Path) -> None:
    dossier_p = _write_dossier(tmp_path, [])

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        prompt = body["messages"][0]["content"]
        if "137 * 241" in prompt:
            reply = "33017"
        elif "19 + 23" in prompt:
            reply = '{"ok": true, "sum": 42}'
        else:
            m_key = re.search(r"record\s+(MF_KEY_\d+_\d+)", prompt)
            key = m_key.group(1) if m_key else ""
            m_code = re.search(rf"\[RECORD {re.escape(key)}\] Verification code is ([A-Z0-9-]+)\.", prompt)
            reply = m_code.group(1) if m_code else "MISS"
        sse = (
            f'data: {{"model":"m","choices":[{{"delta":{{"content":{json.dumps(reply)}}},"finish_reason":"stop"}}]}}\n'
            'data: {"model":"m","choices":[],"usage":{"prompt_tokens":10,"completion_tokens":3}}\n'
            "data: [DONE]\n"
        )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse.encode("utf-8"))

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        cert = verify_dossier(
            dossier_p,
            endpoint="http://127.0.0.1:9999",
            endpoint_model="m",
            needle_ctx=256,
            needle_cases=2,
            http_client=client,
        )
    assert cert.passed is True
    assert cert.live_metrics["math_ok"] is True
    assert cert.live_metrics["determinism_ok"] is True
    assert cert.live_metrics["json_valid"] is True
    assert cert.live_metrics["needle_recall"] == 1.0


def test_mf_verify_cli(tmp_path: Path, capsys) -> None:
    dossier_p = _write_dossier(tmp_path, [])
    rc = mf_main(["verify", "--dossier", str(dossier_p)])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["passed"] is True
