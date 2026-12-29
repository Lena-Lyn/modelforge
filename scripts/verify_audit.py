#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Standalone CLI wrapper running mechanical verification on a ModelForge dossier."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from modelforge.judges.verify import verify_dossier


def main() -> int:
    parser = argparse.ArgumentParser(description="Mechanical audit verifier for ModelForge.")
    parser.add_argument("--dossier", required=True, type=Path)
    parser.add_argument("--model", default=None, type=Path)
    parser.add_argument("--endpoint", default=None)
    parser.add_argument("--endpoint-model", default=None)
    parser.add_argument("--baseline-endpoint", default=None)
    parser.add_argument("--baseline-model", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--needle-ctx", type=int, default=2048)
    parser.add_argument("--needle-cases", type=int, default=2)
    parser.add_argument("--require-live", action="store_true")
    args = parser.parse_args()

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
    print(json.dumps(cert.model_dump(mode="json"), indent=2, ensure_ascii=False))
    return 0 if cert.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
