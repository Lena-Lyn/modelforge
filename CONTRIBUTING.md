# Contributing to ModelForge

Thank you for contributing to ModelForge.

## Local Setup

```bash
bash scripts/bootstrap.sh
```

## Checks Required Before Opening a Pull Request

```bash
uv run ruff check src tests scripts
uv run pytest -v
```

## Repository Standards

1. **No personal or private data**: Do not commit local file paths, IP addresses, usernames, credentials, or private model identifiers. `tests/test_oss_hygiene.py` enforces this automatically.
2. **Keep offline estimates separate from live measurements**: Offline analytical trials must set `verification_mode="offline_analytical"` and use proxy metric names (`estimated_kl_proxy`, `estimated_recall_proxy`). Reserve `kl_delta`, `needle_recall`, and `verification_mode="live_measured"` strictly for measurements returned by an actual model run or evaluator callback.
3. **No output or reasoning truncation**: Request payloads sent to model endpoints must never inject output-length caps or disable reasoning traces.
4. **Plain technical writing**: Document what code measures, its exact assumptions, and what remains unverified.
