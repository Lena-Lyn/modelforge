# Verification Guide

Offline analytical simulations cannot prove that a quantized, pruned, or steered model preserves accuracy. ModelForge enforces strict separation between offline estimates and live measurements.

## Run the Mechanical Auditor (`mf verify`)

Offline integrity and safetensors header cross-check:

```bash
uv run mf verify \
  --dossier ./runs/my-model/dossier.json \
  --model /path/to/checkpoint
```

With live OpenAI-compatible serving endpoint checks (deterministic math, two-pass exact match, strict JSON schema, repetition-loop check, refusal check, randomized-nonce needle-in-a-haystack recall, and top-5 logprob entropy):

```bash
uv run mf verify \
  --dossier ./runs/my-model/dossier.json \
  --model /path/to/checkpoint \
  --endpoint http://127.0.0.1:8080 \
  --endpoint-model your-model-id \
  --needle-ctx 4096 \
  --needle-cases 3 \
  --require-live \
  --out ./runs/my-model/audit_certificate.json
```

The standalone wrapper `scripts/verify_audit.py` accepts the same flags and exits `0` only if every required check passes.

## What Fails `mf verify`

- Any mismatch between `dossier.json` and raw `safetensors` headers on `total_bytes`, `total_params`, or `engram_bytes`.
- Any trial marked `verification_mode: "offline_analytical"` that reports live metric names (`kl_delta` or `needle_recall`, except exact rejection sampling with `kl_delta: 0.0`) or claims `live_verified`.
- Missing live endpoint when `--require-live` is supplied.
- Any live math failure, non-deterministic output across two `temperature=0.0` runs, invalid JSON schema output, repetition loop, unexpected refusal, or missed/decoy-leaking needle code.
