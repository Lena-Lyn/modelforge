"""Comprehensive tests for ModelForge anatomy, streaming probes, bridge, and CLI."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import yaml
from safetensors.numpy import save_file

from modelforge.anatomy.inspector import (
    inspect_model,
    read_safetensors_header,
    read_safetensors_headers,
)
from modelforge.anatomy.probes import (
    compute_sqnr_db_by_format,
    probe_safetensors_weights,
)
from modelforge.bridge.kf_bridge import build_kf_handoffs, write_handoffs_yaml
from modelforge.cli import main as cli_main
from modelforge.config import (
    PRESET_HARDWARE,
    load_hardware_profile,
    load_hardware_profiles,
    load_yaml_hardware,
)
from modelforge.schema import ActivationForensics, MoeRoutingProfile


def _write_dense_checkpoint(root: Path, with_weights: bool = True) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "_name_or_path": "synthetic-dense-4l",
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 4,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "vocab_size": 512,
        "tie_word_embeddings": True,
        "torch_dtype": "bfloat16",
    }
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    if with_weights:
        rng = np.random.default_rng(7)
        tensors: dict[str, np.ndarray] = {
            "model.embed_tokens.weight": rng.normal(0.0, 0.02, (512, 128)).astype(np.float32),
        }
        for i in range(4):
            tensors[f"model.layers.{i}.self_attn.q_proj.weight"] = rng.normal(
                0.0, 0.02, (128, 128)
            ).astype(np.float32)
            tensors[f"model.layers.{i}.self_attn.k_proj.weight"] = rng.normal(
                0.0, 0.02, (32, 128)
            ).astype(np.float32)
            tensors[f"model.layers.{i}.self_attn.v_proj.weight"] = rng.normal(
                0.0, 0.02, (32, 128)
            ).astype(np.float32)
            tensors[f"model.layers.{i}.self_attn.o_proj.weight"] = rng.normal(
                0.0, 0.02, (128, 128)
            ).astype(np.float32)
            tensors[f"model.layers.{i}.mlp.gate_proj.weight"] = rng.normal(
                0.0, 0.02, (256, 128)
            ).astype(np.float32)
            tensors[f"model.layers.{i}.mlp.up_proj.weight"] = rng.normal(
                0.0, 0.02, (256, 128)
            ).astype(np.float32)
            tensors[f"model.layers.{i}.mlp.down_proj.weight"] = rng.normal(
                0.0, 0.02, (128, 256)
            ).astype(np.float32)
        # Inject strong outlier into layer 2 down_proj to verify outlier detection.
        arr = tensors["model.layers.2.mlp.down_proj.weight"].copy()
        arr[0, 0] = 5.0
        tensors["model.layers.2.mlp.down_proj.weight"] = arr
        save_file(tensors, str(root / "model.safetensors"))
    return root


def _write_moe_engram_checkpoint(root: Path, huge_overflow: bool = False) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "_name_or_path": "synthetic-moe-384-engram",
        "architectures": ["SyntheticMoEForCausalLM"],
        "model_type": "synthetic_moe",
        "hidden_size": 4096 if huge_overflow else 256,
        "intermediate_size": 12288 if huge_overflow else 512,
        "moe_intermediate_size": 1024 if huge_overflow else 256,
        "num_hidden_layers": 48 if huge_overflow else 4,
        "num_attention_heads": 32 if huge_overflow else 8,
        "num_key_value_heads": 8 if huge_overflow else 2,
        "head_dim": 128 if huge_overflow else 32,
        "vocab_size": 128000 if huge_overflow else 1024,
        "num_local_experts": 384,
        "num_experts_per_tok": 8,
        "n_shared_experts": 1,
        "engram_vocab_size": 8_000_000 if huge_overflow else 8192,
        "engram_dim": 4096 if huge_overflow else 256,
        "engram_layers": [0, 1],
        "kv_lora_rank": 512 if huge_overflow else 64,
        "qk_nope_head_dim": 128 if huge_overflow else 24,
        "qk_rope_head_dim": 64 if huge_overflow else 8,
        "v_head_dim": 128 if huge_overflow else 32,
        "num_nextn_predict_layers": 1,
        "torch_dtype": "bfloat16",
    }
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    return root


def _write_hybrid_gdn_checkpoint(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "_name_or_path": "synthetic-hybrid-gdn",
        "architectures": ["HybridGDNForCausalLM"],
        "model_type": "hybrid_gdn",
        "hidden_size": 512,
        "intermediate_size": 1536,
        "num_hidden_layers": 8,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "linear_num_key_heads": 4,
        "linear_num_value_heads": 8,
        "linear_key_head_dim": 64,
        "linear_value_head_dim": 64,
        "linear_conv_kernel_dim": 4,
        "full_attention_interval": 4,
        "vocab_size": 2048,
        "torch_dtype": "bfloat16",
    }
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    return root


def test_hardware_presets_and_yaml_loader(tmp_path: Path) -> None:
    assert "m3_ultra_80c" in PRESET_HARDWARE
    assert "rtx5090_sm120" in PRESET_HARDWARE
    m3 = load_hardware_profile("m3_ultra_80c")
    assert m3.dram_bw_gb_s == pytest.approx(686.10)
    assert m3.compute_tflops_bf16 == pytest.approx(27.54)
    assert m3.wired_limit_gb == pytest.approx(464.0)
    assert m3.slc_or_l2_mb == pytest.approx(32.0)

    rtx = load_hardware_profile("rtx5090_sm120")
    assert rtx.supports_fp4 is True
    assert rtx.supports_fp8 is True

    yaml_file = tmp_path / "hw.yaml"
    yaml_file.write_text(
        yaml.safe_dump(
            {
                "profiles": {
                    "custom_node": {
                        "backend": "cuda",
                        "compute_tflops_bf16": 500.0,
                        "dram_bw_gb_s": 2400.0,
                        "slc_or_l2_mb": 64.0,
                        "memory_capacity_gb": 48.0,
                        "wired_limit_gb": 46.0,
                        "supports_fp4": True,
                        "supports_fp8": True,
                        "supports_nax": False,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    loaded = load_yaml_hardware(yaml_file)
    assert len(loaded) == 1
    assert loaded[0].name == "custom_node"
    multi = load_hardware_profiles([str(yaml_file), "m3_ultra_80c"])
    assert set(multi) == {"custom_node", "m3_ultra_80c"}


def test_dense_checkpoint_header_and_exact_kv_math(tmp_path: Path) -> None:
    ckpt = _write_dense_checkpoint(tmp_path / "dense", with_weights=True)
    header = read_safetensors_header(ckpt / "model.safetensors")
    assert "model.layers.0.self_attn.q_proj.weight" in header
    meta, shard_map, warnings = read_safetensors_headers(ckpt)
    assert not warnings
    assert shard_map["model.embed_tokens.weight"] == "model.safetensors"
    assert len(meta) == 1 + 4 * 7

    report = inspect_model(ckpt, hardware="m3_ultra_80c")
    # 4 layers * 2 (K+V) * 2 kv_heads * 16 head_dim * 2 bytes (BF16) = 512 bytes/tok.
    assert report.kv_bytes_per_tok == 512
    assert report.kv_gb_by_ctx["1048576"] == pytest.approx(
        (512 * 1048576) / (1024**3), rel=1e-4
    )
    assert report.total_bytes > 0
    assert report.rooflines["m3_ultra_80c"].fits_wired is True
    assert report.rooflines["m3_ultra_80c"].is_memory_bound is True
    assert len(report.fanout_curve) == 10
    assert all(pt.bw_penalty_ratio == pytest.approx(1.0) for pt in report.fanout_curve)


def test_streaming_probes_and_sqnr_ordering(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    gaussian = rng.normal(0.0, 0.05, 65536).astype(np.float32)
    sqnr = compute_sqnr_db_by_format(gaussian)
    assert sqnr["FP8_E4M3"] > sqnr["INT4_G32"] > sqnr["INT3_G32"] > sqnr["INT2_G32"]
    assert sqnr["NVFP4"] > sqnr["MXFP4"]
    assert sqnr["INT4_G32"] >= sqnr["INT4_G64"]

    ckpt = _write_dense_checkpoint(tmp_path / "dense_probe", with_weights=True)
    forensics = probe_safetensors_weights(ckpt, sample_elems=32768)
    assert len(forensics) > 0
    down2 = next(t for t in forensics if t.name == "model.layers.2.mlp.down_proj.weight")
    assert down2.layer_idx == 2
    assert down2.outlier_ratio > 20.0
    assert down2.kurtosis > 30.0
    assert down2.sqnr_db_by_format["FP8_E4M3"] > down2.sqnr_db_by_format["INT2_G32"]

    report = inspect_model(ckpt, hardware="rtx5090_sm120", tensor_forensics=forensics)
    assert any("outlier" in v.title.lower() for v in report.verdicts)


def test_bf16_raw_safetensors_streaming(tmp_path: Path) -> None:
    # Build a minimal valid BF16 safetensors file directly without torch.
    rng = np.random.default_rng(123)
    f32 = rng.normal(0.0, 0.03, (128, 128)).astype(np.float32)
    bf16_u16 = (f32.view(np.uint32) >> 16).astype(np.uint16)
    payload = bf16_u16.tobytes()
    header = json.dumps(
        {
            "model.layers.0.mlp.up_proj.weight": {
                "dtype": "BF16",
                "shape": [128, 128],
                "data_offsets": [0, len(payload)],
            }
        }
    ).encode("utf-8")
    pad = (8 - (len(header) % 8)) % 8
    header += b" " * pad
    st_path = tmp_path / "model.safetensors"
    with st_path.open("wb") as fh:
        fh.write(len(header).to_bytes(8, "little"))
        fh.write(header)
        fh.write(payload)

    stats = probe_safetensors_weights(tmp_path, sample_elems=16384)
    assert len(stats) == 1
    assert stats[0].dtype == "BF16"
    assert stats[0].rms == pytest.approx(0.03, abs=0.004)
    assert stats[0].sqnr_db_by_format["FP8_E4M3"] > stats[0].sqnr_db_by_format["INT4_G32"]


def test_moe_384_engram_fanout_and_wired_overflow(tmp_path: Path) -> None:
    ckpt = _write_moe_engram_checkpoint(tmp_path / "moe_huge", huge_overflow=True)
    report = inspect_model(ckpt, hardware="m3_ultra_80c")

    # Verify exact coupon-collector formula: E_eff(M) = E * (1 - (1 - k/E)^M).
    e, k = 384.0, 8.0
    for pt in report.fanout_curve:
        expected = e * (1.0 - (1.0 - k / e) ** pt.draft_width)
        assert pt.expected_active_experts == pytest.approx(expected, rel=1e-3, abs=1e-3)
        assert pt.bw_penalty_ratio == pytest.approx(max(1.0, expected / k), rel=1e-3, abs=1e-3)

    # Verify prefill chunk scaling monotonicity & MoE tile starvation at small chunk.
    assert report.prefill_scaling[0].chunk_tokens == 256
    assert report.prefill_scaling[0].mma_tile_util_pct < 20.0
    assert report.prefill_scaling[-1].chunk_tokens == 4096
    assert report.prefill_scaling[-1].tokens_per_expert > report.prefill_scaling[0].tokens_per_expert

    # Massive BF16 MoE-384 + Engram must overflow M3 Ultra 464 GiB wired limit.
    roof = report.rooflines["m3_ultra_80c"]
    assert roof.fits_wired is False
    assert roof.wired_overflow_gb > 0.0
    assert any(
        v.category == "bloat" and v.severity == "critical" and "overflow" in v.title.lower()
        for v in report.verdicts
    )
    assert any("engram" in v.title.lower() and v.category == "brilliance" for v in report.verdicts)
    assert any("mla" in v.title.lower() for v in report.verdicts)
    assert any("draft" in v.title.lower() for v in report.verdicts)
    assert report.engram_bytes > 0
    assert report.active_params_tok1 < report.total_params * 0.15


def test_hybrid_gdn_kv_savings_and_bridge_yaml(tmp_path: Path) -> None:
    ckpt = _write_hybrid_gdn_checkpoint(tmp_path / "hybrid_gdn")
    report = inspect_model(ckpt, hardware=["rtx5090_sm120", "m3_ultra_80c"])

    gdn_layers = [layer for layer in report.layers if layer.layer_type == "gdn"]
    attn_layers = [layer for layer in report.layers if layer.layer_type != "gdn"]
    assert len(gdn_layers) == 6
    assert len(attn_layers) == 2
    assert all(layer.kv_bytes_per_tok == 0 for layer in gdn_layers)
    # Only 2 full-attention layers carry KV: 2 * (2 * 2 * 64 * 2) = 1024 bytes/tok.
    assert report.kv_bytes_per_tok == 1024
    assert any("gdn" in v.title.lower() for v in report.verdicts)

    # Ensure KernelForge bridge emits valid parseable YAML campaigns.
    acts = ActivationForensics(
        moe_routing=[
            MoeRoutingProfile(
                layer_idx=0,
                num_experts=16,
                top_k=2,
                entropy=1.2,
                gini=0.6,
                cold_expert_frac=0.35,
                coactivation_score=0.25,
            )
        ]
    )
    handoffs = build_kf_handoffs(report, activations=acts, target_backend="cuda")
    assert any(h.op_name == "gdn_chunked_delta_recurrence" for h in handoffs)
    for spec in handoffs:
        parsed = yaml.safe_load(spec.campaign_yaml)
        assert parsed["schema_version"] == "kernelforge.campaign.v1"
        assert parsed["target_backend"] == "cuda"
        assert parsed["kernel_contract"]["op_name"] == spec.op_name
        assert math.isfinite(float(len(parsed["kernel_contract"]["shapes"])))

    yaml_paths = write_handoffs_yaml(handoffs, tmp_path / "kf_out")
    assert len(yaml_paths) == len(handoffs)
    assert all(p.exists() for p in yaml_paths)


def test_cli_inspect_probe_and_bridge(tmp_path: Path) -> None:
    ckpt = _write_dense_checkpoint(tmp_path / "dense_cli", with_weights=True)
    inspect_out = tmp_path / "inspect.json"
    rc = cli_main(
        [
            "inspect",
            "--model",
            str(ckpt),
            "--hardware",
            "m3_ultra_80c",
            "--with-weights",
            "--sample-elems",
            "16384",
            "--out",
            str(inspect_out),
        ]
    )
    assert rc == 0
    inspect_data = json.loads(inspect_out.read_text(encoding="utf-8"))
    assert inspect_data["model_id"] == "synthetic-dense-4l"
    assert len(inspect_data["tensor_forensics"]) > 0

    probe_out = tmp_path / "probe.json"
    rc = cli_main(
        [
            "probe",
            "--model",
            str(ckpt),
            "--probe-backend",
            "safetensors",
            "--sample-elems",
            "16384",
            "--out",
            str(probe_out),
        ]
    )
    assert rc == 0
    probe_data = json.loads(probe_out.read_text(encoding="utf-8"))
    assert len(probe_data) > 0

    kf_dir = tmp_path / "kf_campaigns"
    bridge_out = tmp_path / "bridge.json"
    rc = cli_main(
        [
            "bridge",
            "--model",
            str(ckpt),
            "--hardware",
            "rtx5090_sm120",
            "--with-weights",
            "--sample-elems",
            "16384",
            "--out-dir",
            str(kf_dir),
            "--out",
            str(bridge_out),
        ]
    )
    assert rc == 0
    bridge_data = json.loads(bridge_out.read_text(encoding="utf-8"))
    assert len(bridge_data["written"]) >= 1
    assert all(Path(p).exists() for p in bridge_data["written"])
