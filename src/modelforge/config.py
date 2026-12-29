"""Built-in hardware roofline profiles and YAML profile loader."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import yaml

from modelforge.schema import HardwareSpec

PRESET_HARDWARE: dict[str, HardwareSpec] = {
    "rtx5090_sm120": HardwareSpec(
        name="rtx5090_sm120",
        backend="cuda",
        compute_tflops_bf16=209.5,
        dram_bw_gb_s=1792.0,
        slc_or_l2_mb=96.0,
        memory_capacity_gb=32.0,
        wired_limit_gb=31.0,
        supports_fp4=True,
        supports_fp8=True,
        supports_nax=False,
        notes=(
            "Consumer Blackwell SM120 (99 KiB shared memory/CTA, warp-level mma.sync "
            "mxf4nvf4, 96 MiB L2, 32 GB GDDR7 theoretical 1792 GB/s)."
        ),
    ),
    "m3_ultra_80c": HardwareSpec(
        name="m3_ultra_80c",
        backend="metal",
        compute_tflops_bf16=27.54,
        dram_bw_gb_s=686.10,
        slc_or_l2_mb=32.0,
        memory_capacity_gb=512.0,
        wired_limit_gb=464.0,
        supports_fp4=False,
        supports_fp8=False,
        supports_nax=False,
        notes=(
            "Apple M3 Ultra 80-core GPU calibrated Metal 4 ceilings: 27.54 TFLOPS "
            "BF16->FP32 simdgroup MMA, 686.10 GB/s DRAM read (>=256 MiB), 32->64 MiB "
            "SLC cliff (59.94% BW drop), 464.0 GiB recommended working set."
        ),
    ),
    "h100_sxm": HardwareSpec(
        name="h100_sxm",
        backend="cuda",
        compute_tflops_bf16=989.0,
        dram_bw_gb_s=3350.0,
        slc_or_l2_mb=50.0,
        memory_capacity_gb=80.0,
        wired_limit_gb=78.0,
        supports_fp4=False,
        supports_fp8=True,
        supports_nax=False,
        notes="Hopper SM90 SXM5 (80 GB HBM3, 50 MB L2, native FP8 wgmma).",
    ),
    "mi300x": HardwareSpec(
        name="mi300x",
        backend="rocm",
        compute_tflops_bf16=1307.0,
        dram_bw_gb_s=5300.0,
        slc_or_l2_mb=256.0,
        memory_capacity_gb=192.0,
        wired_limit_gb=188.0,
        supports_fp4=False,
        supports_fp8=True,
        supports_nax=False,
        notes="CDNA3 MI300X (192 GB HBM3, 256 MB Infinity Cache, native FP8 MFMA).",
    ),
    "rtx4090": HardwareSpec(
        name="rtx4090",
        backend="cuda",
        compute_tflops_bf16=165.2,
        dram_bw_gb_s=1008.0,
        slc_or_l2_mb=72.0,
        memory_capacity_gb=24.0,
        wired_limit_gb=23.0,
        supports_fp4=False,
        supports_fp8=True,
        supports_nax=False,
        notes="Ada Lovelace SM89 RTX 4090 (24 GB GDDR6X, 72 MiB L2, datasheet ceilings).",
    ),
    "a100_80g": HardwareSpec(
        name="a100_80g",
        backend="cuda",
        compute_tflops_bf16=312.0,
        dram_bw_gb_s=2039.0,
        slc_or_l2_mb=40.0,
        memory_capacity_gb=80.0,
        wired_limit_gb=78.0,
        supports_fp4=False,
        supports_fp8=False,
        supports_nax=False,
        notes="Ampere SM80 A100 SXM 80GB (HBM2e, 40 MB L2, datasheet ceilings).",
    ),
    "b200_sxm": HardwareSpec(
        name="b200_sxm",
        backend="cuda",
        compute_tflops_bf16=2250.0,
        dram_bw_gb_s=8000.0,
        slc_or_l2_mb=126.0,
        memory_capacity_gb=192.0,
        wired_limit_gb=186.0,
        supports_fp4=True,
        supports_fp8=True,
        supports_nax=False,
        notes="Blackwell SM100 B200 SXM (192 GB HBM3e, native FP4/FP8 tensor cores, datasheet ceilings).",
    ),
    "m4_max_40c": HardwareSpec(
        name="m4_max_40c",
        backend="metal",
        compute_tflops_bf16=29.0,
        dram_bw_gb_s=546.0,
        slc_or_l2_mb=32.0,
        memory_capacity_gb=128.0,
        wired_limit_gb=108.0,
        supports_fp4=False,
        supports_fp8=False,
        supports_nax=False,
        notes="Apple M4 Max 40-core GPU (128 GB unified memory, 546 GB/s datasheet bandwidth).",
    ),
}


_FLOAT_RE = re.compile(r"(\d[\d,]*(?:\.\d+)?)")


def _extract_max_float(text: str) -> float | None:
    vals = [float(m.group(1).replace(",", "")) for m in _FLOAT_RE.finditer(text)]
    return max(vals) if vals else None


def load_kernelforge_measured_md(path: str | Path) -> HardwareSpec:
    """Parse a KernelForge calibrated ``measured.md`` file into a ``HardwareSpec``."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    low = text.lower()
    if "apple metal" in low or "metal4" in low or "threadgroup memory" in low:
        backend = "metal"
    elif "rocm" in low or "mfma" in low or "gfx" in low:
        backend = "rocm"
    else:
        backend = "cuda"

    dram_bw = 0.0
    compute_bf16 = 0.0
    cache_mb = 0.0
    mem_cap_gb = 32.0 if backend == "cuda" else 64.0
    name = p.parent.parent.name if p.parent.name == "reference" else p.stem
    supports_fp4 = "mxf4" in low or "nvfp4" in low
    supports_fp8 = "mxf8" in low or "fp8" in low
    supports_nax = "nax" in low and "no nax" not in low

    for line in text.splitlines():
        if not line.strip().startswith("|"):
            continue
        cells = [c.strip().replace("`", "").replace("**", "") for c in line.strip().strip("|").split("|")]
        if len(cells) < 2:
            continue
        key, val = cells[0].lower(), cells[1]
        if key in ("device", "device / compute cap", "device / gfx arch") and val and "pending" not in val.lower():
            name = re.sub(r"\s*\(.*$", "", val).strip()
        elif "unified memory" in key:
            m_gb = re.search(r"(\d[\d,]*(?:\.\d+)?)\s*GiB", val, re.IGNORECASE)
            if m_gb:
                mem_cap_gb = float(m_gb.group(1).replace(",", ""))
        elif "dram read bandwidth" in key or "tma 1-d" in key or "main dram" in key:
            num = _extract_max_float(val)
            if num is not None and num > dram_bw:
                dram_bw = num
        elif "l2 cache" in key:
            num = _extract_max_float(val)
            if num is not None:
                cache_mb = num
        elif ("bf16" in key or "fp16->fp32" in key) and ("mma" in key or "simdgroup" in key or "mfma" in key):
            num = _extract_max_float(val)
            if num is not None and num > compute_bf16:
                compute_bf16 = num

    if dram_bw <= 0.0 or compute_bf16 <= 0.0:
        raise ValueError(
            f"Could not extract positive DRAM BW and BF16 TFLOPS from {p} "
            f"(got dram_bw={dram_bw}, compute_bf16={compute_bf16})."
        )
    wired_gb = round(mem_cap_gb * (0.90 if backend == "metal" else 0.96), 2)
    return HardwareSpec(
        name=name,
        backend=backend,
        compute_tflops_bf16=compute_bf16,
        dram_bw_gb_s=dram_bw,
        slc_or_l2_mb=cache_mb,
        memory_capacity_gb=mem_cap_gb,
        wired_limit_gb=wired_gb,
        supports_fp4=supports_fp4,
        supports_fp8=supports_fp8,
        supports_nax=supports_nax,
        notes=f"Loaded directly from calibrated measured.md ({p.name}).",
    )


def load_kernelforge_calibration_json(path: str | Path) -> HardwareSpec:
    """Parse a KernelForge ``calibration_report.json`` file into a ``HardwareSpec``."""
    p = Path(path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    caps = raw.get("device_caps") or {}
    backend = str(caps.get("backend") or ("metal" if "metal" in str(caps).lower() else "cuda"))
    name = str(caps.get("device_name") or p.stem)
    mem_bytes = caps.get("total_memory_bytes") or caps.get("unified_memory_bytes") or 0
    mem_gb = float(mem_bytes) / (1024**3) if mem_bytes else float(caps.get("memory_capacity_gb") or 32.0)
    l2_bytes = caps.get("l2_cache_bytes") or 0
    cache_mb = float(l2_bytes) / (1024**2) if l2_bytes else float(caps.get("slc_or_l2_mb") or 0.0)

    probes = raw.get("probes") or {}
    dram_bw = float(
        raw.get("dram_bw_gb_s")
        or (probes.get("bandwidth") or {}).get("dram_read_gb_s")
        or (probes.get("ldg_sweep") or {}).get("peak_gb_s")
        or (probes.get("tma_sweep") or {}).get("tma_1d_gb_s")
        or 0.0
    )
    compute_bf16 = float(
        raw.get("compute_tflops_bf16")
        or (probes.get("compute") or {}).get("bf16_tflops")
        or (probes.get("mma") or {}).get("bf16_tflops")
        or 0.0
    )
    if dram_bw <= 0.0 or compute_bf16 <= 0.0:
        raise ValueError(
            f"Calibration JSON {p} is missing positive DRAM BW or BF16 TFLOPS "
            f"(dram_bw={dram_bw}, compute_bf16={compute_bf16})."
        )
    wired_gb = round(mem_gb * (0.90 if backend == "metal" else 0.96), 2)
    return HardwareSpec(
        name=name,
        backend=backend,
        compute_tflops_bf16=compute_bf16,
        dram_bw_gb_s=dram_bw,
        slc_or_l2_mb=cache_mb,
        memory_capacity_gb=mem_gb,
        wired_limit_gb=wired_gb,
        supports_fp4=bool(caps.get("has_block_scaled_mma_sync", False) or caps.get("supports_fp4", False)),
        supports_fp8=bool(caps.get("supports_fp8", backend == "cuda")),
        supports_nax=bool(caps.get("supports_nax", False)),
        notes=f"Loaded directly from calibration JSON ({p.name}).",
    )


def _load_hardware_file(path: Path) -> list[HardwareSpec]:
    suf = path.suffix.lower()
    if suf == ".md":
        return [load_kernelforge_measured_md(path)]
    if suf == ".json":
        return [load_kernelforge_calibration_json(path)]
    return load_yaml_hardware(path)


def load_yaml_hardware(path: str | Path) -> list[HardwareSpec]:
    """Load one or more HardwareSpec definitions from a YAML file.

    Accepts a single profile mapping, a mapping with a top-level ``profiles``
    list/dict, or a YAML list of profile mappings.
    """
    yaml_path = Path(path)
    raw: Any = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if raw is None:
        raise ValueError(f"Hardware profile YAML is empty: {yaml_path}")

    if isinstance(raw, list):
        return [HardwareSpec.model_validate(item) for item in raw]

    if isinstance(raw, dict):
        if "profiles" in raw:
            profiles = raw["profiles"]
            if isinstance(profiles, list):
                return [HardwareSpec.model_validate(item) for item in profiles]
            if isinstance(profiles, dict):
                specs: list[HardwareSpec] = []
                for key, item in profiles.items():
                    if not isinstance(item, dict):
                        raise ValueError(f"Profile '{key}' in {yaml_path} must be a mapping.")
                    merged = {"name": key, **item}
                    specs.append(HardwareSpec.model_validate(merged))
                return specs
            raise ValueError(f"'profiles' in {yaml_path} must be a list or mapping.")
        return [HardwareSpec.model_validate(raw)]

    raise ValueError(f"Unsupported YAML structure in {yaml_path}: {type(raw).__name__}")


def load_hardware_profile(name_or_path: str | Path) -> HardwareSpec:
    """Resolve a single hardware preset name or single-profile YAML file."""
    key = str(name_or_path)
    if key in PRESET_HARDWARE:
        return PRESET_HARDWARE[key].model_copy(deep=True)
    path = Path(key)
    if path.exists():
        specs = _load_hardware_file(path)
        if len(specs) != 1:
            raise ValueError(
                f"Expected exactly 1 hardware profile in {path}, found {len(specs)}."
            )
        return specs[0]
    available = ", ".join(sorted(PRESET_HARDWARE))
    raise KeyError(f"Unknown hardware profile '{key}'. Available presets: {available}")


def load_hardware_profiles(
    specs: str | Iterable[str | Path] | None = None,
) -> dict[str, HardwareSpec]:
    """Resolve hardware profiles from preset names, YAML paths, or default presets."""
    if specs is None:
        return {k: v.model_copy(deep=True) for k, v in PRESET_HARDWARE.items()}

    items: list[str]
    if isinstance(specs, str):
        items = [part.strip() for part in specs.split(",") if part.strip()]
    else:
        items = [str(part).strip() for part in specs if str(part).strip()]

    if not items:
        return {k: v.model_copy(deep=True) for k, v in PRESET_HARDWARE.items()}

    resolved: dict[str, HardwareSpec] = {}
    for item in items:
        if item in PRESET_HARDWARE:
            hw = PRESET_HARDWARE[item].model_copy(deep=True)
            resolved[hw.name] = hw
            continue
        path = Path(item)
        if path.exists():
            for hw in _load_hardware_file(path):
                resolved[hw.name] = hw
            continue
        available = ", ".join(sorted(PRESET_HARDWARE))
        raise KeyError(f"Unknown hardware profile or missing YAML '{item}'. Presets: {available}")
    return resolved


__all__ = [
    "PRESET_HARDWARE",
    "load_hardware_profile",
    "load_hardware_profiles",
    "load_kernelforge_calibration_json",
    "load_kernelforge_measured_md",
    "load_yaml_hardware",
]
