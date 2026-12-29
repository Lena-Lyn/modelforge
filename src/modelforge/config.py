"""Built-in hardware roofline profiles and YAML profile loader."""

from __future__ import annotations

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
}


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
        specs = load_yaml_hardware(path)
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
            for hw in load_yaml_hardware(path):
                resolved[hw.name] = hw
            continue
        available = ", ".join(sorted(PRESET_HARDWARE))
        raise KeyError(f"Unknown hardware profile or missing YAML '{item}'. Presets: {available}")
    return resolved


__all__ = [
    "PRESET_HARDWARE",
    "load_hardware_profile",
    "load_hardware_profiles",
    "load_yaml_hardware",
]
