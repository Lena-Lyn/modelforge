"""ModelForge: autonomous post-training model anatomy, forensics, and optimization."""

from modelforge.config import PRESET_HARDWARE, load_hardware_profile, load_hardware_profiles
from modelforge.schema import (
    ActivationForensics,
    ArchitectureVerdict,
    AttentionHeadProfile,
    EngineRecipe,
    FullDossier,
    HardwareSpec,
    KernelForgeHandoffSpec,
    LayerPhysics,
    ModelAnatomyReport,
    MoeRoutingProfile,
    OptimizationTrial,
    ParetoFrontier,
    PrefillChunkPoint,
    RooflineMetrics,
    SpeculativeFanoutPoint,
    TensorForensic,
)

__version__ = "0.1.0"

__all__ = [
    "PRESET_HARDWARE",
    "ActivationForensics",
    "ArchitectureVerdict",
    "AttentionHeadProfile",
    "EngineRecipe",
    "FullDossier",
    "HardwareSpec",
    "KernelForgeHandoffSpec",
    "LayerPhysics",
    "ModelAnatomyReport",
    "MoeRoutingProfile",
    "OptimizationTrial",
    "ParetoFrontier",
    "PrefillChunkPoint",
    "RooflineMetrics",
    "SpeculativeFanoutPoint",
    "TensorForensic",
    "__version__",
    "load_hardware_profile",
    "load_hardware_profiles",
]
