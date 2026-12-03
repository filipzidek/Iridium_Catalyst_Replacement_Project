"""Configuration schema and loader for the crystal generation pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional
import yaml


@dataclass
class ModelConfig:
    pretrained_name: str = "chemical_system"
    checkpoint_repo: str = "microsoft/mattergen"
    cache_dir: Path = Path("models/mattergen_checkpoints")
    device: str = "cuda"

    def __post_init__(self):
        if isinstance(self.cache_dir, str):
            self.cache_dir = Path(self.cache_dir)


@dataclass
class SamplingConfig:
    diffusion_guidance_factor: float = 2.0
    batch_size: int = 16
    num_batches: int = 1
    target_energy_above_hull: Optional[float] = 0.05
    seed: int = 42


@dataclass
class ValidationConfig:
    min_interatomic_distance: float = 1.2  # Angstroms
    min_volume_per_atom: float = 8.0  # Å³/atom
    max_volume_per_atom: float = 45.0  # Å³/atom
    require_oxygen: bool = True
    enforce_chemsys: bool = True
    enforce_uniqueness: bool = True
    audit_mode: bool = True  # Flag duplicates without discarding (Shadow/Audit Mode)
    check_benchmarks: bool = True
    ltol: float = 0.2
    stol: float = 0.3
    angle_tol: float = 5.0


@dataclass
class OutputConfig:
    output_dir: Path = Path("data/raw_cifs/generated")
    prefix: str = "matgen"
    digits: int = 5

    def __post_init__(self):
        if isinstance(self.output_dir, str):
            self.output_dir = Path(self.output_dir)


@dataclass
class GenerativePipelineConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    targets: List[str] = field(default_factory=list)

    @classmethod
    def from_yaml(cls, yaml_path: Path | str) -> "GenerativePipelineConfig":
        path = Path(yaml_path)
        if not path.is_file():
            raise FileNotFoundError(f"Configuration file not found: {path}")

        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}

        model_raw = raw.get("model", {})
        sampling_raw = raw.get("sampling", {})
        validation_raw = raw.get("validation", {})
        output_raw = raw.get("output", {})
        targets_raw = raw.get("targets", {}).get("default_chemical_spaces", [])

        return cls(
            model=ModelConfig(**model_raw),
            sampling=SamplingConfig(**sampling_raw),
            validation=ValidationConfig(**validation_raw),
            output=OutputConfig(**output_raw),
            targets=targets_raw,
        )
