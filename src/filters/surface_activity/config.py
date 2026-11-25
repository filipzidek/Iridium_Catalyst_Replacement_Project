"""Configuration module for Filter 3: Surface & Electrocatalytic Activity."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclass
class SlabConfig:
    """Parameters for surface slab generation."""

    max_miller_index: int = 1
    min_slab_size_A: float = 10.0
    min_vacuum_size_A: float = 15.0
    center_slab: bool = True
    primitive: bool = True
    lll_reduce: bool = True
    symmetrize: bool = False
    max_normal_search: int = 1


@dataclass
class AdsorbateConfig:
    """Parameters for OER intermediate adsorbate placement."""

    species: list[str] = field(default_factory=lambda: ["OH", "O", "OOH"])
    height_A: float = 2.0
    min_distance_A: float = 0.75
    site_types: list[str] = field(default_factory=lambda: ["ontop", "bridge", "hollow"])
    repeat: tuple[int, int, int] = (1, 1, 1)


@dataclass
class RelaxationConfig:
    """Parameters for MACE-MP slab and adsorbate geometry relaxation."""

    model_size: str = "medium"
    model_path: Optional[str] = None
    device: Optional[str] = None
    fmax_eV_A: float = 0.05
    max_steps: int = 150
    # Fraction of slab thickness along Z from bottom to freeze
    fix_bottom_fraction: float = 0.40


@dataclass
class CHEConfig:
    """Parameters for Computational Hydrogen Electrode (CHE) OER energetics."""

    temperature_K: float = 298.15
    equilibrium_potential_V: float = 1.23
    water_to_h2_eV: float = 4.92
    # Overpotential threshold for considering a catalyst active (e.g. <= 0.40 V or 0.50 V)
    overpotential_threshold_V: float = 0.50
    # Standard ZPE - TS free energy corrections (eV) at 298.15 K vs H2O and H2 references
    zpe_ts_corrections: dict[str, float] = field(
        default_factory=lambda: {
            "OH": 0.35,
            "O": 0.05,
            "OOH": 0.40,
        }
    )


@dataclass
class SurfaceFilterConfig:
    """Consolidated configuration for Filter 3: Surface Activity."""

    slab: SlabConfig = field(default_factory=SlabConfig)
    adsorbate: AdsorbateConfig = field(default_factory=AdsorbateConfig)
    relaxation: RelaxationConfig = field(default_factory=RelaxationConfig)
    che: CHEConfig = field(default_factory=CHEConfig)
