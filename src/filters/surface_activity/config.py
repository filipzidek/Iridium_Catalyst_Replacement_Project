"""Configuration module for Filter 3: Surface & Electrocatalytic Activity."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclass
class SlabConfig:
    """Parameters for surface slab generation and triage."""

    max_miller_index: int = 1
    min_slab_size_A: float = 10.0
    min_vacuum_size_A: float = 15.0
    center_slab: bool = True
    primitive: bool = True
    lll_reduce: bool = True
    symmetrize: bool = False
    max_normal_search: int = 1
    standardize_bulk: bool = True
    deduplicate_slabs: bool = True
    prefer_symmetric: bool = True
    prefer_stoichiometric: bool = True
    max_slabs: Optional[int] = 6


@dataclass
class AdsorbateConfig:
    """Parameters for OER intermediate adsorbate placement."""

    species: list[str] = field(default_factory=lambda: ["OH", "O", "OOH"])
    height_A: float = 2.0
    min_distance_A: float = 0.75
    site_types: list[str] = field(default_factory=lambda: ["ontop", "bridge", "hollow"])
    repeat: tuple[int, int, int] = (1, 1, 1)
    prefer_metal_sites: bool = True
    deduplicate_tolerance_A: float = 0.35
    max_sites_per_slab: Optional[int] = 6


@dataclass
class RelaxationConfig:
    """Parameters for MLIP (MACE-MP or FAIRChem UMA) slab and adsorbate relaxation."""

    backend: str = "mace"
    model_size: str = "medium"
    model_path: Optional[str] = None
    fairchem_model: str = "uma-s-1p2p1"
    fairchem_task: str = "oc22"
    fairchem_inference_settings: str = "batch"
    device: Optional[str] = None
    default_dtype: Optional[str] = None
    fmax_eV_A: float = 0.05
    max_steps: int = 350
    # Fraction of slab thickness along Z from bottom to freeze
    fix_bottom_fraction: float = 0.40


@dataclass
class QCConfig:
    """Post-relaxation quality control thresholds for adsorbate-slab systems."""

    require_convergence: bool = True
    max_force_tolerance_eV_A: Optional[float] = None
    min_adsorbate_surface_dist_A: float = 0.70
    max_adsorbate_surface_dist_A: float = 2.70
    max_oh_bond_A: float = 1.40
    max_oo_bond_A: float = 1.90
    max_slab_reconstruction_A: float = 1.50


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
    gas_box_size_A: float = 15.0
    gas_fmax_eV_A: float = 0.01
    gas_cache_path: Optional[str] = None
    explicit_h2o_energy_eV: Optional[float] = None
    explicit_h2_energy_eV: Optional[float] = None
    # "both" computes per-slab lowest-energy intermediates and same-site matches
    site_matching_mode: str = "both"


@dataclass
class SurfaceFilterConfig:
    """Consolidated configuration for Filter 3: Surface Activity."""

    slab: SlabConfig = field(default_factory=SlabConfig)
    adsorbate: AdsorbateConfig = field(default_factory=AdsorbateConfig)
    relaxation: RelaxationConfig = field(default_factory=RelaxationConfig)
    qc: QCConfig = field(default_factory=QCConfig)
    che: CHEConfig = field(default_factory=CHEConfig)
    save_artifacts: bool = True
