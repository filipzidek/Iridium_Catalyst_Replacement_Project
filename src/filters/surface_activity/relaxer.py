"""Geometry relaxation engine for slabs and adsorbate-slab systems using MACE-MP."""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, Optional

from ase import Atoms
from ase.constraints import FixAtoms
from ase.optimize import FIRE
import numpy as np
import torch

from .config import RelaxationConfig

logger = logging.getLogger("surface_activity")


def load_mace_calculator(
    model_size: str = "medium",
    model_path: Optional[str] = None,
    device: Optional[str] = None,
):
    """Load MACE-MP calculator."""
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = "float32" if dev == "cuda" else "float64"

    if model_path:
        from mace.calculators import MACECalculator

        calc = MACECalculator(model_paths=model_path, device=dev, default_dtype=dtype)
        logger.info(f"Loaded custom MACE checkpoint from: {model_path} ({dev.upper()})")
    else:
        from mace.calculators import mace_mp

        calc = mace_mp(model=model_size, device=dev, default_dtype=dtype)
        logger.info(f"Loaded foundation MACE-MP ({model_size}) model ({dev.upper()})")

    return calc


def relax_slab_or_adsorbate(
    atoms: Atoms,
    config: Optional[RelaxationConfig] = None,
    calc=None,
) -> dict[str, Any]:
    """Relax slab or adsorbate-slab structure with fixed bottom substrate layers.

    Args:
        atoms: ASE Atoms object.
        config: RelaxationConfig parameters.
        calc: Optional pre-loaded MACE calculator.

    Returns:
        Dict with relaxed atoms, convergence status, total energy, max force, and runtime.
    """
    cfg = config or RelaxationConfig()
    calculator = calc or load_mace_calculator(
        model_size=cfg.model_size,
        model_path=cfg.model_path,
        device=cfg.device,
    )

    # 1. Freeze bottom fraction of slab along Z
    z_coords = atoms.positions[:, 2]
    z_min, z_max = float(z_coords.min()), float(z_coords.max())
    z_span = z_max - z_min

    if z_span > 1e-4 and cfg.fix_bottom_fraction > 0.0:
        cutoff = z_min + cfg.fix_bottom_fraction * z_span
        mask = z_coords <= cutoff
        atoms.set_constraint(FixAtoms(mask=mask))
        n_fixed = int(np.sum(mask))
        logger.debug(f"Fixed {n_fixed}/{len(atoms)} atoms below z={cutoff:.2f} Å")

    atoms.calc = calculator

    # 2. Relax atomic positions with FIRE optimizer (cell parameters fixed)
    opt = FIRE(atoms, logfile=None)
    t0 = time.perf_counter()
    converged = bool(opt.run(fmax=cfg.fmax_eV_A, steps=cfg.max_steps))
    wall_time = round(time.perf_counter() - t0, 3)

    # 3. Extract properties
    energy_tot = float(atoms.get_potential_energy())
    forces = atoms.get_forces()
    max_f = float(np.linalg.norm(forces, axis=1).max())

    return {
        "atoms": atoms,
        "converged": converged,
        "energy_eV": round(energy_tot, 6),
        "max_force_eV_A": round(max_f, 5),
        "steps": opt.nsteps,
        "wall_time_s": wall_time,
    }
