"""Surface active site detection and OER intermediate placement (*OH, *O, *OOH)."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np
from pymatgen.analysis.adsorption import AdsorbateSiteFinder
from pymatgen.core import Molecule, Structure

from .config import AdsorbateConfig

logger = logging.getLogger("surface_activity")


def get_oer_molecules() -> dict[str, Molecule]:
    """Define Cartesian coordinates for OER intermediate molecules."""
    return {
        "O": Molecule(["O"], [[0.0, 0.0, 0.0]]),
        "OH": Molecule(["O", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.98]]),
        "OOH": Molecule(
            ["O", "O", "H"],
            [[0.0, 0.0, 0.0], [0.0, 0.0, 1.45], [0.85, 0.0, 1.95]],
        ),
    }


def minimum_interatomic_distance(structure: Structure) -> float:
    """Calculate minimum pairwise distance between distinct atoms in periodic structure."""
    matrix = np.asarray(structure.distance_matrix, dtype=float)
    matrix[matrix == 0.0] = np.inf
    return float(matrix.min())


def place_adsorbates(
    slab_structure: Structure,
    config: Optional[AdsorbateConfig] = None,
    slab_id: str = "slab",
) -> list[dict[str, Any]]:
    """Identify surface active sites on slab and place *OH, *O, *OOH intermediates.

    Args:
        slab_structure: Pymatgen Structure representing the slab.
        config: AdsorbateConfig parameters.
        slab_id: Identifier for prefixing configuration IDs.

    Returns:
        List of candidate adsorbate structures with QC pass/fail overlap status.
    """
    cfg = config or AdsorbateConfig()
    molecules = get_oer_molecules()

    finder = AdsorbateSiteFinder(slab_structure)
    positions = finder.find_adsorption_sites(distance=cfg.height_A)
    allowed_types = set(cfg.site_types)

    records: list[dict[str, Any]] = []

    for species in cfg.species:
        mol = molecules.get(species)
        if mol is None:
            continue

        for site_type, coords in positions.items():
            if site_type not in allowed_types or site_type == "all":
                continue

            for site_idx, coord in enumerate(coords):
                try:
                    ads_struct = finder.add_adsorbate(
                        mol,
                        coord,
                        repeat=tuple(cfg.repeat),
                    )
                    min_dist = minimum_interatomic_distance(ads_struct)
                    status = "pass" if min_dist >= cfg.min_distance_A else "fail_overlap"
                    cfg_id = f"{slab_id}_{species}_{site_type}_s{site_idx:02d}"

                    records.append({
                        "configuration_id": cfg_id,
                        "slab_id": slab_id,
                        "adsorbate": species,
                        "site_type": site_type,
                        "site_index": site_idx,
                        "structure": ads_struct,
                        "min_distance_A": round(min_dist, 3),
                        "qc_status": status,
                        "n_atoms": len(ads_struct),
                    })
                except Exception as e:
                    logger.debug(f"Failed to place {species} at {site_type} #{site_idx}: {e}")

    logger.debug(f"Placed {len(records)} adsorbate configurations on {slab_id}.")
    return records
