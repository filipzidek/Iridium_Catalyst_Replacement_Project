"""Slab enumeration and surface generation using Pymatgen."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from pymatgen.core import Structure
from pymatgen.core.surface import Slab, generate_all_slabs

from .config import SlabConfig

logger = logging.getLogger("surface_activity")


def generate_slabs_for_structure(
    structure: Structure,
    config: Optional[SlabConfig] = None,
    structure_id: str = "bulk",
) -> list[dict[str, Any]]:
    """Enumerate low-index Miller surface slabs and terminations for a bulk crystal.

    Args:
        structure: Bulk Pymatgen Structure.
        config: SlabConfig parameters.
        structure_id: Identifier used for slab naming.

    Returns:
        List of dict records, each containing the Slab object and metadata.
    """
    cfg = config or SlabConfig()
    try:
        slabs: list[Slab] = generate_all_slabs(
            structure,
            max_index=cfg.max_miller_index,
            min_slab_size=cfg.min_slab_size_A,
            min_vacuum_size=cfg.min_vacuum_size_A,
            center_slab=cfg.center_slab,
            primitive=cfg.primitive,
            lll_reduce=cfg.lll_reduce,
            symmetrize=cfg.symmetrize,
            max_normal_search=cfg.max_normal_search,
        )
    except Exception as e:
        logger.warning(f"Error generating slabs for {structure_id}: {e}")
        return []

    records: list[dict[str, Any]] = []
    for idx, slab in enumerate(slabs):
        hkl_str = "_".join(str(x).replace("-", "m") for x in slab.miller_index)
        slab_id = f"{structure_id}_hkl_{hkl_str}_t{idx:02d}"
        records.append({
            "slab_id": slab_id,
            "bulk_id": structure_id,
            "slab": slab,
            "miller_index": list(slab.miller_index),
            "termination_index": idx,
            "shift": round(float(slab.shift), 4),
            "is_symmetric": bool(slab.is_symmetric()),
            "n_atoms": len(slab),
            "surface_area_A2": round(float(slab.surface_area), 3),
        })

    logger.debug(f"Generated {len(records)} slab configurations for {structure_id}.")
    return records
