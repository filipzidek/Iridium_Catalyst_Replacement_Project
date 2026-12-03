"""Slab enumeration, standardization, deduplication, and triage using Pymatgen."""

from __future__ import annotations

import logging
from typing import Any, Optional

from pymatgen.core import Structure
from pymatgen.core.surface import Slab, generate_all_slabs
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from .config import SlabConfig

logger = logging.getLogger("surface_activity")


def standardize_bulk_structure(structure: Structure) -> Structure:
    """Standardize/reduce a bulk crystal structure before slab cutting."""
    try:
        sga = SpacegroupAnalyzer(structure, symprec=0.1)
        prim = sga.get_primitive_standard_structure()
        if len(prim) <= len(structure):
            return prim
    except Exception:
        pass
    try:
        reduced = structure.get_reduced_structure()
        if len(reduced) <= len(structure):
            return reduced
    except Exception:
        pass
    return structure


def generate_slabs_for_structure(
    structure: Structure,
    config: Optional[SlabConfig] = None,
    structure_id: str = "bulk",
) -> list[dict[str, Any]]:
    """Enumerate, deduplicate, and rank low-index Miller slabs for a bulk crystal.

    Args:
        structure: Bulk Pymatgen Structure.
        config: SlabConfig parameters.
        structure_id: Identifier used for slab naming.

    Returns:
        Ranked list of dict records, each containing the Slab object and metadata.
    """
    cfg = config or SlabConfig()
    bulk = standardize_bulk_structure(structure) if cfg.standardize_bulk else structure
    bulk_reduced = bulk.composition.reduced_composition

    try:
        slabs: list[Slab] = generate_all_slabs(
            bulk,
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
    seen_keys: set[tuple[Any, ...]] = set()

    for idx, slab in enumerate(slabs):
        dedup_key = (
            tuple(slab.miller_index),
            slab.composition.reduced_formula,
            len(slab),
            round(float(slab.surface_area), 2),
            round(float(slab.shift), 3),
        )
        if cfg.deduplicate_slabs and dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        is_sym = bool(slab.is_symmetric())
        is_stoich = slab.composition.reduced_composition == bulk_reduced
        hkl_norm = sum(int(h) ** 2 for h in slab.miller_index)

        hkl_str = "_".join(str(x).replace("-", "m") for x in slab.miller_index)
        slab_id = f"{structure_id}_hkl_{hkl_str}_t{idx:02d}"
        records.append({
            "slab_id": slab_id,
            "bulk_id": structure_id,
            "slab": slab,
            "miller_index": list(slab.miller_index),
            "termination_index": idx,
            "shift": round(float(slab.shift), 4),
            "is_symmetric": is_sym,
            "is_stoichiometric": bool(is_stoich),
            "hkl_norm": hkl_norm,
            "n_atoms": len(slab),
            "surface_area_A2": round(float(slab.surface_area), 3),
        })

    records.sort(
        key=lambda r: (
            0 if (cfg.prefer_symmetric and r["is_symmetric"]) else 1,
            0 if (cfg.prefer_stoichiometric and r["is_stoichiometric"]) else 1,
            r["hkl_norm"],
            r["n_atoms"],
            r["surface_area_A2"],
            r["termination_index"],
        )
    )

    if cfg.max_slabs is not None and cfg.max_slabs > 0:
        records = records[: cfg.max_slabs]

    logger.debug(f"Selected {len(records)} slab configurations for {structure_id}.")
    return records
