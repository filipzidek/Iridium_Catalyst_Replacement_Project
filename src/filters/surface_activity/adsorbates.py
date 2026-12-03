"""Surface active site detection, OER intermediate placement, and post-relaxation QC."""

from __future__ import annotations

import logging
import math
from typing import Any, Optional

from ase import Atoms
from ase.geometry import get_distances
import numpy as np
from pymatgen.analysis.adsorption import AdsorbateSiteFinder
from pymatgen.core import Molecule, Structure

from .config import AdsorbateConfig, QCConfig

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


def _periodic_xy_distance(coord_a: np.ndarray, coord_b: np.ndarray, lattice_matrix: np.ndarray) -> float:
    """Compute minimum lateral (x, y) distance under 2D periodic boundary conditions."""
    diff = np.asarray(coord_a, dtype=float)[:2] - np.asarray(coord_b, dtype=float)[:2]
    a_vec = lattice_matrix[0, :2]
    b_vec = lattice_matrix[1, :2]
    best = float("inf")
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            d = np.linalg.norm(diff + i * a_vec + j * b_vec)
            if d < best:
                best = float(d)
    return best


def _filter_and_rank_sites(
    slab_structure: Structure,
    positions: dict[str, list[np.ndarray]],
    cfg: AdsorbateConfig,
) -> list[tuple[str, int, np.ndarray]]:
    """Select, deduplicate, and rank adsorption site coordinates."""
    allowed_types = [st for st in cfg.site_types if st in positions and st != "all"]
    coords_all = slab_structure.cart_coords
    z_max = float(coords_all[:, 2].max())
    top_metal_coords = np.array(
        [
            site.coords
            for site in slab_structure
            if site.specie.symbol not in ("O", "H") and site.coords[2] >= (z_max - 2.8)
        ],
        dtype=float,
    )
    top_oxygen_coords = np.array(
        [
            site.coords
            for site in slab_structure
            if site.specie.symbol == "O" and site.coords[2] >= (z_max - 2.0)
        ],
        dtype=float,
    )

    lat = slab_structure.lattice.matrix
    selected: list[tuple[str, int, np.ndarray]] = []
    fallback: list[tuple[str, int, np.ndarray]] = []

    for site_type in allowed_types:
        raw_coords = positions.get(site_type, [])
        kept_type_coords: list[np.ndarray] = []

        for idx, coord in enumerate(raw_coords):
            c = np.asarray(coord, dtype=float)
            if cfg.deduplicate_tolerance_A > 0 and any(
                _periodic_xy_distance(c, prev, lat) < cfg.deduplicate_tolerance_A
                for prev in kept_type_coords
            ):
                continue
            kept_type_coords.append(c)
            fallback.append((site_type, idx, c))

            if cfg.prefer_metal_sites and len(top_metal_coords) > 0:
                min_m = min(_periodic_xy_distance(c, m, lat) for m in top_metal_coords)
                if site_type == "ontop" and len(top_oxygen_coords) > 0:
                    min_o = min(_periodic_xy_distance(c, o, lat) for o in top_oxygen_coords)
                    if min_o < min_m and min_o < 0.8:
                        continue
                elif min_m > 2.6:
                    continue
            selected.append((site_type, idx, c))

    ranked = selected if selected else fallback
    if cfg.max_sites_per_slab is not None and cfg.max_sites_per_slab > 0:
        ranked = ranked[: cfg.max_sites_per_slab]
    return ranked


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

    try:
        finder = AdsorbateSiteFinder(slab_structure)
        positions = finder.find_adsorption_sites(distance=cfg.height_A)
    except Exception as e:
        logger.warning(f"AdsorbateSiteFinder failed on {slab_id}: {e}")
        return []

    ranked_sites = _filter_and_rank_sites(slab_structure, positions, cfg)
    if not ranked_sites:
        return []

    records: list[dict[str, Any]] = []
    repeat_factor = int(cfg.repeat[0]) * int(cfg.repeat[1]) * int(cfg.repeat[2])
    expected_slab_atoms = len(slab_structure) * repeat_factor

    for species in cfg.species:
        mol = molecules.get(species)
        if mol is None:
            continue

        for site_type, site_idx, coord in ranked_sites:
            try:
                ads_struct = finder.add_adsorbate(
                    mol,
                    coord,
                    repeat=tuple(cfg.repeat),
                )
                surf_props = ads_struct.site_properties.get("surface_properties")
                if surf_props and len(surf_props) == len(ads_struct):
                    ads_indices = [i for i, p in enumerate(surf_props) if p == "adsorbate"]
                else:
                    ads_indices = list(range(expected_slab_atoms, len(ads_struct)))

                min_dist = minimum_interatomic_distance(ads_struct)
                status = "pass" if min_dist >= cfg.min_distance_A else "fail_overlap"
                cfg_id = f"{slab_id}_{species}_{site_type}_s{site_idx:02d}"

                records.append({
                    "configuration_id": cfg_id,
                    "slab_id": slab_id,
                    "adsorbate": species,
                    "site_type": site_type,
                    "site_index": site_idx,
                    "site_key": f"{site_type}_s{site_idx:02d}",
                    "structure": ads_struct,
                    "n_slab_atoms": len(ads_struct) - len(ads_indices),
                    "adsorbate_indices": ads_indices,
                    "min_distance_A": round(min_dist, 3),
                    "qc_status": status,
                    "n_atoms": len(ads_struct),
                })
            except Exception as e:
                logger.debug(f"Failed to place {species} at {site_type} #{site_idx}: {e}")

    logger.debug(f"Placed {len(records)} adsorbate configurations on {slab_id}.")
    return records


def validate_relaxed_configuration(
    initial_atoms: Atoms,
    relaxed_atoms: Atoms,
    adsorbate: str,
    adsorbate_indices: list[int],
    converged: bool,
    energy_eV: float,
    max_force_eV_A: float,
    fmax_target: float,
    qc_config: Optional[QCConfig] = None,
) -> dict[str, Any]:
    """Validate relaxed adsorbate-slab geometry for convergence, desorption, dissociation, and reconstruction."""
    cfg = qc_config or QCConfig()
    reasons: list[str] = []

    if len(relaxed_atoms) != len(initial_atoms):
        reasons.append("atom_count_mismatch")
    if not (math.isfinite(energy_eV) and math.isfinite(max_force_eV_A)):
        reasons.append("non_finite_energy_or_force")
    if cfg.require_convergence and not converged:
        reasons.append("unconverged")
    if cfg.max_force_tolerance_eV_A is not None and max_force_eV_A > cfg.max_force_tolerance_eV_A:
        reasons.append("residual_force_exceeded")

    if not adsorbate_indices:
        return {"qc_pass": len(reasons) == 0, "qc_reasons": reasons}

    ads_set = set(adsorbate_indices)
    slab_indices = [i for i in range(len(relaxed_atoms)) if i not in ads_set]

    min_ads_slab = float("inf")
    max_slab_disp = 0.0
    oh_bond = None
    oo_bond = None

    if slab_indices and all(idx < len(relaxed_atoms) for idx in adsorbate_indices):
        _, dist_mat = get_distances(
            relaxed_atoms.positions[adsorbate_indices],
            relaxed_atoms.positions[slab_indices],
            cell=relaxed_atoms.cell,
            pbc=relaxed_atoms.pbc,
        )
        min_ads_slab = float(np.min(dist_mat))
        if min_ads_slab > cfg.max_adsorbate_surface_dist_A:
            reasons.append("desorbed")
        if min_ads_slab < cfg.min_adsorbate_surface_dist_A:
            reasons.append("post_relax_overlap")

        # Slab reconstruction check (minimum-image displacement on unconstrained atoms)
        if len(initial_atoms) == len(relaxed_atoms):
            fixed_indices: set[int] = set()
            for c in relaxed_atoms.constraints:
                if hasattr(c, "index"):
                    fixed_indices.update(int(x) for x in c.index)
            free_slab = [i for i in slab_indices if i not in fixed_indices]
            if free_slab:
                disps = []
                for idx in free_slab:
                    _, d = get_distances(
                        initial_atoms.positions[idx : idx + 1],
                        relaxed_atoms.positions[idx : idx + 1],
                        cell=relaxed_atoms.cell,
                        pbc=relaxed_atoms.pbc,
                    )
                    disps.append(float(d[0, 0]))
                max_slab_disp = max(disps)
                if max_slab_disp > cfg.max_slab_reconstruction_A:
                    reasons.append("surface_reconstruction")

        # Intramolecular dissociation checks
        symbols = relaxed_atoms.get_chemical_symbols()
        o_idx = [i for i in adsorbate_indices if symbols[i] == "O"]
        h_idx = [i for i in adsorbate_indices if symbols[i] == "H"]

        sp = adsorbate.upper()
        if sp == "OH" and len(o_idx) == 1 and len(h_idx) == 1:
            _, d = get_distances(
                relaxed_atoms.positions[o_idx],
                relaxed_atoms.positions[h_idx],
                cell=relaxed_atoms.cell,
                pbc=relaxed_atoms.pbc,
            )
            oh_bond = float(d[0, 0])
            if oh_bond > cfg.max_oh_bond_A:
                reasons.append("dissociated_OH")
        elif sp == "OOH" and len(o_idx) == 2 and len(h_idx) == 1:
            _, d_oo = get_distances(
                relaxed_atoms.positions[o_idx[:1]],
                relaxed_atoms.positions[o_idx[1:2]],
                cell=relaxed_atoms.cell,
                pbc=relaxed_atoms.pbc,
            )
            oo_bond = float(d_oo[0, 0])
            _, d_oh = get_distances(
                relaxed_atoms.positions[o_idx],
                relaxed_atoms.positions[h_idx],
                cell=relaxed_atoms.cell,
                pbc=relaxed_atoms.pbc,
            )
            oh_bond = float(np.min(d_oh))
            if oo_bond > cfg.max_oo_bond_A or oh_bond > cfg.max_oh_bond_A:
                reasons.append("dissociated_OOH")

    return {
        "qc_pass": len(reasons) == 0,
        "qc_reasons": reasons,
        "min_ads_slab_dist_A": round(min_ads_slab, 3) if math.isfinite(min_ads_slab) else None,
        "max_slab_disp_A": round(max_slab_disp, 3),
        "oh_bond_A": round(oh_bond, 3) if oh_bond is not None else None,
        "oo_bond_A": round(oo_bond, 3) if oo_bond is not None else None,
    }
