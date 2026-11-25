"""Core Pourbaix diagram evaluation engine for electrochemical acid stability screening."""

from __future__ import annotations

import logging
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

from pymatgen.analysis.pourbaix_diagram import PourbaixDiagram, PourbaixEntry
from pymatgen.core import Composition
from pymatgen.entries.computed_entries import ComputedEntry

from .config import AcidFilterConfig, GridConfig

logger = logging.getLogger("acid_stability")

# Nernst slope at 298.15 K: 2.303 * R * T / F ~= 0.05916 V/pH
RHE_SHE_SLOPE_298K: float = 0.05916


def rhe_to_she(potential_rhe: float, ph: float) -> float:
    """Convert electrochemical potential from RHE to SHE at 298.15 K.

    E_SHE = E_RHE - 0.05916 * pH
    """
    return potential_rhe - RHE_SHE_SLOPE_298K * ph


def non_ho_composition(composition: Composition | dict) -> dict[str, float]:
    """Extract and normalize composition dictionary excluding H and O elements.

    Args:
        composition: Pymatgen Composition or element-amount mapping.

    Returns:
        Dict mapping element symbol string to normalized atomic fraction summing to 1.0.

    Raises:
        ValueError: If composition has no non-H/O elements or total <= 0.
    """
    comp_dict = composition.as_dict() if isinstance(composition, Composition) else composition
    amounts = {
        str(element): float(amount)
        for element, amount in comp_dict.items()
        if str(element) not in {"H", "O"}
    }
    total = sum(amounts.values())
    if not amounts or total <= 0:
        raise ValueError("Candidate must contain at least one non-H/O element.")
    return {element: amount / total for element, amount in amounts.items()}


def choose_mp2020_entry(entries: list) -> Any:
    """Select GGA/GGA+U calculation entry compatible with MaterialsProject2020Compatibility.

    Prefers lowest energy per atom among non-r2SCAN calculations.
    """
    compatible = [
        entry
        for entry in entries
        if "r2scan" not in str(getattr(entry, "parameters", {}).get("run_type", "")).lower()
    ]
    if not compatible:
        run_types = sorted(
            {str(getattr(entry, "parameters", {}).get("run_type", "unknown")) for entry in entries}
        )
        raise LookupError(
            f"No GGA/GGA+U entry compatible with MaterialsProject2020Compatibility; run types: {run_types}"
        )
    return min(compatible, key=lambda entry: float(entry.energy_per_atom))


def find_entry(entries: list, entry_id: str) -> Any:
    """Find specific entry by entry_id with lowest energy per atom."""
    matches = [entry for entry in entries if str(getattr(entry, "entry_id", "")) == entry_id]
    if not matches:
        raise LookupError(f"Entry {entry_id} was not found in MP Pourbaix entries.")
    return min(matches, key=lambda entry: float(entry.energy_per_atom))


def phase_names(entry: Any) -> list[str]:
    """Flatten a Pymatgen MultiEntry or PourbaixEntry into readable equilibrium phase names."""
    children = getattr(entry, "entry_list", None)
    if children is not None:
        return sorted({name for child in children for name in phase_names(child)})
    return [str(getattr(entry, "name", entry))]


def make_generated_entry(
    candidate_id: str,
    formula: str,
    formation_energy_per_atom: float,
) -> PourbaixEntry:
    """Construct a PourbaixEntry for a generated or relaxed crystal structure.

    Args:
        candidate_id: Unique identifier for the candidate.
        formula: Chemical formula string (e.g., 'Mn2O4Ti2').
        formation_energy_per_atom: Formation energy in eV/atom on MP-compatible scale.

    Returns:
        PourbaixEntry ready for inclusion in PourbaixDiagram.
    """
    comp = Composition(formula)
    total_energy = formation_energy_per_atom * comp.num_atoms
    computed = ComputedEntry(
        comp,
        total_energy,
        entry_id=candidate_id,
        data={"energy_provenance": "MACE-relaxed MP-compatible formation energy"},
    )
    return PourbaixEntry(computed, entry_id=candidate_id)


def get_cached_pourbaix_entries(
    chemsys_elements: list[str],
    api_key: str,
    cache_dir: str | Path = "data/mp_cache/pourbaix",
) -> list[PourbaixEntry]:
    """Fetch or load cached Pourbaix reference entries for a chemical system from MP.

    Args:
        chemsys_elements: List of element symbols (e.g. ['Mn', 'Ti']). H and O are ignored.
        api_key: Materials Project API key.
        cache_dir: Directory to store local compressed caches.

    Returns:
        List of PourbaixEntry objects for the given chemical system.
    """
    from monty.serialization import dumpfn, loadfn
    from mp_api.client import MPRester

    clean_elements = sorted({el for el in chemsys_elements if el not in {"H", "O"}})
    chemsys_str = "-".join(clean_elements)
    cache_path = Path(cache_dir) / f"{chemsys_str}.json.gz"

    if cache_path.is_file():
        try:
            entries = loadfn(cache_path)
            logger.debug(f"Loaded {len(entries)} cached Pourbaix entries for {chemsys_str}")
            return entries
        except Exception as e:
            logger.warning(f"Error reading Pourbaix cache {cache_path}: {e}. Re-fetching from API.")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info(f"Fetching Pourbaix reference entries from MP API for system: {chemsys_str}...")

    with MPRester(api_key, mute_progress_bars=True) as mpr:
        entries = mpr.get_pourbaix_entries(clean_elements)

    try:
        dumpfn(entries, cache_path)
        logger.debug(f"Saved {len(entries)} Pourbaix entries to {cache_path}")
    except Exception as e:
        logger.warning(f"Could not cache Pourbaix entries to {cache_path}: {e}")

    return entries


def evaluate_acid_stability(
    candidate: dict[str, Any],
    config: Optional[AcidFilterConfig] = None,
    mpr: Optional[Any] = None,
) -> dict[str, Any]:
    """Evaluate electrochemical acid stability for a single candidate material.

    Args:
        candidate: Dictionary containing:
            - 'material_id' or 'candidate_id'
            - 'formula'
            - 'e_form_per_atom_ev' or 'formation_energy_per_atom_eV' (for generated crystals)
            - Optional 'mode': 'generated' or 'mp-id' (auto-detected if omitted)
        config: AcidFilterConfig instance (uses defaults if None).
        mpr: Optional active MPRester instance for 'mp-id' mode.

    Returns:
        Dictionary with stability metrics, grid points, pass/fail status, and breakdown species.
    """
    cfg = config or AcidFilterConfig()
    started = time.perf_counter()

    cand_id = str(candidate.get("material_id") or candidate.get("candidate_id") or "unknown")
    formula = str(candidate.get("formula", ""))
    if not formula:
        raise ValueError(f"Candidate {cand_id} is missing 'formula'.")

    # Determine evaluation mode:
    # If formation energy is provided, we can evaluate locally via 'generated' mode
    # even for an MP candidate, saving API calls!
    formation_energy = candidate.get("e_form_per_atom_ev")
    if formation_energy is None:
        formation_energy = candidate.get("formation_energy_per_atom_eV")

    mode = candidate.get("mode")
    if not mode:
        if formation_energy is not None:
            mode = "generated"
        elif cand_id.startswith("mp-"):
            mode = "mp-id"
        else:
            raise ValueError(
                f"Candidate {cand_id} needs formation energy ('e_form_per_atom_ev') "
                "or a valid MP ID ('mp-XXXXX')."
            )

    comp = Composition(formula)
    comp_dict = non_ho_composition(comp)
    chemsys_elements = sorted(comp_dict.keys())

    api_key = cfg.get_api_key()

    if mode == "generated":
        if formation_energy is None:
            raise ValueError(f"Formation energy is required for generated candidate {cand_id}")
        target_entry = make_generated_entry(cand_id, formula, float(formation_energy))
        ref_entries = get_cached_pourbaix_entries(chemsys_elements, api_key, cfg.cache_dir)
        # Avoid duplicate target entry in diagram
        entries = [e for e in ref_entries if str(getattr(e, "entry_id", "")) != cand_id]
        entries.append(target_entry)
        uncertainty = float(candidate.get("energy_uncertainty_eV_per_atom") or 0.0)

    elif mode == "mp-id":
        from mp_api.client import MPRester

        def _fetch_mp(client):
            doc = client.materials.summary.search(
                material_ids=[cand_id], fields=["material_id", "formula_pretty", "composition"]
            )
            if not doc:
                raise LookupError(f"Materials Project ID not found: {cand_id}")
            source_entries = client.get_entry_by_material_id(cand_id)
            if not source_entries:
                raise LookupError(f"No compatible thermodynamic entry found for {cand_id}")
            source_entry = choose_mp2020_entry(source_entries)
            all_entries = client.get_pourbaix_entries([source_entry])
            target = find_entry(all_entries, str(source_entry.entry_id))
            return target, all_entries

        if mpr is not None:
            target_entry, entries = _fetch_mp(mpr)
        else:
            with MPRester(api_key, mute_progress_bars=True) as client:
                target_entry, entries = _fetch_mp(client)
        uncertainty = 0.0

    else:
        raise ValueError(f"Unsupported mode: {mode}")

    # Build Pourbaix diagram
    diagram = PourbaixDiagram(
        entries,
        comp_dict=comp_dict,
        conc_dict={el: cfg.ion_concentration_M for el in comp_dict},
        filter_solids=cfg.filter_solids,
    )

    # Evaluate decomposition energy on pH-potential grid
    energies: list[float] = []
    points: list[dict[str, Any]] = []
    all_products: set[str] = set()

    for ph, rhe, she in cfg.grid.points():
        decomp_energy = float(diagram.get_decomposition_energy(target_entry, ph, she))
        energies.append(decomp_energy)
        stable_entry = diagram.get_stable_entry(ph, she)
        prods = phase_names(stable_entry)
        all_products.update(prods)
        points.append({
            "pH": ph,
            "potential_V_RHE": rhe,
            "potential_V_SHE": she,
            "delta_g_pbx_eV_per_atom": round(decomp_energy, 5),
            "equilibrium_species": prods,
        })

    min_val = min(energies)
    mean_val = sum(energies) / len(energies)
    max_val = max(energies)
    pass_threshold = cfg.stability_threshold_ev_per_atom
    acid_pass = max_val <= pass_threshold

    elapsed = round(time.perf_counter() - started, 3)

    return {
        "material_id": cand_id,
        "formula": formula,
        "chemsys": "-".join(chemsys_elements),
        "mode": mode,
        "status": "ok",
        "acid_pass": bool(acid_pass),
        "delta_g_pbx_min_ev_per_atom": round(min_val, 5),
        "delta_g_pbx_mean_ev_per_atom": round(mean_val, 5),
        "delta_g_pbx_max_ev_per_atom": round(max_val, 5),
        "conservative_max_ev_per_atom": round(max_val + uncertainty, 5),
        "stable_everywhere": bool(max_val <= 1e-6),
        "acid_stability_threshold_ev_per_atom": pass_threshold,
        "equilibrium_species": sorted(list(all_products)),
        "points_evaluated": len(points),
        "wall_time_s": elapsed,
        "points": points,
    }
