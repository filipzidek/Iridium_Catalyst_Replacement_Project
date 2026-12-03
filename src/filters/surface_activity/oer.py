"""Thermodynamic Computational Hydrogen Electrode (CHE) OER model energetics."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional


def adsorption_energy(e_ads_slab: float, e_clean_slab: float, reference_e: float) -> float:
    """Compute electronic adsorption energy: Delta E = E(ads+slab) - E(slab) - E(ref)."""
    return float(e_ads_slab - e_clean_slab - reference_e)


def che_reference_energy(species: str, e_h2o: float, e_h2: float) -> float:
    """Compute gas-phase CHE reference energy E(ref) relative to H2O and H2.

    Stoichiometries:
        *OH:  H2O - 0.5 H2
        *O:   H2O - H2
        *OOH: 2 H2O - 1.5 H2
    """
    sp = species.upper()
    if sp == "OH":
        return float(e_h2o - 0.5 * e_h2)
    if sp == "O":
        return float(e_h2o - e_h2)
    if sp == "OOH":
        return float(2.0 * e_h2o - 1.5 * e_h2)
    raise ValueError(f"Unsupported OER intermediate species: {species!r}")


def adsorption_free_energy(
    e_ads_slab: float,
    e_clean_slab: float,
    e_ref: float,
    zpe_ts_corr: float = 0.0,
) -> float:
    """Compute CHE adsorption free energy: dG = dE + (ZPE - TS)."""
    return float(adsorption_energy(e_ads_slab, e_clean_slab, e_ref) + zpe_ts_corr)


def oer_free_energies(
    dG_oh: float,
    dG_o: float,
    dG_ooh: float,
    water_to_h2: float = 4.92,
) -> list[float]:
    """Compute four one-electron free energy steps (dG1..dG4) for OER at U=0 V vs RHE.

    Reaction steps:
        1. H2O + * -> *OH + H+ + e-          (dG1 = dG_*OH)
        2. *OH -> *O + H+ + e-               (dG2 = dG_*O - dG_*OH)
        3. *O + H2O -> *OOH + H+ + e-        (dG3 = dG_*OOH - dG_*O)
        4. *OOH -> * + O2 + H+ + e-          (dG4 = 4.92 - dG_*OOH)

    Returns:
        List of [dG1, dG2, dG3, dG4] in eV.
    """
    dG1 = dG_oh
    dG2 = dG_o - dG_oh
    dG3 = dG_ooh - dG_o
    dG4 = water_to_h2 - dG_ooh
    return [float(dG1), float(dG2), float(dG3), float(dG4)]


def oer_overpotential(
    steps: list[float],
    equilibrium_V: float = 1.23,
    cycle_tolerance: float = 0.05,
) -> float:
    """Determine theoretical OER overpotential: eta_OER = max(dG1..dG4)/e - 1.23 V.

    Raises:
        ValueError: If steps do not contain 4 finite values or fail cycle closure.
    """
    if len(steps) != 4 or not all(math.isfinite(x) for x in steps):
        raise ValueError("Four finite one-electron free-energy steps are required.")
    total = sum(steps)
    expected_total = 4.0 * equilibrium_V
    if abs(total - expected_total) > cycle_tolerance:
        raise ValueError(
            f"OER cycle does not close to {expected_total:.2f} eV within {cycle_tolerance} eV "
            f"(sum = {total:.3f} eV)."
        )
    limiting_potential = max(steps)
    return float(limiting_potential - equilibrium_V)


def evaluate_active_site_oer(
    dG_oh: float,
    dG_o: float,
    dG_ooh: float,
    threshold_V: float = 0.50,
) -> dict[str, Any]:
    """Evaluate OER activity for a specific surface active site.

    Returns:
        Dict with dG steps, limiting potential, overpotential, and pass/fail status.
    """
    steps = oer_free_energies(dG_oh, dG_o, dG_ooh)
    limiting_pot = max(steps)
    eta = oer_overpotential(steps)
    passes = eta <= threshold_V

    return {
        "dG1_eV": round(steps[0], 4),
        "dG2_eV": round(steps[1], 4),
        "dG3_eV": round(steps[2], 4),
        "dG4_eV": round(steps[3], 4),
        "limiting_potential_V": round(limiting_pot, 4),
        "overpotential_V": round(eta, 4),
        "overpotential_threshold_V": threshold_V,
        "surface_pass": bool(passes),
    }
