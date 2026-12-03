#!/usr/bin/env python3
"""Stage 3: Batch Surface Stability & OER Electrocatalytic Activity Filter Runner.

Evaluates surface slabs, adsorption of OER intermediates (*OH, *O, *OOH),
MLIP relaxation (MACE-MP or FAIRChem UMA) with fixed substrate bottom layers,
post-relaxation QC, gas-phase CHE referencing, and theoretical OER overpotentials.

Ingests candidate structures from:
  - Relaxed CIFs: results/01_bulk_stability/relaxed_cifs/
  - Run/DB CSV via --input-csv or --from-db
  - Explicit CIFs via --cifs or --input-dir (e.g., data/raw_cifs/generated)

Outputs:
  - Summary CSV/JSON: results/03_surface_activity/surface_filter_summary.{csv,json}
  - Run snapshot:     results/runs/<run_id>/03_surface_activity.{csv,json}
  - Per-candidate artifacts (slabs, energies, relaxed .extxyz, logs)
  - Updates per-candidate metadata JSON in results/01_bulk_stability/relaxed_cifs/
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path
import random
import sys
import time
import traceback
from typing import Any, Optional

# Ensure project root is in sys.path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from ase.io import write as ase_write
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor

from src.filters.surface_activity.adsorbates import place_adsorbates, validate_relaxed_configuration
from src.filters.surface_activity.config import SurfaceFilterConfig
from src.filters.surface_activity.oer import (
    adsorption_energy,
    adsorption_free_energy,
    che_reference_energy,
    evaluate_active_site_oer,
)
from src.filters.surface_activity.relaxer import (
    compute_or_load_gas_references,
    load_calculator,
    relax_bulk_atoms,
    relax_slab_or_adsorbate,
)
from src.filters.surface_activity.slabs import generate_slabs_for_structure
from src.utils.run_manager import create_run_dir, update_run_manifest, upsert_database

logger = logging.getLogger("surface_filter")


def setup_logger(verbose: bool = False) -> None:
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )


def collect_candidate_cifs(
    input_dir: Optional[str] = None,
    specific_cifs: Optional[list[str]] = None,
) -> list[Path]:
    """Find candidate CIF files to process."""
    if specific_cifs:
        return [Path(p).resolve() for p in specific_cifs if Path(p).is_file()]

    search_dirs = [
        Path(input_dir) if input_dir else None,
        Path("results/01_bulk_stability/relaxed_cifs"),
        Path("data/raw_cifs/benchmarks"),
    ]
    for d in search_dirs:
        if d and d.is_dir():
            cifs = sorted(list(d.glob("*_relaxed.cif")))
            if not cifs:
                cifs = sorted(list(d.glob("*.cif")))
            if cifs:
                return cifs

    return []


def resolve_cifs_from_csv(
    csv_path: Path,
    relaxed_cifs_dir: Path,
    only_missing: bool = False,
    only_bulk_pass: bool = False,
    only_acid_pass: bool = False,
    skip_unconverged_bulk: bool = True,
) -> list[Path]:
    """Resolve relaxed CIF file paths for the materials listed in a stage/DB CSV."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Input CSV not found: {csv_path}")

    cifs: list[Path] = []
    with csv_path.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            mid = row.get("material_id") or row.get("candidate_id")
            if not mid:
                continue
            if only_bulk_pass and str(row.get("bulk_pass", "")).strip().lower() not in ("true", "1", "yes"):
                continue
            if only_acid_pass and str(row.get("acid_pass", "")).strip().lower() not in ("true", "1", "yes"):
                continue
            if skip_unconverged_bulk:
                conv_val = str(row.get("bulk_converged", row.get("converged", ""))).strip().lower()
                if conv_val in ("false", "0", "no"):
                    logger.warning(f"Skipping {mid}: bulk relaxation did not converge (bulk_converged={conv_val}).")
                    continue
            if only_missing and row.get("surface_pass", "").strip() != "":
                continue

            cif_str = row.get("relaxed_cif_path") or row.get("relaxed_cif") or ""
            cand = Path(cif_str) if cif_str else relaxed_cifs_dir / f"{mid}_relaxed.cif"
            if not cand.is_file():
                cand = relaxed_cifs_dir / f"{mid}_relaxed.cif"
            if cand.is_file():
                cifs.append(cand.resolve())
            else:
                logger.warning(f"Relaxed CIF not found for {mid}: {cand}")
    return cifs


def update_material_meta_json(
    material_id: str,
    surface_result: dict[str, Any],
    relaxed_cifs_dir: Path,
) -> None:
    """Update candidate *_relaxed_meta.json with surface activity metrics."""
    meta_path = relaxed_cifs_dir / f"{material_id}_relaxed_meta.json"
    if meta_path.is_file():
        try:
            with meta_path.open("r", encoding="utf-8") as f:
                data = json.load(f)

            data["surface_pass"] = surface_result.get("surface_pass")
            data["surface_best_slab"] = surface_result.get("best_slab_id")
            data["surface_best_site"] = surface_result.get("best_site_type")
            data["surface_limiting_potential_V"] = surface_result.get("limiting_potential_V")
            data["surface_overpotential_V"] = surface_result.get("overpotential_V")
            data["surface_dG1_eV"] = surface_result.get("dG1_eV")
            data["surface_dG2_eV"] = surface_result.get("dG2_eV")
            data["surface_dG3_eV"] = surface_result.get("dG3_eV")
            data["surface_dG4_eV"] = surface_result.get("dG4_eV")
            data["surface_backend"] = surface_result.get("backend")
            data["surface_model"] = surface_result.get("model_used")

            with meta_path.open("w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            logger.warning(f"Could not update {meta_path.name}: {e}")


def _write_dict_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    for row in rows[1:]:
        for k in row:
            if k not in fields:
                fields.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _evaluate_slab_oer_candidates(
    slab_record: dict[str, Any],
    valid_ads_rows: list[dict[str, Any]],
    config: SurfaceFilterConfig,
) -> list[dict[str, Any]]:
    """Compute OER candidates on a single slab from QC-passing adsorbate relaxations."""
    candidates: list[dict[str, Any]] = []
    mode = (config.che.site_matching_mode or "both").lower()
    slab_id = slab_record["slab_id"]
    hkl = slab_record["miller_index"]

    # 1. Same-site matching (OH, O, OOH at identical initial site_key)
    if mode in ("same_site", "both"):
        by_site: dict[str, dict[str, dict[str, Any]]] = {}
        for r in valid_ads_rows:
            by_site.setdefault(r["site_key"], {})
            prev = by_site[r["site_key"]].get(r["adsorbate"])
            if prev is None or r["dG_eV"] < prev["dG_eV"]:
                by_site[r["site_key"]][r["adsorbate"]] = r

        for site_key, sp_map in sorted(by_site.items()):
            if {"OH", "O", "OOH"}.issubset(sp_map.keys()):
                oer = evaluate_active_site_oer(
                    dG_oh=sp_map["OH"]["dG_eV"],
                    dG_o=sp_map["O"]["dG_eV"],
                    dG_ooh=sp_map["OOH"]["dG_eV"],
                    threshold_V=config.che.overpotential_threshold_V,
                )
                candidates.append({
                    "slab_id": slab_id,
                    "miller_index": hkl,
                    "matching_mode": "same_site",
                    "site_key": site_key,
                    "dG_OH_eV": round(sp_map["OH"]["dG_eV"], 4),
                    "dG_O_eV": round(sp_map["O"]["dG_eV"], 4),
                    "dG_OOH_eV": round(sp_map["OOH"]["dG_eV"], 4),
                    **oer,
                })

    # 2. Decoupled per-slab minimum (lowest-energy valid OH, O, OOH across sites on this facet)
    if mode in ("per_slab_min", "both"):
        best_by_sp: dict[str, dict[str, Any]] = {}
        for r in valid_ads_rows:
            sp = r["adsorbate"]
            if sp not in best_by_sp or r["dG_eV"] < best_by_sp[sp]["dG_eV"]:
                best_by_sp[sp] = r

        if {"OH", "O", "OOH"}.issubset(best_by_sp.keys()):
            site_label = (
                f"min(OH:{best_by_sp['OH']['site_key']},"
                f"O:{best_by_sp['O']['site_key']},"
                f"OOH:{best_by_sp['OOH']['site_key']})"
            )
            oer = evaluate_active_site_oer(
                dG_oh=best_by_sp["OH"]["dG_eV"],
                dG_o=best_by_sp["O"]["dG_eV"],
                dG_ooh=best_by_sp["OOH"]["dG_eV"],
                threshold_V=config.che.overpotential_threshold_V,
            )
            candidates.append({
                "slab_id": slab_id,
                "miller_index": hkl,
                "matching_mode": "per_slab_min",
                "site_key": site_label,
                "dG_OH_eV": round(best_by_sp["OH"]["dG_eV"], 4),
                "dG_O_eV": round(best_by_sp["O"]["dG_eV"], 4),
                "dG_OOH_eV": round(best_by_sp["OOH"]["dG_eV"], 4),
                **oer,
            })

    return candidates


def evaluate_single_candidate(
    cif_path: Path,
    config: SurfaceFilterConfig,
    calc=None,
    provenance: Optional[dict[str, Any]] = None,
    gas_refs: Optional[dict[str, Any]] = None,
    mock_mode: bool = False,
    artifacts_dir: Optional[Path] = None,
    pre_relax_bulk: bool = False,
) -> dict[str, Any]:
    """Execute Filter 3 for a single bulk crystal structure."""
    mat_id = cif_path.stem.replace("_relaxed", "")
    structure = Structure.from_file(cif_path)
    formula = structure.composition.reduced_formula

    started = time.perf_counter()

    if not mock_mode:
        if calc is None:
            calc, provenance = load_calculator(config.relaxation)
        elif provenance is None:
            provenance = {"backend": config.relaxation.backend, "model": config.relaxation.model_size}
        if gas_refs is None:
            gas_refs = compute_or_load_gas_references(calc, provenance, config.che)
    else:
        provenance = provenance or {"backend": "mock", "model": "mock"}
        gas_refs = gas_refs or {"H2O": 0.0, "H2": 0.0}

    if pre_relax_bulk and not mock_mode:
        logger.info(f"Pre-relaxing input bulk crystal {mat_id} ({formula})...")
        bulk_atoms = AseAtomsAdaptor.get_atoms(structure)
        bulk_res = relax_bulk_atoms(bulk_atoms, config.relaxation, calc=calc)
        if not bulk_res["converged"]:
            return {
                "material_id": mat_id,
                "formula": formula,
                "status": "error",
                "error": "Bulk pre-relaxation failed to converge",
                "surface_pass": False,
                "backend": provenance.get("backend"),
                "model_used": provenance.get("model"),
                "wall_time_s": round(time.perf_counter() - started, 3),
            }
        structure = AseAtomsAdaptor.get_structure(bulk_res["atoms"])

    logger.info(f"Generating slabs for {mat_id} ({formula})...")
    slab_records = generate_slabs_for_structure(structure, config.slab, structure_id=mat_id)

    if not slab_records:
        return {
            "material_id": mat_id,
            "formula": formula,
            "status": "error",
            "error": "No valid slabs generated with current Miller cutoff",
            "surface_pass": False,
            "backend": provenance.get("backend"),
            "model_used": provenance.get("model"),
            "wall_time_s": round(time.perf_counter() - started, 3),
        }

    cand_art_dir = (artifacts_dir / mat_id) if (artifacts_dir and config.save_artifacts) else None
    if cand_art_dir:
        cand_art_dir.mkdir(parents=True, exist_ok=True)
        _write_dict_csv(
            cand_art_dir / "slabs.csv",
            [{k: v for k, v in sr.items() if k != "slab"} for sr in slab_records],
        )

    if mock_mode:
        first_slab = slab_records[0]
        ads_records = place_adsorbates(first_slab["slab"], config.adsorbate, slab_id=first_slab["slab_id"])
        qc_pass_ads = [r for r in ads_records if r["qc_status"] == "pass"]
        if not qc_pass_ads:
            return {
                "material_id": mat_id,
                "formula": formula,
                "status": "error",
                "error": "All adsorbate configurations failed geometric QC overlap check",
                "surface_pass": False,
                "backend": "mock",
                "model_used": "mock",
                "wall_time_s": round(time.perf_counter() - started, 3),
            }
        dG_oh, dG_o, dG_ooh = 1.45, 3.05, 4.65
        oer_metrics = evaluate_active_site_oer(
            dG_oh=dG_oh,
            dG_o=dG_o,
            dG_ooh=dG_ooh,
            threshold_V=config.che.overpotential_threshold_V,
        )
        return {
            "material_id": mat_id,
            "formula": formula,
            "status": "ok",
            "backend": "mock",
            "model_used": "mock",
            "matching_mode": "mock",
            "best_slab_id": first_slab["slab_id"],
            "best_site_type": qc_pass_ads[0]["site_key"],
            "slab_miller_index": first_slab["miller_index"],
            "dG_OH_eV": dG_oh,
            "dG_O_eV": dG_o,
            "dG_OOH_eV": dG_ooh,
            "n_slabs_evaluated": 1,
            "n_configs_evaluated": len(qc_pass_ads),
            "n_qc_passed": len(qc_pass_ads),
            "wall_time_s": round(time.perf_counter() - started, 3),
            **oer_metrics,
        }

    corr = config.che.zpe_ts_corrections
    e_h2o = float(gas_refs["H2O"])
    e_h2 = float(gas_refs["H2"])

    all_energy_rows: list[dict[str, Any]] = []
    all_oer_candidates: list[dict[str, Any]] = []
    slabs_evaluated = 0
    total_configs_eval = 0
    total_qc_passed = 0

    for slab_rec in slab_records:
        slab = slab_rec["slab"]
        slab_id = slab_rec["slab_id"]
        ads_records = place_adsorbates(slab, config.adsorbate, slab_id=slab_id)
        qc_pass_ads = [r for r in ads_records if r["qc_status"] == "pass"]

        present_species = {r["adsorbate"] for r in qc_pass_ads}
        if not {"OH", "O", "OOH"}.issubset(present_species):
            logger.debug(f"Skipping {slab_id}: missing QC-passing intermediates ({sorted(present_species)})")
            continue

        slabs_evaluated += 1
        logger.info(
            f"Evaluating slab {slab_id} (hkl={slab_rec['miller_index']}, sym={slab_rec['is_symmetric']}, "
            f"stoich={slab_rec['is_stoichiometric']}, atoms={len(slab)}, placements={len(qc_pass_ads)})"
        )

        # 1. Relax clean slab
        clean_atoms = AseAtomsAdaptor.get_atoms(slab)
        clean_log = (cand_art_dir / f"{slab_id}_clean.log") if cand_art_dir else None
        try:
            clean_res = relax_slab_or_adsorbate(
                clean_atoms,
                config.relaxation,
                calc=calc,
                n_slab_atoms=len(slab),
                logfile=clean_log,
            )
        except Exception as exc:
            logger.warning(f"Clean slab relaxation error on {slab_id}: {exc}")
            all_energy_rows.append({
                "configuration_id": f"{slab_id}_clean",
                "slab_id": slab_id,
                "adsorbate": "clean",
                "site_key": "clean",
                "site_type": "clean",
                "status": "error",
                "qc_pass": False,
                "qc_reasons": f"{type(exc).__name__}: {exc}",
            })
            continue

        if cand_art_dir:
            ase_write(str(cand_art_dir / f"{slab_id}_clean_relaxed.extxyz"), clean_res["atoms"])

        clean_ok = clean_res["converged"] or not config.qc.require_convergence
        all_energy_rows.append({
            "configuration_id": f"{slab_id}_clean",
            "slab_id": slab_id,
            "adsorbate": "clean",
            "site_key": "clean",
            "site_type": "clean",
            "status": "converged" if clean_res["converged"] else "unconverged",
            "energy_eV": clean_res["energy_eV"],
            "max_force_eV_A": clean_res["max_force_eV_A"],
            "steps": clean_res["steps"],
            "wall_time_s": clean_res["wall_time_s"],
            "qc_pass": clean_ok,
            "qc_reasons": "" if clean_ok else "clean_slab_unconverged",
        })

        if not clean_ok:
            logger.warning(f"Clean slab {slab_id} failed to converge; skipping adsorbate placements on this slab.")
            continue

        e_clean = clean_res["energy_eV"]
        slab_valid_ads: list[dict[str, Any]] = []

        # 2. Relax each QC-passing adsorbate placement
        for ads_rec in qc_pass_ads:
            total_configs_eval += 1
            cfg_id = ads_rec["configuration_id"]
            sp = ads_rec["adsorbate"]
            init_atoms = AseAtomsAdaptor.get_atoms(ads_rec["structure"])
            ads_log = (cand_art_dir / f"{cfg_id}.log") if cand_art_dir else None

            try:
                res = relax_slab_or_adsorbate(
                    init_atoms,
                    config.relaxation,
                    calc=calc,
                    n_slab_atoms=ads_rec["n_slab_atoms"],
                    logfile=ads_log,
                )
                qc = validate_relaxed_configuration(
                    initial_atoms=init_atoms,
                    relaxed_atoms=res["atoms"],
                    adsorbate=sp,
                    adsorbate_indices=ads_rec["adsorbate_indices"],
                    converged=res["converged"],
                    energy_eV=res["energy_eV"],
                    max_force_eV_A=res["max_force_eV_A"],
                    fmax_target=config.relaxation.fmax_eV_A,
                    qc_config=config.qc,
                )
                e_ref = che_reference_energy(sp, e_h2o, e_h2)
                dE_val = adsorption_energy(res["energy_eV"], e_clean, e_ref)
                dG_val = adsorption_free_energy(
                    res["energy_eV"],
                    e_clean,
                    e_ref,
                    zpe_ts_corr=corr.get(sp, 0.0),
                )

                if cand_art_dir:
                    ase_write(str(cand_art_dir / f"{cfg_id}_relaxed.extxyz"), res["atoms"])

                row = {
                    "configuration_id": cfg_id,
                    "slab_id": slab_id,
                    "adsorbate": sp,
                    "site_key": ads_rec["site_key"],
                    "site_type": ads_rec["site_type"],
                    "status": "converged" if res["converged"] else "unconverged",
                    "energy_eV": res["energy_eV"],
                    "dE_eV": round(dE_val, 4),
                    "dG_eV": round(dG_val, 4),
                    "max_force_eV_A": res["max_force_eV_A"],
                    "steps": res["steps"],
                    "wall_time_s": res["wall_time_s"],
                    "qc_pass": qc["qc_pass"],
                    "qc_reasons": ";".join(qc["qc_reasons"]),
                    "min_ads_slab_dist_A": qc.get("min_ads_slab_dist_A"),
                    "max_slab_disp_A": qc.get("max_slab_disp_A"),
                    "oh_bond_A": qc.get("oh_bond_A"),
                    "oo_bond_A": qc.get("oo_bond_A"),
                }
                all_energy_rows.append(row)
                if qc["qc_pass"]:
                    total_qc_passed += 1
                    slab_valid_ads.append(row)

            except Exception as exc:
                if cand_art_dir:
                    (cand_art_dir / f"{cfg_id}.error.log").write_text(
                        traceback.format_exc(), encoding="utf-8"
                    )
                all_energy_rows.append({
                    "configuration_id": cfg_id,
                    "slab_id": slab_id,
                    "adsorbate": sp,
                    "site_key": ads_rec["site_key"],
                    "site_type": ads_rec["site_type"],
                    "status": "error",
                    "qc_pass": False,
                    "qc_reasons": f"{type(exc).__name__}: {exc}",
                })

        slab_candidates = _evaluate_slab_oer_candidates(slab_rec, slab_valid_ads, config)
        all_oer_candidates.extend(slab_candidates)

    if cand_art_dir:
        _write_dict_csv(cand_art_dir / "energies.csv", all_energy_rows)
        _write_dict_csv(cand_art_dir / "oer_candidates.csv", all_oer_candidates)

    elapsed = round(time.perf_counter() - started, 3)

    if not all_oer_candidates:
        return {
            "material_id": mat_id,
            "formula": formula,
            "status": "error",
            "error": (
                f"No valid complete OER intermediate set survived post-relaxation QC "
                f"(slabs_evaluated={slabs_evaluated}, configs_evaluated={total_configs_eval}, qc_passed={total_qc_passed})"
            ),
            "surface_pass": False,
            "backend": provenance.get("backend"),
            "model_used": provenance.get("model"),
            "n_slabs_evaluated": slabs_evaluated,
            "n_configs_evaluated": total_configs_eval,
            "n_qc_passed": total_qc_passed,
            "gas_H2O_eV": e_h2o,
            "gas_H2_eV": e_h2,
            "wall_time_s": elapsed,
        }

    # Prefer lowest overpotential; break ties in favor of same_site matching
    best = min(
        all_oer_candidates,
        key=lambda c: (
            c["overpotential_V"],
            0 if c["matching_mode"] == "same_site" else 1,
        ),
    )

    return {
        "material_id": mat_id,
        "formula": formula,
        "status": "ok",
        "backend": provenance.get("backend"),
        "model_used": provenance.get("model"),
        "matching_mode": best["matching_mode"],
        "best_slab_id": best["slab_id"],
        "best_site_type": best["site_key"],
        "slab_miller_index": best["miller_index"],
        "dG_OH_eV": best["dG_OH_eV"],
        "dG_O_eV": best["dG_O_eV"],
        "dG_OOH_eV": best["dG_OOH_eV"],
        "dG1_eV": best["dG1_eV"],
        "dG2_eV": best["dG2_eV"],
        "dG3_eV": best["dG3_eV"],
        "dG4_eV": best["dG4_eV"],
        "limiting_potential_V": best["limiting_potential_V"],
        "overpotential_V": best["overpotential_V"],
        "overpotential_threshold_V": best["overpotential_threshold_V"],
        "surface_pass": best["surface_pass"],
        "n_slabs_evaluated": slabs_evaluated,
        "n_configs_evaluated": total_configs_eval,
        "n_qc_passed": total_qc_passed,
        "gas_H2O_eV": e_h2o,
        "gas_H2_eV": e_h2,
        "wall_time_s": elapsed,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Run Filter 3 (Surface Stability & OER Activity Filter)."
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default=None,
        help="Directory containing candidate CIFs (defaults to relaxed_cifs if omitted)",
    )
    parser.add_argument("--cifs", nargs="+", default=None, help="Explicit CIF files to evaluate.")
    parser.add_argument(
        "--input-csv",
        type=str,
        default=None,
        help="CSV listing target materials (e.g. a run's 01_bulk_stability.csv) to resolve relaxed CIFs.",
    )
    parser.add_argument(
        "--from-db",
        action="store_true",
        help="Read candidate list from results/database/materials_db.csv.",
    )
    parser.add_argument(
        "--only-missing",
        action="store_true",
        help="Skip candidates that already have a surface_pass value in the CSV/database.",
    )
    parser.add_argument(
        "--only-bulk-pass",
        action="store_true",
        help="Evaluate only candidates with bulk_pass == True in the CSV/database.",
    )
    parser.add_argument(
        "--only-acid-pass",
        action="store_true",
        help="Evaluate only candidates with acid_pass == True in the CSV/database.",
    )
    parser.add_argument(
        "--allow-unconverged-bulk",
        action="store_true",
        help="Include candidates even if bulk_converged == False in CSV/DB.",
    )
    parser.add_argument(
        "--pre-relax-bulk",
        action="store_true",
        help="Run variable-cell MLIP relaxation on input CIFs before cutting slabs (useful for raw generated CIFs).",
    )
    parser.add_argument("--run-dir", type=str, default=None, help="Optional explicit run directory.")
    parser.add_argument("--run-name", type=str, default=None, help="Optional label for run folder under results/runs/.")
    parser.add_argument("--results-dir", type=str, default="results", help="Root results directory (default: results).")
    parser.add_argument("--no-db-update", action="store_true", help="Do not upsert results into results/database/.")
    parser.add_argument("--update-db", action="store_true", help="Force database upsert even in --test-mock mode.")
    parser.add_argument("--output-dir", type=str, default="results/03_surface_activity", help="Output directory.")
    parser.add_argument("--threshold", type=float, default=0.50, help="OER overpotential pass threshold in V.")

    # Model / Backend configuration
    parser.add_argument("--backend", choices=["mace", "fairchem"], default="mace", help="MLIP backend (mace or fairchem).")
    parser.add_argument("--model-size", choices=["small", "medium", "large"], default="medium", help="MACE-MP size.")
    parser.add_argument("--model-path", type=str, default=None, help="Explicit local MACE checkpoint path.")
    parser.add_argument("--fairchem-model", type=str, default="uma-s-1p2p1", help="FAIRChem/UMA model name.")
    parser.add_argument("--fairchem-task", type=str, default="oc22", help="FAIRChem task name (default: oc22).")
    parser.add_argument("--fairchem-settings", type=str, default="batch", help="FAIRChem inference settings.")
    parser.add_argument("--device", type=str, default=None, help="Device override ('cpu' or 'cuda').")

    # Slab / site / optimization controls
    parser.add_argument("--max-miller", type=int, default=1, help="Max Miller index (default: 1).")
    parser.add_argument("--max-slabs", type=int, default=6, help="Max ranked slabs per crystal (0 = unlimited).")
    parser.add_argument("--max-sites", type=int, default=6, help="Max ranked sites per slab (0 = unlimited).")
    parser.add_argument("--max-steps", type=int, default=350, help="Max FIRE optimization steps (default: 350).")
    parser.add_argument("--fmax", type=float, default=0.05, help="Force convergence criterion in eV/A.")
    parser.add_argument("--no-artifacts", action="store_true", help="Do not write relaxed .extxyz and logs per candidate.")

    parser.add_argument("--sample", type=int, default=None, help="Sample N candidate materials.")
    parser.add_argument("--limit", type=int, default=None, help="Limit evaluation to first N candidate materials.")
    parser.add_argument("--test-mock", action="store_true", help="Fast smoke-test mode (skips MLIP relaxations).")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging.")

    args = parser.parse_args()
    setup_logger(verbose=args.verbose)

    relaxed_cifs_dir = Path(args.results_dir) / "01_bulk_stability" / "relaxed_cifs"
    if args.cifs:
        cif_files = collect_candidate_cifs(args.input_dir, args.cifs)
    elif args.input_csv:
        cif_files = resolve_cifs_from_csv(
            Path(args.input_csv),
            relaxed_cifs_dir,
            only_missing=args.only_missing,
            only_bulk_pass=args.only_bulk_pass,
            only_acid_pass=args.only_acid_pass,
            skip_unconverged_bulk=not args.allow_unconverged_bulk,
        )
    elif args.from_db:
        db_csv = Path(args.results_dir) / "database" / "materials_db.csv"
        cif_files = resolve_cifs_from_csv(
            db_csv,
            relaxed_cifs_dir,
            only_missing=args.only_missing,
            only_bulk_pass=args.only_bulk_pass,
            only_acid_pass=args.only_acid_pass,
            skip_unconverged_bulk=not args.allow_unconverged_bulk,
        )
    else:
        cif_files = collect_candidate_cifs(args.input_dir, None)

    if not cif_files:
        logger.error("No candidate CIFs found to evaluate.")
        sys.exit(1)

    if args.sample and len(cif_files) > args.sample:
        cif_files = random.sample(cif_files, args.sample)
    if args.limit and len(cif_files) > args.limit:
        cif_files = cif_files[: args.limit]

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    should_update_db = args.update_db or (not args.no_db_update and not args.test_mock)

    config = SurfaceFilterConfig()
    config.che.overpotential_threshold_V = args.threshold
    config.che.gas_cache_path = str(out_dir / "gas_references_cache.json")
    config.slab.max_miller_index = args.max_miller
    config.slab.max_slabs = None if args.max_slabs <= 0 else args.max_slabs
    config.adsorbate.max_sites_per_slab = None if args.max_sites <= 0 else args.max_sites
    config.relaxation.backend = args.backend
    config.relaxation.model_size = args.model_size
    config.relaxation.model_path = args.model_path
    config.relaxation.fairchem_model = args.fairchem_model
    config.relaxation.fairchem_task = args.fairchem_task
    config.relaxation.fairchem_inference_settings = args.fairchem_settings
    config.relaxation.device = args.device
    config.relaxation.max_steps = args.max_steps
    config.relaxation.fmax_eV_A = args.fmax
    config.save_artifacts = not args.no_artifacts

    if args.run_dir:
        run_dir = Path(args.run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        run_id = run_dir.name
    else:
        run_id, run_dir = create_run_dir(args.results_dir, run_name=args.run_name)

    artifacts_dir = run_dir / "surface_artifacts" if config.save_artifacts else None

    model_desc = (
        f"MACE ({args.model_path or args.model_size})"
        if args.backend == "mace"
        else f"FAIRChem ({args.fairchem_model}, task={args.fairchem_task})"
    )

    logger.info("==================================================================")
    logger.info("Filter 3: Surface Stability & Electrocatalytic OER Activity")
    logger.info(f"Candidates to Evaluate: {len(cif_files)}")
    logger.info(f"Overpotential Target:   eta_OER <= {config.che.overpotential_threshold_V:.2f} V")
    logger.info(f"Slab / Site Limits:     max_hkl={config.slab.max_miller_index}, max_slabs={config.slab.max_slabs}, max_sites={config.adsorbate.max_sites_per_slab}")
    logger.info(f"Backend / Model:        {'TEST-MOCK' if args.test_mock else model_desc}")
    logger.info("==================================================================")

    calc = None
    provenance: dict[str, Any] = {"backend": "mock", "model": "mock"}
    gas_refs: dict[str, Any] = {"H2O": 0.0, "H2": 0.0}
    if not args.test_mock:
        calc, provenance = load_calculator(config.relaxation)
        gas_refs = compute_or_load_gas_references(calc, provenance, config.che)

    summary_json_path = out_dir / "surface_filter_summary.json"
    run_json_path = run_dir / "03_surface_activity.json"
    summary_csv_path = out_dir / "surface_filter_summary.csv"
    run_csv_path = run_dir / "03_surface_activity.csv"
    csv_fields = [
        "material_id",
        "formula",
        "status",
        "backend",
        "model_used",
        "matching_mode",
        "surface_pass",
        "overpotential_V",
        "limiting_potential_V",
        "dG1_eV",
        "dG2_eV",
        "dG3_eV",
        "dG4_eV",
        "dG_OH_eV",
        "dG_O_eV",
        "dG_OOH_eV",
        "best_slab_id",
        "best_site_type",
        "n_slabs_evaluated",
        "n_configs_evaluated",
        "n_qc_passed",
        "wall_time_s",
        "error",
    ]

    def _flush_progress(
        cur_results: list[dict[str, Any]],
        cur_pass: int,
        cur_fail: int,
        cur_elapsed: float,
        interrupted_flag: bool = False,
    ) -> None:
        json_payload = {
            "schema_version": 2,
            "run_id": run_id,
            "settings": {
                "overpotential_threshold_V": config.che.overpotential_threshold_V,
                "max_miller_index": config.slab.max_miller_index,
                "max_slabs": config.slab.max_slabs,
                "max_sites_per_slab": config.adsorbate.max_sites_per_slab,
                "backend": provenance.get("backend"),
                "model_provenance": provenance,
                "gas_references": gas_refs,
                "mock_mode": args.test_mock,
            },
            "total": len(cif_files),
            "completed": len(cur_results),
            "passed": cur_pass,
            "failed": cur_fail,
            "interrupted": interrupted_flag,
            "wall_time_s": cur_elapsed,
            "results": cur_results,
        }
        for jpath in (summary_json_path, run_json_path):
            with jpath.open("w", encoding="utf-8") as f:
                json.dump(json_payload, f, indent=2)

        for cpath in (summary_csv_path, run_csv_path):
            with cpath.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=csv_fields)
                writer.writeheader()
                for r in cur_results:
                    writer.writerow({k: r.get(k, "") for k in csv_fields})

        update_run_manifest(
            run_dir,
            "surface_activity",
            {
                "input_csv": args.input_csv,
                "cifs": args.cifs,
                "backend": provenance.get("backend"),
                "model_provenance": provenance,
                "overpotential_threshold_V": config.che.overpotential_threshold_V,
                "mock_mode": args.test_mock,
                "total": len(cif_files),
                "completed": len(cur_results),
                "passed": cur_pass,
                "failed": cur_fail,
                "interrupted": interrupted_flag,
                "wall_time_s": cur_elapsed,
            },
        )

    results: list[dict[str, Any]] = []
    pass_count = 0
    fail_count = 0
    interrupted = False
    t0 = time.time()

    try:
        for idx, cif in enumerate(cif_files, 1):
            prefix = f"[{idx}/{len(cif_files)}] {cif.name}"
            try:
                res = evaluate_single_candidate(
                    cif,
                    config,
                    calc=calc,
                    provenance=provenance,
                    gas_refs=gas_refs,
                    mock_mode=args.test_mock,
                    artifacts_dir=artifacts_dir,
                    pre_relax_bulk=args.pre_relax_bulk,
                )
                is_pass = res.get("surface_pass", False)
                eta = res.get("overpotential_V")
                status_str = "PASS" if is_pass else "FAIL"

                if is_pass:
                    pass_count += 1
                else:
                    fail_count += 1

                eta_str = f"{eta:.3f} V" if eta is not None else "N/A"
                extra = f" | {res.get('error')}" if res.get("status") == "error" else ""
                logger.info(f"{prefix} -> {status_str} (eta_OER: {eta_str}, time: {res.get('wall_time_s')}s{extra})")
                results.append(res)

            except KeyboardInterrupt:
                raise
            except Exception as e:
                logger.error(f"{prefix} -> ERROR: {e}")
                fail_count += 1
                res = {
                    "material_id": cif.stem.replace("_relaxed", ""),
                    "status": "error",
                    "error": str(e),
                    "surface_pass": False,
                    "backend": provenance.get("backend"),
                    "model_used": provenance.get("model"),
                }
                results.append(res)

            # Checkpoint per completed candidate so Ctrl+C / overnight termination loses zero work
            if should_update_db:
                update_material_meta_json(res["material_id"], res, relaxed_cifs_dir)
                upsert_database(
                    [res],
                    stage="surface",
                    run_id=run_id,
                    results_dir=args.results_dir,
                    relaxed_cifs_dir=relaxed_cifs_dir,
                )
            _flush_progress(results, pass_count, fail_count, round(time.time() - t0, 2), interrupted_flag=False)

    except KeyboardInterrupt:
        interrupted = True
        logger.warning(
            f"Interrupted by user after {len(results)}/{len(cif_files)} candidates. "
            "Flushing completed results..."
        )

    elapsed = round(time.time() - t0, 2)
    _flush_progress(results, pass_count, fail_count, elapsed, interrupted_flag=interrupted)

    logger.info("==================================================================")
    status_label = "interrupted" if interrupted else "complete"
    logger.info(f"Surface activity filter {status_label} in {elapsed}s.")
    logger.info(f"Completed: {len(results)}/{len(cif_files)} | Passed: {pass_count} | Failed: {fail_count}")
    logger.info("==================================================================")

    if should_update_db and results:
        logger.info(f"Database updated incrementally: {Path(args.results_dir) / 'database' / 'materials_db.csv'}")
    elif args.test_mock:
        logger.info("Test-mock mode: skipped updating persistent database (pass --update-db to force).")

    logger.info(f"Run snapshot saved to: {run_dir}")
    logger.info("Summary files saved to:")
    logger.info(f"  CSV:  {summary_csv_path}")
    logger.info(f"  JSON: {summary_json_path}")


if __name__ == "__main__":
    main()
