"""Run snapshot manager and persistent cumulative materials database utilities."""

from __future__ import annotations

import csv
from datetime import datetime
import json
import logging
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

logger = logging.getLogger("run_manager")

DATABASE_FIELDS: list[str] = [
    "material_id",
    "formula",
    "chemsys",
    "n_atoms",
    "filters_passed_count",
    "passed_all",
    # Filter 1: Bulk Stability
    "bulk_pass",
    "bulk_e_hull_ev_per_atom",
    "bulk_e_form_per_atom_ev",
    "bulk_energy_total_ev",
    "bulk_energy_per_atom_ev",
    "bulk_converged",
    "bulk_run_id",
    # Filter 2: Acid Stability
    "acid_pass",
    "acid_delta_g_pbx_min_ev_per_atom",
    "acid_delta_g_pbx_mean_ev_per_atom",
    "acid_delta_g_pbx_max_ev_per_atom",
    "acid_stable_everywhere",
    "acid_equilibrium_species",
    "acid_run_id",
    # Filter 3: Surface & Electrocatalytic Activity
    "surface_pass",
    "surface_overpotential_V",
    "surface_limiting_potential_V",
    "surface_best_slab",
    "surface_best_site",
    "surface_dG1_eV",
    "surface_dG2_eV",
    "surface_dG3_eV",
    "surface_dG4_eV",
    "surface_run_id",
    # Provenance & Geometry
    "relaxed_cif_path",
    "updated_at",
]


def _parse_bool(val: Any) -> Optional[bool]:
    if isinstance(val, bool):
        return val
    if val is None or val == "":
        return None
    s = str(val).strip().lower()
    if s in ("true", "1", "yes"):
        return True
    if s in ("false", "0", "no"):
        return False
    return None


def _parse_float(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _parse_int(val: Any) -> Optional[int]:
    if val is None or val == "":
        return None
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return None


def _sanitize_run_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip())
    return cleaned.strip("_-")


def create_run_dir(
    results_dir: Path | str = "results",
    run_name: Optional[str] = None,
) -> tuple[str, Path]:
    """Create a unique immutable run directory under results/runs/.

    Returns:
        Tuple of (run_id, run_dir_path).
    """
    runs_root = Path(results_dir) / "runs"
    runs_root.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    suffix = f"_{_sanitize_run_name(run_name)}" if run_name else ""
    base_id = f"{timestamp}{suffix}"

    candidate = runs_root / base_id
    counter = 1
    while candidate.exists():
        run_id = f"{base_id}_{counter:02d}"
        candidate = runs_root / run_id
        counter += 1
    else:
        run_id = candidate.name

    candidate.mkdir(parents=True, exist_ok=True)
    return run_id, candidate


def update_run_manifest(
    run_dir: Path,
    stage_key: str,
    metadata: dict[str, Any],
) -> Path:
    """Create or update run_manifest.json inside a run directory."""
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = run_dir / "run_manifest.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}
    else:
        manifest = {
            "schema_version": 1,
            "run_id": run_dir.name,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "stages": {},
        }

    manifest["run_id"] = run_dir.name
    manifest["updated_at"] = datetime.now().isoformat(timespec="seconds")
    manifest.setdefault("stages", {})[stage_key] = metadata
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path


def _recompute_pass_summary(rec: dict[str, Any]) -> None:
    bp = _parse_bool(rec.get("bulk_pass"))
    ap = _parse_bool(rec.get("acid_pass"))
    sp = _parse_bool(rec.get("surface_pass"))

    rec["bulk_pass"] = bp
    rec["acid_pass"] = ap
    rec["surface_pass"] = sp

    passes = [p for p in (bp, ap, sp) if p is True]
    rec["filters_passed_count"] = len(passes)
    rec["passed_all"] = (bp is True) and (ap is True) and (sp is True)


def _derive_chemsys(formula: str) -> str:
    if not formula:
        return ""
    try:
        from pymatgen.core import Composition

        comp = Composition(formula)
        return "-".join(sorted(str(el) for el in comp.elements))
    except Exception:
        return ""


def load_database(results_dir: Path | str = "results") -> dict[str, dict[str, Any]]:
    """Load the persistent master materials database keyed by material_id."""
    db_dir = Path(results_dir) / "database"
    json_path = db_dir / "materials_db.json"
    csv_path = db_dir / "materials_db.csv"

    if json_path.is_file():
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            rows = payload.get("records", []) if isinstance(payload, dict) else payload
            return {r["material_id"]: r for r in rows if r.get("material_id")}
        except Exception as e:
            logger.warning(f"Failed reading {json_path}: {e}. Trying CSV fallback.")

    if csv_path.is_file():
        records: dict[str, dict[str, Any]] = {}
        with csv_path.open(newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                mid = row.get("material_id")
                if not mid:
                    continue
                rec: dict[str, Any] = dict(row)
                for bkey in ("bulk_pass", "acid_pass", "surface_pass", "passed_all", "bulk_converged", "acid_stable_everywhere"):
                    if bkey in rec:
                        rec[bkey] = _parse_bool(rec[bkey])
                for fkey in (
                    "bulk_e_hull_ev_per_atom", "bulk_e_form_per_atom_ev",
                    "bulk_energy_total_ev", "bulk_energy_per_atom_ev",
                    "acid_delta_g_pbx_min_ev_per_atom", "acid_delta_g_pbx_mean_ev_per_atom",
                    "acid_delta_g_pbx_max_ev_per_atom", "surface_overpotential_V",
                    "surface_limiting_potential_V", "surface_dG1_eV", "surface_dG2_eV",
                    "surface_dG3_eV", "surface_dG4_eV",
                ):
                    if fkey in rec:
                        rec[fkey] = _parse_float(rec[fkey])
                rec["n_atoms"] = _parse_int(rec.get("n_atoms"))
                rec["filters_passed_count"] = _parse_int(rec.get("filters_passed_count")) or 0
                records[mid] = rec
        return records

    return {}


def save_database(
    db_records: dict[str, dict[str, Any]],
    results_dir: Path | str = "results",
) -> tuple[Path, Path]:
    """Persist master materials database to CSV and JSON."""
    db_dir = Path(results_dir) / "database"
    db_dir.mkdir(parents=True, exist_ok=True)
    csv_path = db_dir / "materials_db.csv"
    json_path = db_dir / "materials_db.json"

    sorted_rows: list[dict[str, Any]] = []
    for mid in sorted(db_records.keys()):
        rec = dict(db_records[mid])
        _recompute_pass_summary(rec)
        sorted_rows.append(rec)

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=DATABASE_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for r in sorted_rows:
            csv_row = {
                k: ("" if r.get(k) is None else r.get(k))
                for k in DATABASE_FIELDS
            }
            writer.writerow(csv_row)

    json_payload = {
        "schema_version": 1,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "total_materials": len(sorted_rows),
        "passed_bulk_count": sum(1 for r in sorted_rows if r.get("bulk_pass") is True),
        "passed_acid_count": sum(1 for r in sorted_rows if r.get("acid_pass") is True),
        "passed_surface_count": sum(1 for r in sorted_rows if r.get("surface_pass") is True),
        "passed_all_count": sum(1 for r in sorted_rows if r.get("passed_all") is True),
        "records": sorted_rows,
    }
    json_path.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")
    return csv_path, json_path


def _update_per_material_json(
    db_dir: Path,
    mid: str,
    db_entry: dict[str, Any],
    stage: str,
    run_id: str,
    raw_record: dict[str, Any],
) -> None:
    mats_dir = db_dir / "materials"
    mats_dir.mkdir(parents=True, exist_ok=True)
    mat_path = mats_dir / f"{mid}.json"

    if mat_path.is_file():
        try:
            doc = json.loads(mat_path.read_text(encoding="utf-8"))
        except Exception:
            doc = {}
    else:
        doc = {"material_id": mid}

    doc["material_id"] = mid
    doc["formula"] = db_entry.get("formula", doc.get("formula", ""))
    doc["chemsys"] = db_entry.get("chemsys", doc.get("chemsys", ""))
    doc["relaxed_cif_path"] = db_entry.get("relaxed_cif_path", doc.get("relaxed_cif_path", ""))
    doc["updated_at"] = db_entry.get("updated_at")
    doc["summary"] = {
        "bulk_pass": db_entry.get("bulk_pass"),
        "acid_pass": db_entry.get("acid_pass"),
        "surface_pass": db_entry.get("surface_pass"),
        "filters_passed_count": db_entry.get("filters_passed_count"),
        "passed_all": db_entry.get("passed_all"),
    }

    # Strip large per-grid point arrays when storing compact canonical view, or preserve detail
    stage_payload = {
        k: v for k, v in raw_record.items() if k != "points"
    }
    stage_payload["run_id"] = run_id
    doc[f"filter_{stage}"] = stage_payload

    history = doc.setdefault("run_history", [])
    history.append({
        "stage": stage,
        "run_id": run_id,
        "timestamp": db_entry.get("updated_at"),
        "status": raw_record.get("status", "ok"),
    })

    mat_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")


def upsert_database(
    stage_records: list[dict[str, Any]],
    stage: str,
    run_id: str,
    results_dir: Path | str = "results",
    relaxed_cifs_dir: Path | str = "results/01_bulk_stability/relaxed_cifs",
) -> tuple[Path, Path]:
    """Upsert stage evaluation records into the cumulative materials database.

    Only updates the columns belonging to `stage` ('bulk', 'acid', or 'surface'),
    preserving results from other stages and previously evaluated materials.
    """
    if stage not in ("bulk", "acid", "surface"):
        raise ValueError(f"stage must be 'bulk', 'acid', or 'surface'; got {stage!r}")

    results_path = Path(results_dir)
    db_dir = results_path / "database"
    relaxed_dir = Path(relaxed_cifs_dir)
    db_records = load_database(results_path)
    now_iso = datetime.now().isoformat(timespec="seconds")

    for rec in stage_records:
        mid = rec.get("material_id")
        if not mid:
            continue

        entry = db_records.setdefault(mid, {"material_id": mid})
        if rec.get("formula"):
            entry["formula"] = rec["formula"]
        if not entry.get("chemsys") and entry.get("formula"):
            entry["chemsys"] = _derive_chemsys(entry["formula"])

        if stage == "bulk":
            if rec.get("n_atoms") is not None:
                entry["n_atoms"] = _parse_int(rec.get("n_atoms"))
            if "bulk_pass" in rec:
                entry["bulk_pass"] = _parse_bool(rec.get("bulk_pass"))
            if rec.get("e_hull_ev_per_atom") is not None:
                entry["bulk_e_hull_ev_per_atom"] = _parse_float(rec.get("e_hull_ev_per_atom"))
            if rec.get("e_form_per_atom_ev") is not None:
                entry["bulk_e_form_per_atom_ev"] = _parse_float(rec.get("e_form_per_atom_ev"))
            if rec.get("energy_total_ev") is not None:
                entry["bulk_energy_total_ev"] = _parse_float(rec.get("energy_total_ev"))
            if rec.get("energy_per_atom_ev") is not None:
                entry["bulk_energy_per_atom_ev"] = _parse_float(rec.get("energy_per_atom_ev"))
            if rec.get("converged") is not None:
                entry["bulk_converged"] = _parse_bool(rec.get("converged"))
            entry["bulk_run_id"] = run_id

            cif_path = rec.get("relaxed_cif")
            if not cif_path:
                cand_cif = relaxed_dir / f"{mid}_relaxed.cif"
                if cand_cif.is_file():
                    cif_path = str(cand_cif.resolve())
            if cif_path:
                entry["relaxed_cif_path"] = cif_path

        elif stage == "acid":
            if rec.get("chemsys"):
                entry["chemsys"] = rec["chemsys"]
            if "acid_pass" in rec:
                entry["acid_pass"] = _parse_bool(rec.get("acid_pass"))
            if rec.get("delta_g_pbx_min_ev_per_atom") is not None:
                entry["acid_delta_g_pbx_min_ev_per_atom"] = _parse_float(rec.get("delta_g_pbx_min_ev_per_atom"))
            if rec.get("delta_g_pbx_mean_ev_per_atom") is not None:
                entry["acid_delta_g_pbx_mean_ev_per_atom"] = _parse_float(rec.get("delta_g_pbx_mean_ev_per_atom"))
            if rec.get("delta_g_pbx_max_ev_per_atom") is not None:
                entry["acid_delta_g_pbx_max_ev_per_atom"] = _parse_float(rec.get("delta_g_pbx_max_ev_per_atom"))
            if rec.get("stable_everywhere") is not None:
                entry["acid_stable_everywhere"] = _parse_bool(rec.get("stable_everywhere"))
            eq = rec.get("equilibrium_species")
            if isinstance(eq, list):
                entry["acid_equilibrium_species"] = ";".join(str(x) for x in eq)
            elif isinstance(eq, str) and eq:
                entry["acid_equilibrium_species"] = eq
            entry["acid_run_id"] = run_id

        elif stage == "surface":
            if "surface_pass" in rec:
                entry["surface_pass"] = _parse_bool(rec.get("surface_pass"))
            if rec.get("overpotential_V") is not None:
                entry["surface_overpotential_V"] = _parse_float(rec.get("overpotential_V"))
            if rec.get("limiting_potential_V") is not None:
                entry["surface_limiting_potential_V"] = _parse_float(rec.get("limiting_potential_V"))
            if rec.get("best_slab_id"):
                entry["surface_best_slab"] = rec["best_slab_id"]
            if rec.get("best_site_type"):
                entry["surface_best_site"] = rec["best_site_type"]
            for idx in range(1, 5):
                k = f"dG{idx}_eV"
                if rec.get(k) is not None:
                    entry[f"surface_{k}"] = _parse_float(rec.get(k))
            entry["surface_run_id"] = run_id

        if not entry.get("relaxed_cif_path"):
            cand_cif = relaxed_dir / f"{mid}_relaxed.cif"
            if cand_cif.is_file():
                entry["relaxed_cif_path"] = str(cand_cif.resolve())

        entry["updated_at"] = now_iso
        _recompute_pass_summary(entry)
        _update_per_material_json(db_dir, mid, entry, stage, run_id, rec)

    return save_database(db_records, results_path)


def build_run_summary(
    run_dir: Path,
    relaxed_cifs_dir: Path | str = "results/01_bulk_stability/relaxed_cifs",
) -> tuple[Path, Path, list[dict[str, Any]]]:
    """Consolidate per-stage CSVs inside a single run_dir into run_summary.csv & .json."""
    run_path = Path(run_dir)
    relaxed_dir = Path(relaxed_cifs_dir)
    run_id = run_path.name
    candidates: dict[str, dict[str, Any]] = {}

    bulk_csv = run_path / "01_bulk_stability.csv"
    if bulk_csv.is_file():
        with bulk_csv.open(newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                mid = row.get("material_id")
                if not mid:
                    continue
                c = candidates.setdefault(mid, {"material_id": mid})
                c["formula"] = row.get("formula", "")
                c["n_atoms"] = _parse_int(row.get("n_atoms"))
                c["bulk_pass"] = _parse_bool(row.get("bulk_pass"))
                c["bulk_e_hull_ev_per_atom"] = _parse_float(row.get("e_hull_ev_per_atom"))
                c["bulk_e_form_per_atom_ev"] = _parse_float(row.get("e_form_per_atom_ev"))
                c["bulk_energy_total_ev"] = _parse_float(row.get("energy_total_ev"))
                c["bulk_energy_per_atom_ev"] = _parse_float(row.get("energy_per_atom_ev"))
                c["bulk_converged"] = _parse_bool(row.get("converged"))
                c["bulk_run_id"] = run_id

    acid_csv = run_path / "02_acid_stability.csv"
    if acid_csv.is_file():
        with acid_csv.open(newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                mid = row.get("material_id")
                if not mid:
                    continue
                c = candidates.setdefault(mid, {"material_id": mid})
                if row.get("formula"):
                    c["formula"] = row["formula"]
                if row.get("chemsys"):
                    c["chemsys"] = row["chemsys"]
                c["acid_pass"] = _parse_bool(row.get("acid_pass"))
                c["acid_delta_g_pbx_min_ev_per_atom"] = _parse_float(row.get("delta_g_pbx_min_ev_per_atom"))
                c["acid_delta_g_pbx_mean_ev_per_atom"] = _parse_float(row.get("delta_g_pbx_mean_ev_per_atom"))
                c["acid_delta_g_pbx_max_ev_per_atom"] = _parse_float(row.get("delta_g_pbx_max_ev_per_atom"))
                c["acid_stable_everywhere"] = _parse_bool(row.get("stable_everywhere"))
                c["acid_equilibrium_species"] = row.get("equilibrium_species", "")
                c["acid_run_id"] = run_id

    surf_csv = run_path / "03_surface_activity.csv"
    if surf_csv.is_file():
        with surf_csv.open(newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                mid = row.get("material_id")
                if not mid:
                    continue
                c = candidates.setdefault(mid, {"material_id": mid})
                if row.get("formula"):
                    c["formula"] = row["formula"]
                c["surface_pass"] = _parse_bool(row.get("surface_pass"))
                c["surface_overpotential_V"] = _parse_float(row.get("overpotential_V"))
                c["surface_limiting_potential_V"] = _parse_float(row.get("limiting_potential_V"))
                c["surface_best_slab"] = row.get("best_slab_id", "")
                c["surface_best_site"] = row.get("best_site_type", "")
                for idx in range(1, 5):
                    k = f"dG{idx}_eV"
                    c[f"surface_{k}"] = _parse_float(row.get(k))
                c["surface_run_id"] = run_id

    records: list[dict[str, Any]] = []
    for mid in sorted(candidates.keys()):
        c = candidates[mid]
        if not c.get("chemsys") and c.get("formula"):
            c["chemsys"] = _derive_chemsys(c["formula"])
        cand_cif = relaxed_dir / f"{mid}_relaxed.cif"
        c["relaxed_cif_path"] = str(cand_cif.resolve()) if cand_cif.is_file() else ""
        _recompute_pass_summary(c)
        records.append(c)

    csv_path = run_path / "run_summary.csv"
    json_path = run_path / "run_summary.json"

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=DATABASE_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for r in records:
            writer.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in DATABASE_FIELDS})

    json_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "run_id": run_id,
                "total_candidates": len(records),
                "passed_all_count": sum(1 for r in records if r.get("passed_all") is True),
                "records": records,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return csv_path, json_path, records


def seed_database_from_existing(
    results_dir: Path | str = "results",
    relaxed_cifs_dir: Path | str = "results/01_bulk_stability/relaxed_cifs",
    include_mock_surface: bool = False,
) -> tuple[int, Path, Path]:
    """Backfill results/database/ from existing *_relaxed_meta.json and summary files."""
    results_path = Path(results_dir)
    relaxed_dir = Path(relaxed_cifs_dir)
    meta_files = sorted(relaxed_dir.glob("*_relaxed_meta.json"))

    # Detect if surface_filter_summary.json was generated in mock mode
    mock_surface_ids: set[str] = set()
    surf_json = results_path / "03_surface_activity" / "surface_filter_summary.json"
    if not include_mock_surface and surf_json.is_file():
        try:
            surf_payload = json.loads(surf_json.read_text(encoding="utf-8"))
            if surf_payload.get("settings", {}).get("mock_mode"):
                mock_surface_ids = {
                    r.get("material_id") for r in surf_payload.get("results", []) if r.get("material_id")
                }
        except Exception:
            pass

    bulk_records: list[dict[str, Any]] = []
    acid_records: list[dict[str, Any]] = []
    surface_records: list[dict[str, Any]] = []

    for mf in meta_files:
        try:
            data = json.loads(mf.read_text(encoding="utf-8"))
        except Exception:
            continue
        mid = data.get("material_id")
        if not mid:
            continue

        if "bulk_pass" in data or "e_hull_ev_per_atom" in data:
            bulk_records.append(data)

        if "acid_pass" in data:
            acid_records.append({
                "material_id": mid,
                "formula": data.get("formula", ""),
                "acid_pass": data.get("acid_pass"),
                "delta_g_pbx_min_ev_per_atom": data.get("acid_delta_g_pbx_min_ev_per_atom"),
                "delta_g_pbx_mean_ev_per_atom": data.get("acid_delta_g_pbx_mean_ev_per_atom"),
                "delta_g_pbx_max_ev_per_atom": data.get("acid_delta_g_pbx_max_ev_per_atom"),
                "equilibrium_species": data.get("acid_equilibrium_species", []),
            })

        if "surface_pass" in data and mid not in mock_surface_ids:
            surface_records.append({
                "material_id": mid,
                "formula": data.get("formula", ""),
                "surface_pass": data.get("surface_pass"),
                "overpotential_V": data.get("surface_overpotential_V"),
                "limiting_potential_V": data.get("surface_limiting_potential_V"),
                "best_slab_id": data.get("surface_best_slab"),
                "best_site_type": data.get("surface_best_site"),
                "dG1_eV": data.get("surface_dG1_eV"),
                "dG2_eV": data.get("surface_dG2_eV"),
                "dG3_eV": data.get("surface_dG3_eV"),
                "dG4_eV": data.get("surface_dG4_eV"),
            })

    if bulk_records:
        upsert_database(bulk_records, stage="bulk", run_id="legacy_seed", results_dir=results_path, relaxed_cifs_dir=relaxed_dir)
    if acid_records:
        upsert_database(acid_records, stage="acid", run_id="legacy_seed", results_dir=results_path, relaxed_cifs_dir=relaxed_dir)
    if surface_records:
        upsert_database(surface_records, stage="surface", run_id="legacy_seed", results_dir=results_path, relaxed_cifs_dir=relaxed_dir)

    csv_path, json_path = save_database(load_database(results_path), results_path)
    return len(meta_files), csv_path, json_path
