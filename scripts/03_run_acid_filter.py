#!/usr/bin/env python3
"""Stage 2: Batch Electrochemical Acid Stability Filter Runner.

Evaluates aqueous electrochemical decomposition energy (delta_G_pbx) across
pH 0-3 and 1.23-2.00 V vs. RHE using Materials Project Pourbaix references.

Ingests candidate records from:
  - Bulk stability summary: results/01_bulk_stability/bulk_filter_summary.csv
  - Benchmark candidate list: data/benchmarks/candidates.csv
  - Explicit candidate CSV passed via --input-csv

Outputs:
  - Summary CSV: results/02_acid_stability/acid_filter_summary.csv
  - Summary JSON: results/02_acid_stability/acid_filter_summary.json
  - Updates per-candidate metadata JSON in results/01_bulk_stability/relaxed_cifs/

Usage Examples:
    # Run on all candidates from Filter 1:
    python scripts/03_run_acid_filter.py

    # Run only on candidates that passed bulk stability:
    python scripts/03_run_acid_filter.py --only-bulk-pass

    # Run on a sample of 5 candidates:
    python scripts/03_run_acid_filter.py --sample 5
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
from typing import Any, List, Optional

# Ensure project root is in sys.path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.filters.acid_stability.config import AcidFilterConfig, GridConfig
from src.filters.acid_stability.pourbaix import evaluate_acid_stability
from src.utils.run_manager import create_run_dir, update_run_manifest, upsert_database

logger = logging.getLogger("acid_filter")


def setup_logger(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )


def load_candidates_from_csv(csv_path: Path) -> list[dict[str, Any]]:
    """Load candidate records from CSV and normalize field names."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Input CSV not found: {csv_path}")

    records = []
    with csv_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            mat_id = row.get("material_id") or row.get("candidate_id") or row.get("id")
            formula = row.get("formula") or row.get("formula_pretty")
            # Parse formation energy (supports both stage CSV and master database CSV)
            e_form = (
                row.get("e_form_per_atom_ev")
                or row.get("bulk_e_form_per_atom_ev")
                or row.get("formation_energy_per_atom_eV")
            )
            e_form_val = float(e_form) if e_form not in (None, "") else None

            # Parse bulk pass
            bulk_pass_str = row.get("bulk_pass", "")
            bulk_pass = (
                bulk_pass_str.strip().lower() in ("true", "1", "yes")
                if bulk_pass_str != ""
                else None
            )

            acid_pass_str = row.get("acid_pass", "")
            acid_pass = (
                acid_pass_str.strip().lower() in ("true", "1", "yes")
                if acid_pass_str != ""
                else None
            )

            records.append({
                "material_id": mat_id,
                "formula": formula,
                "e_form_per_atom_ev": e_form_val,
                "bulk_pass": bulk_pass,
                "acid_pass": acid_pass,
                "original_row": row,
            })
    return records


def update_material_meta_json(
    material_id: str,
    acid_result: dict[str, Any],
    relaxed_cifs_dir: Path,
) -> None:
    """Update candidate *_relaxed_meta.json with acid stability metrics."""
    meta_path = relaxed_cifs_dir / f"{material_id}_relaxed_meta.json"
    if meta_path.is_file():
        try:
            with meta_path.open("r", encoding="utf-8") as f:
                data = json.load(f)

            data["acid_pass"] = acid_result.get("acid_pass")
            data["acid_delta_g_pbx_min_ev_per_atom"] = acid_result.get("delta_g_pbx_min_ev_per_atom")
            data["acid_delta_g_pbx_mean_ev_per_atom"] = acid_result.get("delta_g_pbx_mean_ev_per_atom")
            data["acid_delta_g_pbx_max_ev_per_atom"] = acid_result.get("delta_g_pbx_max_ev_per_atom")
            data["acid_equilibrium_species"] = acid_result.get("equilibrium_species")

            with meta_path.open("w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            logger.warning(f"Could not update {meta_path.name}: {e}")


def main():
    parser = argparse.ArgumentParser(
        description="Run Filter 2 (Electrochemical Acid Stability / Pourbaix analysis)."
    )
    parser.add_argument(
        "--input-csv",
        type=str,
        default=None,
        help="Path to input candidates CSV (default: results/01_bulk_stability/bulk_filter_summary.csv)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/02_acid_stability",
        help="Output directory (default: results/02_acid_stability)",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default="data/mp_cache/pourbaix",
        help="Directory to cache MP Pourbaix entries (default: data/mp_cache/pourbaix)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.10,
        help="Pass threshold for delta_G_pbx in eV/atom (default: 0.10)",
    )
    parser.add_argument(
        "--only-bulk-pass",
        action="store_true",
        help="Evaluate only candidates that passed Filter 1 (bulk_pass == True).",
    )
    parser.add_argument(
        "--from-db",
        action="store_true",
        help="Read candidate list from results/database/materials_db.csv.",
    )
    parser.add_argument(
        "--only-missing",
        action="store_true",
        help="Skip candidates that already have an acid_pass value in the input source.",
    )
    parser.add_argument(
        "--run-dir",
        type=str,
        default=None,
        help="Optional explicit run directory (used by run_screening_pipeline.py).",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Optional label for the run folder under results/runs/.",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="results",
        help="Root results directory (default: results).",
    )
    parser.add_argument(
        "--no-db-update",
        action="store_true",
        help="Do not upsert results into results/database/.",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="Randomly sample N candidate materials.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Evaluate only first N candidate materials.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sampling (default: 42).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )

    args = parser.parse_args()
    setup_logger(verbose=args.verbose)

    # Determine input CSV
    if args.input_csv:
        csv_path = Path(args.input_csv)
    elif args.from_db:
        csv_path = Path(args.results_dir) / "database" / "materials_db.csv"
    else:
        fallback_candidates = [
            Path(args.results_dir) / "01_bulk_stability" / "bulk_filter_summary.csv",
            Path("data/benchmarks/candidates.csv"),
        ]
        csv_path = next((p for p in fallback_candidates if p.is_file()), None)
        if not csv_path:
            logger.error("Could not find input candidate CSV. Specify --input-csv.")
            sys.exit(1)

    logger.info(f"Loading candidates from {csv_path}...")
    candidates = load_candidates_from_csv(csv_path)
    logger.info(f"Loaded {len(candidates)} total records from CSV.")

    if args.only_bulk_pass:
        candidates = [c for c in candidates if c.get("bulk_pass") is True]
        logger.info(f"Filtered for bulk_pass == True: {len(candidates)} remaining.")

    if args.only_missing:
        candidates = [c for c in candidates if c.get("acid_pass") is None]
        logger.info(f"Filtered for missing acid_pass: {len(candidates)} remaining.")

    if args.sample and len(candidates) > args.sample:
        random.seed(args.seed)
        candidates = random.sample(candidates, args.sample)
        logger.info(f"Sampled {len(candidates)} candidates (seed={args.seed}).")

    if args.limit and len(candidates) > args.limit:
        candidates = candidates[: args.limit]
        logger.info(f"Limited to first {len(candidates)} candidates.")

    if not candidates:
        logger.warning("No candidates to evaluate.")
        return

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    relaxed_cifs_dir = Path("results/01_bulk_stability/relaxed_cifs")

    config = AcidFilterConfig(
        stability_threshold_ev_per_atom=args.threshold,
        cache_dir=args.cache_dir,
    )

    logger.info("==================================================================")
    logger.info("Filter 2: Electrochemical Acid Stability (Pourbaix)")
    logger.info(f"Candidates to Evaluate: {len(candidates)}")
    logger.info(f"Threshold (delta_G_pbx): <= {config.stability_threshold_ev_per_atom:.2f} eV/atom")
    logger.info(f"pH Range:               {config.grid.ph_min} - {config.grid.ph_max}")
    logger.info(f"Potential Range:        {config.grid.potential_rhe_min} - {config.grid.potential_rhe_max} V vs RHE")
    logger.info(f"Cache Directory:        {config.cache_dir}")
    logger.info("==================================================================")

    results: list[dict[str, Any]] = []
    pass_count = 0
    fail_count = 0
    error_count = 0
    t0 = time.time()

    for idx, cand in enumerate(candidates, 1):
        mat_id = cand["material_id"]
        formula = cand["formula"]
        prefix = f"[{idx}/{len(candidates)}] {mat_id} ({formula})"

        try:
            res = evaluate_acid_stability(cand, config=config)
            is_pass = res.get("acid_pass", False)
            max_dg = res.get("delta_g_pbx_max_ev_per_atom", 0.0)
            status_str = "PASS" if is_pass else "FAIL"

            if is_pass:
                pass_count += 1
            else:
                fail_count += 1

            logger.info(
                f"{prefix} -> {status_str} (max dG_pbx: {max_dg:.4f} eV/atom, time: {res['wall_time_s']}s)"
            )
            results.append(res)

            # Update per-material relaxed metadata if it exists
            update_material_meta_json(mat_id, res, relaxed_cifs_dir)

        except Exception as e:
            error_count += 1
            logger.error(f"{prefix} -> ERROR: {e}")
            results.append({
                "material_id": mat_id,
                "formula": formula,
                "status": "error",
                "error": str(e),
                "acid_pass": False,
            })

    elapsed = round(time.time() - t0, 2)
    logger.info("==================================================================")
    logger.info(f"Acid stability evaluation completed in {elapsed}s.")
    logger.info(f"Total: {len(candidates)} | Passed: {pass_count} | Failed: {fail_count} | Errors: {error_count}")
    logger.info("==================================================================")

    # Write summary CSV & JSON to both latest-run dir and immutable run_dir
    if args.run_dir:
        run_dir = Path(args.run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        run_id = run_dir.name
    else:
        run_id, run_dir = create_run_dir(args.results_dir, run_name=args.run_name)

    summary_json_path = out_dir / "acid_filter_summary.json"
    run_json_path = run_dir / "02_acid_stability.json"
    json_payload = {
        "schema_version": 1,
        "run_id": run_id,
        "settings": {
            "threshold_ev_per_atom": config.stability_threshold_ev_per_atom,
            "ion_concentration_M": config.ion_concentration_M,
            "ph_range": [config.grid.ph_min, config.grid.ph_max],
            "potential_rhe_range": [config.grid.potential_rhe_min, config.grid.potential_rhe_max],
        },
        "total": len(candidates),
        "passed": pass_count,
        "failed": fail_count,
        "errors": error_count,
        "wall_time_s": elapsed,
        "results": results,
    }
    for jpath in (summary_json_path, run_json_path):
        with jpath.open("w", encoding="utf-8") as f:
            json.dump(json_payload, f, indent=2)

    # Flatten for summary CSV
    summary_csv_path = out_dir / "acid_filter_summary.csv"
    run_csv_path = run_dir / "02_acid_stability.csv"
    csv_fields = [
        "material_id",
        "formula",
        "chemsys",
        "status",
        "acid_pass",
        "delta_g_pbx_min_ev_per_atom",
        "delta_g_pbx_mean_ev_per_atom",
        "delta_g_pbx_max_ev_per_atom",
        "stable_everywhere",
        "equilibrium_species",
        "wall_time_s",
        "error",
    ]
    for cpath in (summary_csv_path, run_csv_path):
        with cpath.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=csv_fields)
            writer.writeheader()
            for r in results:
                eq_spec = ";".join(r.get("equilibrium_species", [])) if isinstance(r.get("equilibrium_species"), list) else ""
                writer.writerow({
                    "material_id": r.get("material_id"),
                    "formula": r.get("formula"),
                    "chemsys": r.get("chemsys", ""),
                    "status": r.get("status"),
                    "acid_pass": r.get("acid_pass"),
                    "delta_g_pbx_min_ev_per_atom": r.get("delta_g_pbx_min_ev_per_atom", ""),
                    "delta_g_pbx_mean_ev_per_atom": r.get("delta_g_pbx_mean_ev_per_atom", ""),
                    "delta_g_pbx_max_ev_per_atom": r.get("delta_g_pbx_max_ev_per_atom", ""),
                    "stable_everywhere": r.get("stable_everywhere", ""),
                    "equilibrium_species": eq_spec,
                    "wall_time_s": r.get("wall_time_s", ""),
                    "error": r.get("error", ""),
                })

    update_run_manifest(
        run_dir,
        "acid_stability",
        {
            "input_csv": str(csv_path),
            "threshold_ev_per_atom": config.stability_threshold_ev_per_atom,
            "total": len(candidates),
            "passed": pass_count,
            "failed": fail_count,
            "errors": error_count,
            "wall_time_s": elapsed,
        },
    )

    if not args.no_db_update:
        db_csv, _ = upsert_database(
            results,
            stage="acid",
            run_id=run_id,
            results_dir=args.results_dir,
            relaxed_cifs_dir=relaxed_cifs_dir,
        )
        logger.info(f"Database updated: {db_csv}")

    logger.info(f"Run snapshot saved to: {run_dir}")
    logger.info(f"Summary files saved to:")
    logger.info(f"  CSV:  {summary_csv_path}")
    logger.info(f"  JSON: {summary_json_path}")


if __name__ == "__main__":
    main()
