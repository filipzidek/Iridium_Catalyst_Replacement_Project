#!/usr/bin/env python3
"""Master Screening Pipeline Orchestrator for Ir-Replacement Catalyst Discovery.

Coordinates the complete 3-filter catalyst evaluation pipeline:
  - Filter 1: Bulk Thermodynamic Stability (MACE Relaxation + Convex Hull)
  - Filter 2: Electrochemical Acid Stability (Materials Project Pourbaix Diagrams)
  - Filter 3: Surface Stability & Electrocatalytic Activity (Slabs + OER Overpotentials)

Architecture:
  - Immutable Run Snapshots (results/runs/<run_id>/): Every run records its exact
    parameters, per-stage results, and run_summary.csv so runs can be debugged and
    compared without overwriting prior runs.
  - Persistent Master Database (results/database/materials_db.csv & .json):
    Every real run upserts evaluated materials into the cumulative database without
    losing data from earlier batches or standalone filter runs.
  - Exact Batch Handoff: When running sequentially (1 -> 2 -> 3), Stages 2 and 3
    automatically operate on the exact materials produced by Stage 1 in that run.

Usage Examples:
    # Run Filters 1 -> 2 -> 3 on specific CIFs (e.g., IrO2 and rutile TiO2):
    .venv\\Scripts\\python scripts/run_screening_pipeline.py --run-name iro2_tio2 ^
        --cifs data/raw_cifs/benchmarks/mp-2723.cif data/raw_cifs/benchmarks/mp-2657.cif

    # Run Filters 1 -> 2 -> 3 on an entire folder of unrelaxed CIFs:
    .venv\\Scripts\\python scripts/run_screening_pipeline.py --run-name gen_batch --input-dir data/raw_cifs/generated

    # Fast smoke-test mode (skips DB update by default):
    .venv\\Scripts\\python scripts/run_screening_pipeline.py --test-mock --limit 2

    # Backfill results/database/ from existing relaxed metadata files:
    .venv\\Scripts\\python scripts/run_screening_pipeline.py --seed-db
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

# Ensure project root is in sys.path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.utils.run_manager import (
    build_run_summary,
    create_run_dir,
    load_database,
    seed_database_from_existing,
    update_run_manifest,
)

logger = logging.getLogger("screening_pipeline")


def setup_logger(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )


def run_stage_subprocess(cmd: list[str], stage_name: str) -> bool:
    """Run a pipeline stage runner script via subprocess."""
    logger.info(f"--- Running {stage_name} ---")
    logger.debug(f"Command: {' '.join(cmd)}")
    t0 = time.time()
    try:
        proc = subprocess.run(cmd, check=True)
        elapsed = round(time.time() - t0, 2)
        logger.info(f"--- {stage_name} completed in {elapsed}s ---")
        return proc.returncode == 0
    except subprocess.CalledProcessError as e:
        logger.error(f"{stage_name} failed with exit code {e.returncode}")
        return False
    except Exception as e:
        logger.error(f"Error launching {stage_name}: {e}")
        return False


def print_pipeline_briefing(records: list[dict[str, Any]], title: str = "Executive Summary") -> None:
    """Print executive screening summary and top candidate rankings to console."""
    total = len(records)
    if total == 0:
        logger.warning("No records found to summarize.")
        return

    n_bulk = sum(1 for r in records if r.get("bulk_pass") is True)
    n_acid = sum(1 for r in records if r.get("acid_pass") is True)
    n_surf = sum(1 for r in records if r.get("surface_pass") is True)
    n_all = sum(1 for r in records if r.get("passed_all") is True)

    logger.info("==================================================================")
    logger.info(f"Catalyst Screening Pipeline: {title}")
    logger.info(f"Total Candidates:                  {total}")
    logger.info(f"Passed Filter 1 (Bulk Stability):  {n_bulk}/{total} ({n_bulk/total*100:.1f}%)")
    logger.info(f"Passed Filter 2 (Acid Stability):  {n_acid}/{total} ({n_acid/total*100:.1f}%)")
    logger.info(f"Passed Filter 3 (Surface OER):     {n_surf}/{total} ({n_surf/total*100:.1f}%)")
    logger.info(f"Passed ALL 3 Filters (Shortlist):  {n_all}/{total} ({n_all/total*100:.1f}%)")
    logger.info("==================================================================")

    sorted_candidates = sorted(
        records,
        key=lambda r: (
            -int(r.get("filters_passed_count") or 0),
            float(r["bulk_e_hull_ev_per_atom"]) if r.get("bulk_e_hull_ev_per_atom") is not None else 999.0,
            float(r["surface_overpotential_V"]) if r.get("surface_overpotential_V") is not None else 999.0,
        ),
    )

    logger.info("\nTop Candidate Rankings (Sorted by Filters Passed & Thermodynamic Stability):")
    logger.info(
        f"{'ID':<15} {'Formula':<12} {'Bulk':<7} {'E_hull(eV)':<11} "
        f"{'Acid':<7} {'dG_pbx(eV)':<11} {'OER':<7} {'eta_OER(V)':<11}"
    )
    logger.info("-" * 85)
    for r in sorted_candidates[:20]:
        mid = r.get("material_id", "")
        formula = r.get("formula", "")
        bp = str(r.get("bulk_pass")) if r.get("bulk_pass") is not None else "N/A"
        eh = f"{r['bulk_e_hull_ev_per_atom']:.3f}" if r.get("bulk_e_hull_ev_per_atom") is not None else "N/A"
        ap = str(r.get("acid_pass")) if r.get("acid_pass") is not None else "N/A"
        dg = f"{r['acid_delta_g_pbx_max_ev_per_atom']:.3f}" if r.get("acid_delta_g_pbx_max_ev_per_atom") is not None else "N/A"
        sp = str(r.get("surface_pass")) if r.get("surface_pass") is not None else "N/A"
        eta = f"{r['surface_overpotential_V']:.3f}" if r.get("surface_overpotential_V") is not None else "N/A"
        logger.info(f"{mid:<15} {formula:<12} {bp:<7} {eh:<11} {ap:<7} {dg:<11} {sp:<7} {eta:<11}")


def main():
    parser = argparse.ArgumentParser(
        description="Master Screening Pipeline Runner (Filters 1, 2, and 3) with Run Snapshots & Persistent DB."
    )
    parser.add_argument(
        "--stages",
        nargs="+",
        default=["all"],
        help="Stages to run ('1', '2', '3', or 'all'). Default: all",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Human-readable label appended to the run folder under results/runs/.",
    )
    parser.add_argument(
        "--run-dir",
        type=str,
        default=None,
        help="Optional existing run directory to resume/aggregate.",
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default=None,
        help="Input CIF directory for Filter 1 (default: data/raw_cifs/benchmarks).",
    )
    parser.add_argument(
        "--cifs",
        nargs="+",
        default=None,
        help="Explicit CIF files to process.",
    )
    parser.add_argument(
        "--input-csv",
        type=str,
        default=None,
        help="Optional CSV input when skipping Stage 1 (e.g., --stages 2 3).",
    )
    parser.add_argument(
        "--from-db",
        action="store_true",
        help="When skipping Stage 1, pull target candidates from results/database/materials_db.csv.",
    )
    parser.add_argument(
        "--only-missing",
        action="store_true",
        help="With --from-db, run only materials missing results for the requested stage(s).",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="results",
        help="Root results directory (default: results).",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="Sample N candidates (applied once in the first active stage and propagated downstream).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit to first N candidates (applied once in the first active stage and propagated downstream).",
    )
    parser.add_argument(
        "--model-size",
        choices=["small", "medium", "large"],
        default="medium",
        help="MACE model size (default: medium).",
    )
    parser.add_argument(
        "--surface-backend",
        choices=["mace", "fairchem"],
        default="mace",
        help="MLIP backend for Stage 3 surface filter (default: mace).",
    )
    parser.add_argument(
        "--fairchem-model",
        type=str,
        default="uma-s-1p2p1",
        help="FAIRChem/UMA model name when --surface-backend fairchem (default: uma-s-1p2p1).",
    )
    parser.add_argument(
        "--fairchem-task",
        type=str,
        default="oc22",
        help="FAIRChem task name for Stage 3 (default: oc22).",
    )
    parser.add_argument(
        "--surface-python",
        type=str,
        default=None,
        help="Optional Python executable path for Stage 3 (e.g. a dedicated UMA/fairchem venv).",
    )
    parser.add_argument(
        "--test-mock",
        action="store_true",
        help="Run Stage 3 in fast smoke-test mode (skips DB update by default).",
    )
    parser.add_argument(
        "--no-db-update",
        action="store_true",
        help="Do not upsert results from this run into results/database/.",
    )
    parser.add_argument(
        "--update-db",
        action="store_true",
        help="Force updating results/database/ even in --test-mock mode.",
    )
    parser.add_argument(
        "--seed-db",
        action="store_true",
        help="Backfill results/database/ from existing relaxed metadata files and exit.",
    )
    parser.add_argument(
        "--aggregate-only",
        action="store_true",
        help="Rebuild run_summary (if --run-dir provided) and display database summary without running stages.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose debug logging.",
    )

    args = parser.parse_args()
    setup_logger(verbose=args.verbose)
    results_path = Path(args.results_dir)

    if args.seed_db:
        n_files, db_csv, db_json = seed_database_from_existing(results_dir=results_path)
        logger.info(f"Seeded database from {n_files} metadata files:")
        logger.info(f"  DB CSV:  {db_csv}")
        logger.info(f"  DB JSON: {db_json}")
        db_records = list(load_database(results_path).values())
        print_pipeline_briefing(db_records, title="Cumulative Database Summary")
        return

    if args.aggregate_only:
        if args.run_dir:
            rdir = Path(args.run_dir)
            csv_file, json_file, run_records = build_run_summary(rdir)
            logger.info(f"Run summary rebuilt: {csv_file}")
            print_pipeline_briefing(run_records, title=f"Run Summary ({rdir.name})")
        else:
            db_records = list(load_database(results_path).values())
            if not db_records:
                logger.info("Database is currently empty. Run --seed-db to backfill existing results or run a pipeline stage.")
            else:
                print_pipeline_briefing(db_records, title="Cumulative Database Summary")
        return

    # Resolve or create immutable run directory
    if args.run_dir:
        run_dir = Path(args.run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        run_id = run_dir.name
    else:
        run_id, run_dir = create_run_dir(results_path, run_name=args.run_name)

    logger.info(f"Run ID:  {run_id}")
    logger.info(f"Run Dir: {run_dir}")

    should_no_db = args.no_db_update or (args.test_mock and not args.update_db)

    update_run_manifest(
        run_dir,
        "pipeline_config",
        {
            "stages": args.stages,
            "input_dir": args.input_dir,
            "cifs": args.cifs,
            "input_csv": args.input_csv,
            "from_db": args.from_db,
            "only_missing": args.only_missing,
            "sample": args.sample,
            "limit": args.limit,
            "model_size": args.model_size,
            "test_mock": args.test_mock,
            "update_db": not should_no_db,
        },
    )

    stages_to_run = set(args.stages)
    run_all = "all" in stages_to_run
    run_s1 = run_all or "1" in stages_to_run
    run_s2 = run_all or "2" in stages_to_run
    run_s3 = run_all or "3" in stages_to_run

    py_venv = str(Path(".venv/Scripts/python"))
    py_downloader = str(Path(".venv-downloader/Scripts/python"))

    stage1_csv = run_dir / "01_bulk_stability.csv"

    # --- Stage 1: Bulk Stability Filter ---
    if run_s1:
        cmd1 = [
            py_venv,
            "scripts/02_run_bulk_filter.py",
            "--model-size", args.model_size,
            "--run-dir", str(run_dir),
            "--results-dir", str(results_path),
        ]
        if args.input_dir:
            cmd1.extend(["--input-dir", args.input_dir])
        if args.cifs:
            cmd1.extend(["--cifs", *args.cifs])
        if args.sample:
            cmd1.extend(["--sample", str(args.sample)])
        if args.limit:
            cmd1.extend(["--limit", str(args.limit)])
        if should_no_db:
            cmd1.append("--no-db-update")
        ok1 = run_stage_subprocess(cmd1, "Stage 1: Bulk Stability Filter")
        if not ok1:
            logger.error("Aborting downstream stages because Stage 1 failed.")
            sys.exit(1)

    # --- Stage 2: Acid Stability Filter ---
    if run_s2:
        cmd2 = [
            py_downloader,
            "scripts/03_run_acid_filter.py",
            "--run-dir", str(run_dir),
            "--results-dir", str(results_path),
        ]
        if run_s1 and stage1_csv.is_file():
            # Exact handoff of Stage 1 materials (do NOT re-sample/limit!)
            cmd2.extend(["--input-csv", str(stage1_csv)])
        else:
            if args.input_csv:
                cmd2.extend(["--input-csv", args.input_csv])
            elif args.from_db:
                cmd2.append("--from-db")
            if args.only_missing:
                cmd2.append("--only-missing")
            if args.sample:
                cmd2.extend(["--sample", str(args.sample)])
            if args.limit:
                cmd2.extend(["--limit", str(args.limit)])
        if should_no_db:
            cmd2.append("--no-db-update")
        run_stage_subprocess(cmd2, "Stage 2: Acid Stability Filter")

    # --- Stage 3: Surface Stability & Activity Filter ---
    if run_s3:
        py_surface = args.surface_python or py_venv
        cmd3 = [
            py_surface,
            "scripts/04_run_surface_filter.py",
            "--backend", args.surface_backend,
            "--model-size", args.model_size,
            "--fairchem-model", args.fairchem_model,
            "--fairchem-task", args.fairchem_task,
            "--run-dir", str(run_dir),
            "--results-dir", str(results_path),
        ]
        if run_s1 and stage1_csv.is_file():
            # Exact handoff of Stage 1 materials (do NOT scan entire relaxed_cifs/)
            cmd3.extend(["--input-csv", str(stage1_csv)])
        else:
            if args.cifs:
                relaxed_cifs = [
                    str(results_path / "01_bulk_stability" / "relaxed_cifs" / f"{Path(c).stem}_relaxed.cif")
                    for c in args.cifs
                ]
                cmd3.extend(["--cifs", *relaxed_cifs])
            elif args.input_csv:
                cmd3.extend(["--input-csv", args.input_csv])
            elif args.from_db:
                cmd3.append("--from-db")
            if args.only_missing:
                cmd3.append("--only-missing")
            if args.sample:
                cmd3.extend(["--sample", str(args.sample)])
            if args.limit:
                cmd3.extend(["--limit", str(args.limit)])

        if args.test_mock:
            cmd3.append("--test-mock")
        if args.update_db:
            cmd3.append("--update-db")
        elif should_no_db:
            cmd3.append("--no-db-update")
        run_stage_subprocess(cmd3, "Stage 3: Surface Activity Filter")

    # --- Build Run Summary & Report ---
    run_csv, run_json, run_records = build_run_summary(
        run_dir,
        relaxed_cifs_dir=results_path / "01_bulk_stability" / "relaxed_cifs",
    )

    logger.info(f"\nRun snapshot completed:")
    logger.info(f"  Run Summary CSV:  {run_csv}")
    logger.info(f"  Run Summary JSON: {run_json}")
    if not should_no_db:
        logger.info(f"  Master DB CSV:    {results_path / 'database' / 'materials_db.csv'}\n")
    else:
        logger.info("  Master DB:        Not modified (--no-db-update / --test-mock active)\n")

    print_pipeline_briefing(run_records, title=f"Run Summary ({run_id})")


if __name__ == "__main__":
    main()
