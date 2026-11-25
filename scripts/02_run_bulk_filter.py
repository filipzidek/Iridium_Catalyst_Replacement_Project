#!/usr/bin/env python3
"""Batch bulk stability filter runner (MACE Relaxation + Convex Hull).

Ingests CIF files (from benchmarks or generative models), relaxes them using
MACE-MP, calculates formation energies and energy above hull (E_hull) against
the offline Materials Project reference cache (data/mp_cache/), and determines
bulk stability pass/fail status.

Environment: Run with .venv (which contains PyTorch, MACE-MP, ASE, and Pymatgen).

Usage:
    # Run 10 random samples from benchmarks:
    .venv\Scripts\python scripts/02_run_bulk_filter.py --sample 10

    # Run specific CIF files:
    .venv\Scripts\python scripts/02_run_bulk_filter.py --cifs data/raw_cifs/benchmarks/mp-2723.cif

    # Run all CIFs in a folder:
    .venv\Scripts\python scripts/02_run_bulk_filter.py --input-dir data/raw_cifs/benchmarks

    # Run on model-generated CIFs:
    .venv\Scripts\python scripts/02_run_bulk_filter.py --input-dir data/raw_cifs/generated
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
from typing import List, Optional

# Ensure project root and src/ are in sys.path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src"))

from filters.bulk_stability.hull import evaluate_bulk_stability
from filters.bulk_stability.relaxer import relax_crystal
from src.utils.run_manager import create_run_dir, update_run_manifest, upsert_database

logger = logging.getLogger("bulk_filter")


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


def collect_cif_files(
    input_dir: Optional[Path] = None,
    specific_cifs: Optional[list[str]] = None,
) -> list[Path]:
    """Find all relevant .cif files based on user arguments."""
    cif_paths: list[Path] = []

    if specific_cifs:
        for p_str in specific_cifs:
            p = Path(p_str)
            if p.is_file():
                cif_paths.append(p.resolve())
            else:
                logger.warning(f"Specified CIF file does not exist: {p}")
        return sorted(list(set(cif_paths)))

    if input_dir and input_dir.is_dir():
        cif_paths = sorted(list(input_dir.glob("*.cif")))
        return cif_paths

    # Default fallback search
    candidates = [
        Path("data/raw_cifs/benchmarks"),
        Path("data/raw_cifs/generated"),
        Path("cifs"),
    ]
    for c in candidates:
        if c.is_dir():
            found = sorted(list(c.glob("*.cif")))
            if found:
                return found

    return []


def run_bulk_filter_single(
    cif_path: Path,
    out_dir: Path,
    refs_cache_path: str = "data/mp_cache",
    model_size: str = "medium",
    model_path: Optional[str] = None,
    fmax: float = 0.05,
    max_steps: int = 200,
    device: Optional[str] = None,
    threshold: float = 0.08,
    force_rerun: bool = False,
    recompute_hull: bool = False,
) -> dict:
    """Execute Relaxation + Convex Hull evaluation for a single CIF structure.

    Returns:
        Consolidated dictionary of results.
    """
    mat_id = cif_path.stem
    meta_json_path = out_dir / f"{mat_id}_relaxed_meta.json"
    relaxed_cif_path = out_dir / f"{mat_id}_relaxed.cif"

    # 1. Check if already completely evaluated
    if (
        not force_rerun
        and not recompute_hull
        and meta_json_path.is_file()
        and relaxed_cif_path.is_file()
    ):
        try:
            with open(meta_json_path, "r", encoding="utf-8") as f:
                existing_meta = json.load(f)
            if "bulk_pass" in existing_meta and "e_hull_ev_per_atom" in existing_meta:
                logger.info(f"[{mat_id}] Already evaluated in {meta_json_path.name}. Reusing results.")
                return existing_meta
        except Exception:
            pass

    # 2. Run MACE relaxation (if not already relaxed)
    needs_relaxation = force_rerun or not (meta_json_path.is_file() and relaxed_cif_path.is_file())
    if needs_relaxation:
        logger.info(f"[{mat_id}] Relaxing structure via MACE-MP ({model_size})...")
        relax_crystal(
            cif_path=str(cif_path),
            output_dir=str(out_dir),
            model_size=model_size,
            model_path=model_path,
            fmax=fmax,
            max_steps=max_steps,
            device=device,
        )
    else:
        logger.info(f"[{mat_id}] Relaxation file found, running hull evaluation...")

    # 3. Run Convex Hull evaluation
    evaluated_meta = evaluate_bulk_stability(
        meta_json_path=str(meta_json_path),
        refs_cache_path=refs_cache_path,
        e_hull_threshold=threshold,
    )

    return evaluated_meta


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Filter 1 (Bulk Stability: MACE Relaxation + Convex Hull) on candidate CIFs."
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default="data/raw_cifs/benchmarks",
        help="Directory containing input .cif files (default: data/raw_cifs/benchmarks)",
    )
    parser.add_argument(
        "--cifs",
        nargs="+",
        default=None,
        help="Explicit list of .cif paths to process",
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default="results/01_bulk_stability/relaxed_cifs",
        help="Output directory for relaxed CIFs & metadata (default: results/01_bulk_stability/relaxed_cifs)",
    )
    parser.add_argument(
        "--refs",
        type=str,
        default="data/mp_cache",
        help="Path to offline MP reference cache directory or file (default: data/mp_cache)",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="Randomly sample N structures from available CIFs",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sampling (default: 42)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process only first N structures",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.08,
        help="E_hull pass/fail threshold in eV/atom (default: 0.08)",
    )
    parser.add_argument(
        "--model-size",
        choices=["small", "medium", "large"],
        default="medium",
        help="MACE model size (default: medium)",
    )
    parser.add_argument(
        "--fmax",
        type=float,
        default=0.05,
        help="MACE force convergence threshold in eV/A (default: 0.05)",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=200,
        help="Maximum relaxation steps (default: 200)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use ('cpu' or 'cuda', default: auto-detect)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-running relaxation and hull evaluation even if output exists",
    )
    parser.add_argument(
        "--recompute-hull",
        action="store_true",
        help="Re-evaluate convex hull for already-relaxed CIFs without re-running MACE",
    )
    parser.add_argument(
        "--run-dir",
        type=str,
        default=None,
        help="Optional explicit run directory (used by run_screening_pipeline.py)",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Optional label for the run folder under results/runs/",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="results",
        help="Root results directory (default: results)",
    )
    parser.add_argument(
        "--no-db-update",
        action="store_true",
        help="Do not upsert results into results/database/",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable verbose debug logging",
    )

    args = parser.parse_args()
    setup_logger(args.verbose)

    input_dir = Path(args.input_dir) if args.input_dir else None
    cif_files = collect_cif_files(input_dir=input_dir, specific_cifs=args.cifs)

    if not cif_files:
        print(f"Error: No .cif files found to process in '{args.input_dir}'.", file=sys.stderr)
        print("Please download CIFs first with: .venv-downloader\\Scripts\\python scripts/01_download_benchmark_cifs.py", file=sys.stderr)
        sys.exit(1)

    print(f"\n=======================================================")
    print(f" FILTER 1: BULK STABILITY PIPELINE")
    print(f"=======================================================")
    print(f"Total CIFs Available:  {len(cif_files)}")
    print(f"Output Directory:      {Path(args.outdir).resolve()}")
    print(f"Reference Cache:       {Path(args.refs).resolve()}")
    print(f"Stability Cutoff:      E_hull <= {args.threshold} eV/atom")

    # Handle sampling or limit
    selected_cifs = cif_files
    if args.sample is not None and args.sample < len(cif_files):
        random.seed(args.seed)
        selected_cifs = sorted(random.sample(cif_files, args.sample))
        print(f"Selected Sample:       {len(selected_cifs)} random CIFs (seed={args.seed})")
    elif args.limit is not None and args.limit < len(cif_files):
        selected_cifs = cif_files[: args.limit]
        print(f"Limited To:            First {len(selected_cifs)} CIFs")

    print(f"=======================================================\n")

    out_path = Path(args.outdir)
    out_path.mkdir(parents=True, exist_ok=True)

    results: list[dict] = []
    t_start = time.time()

    for idx, cif_path in enumerate(selected_cifs, start=1):
        print(f"\n-------------------------------------------------------")
        print(f"[{idx}/{len(selected_cifs)}] Processing: {cif_path.name}")
        print(f"-------------------------------------------------------")

        try:
            res = run_bulk_filter_single(
                cif_path=cif_path,
                out_dir=out_path,
                refs_cache_path=args.refs,
                model_size=args.model_size,
                fmax=args.fmax,
                max_steps=args.steps,
                device=args.device,
                threshold=args.threshold,
                force_rerun=args.force,
                recompute_hull=args.recompute_hull,
            )
            results.append(res)
        except Exception as err:
            logger.error(f"Error processing {cif_path.name}: {err}", exc_info=args.verbose)
            results.append({
                "material_id": cif_path.stem,
                "error": str(err),
                "bulk_pass": False,
            })

    total_time = time.time() - t_start

    # Summary Statistics
    passed_count = sum(1 for r in results if r.get("bulk_pass") is True)
    failed_count = sum(1 for r in results if r.get("bulk_pass") is False)

    print(f"\n=======================================================")
    print(f" BULK STABILITY SUMMARY ({len(results)} materials in {total_time:.1f}s)")
    print(f"=======================================================")
    print(f"{'Material ID':<14}{'Formula':<14}{'E_tot (eV)':<14}{'E_hull (eV/at)':<16}{'Status':<10}")
    print(f"{'-'*68}")

    for r in results:
        mat_id = r.get("material_id", "unknown")
        formula = r.get("formula", "N/A")
        e_tot = f"{r.get('energy_total_ev', 0.0):.3f}" if "energy_total_ev" in r else "ERR"
        e_hull = f"{r.get('e_hull_ev_per_atom', 0.0):.4f}" if "e_hull_ev_per_atom" in r else "N/A"
        status = "PASSED" if r.get("bulk_pass") is True else "FAILED"
        print(f"{mat_id:<14}{formula:<14}{e_tot:<14}{e_hull:<16}{status:<10}")

    print(f"{'-'*68}")
    print(f"Passed: {passed_count}/{len(results)} ({(passed_count/len(results)*100):.1f}%)")
    print(f"Failed: {failed_count}/{len(results)}")
    print(f"=======================================================\n")

    # Save summary tables to run_dir AND latest-run summary in results/01_bulk_stability/
    summary_parent = out_path.parent
    csv_summary_path = summary_parent / "bulk_filter_summary.csv"
    json_summary_path = summary_parent / "bulk_filter_summary.json"

    if args.run_dir:
        run_dir = Path(args.run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        run_id = run_dir.name
    else:
        run_id, run_dir = create_run_dir(args.results_dir, run_name=args.run_name)

    run_csv_path = run_dir / "01_bulk_stability.csv"
    run_json_path = run_dir / "01_bulk_stability.json"

    fieldnames = [
        "material_id",
        "formula",
        "n_atoms",
        "converged",
        "wall_time_s",
        "energy_total_ev",
        "energy_per_atom_ev",
        "e_hull_ev_per_atom",
        "e_form_per_atom_ev",
        "bulk_pass",
        "error",
    ]

    for jpath in (json_summary_path, run_json_path):
        with open(jpath, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    for cpath in (csv_summary_path, run_csv_path):
        with open(cpath, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(results)

    update_run_manifest(
        run_dir,
        "bulk_stability",
        {
            "input_dir": str(args.input_dir) if args.input_dir else None,
            "cifs": args.cifs,
            "model_size": args.model_size,
            "threshold_ev_per_atom": args.threshold,
            "total": len(results),
            "passed": passed_count,
            "failed": failed_count,
            "wall_time_s": round(total_time, 2),
        },
    )

    if not args.no_db_update:
        db_csv, _ = upsert_database(
            results,
            stage="bulk",
            run_id=run_id,
            results_dir=args.results_dir,
            relaxed_cifs_dir=out_path,
        )
        print(f"Database updated: {db_csv}")

    print(f"Run snapshot saved to: {run_dir}")
    print(f"Summary reports saved to:")
    print(f"  CSV:  {csv_summary_path.resolve()}")
    print(f"  JSON: {json_summary_path.resolve()}\n")


if __name__ == "__main__":
    main()
