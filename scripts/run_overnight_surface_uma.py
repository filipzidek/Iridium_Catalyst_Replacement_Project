#!/usr/bin/env python3
"""Overnight End-to-End UMA Screening Queue Runner.

Prepares any unevaluated generated crystals (Filter 1: Bulk + Filter 2: Acid) and
all remaining bulk-passing Materials Project crystals (Filter 2: Acid), builds an
interleaved queue of dual-pass (bulk_pass=True & acid_pass=True) materials across
both real MP oxides and generated `matgen` crystals, and runs Filter 3 using UMA
(`uma-s-1p2p1`, `oc22` task) with per-crystal incremental DB checkpointing.

Safe to terminate at any time with Ctrl+C: every completed crystal is already saved
to `results/database/materials_db.csv`, `results/03_surface_activity/`, and
`results/runs/<run_id>/`.

Usage:
    # Full overnight run (prepares missing Filter 1/2 entries, then runs UMA queue):
    .venv\\Scripts\\python scripts/run_overnight_surface_uma.py

    # Dry run (inspect what would be prepped and queued without modifying files):
    .venv\\Scripts\\python scripts/run_overnight_surface_uma.py --dry-run

    # Skip Filter 1/2 catch-up and run UMA immediately on current dual-pass queue:
    .venv\\Scripts\\python scripts/run_overnight_surface_uma.py --skip-prep
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import logging
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Optional

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.utils.run_manager import (
    build_run_summary,
    create_run_dir,
    load_database,
    update_run_manifest,
)

logger = logging.getLogger("overnight_uma")

PRIORITY_MP_BENCHMARKS = [
    "mp-2723",     # IrO2 (active benchmark)
    "mp-825",      # RuO2 (active benchmark)
    "mp-1271793",  # Co3O4
    "mp-18748",    # Co3O4
    "mp-644514",   # MnO2
    "mp-19326",    # MnO2
    "mp-2657",     # TiO2 (rutile, inactive benchmark)
    "mp-390",      # TiO2 (anatase, inactive benchmark)
    "mp-856",      # SnO2 (inactive benchmark)
]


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


def _find_missing_generated_cifs(
    generated_dir: Path,
    db_records: dict[str, dict[str, Any]],
) -> list[Path]:
    if not generated_dir.is_dir():
        return []
    return [
        p.resolve()
        for p in sorted(generated_dir.glob("*.cif"))
        if p.stem not in db_records
    ]


def _count_missing_acid_for_bulk_pass(db_records: dict[str, dict[str, Any]]) -> int:
    return sum(
        1
        for r in db_records.values()
        if r.get("bulk_pass") is True and r.get("acid_pass") is None
    )


def _round_robin_by_chemsys(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Order MP records so diverse chemical spaces are sampled evenly instead of polymorph runs."""
    priority_rank = {mid: i for i, mid in enumerate(PRIORITY_MP_BENCHMARKS)}
    priority_items = sorted(
        [r for r in records if r["material_id"] in priority_rank],
        key=lambda r: priority_rank[r["material_id"]],
    )
    remaining = [r for r in records if r["material_id"] not in priority_rank]

    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in remaining:
        chemsys = r.get("chemsys") or r.get("formula") or "unknown"
        buckets[chemsys].append(r)

    for chemsys in buckets:
        buckets[chemsys].sort(
            key=lambda r: float(r["bulk_e_hull_ev_per_atom"])
            if r.get("bulk_e_hull_ev_per_atom") is not None
            else 999.0
        )

    ordered_keys = sorted(
        buckets.keys(),
        key=lambda k: float(buckets[k][0]["bulk_e_hull_ev_per_atom"])
        if buckets[k][0].get("bulk_e_hull_ev_per_atom") is not None
        else 999.0,
    )

    rr: list[dict[str, Any]] = []
    idx = 0
    while True:
        added = False
        for k in ordered_keys:
            if idx < len(buckets[k]):
                rr.append(buckets[k][idx])
                added = True
        if not added:
            break
        idx += 1

    return priority_items + rr


def build_interleaved_queue(
    db_records: dict[str, dict[str, Any]],
    relaxed_cifs_dir: Path,
    mp_per_matgen: int = 2,
    include_evaluated: bool = False,
    include_bulk_only_fallback: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Build interleaved queue of dual-pass MP and generated matgen candidates."""
    mp_dual: list[dict[str, Any]] = []
    matgen_dual: list[dict[str, Any]] = []
    matgen_bulk_only: list[dict[str, Any]] = []

    for r in db_records.values():
        mid = r.get("material_id", "")
        if not mid:
            continue
        if r.get("bulk_pass") is not True:
            continue
        if r.get("bulk_converged") is False:
            continue
        if not include_evaluated and r.get("surface_pass") is not None:
            continue

        cif_path = Path(r.get("relaxed_cif_path") or (relaxed_cifs_dir / f"{mid}_relaxed.cif"))
        if not cif_path.is_file():
            cif_path = relaxed_cifs_dir / f"{mid}_relaxed.cif"
        if not cif_path.is_file():
            continue

        item = {**r, "_resolved_cif": str(cif_path.resolve())}
        is_gen = mid.startswith("matgen-")

        if r.get("acid_pass") is True:
            if is_gen:
                matgen_dual.append(item)
            else:
                mp_dual.append(item)
        elif include_bulk_only_fallback and r.get("acid_pass") is None and is_gen:
            matgen_bulk_only.append(item)

    matgen_dual.sort(
        key=lambda r: float(r["bulk_e_hull_ev_per_atom"])
        if r.get("bulk_e_hull_ev_per_atom") is not None
        else 999.0
    )
    matgen_bulk_only.sort(
        key=lambda r: float(r["bulk_e_hull_ev_per_atom"])
        if r.get("bulk_e_hull_ev_per_atom") is not None
        else 999.0
    )
    mp_ordered = _round_robin_by_chemsys(mp_dual)

    queue: list[dict[str, Any]] = []
    i_mp = 0
    i_mg = 0
    ratio = max(1, mp_per_matgen)

    while i_mp < len(mp_ordered) or i_mg < len(matgen_dual):
        for _ in range(ratio):
            if i_mp < len(mp_ordered):
                queue.append(mp_ordered[i_mp])
                i_mp += 1
        if i_mg < len(matgen_dual):
            queue.append(matgen_dual[i_mg])
            i_mg += 1

    if include_bulk_only_fallback and matgen_bulk_only:
        queue.extend(matgen_bulk_only)

    stats = {
        "mp_dual_pass": len(mp_ordered),
        "matgen_dual_pass": len(matgen_dual),
        "matgen_bulk_only_fallback": len(matgen_bulk_only) if include_bulk_only_fallback else 0,
        "total_queued": len(queue),
    }
    return queue, stats


def write_queue_csv(queue: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "material_id",
        "formula",
        "chemsys",
        "bulk_pass",
        "acid_pass",
        "bulk_e_hull_ev_per_atom",
        "acid_delta_g_pbx_max_ev_per_atom",
        "bulk_converged",
        "surface_pass",
        "relaxed_cif_path",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in queue:
            writer.writerow({
                "material_id": r.get("material_id", ""),
                "formula": r.get("formula", ""),
                "chemsys": r.get("chemsys", ""),
                "bulk_pass": r.get("bulk_pass", ""),
                "acid_pass": r.get("acid_pass", ""),
                "bulk_e_hull_ev_per_atom": r.get("bulk_e_hull_ev_per_atom", ""),
                "acid_delta_g_pbx_max_ev_per_atom": r.get("acid_delta_g_pbx_max_ev_per_atom", ""),
                "bulk_converged": r.get("bulk_converged", ""),
                "surface_pass": "" if r.get("surface_pass") is None else r.get("surface_pass"),
                "relaxed_cif_path": r.get("_resolved_cif", ""),
            })


def run_subprocess(cmd: list[str], label: str, env: Optional[dict[str, str]] = None) -> int:
    logger.info(f"--- Launching {label} ---")
    logger.debug(f"Command: {' '.join(cmd)}")
    proc = subprocess.Popen(cmd, env=env)
    try:
        return proc.wait()
    except KeyboardInterrupt:
        logger.warning(f"Ctrl+C received during {label}; waiting for child process to flush and exit...")
        try:
            return proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.terminate()
            return proc.wait()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run overnight end-to-end prep + interleaved UMA surface screening queue."
    )
    parser.add_argument("--run-name", type=str, default="overnight_uma", help="Label under results/runs/.")
    parser.add_argument("--results-dir", type=str, default="results", help="Root results directory.")
    parser.add_argument("--generated-dir", type=str, default="data/raw_cifs/generated", help="Raw generated CIFs folder.")
    parser.add_argument("--skip-prep", action="store_true", help="Skip Filter 1 & Filter 2 catch-up steps.")
    parser.add_argument("--prep-only", action="store_true", help="Run Filter 1/2 catch-up and build queue, then exit.")
    parser.add_argument("--dry-run", action="store_true", help="Print plan and queue preview without modifying files.")

    # Queue controls
    parser.add_argument("--mp-per-matgen", type=int, default=2, help="Interleave ratio: N MP crystals per 1 matgen crystal.")
    parser.add_argument("--include-evaluated", action="store_true", help="Include materials that already have surface_pass.")
    parser.add_argument("--include-bulk-only-fallback", action="store_true", help="Append bulk-only matgen fallback if needed.")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on number of queued materials.")

    # UMA / Surface parameters (tuned defaults)
    parser.add_argument("--fairchem-model", type=str, default="uma-s-1p2p1", help="UMA checkpoint name.")
    parser.add_argument("--fairchem-task", type=str, default="oc22", help="FAIRChem task (default: oc22).")
    parser.add_argument("--max-slabs", type=int, default=4, help="Max ranked slabs per crystal (default: 4).")
    parser.add_argument("--max-sites", type=int, default=4, help="Max ranked sites per slab (default: 4).")
    parser.add_argument("--max-steps", type=int, default=350, help="Max FIRE steps per relaxation (default: 350).")
    parser.add_argument("--threshold", type=float, default=0.50, help="OER overpotential pass threshold in V.")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging.")
    args = parser.parse_args()

    setup_logger(verbose=args.verbose)
    results_dir = Path(args.results_dir)
    relaxed_cifs_dir = results_dir / "01_bulk_stability" / "relaxed_cifs"
    generated_dir = Path(args.generated_dir)

    py_bulk = project_root / ".venv" / "Scripts" / "python.exe"
    py_acid = project_root / ".venv-downloader" / "Scripts" / "python.exe"
    py_uma = project_root / ".venv-uma" / "Scripts" / "python.exe"

    for label, exe in (("bulk (.venv)", py_bulk), ("acid (.venv-downloader)", py_acid), ("uma (.venv-uma)", py_uma)):
        if not exe.is_file():
            logger.error(f"Missing Python environment for {label}: {exe}")
            sys.exit(1)

    db_before = load_database(results_dir)
    missing_gen = _find_missing_generated_cifs(generated_dir, db_before)
    missing_acid = _count_missing_acid_for_bulk_pass(db_before)

    logger.info("==================================================================")
    logger.info("Overnight UMA Catalyst Screening Queue")
    logger.info(f"Database records currently loaded: {len(db_before)}")
    logger.info(f"Unprocessed generated CIFs (Stage 1): {len(missing_gen)}")
    logger.info(f"Bulk-pass materials missing Acid (Stage 2): {missing_acid}")
    logger.info("==================================================================")

    if args.dry_run:
        queue, stats = build_interleaved_queue(
            db_before,
            relaxed_cifs_dir,
            mp_per_matgen=args.mp_per_matgen,
            include_evaluated=args.include_evaluated,
            include_bulk_only_fallback=args.include_bulk_only_fallback,
        )
        if args.limit and len(queue) > args.limit:
            queue = queue[: args.limit]
        logger.info(f"[DRY-RUN] Current dual-pass queue without prep: {stats}")
        for i, item in enumerate(queue[:15], 1):
            logger.info(
                f"  {i:02d}. {item['material_id']:<14} {item.get('formula',''):<12} "
                f"E_hull={item.get('bulk_e_hull_ev_per_atom')} dG_pbx={item.get('acid_delta_g_pbx_max_ev_per_atom')}"
            )
        logger.info("[DRY-RUN] Note: running without --skip-prep will evaluate missing Filter 1 & Filter 2 records first, expanding this queue significantly.")
        return

    run_id, run_dir = create_run_dir(results_dir, run_name=args.run_name)
    logger.info(f"Run ID:  {run_id}")
    logger.info(f"Run Dir: {run_dir}")

    # Step 1: Filter 1 catch-up on new generated CIFs
    if not args.skip_prep and missing_gen:
        cmd1 = [
            str(py_bulk),
            "scripts/02_run_bulk_filter.py",
            "--cifs",
            *[str(p) for p in missing_gen],
            "--run-dir",
            str(run_dir),
            "--results-dir",
            str(results_dir),
        ]
        rc1 = run_subprocess(cmd1, f"Stage 1 Catch-up ({len(missing_gen)} generated CIFs)")
        if rc1 != 0:
            logger.error("Stage 1 catch-up failed; aborting.")
            sys.exit(rc1)

    # Step 2: Filter 2 catch-up on all bulk-passing materials missing acid_pass
    db_after_bulk = load_database(results_dir)
    missing_acid_now = _count_missing_acid_for_bulk_pass(db_after_bulk)
    if not args.skip_prep and missing_acid_now > 0:
        cmd2 = [
            str(py_acid),
            "scripts/03_run_acid_filter.py",
            "--from-db",
            "--only-bulk-pass",
            "--only-missing",
            "--run-dir",
            str(run_dir),
            "--results-dir",
            str(results_dir),
        ]
        rc2 = run_subprocess(cmd2, f"Stage 2 Catch-up ({missing_acid_now} bulk-passing materials)")
        if rc2 != 0:
            logger.error("Stage 2 catch-up failed; aborting.")
            sys.exit(rc2)

    # Step 3: Build interleaved dual-pass queue
    db_ready = load_database(results_dir)
    queue, stats = build_interleaved_queue(
        db_ready,
        relaxed_cifs_dir,
        mp_per_matgen=args.mp_per_matgen,
        include_evaluated=args.include_evaluated,
        include_bulk_only_fallback=args.include_bulk_only_fallback,
    )
    if args.limit and len(queue) > args.limit:
        queue = queue[: args.limit]

    queue_csv = run_dir / "overnight_surface_queue.csv"
    write_queue_csv(queue, queue_csv)

    update_run_manifest(
        run_dir,
        "overnight_queue",
        {
            **stats,
            "mp_per_matgen": args.mp_per_matgen,
            "queue_csv": str(queue_csv),
            "uma_model": args.fairchem_model,
            "uma_task": args.fairchem_task,
            "max_slabs": args.max_slabs,
            "max_sites": args.max_sites,
            "max_steps": args.max_steps,
        },
    )

    logger.info("==================================================================")
    logger.info(
        f"Queue ready: {len(queue)} total "
        f"(MP dual-pass={stats['mp_dual_pass']}, matgen dual-pass={stats['matgen_dual_pass']}, "
        f"matgen bulk-only={stats['matgen_bulk_only_fallback']})"
    )
    logger.info(f"Queue file: {queue_csv}")
    for i, item in enumerate(queue[:12], 1):
        logger.info(f"  {i:02d}. {item['material_id']:<14} {item.get('formula',''):<12}")
    if len(queue) > 12:
        logger.info(f"  ... ({len(queue) - 12} more queued)")
    logger.info("==================================================================")

    if not queue:
        logger.warning("Queue is empty; nothing to evaluate in Stage 3.")
        return
    if args.prep_only:
        logger.info("--prep-only active; stopping before Stage 3 UMA execution.")
        return

    uma_env = os.environ.copy()
    uma_cache = Path.home() / ".cache" / "fairchem" / "models--facebook--UMA"
    if uma_cache.is_dir():
        uma_env.setdefault("HF_HUB_OFFLINE", "1")

    cmd3 = [
        str(py_uma),
        "scripts/04_run_surface_filter.py",
        "--backend", "fairchem",
        "--fairchem-model", args.fairchem_model,
        "--fairchem-task", args.fairchem_task,
        "--input-csv", str(queue_csv),
        "--max-slabs", str(args.max_slabs),
        "--max-sites", str(args.max_sites),
        "--max-steps", str(args.max_steps),
        "--threshold", str(args.threshold),
        "--run-dir", str(run_dir),
        "--results-dir", str(results_dir),
    ]

    t0 = time.time()
    rc3 = run_subprocess(cmd3, f"Stage 3 Overnight UMA Queue ({len(queue)} crystals)", env=uma_env)
    elapsed_h = (time.time() - t0) / 3600.0

    summary_csv, summary_json, _ = build_run_summary(run_dir, relaxed_cifs_dir=relaxed_cifs_dir)
    logger.info("==================================================================")
    logger.info(f"Overnight UMA run exited (rc={rc3}) after {elapsed_h:.2f} hours.")
    logger.info(f"Run Summary CSV:  {summary_csv}")
    logger.info(f"Run Summary JSON: {summary_json}")
    logger.info(f"Master DB CSV:    {results_dir / 'database' / 'materials_db.csv'}")
    logger.info("==================================================================")


if __name__ == "__main__":
    main()
