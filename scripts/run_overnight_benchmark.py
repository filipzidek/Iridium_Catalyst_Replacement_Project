#!/usr/bin/env python3
"""Integrated Overnight Discovery & Pre-Relaxation Deduplication Benchmark Runner.

Executes Stage 0 (MatterGen Crystal Generation with shadow uniqueness auditing)
followed by Stage 1 (MACE-MP geometric relaxation and bulk stability evaluation).
Cross-evaluates pre-relaxation duplicate predictions against post-relaxation ground truth,
measuring classification fidelity (TP, FP, TN, FN) and compute wall-time savings.

Usage Examples:
    # 1. Standard overnight benchmark (e.g. 80-90 samples distributed across curated spaces):
    python scripts/run_overnight_benchmark.py --total-samples 84

    # 2. Dry run / smoke test with 4 samples:
    python scripts/run_overnight_benchmark.py --total-samples 4 --test-mock

    # 3. Custom sample count and chemical space:
    python scripts/run_overnight_benchmark.py --chemsys Ti-Mn-O --num-samples 10
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure

logger = logging.getLogger("overnight_benchmark")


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


def get_environment_pythons() -> Tuple[Path, Path]:
    """Locate Python interpreters for generative (MatterGen) and bulk (MACE) tasks."""
    venv_gen = project_root / ".venv-generative" / "Scripts" / "python.exe"
    venv_bulk = project_root / ".venv" / "Scripts" / "python.exe"

    if not venv_gen.is_file():
        # Fallback to current sys.executable
        venv_gen = Path(sys.executable)
    if not venv_bulk.is_file():
        venv_bulk = Path(sys.executable)

    return venv_gen, venv_bulk


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run overnight crystal generation and deduplication efficiency benchmark."
    )
    parser.add_argument(
        "--total-samples",
        type=int,
        default=84,
        help="Total number of crystal candidates to generate across all chemical spaces (default: 84).",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=None,
        help="Number of samples per chemical space (alternative to --total-samples).",
    )
    parser.add_argument(
        "--chemsys",
        type=str,
        default=None,
        help="Target single chemical space (e.g. 'Ti-Mn-O'). If omitted, runs all curated spaces.",
    )
    parser.add_argument(
        "--random-spaces",
        action="store_true",
        default=True,
        help="Distribute requested samples randomly across curated chemical spaces (default: True).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/raw_cifs/generated",
        help="Directory to save generated raw CIFs.",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="results/uniqueness_benchmark",
        help="Directory to store benchmark telemetry and reports.",
    )
    parser.add_argument(
        "--test-mock",
        action="store_true",
        help="Run in fast mock mode for validation without full diffusion weights.",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable verbose debug logging.",
    )

    args = parser.parse_args()
    setup_logger(args.verbose)

    out_dir = project_root / args.output_dir
    res_dir = project_root / args.results_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    py_gen, py_bulk = get_environment_pythons()

    logger.info("==================================================================")
    logger.info("  STARTING INTEGRATED OVERNIGHT GENERATION & EFFICIENCY BENCHMARK")
    logger.info("==================================================================")
    logger.info(f"Target Samples:        {args.total_samples}")
    logger.info(f"Chemical System(s):    {args.chemsys or 'Curated OER Chemical Spaces'}")
    logger.info(f"Generative Python:     {py_gen}")
    logger.info(f"Relaxation Python:     {py_bulk}")
    logger.info(f"Output Directory:      {out_dir}")
    logger.info(f"Results Directory:     {res_dir}")
    logger.info("==================================================================")

    # Record existing CIFs before this run to distinguish newly generated ones
    existing_cifs_before = set(out_dir.glob("*.cif"))

    # -------------------------------------------------------------
    # STAGE 0: Crystal Structure Generation (Audit Mode)
    # -------------------------------------------------------------
    logger.info("\n>>> STAGE 0: De Novo Crystal Generation (Shadow Audit Mode)...")
    t_stage0_start = time.time()

    cmd_gen = [
        str(py_gen),
        str(project_root / "scripts" / "03_generate_crystals.py"),
        f"--output-dir={out_dir}",
    ]
    if args.test_mock:
        cmd_gen.append("--test-mock")
    if args.chemsys:
        cmd_gen.extend(["--chemsys", args.chemsys])
    if args.num_samples:
        cmd_gen.extend(["--num-samples", str(args.num_samples)])
    else:
        cmd_gen.extend(["--total-samples", str(args.total_samples)])
        if args.random_spaces:
            cmd_gen.append("--random-spaces")

    logger.info(f"Executing: {' '.join(cmd_gen)}")
    proc_gen = subprocess.run(cmd_gen)
    if proc_gen.returncode != 0:
        logger.error("Generation stage encountered an error. Aborting.")
        sys.exit(proc_gen.returncode)

    t_stage0_elapsed = time.time() - t_stage0_start
    logger.info(f"Stage 0 Generation completed in {t_stage0_elapsed:.2f} s.")

    # Identify newly generated CIF files
    new_cifs = sorted(list(set(out_dir.glob("*.cif")) - existing_cifs_before))
    logger.info(f"Identified {len(new_cifs)} newly generated crystal structure(s).")
    if not new_cifs:
        logger.warning("No new crystal CIFs were produced. Exiting.")
        sys.exit(0)

    # -------------------------------------------------------------
    # STAGE 1: MACE-MP Geometric Relaxation & Hull Evaluation
    # -------------------------------------------------------------
    logger.info("\n>>> STAGE 1: Bulk Stability Filter (MACE-MP Relaxation + Hull)...")
    t_stage1_start = time.time()

    # Pass specific newly generated CIFs
    cif_str_args = [str(p) for p in new_cifs]
    cmd_bulk = [
        str(py_bulk),
        str(project_root / "scripts" / "02_run_bulk_filter.py"),
        "--cifs",
    ] + cif_str_args

    logger.info(f"Executing MACE relaxation on {len(new_cifs)} candidate(s)...")
    proc_bulk = subprocess.run(cmd_bulk)
    if proc_bulk.returncode != 0:
        logger.warning(f"Bulk filter script returned code {proc_bulk.returncode}.")

    t_stage1_elapsed = time.time() - t_stage1_start
    logger.info(f"Stage 1 Relaxation completed in {t_stage1_elapsed:.2f} s.")

    # -------------------------------------------------------------
    # STAGE 2: Post-Relaxation Ground Truth & Confusion Matrix
    # -------------------------------------------------------------
    logger.info("\n>>> STAGE 2: Ground Truth Evaluation & Compute Trade-Off Analysis...")
    t_eval_start = time.time()

    relaxed_dir = project_root / "results" / "01_bulk_stability" / "relaxed_cifs"
    matcher = StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5.0, primitive_cell=True)

    # 1. Index baseline reference relaxed structures (benchmarks + older relaxed crystals)
    reference_relaxed_pool: dict[str, list[tuple[str, Structure]]] = {}

    def add_to_ref_pool(struct: Structure, identifier: str) -> None:
        form = struct.composition.reduced_formula
        if form not in reference_relaxed_pool:
            reference_relaxed_pool[form] = []
        reference_relaxed_pool[form].append((identifier, struct))

    # Index benchmarks
    bench_dir = project_root / "data" / "raw_cifs" / "benchmarks"
    if bench_dir.is_dir():
        for bf in bench_dir.glob("*.cif"):
            try:
                s = Structure.from_file(str(bf))
                add_to_ref_pool(s, bf.name)
            except Exception:
                pass

    # Index relaxed structures generated PRIOR to this run
    if relaxed_dir.is_dir():
        for rf in relaxed_dir.glob("*_relaxed.cif"):
            mat_id = rf.name.replace("_relaxed.cif", "")
            # Only index if not one of our new ones
            if not any(c.stem == mat_id for c in new_cifs):
                try:
                    s = Structure.from_file(str(rf))
                    add_to_ref_pool(s, rf.name)
                except Exception:
                    pass

    # 2. Cross-evaluate each new crystal
    detailed_rows: list[dict[str, Any]] = []
    session_relaxed_pool: dict[str, list[tuple[str, Structure]]] = {}

    tp = 0  # Flagged duplicate & actually duplicate
    fp = 0  # Flagged duplicate & actually UNIQUE! (Lost discovery if rejected early)
    tn = 0  # Flagged unique & actually unique
    fn = 0  # Flagged unique & actually duplicate

    total_gen_time = 0.0
    total_relax_time = 0.0
    total_check_time = 0.0
    wasted_gen_time_on_duplicates = 0.0
    wasted_relax_time_on_duplicates = 0.0

    for cif_path in new_cifs:
        mat_id = cif_path.stem

        # Load generation sidecar metadata
        gen_meta_file = out_dir / f"{mat_id}_gen_meta.json"
        gen_meta = {}
        if gen_meta_file.is_file():
            try:
                with open(gen_meta_file, "r", encoding="utf-8") as f:
                    gen_meta = json.load(f)
            except Exception:
                pass

        # Load relaxation metadata
        rel_meta_file = relaxed_dir / f"{mat_id}_relaxed_meta.json"
        rel_meta = {}
        if rel_meta_file.is_file():
            try:
                with open(rel_meta_file, "r", encoding="utf-8") as f:
                    rel_meta = json.load(f)
            except Exception:
                pass

        # Timing metrics
        t_gen = float(gen_meta.get("generation_time_s", 0.0))
        t_check = float(gen_meta.get("pre_check_time_s", 0.0))
        t_relax = float(rel_meta.get("wall_time_s", 0.0))

        total_gen_time += t_gen
        total_check_time += t_check
        total_relax_time += t_relax

        is_pred_dup = bool(gen_meta.get("is_predicted_duplicate", False))
        pred_dup_of = gen_meta.get("predicted_duplicate_of")

        # Determine ground-truth post-relaxation duplication
        is_actual_dup = False
        actual_dup_of = None

        rel_cif_path = relaxed_dir / f"{mat_id}_relaxed.cif"
        if rel_cif_path.is_file():
            try:
                rel_struct = Structure.from_file(str(rel_cif_path))
                r_form = rel_struct.composition.reduced_formula

                # Check against baseline reference pool
                for ref_id, ref_s in reference_relaxed_pool.get(r_form, []):
                    if matcher.fit(rel_struct, ref_s):
                        is_actual_dup = True
                        actual_dup_of = ref_id
                        break

                # If not in baseline, check against earlier relaxed crystals in this session
                if not is_actual_dup:
                    for prev_id, prev_s in session_relaxed_pool.get(r_form, []):
                        if matcher.fit(rel_struct, prev_s):
                            is_actual_dup = True
                            actual_dup_of = prev_id
                            break

                # Register in session pool
                if r_form not in session_relaxed_pool:
                    session_relaxed_pool[r_form] = []
                session_relaxed_pool[r_form].append((mat_id, rel_struct))

            except Exception as err:
                logger.warning(f"Could not parse relaxed structure for {mat_id}: {err}")

        # Compute confusion matrix category
        if is_pred_dup and is_actual_dup:
            classification = "TP"  # True Positive (Correctly flagged duplicate)
            tp += 1
            wasted_gen_time_on_duplicates += t_gen
            wasted_relax_time_on_duplicates += t_relax
        elif is_pred_dup and not is_actual_dup:
            classification = "FP"  # False Positive (FLAGGED WRONG: Truly UNIQUE novel crystal!)
            fp += 1
        elif not is_pred_dup and not is_actual_dup:
            classification = "TN"  # True Negative (Correctly recognized as unique)
            tn += 1
        else:
            classification = "FN"  # False Negative (Escaped pre-filter, collapsed to dup)
            fn += 1
            wasted_gen_time_on_duplicates += t_gen
            wasted_relax_time_on_duplicates += t_relax

        row = {
            "material_id": mat_id,
            "formula": rel_meta.get("formula") or gen_meta.get("reduced_formula", "N/A"),
            "chemsys": gen_meta.get("chemsys", "N/A"),
            "classification": classification,
            "is_predicted_duplicate": is_pred_dup,
            "predicted_duplicate_of": pred_dup_of or "",
            "is_actual_duplicate": is_actual_dup,
            "actual_duplicate_of": actual_dup_of or "",
            "t_generation_s": round(t_gen, 3),
            "t_pre_check_s": round(t_check, 6),
            "t_relaxation_s": round(t_relax, 3),
            "t_total_s": round(t_gen + t_relax, 3),
            "e_hull_ev_per_atom": rel_meta.get("e_hull_ev_per_atom", ""),
            "bulk_pass": rel_meta.get("bulk_pass", ""),
        }
        detailed_rows.append(row)

    # 3. Aggregate performance and efficiency metrics
    total_evaluated = len(detailed_rows)
    total_actual_unique = tn + fp
    total_actual_duplicates = tp + fn

    precision = round(tp / (tp + fp), 4) if (tp + fp) > 0 else 0.0
    recall = round(tp / (tp + fn), 4) if (tp + fn) > 0 else 0.0
    fdr = round(fp / (tp + fp), 4) if (tp + fp) > 0 else 0.0  # False discovery / false reject rate

    avg_gen_time = round(total_gen_time / max(1, total_evaluated), 2)
    avg_relax_time = round(total_relax_time / max(1, total_evaluated), 2)
    avg_check_time_ms = round((total_check_time / max(1, total_evaluated)) * 1000, 3)

    # Compute savings if early rejection was enabled
    # Saved compute = TP * avg_relax_time (relaxation time saved on verified duplicates)
    potential_relaxation_seconds_saved = round(tp * avg_relax_time, 2)
    lost_novel_crystals = fp

    # Discovery rate comparison (unique crystals per GPU hour)
    total_gpu_hours = round((total_gen_time + total_relax_time) / 3600.0, 4)
    rate_without_filter = round(total_actual_unique / max(0.001, total_gpu_hours), 2)

    # Projected GPU hours if early rejection was active
    projected_gpu_hours_with_filter = round(
        (total_gen_time + total_relax_time - potential_relaxation_seconds_saved) / 3600.0, 4
    )
    yield_with_filter = total_actual_unique - lost_novel_crystals
    rate_with_filter = round(yield_with_filter / max(0.001, projected_gpu_hours_with_filter), 2)

    summary_metrics = {
        "benchmark_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_crystals_generated": total_evaluated,
        "confusion_matrix": {
            "true_positives_correct_duplicate_flags": tp,
            "false_positives_flagged_wrong_lost_discoveries": fp,
            "true_negatives_correct_unique_passes": tn,
            "false_negatives_escaped_duplicates": fn,
            "precision": precision,
            "recall": recall,
            "false_reject_rate": fdr,
        },
        "ground_truth_totals": {
            "total_actual_unique_crystals": total_actual_unique,
            "total_actual_duplicate_crystals": total_actual_duplicates,
        },
        "wall_time_seconds": {
            "total_generation_time_s": round(total_gen_time, 2),
            "total_relaxation_time_s": round(total_relax_time, 2),
            "total_combined_time_s": round(total_gen_time + total_relax_time, 2),
            "total_pre_check_time_s": round(total_check_time, 4),
            "avg_generation_time_per_crystal_s": avg_gen_time,
            "avg_relaxation_time_per_crystal_s": avg_relax_time,
            "avg_pre_check_time_per_crystal_ms": avg_check_time_ms,
            "wasted_generation_time_on_duplicates_s": round(wasted_gen_time_on_duplicates, 2),
            "wasted_relaxation_time_on_duplicates_s": round(wasted_relax_time_on_duplicates, 2),
        },
        "early_rejection_tradeoff": {
            "potential_relaxation_time_saved_s": potential_relaxation_seconds_saved,
            "lost_unique_discoveries_count": lost_novel_crystals,
            "discovery_rate_without_early_rejection_per_gpu_hour": rate_without_filter,
            "discovery_rate_with_early_rejection_per_gpu_hour": rate_with_filter,
        },
    }

    # 4. Save results to disk
    csv_out = res_dir / "detailed_metrics.csv"
    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=detailed_rows[0].keys() if detailed_rows else [])
        writer.writeheader()
        writer.writerows(detailed_rows)

    json_out = res_dir / "summary_report.json"
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(summary_metrics, f, indent=2)

    overhead_pct = (avg_check_time_ms / 1000 / avg_gen_time * 100) if avg_gen_time > 0 else 0.0

    # 5. Format and display markdown report
    md_out = res_dir / "benchmark_summary.md"
    md_report = f"""# Overnight Generation & Pre-Relaxation Deduplication Benchmark Report

**Execution Timestamp:** {summary_metrics['benchmark_timestamp']}  
**Total Candidates Evaluated:** {total_evaluated}

---

## 1. Classification Fidelity (Confusion Matrix)

| Metric | Count / Score | Scientific Interpretation |
| :--- | :---: | :--- |
| **True Positives (TP)** | **{tp}** | Correctly flagged duplicates. *(Early rejection would save relaxation compute)* |
| **False Positives (FP)** | **{fp}** | **FLAGGED WRONG (Genuinely UNIQUE novel crystal!).** *(Lost discovery under early rejection!)* |
| **True Negatives (TN)** | **{tn}** | Correctly flagged unique novel structures. |
| **False Negatives (FN)** | **{fn}** | Uncaught duplicates that collapsed during relaxation. |
| **Precision** | **{precision * 100:.1f}%** | When pre-filter flags a duplicate, probability it is truly a duplicate. |
| **Recall** | **{recall * 100:.1f}%** | Fraction of actual duplicates detected before relaxation. |
| **False Reject Rate (FDR)** | **{fdr * 100:.1f}%** | Percentage of flagged candidates that were actually novel crystals. |

---

## 2. Compute Wall-Time Breakdown

* **Total Generation Wall Time:** {total_gen_time:.1f} s (~{total_gen_time / 60:.1f} min)
* **Total MACE Relaxation Time:** {total_relax_time:.1f} s (~{total_relax_time / 60:.1f} min)
* **Average Time per Structure:**
  * Generation: **{avg_gen_time} s**
  * In-Flight Pre-Check: **{avg_check_time_ms} ms** ({overhead_pct:.4f}% overhead)
  * Relaxation: **{avg_relax_time} s**
* **Time Spent on Verified Duplicates:**
  * Generation: {wasted_gen_time_on_duplicates:.1f} s
  * Relaxation: {wasted_relax_time_on_duplicates:.1f} s

---

## 3. Early Rejection Economics: Trade-Off Analysis

* **Relaxation Compute Saved by Early Rejection:** **{potential_relaxation_seconds_saved:.1f} s** (~{potential_relaxation_seconds_saved / 60:.1f} min)
* **Cost in Lost Unique Discoveries:** **{lost_novel_crystals} unique crystal(s)**
* **Discovery Yield Comparison:**
  * **Strategy A (No Early Rejection - Current Benchmark):** Yielded **{total_actual_unique} unique crystals** ({rate_without_filter} novel crystals / GPU hour).
  * **Strategy B (With Early Rejection Active):** Projected yield of **{yield_with_filter} unique crystals** ({rate_with_filter} novel crystals / GPU hour).

---
*Telemetry files saved to:*
* Detailed metrics: `results/uniqueness_benchmark/detailed_metrics.csv`
* Summary report: `results/uniqueness_benchmark/summary_report.json`
"""

    with open(md_out, "w", encoding="utf-8") as f:
        f.write(md_report)

    logger.info("\n" + md_report)
    logger.info("==================================================================")
    logger.info("  BENCHMARK EXECUTION COMPLETE")
    logger.info(f"  Summary saved to: {md_out}")
    logger.info("==================================================================")


if __name__ == "__main__":
    main()
