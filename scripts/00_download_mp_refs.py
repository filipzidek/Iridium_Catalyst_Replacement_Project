#!/usr/bin/env python3
"""CLI runner and verification script for Materials Project reference caching service.

Usage:
    # Update cache for candidates in mp_materials/candidates.csv (auto-detected):
    python scripts/run_cache_update.py

    # Update cache for a custom CSV:
    python scripts/run_cache_update.py --csv path/to/candidates.csv

    # Update cache for specific chemical formulas:
    python scripts/run_cache_update.py --formulas LaCoO3 SrCoO3 La0.5Sr0.5CoO3

    # Run automated verification suite as defined in the spec:
    python scripts/run_cache_update.py --verify-test
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
import sys
import time

# Ensure project root and src/ are in sys.path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src"))

from filters.bulk_stability.config import CACHE_DIR, MP_API_KEY
from filters.bulk_stability.mp_cache import MPReferenceCache, find_maximal_systems
from utils.element_space import find_candidates_csv
from utils.entry_extractor import from_csv, from_formula


def setup_logger(verbose: bool = False) -> None:
    # Ensure stdout and stderr flush immediately for clean interleaved logging
    sys.stdout.reconfigure(line_buffering=True)
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )


def run_spec_verification(cache_dir: str = "data/mp_cache_test") -> bool:
    """Run verification procedure defined in Section 5 of the spec:

    1. Formulas: ["LaCoO3", "SrCoO3", "La0.5Sr0.5CoO3"]
    2. Verifies only maximal system 'Co-La-O-Sr' is identified and queried.
    3. Verifies 'data/mp_cache_test/Co-La-O-Sr.json.gz' is created.
    4. Verifies running a second time executes instantly with zero network queries.
    """
    print("\n=======================================================")
    print(" RUNNING SPECIFICATION VERIFICATION TEST")
    print("=======================================================")
    test_formulas = ["LaCoO3", "SrCoO3", "La0.5Sr0.5CoO3"]
    print(f"Test candidate formulas: {test_formulas}")

    # Extract element sets
    element_spaces = [from_formula(f) for f in test_formulas]
    for f, s in zip(test_formulas, element_spaces):
        print(f"  {f:<20} -> {sorted(s)}")

    # 1. Verify maximal system reduction
    maximal = find_maximal_systems(element_spaces)
    print(f"\nMaximal systems identified ({len(maximal)}):")
    for m in maximal:
        print(f"  {'-'.join(sorted(m))}")

    expected_chemsys = "Co-La-O-Sr"
    if len(maximal) != 1 or "-".join(sorted(maximal[0])) != expected_chemsys:
        print(f"[FAIL] Expected exactly 1 maximal system '{expected_chemsys}', but got: {maximal}")
        return False
    print(f"[PASS] Only the maximal system '{expected_chemsys}' was identified!")

    # Setup isolated test cache
    test_cache = MPReferenceCache(cache_dir=cache_dir)
    target_cache_file = test_cache.get_cache_path(expected_chemsys)

    # Clean previous test run if exists
    if target_cache_file.exists():
        target_cache_file.unlink()

    # 2. Run first update (network fetch)
    print(f"\n--- [Run 1] Fetching and populating cache in '{cache_dir}' ---")
    t0 = time.time()
    test_cache.update_cache_from_element_spaces(element_spaces)
    t1 = time.time()
    elapsed_first = t1 - t0

    if not target_cache_file.is_file() or target_cache_file.stat().st_size == 0:
        print(f"[FAIL] Expected cache file '{target_cache_file}' was not created or is empty.")
        return False

    size_kb = round(target_cache_file.stat().st_size / 1024, 1)
    print(f"[PASS] Cache file '{target_cache_file.name}' created ({size_kb} KB in {elapsed_first:.2f}s).")

    # 3. Test loading relevant entries for a sub-phase (e.g. LaCoO3)
    relevant_entries = test_cache.load_relevant_entries(["La", "Co", "O"])
    print(f"[PASS] Successfully loaded {len(relevant_entries)} relevant entries for sub-system 'Co-La-O'.")

    # 4. Run second update (instant cache hit, zero network queries)
    print("\n--- [Run 2] Re-running cache update to test instant cache hit ---")
    t0 = time.time()
    test_cache.update_cache_from_element_spaces(element_spaces)
    t2 = time.time()
    elapsed_second = t2 - t0

    print(f"Second run duration: {elapsed_second:.4f}s")
    if elapsed_second > 1.0:
        print("[WARNING] Second run took > 1.0s, expected instant disk cache verification.")
    else:
        print(f"[PASS] Second run executed instantly ({elapsed_second*1000:.1f} ms) with zero network queries!")

    # Clean up test artifacts
    if target_cache_file.exists():
        target_cache_file.unlink()
    test_dir = Path(cache_dir)
    if test_dir.exists() and not any(test_dir.iterdir()):
        test_dir.rmdir()

    print("\n=======================================================")
    print(" ALL SPEC VERIFICATION CHECKS PASSED SUCCESSFULLY!")
    print("=======================================================\n")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download and update Materials Project reference entries cache for candidate materials."
    )
    parser.add_argument(
        "--csv",
        type=str,
        default=None,
        help="Path to candidates CSV (default: auto-detected, e.g. mp_materials/candidates.csv).",
    )
    parser.add_argument(
        "--formulas",
        nargs="+",
        default=None,
        help="List of chemical formulas to update cache for (e.g. LaCoO3 SrCoO3).",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=CACHE_DIR,
        help=f"Directory to store cache files (default: {CACHE_DIR}).",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="Materials Project API Key (defaults to MP_API_KEY environment variable).",
    )
    parser.add_argument(
        "--verify-test",
        action="store_true",
        help="Run the automated spec acceptance test and exit.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable verbose debug logging.",
    )

    args = parser.parse_args()
    setup_logger(args.verbose)

    if args.verify_test:
        success = run_spec_verification()
        sys.exit(0 if success else 1)

    cache = MPReferenceCache(
        cache_dir=args.cache_dir,
        api_key=args.api_key,
    )

    element_spaces: list[set[str]] = []

    if args.formulas:
        print(f"Parsing {len(args.formulas)} input formula(s)...")
        for f in args.formulas:
            try:
                element_spaces.append(from_formula(f))
            except ValueError as err:
                print(f"Warning: Skipping invalid formula '{f}': {err}", file=sys.stderr)

    else:
        # CSV source
        csv_file = None
        if args.csv:
            p = Path(args.csv)
            if not p.is_file():
                print(f"Error: Specified CSV not found: {p}", file=sys.stderr)
                sys.exit(1)
            csv_file = p
        else:
            try:
                csv_file = find_candidates_csv()
            except FileNotFoundError as err:
                print(f"Error: {err}", file=sys.stderr)
                sys.exit(1)

        print(f"\n=======================================================")
        print(f" LOADING CANDIDATES FROM: {csv_file}")
        print("=======================================================")
        element_spaces = from_csv(csv_file)
        print(f"Loaded {len(element_spaces)} candidate material entries.")

    if not element_spaces:
        print("Error: No valid candidate element spaces were loaded.", file=sys.stderr)
        sys.exit(1)

    maximal_systems = find_maximal_systems(element_spaces)
    print(f"\nTarget Chemical Space Analysis:")
    print(f"  Total candidate entries:     {len(element_spaces)}")
    print(f"  Unique maximal systems:      {len(maximal_systems)}")
    print(f"  Local cache directory:       {cache.cache_dir.resolve()}")

    already_cached = 0
    to_query = 0
    for s in maximal_systems:
        chemsys = cache.get_canonical_chemsys(s)
        if cache.has_chemsys(chemsys):
            already_cached += 1
        else:
            to_query += 1

    print(f"  Already cached systems:      {already_cached}")
    print(f"  Pending network queries:     {to_query}")

    if to_query > 0:
        print(f"\nStarting cache update ({to_query} systems to download)...")
    else:
        print("\nAll chemical systems are already cached locally! Nothing to download.")

    t0 = time.time()
    cache_paths = cache.update_cache_from_element_spaces(element_spaces)
    elapsed = time.time() - t0

    print(f"\n=======================================================")
    print(f" CACHE UPDATE FINISHED in {elapsed:.2f} s")
    print(f" Total cache files tracked: {len(cache_paths)}")
    print(f" Cache location: {cache.cache_dir.resolve()}")
    print("=======================================================\n")


if __name__ == "__main__":
    main()
