#!/usr/bin/env python3
"""Batch CIF downloader for benchmark candidate materials.

Queries the Materials Project API for crystal structures defined in
candidates.csv and saves them as .cif files. Supports resuming, batching,
and rate-limit exponential backoff.

Environment: Run with .venv-downloader (which contains mp-api and pyarrow).

Usage:
    # Download all candidate CIFs:
    .venv-downloader\Scripts\python scripts/01_download_benchmark_cifs.py

    # Download only first 15 CIFs:
    .venv-downloader\Scripts\python scripts/01_download_benchmark_cifs.py --limit 15

    # Download with custom batch size:
    .venv-downloader\Scripts\python scripts/01_download_benchmark_cifs.py --batch-size 25
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
from pathlib import Path
import sys
import time
from typing import List, Optional

# Ensure project root and src/ are in sys.path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src"))

from filters.bulk_stability.config import (
    BASE_RETRY_DELAY,
    MAX_RETRIES,
    REQUEST_DELAY,
    get_api_key,
)
from mp_api.client import MPRester

logger = logging.getLogger("cif_downloader")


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


def load_candidate_ids(csv_path: Path, id_col: str = "material_id") -> list[str]:
    """Extract ordered list of material_ids from CSV file."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Candidate CSV not found: {csv_path}")

    ids = []
    with open(csv_path, mode="r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or id_col not in reader.fieldnames:
            raise KeyError(f"Expected column '{id_col}' in {csv_path}. Found: {reader.fieldnames}")
        for row in reader:
            val = row.get(id_col, "").strip()
            if val and val not in ids:
                ids.append(val)
    return ids


def download_cifs_batch(
    material_ids: list[str],
    out_dir: Path,
    api_key: str,
    batch_size: int = 50,
    request_delay: float = REQUEST_DELAY,
    max_retries: int = MAX_RETRIES,
    base_retry_delay: float = BASE_RETRY_DELAY,
) -> dict[str, str]:
    """Download crystal structures in batches from Materials Project and write .cif files.

    Returns:
        Mapping of material_id -> saved cif file path.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, str] = {}

    # Separate into pending vs already existing
    pending_ids: list[str] = []
    for mat_id in material_ids:
        cif_file = out_dir / f"{mat_id}.cif"
        if cif_file.is_file() and cif_file.stat().st_size > 0:
            results[mat_id] = str(cif_file.resolve())
        else:
            pending_ids.append(mat_id)

    total_total = len(material_ids)
    already_cached = len(results)
    to_download = len(pending_ids)

    print(f"\n=======================================================")
    print(f" MATERIALS PROJECT CIF DOWNLOADER")
    print(f"=======================================================")
    print(f"Target Directory:    {out_dir.resolve()}")
    print(f"Total Materials:     {total_total}")
    print(f"Already Downloaded:  {already_cached}")
    print(f"Pending Download:    {to_download}")
    print(f"Batch Size:          {batch_size}")
    print(f"=======================================================\n")

    if not pending_ids:
        print("All requested structures are already downloaded locally!")
        return results

    # Chunk pending IDs
    chunks = [pending_ids[i : i + batch_size] for i in range(0, len(pending_ids), batch_size)]
    downloaded_count = 0
    failed_ids: list[str] = []

    t0 = time.time()
    for chunk_idx, chunk in enumerate(chunks, start=1):
        print(
            f"[{chunk_idx}/{len(chunks)}] Fetching batch of {len(chunk)} structure(s)... ",
            end="",
            flush=True,
        )

        docs = None
        for attempt in range(max_retries):
            try:
                with MPRester(api_key=api_key) as mpr:
                    docs = mpr.materials.summary.search(
                        material_ids=chunk,
                        fields=["material_id", "structure", "formula_pretty"],
                    )
                break
            except Exception as err:
                if attempt == max_retries - 1:
                    logger.error(f"Failed batch after {max_retries} attempts: {err}")
                    failed_ids.extend(chunk)
                    break
                sleep_time = base_retry_delay * (2**attempt)
                logger.warning(
                    f"Transient error querying batch (attempt {attempt+1}/{max_retries}): {err}. "
                    f"Retrying in {sleep_time:.1f}s..."
                )
                time.sleep(sleep_time)

        if docs is not None:
            found_ids = set()
            for doc in docs:
                mat_id_str = str(doc.material_id)
                found_ids.add(mat_id_str)
                cif_path = out_dir / f"{mat_id_str}.cif"
                try:
                    # Write CIF
                    doc.structure.to(filename=str(cif_path), fmt="cif")
                    results[mat_id_str] = str(cif_path.resolve())
                    downloaded_count += 1
                except Exception as write_err:
                    logger.error(f"Failed to write CIF for {mat_id_str}: {write_err}")
                    failed_ids.append(mat_id_str)

            # Check for any ID in the chunk that wasn't returned
            missing_in_docs = set(chunk) - found_ids
            if missing_in_docs:
                logger.warning(f"Materials Project returned no structure for: {missing_in_docs}")
                failed_ids.extend(list(missing_in_docs))

            print(f"OK ({len(docs)} structures written).")
        else:
            print("FAILED.")

        # Rate limiting delay between batches
        if request_delay > 0 and chunk_idx < len(chunks):
            time.sleep(request_delay)

    elapsed = time.time() - t0
    print(f"\n=======================================================")
    print(f" DOWNLOAD COMPLETE in {elapsed:.2f} s")
    print(f" Successfully downloaded: {downloaded_count}")
    print(f" Total on disk:           {len(results)}")
    if failed_ids:
        print(f" Failed / missing ({len(failed_ids)}): {failed_ids[:10]}...")
    print(f"=======================================================\n")

    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download crystal structures (.cif) for candidate materials from Materials Project."
    )
    parser.add_argument(
        "--csv",
        type=str,
        default="data/benchmarks/candidates.csv",
        help="Path to candidates CSV file (default: data/benchmarks/candidates.csv)",
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default="data/raw_cifs/benchmarks",
        help="Target folder for saving .cif files (default: data/raw_cifs/benchmarks)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=50,
        help="Number of material IDs to query per API request (default: 50)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of candidate materials to process (default: all)",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="Materials Project API key (default: loaded from MP_API_KEY environment variable or .env)",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable verbose debug logging",
    )

    args = parser.parse_args()
    setup_logger(args.verbose)

    # Resolve candidates CSV
    csv_path = Path(args.csv)
    if not csv_path.is_file():
        # Fallback check
        fallback = Path("mp_materials/candidates.csv")
        if fallback.is_file():
            csv_path = fallback
        else:
            print(f"Error: Candidate CSV not found at '{args.csv}'.", file=sys.stderr)
            sys.exit(1)

    api_key = get_api_key(args.api_key)
    candidate_ids = load_candidate_ids(csv_path)

    if args.limit:
        candidate_ids = candidate_ids[: args.limit]

    out_dir = Path(args.outdir)
    download_cifs_batch(
        material_ids=candidate_ids,
        out_dir=out_dir,
        api_key=api_key,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
