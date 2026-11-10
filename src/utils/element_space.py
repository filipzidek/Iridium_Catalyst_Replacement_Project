#!/usr/bin/env python3
"""Script to extract the element space (unique set of chemical elements)

from a candidates CSV file (e.g., candidates.csv or mp_materials/candidates.csv).
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from pathlib import Path
import re
import sys


def find_candidates_csv(specified_path: str | None = None) -> Path:
    """Locate the candidates CSV file based on user input or common search paths.

    Args:
        specified_path: Optional path string provided by user.

    Returns:
        Path object pointing to existing CSV file.

    Raises:
        FileNotFoundError: If the candidates file cannot be found.
    """
    if specified_path:
        p = Path(specified_path)
        if p.is_file():
            return p
        raise FileNotFoundError(f"Specified CSV file not found: {specified_path}")

    # Search candidates in standard locations
    search_candidates = [
        Path("candidates.csv"),
        Path("mp_materials") / "candidates.csv",
        Path(__file__).resolve().parent / "candidates.csv",
        Path(__file__).resolve().parent / "mp_materials" / "candidates.csv",
    ]

    for candidate in search_candidates:
        if candidate.is_file():
            return candidate.resolve()

    # Fallback: search recursively from cwd
    matches = list(Path(".").glob("**/candidates.csv"))
    if matches:
        return matches[0].resolve()

    raise FileNotFoundError(
        "Could not automatically locate 'candidates.csv'. "
        "Please provide the path using the --csv flag."
    )


def extract_elements_from_formula(formula: str) -> list[str]:
    """Fallback extraction of chemical element symbols from a chemical formula string

    using standard chemical symbol regex (e.g., 'Ta2Mn4O9' -> ['Ta', 'Mn', 'O']).
    """
    # Match standard element symbols: Uppercase letter optionally followed by lowercase letter
    # Exclude parentheses and numbers
    cleaned = re.sub(r"[\(\)\[\]0-9\.\s]", "", formula)
    return re.findall(r"[A-Z][a-z]?", cleaned)


def get_element_space(csv_path: str | Path) -> tuple[list[str], Counter[str], int]:
    """Parse the candidates CSV file and compute the set of all constituent elements.

    Args:
        csv_path: Path to the CSV file.

    Returns:
        A tuple of:
          - sorted list of unique element symbols
          - Counter mapping element symbol to occurrence count across materials
          - total number of materials read
    """
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"CSV file not found: {path}")

    element_counts: Counter[str] = Counter()
    total_materials = 0

    with open(path, mode="r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"CSV file {path} appears to be empty or missing headers.")

        has_elements_col = "elements" in reader.fieldnames
        has_formula_col = "formula" in reader.fieldnames

        if not has_elements_col and not has_formula_col:
            raise KeyError(
                f"CSV must contain at least 'elements' or 'formula' column. Found columns: {reader.fieldnames}"
            )

        for row in reader:
            total_materials += 1
            row_elements: set[str] = set()

            if has_elements_col and row.get("elements"):
                raw_elements = row["elements"].strip()
                if raw_elements:
                    # Delimited typically by ';' or ','
                    tokens = re.split(r"[;,]\s*", raw_elements)
                    for token in tokens:
                        token = token.strip()
                        if token:
                            row_elements.add(token)

            # If elements column was empty/missing for this row, fallback to formula
            if not row_elements and has_formula_col and row.get("formula"):
                formula = row["formula"].strip()
                if formula:
                    for el in extract_elements_from_formula(formula):
                        row_elements.add(el)

            for el in row_elements:
                element_counts[el] += 1

    sorted_elements = sorted(element_counts.keys())
    return sorted_elements, element_counts, total_materials


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Find and print the combined element space across all materials in candidates.csv."
    )
    parser.add_argument(
        "csv_path",
        nargs="?",
        default=None,
        help="Path to candidates.csv (optional, auto-detected if omitted).",
    )
    parser.add_argument(
        "--csv",
        dest="csv_flag",
        default=None,
        help="Path to candidates.csv (alternative to positional argument).",
    )

    args = parser.parse_args()
    target_path = args.csv_flag or args.csv_path

    try:
        resolved_csv = find_candidates_csv(target_path)
    except FileNotFoundError as err:
        print(f"Error: {err}", file=sys.stderr)
        sys.exit(1)

    print(f"Reading candidates from: {resolved_csv}")
    elements, counts, total_count = get_element_space(resolved_csv)

    print(f"\n==================================================")
    print(f" ELEMENT SPACE SUMMARY")
    print(f"==================================================")
    print(f"Total Materials Analyzed: {total_count}")
    print(f"Total Unique Elements:    {len(elements)}")
    print(f"\nElement Space:")
    print(f"  {', '.join(elements)}")
    print(f"\nPython List:")
    print(f"  {elements}")
    print(f"\nBreakdown by material frequency:")
    print(f"  {'Element':<10}{'Count':<10}{'Frequency (%)'}")
    print(f"  {'-'*30}")
    for el in sorted(elements, key=lambda x: counts[x], reverse=True):
        freq = (counts[el] / total_count * 100) if total_count > 0 else 0
        print(f"  {el:<10}{counts[el]:<10}{freq:>6.2f}%")
    print(f"==================================================\n")


if __name__ == "__main__":
    main()
