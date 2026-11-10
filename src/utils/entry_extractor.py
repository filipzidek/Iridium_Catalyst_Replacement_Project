"""Helpers to parse element sets from formulas, CIF files, and CSV datasets.

Normalizes extracted chemical elements to standard symbols.
"""

from __future__ import annotations

import csv
from pathlib import Path
import re
from typing import Iterable, Set, Union

from pymatgen.core import Composition, Element, Structure


def _normalize_element(el: Union[str, Element]) -> str:
    """Normalize an element string or Element object to canonical symbol string."""
    if isinstance(el, Element):
        return el.symbol
    s = str(el).strip()
    return Element(s).symbol


def from_formula(formula: str) -> set[str]:
    """Parse a chemical formula string and extract unique chemical element symbols.

    Args:
        formula: Chemical formula (e.g., 'La0.5Sr0.5CoO3', 'Ta2O5', 'Co(SbO2)2').

    Returns:
        Set of canonical chemical element symbol strings (e.g., {'Co', 'La', 'O', 'Sr'}).

    Raises:
        ValueError: If formula is empty or cannot be parsed.
    """
    cleaned = formula.strip()
    if not cleaned:
        raise ValueError("Cannot parse element symbols from an empty formula.")

    try:
        comp = Composition(cleaned)
        return {_normalize_element(el) for el in comp.elements}
    except Exception:
        # Fallback regex extraction if pymatgen parser trips on special characters
        symbols = re.findall(r"[A-Z][a-z]?", re.sub(r"[\(\)\[\]0-9\.\s_\-]", "", cleaned))
        valid_symbols = set()
        for sym in symbols:
            try:
                valid_symbols.add(Element(sym).symbol)
            except Exception:
                pass
        if not valid_symbols:
            raise ValueError(f"Failed to parse any valid chemical elements from formula: '{formula}'")
        return valid_symbols


def from_cif(cif_path: Union[str, Path]) -> set[str]:
    """Load crystal structure from a CIF file and extract constituent element symbols.

    Args:
        cif_path: Path to the CIF file.

    Returns:
        Set of canonical element symbol strings.

    Raises:
        FileNotFoundError: If the CIF file does not exist.
        ValueError: If the structure has no elements.
    """
    path = Path(cif_path)
    if not path.is_file():
        raise FileNotFoundError(f"CIF file not found: {path}")

    struct = Structure.from_file(str(path))
    elements = {_normalize_element(el) for el in struct.composition.elements}
    if not elements:
        raise ValueError(f"No elements parsed from CIF structure: {path}")
    return elements


def from_csv(
    csv_path: Union[str, Path],
    formula_col: str = "formula",
    elements_col: str | None = None,
) -> list[set[str]]:
    """Extract chemical element sets for each material entry in a candidate CSV file.

    Supports candidate datasets with explicit 'elements' delimiter columns (semicolon
    or comma-separated) and falls back to parsing formula columns.

    Args:
        csv_path: Path to the CSV file (e.g., mp_materials/candidates.csv).
        formula_col: Column name containing chemical formula (default: 'formula').
        elements_col: Column name containing explicit elements list (optional).
                      If None and an 'elements' column exists in headers, it is used automatically.

    Returns:
        List of element sets, one set per row with valid material composition.

    Raises:
        FileNotFoundError: If csv_path does not exist.
        KeyError: If neither formula_col nor elements_col is found in the headers.
    """
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Candidates CSV not found: {path}")

    results: list[set[str]] = []

    with open(path, mode="r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"CSV file '{path}' is empty or has no header.")

        # Auto-detect elements column if not explicitly given
        target_elements_col = elements_col
        if target_elements_col is None and "elements" in reader.fieldnames:
            target_elements_col = "elements"

        has_elements = target_elements_col is not None and target_elements_col in reader.fieldnames
        has_formula = formula_col in reader.fieldnames

        if not has_elements and not has_formula:
            raise KeyError(
                f"CSV must contain at least '{formula_col}' or '{target_elements_col}' column. "
                f"Found headers: {reader.fieldnames}"
            )

        for row in reader:
            row_elements: set[str] = set()

            # 1. Try explicit elements column
            if has_elements and row.get(target_elements_col):
                raw_val = str(row[target_elements_col]).strip()
                if raw_val:
                    tokens = re.split(r"[;,]\s*", raw_val)
                    for t in tokens:
                        t = t.strip()
                        if t:
                            try:
                                row_elements.add(Element(t).symbol)
                            except Exception:
                                pass

            # 2. Fallback to formula column
            if not row_elements and has_formula and row.get(formula_col):
                raw_formula = str(row[formula_col]).strip()
                if raw_formula:
                    try:
                        row_elements = from_formula(raw_formula)
                    except ValueError:
                        pass

            if row_elements:
                results.append(row_elements)

    return results


def get_all_unique_elements(element_spaces: Iterable[Iterable[str]]) -> list[str]:
    """Combine multiple element sets into a single sorted list of unique element symbols."""
    combined: set[str] = set()
    for space in element_spaces:
        for el in space:
            combined.add(_normalize_element(el))
    return sorted(combined)
