"""Geometric sanity and composition validator for generated crystal structures.

Performs fast pre-screening on newly sampled crystals before handing them off
to expensive downstream MACE-MP relaxation and convex hull evaluation.
"""

from __future__ import annotations

from collections import defaultdict
import logging
from pathlib import Path
import time
from typing import Iterable, Optional, Sequence, Tuple

import numpy as np
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure

from src.generative.config import ValidationConfig

logger = logging.getLogger("generative.validator")


class CrystalValidator:
    """Validates physical and chemical viability of 3D periodic crystal structures

    and performs in-flight structural deduplication against existing database entries.
    """

    def __init__(
        self,
        config: ValidationConfig | None = None,
        database_dirs: Optional[Sequence[Path | str]] = None,
    ):
        self.cfg = config or ValidationConfig()
        self.matcher = StructureMatcher(
            ltol=self.cfg.ltol,
            stol=self.cfg.stol,
            angle_tol=self.cfg.angle_tol,
            primitive_cell=True,
        )
        # In-memory index grouped by reduced_formula -> list of (identifier, Structure)
        self.structure_index: dict[str, list[tuple[str, Structure]]] = defaultdict(list)
        self.indexed_count: int = 0

        if database_dirs:
            self.index_directories(database_dirs)

    def index_directories(self, directories: Sequence[Path | str]) -> int:
        """Loads and indexes existing CIF structures on disk by reduced formula.

        Args:
            directories: Directories to scan for reference .cif files.

        Returns:
            Total number of structures successfully indexed.
        """
        t0 = time.time()
        new_count = 0
        for d_str in directories:
            d = Path(d_str)
            if not d.is_dir():
                continue
            for cif_file in d.glob("*.cif"):
                # Avoid indexing temporary mattergen files
                if "_temp" in str(cif_file):
                    continue
                try:
                    s = Structure.from_file(str(cif_file))
                    self.register_structure(s, cif_file.name)
                    new_count += 1
                except Exception as err:
                    logger.debug(f"Could not index {cif_file.name}: {err}")

        elapsed = round(time.time() - t0, 3)
        if new_count > 0:
            logger.info(
                f"Deduplication Engine indexed {new_count} structures across "
                f"{len(self.structure_index)} unique chemical formulas ({elapsed}s)."
            )
        return self.indexed_count

    def register_structure(self, structure: Structure, identifier: str) -> None:
        """Registers a verified structure into the in-memory uniqueness index."""
        formula = structure.composition.reduced_formula
        self.structure_index[formula].append((identifier, structure))
        self.indexed_count += 1

    def is_unique(
        self, structure: Structure
    ) -> Tuple[bool, Optional[str], float, Optional[tuple]]:
        """Checks whether candidate matches any previously indexed crystal in memory.

        Uses O(1) reduced-formula hashing to only compare candidate against
        structures sharing the exact same composition.

        Returns:
            Tuple of (is_unique: bool, matched_id: str | None, check_time_s: float, rms: tuple | None).
        """
        t0 = time.time()
        formula = structure.composition.reduced_formula
        candidates = self.structure_index.get(formula, [])

        if not candidates:
            dt = round(time.time() - t0, 6)
            return True, None, dt, None

        for existing_id, existing_s in candidates:
            try:
                if self.matcher.fit(structure, existing_s):
                    rms = self.matcher.get_rms_dist(structure, existing_s)
                    dt = round(time.time() - t0, 6)
                    return False, existing_id, dt, rms
            except Exception:
                continue

        dt = round(time.time() - t0, 6)
        return True, None, dt, None

    def is_valid(
        self,
        structure: Structure,
        allowed_elements: Optional[Iterable[str]] = None,
    ) -> Tuple[bool, str]:
        """Runs checks on atomic spacing, cell volume, chemical composition,

        and optional structural uniqueness.

        Args:
            structure: Pymatgen Structure object.
            allowed_elements: Optional collection of allowed element symbols
                for strict chemical-system enforcement.

        Returns:
            Tuple of (is_valid: bool, reason: str).
        """
        if structure is None or len(structure) == 0:
            return False, "Empty or null structure"

        n_atoms = len(structure)

        # 1. Volume per atom check
        vol_per_atom = structure.volume / n_atoms
        if not (self.cfg.min_volume_per_atom <= vol_per_atom <= self.cfg.max_volume_per_atom):
            return (
                False,
                f"Volume per atom out of physical bounds: {vol_per_atom:.2f} Å³/atom "
                f"(allowed: [{self.cfg.min_volume_per_atom}, {self.cfg.max_volume_per_atom}])",
            )

        # 2. Minimum interatomic distance check (prevents explosive atomic clashes)
        dist_matrix = structure.distance_matrix
        np.fill_diagonal(dist_matrix, np.inf)
        min_dist = float(dist_matrix.min())

        if min_dist < self.cfg.min_interatomic_distance:
            return (
                False,
                f"Atomic clash detected: closest atoms at {min_dist:.2f} Å "
                f"(minimum threshold: {self.cfg.min_interatomic_distance} Å)",
            )

        # 3. Required Oxygen presence (essential for oxide electrocatalysts)
        if self.cfg.require_oxygen:
            present_elements = {el.symbol for el in structure.composition.elements}
            if "O" not in present_elements:
                return False, f"Missing Oxygen: composition is {structure.composition.reduced_formula}"

        # 3b. Strict chemical-system element enforcement
        if self.cfg.enforce_chemsys and allowed_elements is not None:
            allowed_set = {str(el).strip() for el in allowed_elements if str(el).strip()}
            present_elements = {el.symbol for el in structure.composition.elements}
            extra_elements = sorted(present_elements - allowed_set)
            if extra_elements:
                return (
                    False,
                    f"Out-of-space elements detected: {extra_elements} not in {sorted(allowed_set)}",
                )

        # 4. Structural uniqueness evaluation
        uniqueness_info = {
            "is_predicted_duplicate": False,
            "predicted_duplicate_of": None,
            "check_time_s": 0.0,
            "rms_dist": None,
        }

        if self.cfg.enforce_uniqueness:
            unique, matched_id, check_time_s, rms = self.is_unique(structure)
            uniqueness_info = {
                "is_predicted_duplicate": not unique,
                "predicted_duplicate_of": matched_id,
                "check_time_s": check_time_s,
                "rms_dist": rms,
            }

            if not unique:
                if self.cfg.audit_mode:
                    logger.info(
                        f"[Audit Mode] Flagged predicted duplicate of {matched_id} "
                        f"({structure.composition.reduced_formula}) in {check_time_s*1000:.2f}ms. "
                        "Passing downstream for relaxation benchmark."
                    )
                else:
                    return False, f"Duplicate crystal structure matching existing entry: {matched_id}"

        # Attach telemetry directly to structure object for downstream serialization
        setattr(structure, "_uniqueness_info", uniqueness_info)
        return True, "Valid"

    def validate_cif(self, cif_path: Path | str) -> Tuple[bool, str]:
        """Validates a CIF file directly from disk."""
        path = Path(cif_path)
        if not path.is_file():
            return False, f"File not found: {path}"

        try:
            structure = Structure.from_file(str(path))
            return self.is_valid(structure)
        except Exception as err:
            return False, f"Failed to parse CIF file {path.name}: {err}"
