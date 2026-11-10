"""Core Materials Project reference downloader and local caching service.

Implements exponential backoff, rate limiting, powerset subsystem reduction,
and local disk persistence for thermodynamic convex hull calculations.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
import time
from typing import Iterable, List, Optional, Set, Union

from monty.serialization import dumpfn, loadfn
from mp_api.client import MPRester
from pymatgen.core import Element
from pymatgen.entries.computed_entries import ComputedEntry

from bulk_stability.config import (
    BASE_RETRY_DELAY,
    CACHE_DIR,
    DEFAULT_MAX_E_ABOVE_HULL,
    MAX_RETRIES,
    REQUEST_DELAY,
    get_api_key,
)

logger = logging.getLogger(__name__)


def find_maximal_systems(element_spaces: Iterable[Iterable[str]]) -> list[set[str]]:
    """Reduce a collection of element spaces into unique maximal chemical systems.

    A chemical system is maximal if it is not a strict subset of any other system
    in the collection. Because MPRester.get_entries_in_chemsys automatically returns
    all sub-systems (unaries, binaries, ternaries, etc.) of the queried elements,
    querying only the maximal systems completely covers all individual candidate systems.

    Args:
        element_spaces: Iterable of element sets or iterables of element symbols.

    Returns:
        List of maximal element sets, sorted by descending size and alphabetical order.
    """
    unique_spaces: list[frozenset[str]] = []
    seen: set[frozenset[str]] = set()

    for space in element_spaces:
        cleaned_elements = set()
        for el in space:
            if el:
                try:
                    cleaned_elements.add(Element(str(el).strip()).symbol)
                except Exception:
                    continue
        if cleaned_elements:
            frozen = frozenset(cleaned_elements)
            if frozen not in seen:
                seen.add(frozen)
                unique_spaces.append(frozen)

    # Sort descending by size to check larger sets first
    unique_spaces.sort(key=lambda s: len(s), reverse=True)

    maximal_systems: list[set[str]] = []
    for s in unique_spaces:
        # Check if s is a strict subset of any other system
        is_subsumed = any(s < other for other in unique_spaces)
        if not is_subsumed:
            maximal_systems.append(set(s))

    # Sort by descending size, then canonical chemsys for deterministic output
    maximal_systems.sort(
        key=lambda s: (-len(s), "-".join(sorted(s)))
    )
    return maximal_systems


class MPReferenceCache:
    """Manages downloading, rate-limiting, and local disk caching of Materials Project

    thermodynamic reference entries for phase diagram and convex hull calculations.
    """

    def __init__(
        self,
        cache_dir: Union[str, Path] = CACHE_DIR,
        api_key: Optional[str] = None,
        max_retries: int = MAX_RETRIES,
        base_retry_delay: float = BASE_RETRY_DELAY,
        request_delay: float = REQUEST_DELAY,
    ) -> None:
        """Initializes the cache directory and configuration.

        Args:
            cache_dir: Directory where compressed JSON cache files are stored.
            api_key: Optional MP API key. If omitted, loaded from environment.
            max_retries: Maximum retry attempts for transient API errors.
            base_retry_delay: Initial retry backoff delay in seconds.
            request_delay: Pause in seconds between distinct API queries.
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self._api_key = api_key
        self.max_retries = max_retries
        self.base_retry_delay = base_retry_delay
        self.request_delay = request_delay

    @property
    def api_key(self) -> str:
        """Retrieve and cache the valid Materials Project API key."""
        if not self._api_key:
            self._api_key = get_api_key()
        return self._api_key

    def get_canonical_chemsys(self, elements: Iterable[str]) -> str:
        """Return a sorted hyphen-delimited chemical system string (e.g., 'Co-Fe-La-O-Sr').

        Validates all element symbols using pymatgen.

        Args:
            elements: Iterable of element symbol strings.

        Returns:
            Canonical chemical system string.

        Raises:
            ValueError: If no valid elements are supplied.
        """
        clean_symbols: set[str] = set()
        for el in elements:
            if el:
                clean_symbols.add(Element(str(el).strip()).symbol)

        if not clean_symbols:
            raise ValueError("Cannot construct canonical chemsys from an empty element collection.")

        return "-".join(sorted(clean_symbols))

    def get_cache_path(self, chemsys: str) -> Path:
        """Return the expected compressed cache file path for a chemical system."""
        canonical = self.get_canonical_chemsys(chemsys.split("-"))
        return self.cache_dir / f"{canonical}.json.gz"

    def has_chemsys(self, chemsys: str) -> bool:
        """Check if all entries for the chemical system are already cached locally.

        A chemical system is considered cached if either:
        1. An exact cache file (e.g., data/mp_cache/<chemsys>.json.gz) exists and is non-empty.
        2. A cached superset system exists locally on disk that contains all elements
           of the requested chemical system.

        Args:
            chemsys: Chemical system string (e.g., 'Ir-O' or 'Co-Fe-La-O-Sr').

        Returns:
            True if entries are cached, False otherwise.
        """
        try:
            target_elements = set(self.get_canonical_chemsys(chemsys.split("-")).split("-"))
        except ValueError:
            return False

        # 1. Exact match check (compressed or uncompressed)
        exact_gz = self.get_cache_path("-".join(sorted(target_elements)))
        exact_json = self.cache_dir / f"{exact_gz.stem}"
        if (exact_gz.is_file() and exact_gz.stat().st_size > 0) or (
            exact_json.is_file() and exact_json.stat().st_size > 0
        ):
            return True

        # 2. Superset check among existing cache files
        if self.cache_dir.is_dir():
            for f in self.cache_dir.iterdir():
                if f.name.endswith(".json.gz") or f.name.endswith(".json"):
                    # Strip extensions
                    raw_stem = f.name
                    for ext in [".json.gz", ".json"]:
                        if raw_stem.endswith(ext):
                            raw_stem = raw_stem[: -len(ext)]
                            break
                    try:
                        cached_elements = set(raw_stem.split("-"))
                        if target_elements.issubset(cached_elements) and f.stat().st_size > 0:
                            return True
                    except Exception:
                        continue

        return False

    def fetch_chemsys_entries(
        self,
        elements: Iterable[str],
        stable_only: bool = True,
    ) -> list[ComputedEntry]:
        """Query MPRester for all entries within the sub-space of the given elements.

        Applies exponential backoff on rate limits (HTTP 429) and transient 5xx errors.
        Extracts lightweight ComputedEntry instances to optimize memory and disk payload.

        Args:
            elements: Elements defining the chemical system (e.g. ['Co', 'La', 'O', 'Sr']).
            stable_only: If True, restricts query to thermodynamically stable phases (is_stable=True).

        Returns:
            List of ComputedEntry objects ready for phase diagram construction.

        Raises:
            RuntimeError: If all retry attempts fail.
        """
        clean_elements = sorted({Element(str(el).strip()).symbol for el in elements if el})
        if not clean_elements:
            return []

        chemsys_str = "-".join(clean_elements)
        logger.info(f"Querying Materials Project for chemsys: {chemsys_str} (stable_only={stable_only})")

        additional_criteria = {"is_stable": True} if stable_only else None
        raw_entries = None
        last_error = None

        for attempt in range(self.max_retries):
            try:
                with MPRester(api_key=self.api_key) as mpr:
                    raw_entries = mpr.get_entries_in_chemsys(
                        elements=clean_elements,
                        additional_criteria=additional_criteria,
                    )
                break
            except Exception as err:
                last_error = err
                if attempt == self.max_retries - 1:
                    raise RuntimeError(
                        f"Failed to query Materials Project for system '{chemsys_str}' "
                        f"after {self.max_retries} attempts: {err}"
                    ) from err
                sleep_time = self.base_retry_delay * (2**attempt)
                logger.warning(
                    f"[Attempt {attempt + 1}/{self.max_retries}] Transient error querying {chemsys_str}: {err}. "
                    f"Retrying in {sleep_time:.1f}s..."
                )
                time.sleep(sleep_time)

        # Rate limiting pause between distinct chemsys queries
        if self.request_delay > 0:
            time.sleep(self.request_delay)

        if raw_entries is None:
            raise RuntimeError(f"Unexpected empty response for {chemsys_str}: {last_error}")

        # Optimize payload: convert to clean, lightweight ComputedEntry objects
        # preserving energy, corrections, parameters, composition, and essential data
        cleaned_entries: list[ComputedEntry] = []
        for entry in raw_entries:
            entry_data = {}
            if hasattr(entry, "data") and isinstance(entry.data, dict):
                for key in ("energy_above_hull", "is_stable", "material_id", "oxide_type", "run_type"):
                    if key in entry.data:
                        entry_data[key] = entry.data[key]

            # Retain energy_above_hull attribute if present directly
            if hasattr(entry, "energy_above_hull") and "energy_above_hull" not in entry_data:
                entry_data["energy_above_hull"] = entry.energy_above_hull

            clean_entry = ComputedEntry(
                composition=entry.composition,
                energy=entry.uncorrected_energy,
                correction=entry.correction,
                parameters=getattr(entry, "parameters", None),
                data=entry_data,
                entry_id=str(entry.entry_id),
            )
            cleaned_entries.append(clean_entry)

        return cleaned_entries

    def _atomic_dump(self, entries: list[ComputedEntry], target_path: Path) -> None:
        """Write entries to a temporary file first, then atomically replace the target file.

        Ensures no partial or corrupt cache file remains on disk if writing or encoding fails.
        Maintains target file extension on temporary file so monty applies appropriate compression.
        """
        temp_path = target_path.parent / f".tmp_{os.getpid()}_{time.time_ns()}_{target_path.name}"
        try:
            dumpfn(entries, str(temp_path))
            temp_path.replace(target_path)
        except Exception:
            if temp_path.exists():
                try:
                    temp_path.unlink()
                except Exception:
                    pass
            raise

    def update_cache_from_element_spaces(
        self,
        element_spaces: list[set[str]],
        stable_only: bool = True,
    ) -> list[Path]:
        """Update local cache from a collection of candidate element spaces.

        Follows the specification workflow:
        1. Reduce element_spaces to unique maximal chemical systems (subsume smaller systems).
        2. Check local disk cache; skip systems already present or covered by a superset.
        3. Sequentially query remaining systems with rate-limiting pauses.
        4. Save individual cache files per chemical system (e.g., 'data/mp_cache/Co-Fe-La-O-Sr.json.gz')
           using atomic writes to prevent corruption.

        Args:
            element_spaces: List of candidate element sets (e.g., extracted from candidates.csv).
            stable_only: Restrict queries to stable phases.

        Returns:
            List of Path objects for all cache files corresponding to maximal systems.
        """
        # 1. Reduce to maximal chemical systems
        maximal_systems = find_maximal_systems(element_spaces)
        logger.info(
            f"Reduced {len(element_spaces)} candidate element spaces to {len(maximal_systems)} maximal systems."
        )

        cache_paths: list[Path] = []

        # 2. Iterate through maximal systems, skipping already-cached systems
        for i, system in enumerate(maximal_systems, start=1):
            canonical = self.get_canonical_chemsys(system)
            cache_file = self.get_cache_path(canonical)
            cache_paths.append(cache_file)

            if self.has_chemsys(canonical):
                logger.info(
                    f"[{i}/{len(maximal_systems)}] System '{canonical}' already cached locally. Skipping network query."
                )
                continue

            logger.info(
                f"[{i}/{len(maximal_systems)}] Fetching reference entries for system '{canonical}'..."
            )
            entries = self.fetch_chemsys_entries(system, stable_only=stable_only)

            # 4. Save individual cache file per chemical system
            self._atomic_dump(entries, cache_file)
            size_kb = round(cache_file.stat().st_size / 1024, 1)
            logger.info(
                f"Successfully cached {len(entries)} entries for '{canonical}' -> {cache_file.name} ({size_kb} KB)"
            )

        return cache_paths

    def load_relevant_entries(self, elements: Iterable[str]) -> list[ComputedEntry]:
        """Load all cached entries whose composition elements are a subset of the requested element set.

        The returned entries are deduplicated by entry_id and ready to be passed to pymatgen's PhaseDiagram.

        Args:
            elements: The chemical element space of interest (e.g., candidate elements).

        Returns:
            List of ComputedEntry objects.

        Raises:
            FileNotFoundError: If no cached files covering the requested element space are found.
        """
        target_elements = {Element(str(el).strip()).symbol for el in elements if el}
        if not target_elements:
            return []

        canonical_target = self.get_canonical_chemsys(target_elements)
        exact_cache = self.get_cache_path(canonical_target)

        # Fast path: exact cache file exists
        if exact_cache.is_file() and exact_cache.stat().st_size > 0:
            entries: list[ComputedEntry] = loadfn(str(exact_cache))
            return entries

        # Search across all existing cache files in cache_dir
        if not self.cache_dir.is_dir():
            raise FileNotFoundError(f"Cache directory does not exist: {self.cache_dir}")

        candidate_files = []
        for p in self.cache_dir.iterdir():
            if (p.name.endswith(".json.gz") or p.name.endswith(".json")) and p.stat().st_size > 0:
                raw_stem = p.name
                for ext in [".json.gz", ".json"]:
                    if raw_stem.endswith(ext):
                        raw_stem = raw_stem[: -len(ext)]
                        break
                try:
                    cached_els = set(raw_stem.split("-"))
                    # If this cached file has any element in common or contains target elements
                    if cached_els & target_elements:
                        candidate_files.append((p, cached_els))
                except Exception:
                    continue

        if not candidate_files:
            raise FileNotFoundError(
                f"No cached reference data found in '{self.cache_dir}' covering elements: {sorted(target_elements)}. "
                f"Run MPReferenceCache.update_cache_from_element_spaces() first."
            )

        merged_entries: dict[str, ComputedEntry] = {}
        for file_path, _ in candidate_files:
            try:
                entries_in_file: list[ComputedEntry] = loadfn(str(file_path))
                for entry in entries_in_file:
                    entry_els = {el.symbol for el in entry.composition.elements}
                    if entry_els.issubset(target_elements):
                        merged_entries[str(entry.entry_id)] = entry
            except Exception as err:
                logger.warning(f"Error reading cache file {file_path}: {err}")

        if not merged_entries:
            raise ValueError(
                f"No competing reference phases found in cache for elements: {sorted(target_elements)}."
            )

        return list(merged_entries.values())
