Here is a complete, self-contained specification file (`mp_reference_downloader_spec.md`) designed specifically for your coding agent to implement directly in your project directory. It incorporates batching, rate-limit throttling, field projection to minimize payload size, and local serialization.

***

# `mp_reference_downloader_spec.md`

```markdown
# Specification: Materials Project Reference Downloader & Caching Service

## 1. Overview
The goal of this module is to build a robust, rate-limited caching service that queries the Materials Project (MP) via `mp-api` for all thermodynamic competing reference compounds within a specified chemical space. 

The downloaded reference entries (`ComputedStructureEntry` / `ComputedEntry`) will be used to construct local convex hulls and compute the energy above hull (\\(E_{\text{hull}}\\)) for both existing Materials Project candidate materials and artificially generated crystal structures (e.g., from CIF files).

---

## 2. Key Constraints & Requirements

1. **Payload & Memory Efficiency:**
   - Materials Project API responses can be large. Do **not** request raw structures or heavy trajectories unless strictly necessary.
   - Filter down the requested entries: only download entries relevant to phase diagrams (e.g., either stable ground states with `is_stable=True` or near-hull polymorphs within \\(\Delta E_{\text{hull}} \le 0.1\text{ eV/atom}\\)).
   - Limit field projections to required fields: `entry_id`, `composition`, `energy`, `energy_per_atom`, `is_stable`, `energy_above_hull`, `data`.
2. **API Rate Limiting & Throttling:**
   - MP API enforces strict request rate limits and timeout thresholds.
   - Batch queries across chemical systems, implement exponential backoff on HTTP `429`/`5xx` errors, and insert configurable delays (`time.sleep(1.0)`) between requests.
3. **Powerset Chemical Subsystems:**
   - For an \\(N\\)-element material (e.g., a multi-metal oxide \\(M_1-M_2-M_3-M_4-\text{O}\\)), the convex hull requires all reference compounds formed by any combination of those elements (unary, binary, ternary, quaternary, and quinary sub-systems).
   - Use `MPRester.get_entries_in_chemsys(...)` or direct `summary.search(chemsys=...)` queries, passing the full element set to retrieve all sub-chemical systems in a single call.
4. **Local Persistence:**
   - Store retrieved entries in a structured local cache format (e.g., compressed JSON via `monty.serialization.dumpfn(..., compress=True)` or SQLite/Pickle) to prevent redundant network calls across multiple runs.

---

## 3. Directory Layout to Implement

```text
src/
└── bulk_stability/
    ├── __init__.py
    ├── mp_cache.py          # Core downloader and cache management
    ├── entry_extractor.py   # Helpers to parse element sets from CSV and CIFs
    └── config.py            # API key loading and query parameters
tests/
    └── test_mp_cache.py     # Unit tests with mocked/small MP queries
```

---

## 4. Implementation Steps for the Agent

### Step 1: Create `src/bulk_stability/config.py`
- Read `MP_API_KEY` from the system environment variable `MP_API_KEY`.
- Define default constants:
  - `MAX_RETRIES = 5`
  - `BASE_RETRY_DELAY = 2.0` (seconds)
  - `REQUEST_DELAY = 1.0` (delay between successive chemsys queries)
  - `CACHE_DIR = "data/mp_cache"`

### Step 2: Create `src/bulk_stability/entry_extractor.py`
Implement input parsers that output a normalized, sorted `Set[str]` of chemical element symbols:
1. `from_formula(formula: str) -> Set[str]`: Parse string formulas using `pymatgen.core.Composition(formula).elements`.
2. `from_cif(cif_path: Union[str, Path]) -> Set[str]`: Load structure using `pymatgen.core.Structure.from_file(cif_path)` and extract element symbols.
3. `from_csv(csv_path: Union[str, Path], formula_col="formula", elements_col=None) -> List[Set[str]]`: Extract element sets for all rows in a candidate CSV file.

### Step 3: Create `src/bulk_stability/mp_cache.py`
Implement the main class `MPReferenceCache`:

#### Class Signature & Responsibilities:
```python
class MPReferenceCache:
    def __init__(self, cache_dir: str = "data/mp_cache", api_key: Optional[str] = None):
        """Initializes the cache directory and MPRester connection."""
        ...

    def get_canonical_chemsys(self, elements: Iterable[str]) -> str:
        """Returns a sorted hyphen-delimited chemical system string (e.g., 'Co-Fe-La-O-Sr')."""
        ...

    def has_chemsys(self, chemsys: str) -> bool:
        """Checks if all entries for the chemical system are already cached locally."""
        ...

    def fetch_chemsys_entries(self, elements: Iterable[str], stable_only: bool = True) -> List[ComputedEntry]:
        """
        Queries MPRester for all entries within the sub-space of the given elements.
        Uses exponential backoff for handling rate limits (429) or transient 5xx errors.
        """
        ...

    def update_cache_from_element_spaces(self, element_spaces: List[Set[str]]) -> None:
        """
        Given a list of element sets (e.g. from the coworker's CSV):
        1. Reduce to unique maximal chemical systems (subsume smaller systems if a superset is already present).
        2. Check local disk cache; skip systems already present.
        3. Sequentially query remaining systems with rate-limiting pauses.
        4. Save individual cache files per chemical system (e.g., 'data/mp_cache/Co-Fe-La-O-Sr.json.gz').
        """
        ...

    def load_relevant_entries(self, elements: Iterable[str]) -> List[ComputedEntry]:
        """
        Loads all cached entries that are strict subsets of the requested element set,
        ready to be passed to pymatgen's PhaseDiagram.
        """
        ...
```

#### Detailed Query & Backoff Logic:
- Call `mpr.get_entries_in_chemsys(elements, additional_criteria={"is_stable": True})`.
- Wrap the query inside a retry loop with exponential backoff:
  ```python
  import time
  from mp_api.client import MPRester
  
  for attempt in range(MAX_RETRIES):
      try:
          with MPRester(self.api_key) as mpr:
              entries = mpr.get_entries_in_chemsys(list(elements), additional_criteria={"is_stable": stable_only})
          break
      except Exception as err:
          if attempt == MAX_RETRIES - 1:
              raise err
          sleep_time = BASE_RETRY_DELAY * (2 ** attempt)
          time.sleep(sleep_time)
  time.sleep(REQUEST_DELAY)  # Respect rate limit between distinct queries
  ```
- Use `monty.serialization.dumpfn(entries, file_path)` to serialize cleanly with Pymatgen compatibility.

---

## 5. Verification & Acceptance Criteria

1. **CLI / Script Test Execution:**
   Provide a runnable verification script `scripts/run_cache_update.py` that takes a test CSV or list of formulas (e.g., `["LaCoO3", "SrCoO3", "La0.5Sr0.5CoO3"]`), runs the cache update, and verifies:
   - Only the maximal system `Co-La-O-Sr` is queried.
   - The file `data/mp_cache/Co-La-O-Sr.json.gz` is created.
   - Running the script a second time executes instantly with zero network requests.
2. **Error Resilience:**
   Verify that network interruptions or invalid chemical symbols raise clear, handled exceptions without leaving corrupt or partial cache files.
```

***

### Suggested Next Step
Would you like me to also write an instruction specification for the subsequent module—the **Phase Diagram & \\(E_{\text{hull}}\\) Calculation Engine** that takes these cached files and applies Pymatgen compatibility corrections to your MACE relaxation outputs?