"""Filter 1: Thermodynamic Bulk Stability (Relaxation + Convex Hull Evaluation)."""

from .config import (
    BASE_RETRY_DELAY,
    CACHE_DIR,
    DEFAULT_MAX_E_ABOVE_HULL,
    MAX_RETRIES,
    REQUEST_DELAY,
    get_api_key,
)

# MP querying cache service (active in .venv-downloader)
try:
    from .mp_cache import MPReferenceCache, find_maximal_systems
except ImportError:
    MPReferenceCache = None
    find_maximal_systems = None

# ML relaxation requires ASE and MACE-MP (active in .venv)
try:
    from .relaxer import relax_crystal
except ImportError:
    relax_crystal = None

# Convex hull evaluation requires pymatgen
try:
    from .hull import evaluate_bulk_stability
except ImportError:
    evaluate_bulk_stability = None

__all__ = [
    "MPReferenceCache",
    "find_maximal_systems",
    "relax_crystal",
    "evaluate_bulk_stability",
    "get_api_key",
    "MAX_RETRIES",
    "BASE_RETRY_DELAY",
    "REQUEST_DELAY",
    "CACHE_DIR",
    "DEFAULT_MAX_E_ABOVE_HULL",
]
