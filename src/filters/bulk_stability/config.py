"""Configuration module for Materials Project caching service.

Loads API keys and defines rate-limiting, retry, and caching constants.
"""

from __future__ import annotations

import os
from pathlib import Path

# Attempt to load .env file if python-dotenv is installed
try:
    from dotenv import load_dotenv

    # Search for .env in current directory or project root
    env_path = Path(".env")
    if not env_path.is_file():
        env_path = Path(__file__).resolve().parent.parent.parent / ".env"
    if env_path.is_file():
        load_dotenv(dotenv_path=env_path)
    else:
        load_dotenv()
except ImportError:
    pass

# Materials Project API Key
MP_API_KEY: str | None = os.environ.get("MP_API_KEY")

# Query and rate-limiting constants as specified
MAX_RETRIES: int = 5
BASE_RETRY_DELAY: float = 2.0  # seconds
REQUEST_DELAY: float = 1.0  # seconds delay between distinct queries
CACHE_DIR: str = "data/mp_cache"
DEFAULT_MAX_E_ABOVE_HULL: float = 0.10  # eV/atom


def get_api_key(explicit_key: str | None = None) -> str:
    """Retrieve Materials Project API key or raise an informative error.

    Args:
        explicit_key: Explicitly provided API key.

    Returns:
        Valid API key string.

    Raises:
        ValueError: If no API key is provided and MP_API_KEY is not set.
    """
    key = explicit_key or os.environ.get("MP_API_KEY") or MP_API_KEY
    if not key:
        raise ValueError(
            "Materials Project API key is required. Set MP_API_KEY environment variable "
            "in your environment or .env file, or pass api_key explicitly."
        )
    return key.strip()
