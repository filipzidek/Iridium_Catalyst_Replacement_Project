"""Configuration module for Filter 2: Electrochemical Acid Stability."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path

# Load .env file if available
try:
    from dotenv import load_dotenv

    env_path = Path(".env")
    if not env_path.is_file():
        env_path = Path(__file__).resolve().parent.parent.parent / ".env"
    if env_path.is_file():
        load_dotenv(dotenv_path=env_path)
    else:
        load_dotenv()
except ImportError:
    pass

MP_API_KEY: str | None = os.environ.get("MP_API_KEY")


@dataclass(frozen=True)
class GridConfig:
    """Pourbaix evaluation grid parameters in pH and potential (vs RHE)."""

    ph_min: float = 0.0
    ph_max: float = 3.0
    ph_step: float = 0.25
    potential_rhe_min: float = 1.23
    potential_rhe_max: float = 2.00
    potential_step: float = 0.05

    def validate(self) -> None:
        if self.ph_step <= 0 or self.potential_step <= 0:
            raise ValueError("Grid steps must be positive.")
        if self.ph_min > self.ph_max or self.potential_rhe_min > self.potential_rhe_max:
            raise ValueError("Grid minimum cannot exceed maximum.")

    @staticmethod
    def _axis(start: float, stop: float, step: float) -> list[float]:
        count = int(round((stop - start) / step))
        values = [round(start + i * step, 10) for i in range(count + 1)]
        if not values or values[-1] < stop - 1e-9:
            values.append(stop)
        return values

    def points(self):
        """Yield tuples of (pH, potential_RHE, potential_SHE)."""
        from .pourbaix import rhe_to_she

        self.validate()
        for ph in self._axis(self.ph_min, self.ph_max, self.ph_step):
            for rhe in self._axis(
                self.potential_rhe_min, self.potential_rhe_max, self.potential_step
            ):
                yield ph, rhe, rhe_to_she(rhe, ph)


@dataclass
class AcidFilterConfig:
    """Configuration for Acid Stability Filter evaluation."""

    grid: GridConfig = field(default_factory=GridConfig)
    ion_concentration_M: float = 1e-6
    filter_solids: bool = True
    # Threshold for delta_G_pbx (eV/atom) to pass. 0.0 means strictly thermodynamically stable;
    # 0.10 eV/atom is standard metastability allowance under electrochemical conditions.
    stability_threshold_ev_per_atom: float = 0.10
    cache_dir: str = "data/mp_cache/pourbaix"
    api_key: str | None = None

    def get_api_key(self) -> str:
        key = self.api_key or os.environ.get("MP_API_KEY") or MP_API_KEY
        if not key:
            raise ValueError(
                "Materials Project API key is required. Set MP_API_KEY environment variable "
                "in your environment or .env file, or pass api_key explicitly."
            )
        return key.strip()
