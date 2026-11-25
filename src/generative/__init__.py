"""Generative crystal structure design module (Stage 0).

Integrates MatterGen for de novo synthesis of complex transition metal oxides
for acidic Oxygen Evolution Reaction (OER) catalyst discovery.
"""

from src.generative.config import GenerativePipelineConfig
from src.generative.validator import CrystalValidator

__all__ = ["GenerativePipelineConfig", "CrystalValidator"]
