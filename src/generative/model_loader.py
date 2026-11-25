"""Checkpoint management and model loading utilities for MatterGen."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional
import torch

from src.generative.config import ModelConfig

logger = logging.getLogger("generative.model_loader")


class ModelLoader:
    """Manages MatterGen checkpoint downloading, caching, and model instantiation."""

    @staticmethod
    def resolve_device(requested_device: str = "cuda") -> torch.device:
        """Determines computation device with automatic CUDA availability check."""
        if requested_device.lower() == "cuda" and torch.cuda.is_available():
            device = torch.device("cuda")
            logger.info(f"Using NVIDIA GPU: {torch.cuda.get_device_name(0)}")
        else:
            device = torch.device("cpu")
            logger.info("Using CPU for generation.")
        return device

    @classmethod
    def get_checkpoint_dir(cls, config: ModelConfig) -> Path:
        """Ensures local checkpoint cache directory exists."""
        config.cache_dir.mkdir(parents=True, exist_ok=True)
        return config.cache_dir

    @classmethod
    def load_mattergen_model(cls, config: ModelConfig) -> Any:
        """Loads a pre-trained MatterGen generative model.

        Supports:
        - 'chemical_system'
        - 'chemical_system_energy_above_hull'
        - 'mattergen_base'

        Raises:
            ImportError: If mattergen is not installed.
        """
        try:
            import mattergen
        except ImportError as err:
            raise ImportError(
                "MatterGen is not installed. Please install it in the generative environment:\n"
                "  pip install mattergen\n"
                "or from source:\n"
                "  git clone https://github.com/microsoft/mattergen.git\n"
                "  pip install -e ./mattergen"
            ) from err

        device = cls.resolve_device(config.device)
        logger.info(f"Instantiating MatterGen model [{config.pretrained_name}] on {device}...")

        # MatterGen common eval utility to load pre-trained model by tag or path
        try:
            from mattergen.common.utils.eval_utils import load_model_from_checkpoint
            # Check if there is a local checkpoint file or load by pre-trained name
            model = load_model_from_checkpoint(config.pretrained_name, device=device)
            model.eval()
            return model
        except Exception as e:
            logger.warning(
                f"Direct checkpoint load via eval_utils encountered: {e}. "
                f"Falling back to high-level generator or CLI invocation."
            )
            return None
