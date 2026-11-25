#!/usr/bin/env python3
"""Stage 0: De Novo Crystal Generation for Acidic OER Catalysts.

Generates candidate 3D periodic crystal structures (.cif) for target chemical
spaces (e.g., Ti-Mn-O, Ta-Co-O) using MatterGen diffusion models. Validated
crystals are placed directly into data/raw_cifs/generated/ for evaluation by
the downstream Bulk Stability Filter (scripts/02_run_bulk_filter.py).

Usage Examples:
    # 1. Generate 10 crystals for a specific system (e.g. Ti-Mn-O):
    python scripts/03_generate_crystals.py --chemsys Ti-Mn-O --num-samples 10

    # 2. Run across all default curated OER chemical spaces in configs/generative.yaml:
    python scripts/03_generate_crystals.py --num-samples 5

    # 3. Dry-run / smoke-test without heavy model weights:
    python scripts/03_generate_crystals.py --chemsys Ti-Mn-O --test-mock
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys
import time

# Ensure project root is in sys.path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.generative.config import GenerativePipelineConfig
from src.generative.model_loader import ModelLoader
from src.generative.sampler import CrystalSampler

logger = logging.getLogger("generate_crystals")


def setup_logger(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )


def main():
    parser = argparse.ArgumentParser(
        description="De Novo Crystal Structure Generation for Ir-Replacement Catalysts"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/generative.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--chemsys",
        type=str,
        default=None,
        help="Target chemical system (e.g. 'Ti-Mn-O', 'Ta-Co-O'). If omitted, runs all spaces in config.",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=10,
        help="Number of valid candidate crystals to generate per chemical space (or total if --random-spaces is set).",
    )
    parser.add_argument(
        "--total-samples",
        type=int,
        default=None,
        help="Total number of samples to generate across all chemical spaces (distributed randomly).",
    )
    parser.add_argument(
        "--random-spaces",
        action="store_true",
        help="Randomly distribute requested samples across available curated chemical spaces.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to save generated CIFs (defaults to data/raw_cifs/generated).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["cuda", "cpu"],
        help="Compute device override (cuda/cpu).",
    )
    parser.add_argument(
        "--test-mock",
        action="store_true",
        help="Generate synthetic physically-valid oxide crystals for fast smoke testing.",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable verbose debug logging.",
    )

    args = parser.parse_args()
    setup_logger(args.verbose)

    # 1. Load pipeline configuration
    config_path = Path(args.config)
    if not config_path.is_file():
        logger.error(f"Config file not found: {config_path}")
        sys.exit(1)

    cfg = GenerativePipelineConfig.from_yaml(config_path)

    # Apply CLI overrides
    if args.device:
        cfg.model.device = args.device
    if args.output_dir:
        cfg.output.output_dir = Path(args.output_dir)

    out_dir = cfg.output.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # 2. Determine target systems and sample distribution plan
    import random
    from collections import Counter

    target_systems = [args.chemsys] if args.chemsys else cfg.targets
    if not target_systems:
        target_systems = ["Ti-Mn-O"]

    total_target = args.total_samples or (args.num_samples if args.random_spaces else None)

    if total_target is not None:
        random.seed(cfg.sampling.seed or 42)
        chosen = random.choices(target_systems, k=total_target)
        counts = Counter(chosen)
        plan = [(csys, counts[csys]) for csys in target_systems if csys in counts]
        logger.info("==================================================================")
        logger.info("Stage 0: De Novo Crystal Generation (MatterGen)")
        logger.info(f"Mode:               Random Distribution ({total_target} total samples)")
        for csys, cnt in plan:
            logger.info(f"  - {csys:<15}: {cnt} sample(s)")
        logger.info(f"Output Directory:   {out_dir}")
        logger.info(f"Device:             {cfg.model.device.upper()}")
        logger.info("==================================================================")
    else:
        plan = [(csys, args.num_samples) for csys in target_systems]
        logger.info("==================================================================")
        logger.info("Stage 0: De Novo Crystal Generation (MatterGen)")
        logger.info(f"Target Systems:     {', '.join(target_systems)}")
        logger.info(f"Samples per System: {args.num_samples}")
        logger.info(f"Output Directory:   {out_dir}")
        logger.info(f"Device:             {cfg.model.device.upper()}")
        logger.info("==================================================================")

    # 3. Fast smoke test path
    if args.test_mock:
        logger.info("Running in --test-mock mode (generating synthetic test crystals)...")
        sampler = CrystalSampler(config=cfg)
        generated_files = []
        for chemsys, n_samples in plan:
            for _ in range(n_samples):
                cif_path = sampler.generate_synthetic_test_cif(chemsys, out_dir)
                generated_files.append(cif_path)

        logger.info(f"Successfully generated {len(generated_files)} synthetic test CIFs:")
        for f in generated_files:
            logger.info(f"  -> {f.name}")
        logger.info("\nNext step: evaluate them with MACE bulk stability filter:")
        logger.info(f"  .venv\\Scripts\\python scripts/02_run_bulk_filter.py --input-dir {out_dir}")
        return

    # 4. Standard generation path
    model = None
    try:
        model = ModelLoader.load_mattergen_model(cfg.model)
    except Exception as e:
        logger.warning(f"Could not load MatterGen model directly into memory: {e}")
        logger.info("CrystalSampler will invoke the mattergen-generate runner.")

    sampler = CrystalSampler(config=cfg, model=model)
    all_generated: list[Path] = []
    t0 = time.time()

    for chemsys, n_samples in plan:
        logger.info(f"\n--- Sampling Chemical System: {chemsys} ({n_samples} sample(s)) ---")
        try:
            cifs = sampler.sample_chemical_space(
                chemsys=chemsys,
                num_samples=n_samples,
                output_dir=out_dir,
            )
            all_generated.extend(cifs)
        except Exception as e:
            logger.error(f"Error sampling {chemsys}: {e}")

    elapsed = round(time.time() - t0, 2)
    logger.info("\n==================================================================")
    logger.info(f"Generation complete in {elapsed}s.")
    logger.info(f"Total valid CIFs produced: {len(all_generated)}")
    logger.info("==================================================================")

    if all_generated:
        logger.info("\nTo run the Bulk Thermodynamic Stability Filter on these crystals:")
        logger.info(f"  .venv\\Scripts\\python scripts/02_run_bulk_filter.py --input-dir {out_dir}\n")


if __name__ == "__main__":
    main()
