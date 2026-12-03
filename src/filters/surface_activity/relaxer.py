"""Geometry relaxation engine for slabs, adsorbate-slabs, and gas references (MACE-MP & FAIRChem UMA)."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import logging
from pathlib import Path
import time
from typing import Any, Optional

from ase import Atoms
from ase.build import molecule
from ase.constraints import FixAtoms
from ase.filters import FrechetCellFilter
from ase.optimize import FIRE
import numpy as np
import torch

from .config import CHEConfig, RelaxationConfig

logger = logging.getLogger("surface_activity")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_mace_calculator(
    model_size: str = "medium",
    model_path: Optional[str] = None,
    device: Optional[str] = None,
    default_dtype: Optional[str] = None,
):
    """Load MACE-MP or custom MACE calculator (backward-compatible helper)."""
    cfg = RelaxationConfig(
        backend="mace",
        model_size=model_size,
        model_path=model_path,
        device=device,
        default_dtype=default_dtype,
    )
    calc, _ = load_calculator(cfg)
    return calc


def load_calculator(config: Optional[RelaxationConfig] = None) -> tuple[Any, dict[str, Any]]:
    """Load an MLIP calculator ('mace' or 'fairchem') and return (calc, provenance)."""
    cfg = config or RelaxationConfig()
    backend = (cfg.backend or "mace").strip().lower()
    dev = cfg.device or ("cuda" if torch.cuda.is_available() else "cpu")

    if backend == "mace":
        dtype = cfg.default_dtype or ("float32" if dev == "cuda" else "float64")
        pkg_ver = importlib.metadata.version("mace-torch")
        if cfg.model_path:
            from mace.calculators import MACECalculator

            ckpt = Path(cfg.model_path).expanduser().resolve()
            if not ckpt.is_file():
                raise FileNotFoundError(f"MACE checkpoint not found: {ckpt}")
            calc = MACECalculator(model_paths=str(ckpt), device=dev, default_dtype=dtype)
            prov = {
                "backend": "mace",
                "model": ckpt.name,
                "checkpoint": str(ckpt),
                "checkpoint_sha256": _sha256_file(ckpt),
                "device": dev,
                "dtype": dtype,
                "package_version": pkg_ver,
            }
            logger.info(f"Loaded custom MACE checkpoint: {ckpt.name} ({dev.upper()}, {dtype})")
        else:
            from mace.calculators import mace_mp

            calc = mace_mp(model=cfg.model_size, device=dev, default_dtype=dtype)
            prov = {
                "backend": "mace",
                "model": f"mace-mp-{cfg.model_size}",
                "model_size": cfg.model_size,
                "device": dev,
                "dtype": dtype,
                "package_version": pkg_ver,
            }
            logger.info(f"Loaded MACE-MP ({cfg.model_size}) ({dev.upper()}, {dtype})")
        return calc, prov

    if backend == "fairchem":
        try:
            from fairchem.core import FAIRChemCalculator, pretrained_mlip
        except ImportError as exc:
            raise ImportError(
                "FAIRChem backend requested, but 'fairchem-core' is not installed in this environment. "
                "Install fairchem-core in a compatible venv and authenticate with Hugging Face for UMA models."
            ) from exc

        model_name = cfg.fairchem_model or "uma-s-1p2p1"
        task_name = cfg.fairchem_task or "oc22"
        inf_settings = cfg.fairchem_inference_settings or "batch"
        if inf_settings == "default" and dev == "cuda":
            try:
                import triton  # noqa: F401
            except ImportError:
                logger.info("Triton not available on CUDA; using fairchem inference_settings='batch' (compile=False).")
                inf_settings = "batch"
        predictor = pretrained_mlip.get_predict_unit(
            model_name,
            device=dev,
            inference_settings=inf_settings,
        )
        calc = FAIRChemCalculator(predictor, task_name=task_name)
        prov = {
            "backend": "fairchem",
            "model": model_name,
            "task": task_name,
            "inference_settings": inf_settings,
            "device": dev,
            "package_version": importlib.metadata.version("fairchem-core"),
        }
        logger.info(
            f"Loaded FAIRChem ({model_name}, task={task_name}, settings={inf_settings}) ({dev.upper()})"
        )
        return calc, prov

    raise ValueError(f"Unsupported relaxation backend {cfg.backend!r}. Expected 'mace' or 'fairchem'.")


def relax_bulk_atoms(
    atoms: Atoms,
    config: Optional[RelaxationConfig] = None,
    calc=None,
) -> dict[str, Any]:
    """Variable-cell relaxation for unrelaxed bulk crystals before slab cleavage."""
    cfg = config or RelaxationConfig()
    if calc is None:
        calc, _ = load_calculator(cfg)

    work = atoms.copy()
    work.calc = calc
    filtered = FrechetCellFilter(work)
    opt = FIRE(filtered, logfile=None)
    t0 = time.perf_counter()
    converged = bool(opt.run(fmax=cfg.fmax_eV_A, steps=cfg.max_steps))
    wall_time = round(time.perf_counter() - t0, 3)

    energy_tot = float(work.get_potential_energy())
    forces = work.get_forces()
    max_f = float(np.linalg.norm(forces, axis=1).max())
    return {
        "atoms": work,
        "converged": converged,
        "energy_eV": round(energy_tot, 6),
        "max_force_eV_A": round(max_f, 5),
        "steps": opt.nsteps,
        "wall_time_s": wall_time,
    }


def relax_slab_or_adsorbate(
    atoms: Atoms,
    config: Optional[RelaxationConfig] = None,
    calc=None,
    n_slab_atoms: Optional[int] = None,
    logfile: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Relax slab or adsorbate-slab structure with fixed bottom substrate layers.

    Args:
        atoms: ASE Atoms object.
        config: RelaxationConfig parameters.
        calc: Optional pre-loaded MLIP calculator.
        n_slab_atoms: Number of substrate slab atoms; only indices < n_slab_atoms can be frozen.
        logfile: Optional path to write ASE FIRE optimizer log.

    Returns:
        Dict with relaxed atoms, convergence status, total energy, max force, and runtime.
    """
    cfg = config or RelaxationConfig()
    if calc is None:
        calc, _ = load_calculator(cfg)

    work = atoms.copy()
    slab_limit = n_slab_atoms if n_slab_atoms is not None else len(work)
    slab_z = work.positions[:slab_limit, 2]

    if len(slab_z) > 0:
        z_min, z_max = float(slab_z.min()), float(slab_z.max())
        z_span = z_max - z_min
        if z_span > 1e-4 and cfg.fix_bottom_fraction > 0.0:
            cutoff = z_min + cfg.fix_bottom_fraction * z_span
            mask = np.zeros(len(work), dtype=bool)
            mask[:slab_limit] = slab_z <= cutoff
            if not np.all(mask[:slab_limit]):
                work.set_constraint(FixAtoms(mask=mask))
                logger.debug(
                    f"Fixed {int(np.sum(mask))}/{len(work)} slab atoms below z={cutoff:.2f} A"
                )

    work.calc = calc
    log_target = str(logfile) if logfile is not None else None
    if logfile is not None:
        Path(logfile).parent.mkdir(parents=True, exist_ok=True)

    opt = FIRE(work, logfile=log_target)
    t0 = time.perf_counter()
    converged = bool(opt.run(fmax=cfg.fmax_eV_A, steps=cfg.max_steps))
    wall_time = round(time.perf_counter() - t0, 3)

    energy_tot = float(work.get_potential_energy())
    forces = work.get_forces()
    max_f = float(np.linalg.norm(forces, axis=1).max())

    return {
        "atoms": work,
        "converged": converged,
        "energy_eV": round(energy_tot, 6),
        "max_force_eV_A": round(max_f, 5),
        "steps": opt.nsteps,
        "wall_time_s": wall_time,
    }


def _provenance_cache_key(provenance: dict[str, Any], box_size_A: float, gas_fmax: float) -> str:
    payload = {
        "backend": provenance.get("backend"),
        "model": provenance.get("model"),
        "task": provenance.get("task"),
        "checkpoint_sha256": provenance.get("checkpoint_sha256"),
        "dtype": provenance.get("dtype"),
        "box_size_A": round(float(box_size_A), 3),
        "gas_fmax": round(float(gas_fmax), 5),
    }
    raw = json.dumps(payload, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def compute_or_load_gas_references(
    calc: Any,
    provenance: dict[str, Any],
    che_config: Optional[CHEConfig] = None,
    cache_path: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Compute (or load cached) H2O and H2 vacuum reference energies using the active calculator."""
    cfg = che_config or CHEConfig()
    if cfg.explicit_h2o_energy_eV is not None and cfg.explicit_h2_energy_eV is not None:
        return {
            "H2O": float(cfg.explicit_h2o_energy_eV),
            "H2": float(cfg.explicit_h2_energy_eV),
            "source": "explicit_config",
        }

    resolved_cache = Path(cache_path or cfg.gas_cache_path or "results/03_surface_activity/gas_references_cache.json")
    cache_key = _provenance_cache_key(provenance, cfg.gas_box_size_A, cfg.gas_fmax_eV_A)

    cache_data: dict[str, Any] = {}
    if resolved_cache.is_file():
        try:
            cache_data = json.loads(resolved_cache.read_text(encoding="utf-8"))
            if cache_key in cache_data:
                entry = cache_data[cache_key]
                logger.info(
                    f"Loaded cached gas references [{cache_key}]: H2O={entry['H2O']:.4f} eV, H2={entry['H2']:.4f} eV"
                )
                return {**entry, "source": f"cache:{resolved_cache}"}
        except Exception as e:
            logger.warning(f"Could not read gas reference cache {resolved_cache}: {e}")

    energies: dict[str, float] = {}
    for formula in ("H2O", "H2"):
        mol = molecule(formula)
        mol.set_cell([cfg.gas_box_size_A, cfg.gas_box_size_A, cfg.gas_box_size_A])
        mol.set_pbc([True, True, True])
        mol.center()
        mol.calc = calc
        opt = FIRE(mol, logfile=None)
        conv = bool(opt.run(fmax=cfg.gas_fmax_eV_A, steps=200))
        e_mol = float(mol.get_potential_energy())
        if not conv:
            logger.warning(f"Gas reference {formula} did not fully converge within 200 steps (E={e_mol:.4f} eV)")
        energies[formula] = round(e_mol, 6)

    record = {
        "H2O": energies["H2O"],
        "H2": energies["H2"],
        "provenance": provenance,
        "box_size_A": cfg.gas_box_size_A,
        "gas_fmax_eV_A": cfg.gas_fmax_eV_A,
    }
    cache_data[cache_key] = record
    try:
        resolved_cache.parent.mkdir(parents=True, exist_ok=True)
        resolved_cache.write_text(json.dumps(cache_data, indent=2) + "\n", encoding="utf-8")
    except Exception as e:
        logger.warning(f"Failed to write gas reference cache {resolved_cache}: {e}")

    logger.info(
        f"Computed gas references [{cache_key}]: H2O={record['H2O']:.4f} eV, H2={record['H2']:.4f} eV"
    )
    return {**record, "source": "computed"}
