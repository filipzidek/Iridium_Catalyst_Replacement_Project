"""Relaxation of a 3D crystal structure using MACE-MP via ASE.

Input:  Path to an input CIF file (e.g., cifs/mp-825.cif or generated crystal).
Output: Relaxed CIF saved to results/relaxed_cifs/ and printed energy/forces.
"""

import argparse
import sys
import json
import time
from pathlib import Path

import numpy as np
from ase.io import read, write
from ase.filters import FrechetCellFilter
from ase.optimize import FIRE
import torch

# Import MACE calculator helper
try:
    from mace.calculators import mace_mp
except ImportError:
    print("Error: mace-torch is not installed. Run: pip install mace-torch", file=sys.stderr)
    sys.exit(1)


def relax_crystal(
    cif_path: str,
    output_dir: str = "results/01_bulk_stability/relaxed_cifs",
    model_size: str = "medium",
    model_path: str = None,
    fmax: float = 0.05,
    max_steps: int = 200,
    device: str = None,
):
    """Loads a crystal structure from CIF, attaches MACE-MP, and relaxes it."""
    input_file = Path(cif_path)
    if not input_file.exists():
        print(f"Error: File '{input_file}' does not exist.", file=sys.stderr)
        sys.exit(1)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # 1. Read input structure into an ASE Atoms object
    print(f"--- [1/4] Reading structure: {input_file.name} ---")
    atoms = read(str(input_file))
    formula = atoms.get_chemical_formula()
    n_atoms = len(atoms)
    print(f"Chemical formula: {formula} ({n_atoms} atoms)")

    # 2. Select compute device (CPU or CUDA)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Execution device: {device.upper()}")

    # 3. Load MACE-MP Calculator
    print(f"--- [2/4] Loading MACE-MP calculator ---")
    if model_path:
        # Load from a local checkpoint file (e.g. checkpoints/mace-mp-0.model)
        from mace.calculators import MACECalculator
        calc = MACECalculator(
            model_paths=model_path,
            device=device,
            default_dtype="float32" if device == "cuda" else "float64",
        )
        print(f"Loaded checkpoint from: {model_path}")
    else:
        # Automatically downloads and caches standard MACE-MP weights ('small', 'medium', or 'large')
        calc = mace_mp(
            model=model_size,
            device=device,
            default_dtype="float32" if device == "cuda" else "float64",
        )
        print(f"Loaded pre-trained MACE-MP ({model_size}) model.")

    atoms.calc = calc

    # 4. Set up Variable-Cell Relaxation (FrechetCellFilter + FIRE)
    # FrechetCellFilter allows cell parameters (a, b, c, angles) AND atomic positions to relax
    filtered_atoms = FrechetCellFilter(atoms)
    optimizer = FIRE(filtered_atoms, logfile=None)

    print(f"--- [3/4] Optimizing geometry (FIRE optimizer, fmax={fmax} eV/Å) ---")
    t0 = time.time()
    converged = optimizer.run(fmax=fmax, steps=max_steps)
    wall_time = round(time.time() - t0, 3)

    # 5. Extract Final Energy and Residual Forces
    energy_total_ev = float(atoms.get_potential_energy())
    energy_per_atom_ev = energy_total_ev / n_atoms
    forces = atoms.get_forces()
    max_residual_force = float(np.linalg.norm(forces, axis=1).max())

    # 6. Save the relaxed structure
    stem_name = input_file.stem
    relaxed_cif_path = out_path / f"{stem_name}_relaxed.cif"
    metadata_json_path = out_path / f"{stem_name}_relaxed_meta.json"

    write(str(relaxed_cif_path), atoms)

    result_data = {
        "material_id": stem_name,
        "formula": formula,
        "n_atoms": n_atoms,
        "converged": bool(converged),
        "wall_time_s": wall_time,
        "energy_total_ev": round(energy_total_ev, 6),
        "energy_per_atom_ev": round(energy_per_atom_ev, 6),
        "max_force_ev_a": round(max_residual_force, 6),
        "fmax_target": fmax,
        "model_used": f"MACE-MP ({model_size})",
        "relaxed_cif": str(relaxed_cif_path.resolve()),
    }

    with open(metadata_json_path, "w", encoding="utf-8") as f:
        json.dump(result_data, f, indent=2)

    # 7. Print summary metrics
    print(f"--- [4/4] Relaxation Complete ---")
    print(f"  Convergence status:   {'CONVERGED' if converged else 'FAILED TO CONVERGE (step limit reached)'}")
    print(f"  Wall time:            {wall_time} s")
    print(f"  Total Energy (E_tot): {energy_total_ev:.6f} eV")
    print(f"  Energy per atom:      {energy_per_atom_ev:.6f} eV/atom")
    print(f"  Max residual force:   {max_residual_force:.6f} eV/Å (target: < {fmax} eV/Å)")
    print(f"  Relaxed CIF written:  {relaxed_cif_path.resolve()}\n")
    print(f"  Metadata JSON saved:  {metadata_json_path.resolve()}\n")

    return result_data


def main():
    parser = argparse.ArgumentParser(description="Relax a crystal structure using MACE-MP.")
    parser.add_argument("cif", type=str, help="Path to input .cif file")
    parser.add_argument("--outdir", type=str, default="results/01_bulk_stability/relaxed_cifs", help="Output directory")
    parser.add_argument("--model-size", choices=["small", "medium", "large"], default="medium")
    parser.add_argument("--model-path", type=str, default=None, help="Path to a local .model file")
    parser.add_argument("--fmax", type=float, default=0.05, help="Force convergence cutoff (eV/Å)")
    parser.add_argument("--steps", type=int, default=200, help="Max relaxation steps")
    parser.add_argument("--device", type=str, default=None, help="'cpu' or 'cuda'")
    args = parser.parse_args()

    relax_crystal(
        cif_path=args.cif,
        output_dir=args.outdir,
        model_size=args.model_size,
        model_path=args.model_path,
        fmax=args.fmax,
        max_steps=args.steps,
        device=args.device,
    )


if __name__ == "__main__":
    main()