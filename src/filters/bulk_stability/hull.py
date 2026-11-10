"""Stage 1B: Offline Bulk Stability Evaluator (Convex Hull & Formation Energy).

Reads <material_id>_relaxed_meta.json and the relaxed CIF,
filters the local mp_thermo_refs.json cache, constructs the phase diagram,
and writes e_hull, delta_Hf, decomposition products, and bulk_pass back into the JSON.
"""

import argparse
import json
from pathlib import Path
import sys

from monty.serialization import loadfn
from pymatgen.analysis.compatibility import MaterialsProject2020Compatibility
from pymatgen.analysis.phase_diagram import PhaseDiagram
from pymatgen.core import Structure
from pymatgen.entries.computed_entries import ComputedStructureEntry


def evaluate_bulk_stability(
    meta_json_path: str,
    refs_cache_path: str = "data/mp_cache",
    e_hull_threshold: float = 0.05,  # eV/atom threshold for bulk stability
) -> dict:
    """Evaluates the thermodynamic stability of a relaxed crystal structure against
    a local Materials Project reference cache (file or directory).

    Args:
        meta_json_path: Path to the <id>_relaxed_meta.json file produced by
          relaxation.
        refs_cache_path: Path to the offline cache directory (e.g. data/mp_cache)
          or a single .json/.gz cache file.
        e_hull_threshold: Cutoff in eV/atom (default 0.05 eV/atom).

    Returns:
        Updated metadata dictionary.
    """
    meta_file = Path(meta_json_path)
    refs_file = Path(refs_cache_path)

    # Fallback if default data/mp_cache doesn't exist but legacy checkpoint does
    if not refs_file.exists() and Path("checkpoints/mp_thermo_refs.json").exists():
        refs_file = Path("checkpoints/mp_thermo_refs.json")

    if not meta_file.exists():
        raise FileNotFoundError(f"Metadata file not found: {meta_file}")
    if not refs_file.exists():
        raise FileNotFoundError(
            f"Reference database cache not found: {refs_file}"
        )

    # 1. Load relaxed metadata
    with open(meta_file, "r", encoding="utf-8") as f:
        meta_data = json.load(f)

    relaxed_cif = meta_data.get("relaxed_cif")
    energy_total_ev = meta_data.get("energy_total_ev")

    if relaxed_cif is None or energy_total_ev is None:
        raise ValueError(
            f"{meta_file.name} is missing 'relaxed_cif' or 'energy_total_ev'."
        )

    # 2. Parse crystal structure to obtain precise composition & elements
    struct = Structure.from_file(relaxed_cif)
    comp = struct.composition 
    candidate_elements = {el.symbol for el in comp.elements}
    mock_parameters = {
        "run_type": "GGA",  # Standard PBE functional
        "is_hubbard": False,  # Non-Hubbard (or standard GGA)
        "potcar_spec": [
            {"titel": f"PAW_PBE {el.symbol}", "hash": None}
            for el in struct.composition.elements
        ],
    }

    print(f"--- Evaluating Bulk Stability: {meta_data.get('material_id')} ---")
    print(
        f"Composition: {comp.reduced_formula} | Elements: {sorted(list(candidate_elements))}"
    )
    print(f"Total ML Energy: {energy_total_ev:.6f} eV")

    # 3. Load offline reference cache
    competing_entries = []
    if refs_file.is_dir():
        canonical_chemsys = "-".join(sorted(candidate_elements))
        exact_gz = refs_file / f"{canonical_chemsys}.json.gz"
        exact_json = refs_file / f"{canonical_chemsys}.json"

        if exact_gz.is_file():
            print(f"Loading reference entries from {exact_gz.name}...")
            competing_entries = loadfn(str(exact_gz))
        elif exact_json.is_file():
            print(f"Loading reference entries from {exact_json.name}...")
            competing_entries = loadfn(str(exact_json))
        else:
            # Search all cache files in directory for matching elements
            print(f"Scanning cache directory {refs_file} for matching references...")
            seen_ids = set()
            for p in sorted(refs_file.glob("*.json*")):
                if p.is_file() and p.stat().st_size > 0:
                    try:
                        entries_in_file = loadfn(str(p))
                        for entry in entries_in_file:
                            entry_elements = {el.symbol for el in entry.composition.elements}
                            if entry_elements.issubset(candidate_elements):
                                entry_id = str(entry.entry_id)
                                if entry_id not in seen_ids:
                                    seen_ids.add(entry_id)
                                    competing_entries.append(entry)
                    except Exception:
                        continue
    else:
        print(f"Loading reference entries from {refs_file.name}...")
        all_refs = loadfn(str(refs_file))
        for entry in all_refs:
            entry_elements = {el.symbol for el in entry.composition.elements}
            if entry_elements.issubset(candidate_elements):
                competing_entries.append(entry)

    if not competing_entries:
        raise ValueError(
            f"No competing reference phases found in {refs_file} "
            f"for chemical system {sorted(list(candidate_elements))}."
        )

    print(
        f"Identified {len(competing_entries)} relevant competing phases in this chemical space."
    )

    # 5. Create for the candidate and construct the Convex Hull

    raw_candidate = ComputedStructureEntry(
        structure=struct,
        energy=meta_data["energy_total_ev"],
        parameters=mock_parameters,
        entry_id=meta_data.get("material_id", "candidate"),
    )
    # Use check_potcar=False because ML potential energies lack VASP POTCAR files
    compat = MaterialsProject2020Compatibility(check_potcar=False)
    candidate_entry = compat.process_entry(raw_candidate)
    if candidate_entry is None:
        print(
            f"Warning: Candidate entry {raw_candidate.entry_id} was filtered out by compatibility scheme."
        )
        candidate_entry = raw_candidate

    # Construct PhaseDiagram combining competing references and the candidate
    pd = PhaseDiagram(competing_entries + [candidate_entry])

    # 6. Compute Thermodynamic Metrics
    e_hull = pd.get_e_above_hull(candidate_entry)
    e_form_per_atom = pd.get_form_energy_per_atom(candidate_entry)
    decomp_entries, _ = pd.get_decomp_and_e_above_hull(candidate_entry)

    decomp_summary = [
        f"{entry.composition.reduced_formula} ({entry.entry_id})"
        for entry in decomp_entries
    ]
    bulk_pass = bool(e_hull <= e_hull_threshold)

    # 7. Update metadata dictionary
    meta_data.update({
        "e_hull_ev_per_atom": round(float(e_hull), 5),
        "e_form_per_atom_ev": round(float(e_form_per_atom), 5),
        "decomposition_products": decomp_summary,
        "bulk_pass": bulk_pass,
        "bulk_stability_threshold_ev_per_atom": e_hull_threshold,
    })

    # 8. Write back into the same JSON file
    with open(meta_file, "w", encoding="utf-8") as f:
        json.dump(meta_data, f, indent=2)

    # 9. Summary Printout
    print("\n--- Results Written to Metadata ---")
    print(f"  Formation Energy (ΔHf): {e_form_per_atom:.4f} eV/atom")
    print(
        f"  Energy Above Hull:      {e_hull:.4f} eV/atom (Threshold: <="
        f" {e_hull_threshold} eV/atom)"
    )
    print(f"  Decomposition into:     {', '.join(decomp_summary)}")
    print(f"  Bulk Stability Status:  {'PASSED' if bulk_pass else 'FAILED'}\n")

    return meta_data


def main():
    parser = argparse.ArgumentParser(
        description="Calculate Energy Above Hull from relaxed metadata JSON."
    )
    parser.add_argument(
        "meta_json",
        type=str,
        help="Path to <id>_relaxed_meta.json file",
    )
    parser.add_argument(
        "--refs",
        type=str,
        default="data/mp_cache",
        help="Path to offline reference cache directory or JSON file (default: data/mp_cache)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.05,
        help="Energy above hull threshold (eV/atom)",
    )
    args = parser.parse_args()

    evaluate_bulk_stability(
        meta_json_path=args.meta_json,
        refs_cache_path=args.refs,
        e_hull_threshold=args.threshold,
    )


if __name__ == "__main__":
    main()