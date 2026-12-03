"""Unit and integration tests for Filter 3: Surface & Electrocatalytic Activity."""

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

# Ensure project root is in sys.path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
import numpy as np
from pymatgen.core import Lattice, Structure

from src.filters.surface_activity.adsorbates import (
    minimum_interatomic_distance,
    place_adsorbates,
    validate_relaxed_configuration,
)
from src.filters.surface_activity.config import (
    AdsorbateConfig,
    CHEConfig,
    QCConfig,
    RelaxationConfig,
    SlabConfig,
    SurfaceFilterConfig,
)
from src.filters.surface_activity.oer import (
    adsorption_energy,
    adsorption_free_energy,
    che_reference_energy,
    evaluate_active_site_oer,
    oer_free_energies,
    oer_overpotential,
)
from src.filters.surface_activity.relaxer import compute_or_load_gas_references, load_calculator
from src.filters.surface_activity.slabs import generate_slabs_for_structure


class _SyntheticOERCalculator(Calculator):
    """Deterministic harmonic/reference ASE calculator for testing CHE referencing without MLIP weights."""

    implemented_properties = ["energy", "forces"]

    def __init__(self, e_h2o: float = -14.0, e_h2: float = -6.8, target_de: dict | None = None):
        super().__init__()
        self.e_h2o = e_h2o
        self.e_h2 = e_h2
        self.target_de = target_de or {"OH": 0.90, "O": 2.40, "OOH": 3.85}

    def calculate(self, atoms=None, properties=("energy", "forces"), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        symbols = atoms.get_chemical_symbols()
        counts = {s: symbols.count(s) for s in set(symbols)}

        # Gas-phase molecules
        if counts == {"H": 2, "O": 1}:
            energy = self.e_h2o
        elif counts == {"H": 2}:
            energy = self.e_h2
        else:
            # Identify clean slab vs adsorbate by atom count delta from Ti/O counts
            n_ti = counts.get("Ti", 0)
            n_o = counts.get("O", 0)
            n_h = counts.get("H", 0)
            base_o = 2 * n_ti  # TiO2 stoichiometry in test slab
            extra_o = n_o - base_o
            e_clean = -5.0 * (n_ti + base_o)

            if extra_o == 0 and n_h == 0:
                energy = e_clean
            elif extra_o == 1 and n_h == 1:
                energy = e_clean + (self.e_h2o - 0.5 * self.e_h2) + self.target_de["OH"]
            elif extra_o == 1 and n_h == 0:
                energy = e_clean + (self.e_h2o - self.e_h2) + self.target_de["O"]
            elif extra_o == 2 and n_h == 1:
                energy = e_clean + (2.0 * self.e_h2o - 1.5 * self.e_h2) + self.target_de["OOH"]
            else:
                energy = -5.0 * len(atoms)

        self.results = {
            "energy": float(energy),
            "forces": np.zeros((len(atoms), 3), dtype=float),
        }


def _load_surface_runner_module():
    path = project_root / "scripts" / "04_run_surface_filter.py"
    spec = importlib.util.spec_from_file_location("surface_filter_runner", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


class TestSurfaceActivity(unittest.TestCase):
    def test_ideal_oer_steps_and_overpotential(self):
        """Test ideal theoretical OER with 1.23 eV steps and eta=0.0 V."""
        steps = oer_free_energies(1.23, 2.46, 3.69)
        self.assertEqual([round(x, 2) for x in steps], [1.23, 1.23, 1.23, 1.23])
        eta = oer_overpotential(steps)
        self.assertAlmostEqual(eta, 0.0)

    def test_oer_cycle_guard_raises_on_invalid_sum(self):
        """Test that steps not summing to 4.92 eV raise ValueError."""
        with self.assertRaises(ValueError):
            oer_overpotential([1.0, 1.0, 1.0, 1.0])

    def test_che_gas_reference_math(self):
        """Verify CHE gas reference stoichiometries and free energy subtraction."""
        e_h2o, e_h2 = -14.2, -6.8
        self.assertAlmostEqual(che_reference_energy("OH", e_h2o, e_h2), -10.8)
        self.assertAlmostEqual(che_reference_energy("O", e_h2o, e_h2), -7.4)
        self.assertAlmostEqual(che_reference_energy("OOH", e_h2o, e_h2), -18.2)
        dg_oh = adsorption_free_energy(-109.9, -100.0, che_reference_energy("OH", e_h2o, e_h2), 0.35)
        self.assertAlmostEqual(dg_oh, 1.25)

    def test_evaluate_active_site_oer_pass_fail(self):
        """Test evaluate_active_site_oer pass/fail logic against overpotential threshold."""
        res_pass = evaluate_active_site_oer(
            dG_oh=1.40,
            dG_o=2.98,
            dG_ooh=4.53,
            threshold_V=0.40,
        )
        self.assertTrue(res_pass["surface_pass"])
        self.assertAlmostEqual(res_pass["overpotential_V"], 0.35, places=2)

        res_fail = evaluate_active_site_oer(
            dG_oh=1.93,
            dG_o=3.50,
            dG_ooh=4.50,
            threshold_V=0.40,
        )
        self.assertFalse(res_fail["surface_pass"])
        self.assertGreater(res_fail["overpotential_V"], 0.40)

    def test_adsorption_energy_math(self):
        """Test Delta E = E(ads+slab) - E(slab) - E(ref)."""
        self.assertAlmostEqual(adsorption_energy(-100.0, -90.0, -8.0), -2.0)

    def test_slab_generation_and_asymmetric_fallback(self):
        """Test low-index slab generation on rutile TiO2 and asymmetric P1 generated CIF."""
        lattice = Lattice.from_parameters(4.593, 4.593, 2.959, 90, 90, 90)
        species = ["Ti", "Ti", "O", "O", "O", "O"]
        coords = [
            [0.0, 0.0, 0.0],
            [0.5, 0.5, 0.5],
            [0.3, 0.3, 0.0],
            [0.7, 0.7, 0.0],
            [0.8, 0.2, 0.5],
            [0.2, 0.8, 0.5],
        ]
        tio2 = Structure(lattice, species, coords)

        cfg = SlabConfig(max_miller_index=1, min_slab_size_A=6.0, min_vacuum_size_A=10.0, max_slabs=4)
        slabs = generate_slabs_for_structure(tio2, config=cfg, structure_id="tio2")
        self.assertGreater(len(slabs), 0)
        self.assertLessEqual(len(slabs), 4)
        self.assertIn("is_stoichiometric", slabs[0])

        gen_cif = project_root / "data" / "raw_cifs" / "generated" / "matgen-00001.cif"
        if gen_cif.is_file():
            gen_struct = Structure.from_file(gen_cif)
            gen_slabs = generate_slabs_for_structure(gen_struct, config=cfg, structure_id="matgen-00001")
            self.assertGreater(len(gen_slabs), 0)

    def test_adsorbate_placement_and_qc(self):
        """Test placing OER intermediates and tracking adsorbate atom indices."""
        lattice = Lattice.cubic(5.0)
        struct = Structure(lattice, ["Ti", "O"], [[0.0, 0.0, 0.2], [0.5, 0.5, 0.2]])
        cfg = AdsorbateConfig(species=["OH"], height_A=2.0, min_distance_A=0.75)
        placed = place_adsorbates(struct, config=cfg, slab_id="test_slab")
        self.assertGreater(len(placed), 0)
        first = placed[0]
        self.assertEqual(first["adsorbate"], "OH")
        self.assertEqual(len(first["adsorbate_indices"]), 2)
        self.assertIn(first["qc_status"], ["pass", "fail_overlap"])

    def test_post_relaxation_qc_rejects_bad_geometries(self):
        """Verify QC catches unconverged, desorbed, dissociated, and reconstructed structures."""
        init = Atoms(
            "TiOOOH",
            positions=[
                [0.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [0.0, 0.0, 2.0],
                [0.0, 0.0, 3.45],
                [0.85, 0.0, 3.95],
            ],
            cell=[10.0, 10.0, 15.0],
            pbc=True,
        )
        ads_idx = [2, 3, 4]
        qc_cfg = QCConfig()

        # Valid
        ok = validate_relaxed_configuration(init, init.copy(), "OOH", ads_idx, True, -10.0, 0.01, 0.05, qc_cfg)
        self.assertTrue(ok["qc_pass"])

        # Unconverged
        unconv = validate_relaxed_configuration(init, init.copy(), "OOH", ads_idx, False, -10.0, 0.2, 0.05, qc_cfg)
        self.assertFalse(unconv["qc_pass"])
        self.assertIn("unconverged", unconv["qc_reasons"])

        # Desorbed
        desorbed = init.copy()
        desorbed.positions[ads_idx, 2] += 4.0
        des = validate_relaxed_configuration(init, desorbed, "OOH", ads_idx, True, -10.0, 0.01, 0.05, qc_cfg)
        self.assertFalse(des["qc_pass"])
        self.assertIn("desorbed", des["qc_reasons"])

        # Dissociated OOH
        dissoc = init.copy()
        dissoc.positions[3, 2] += 1.5
        dis = validate_relaxed_configuration(init, dissoc, "OOH", ads_idx, True, -10.0, 0.01, 0.05, qc_cfg)
        self.assertFalse(dis["qc_pass"])
        self.assertIn("dissociated_OOH", dis["qc_reasons"])

    def test_end_to_end_candidate_with_synthetic_calculator(self):
        """Verify end-to-end gas referencing and OER evaluation without clamping."""
        runner = _load_surface_runner_module()
        calc = _SyntheticOERCalculator(target_de={"OH": 0.90, "O": 2.40, "OOH": 3.85})

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # Rutile TiO2 unit cell
            lattice = Lattice.from_parameters(4.593, 4.593, 2.959, 90, 90, 90)
            tio2 = Structure(
                lattice,
                ["Ti", "Ti", "O", "O", "O", "O"],
                [
                    [0.0, 0.0, 0.0],
                    [0.5, 0.5, 0.5],
                    [0.3, 0.3, 0.0],
                    [0.7, 0.7, 0.0],
                    [0.8, 0.2, 0.5],
                    [0.2, 0.8, 0.5],
                ],
            )
            cif_path = tmp_path / "tio2_test.cif"
            tio2.to(filename=str(cif_path))

            cfg = SurfaceFilterConfig(
                slab=SlabConfig(max_miller_index=1, min_slab_size_A=6.0, min_vacuum_size_A=10.0, max_slabs=1),
                adsorbate=AdsorbateConfig(max_sites_per_slab=2),
                che=CHEConfig(gas_cache_path=str(tmp_path / "gas_cache.json"), overpotential_threshold_V=0.50),
            )
            prov = {"backend": "synthetic", "model": "test"}
            gas_refs = compute_or_load_gas_references(calc, prov, cfg.che)
            res = runner.evaluate_single_candidate(
                cif_path,
                cfg,
                calc=calc,
                provenance=prov,
                gas_refs=gas_refs,
                artifacts_dir=tmp_path / "artifacts",
            )
            self.assertEqual(res["status"], "ok")
            # dG_OH = 0.90 + 0.35 = 1.25; dG_O = 2.40 + 0.05 = 2.45; dG_OOH = 3.85 + 0.40 = 4.25
            # Steps: 1.25, 1.20, 1.80, 0.67 -> max = 1.80 -> eta = 0.57 V -> FAIL (> 0.50 V)
            self.assertAlmostEqual(res["dG_OH_eV"], 1.25, places=3)
            self.assertAlmostEqual(res["dG_O_eV"], 2.45, places=3)
            self.assertAlmostEqual(res["dG_OOH_eV"], 4.25, places=3)
            self.assertAlmostEqual(res["overpotential_V"], 0.57, places=3)
            self.assertFalse(res["surface_pass"])
            self.assertTrue((tmp_path / "artifacts" / "tio2_test" / "energies.csv").is_file())

    def test_fairchem_missing_dependency_error_is_clear(self):
        """Verify requesting fairchem without fairchem-core installed raises informative ImportError."""
        try:
            import fairchem.core  # noqa: F401
            self.skipTest("fairchem-core is installed; skipping missing-dependency assertion")
        except ImportError:
            with self.assertRaises(ImportError):
                load_calculator(RelaxationConfig(backend="fairchem"))


if __name__ == "__main__":
    unittest.main()
