"""Unit tests for Filter 3: Surface & Electrocatalytic Activity."""

from pathlib import Path
import sys
import unittest

# Ensure project root is in sys.path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from pymatgen.core import Lattice, Structure

from src.filters.surface_activity.config import AdsorbateConfig, CHEConfig, SlabConfig
from src.filters.surface_activity.adsorbates import minimum_interatomic_distance, place_adsorbates
from src.filters.surface_activity.oer import (
    adsorption_energy,
    evaluate_active_site_oer,
    oer_free_energies,
    oer_overpotential,
)
from src.filters.surface_activity.slabs import generate_slabs_for_structure


class TestSurfaceActivity(unittest.TestCase):
    def test_ideal_oer_steps_and_overpotential(self):
        """Test ideal theoretical OER with 1.23 eV steps and eta=0.0 V."""
        # For an ideal catalyst: dG1 = dG2 = dG3 = dG4 = 1.23 eV
        # dG(*OH) = 1.23, dG(*O) = 2.46, dG(*OOH) = 3.69
        steps = oer_free_energies(1.23, 2.46, 3.69)
        self.assertEqual([round(x, 2) for x in steps], [1.23, 1.23, 1.23, 1.23])
        eta = oer_overpotential(steps)
        self.assertAlmostEqual(eta, 0.0)

    def test_oer_cycle_guard_raises_on_invalid_sum(self):
        """Test that steps not summing to 4.92 eV raise ValueError."""
        # 1.0 * 4 = 4.0 eV != 4.92 eV
        with self.assertRaises(ValueError):
            oer_overpotential([1.0, 1.0, 1.0, 1.0])

    def test_evaluate_active_site_oer_pass_fail(self):
        """Test evaluate_active_site_oer pass/fail logic against overpotential threshold."""
        # Realistic active catalyst: eta = 0.35 V <= threshold 0.40 V -> PASS
        # dG1 = 1.40, dG2 = 1.58, dG3 = 1.55, dG4 = 0.39 -> max step = 1.58 -> eta = 0.35 V
        res_pass = evaluate_active_site_oer(
            dG_oh=1.40,
            dG_o=2.98,
            dG_ooh=4.53,
            threshold_V=0.40,
        )
        self.assertTrue(res_pass["surface_pass"])
        self.assertAlmostEqual(res_pass["overpotential_V"], 0.35, places=2)

        # Inactive catalyst: eta = 0.70 V > threshold 0.40 V -> FAIL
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

    def test_slab_generation_on_rutile_tio2(self):
        """Test low-index slab generation on rutile TiO2 crystal."""
        # Rutile TiO2: a = b = 4.593 Å, c = 2.959 Å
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

        cfg = SlabConfig(max_miller_index=1, min_slab_size_A=6.0, min_vacuum_size_A=10.0)
        slabs = generate_slabs_for_structure(tio2, config=cfg, structure_id="tio2")
        self.assertGreater(len(slabs), 0)
        first_slab = slabs[0]
        self.assertIn("slab", first_slab)
        self.assertIn("miller_index", first_slab)
        self.assertEqual(len(first_slab["miller_index"]), 3)

    def test_adsorbate_placement_and_qc(self):
        """Test placing OER intermediates on a simple slab."""
        lattice = Lattice.cubic(5.0)
        struct = Structure(lattice, ["Ti", "O"], [[0.0, 0.0, 0.2], [0.5, 0.5, 0.2]])
        cfg = AdsorbateConfig(species=["OH"], height_A=2.0, min_distance_A=0.75)
        placed = place_adsorbates(struct, config=cfg, slab_id="test_slab")
        self.assertGreater(len(placed), 0)
        first = placed[0]
        self.assertEqual(first["adsorbate"], "OH")
        self.assertIn(first["qc_status"], ["pass", "fail_overlap"])


if __name__ == "__main__":
    unittest.main()
