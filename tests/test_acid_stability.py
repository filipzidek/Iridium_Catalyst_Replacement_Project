"""Unit tests for Filter 2: Electrochemical Acid Stability."""

from pathlib import Path
import sys
import unittest

# Ensure project root is in sys.path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.filters.acid_stability.config import AcidFilterConfig, GridConfig
from src.filters.acid_stability.pourbaix import (
    RHE_SHE_SLOPE_298K,
    make_generated_entry,
    non_ho_composition,
    rhe_to_she,
)


class TestAcidStability(unittest.TestCase):
    def test_rhe_to_she_conversion(self):
        """Test RHE to SHE conversion at 298.15 K: E_SHE = E_RHE - 0.05916 * pH."""
        # pH 0: E_SHE == E_RHE
        self.assertAlmostEqual(rhe_to_she(1.23, 0.0), 1.23)
        # pH 2, 1.5 V RHE
        expected = 1.5 - RHE_SHE_SLOPE_298K * 2.0
        self.assertAlmostEqual(rhe_to_she(1.5, 2.0), expected)

    def test_grid_points_and_endpoints(self):
        """Verify grid generates valid points including boundary endpoints."""
        grid = GridConfig(
            ph_min=0.0,
            ph_max=1.0,
            ph_step=0.5,
            potential_rhe_min=1.2,
            potential_rhe_max=1.4,
            potential_step=0.1,
        )
        pts = list(grid.points())
        # pH: 0.0, 0.5, 1.0 (3 points)
        # RHE: 1.2, 1.3, 1.4 (3 points)
        # Total: 3 * 3 = 9 points
        self.assertEqual(len(pts), 9)
        # First point: (0.0, 1.2, 1.2)
        self.assertEqual(pts[0][:2], (0.0, 1.2))
        self.assertAlmostEqual(pts[0][2], 1.2)
        # Last point: (1.0, 1.4, 1.4 - 0.05916)
        self.assertEqual(pts[-1][:2], (1.0, 1.4))
        self.assertAlmostEqual(pts[-1][2], 1.4 - RHE_SHE_SLOPE_298K)

    def test_non_ho_composition_normalization(self):
        """Test extracting and normalizing non-H/O elements."""
        comp = {"Ti": 2.0, "Mn": 1.0, "O": 4.0, "H": 2.0}
        norm = non_ho_composition(comp)
        self.assertEqual(set(norm.keys()), {"Ti", "Mn"})
        self.assertAlmostEqual(norm["Ti"], 2.0 / 3.0)
        self.assertAlmostEqual(norm["Mn"], 1.0 / 3.0)
        self.assertAlmostEqual(sum(norm.values()), 1.0)

    def test_non_ho_composition_all_ho_raises(self):
        """Test that pure H2O raises ValueError."""
        with self.assertRaises(ValueError):
            non_ho_composition({"H": 2.0, "O": 1.0})

    def test_make_generated_entry(self):
        """Test construction of PourbaixEntry for generated structures."""
        entry = make_generated_entry("matgen-00001", "TiO2", -2.5)
        self.assertEqual(entry.entry_id, "matgen-00001")
        self.assertEqual(entry.composition.reduced_formula, "TiO2")
        # Total energy in underlying ComputedEntry = -2.5 eV/atom * 3 atoms = -7.5 eV
        self.assertAlmostEqual(entry.entry.energy, -7.5)


if __name__ == "__main__":
    unittest.main()
