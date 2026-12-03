"""Unit and integration tests for the Stage 0 Crystal Generation Module."""

from pathlib import Path
import sys
import tempfile
import unittest

# Ensure project root is in sys.path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from pymatgen.core import Lattice, Structure

from src.generative.config import GenerativePipelineConfig, ValidationConfig
from src.generative.sampler import CrystalSampler
from src.generative.validator import CrystalValidator


class TestCrystalGeneration(unittest.TestCase):
    def setUp(self):
        self.config_path = project_root / "configs" / "generative.yaml"
        self.validator = CrystalValidator(
            ValidationConfig(min_interatomic_distance=1.2, require_oxygen=True)
        )

    def test_config_loading(self):
        """Verify configs/generative.yaml loads properly with expected defaults."""
        cfg = GenerativePipelineConfig.from_yaml(self.config_path)
        self.assertIn(
            cfg.model.pretrained_name,
            ["chemical_system", "chemical_system_energy_above_hull", "mattergen_base"],
        )
        self.assertEqual(cfg.validation.min_interatomic_distance, 1.2)
        self.assertTrue(cfg.validation.require_oxygen)
        self.assertIn("Ti-Mn-O", cfg.targets)
        self.assertIn("Ta-Co-O", cfg.targets)

    def test_validator_valid_oxide(self):
        """Verify that a standard physical oxide structure passes validation."""
        lattice = Lattice.tetragonal(4.59, 2.96)
        species = ["Ti", "Ti", "O", "O", "O", "O"]
        coords = [
            [0.0, 0.0, 0.0],
            [0.5, 0.5, 0.5],
            [0.3, 0.3, 0.0],
            [0.7, 0.7, 0.0],
            [0.2, 0.8, 0.5],
            [0.8, 0.2, 0.5],
        ]
        struct = Structure(lattice, species, coords)
        is_valid, reason = self.validator.is_valid(struct)
        self.assertTrue(is_valid)
        self.assertEqual(reason, "Valid")

    def test_validator_detects_atomic_clash(self):
        """Verify that overlapping atoms are caught and rejected."""
        # Volume = 3.0^3 = 27 Å³ for 2 atoms = 13.5 Å³/atom (within [8, 45])
        lattice = Lattice.cubic(3.0)
        species = ["Ti", "O"]
        coords = [[0.0, 0.0, 0.0], [0.15, 0.0, 0.0]]  # 0.15 * 3.0 = 0.45 Å distance (< 1.2 Å)
        struct = Structure(lattice, species, coords)

        is_valid, reason = self.validator.is_valid(struct)
        self.assertFalse(is_valid)
        self.assertIn("Atomic clash detected", reason)

    def test_validator_detects_missing_oxygen(self):
        """Verify that non-oxide structures are rejected for catalyst screening."""
        # Volume = 3.0^3 = 27 Å³ for 2 atoms = 13.5 Å³/atom (within [8, 45])
        lattice = Lattice.cubic(3.0)
        species = ["Ti", "Ni"]
        coords = [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]
        struct = Structure(lattice, species, coords)

        is_valid, reason = self.validator.is_valid(struct)
        self.assertFalse(is_valid)
        self.assertIn("Missing Oxygen", reason)

    def test_validator_enforces_allowed_chemsys_elements(self):
        """Verify that structures containing out-of-space contaminant elements are rejected."""
        lattice = Lattice.cubic(4.0)
        # Contaminant Carbon inside Ti-Mn-O
        bad_struct = Structure(
            lattice,
            ["Ti", "C", "O", "O"],
            [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.5, 0.0, 0.0], [0.0, 0.5, 0.0]],
        )
        is_valid, reason = self.validator.is_valid(bad_struct, allowed_elements={"Ti", "Mn", "O"})
        self.assertFalse(is_valid)
        self.assertIn("Out-of-space elements detected", reason)

        # Valid sub-oxide phase (TiO2) inside Ti-Mn-O should pass
        sub_oxide = Structure(
            Lattice.tetragonal(4.59, 2.96),
            ["Ti", "Ti", "O", "O", "O", "O"],
            [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.3, 0.3, 0.0], [0.7, 0.7, 0.0], [0.2, 0.8, 0.5], [0.8, 0.2, 0.5]],
        )
        is_valid_sub, _ = self.validator.is_valid(sub_oxide, allowed_elements={"Ti", "Mn", "O"})
        self.assertTrue(is_valid_sub)

    def test_synthetic_cif_generation(self):
        """Verify synthetic test crystal generation and sequential CIF serialization (matgen-00001)."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            sampler = CrystalSampler()
            cif_file_1 = sampler.generate_synthetic_test_cif(
                chemsys="Ti-Mn-O",
                output_dir=Path(tmp_dir),
            )
            cif_file_2 = sampler.generate_synthetic_test_cif(
                chemsys="Ta-Co-O",
                output_dir=Path(tmp_dir),
            )

            self.assertTrue(cif_file_1.is_file())
            self.assertEqual(cif_file_1.name, "matgen-00001.cif")
            self.assertTrue(cif_file_2.is_file())
            self.assertEqual(cif_file_2.name, "matgen-00002.cif")

            # Verify the generated CIF parses cleanly with Pymatgen
            struct = Structure.from_file(str(cif_file_1))
            self.assertGreater(len(struct), 0)
            elements = [el.symbol for el in struct.composition.elements]
            self.assertIn("O", elements)

            # Verify it passes validator
            validator = CrystalValidator()
            is_valid, reason = validator.validate_cif(cif_file_1)
            self.assertTrue(is_valid)


if __name__ == "__main__":
    unittest.main()
