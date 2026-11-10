"""Unit test suite for Materials Project reference caching service."""

import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

# Ensure project root and src/ are in sys.path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src"))

from pymatgen.core import Composition, Element
from pymatgen.entries.computed_entries import ComputedEntry

from filters.bulk_stability.mp_cache import MPReferenceCache, find_maximal_systems
from utils.entry_extractor import from_cif, from_csv, from_formula


class TestEntryExtractor(unittest.TestCase):
    """Test suite for entry_extractor.py parsers."""

    def test_from_formula_valid(self):
        self.assertEqual(from_formula("Ta2O5"), {"O", "Ta"})
        self.assertEqual(from_formula("Co(SbO2)2"), {"Co", "O", "Sb"})
        self.assertEqual(from_formula("La0.5Sr0.5CoO3"), {"Co", "La", "O", "Sr"})

    def test_from_formula_invalid(self):
        with self.assertRaises(ValueError):
            from_formula("")
        with self.assertRaises(ValueError):
            from_formula("12345")

    def test_from_cif(self):
        cif_path = project_root / "cifs" / "mp-2723.cif"
        if cif_path.is_file():
            elements = from_cif(cif_path)
            self.assertIn("Ir", elements)
            self.assertIn("O", elements)

    def test_from_csv(self):
        csv_path = project_root / "data" / "benchmarks" / "candidates.csv"
        if not csv_path.is_file():
            csv_path = project_root / "mp_materials" / "candidates.csv"
        if csv_path.is_file():
            spaces = from_csv(csv_path)
            self.assertGreater(len(spaces), 100)
            # Every material must contain at least Oxygen
            for s in spaces:
                self.assertIn("O", s)


class TestMaximalSystems(unittest.TestCase):
    """Test suite for powerset chemical subsystem reduction."""

    def test_spec_example_subsumption(self):
        """Spec Section 5 criteria:

        ["LaCoO3", "SrCoO3", "La0.5Sr0.5CoO3"] must reduce exclusively to Co-La-O-Sr.
        """
        formulas = ["LaCoO3", "SrCoO3", "La0.5Sr0.5CoO3"]
        spaces = [from_formula(f) for f in formulas]
        maximal = find_maximal_systems(spaces)

        self.assertEqual(len(maximal), 1)
        self.assertEqual(maximal[0], {"Co", "La", "O", "Sr"})

    def test_distinct_systems(self):
        spaces = [{"Ir", "O"}, {"Ru", "O"}, {"Ir", "Ru", "O"}]
        maximal = find_maximal_systems(spaces)
        self.assertEqual(len(maximal), 1)
        self.assertEqual(maximal[0], {"Ir", "Ru", "O"})


class TestMPReferenceCache(unittest.TestCase):
    """Test suite for MPReferenceCache caching, file layout, and entry querying."""

    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.cache = MPReferenceCache(cache_dir=self.test_dir, api_key="test_api_key")

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_canonical_chemsys(self):
        self.assertEqual(self.cache.get_canonical_chemsys(["O", "Ir"]), "Ir-O")
        self.assertEqual(
            self.cache.get_canonical_chemsys(["Sr", "Co", "La", "O"]),
            "Co-La-O-Sr",
        )

    def test_cache_persistence_and_has_chemsys(self):
        chemsys = "Ir-O"
        self.assertFalse(self.cache.has_chemsys(chemsys))

        # Create dummy entry
        dummy_entry = ComputedEntry(
            composition=Composition("IrO2"),
            energy=-20.5,
            correction=0.0,
            entry_id="mp-test-1",
            data={"is_stable": True, "energy_above_hull": 0.0},
        )
        cache_file = self.cache.get_cache_path(chemsys)
        self.cache._atomic_dump([dummy_entry], cache_file)

        self.assertTrue(self.cache.has_chemsys(chemsys))
        self.assertTrue(cache_file.is_file())

        # Test loading
        loaded = self.cache.load_relevant_entries(["Ir", "O"])
        self.assertEqual(len(loaded), 1)
        self.assertEqual(str(loaded[0].entry_id), "mp-test-1")

    def test_superset_cache_hit(self):
        # Cache Co-La-O-Sr
        dummy_la = ComputedEntry(
            composition=Composition("LaCoO3"),
            energy=-30.0,
            correction=0.0,
            entry_id="mp-test-la",
            data={"is_stable": True},
        )
        cache_file = self.cache.get_cache_path("Co-La-O-Sr")
        self.cache._atomic_dump([dummy_la], cache_file)

        # Checking subset Co-La-O should report True via superset check
        self.assertTrue(self.cache.has_chemsys("Co-La-O"))

    @patch("filters.bulk_stability.mp_cache.MPRester")
    def test_backoff_and_retry(self, mock_mp_rester_cls):
        # Simulate 1 transient failure followed by success
        mock_rester_instance = MagicMock()
        mock_mp_rester_cls.return_value.__enter__.return_value = mock_rester_instance

        dummy_entry = MagicMock()
        dummy_entry.composition = Composition("IrO2")
        dummy_entry.uncorrected_energy = -20.0
        dummy_entry.correction = 0.0
        dummy_entry.entry_id = "mp-2723"
        dummy_entry.parameters = {}
        dummy_entry.data = {"is_stable": True, "energy_above_hull": 0.0}

        mock_rester_instance.get_entries_in_chemsys.side_effect = [
            RuntimeError("Rate limit / 429 Too Many Requests"),
            [dummy_entry],
        ]

        cache = MPReferenceCache(
            cache_dir=self.test_dir,
            api_key="mock_key",
            base_retry_delay=0.01,
            request_delay=0.01,
        )

        entries = cache.fetch_chemsys_entries(["Ir", "O"])
        self.assertEqual(len(entries), 1)
        self.assertEqual(mock_rester_instance.get_entries_in_chemsys.call_count, 2)


if __name__ == "__main__":
    unittest.main()
