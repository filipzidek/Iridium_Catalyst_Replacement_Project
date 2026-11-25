"""Integration and End-to-End Tests for Run Snapshots and Persistent Materials Database."""

import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

# Ensure project root is in sys.path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.utils.run_manager import (
    build_run_summary,
    create_run_dir,
    load_database,
    seed_database_from_existing,
    update_run_manifest,
    upsert_database,
)


class TestPipelineRunManagerAndDB(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.results_dir = Path(self.temp_dir.name) / "results"
        self.relaxed_cifs_dir = self.results_dir / "01_bulk_stability" / "relaxed_cifs"
        self.relaxed_cifs_dir.mkdir(parents=True, exist_ok=True)
        for cid in ("cand-001", "cand-002"):
            (self.relaxed_cifs_dir / f"{cid}_relaxed.cif").write_text("data_test\n", encoding="utf-8")

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_create_run_dir_unique_and_manifest(self):
        """Verify create_run_dir creates unique folders and writes run_manifest.json."""
        id1, dir1 = create_run_dir(self.results_dir, run_name="test batch")
        id2, dir2 = create_run_dir(self.results_dir, run_name="test batch")
        self.assertNotEqual(id1, id2)
        self.assertTrue(dir1.is_dir())
        self.assertTrue(dir2.is_dir())

        manifest_path = update_run_manifest(dir1, "bulk_stability", {"total": 2})
        self.assertTrue(manifest_path.is_file())
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["run_id"], id1)
        self.assertEqual(manifest["stages"]["bulk_stability"]["total"], 2)

    def test_partial_column_upsert_preserves_other_stages_and_materials(self):
        """Verify upserting one filter or batch never overwrites other materials or stages."""
        # Run 1: Bulk on cand-001 and cand-002
        run1_id, _ = create_run_dir(self.results_dir, run_name="bulk_batch")
        upsert_database(
            [
                {
                    "material_id": "cand-001",
                    "formula": "TiO2",
                    "n_atoms": 6,
                    "converged": True,
                    "energy_total_ev": -50.0,
                    "energy_per_atom_ev": -8.33,
                    "e_hull_ev_per_atom": 0.02,
                    "e_form_per_atom_ev": -2.50,
                    "bulk_pass": True,
                },
                {
                    "material_id": "cand-002",
                    "formula": "Mn2O4Ti2",
                    "n_atoms": 8,
                    "converged": True,
                    "energy_total_ev": -60.0,
                    "energy_per_atom_ev": -7.50,
                    "e_hull_ev_per_atom": 0.15,
                    "e_form_per_atom_ev": -1.80,
                    "bulk_pass": False,
                },
            ],
            stage="bulk",
            run_id=run1_id,
            results_dir=self.results_dir,
            relaxed_cifs_dir=self.relaxed_cifs_dir,
        )

        # Run 2: Acid ONLY on cand-001
        run2_id, _ = create_run_dir(self.results_dir, run_name="acid_single")
        upsert_database(
            [
                {
                    "material_id": "cand-001",
                    "formula": "TiO2",
                    "chemsys": "O-Ti",
                    "acid_pass": True,
                    "delta_g_pbx_min_ev_per_atom": 0.0,
                    "delta_g_pbx_mean_ev_per_atom": 0.02,
                    "delta_g_pbx_max_ev_per_atom": 0.05,
                    "stable_everywhere": False,
                    "equilibrium_species": ["TiO2(s)"],
                }
            ],
            stage="acid",
            run_id=run2_id,
            results_dir=self.results_dir,
            relaxed_cifs_dir=self.relaxed_cifs_dir,
        )

        # Run 3: Surface on cand-001 and cand-002
        run3_id, _ = create_run_dir(self.results_dir, run_name="surf_batch")
        upsert_database(
            [
                {
                    "material_id": "cand-001",
                    "formula": "TiO2",
                    "surface_pass": True,
                    "overpotential_V": 0.35,
                    "limiting_potential_V": 1.58,
                    "best_slab_id": "slab_100",
                    "best_site_type": "ontop",
                    "dG1_eV": 1.4,
                    "dG2_eV": 1.58,
                    "dG3_eV": 1.55,
                    "dG4_eV": 0.39,
                },
                {
                    "material_id": "cand-002",
                    "formula": "Mn2O4Ti2",
                    "surface_pass": True,
                    "overpotential_V": 0.38,
                    "limiting_potential_V": 1.61,
                    "best_slab_id": "slab_100",
                    "best_site_type": "ontop",
                    "dG1_eV": 1.45,
                    "dG2_eV": 1.61,
                    "dG3_eV": 1.50,
                    "dG4_eV": 0.36,
                },
            ],
            stage="surface",
            run_id=run3_id,
            results_dir=self.results_dir,
            relaxed_cifs_dir=self.relaxed_cifs_dir,
        )

        db = load_database(self.results_dir)
        self.assertEqual(set(db.keys()), {"cand-001", "cand-002"})

        c1 = db["cand-001"]
        self.assertTrue(c1["bulk_pass"])
        self.assertTrue(c1["acid_pass"])
        self.assertTrue(c1["surface_pass"])
        self.assertTrue(c1["passed_all"])
        self.assertEqual(c1["filters_passed_count"], 3)
        self.assertEqual(c1["bulk_run_id"], run1_id)
        self.assertEqual(c1["acid_run_id"], run2_id)
        self.assertEqual(c1["surface_run_id"], run3_id)

        # cand-002 preserved bulk from run1 even though run2 skipped it
        c2 = db["cand-002"]
        self.assertFalse(c2["bulk_pass"])
        self.assertIsNone(c2["acid_pass"])
        self.assertTrue(c2["surface_pass"])
        self.assertFalse(c2["passed_all"])
        self.assertEqual(c2["filters_passed_count"], 1)

        # Per-material canonical JSON tracks full run_history
        mat_json = self.results_dir / "database" / "materials" / "cand-001.json"
        self.assertTrue(mat_json.is_file())
        mat_doc = json.loads(mat_json.read_text(encoding="utf-8"))
        self.assertEqual(len(mat_doc["run_history"]), 3)

        # CSV exists and is readable + sortable
        db_csv = self.results_dir / "database" / "materials_db.csv"
        self.assertTrue(db_csv.is_file())
        with db_csv.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2)

        sorted_by_ehull = sorted(db.values(), key=lambda r: r["bulk_e_hull_ev_per_atom"])
        self.assertEqual(sorted_by_ehull[0]["material_id"], "cand-001")

    def test_build_run_summary_isolates_single_run(self):
        """Verify build_run_summary combines stage CSVs inside a single run folder."""
        run_id, run_dir = create_run_dir(self.results_dir, run_name="isolated")

        with (run_dir / "01_bulk_stability.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["material_id", "formula", "n_atoms", "converged", "wall_time_s",
                        "energy_total_ev", "energy_per_atom_ev", "e_hull_ev_per_atom",
                        "e_form_per_atom_ev", "bulk_pass", "error"])
            w.writerow(["cand-001", "TiO2", 6, True, 1.0, -50.0, -8.33, 0.02, -2.5, True, ""])

        with (run_dir / "02_acid_stability.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["material_id", "formula", "chemsys", "status", "acid_pass",
                        "delta_g_pbx_min_ev_per_atom", "delta_g_pbx_mean_ev_per_atom",
                        "delta_g_pbx_max_ev_per_atom", "stable_everywhere",
                        "equilibrium_species", "wall_time_s", "error"])
            w.writerow(["cand-001", "TiO2", "O-Ti", "ok", True, 0.0, 0.01, 0.03, False, "TiO2(s)", 0.5, ""])

        csv_path, json_path, recs = build_run_summary(run_dir, relaxed_cifs_dir=self.relaxed_cifs_dir)
        self.assertTrue(csv_path.is_file())
        self.assertTrue(json_path.is_file())
        self.assertEqual(len(recs), 1)
        self.assertTrue(recs[0]["bulk_pass"])
        self.assertTrue(recs[0]["acid_pass"])
        self.assertEqual(recs[0]["filters_passed_count"], 2)
        self.assertEqual(recs[0]["bulk_run_id"], run_id)

    def test_seed_database_from_existing_ignores_mock_surface(self):
        """Verify seed_database_from_existing backfills real meta JSONs and skips mock surface."""
        meta_path = self.relaxed_cifs_dir / "cand-001_relaxed_meta.json"
        meta_path.write_text(
            json.dumps({
                "material_id": "cand-001",
                "formula": "TiO2",
                "n_atoms": 6,
                "converged": True,
                "e_hull_ev_per_atom": 0.01,
                "e_form_per_atom_ev": -3.4,
                "bulk_pass": True,
                "surface_pass": True,
                "surface_overpotential_V": 0.37,
            }),
            encoding="utf-8",
        )
        surf_dir = self.results_dir / "03_surface_activity"
        surf_dir.mkdir(parents=True, exist_ok=True)
        (surf_dir / "surface_filter_summary.json").write_text(
            json.dumps({
                "settings": {"mock_mode": True},
                "results": [{"material_id": "cand-001"}],
            }),
            encoding="utf-8",
        )

        n_files, _, _ = seed_database_from_existing(
            results_dir=self.results_dir,
            relaxed_cifs_dir=self.relaxed_cifs_dir,
            include_mock_surface=False,
        )
        self.assertEqual(n_files, 1)
        db = load_database(self.results_dir)
        self.assertTrue(db["cand-001"]["bulk_pass"])
        self.assertIsNone(db["cand-001"].get("surface_pass"))


if __name__ == "__main__":
    unittest.main()
