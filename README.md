# Iridium-Replacement Acidic OER Catalyst Discovery Pipeline

An end-to-end, AI-accelerated computational screening pipeline for discovering earth-abundant oxide electrocatalysts to replace $\text{IrO}_2$ in acidic Proton Exchange Membrane Water Electrolysis (PEMWE). The workflow combines **MatterGen** crystal generation, **MACE-MP** bulk relaxation and convex-hull stability screening, **Pymatgen** aqueous Pourbaix acid-stability evaluation, and **FAIRChem UMA (`oc22`)** / **MACE-MP** surface Oxygen Evolution Reaction (OER) activity screening.

Designed as a development repository running on a single workstation/laptop GPU (`NVIDIA RTX A1000`, 4 GB VRAM), with modular stages ready to scale to Linux GPU clusters.

---

## Table of Contents
- [Pipeline Architecture](#pipeline-architecture)
- [Current Screening Summary](#current-screening-summary)
- [Requirements & Four-Environment Setup](#requirements--four-environment-setup)
- [Credentials & API Keys](#credentials--api-keys)
- [Usage & Workflow](#usage--workflow)
- [Running Tests](#running-tests)
- [Directory Layout](#directory-layout)
- [Documentation & Reports](#documentation--reports)
- [Future Improvements & Roadmap](#future-improvements--roadmap)

---

## Pipeline Architecture

Candidate oxide structures flow through four sequential stages backed by offline Materials Project caches, immutable per-run snapshots (`results/runs/<run_id>/`), and a cumulative master database (`results/database/materials_db.csv`):

1. **Stage 0 — New Crystal Generation (`MatterGen`):** Generates 3D periodic oxide crystals inside curated earth-abundant chemical spaces (`configs/generative.yaml`: `Ti-Mn-O`, `Ta-Co-O`, `Sn-Sb-Ni-O`, `Nb-Fe-O`, `Ti-Ta-Co-O`, `Ti-Cr-Mn-O`, `Ta-Sn-Mn-O`) with pre-screening geometry, composition, and shadow-audit uniqueness checks (`src/generative/`).
2. **Filter 1 — Bulk Thermodynamic Stability (`MACE-MP` + Convex Hull):** Performs variable-cell relaxation (`FrechetCellFilter` + `FIRE`, `fmax = 0.05 eV/Å`) with `MACE-MP (medium)` and computes energy above hull ($E_{\text{hull}}$) against offline Materials Project reference caches (`data/mp_cache/`) using `MaterialsProject2020Compatibility`. Calibrated pass cutoff: **$E_{\text{hull}} \le 0.08\text{ eV/atom}$**.
3. **Filter 2 — Electrochemical Acid Stability (Pourbaix Diagrams):** Evaluates aqueous corrosion resistance across a 221-point grid ($\text{pH} \in [0.0, 3.0]$, $U \in [1.23, 2.00]\text{ V}_{\text{RHE}}$) using `pymatgen` Pourbaix diagrams cached offline in `data/mp_cache/pourbaix/`. Pass cutoff: **$\Delta G_{\text{pbx, max}} \le 0.10\text{ eV/atom}$**.
4. **Filter 3 — Surface & Electrocatalytic OER Activity (`FAIRChem UMA oc22` / `MACE-MP` + CHE):** Standardizes the bulk crystal, cleaves and ranks low-index Miller slabs (`max_miller_index = 1`), places OER intermediates ($*\text{OH}$, $*\text{O}$, $*\text{OOH}$) on deduplicated metal-prioritized surface sites, relaxes slabs and adsorbates with `FAIRChem UMA (uma-s-1p2p1, oc22)` (or `MACE-MP`), applies 7 automated post-relaxation geometric QC checks (convergence, desorption, overlap, intramolecular dissociation, slab reconstruction), and computes theoretical OER overpotential ($\eta_{\text{OER}}$) via the Computational Hydrogen Electrode (CHE) model with cached $\text{H}_2\text{O}/\text{H}_2$ vacuum references. Pass cutoff: **$\eta_{\text{OER}} \le 0.50\text{ V}$**.

---

## Current Screening Summary

As recorded in `results/database/materials_db.csv` (detailed analysis in [docs/project_final_report.md](docs/project_final_report.md)):

| Pipeline Stage | MP Benchmarks (`n = 379`) | MatterGen Generated (`n = 175`) | Combined (`n = 554`) |
| :--- | :---: | :---: | :---: |
| **Filter 1 Passed** ($E_{\text{hull}} \le 0.08\text{ eV/at}$) | `346` (91.3%) | `27` (`26` valid + `1` unconv.) | `373` (67.3%) |
| **Filter 2 Dual-Pass** ($\Delta G_{\text{pbx, max}} \le 0.10\text{ eV/at}$) | `139` (36.7%) | `10` (`9` valid + `1` unconv.) | `149` (26.9%) |
| **Filter 3 UMA (`oc22`) Evaluated** | `17` (`16` dual-pass + `mp-825` ref) | `9` (**100%** of valid dual-pass) | `26` |
| **Passed All 3 Filters** ($\eta_{\text{OER}} \le 0.50\text{ V}$) | `2` (`IrO3`, `IrO2`) | `2` (`1` unique $Cmmm$ $\text{TiMnO}_4$) | `4` (`3` unique phases) |

---

## Requirements & Four-Environment Setup

* **Python Version:** `3.12` (tested with Python `3.12.7` on Windows PowerShell)
* **Hardware:** NVIDIA CUDA GPU recommended for Stage 0 (`MatterGen`) and Filter 3 (`FAIRChem UMA`); CPU execution is supported for Filters 1, 2, and `MACE-MP`.

Because `mace-torch`, `mp-api`, `mattergen`, and `fairchem-core` have conflicting `torch` / `numpy` / `pymatgen` dependency pins on Windows, the repository isolates them into **four virtual environments**:

| Environment | Purpose | Setup Command |
| :--- | :--- | :--- |
| `.venv` | Core orchestrator, Filter 1 (`MACE-MP`), analysis, plotting, `pytest` | `python -m venv .venv` → `.venv\Scripts\pip install -r requirements.txt` |
| `.venv-downloader` | Materials Project API downloads & Filter 2 (Pourbaix) | `python -m venv .venv-downloader` → `.venv-downloader\Scripts\pip install -r requirements-downloader.txt` |
| `.venv-generative` | Stage 0 crystal generation (`MatterGen`, CUDA) | `python -m venv .venv-generative` → `.venv-generative\Scripts\pip install -r requirements-generative.txt` |
| `.venv-uma` | Filter 3 GPU surface screening (`FAIRChem UMA oc22`, CUDA) | `python -m venv .venv-uma` → install `fairchem-core`, `ase`, `pymatgen`, and a matching CUDA PyTorch wheel (e.g., `torch==2.13.0` from PyTorch `cu130` index) |

*(Note: On Windows CUDA where Linux `triton` is unavailable, `src/filters/surface_activity/relaxer.py` automatically uses `fairchem` `inference_settings="batch"` with `compile=False`.)*

---

## Credentials & API Keys

1. **Materials Project API Key** (required only when querying un-cached chemical systems):
   * Obtain a key from [materialsproject.org/api](https://materialsproject.org/api).
   * Copy `.env.example` to `.env` and set `MP_API_KEY=<your_key>` (`.env` is gitignored).
2. **Hugging Face Token for Gated `facebook/UMA` Weights** (required once to download `uma-s-1p2p1`):
   * Request access to `facebook/UMA` on Hugging Face, then log in once inside `.venv-uma`:
     ```powershell
     .\.venv-uma\Scripts\hf.exe auth login
     ```
   * Once cached locally, Filter 3 can run fully offline with `$env:HF_HUB_OFFLINE="1"`.

---

## Usage & Workflow

All commands below run from the repository root (`Ir_Replacement_Project/`).

### 0. Download Offline Reference Caches & Benchmark CIFs (One-Time Setup)
```powershell
# Download competing MP phase-diagram references into data/mp_cache/
.\.venv-downloader\Scripts\python scripts/00_download_mp_refs.py

# Download benchmark oxide CIFs into data/raw_cifs/benchmarks/
.\.venv-downloader\Scripts\python scripts/01_download_benchmark_cifs.py --batch-size 25
```

### 1. Stage 0 — Generate New Oxide Crystals (`MatterGen`)
```powershell
# Generate 10 valid crystals for a single target chemical system
.\.venv-generative\Scripts\python scripts/03_generate_crystals.py --chemsys Ti-Mn-O --num-samples 10

# Distribute 50 samples across all 7 default spaces in configs/generative.yaml
.\.venv-generative\Scripts\python scripts/03_generate_crystals.py --total-samples 50
```

### 2. Filter 1 — Bulk Thermodynamic Stability (`MACE-MP` + Convex Hull)
```powershell
# Relax and evaluate generated CIFs (default calibrated cutoff = 0.08 eV/atom)
.\.venv\Scripts\python scripts/02_run_bulk_filter.py --input-dir data/raw_cifs/generated --threshold 0.08

# Re-evaluate convex hulls on already-relaxed CIFs without re-running MACE
.\.venv\Scripts\python scripts/02_run_bulk_filter.py --recompute-hull --threshold 0.08
```

### 3. Filter 2 — Electrochemical Acid Stability (Pourbaix)
```powershell
# Evaluate all bulk-passing entries in the master database
.\.venv-downloader\Scripts\python scripts/03_run_acid_filter.py --from-db --only-bulk-pass --only-missing
```

### 4. Filter 3 — Surface & Electrocatalytic OER Activity (`FAIRChem UMA` or `MACE-MP`)
```powershell
# Run tuned FAIRChem UMA (oc22) on GPU for specific relaxed CIFs
.\.venv-uma\Scripts\python scripts/04_run_surface_filter.py --backend fairchem `
    --fairchem-model uma-s-1p2p1 --fairchem-task oc22 `
    --max-slabs 4 --max-sites 4 --max-steps 350 `
    --cifs results/01_bulk_stability/relaxed_cifs/mp-2723_relaxed.cif

# Run with MACE-MP on CPU instead
.\.venv\Scripts\python scripts/04_run_surface_filter.py --backend mace --max-slabs 4 --max-sites 4 `
    --cifs results/01_bulk_stability/relaxed_cifs/mp-2723_relaxed.cif

# Fast mock smoke test (skips MLIP relaxations and DB updates)
.\.venv\Scripts\python scripts/04_run_surface_filter.py --test-mock --limit 5
```

### 5. Master Screening Pipeline (End-to-End Orchestrator)
Runs Filters 1 → 2 → 3 sequentially, writing an immutable snapshot to `results/runs/<run_id>/` and upserting into `results/database/materials_db.csv`:
```powershell
# Screen specific CIFs end-to-end using FAIRChem UMA for Filter 3
.\.venv\Scripts\python scripts/run_screening_pipeline.py --run-name iro2_tio2 `
    --cifs data/raw_cifs/benchmarks/mp-2723.cif data/raw_cifs/benchmarks/mp-2657.cif `
    --surface-backend fairchem --surface-python .venv-uma\Scripts\python.exe

# Screen an entire folder of generated CIFs
.\.venv\Scripts\python scripts/run_screening_pipeline.py --run-name gen_batch `
    --input-dir data/raw_cifs/generated --surface-backend fairchem `
    --surface-python .venv-uma\Scripts\python.exe

# Backfill master DB from existing relaxed metadata files
.\.venv\Scripts\python scripts/run_screening_pipeline.py --seed-db
```

### 6. Unattended Queue Runner for Long UMA Screening (`run_overnight_surface_uma.py`)
Runs optional Filter 1/2 catch-up and queues interleaved dual-pass MP and MatterGen crystals with per-crystal database and snapshot checkpointing (`Ctrl+C` safe):
```powershell
# Preview the queued materials without modifying files
.\.venv\Scripts\python scripts/run_overnight_surface_uma.py --skip-prep --limit 25 --mp-per-matgen 2 --dry-run

# Launch queued GPU screening
.\.venv\Scripts\python scripts/run_overnight_surface_uma.py --skip-prep --limit 25 --mp-per-matgen 2
```

---

## Running Tests

```powershell
# Core unit and end-to-end pipeline test suites (14 tests)
.\.venv\Scripts\python -m pytest tests/test_surface_activity.py tests/test_pipeline_e2e.py

# Verify Filter 3 suite inside the UMA environment
.\.venv-uma\Scripts\python -m pytest tests/test_surface_activity.py
```

---

## Directory Layout

```text
├── configs/
│   └── generative.yaml             # Stage 0 MatterGen model, sampling, validation & 7 chemical spaces
├── data/
│   ├── benchmarks/                 # Benchmark candidate metadata (candidates.csv)
│   ├── mp_cache/                   # Offline MP bulk phase-diagram caches (35 systems) & pourbaix/ (61 systems)
│   └── raw_cifs/                   # Input structures (benchmarks/ & generated/)
├── docs/
│   ├── project_final_report.md     # Comprehensive technical report, usage guide, results & roadmap
│   ├── figures/                    # Six publication-grade report figures (01–06)
│   ├── bulk_stability_filter_analysis.md
│   ├── bulk_stability_compatibility_analysis.md
│   └── generation_step_2026-11-24.md
├── future_steps/
│   └── self_consistent_bulk_filter_spec.md  # Blueprint for pure-MACE correction-free convex hull
├── results/
│   ├── database/                   # Persistent cumulative DB (materials_db.csv & materials_db.json)
│   ├── runs/                       # Immutable per-run snapshots (run_manifest.json, stage CSVs, artifacts)
│   ├── 01_bulk_stability/          # Shared relaxed CIFs (relaxed_cifs/) & 379-oxide validation analysis
│   ├── 02_acid_stability/          # Latest Pourbaix filter summaries
│   ├── 03_surface_activity/        # Surface benchmarks (MACE vs UMA), gas reference cache & summaries
│   └── uniqueness_benchmark/       # 112-crystal MatterGen deduplication & mode-collapse audit
├── scripts/
│   ├── 00_download_mp_refs.py      # MP bulk reference cache downloader (.venv-downloader)
│   ├── 01_download_benchmark_cifs.py
│   ├── 02_run_bulk_filter.py       # Filter 1 batch runner (.venv)
│   ├── 03_generate_crystals.py     # Stage 0 MatterGen runner (.venv-generative)
│   ├── 03_run_acid_filter.py       # Filter 2 Pourbaix runner (.venv-downloader)
│   ├── 04_run_surface_filter.py    # Filter 3 UMA/MACE surface OER runner (.venv-uma / .venv)
│   ├── run_screening_pipeline.py   # End-to-end Filters 1 -> 2 -> 3 orchestrator
│   ├── run_overnight_surface_uma.py # Unattended interleaved UMA queue runner
│   ├── run_overnight_benchmark.py  # Stage 0 generation & deduplication benchmark
│   └── analysis/                   # Statistical analysis scripts
├── src/
│   ├── generative/                 # MatterGen loader, sampler & CrystalValidator
│   ├── filters/                    # bulk_stability/, acid_stability/, surface_activity/
│   └── utils/                      # run_manager.py, element_space.py, entry_extractor.py
├── tests/                          # Automated pytest suites
├── .env.example                    # API key template
├── requirements.txt                # .venv dependencies
├── requirements-downloader.txt     # .venv-downloader dependencies
├── requirements-generative.txt     # .venv-generative dependencies
└── README.md
```

---

## Documentation & Reports

* **[Final Project Technical Report](docs/project_final_report.md):** Complete standalone guide covering concepts, code architecture, tunable parameters, per-filter validation status, full 554-crystal / 26-UMA performance analysis, efficiency–accuracy trade-offs, prioritized improvements, and validation roadmap.
* **[Bulk Stability Filter Analysis](docs/bulk_stability_filter_analysis.md):** Statistical evaluation of MACE-MP (`medium`) on 379 Materials Project oxide benchmarks ($\text{MAE} = 25.9\text{ meV/atom}$, bias $+23.8\text{ meV/atom}$, threshold calibration from `0.05` to `0.08 eV/atom`).
* **[Bulk Stability Compatibility Analysis](docs/bulk_stability_compatibility_analysis.md):** Technical notes on MP2020 energy compatibility, POTCAR handling, and Hubbard $U$ mixing.
* **[Bulk Stability Methodology Guide](results/01_bulk_stability/analysis/bulk_stability_methodology.md):** Mathematical definitions for convex-hull metrics and error statistics.
* **[Stage 0 Generation & Deduplication Notes](docs/generation_step_2026-11-24.md)** & **[112-Crystal Uniqueness Benchmark](results/uniqueness_benchmark/benchmark_summary.md):** Throughput, mode-collapse mitigation, and pre-relaxation deduplication confusion matrix.

---

## Future Improvements & Roadmap

Prioritized engineering and scientific next steps are detailed in Section 7 of [docs/project_final_report.md](docs/project_final_report.md):

* **Immediate Bug Fixes:** Merge unary oxygen references across `data/mp_cache/` in `hull.py` (recovering 26 quaternary generated crystals), add a bulk convergence/energy sanity guard, and add a per-`(h,k,l)` termination diversity cap plus bulk symmetrization in `slabs.py`.
* **Self-Consistent Bulk Hull:** Execute [future_steps/self_consistent_bulk_filter_spec.md](future_steps/self_consistent_bulk_filter_spec.md) to replace hybrid MP2020 compatibility corrections with a pure-MACE reference hull (`165` pre-relaxed competing phases).
* **Filter 3 & Generative Scaling:** Post-relaxation deduplication prior to Filter 3, two-stage hierarchical surface screening, `*O` spectator coverage & solvation corrections, MatterGen diversity tuning / higher-order chemical space expansion, and Linux GPU cluster deployment.
* **Validation:** MACE-fed vs. pure-DFT Pourbaix sensitivity audit, spin-polarized DFT+U adsorption benchmarking on shortlisted hits (`Cmmm` $\text{TiMnO}_4$, $\text{NbFeO}_4$, $\text{Ta}_2\text{FeO}_6$, $\text{Ta}_2\text{NiO}_6$), and an end-to-end blind benchmark on known acidic OER oxides absent from Materials Project.
