# Iridium-Replacement Catalyst Screening Pipeline

A computational screening pipeline to discover and evaluate iridium-replacement catalyst candidates (e.g., for acidic oxygen evolution reaction, OER). The workflow combines Materials Project thermodynamic reference data with Machine Learning Interatomic Potentials (MLIPs, specifically **MACE-MP**) for structure relaxation and convex hull stability analysis.

---

## 📋 Table of Contents
- [Project Architecture](#-project-architecture)
- [Requirements & Python Version](#-requirements--python-version)
- [Environment Setup](#-environment-setup)
- [API Key Configuration](#-api-key-configuration)
- [Usage & Workflow](#-usage--workflow)
  - [1. Update Thermodynamic Reference Cache](#1-update-thermodynamic-reference-cache)
  - [2. Download Benchmark CIF Structures](#2-download-benchmark-cif-structures)
  - [3. Run Bulk Stability Filter (MACE + Convex Hull)](#3-run-bulk-stability-filter-mace--convex-hull)
- [Directory Layout](#-directory-layout)
- [Documentation & Reports](#-documentation--reports)
- [Future Steps & Self-Consistent Filter](#-future-steps--self-consistent-filter)

---

## 🏗 Project Architecture

The screening pipeline evaluates candidates across multiple criteria:
1. **Bulk Thermodynamic Stability (Filter 1):** Relaxes candidate crystals using MACE-MP, constructs local chemical phase diagrams using Materials Project reference ground states, and computes energy above hull ($E_{\text{hull}}$).
2. **Acid Stability (Filter 2):** Evaluates electrochemical dissolution resistance under acidic conditions ($\text{pH } 0\text{--}3$, $1.23\text{--}2.00\text{ V vs. RHE}$) using Materials Project Pourbaix diagrams to compute aqueous decomposition energy ($\Delta G_{\text{pbx}}$).
3. **Surface & Electrocatalytic Activity (Filter 3):** Generates low-index Miller surface slabs, places OER reaction intermediates ($^*\text{OH}$, $^*\text{O}$, $^*\text{OOH}$), relaxes configurations using MACE-MP, and computes theoretical OER overpotentials ($\eta_{\text{OER}}$) via the Computational Hydrogen Electrode (CHE) model.
4. **Master Screening Orchestrator:** Runs candidates through Filters 1, 2, and 3 without premature pruning, saving immutable per-run snapshots (`results/runs/<run_id>/`) and upserting into the persistent master database (`results/database/materials_db.csv`).

---

## 🐍 Requirements & Python Version

* **Python Version:** `3.12` (tested with Python `3.12.7`)
* **Hardware:** NVIDIA GPU with CUDA recommended for fast MACE relaxation (CPU execution is supported).

---

## ⚙ Environment Setup

Due to differing dependencies between the Materials Project client (`mp-api`) and machine learning packages (`torch`, `mace-torch`), the repository uses two separate virtual environments:

### 1. Main Simulation Environment (`.venv`)
Used for MACE structure relaxation and convex hull evaluation.

```powershell
# Create environment
python -m venv .venv

# Activate environment
.venv\Scripts\Activate.ps1       # On Windows (PowerShell)
# or: source .venv/bin/activate  # On Linux/macOS

# Install dependencies
pip install -r requirements.txt
```

### 2. Downloader Environment (`.venv-downloader`)
Used for batch querying and downloading benchmark CIFs and thermodynamic phase space entries from the Materials Project API.

```powershell
# Create environment
python -m venv .venv-downloader

# Activate environment
.venv-downloader\Scripts\Activate.ps1       # On Windows (PowerShell)
# or: source .venv-downloader/bin/activate  # On Linux/macOS

# Install dependencies
pip install -r requirements-downloader.txt
```

---

## 🔑 API Key Configuration

To download reference entries and structures from the Materials Project, an API key is required.

1. Obtain a free API key from [materialsproject.org/api](https://materialsproject.org/api).
2. Copy the example environment file:
   ```powershell
   cp .env.example .env
   ```
3. Edit `.env` and paste your API key:
   ```env
   MP_API_KEY=your_materials_project_api_key_here
   ```

*(Note: `.env` is ignored by Git and will never be committed).*

---

## 🚀 Usage & Workflow

### 1. Update Thermodynamic Reference Cache
Pre-fetches all competing unary, binary, ternary, and quaternary reference phases for target chemical spaces into `data/mp_cache/`:

```powershell
# Run with .venv-downloader:
.venv-downloader\Scripts\python scripts/00_download_mp_refs.py
```

### 2. Download Benchmark CIF Structures
Fetches benchmark crystal structures from Materials Project into `data/raw_cifs/benchmarks/`:

```powershell
# Run with .venv-downloader:
.venv-downloader\Scripts\python scripts/01_download_benchmark_cifs.py --batch-size 25
```

### 3. Run Bulk Stability Filter (MACE + Convex Hull)
Performs geometric relaxation of crystal structures with MACE-MP, evaluates their formation energies against cached reference entries, and computes energy above hull ($E_{\text{hull}}$):

```powershell
# Run with main simulation environment (.venv):

# Test on 10 random candidates:
.venv\Scripts\python scripts/02_run_bulk_filter.py --sample 10

# Run on all benchmark CIFs:
.venv\Scripts\python scripts/02_run_bulk_filter.py --input-dir data/raw_cifs/benchmarks

# Run on custom/generative model CIFs:
.venv\Scripts\python scripts/02_run_bulk_filter.py --input-dir data/raw_cifs/generated
```

Results and relaxed CIF structures are automatically saved to `results/01_bulk_stability/`.

### 4. Run Electrochemical Acid Stability Filter (Pourbaix Analysis)
Evaluates candidate dissolution resistance across $\text{pH } 0\text{--}3$ and $1.23\text{--}2.00\text{ V vs. RHE}$ using Materials Project Pourbaix references:

```powershell
# Run with downloader environment (.venv-downloader):
.venv-downloader\Scripts\python scripts/03_run_acid_filter.py

# Evaluate on a random sample of 10 candidates:
.venv-downloader\Scripts\python scripts/03_run_acid_filter.py --sample 10
```

Results are saved to `results/02_acid_stability/acid_filter_summary.csv`.

### 5. Run Surface & Electrocatalytic Activity Filter (Slabs + OER Overpotential)
Generates low-index Miller surface slabs, places $^*\text{OH}$, $^*\text{O}$, $^*\text{OOH}$ intermediates, relaxes structures with MACE-MP, and computes theoretical OER overpotentials ($\eta_{\text{OER}}$):

```powershell
# Run with simulation environment (.venv):
.venv\Scripts\python scripts/04_run_surface_filter.py

# Fast smoke-test mode:
.venv\Scripts\python scripts/04_run_surface_filter.py --test-mock --limit 5
```

Results are saved to `results/03_surface_activity/surface_filter_summary.csv`.

### 6. Run Master Screening Pipeline (End-to-End Orchestrator)
Orchestrates Filters 1, 2, and 3 sequentially in non-pruning mode (evaluating all candidates across all filters). Each run writes an isolated snapshot under `results/runs/<run_id>/` and upserts evaluated materials into the cumulative database at `results/database/materials_db.csv`:

```powershell
# Run Filters 1 -> 2 -> 3 on specific CIFs (e.g., IrO2 and rutile TiO2):
.venv\Scripts\python scripts/run_screening_pipeline.py --run-name iro2_tio2 --cifs data/raw_cifs/benchmarks/mp-2723.cif data/raw_cifs/benchmarks/mp-2657.cif

# Run Filters 1 -> 2 -> 3 on a folder of unrelaxed CIFs:
.venv\Scripts\python scripts/run_screening_pipeline.py --run-name gen_batch --input-dir data/raw_cifs/generated

# Backfill only missing Filter 2 or Filter 3 evaluations for materials already in the DB:
.venv\Scripts\python scripts/run_screening_pipeline.py --stages 2 3 --from-db --only-missing

# Fast smoke test across all filters (skips DB update by default):
.venv\Scripts\python scripts/run_screening_pipeline.py --test-mock --limit 5

# Seed/backfill database from existing relaxed metadata files:
.venv\Scripts\python scripts/run_screening_pipeline.py --seed-db
```

Per-run snapshots are saved to `results/runs/<run_id>/run_summary.csv`, and the cumulative database is maintained at `results/database/materials_db.csv` and `results/database/materials_db.json`.

---

## 📁 Directory Layout

```text
├── data/
│   ├── benchmarks/           # Candidate lists (candidates.csv)
│   ├── mp_cache/             # Offline compressed phase diagram & Pourbaix references
│   └── raw_cifs/             # Input structures (benchmarks and generated CIFs)
├── docs/                     # Technical reports, methodology guides & briefing docs
├── future_steps/             # Standalone specifications & roadmaps for future pipeline upgrades
├── results/
│   ├── database/             # Persistent cumulative screening DB (materials_db.csv/.json & materials/)
│   ├── runs/                 # Immutable per-run snapshots (run_manifest.json, stage CSVs, run_summary.csv)
│   └── 01_bulk_stability/    # Shared relaxed CIF cache (relaxed_cifs/) & statistical analysis
├── scripts/                  # Executable pipeline stage runners & run_screening_pipeline.py
│   └── analysis/             # Post-processing and statistical comparison scripts
├── src/
│   ├── filters/              # Filter implementations (bulk_stability, acid_stability, surface_activity)
│   └── utils/                # Run manager, database upserts, element space & I/O helpers
├── tests/                    # Unit and integration test suites
├── .env.example              # Environment variable template
├── .gitignore                # Git ignore rules
├── .python-version           # Target Python version (3.12.7)
├── requirements.txt          # Simulation environment dependencies
├── requirements-downloader.txt # Downloader environment dependencies
└── README.md
```

---

## 📚 Documentation & Reports

Detailed technical documentation and algorithmic analyses can be found in `docs/`:
* [Bulk Stability Supervisor Report](docs/bulk_stability_supervisor_report.md): Executive briefing of the 379 candidate benchmark run ($MAE = 25.9\text{ meV/atom}$, pass/fail cohort differences, element breakdown).
* [Bulk Stability Methodology Guide](docs/bulk_stability_methodology.md): Comprehensive reference defining MAE, Mean Bias, RMSE, convex hull thermodynamics, and formulas.
* [Bulk Stability Compatibility Analysis](docs/bulk_stability_compatibility_analysis.md): Details thermodynamic corrections, pseudopotential handling, and mixing scheme adjustments for MLIP outputs compared against Materials Project DFT references.

---

## 🔮 Future Steps & Self-Consistent Filter

The `future_steps/` directory contains complete, standalone technical specifications designed to be executed autonomously by an AI CLI (e.g., Antigravity, Gemini CLI) or researcher when advancing the pipeline:

* **[self_consistent_bulk_filter_spec.md](future_steps/self_consistent_bulk_filter_spec.md):**  
  A complete blueprint for replacing the current hybrid scheme (MACE candidates + Materials Project DFT references + empirical Pymatgen corrections) with a **Self-Consistent MACE Convex Hull**.
  - **The Idea:** Relaxes the 165 unique competing reference phases in the target chemical space using MACE-MP, creating a pre-computed pure MACE reference database.
  - **The Advantage:** Completely eliminates empirical DFT corrections (no Hubbard $U$ mixing, no anion shifts, no POTCAR checks). Generates a uniform energy scale that evaluates AI-generated crystals 100% automatically without parameter guessing.
  - **AI CLI Ready:** Section 8 includes a copy-paste prompt that directs an autonomous agent to execute the 4-step implementation (downloading reference CIFs, batch relaxing references, building the correction-free hull engine, and producing a head-to-head comparison against the DFT baseline).
