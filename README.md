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

---

## 🏗 Project Architecture

The screening pipeline evaluates candidates across multiple criteria:
1. **Bulk Thermodynamic Stability (Filter 1):** Relaxes candidate crystals using MACE-MP, constructs local chemical phase diagrams using Materials Project reference ground states, and computes energy above hull ($E_{\text{hull}}$).
2. **Acid Stability (Filter 2):** (Under active development) Evaluates dissolution resistance under acidic electrochemical conditions using Pourbaix diagrams.
3. **Surface & Electrocatalytic Activity (Filter 3):** (Under active development) Computes adsorption energies ($\Delta G_{\text{O}^*}$, $\Delta G_{\text{OH}^*}$, $\Delta G_{\text{OOH}^*}$) and theoretical overpotentials ($\eta_{\text{OER}}$).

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

---

## 📁 Directory Layout

```text
├── data/
│   ├── benchmarks/           # Candidate lists (candidates.csv)
│   ├── mp_cache/             # Offline compressed phase diagram references
│   └── raw_cifs/             # Input structures (benchmarks and generated CIFs)
├── docs/                     # Technical reports & compatibility analyses
├── results/
│   └── 01_bulk_stability/    # Relaxation summaries & relaxed CIF structures
├── scripts/                  # Executable pipeline stage runners
├── src/
│   ├── bulk_stability/       # Caching services & chemical space utilities
│   ├── filters/              # Filter implementations (MACE relaxer, hull analysis)
│   └── utils/                # Logging, I/O, and helper functions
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
* [Bulk Stability Compatibility Analysis](docs/bulk_stability_compatibility_analysis.md): Details thermodynamic corrections, pseudopotential handling, and mixing scheme adjustments for MLIP outputs compared against Materials Project DFT references.
