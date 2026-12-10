# High-Throughput Discovery of Iridium-Free Acidic OER Electrocatalysts
## Technical Architecture, Methodology, Usage Guide, Performance Analysis, and Improvement Roadmap

**Repository:** `Ir_Replacement_Project`   
**Link:** https://github.com/GitHubForCS50/Iridium_Catalyst_Replacement_Project.git  
**Status:** Final Technical Report  
**Last Updated:** 2026-12-10  

---

## Table of Contents

1. [Executive Summary, System Architecture & Usage Guide](#1-executive-summary-system-architecture--usage-guide)
2. [Stage 0: New Crystal Generation (`MatterGen`)](#2-stage-0-new-crystal-generation-mattergen)
3. [Filter 1: Bulk Thermodynamic Stability (`MACE-MP` + Convex Hull)](#3-filter-1-bulk-thermodynamic-stability-mace-mp--convex-hull)
4. [Filter 2: Electrochemical Acid Stability (Pourbaix Diagrams)](#4-filter-2-electrochemical-acid-stability-pourbaix-diagrams)
5. [Filter 3: Surface & Electrocatalytic OER Activity (`FAIRChem UMA` / `MACE-MP` + CHE)](#5-filter-3-surface--electrocatalytic-oer-activity-fairchem-uma--mace-mp--che)
6. [Pipeline Performance Analysis](#6-pipeline-performance-analysis)
7. [Efficiency–Accuracy Trade-Offs, Proposed Improvements & Validation Roadmap](#7-efficiencyaccuracy-trade-offs-proposed-improvements--validation-roadmap)
8. [Appendix: Quick-Reference Scientific Glossary](#8-appendix-quick-reference-scientific-glossary)

---

## 1. Executive Summary, System Architecture & Usage Guide

### 1.1 Project Motivation & Problem Statement

Green hydrogen production via **Proton Exchange Membrane Water Electrolysis (PEMWE)** relies on splitting water ($\text{H}_2\text{O}$) into hydrogen ($\text{H}_2$) and oxygen ($\text{O}_2$) inside a strongly acidic environment ($\text{pH} \approx 0\text{–}3$). The main kinetic bottleneck is the **Oxygen Evolution Reaction (OER)** at the anode:

$$2\,\text{H}_2\text{O} \longrightarrow \text{O}_2 + 4\,\text{H}^+ + 4\,e^-$$

Today, **iridium oxide ($\text{IrO}_2$)** is the only widely deployed commercial PEMWE anode catalyst that combines high OER activity with long-term survival in hot, strongly oxidizing acid. However, iridium is one of the rarest and most expensive elements on Earth, creating a hard supply bottleneck for terawatt-scale green hydrogen deployment.

Discovering earth-abundant replacement oxides using quantum-mechanical **Density Functional Theory (DFT)** alone is prohibitively slow: relaxing a single crystal, evaluating its bulk stability, cleaving multiple surface planes, and relaxing dozens of surface-adsorbate geometries with DFT can take **days to weeks on an HPC cluster per material**.

This repository (`Ir_Replacement_Project`) implements an end-to-end **AI-accelerated, multi-stage computational screening funnel**. It is the development repository, designed to run on a single workstation/laptop GPU (`NVIDIA RTX A1000`, 4 GB VRAM), but the ultimate goal is to adapt it to run on GPU clusters. It pairs a generative diffusion model (**MatterGen**) with fast Machine-Learning Interatomic Potentials (**MACE-MP** and **FAIRChem UMA**) and classical electrochemical thermodynamics (**Pymatgen Phase & Pourbaix Diagrams**):

1. **Stage 0 (Generation):** Invents novel 3D oxide crystal structures inside targeted earth-abundant chemical spaces using `MatterGen`.
2. **Filter 1 (Bulk Stability):** Relaxes atomic positions and lattice vectors with `MACE-MP` and checks whether the crystal can exist without spontaneously decomposing into competing solid phases ($E_{\text{hull}} \le 0.08\text{ eV/atom}$).
3. **Filter 2 (Acid Stability):** Constructs aqueous electrochemical phase diagrams (**Pourbaix diagrams**) across $\text{pH} \in [0, 3]$ and $U \in [1.23, 2.00]\text{ V}_{\text{RHE}}$ to reject materials that dissolve or corrode in acid ($\Delta G_{\text{pbx, max}} \le 0.10\text{ eV/atom}$).
4. **Filter 3 (Surface OER Activity):** Cleaves low-index crystal surfaces, attaches the three OER reaction intermediates ($*\text{OH}$, $*\text{O}$, $*\text{OOH}$), relaxes every slab and adsorbate configuration with `FAIRChem UMA (oc22)` (or `MACE-MP`), enforces strict post-relaxation geometric quality control, and computes the theoretical OER overpotential ($\eta_{\text{OER}} \le 0.50\text{ V}$).

> **Screening Campaign Summary:** Across **554** total structures tracked in `results/database/materials_db.csv` (**379** Materials Project benchmark oxides and **175** MatterGen-generated crystals), **373** pass Filter 1 (`346` MP, `27` MatterGen including `1` unconverged relaxation artifact), **149** pass both Filter 1 and Filter 2 (`139` MP, `10` MatterGen including `9` physically valid crystals), and **26** have been evaluated through Filter 3 with `FAIRChem UMA (oc22)` — comprising **100% (`9/9`) of all valid MatterGen dual-pass crystals** and **17 representative Materials Project benchmark oxides**. Overall, **4** entries pass all three filters: two iridium benchmark controls (`mp-1097041` $\text{IrO}_3$ at `0.311 V` and `mp-2723` $\text{IrO}_2$ at `0.359 V`) and two MatterGen hits (`matgen-00079` at `0.431 V` and `matgen-00064` at `0.434 V`), which post-relaxation matching identifies as **1 unique orthorhombic ($Cmmm$) $\text{TiMnO}_4$ polymorph** discovered twice independently. Six additional earth-abundant oxides sit within the `0.50–0.70 V` near-miss window prioritized for DFT+U follow-up.

---

### 1.2 End-to-End Pipeline Architecture

The flowchart below illustrates how crystal files flow from generation or benchmark downloads through the three sequential filters, how offline caches eliminate repeated API queries, and how every run is saved both independently and as an update to the cumulative master database.

```mermaid
flowchart TD
    A["Stage 0: MatterGen Diffusion<br/>(.venv-generative, CUDA)<br/>scripts/03_generate_crystals.py"] -->|"Validated CIFs<br/>data/raw_cifs/generated/"| C
    B["MP Benchmark Oxides<br/>(.venv-downloader)<br/>scripts/01_download_benchmark_cifs.py"] -->|"379 Benchmark CIFs<br/>data/raw_cifs/benchmarks/"| C

    C["Filter 1: Bulk Thermodynamic Stability<br/>(.venv, MACE-MP medium + MP2020 Hull)<br/>scripts/02_run_bulk_filter.py"]
    MP1[("Offline Bulk Cache<br/>data/mp_cache/*.json.gz<br/>(35 chemical systems)")] -.-> C

    C -->|"FAIL: E_hull > 0.08 eV/atom"| R1["Rejected (Unstable Bulk)"]
    C -->|"PASS: E_hull <= 0.08 eV/atom"| D["Filter 2: Acid Pourbaix Stability<br/>(.venv-downloader, Pymatgen Pourbaix)<br/>scripts/03_run_acid_filter.py"]
    MP2[("Offline Pourbaix Cache<br/>data/mp_cache/pourbaix/*.json.gz<br/>(61 chemical systems)")] -.-> D

    D -->|"FAIL: dG_pbx,max > 0.10 eV/atom"| R2["Rejected (Corrodes in Acid)"]
    D -->|"PASS: Dual-Pass Candidates"| E["Filter 3: Surface OER Activity<br/>(.venv-uma, FAIRChem UMA oc22 / MACE-MP)<br/>scripts/04_run_surface_filter.py"]
    GAS[("Cached Gas References<br/>H2O & H2 in 15 A box")] -.-> E

    E -->|"FAIL: eta_OER > 0.50 V or QC Fail"| R3["Rejected (Low OER Activity)"]
    E -->|"PASS: eta_OER <= 0.50 V"| F["Shortlisted OER Catalyst Candidates<br/>(Ready for Spin-Polarized DFT+U)"]

    C --> DB[("Persistent Master Database<br/>results/database/materials_db.csv & .json<br/>+ Immutable Run Snapshots results/runs/")]
    D --> DB
    E --> DB
```

#### Data Persistence & Provenance Architecture (`src/utils/run_manager.py`)
Data in this repository is saved in two separate places:

1. **Immutable Run Snapshots (`results/runs/<YYYY-MM-DD_HHMMSS>_<run_name>/`):** Every run of the pipeline creates a self-contained timestamped directory containing `run_manifest.json` (CLI parameters, timestamps, status), stage-specific CSV/JSON summaries, and `run_summary.csv`. Nothing in an earlier run folder is ever overwritten.
2. **Cumulative Master Database (`results/database/materials_db.csv` and `.json`):** Every real (non-mock) stage upserts its metrics into a single material-keyed table (`material_id`), preserving prior stage columns while updating newly computed stages. In Filter 3, `04_run_surface_filter.py` checkpoints both the run snapshot and the master database **after every single crystal**, so an unexpected crash, power loss, or OS reboot loses zero completed work. In Filters 1 and 2, per-crystal files (`_relaxed.cif`, `_relaxed_meta.json`, and Pourbaix caches) are written immediately as each crystal completes, while the batch snapshot CSV and master database upsert execute at the end of the run.

---

### 1.3 Repository Layout & Four-Environment Design

Because cutting-edge scientific Python libraries (`mattergen`, `mace-torch`, `mp-api`, and `fairchem-core`) enforce mutually incompatible `PyTorch`, `numpy`, and `pymatgen` dependency pins on Windows, the repository isolates them cleanly into **four dedicated virtual environments**:

| Virtual Environment | Primary Role | Key Verified Packages | Hardware Used |
| :--- | :--- | :--- | :--- |
| `.venv` | **Core Orchestrator & Filter 1** (MACE-MP bulk relaxation, hull evaluation, analysis, plotting, tests) | Python 3.12.7, `mace-torch 0.3.17`, `torch 2.15.0+cpu`, `ase 3.29.0`, `pymatgen 2026.10.24`, `pandas`, `matplotlib` | CPU |
| `.venv-downloader` | **Materials Project API & Filter 2** (bulk reference downloads, benchmark CIFs, Pourbaix evaluation) | `mp-api`, `pymatgen`, `monty`, `python-dotenv` | CPU + Network (cached offline) |
| `.venv-generative` | **Stage 0 Crystal Generation** (`MatterGen` reverse diffusion) | Python 3.12.7, `mattergen`, `torch 2.6.0+cu124` (CUDA) | GPU (`RTX A1000`, 4 GB) |
| `.venv-uma` | **Filter 3 Surface OER Screening** (`FAIRChem UMA oc22` GPU relaxations) | Python 3.12.7, `fairchem-core 2.26.0`, `torch 2.13.0+cu130` (CUDA), `ase 3.30.0`, `pymatgen 2026.10.24` | GPU (`RTX A1000`, 4 GB) |

#### Key Directory Map
* `configs/generative.yaml` — Central YAML configuration for Stage 0 (`MatterGen` model, diffusion guidance, geometric validation, and the 7 target chemical spaces).
* `src/generative/` — Stage 0 modules (`config.py`, `model_loader.py`, `sampler.py`, `validator.py`).
* `src/filters/bulk_stability/` — Filter 1 modules (`config.py`, `mp_cache.py`, `relaxer.py`, `hull.py`).
* `src/filters/acid_stability/` — Filter 2 modules (`config.py`, `pourbaix.py`).
* `src/filters/surface_activity/` — Filter 3 modules (`config.py`, `slabs.py`, `adsorbates.py`, `relaxer.py`, `oer.py`).
* `src/utils/` — Cross-cutting utilities (`run_manager.py`, `element_space.py`, `entry_extractor.py`).
* `scripts/` — Executable CLI entry points for each stage, master orchestration (`run_screening_pipeline.py`), and unattended overnight UMA screening (`run_overnight_surface_uma.py`).
* `data/` — Raw CIFs (`raw_cifs/benchmarks/`, `raw_cifs/generated/`), benchmark candidate metadata (`benchmarks/candidates.csv`), and offline Materials Project caches (`mp_cache/` and `mp_cache/pourbaix/`).
* `results/` — Relaxed structures, stage summaries, run snapshots (`results/runs/`), and the cumulative master database (`results/database/materials_db.csv`).
* `tests/` — Automated unit and end-to-end integration test suites (`pytest`).

---

### 1.4 Practical Usage Guide (Windows PowerShell)

All commands below are executed from the workspace root (`Ir_Replacement_Project/`). Prerequisites: a `.env` file containing `MP_API_KEY=<your_key>` (required only when querying un-cached chemical systems) and a Hugging Face login in `.venv-uma` for gated `facebook/UMA` weights (already cached locally under `%USERPROFILE%\.cache\fairchem`).

#### A. Stage 0 — Generate New Oxide Crystals
```powershell
# Generate 10 valid crystals in a specific chemical space (uses GPU in .venv-generative)
.\.venv-generative\Scripts\python scripts/03_generate_crystals.py --chemsys Ti-Mn-O --num-samples 10

# Distribute 50 samples randomly across all 7 default chemical spaces in configs/generative.yaml
.\.venv-generative\Scripts\python scripts/03_generate_crystals.py --total-samples 50
```

#### B. Run the Full 3-Filter Screening Pipeline (`run_screening_pipeline.py`)
```powershell
# Screen specific CIFs end-to-end using FAIRChem UMA (oc22) for Filter 3
.\.venv\Scripts\python scripts/run_screening_pipeline.py --run-name custom_test `
    --cifs data/raw_cifs/benchmarks/mp-2723.cif data/raw_cifs/generated/matgen-00064.cif `
    --surface-backend fairchem --surface-python .venv-uma\Scripts\python.exe

# Screen an entire folder of generated CIFs through Filters 1 -> 2 -> 3
.\.venv\Scripts\python scripts/run_screening_pipeline.py --run-name gen_screen `
    --input-dir data/raw_cifs/generated --surface-backend fairchem `
    --surface-python .venv-uma\Scripts\python.exe

# Fast mock smoke test (verifies orchestration without loading ML weights or editing DB)
.\.venv\Scripts\python scripts/run_screening_pipeline.py --test-mock --limit 2
```

#### C. Run Individual Filters Standalone
```powershell
# Filter 1: Relax and evaluate convex hull (default threshold = 0.08 eV/atom)
.\.venv\Scripts\python scripts/02_run_bulk_filter.py --input-dir data/raw_cifs/generated --threshold 0.08

# Filter 1 (Fast Re-Thresholding): Recompute hulls from already-relaxed CIFs without re-relaxing
.\.venv\Scripts\python scripts/02_run_bulk_filter.py --recompute-hull --threshold 0.08

# Filter 2: Run Pourbaix acid stability on all bulk-passing crystals
.\.venv-downloader\Scripts\python scripts/03_run_acid_filter.py --input-csv results/database/materials_db.csv

# Filter 3: Run tuned FAIRChem UMA (oc22) surface OER evaluation on specific crystals
.\.venv-uma\Scripts\python scripts/04_run_surface_filter.py --backend fairchem `
    --fairchem-model uma-s-1p2p1 --fairchem-task oc22 `
    --max-slabs 4 --max-sites 4 --max-steps 350 --cifs results/01_bulk_stability/relaxed_cifs/mp-2723_relaxed.cif
```

#### D. Unattended Overnight UMA Screening Queue (`run_overnight_surface_uma.py`)
Designed to be left running overnight and cleanly stopped with `Ctrl+C` at any time (progress is checkpointed after every crystal):
```powershell
# Run catch-up on any unprocessed CIFs, then interleave MP & MatterGen dual-pass crystals on GPU
.\.venv\Scripts\python scripts/run_overnight_surface_uma.py --limit 25 --mp-per-matgen 2

# Skip Stage 1/2 catch-up if the master database is already synchronized
.\.venv\Scripts\python scripts/run_overnight_surface_uma.py --skip-prep --limit 25 --mp-per-matgen 2
```

#### E. Automated Verification Suite
```powershell
# Run unit & end-to-end tests in core environment (14 tests across surface & E2E suites)
.\.venv\Scripts\python -m pytest tests/test_surface_activity.py tests/test_pipeline_e2e.py
```

---

## 2. Stage 0: New Crystal Generation (`MatterGen`)

### 2.1 Conceptual Explanation

Traditional materials screening searches *existing* databases (such as the Materials Project) of already-known crystal structures. However, the space of possible multi-element oxides is astronomically larger than what humans have ever synthesized. To explore truly **new** crystals, Stage 0 uses a **diffusion generative model** called **MatterGen** (developed by Microsoft Research).

Like image-generation AI (like Stable Diffusion), MatterGen works on the exact same physical principle — except instead of generating 2D pixels, it generates **3D periodic crystals**:
1. **Start from pure noise:** placing a random cloud of atoms inside a randomly shaped 3D box (the crystal *unit cell*).
2. **Iterative denoising (reverse diffusion):** Over hundreds of tiny steps, a neural network trained on hundreds of thousands of stable inorganic crystals nudges the atom types, their 3D fractional coordinates, and the 3×3 lattice vectors toward physically realistic bonding geometries and crystal symmetries.
3. **Conditional steering (Classifier-Free Guidance):** Rather than generating random minerals from across the whole periodic table, the network is constrained to a certain chemical space, e.g. *`Ti-Mn-O`*. A numerical knob called the **`diffusion_guidance_factor`** controls how aggressively the AI obeys that chemical instruction versus exploring diverse crystal features.

### 2.2 Target Chemical Spaces & Materials-Science Rationale

Why were the specific **7 oxide chemical spaces** listed in `configs/generative.yaml` chosen? Acidic OER catalysts face an inherent **stability–activity dilemma**:
* **Active $3d$ transition metals** ($\text{Mn}, \text{Fe}, \text{Co}, \text{Ni}, \text{Cr}$) have partially filled $d$-orbitals capable of binding oxygen intermediates strongly enough to catalyze water splitting — **but** on their own, their oxides rapidly dissolve in strong acid at high anode voltages.
* **Valve & post-transition metals** ($\text{Ti}, \text{Ta}, \text{Nb}, \text{Sn}, \text{Sb}$) form ultra-stable, corrosion-resistant oxide frameworks in acid (like $\text{TiO}_2$ and $\text{Ta}_2\text{O}_5$) — **but** they are electrically insulating and catalytically inactive by themselves.

The guiding hypothesis of this project is **mixed-metal stabilization**: embedding catalytically active $3d$ centers inside a corrosion-resistant valve-metal or antimony-tin oxide (ATO) host lattice. Every target space in `configs/generative.yaml` embodies this design principle:

| # | Chemical Space | Host / Passivating Matrix | Active Catalytic Metal(s) | Target Structural Motif & Rationale |
| :---: | :--- | :--- | :--- | :--- |
| 1 | `Ti-Mn-O` | Ti (valve metal) | Mn | Rutile / ramsdellite frameworks; Ti passivates the Mn lattice to suppress soluble permanganate ($\text{MnO}_4^-$) dissolution. |
| 2 | `Ta-Co-O` | Ta (valve metal) | Co | Trirutile / perovskite oxides; Ta provides extreme Pourbaix resistance to anchor active Co sites. |
| 3 | `Sn-Sb-Ni-O` | Sn, Sb (ATO conductor) | Ni | Antimony-doped tin oxide (ATO) provides electrical conductivity and acid stability for active Ni centers. |
| 4 | `Nb-Fe-O` | Nb (valve metal) | Fe | Columbite / rutile niobates; wide acid stability at $\text{pH} < 2$ with moderate intermediate binding. |
| 5 | `Ti-Ta-Co-O` | Ti + Ta (dual-valve) | Co | Quaternary dual-valve passivating matrix for stronger acid protection around Co. |
| 6 | `Ti-Cr-Mn-O` | Ti (valve metal) | Cr, Mn | Quaternary rutile solid solutions tuning electronic structure and OER overpotential. |
| 7 | `Ta-Sn-Mn-O` | Ta + Sn | Mn | High-covalency stannate/tantalate framework stabilizing Mn against anodic leaching. |

#### How to Expand the Chemical Space
The idea of this project is to generate as many unique new crystals as possible, so the chemical spaces can and should be expanded in the future use of this pipeline. Expanding Stage 0 to explore new chemistries (for example, `W-Mn-O`, `Zr-Co-O`, or `Ti-Sb-Fe-O`) requires only three steps:
1. **Add the space(s) to `configs/generative.yaml`** under `targets.default_chemical_spaces` (or pass `--chemsys W-Mn-O` directly on the CLI).
2. **Pre-cache Materials Project references** for the new elements using `.venv-downloader\Scripts\python scripts/00_download_mp_refs.py` (ensuring both the multi-element system *and* its unary elemental endpoints, especially `O`, are cached in `data/mp_cache/`). Filter 2 will automatically download and cache the corresponding Pourbaix diagram on first encounter.
3. **Run generation:** `.\.venv-generative\Scripts\python scripts/03_generate_crystals.py --chemsys W-Mn-O --num-samples 20`.

> **Important Practical Note on Chemical Space Complexity:** MatterGen's `chemical_system` checkpoint accepts any arbitrary combination of elements covered during training (most of the periodic table). However, moving from ternary (3-element) to quaternary (4-element) or quinary (5-element) spaces combinatorially increases the number of competing phases on the convex hull and Pourbaix diagram, and increases the probability of low-symmetry `P1` generated cells with larger unit cells (which slow down Filter 3 surface screening).

### 2.3 Code Implementation & Model Architecture

Stage 0 is implemented across four modular files:
* **`src/generative/config.py`**: Loads `configs/generative.yaml` into typed dataclasses (`ModelConfig`, `SamplingConfig`, `ValidationConfig`, `OutputConfig`).
* **`src/generative/model_loader.py`**: Downloads/caches the `microsoft/mattergen` Hugging Face checkpoint (`pretrained_name: "chemical_system"`) into `models/mattergen_checkpoints/` and detects CUDA availability.
* **`src/generative/sampler.py` (`CrystalSampler`)**: Orchestrates in-process `MatterGen` reverse diffusion (`CrystalGenerator`), writes verified CIFs sequentially as `matgen-00001.cif`, `matgen-00002.cif`, ..., scanning both `data/raw_cifs/generated/` and `results/01_bulk_stability/relaxed_cifs/` so IDs never collide across batches.
* **`src/generative/validator.py` (`CrystalValidator`)**: Applies fast, deterministic pre-screening before any structure is written to disk:
  1. **Volume per atom bounds:** $8.0 \le V/N \le 45.0\text{ \AA}^3/\text{atom}$ (rejects collapsed or exploded vacuum cells).
  2. **Minimum interatomic distance:** $d_{\min} \ge 1.2\text{ \AA}$ (rejects overlapping atomic coordinates that would crash MACE relaxation).
  3. **Oxide enforcement:** Rejects structures missing oxygen (`require_oxygen: true`).
  4. **Strict chemical-system enforcement:** `enforce_chemsys: true` verifies that every atom in the generated structure belongs strictly to the requested chemical space (catching generative element hallucinations).
  5. **In-flight structural deduplication (Shadow/Audit Mode):** Uses $O(1)$ reduced-formula hashing plus `pymatgen.analysis.structure_matcher.StructureMatcher` (`ltol=0.2, stol=0.3, angle_tol=5.0`) against all existing generated, relaxed, and benchmark CIFs. In `audit_mode: true`, suspected duplicates are logged and tagged rather than immediately discarded (see Validation below).

### 2.4 Tunable Parameters

| Parameter | Location | Current Default | Effect of Increasing / Tightening | Effect of Decreasing / Loosening |
| :--- | :--- | :---: | :--- | :--- |
| `pretrained_name` | `configs/generative.yaml` (`model`) | `"chemical_system"` | Switching to `"chemical_system_energy_above_hull"` also steers toward low $E_{\text{hull}}$, potentially increasing Filter 1 yield at the cost of lower structural novelty. | Switching to `"mattergen_base"` removes compositional conditioning (untargeted exploration). |
| `diffusion_guidance_factor` | `configs/generative.yaml` (`sampling`) | `1.6` | **Higher ($\ge 2.0$):** Forces stricter adherence to target composition, but causes **mode collapse** (generating identical common prototypes repeatedly). | **Lower ($1.0\text{–}1.3$):** Higher polymorph diversity and novelty, but more off-target or disordered structures that fail validation. |
| `batch_size` | `configs/generative.yaml` (`sampling`) | `2` | Faster GPU throughput per crystal, but risks CUDA Out-Of-Memory (OOM) on 4 GB GPUs. | Lower VRAM usage, slightly slower wall time per crystal. |
| `min_interatomic_distance` | `configs/generative.yaml` (`validation`) | `1.2` Å | Rejects tight covalent/peroxo O–O bonds or strained structures early. | Lets severely clashing atoms into MACE, risking relaxation blow-up. |
| `min/max_volume_per_atom` | `configs/generative.yaml` (`validation`) | `8.0` / `45.0` Å³/at | Narrower window enforces dense oxides; may reject nanoporous or layered frameworks. | Wider window admits unphysical gas-like or collapsed cells. |
| `audit_mode` | `src/generative/config.py` (`ValidationConfig`) | `True` | `False` (hard reject): drops predicted duplicates before relaxation — **risks 40% false-positive loss of novel crystals**. | `True` (shadow audit): keeps all valid crystals for MACE relaxation and logs telemetry. |

### 2.5 Validation Status (Stage 0)

Stage 0 underwent an explicit **112-crystal overnight generation & pre-relaxation deduplication benchmark** (`scripts/run_overnight_benchmark.py`, logged in `results/uniqueness_benchmark/benchmark_summary.md` and `docs/generation_step_2026-11-24.md`):

* **Throughput:** Generating a valid crystal took **113.7 s/crystal** on average (total 212.3 min for 112 crystals on the 4 GB RTX A1000), whereas in-flight uniqueness checking took **4.7 ms** (0.004% overhead) and downstream MACE relaxation took **14.7 s/crystal**.
* **Mode Collapse Identified & Mitigated:** Early tests at `diffusion_guidance_factor = 2.0` produced exact duplicate prototypes (`matgen-00002` and `matgen-00003`, both cubic $\text{Ti}_3\text{MnO}_4$). Lowering guidance to `1.6` (with `1.2–1.3` recommended for maximum diversity in simple ternaries) substantially reduced duplicate collapse.
* **Pre-Relaxation Deduplication Confusion Matrix:** Comparing pre-relaxation `StructureMatcher` predictions against post-MACE-relaxation ground truth gave **TP = 6, FP = 4, TN = 102, FN = 0** (Recall = 100%, Precision = 60%, **False Discovery Rate = 40%**). Because unrelaxed structures can look geometrically close before diverging into distinct local minima during MACE relaxation, hard early rejection would have saved only **88.3 seconds** total while destroying **4 genuinely unique novel crystals**. Consequently, `audit_mode = True` was retained as the validated default.
* **Remaining Gap:** The `chemical_system_energy_above_hull` checkpoint of the model has not yet been benchmarked head-to-head against `chemical_system` checkpoint used now. The `chemical_system_energy_above_hull` model version already contains a constraint to only generate crystals with energy above hull below certain threshold. The trade-offs of using this more restrictive checkpoint instead of the present one should be investigated.

---

## 3. Filter 1: Bulk Thermodynamic Stability (`MACE-MP` + Convex Hull)

### 3.1 Conceptual Explanation

Before evaluating whether a crystal can act as an effective catalyst, a more fundamental requirement must be verified: **whether the crystal structure is thermodynamically capable of existing without decomposing.**

In mechanical engineering, a structure sits in static equilibrium when the net force on every node is zero and its potential energy is at a local minimum. Atoms in a crystal obey the same rule, governed by quantum mechanics. However, computing quantum-mechanical forces with **Density Functional Theory (DFT)** is slow. Instead, Filter 1 uses a **Machine-Learning Interatomic Potential (MLIP)** called **MACE-MP** — a graph neural network trained on ~1.5 million DFT crystal snapshots (the `MPtrj` dataset) that predicts total energy, atomic forces, and lattice stresses **1,000–10,000× faster than DFT** at near-DFT accuracy.

Filter 1 works in two steps:
1. **Geometry Relaxation (Stress & Force Minimization):** Starting from a raw crystal, the optimizer moves both the atoms *and* the 3D box shape (`FrechetCellFilter`) until the largest residual force on any atom drops below `0.05 eV/Å`.
2. **Convex Hull Stability ($E_{\text{hull}}$):** Even when a crystal sits in a local mechanical minimum, a mixture of *other* known phases with the same overall chemical composition can possess a lower total energy. On an energy-versus-composition plot, the lower geometric envelope connecting the lowest-energy known phases—analogous to stretching a tight boundary beneath all ground-state points—defines the **thermodynamic convex hull**.
   * The vertical energy distance from a candidate crystal down to this convex hull is the **Energy Above Hull ($E_{\text{hull}}$, in eV/atom)**:
     $$E_{\text{hull}}(\mathbf{x}) = E(\mathbf{x}) - \min_{\{c_j\}} \sum_{j} c_j \, E(\mathbf{r}_j) \quad \text{subject to} \quad \sum_j c_j \mathbf{r}_j = \mathbf{x},\; c_j \ge 0$$
   * $E_{\text{hull}} = 0.00\text{ eV/atom}$ means the crystal is a **true thermodynamic ground state**.
   * Small positive values ($0 < E_{\text{hull}} \le 0.08\text{ eV/atom}$) indicate **metastable phases** — like diamond relative to graphite, they are slightly higher in energy than competing phases, yet many real, synthesizable catalysts exist in this window (for scale, room-temperature thermal energy $k_B T \approx 0.026\text{ eV}$).
   * Large values ($E_{\text{hull}} \gg 0.08\text{ eV/atom}$) mean the crystal is thermodynamically unstable and would decompose during synthesis into its competing decomposition products.

> **Role of Spin-Polarized DFT+U:** In standard DFT (GGA/PBE), electrons are approximated as a delocalized electron density. This approximation performs well for empty-shell valve metals ($\text{Ti}^{4+}, \text{Ta}^{5+}, \text{Nb}^{5+}$), but loses accuracy for magnetic $3d$ transition metals ($\text{Fe}, \text{Co}, \text{Ni}, \text{Mn}$), where electrons localize tightly in $d$-orbitals and carry magnetic spins (up vs. down). The Materials Project addresses this using **spin-polarized DFT+U** (adding a Hubbard $U$ penalty for electron self-interaction) and empirical **MP2020 compatibility energy shifts** so that GGA and GGA+U energies can be compared on the same convex hull. Because MACE-MP does not explicitly track electron spin states, $3d$ magnetic oxides exhibit slightly higher energy variance against DFT than valve-metal oxides.

### 3.2 Code Implementation & Model Architecture

* **`src/filters/bulk_stability/relaxer.py` (`relax_crystal`)**:
  * Loads `mace_mp(model="medium")` via `mace-torch` (using `float64` on CPU, `float32` on CUDA).
  * Wraps the ASE `Atoms` object in `ase.filters.FrechetCellFilter` (simultaneously relaxing atomic positions and cell lattice parameters/angles) and optimizes with the `ase.optimize.FIRE` damped-dynamics solver (`fmax=0.05 eV/Å`, `max_steps=200`).
  * Saves `<id>_relaxed.cif` and `<id>_relaxed_meta.json` (total energy, energy/atom, max force, wall time, convergence flag).
* **`src/filters/bulk_stability/hull.py` (`evaluate_bulk_stability`)**:
  * Loads competing Materials Project reference phases offline from `data/mp_cache/<chemsys>.json.gz` (35 cached chemical subsystems downloaded once via `scripts/00_download_mp_refs.py` using `src/filters/bulk_stability/mp_cache.py`).
  * Constructs a `pymatgen` `ComputedStructureEntry` from the MACE relaxed energy and automatically infers canonical MP2020 Hubbard-$U$ / anion parameters (`build_candidate_parameters`) so `MaterialsProject2020Compatibility(check_potcar=False)` can place the MACE energy onto the Materials Project DFT energy scale.
  * Builds `pymatgen.analysis.phase_diagram.PhaseDiagram(competing_entries + [candidate_entry])` to extract `e_hull_ev_per_atom`, `e_form_per_atom_ev` ($\Delta H_f$, passed downstream to Filter 2), `decomposition_products`, and `bulk_pass = (e_hull <= 0.08)`.
* **`scripts/02_run_bulk_filter.py`**: Batch runner supporting both fresh relaxation and `--recompute-hull` (which re-evaluates convex hulls and thresholds across hundreds of already-relaxed crystals in under a minute).

### 3.3 Tunable Parameters

| Parameter | Location | Current Default | Effect of Increasing / Tightening | Effect of Decreasing / Loosening |
| :--- | :--- | :---: | :--- | :--- |
| `e_hull_threshold` (`--threshold`) | `hull.py` / `02_run_bulk_filter.py` | `0.08` eV/atom | **Higher ($0.10\text{–}0.12$):** Captures nearly all metastable oxides (`96.6%` benchmark recall at `0.10`), but passes more unstable AI structures to Filters 2–3. | **Lower ($0.05$):** Stricter purity, but causes high false-negative rate (`35.4%` benchmark loss) due to MACE's `+23.8 meV/atom` positive bias. |
| `model_size` | `relaxer.py` (`--model-size`) | `"medium"` | `"large"`: Slightly improved force/energy accuracy at ~2× slower CPU relaxation time. | `"small"`: Faster screening (~1.5–2× speedup) with slightly larger energy scatter on complex oxides. |
| `fmax` | `relaxer.py` (`--fmax`) | `0.05` eV/Å | Tighter (`0.01–0.02`): Cleaner forces and exact equilibrium geometry, more FIRE steps. | Looser (`0.10`): Faster, but risks inaccurate total energies and noisy cell volumes. |
| `max_steps` | `relaxer.py` (`--steps`) | `200` | More steps (`300–500`) helps large disordered AI cells reach convergence instead of terminating early. | Fewer steps (`100`) caps runtime per crystal, increasing unconverged structures. |
| `DEFAULT_MAX_E_ABOVE_HULL` (cache) | `bulk_stability/config.py` | `0.10` eV/atom | Caching more competing phases ensures complete phase diagrams at slight storage cost. | Too tight may miss near-hull polymorphs. |

### 3.4 Validation Status & Calibration Adjustments (Filter 1)

Filter 1 is the **most thoroughly validated stage** in the repository. It was quantitatively benchmarked on **379 Materials Project oxide structures** spanning all target elements (`docs/bulk_stability_filter_analysis.md`, `results/01_bulk_stability/analysis/bulk_stability_metrics.json`):

* **Quantitative Agreement vs. DFT:** Across all 379 benchmark oxides, MACE-MP (`medium`) + MP2020 compatibility achieved a **Mean Absolute Error (MAE) of `25.9 meV/atom`** (matching room-temperature thermal energy $k_B T \approx 25.7\text{ meV}$), **RMSE = `40.0 meV/atom`**, and a consistent **systematic positive bias of `+23.8 meV/atom`**.
* **Why the Threshold Was Calibrated from `0.05` to `0.08 eV/atom`:**
  * Every one of the 379 MP benchmarks had a DFT hull energy $\le 0.05\text{ eV/atom}$ (mean `18.6 meV/atom`).
  * At the original strict cutoff of **`0.05 eV/atom`**, only **64.6% (`245/379`)** passed because MACE's `+23.8 meV/atom` upward shift pushed legitimate oxides sitting at $0.03\text{–}0.05\text{ eV/atom}$ in DFT slightly over `0.05 eV/atom` (including rutile $\text{TiO}_2$, `mp-2657`, at `0.05015 eV/atom`).
  * Accounting directly for the measured `+24 meV/atom` bias, calibrating the threshold to **`0.08 eV/atom`** increased benchmark recall from **64.6% to 91.3% (`346/379`)** while remaining selective on generated crystals (`15.4%` raw pass rate on MatterGen structures).
* **Element-Specific Accuracy Pattern:** Non-magnetic valve and post-transition oxides agreed closely with DFT (`Nb`: MAE `12.6 meV/at`, `Ta`: `14.6 meV/at`, `Sb`: `17.4 meV/at`, `Sn`: `22.8 meV/at`, `Ir`: `2.5 meV/at`), whereas open-shell magnetic $3d$ oxides drove the largest positive biases (`Co`: MAE `35.4 meV/at`, `Ni`: `32.0 meV/at`, `Fe`: `27.1 meV/at`, `Mn`: `25.2 meV/at`).
* **Known Limitations Discovered During Validation:** (1) Mixing MACE energies with DFT reference hulls via empirical MP2020 corrections causes the `+23.8 meV/atom` systematic offset (a pure-MACE self-consistent hull design is documented in Section 7); (2) `hull.py` does not yet reject unconverged/exploded relaxations (leading to `matgen-00071`, Section 6.2); and (3) three quaternary cache files lacked unary oxygen entries (Section 6.2).
* **Compatibility Concerns:** As mentioned before, an extra care must be given to think about the compatibility of the comparisons between total energies. The total energy is always measured relative to a base line and different computational approaches use different base lines. Different DFTs add different corrections, so naive comparisons between them are not possible. This must be kept in mind when trying new models for relaxation than MACE.

---

## 4. Filter 2: Electrochemical Acid Stability (Pourbaix Diagrams)

### 4.1 Conceptual Explanation

Passing Filter 1 only guarantees that a solid crystal is stable **in dry vacuum or air**. Inside a PEM water electrolyzer, however, the anode catalyst is immersed in strong acid ($\text{pH} = 0\text{–}3$) while an external power supply extracts electrons at high potential ($U = 1.23\text{–}2.00\text{ V}$). Under these strongly oxidizing conditions, many thermodynamically stable solids **corrode or dissolve into water** as aqueous ions (for instance, solid manganese oxide dissolving into permanganate ions $\text{MnO}_4^-$ in water, or iron oxide leaching $\text{Fe}^{3+}$).

A **Pourbaix diagram** is an **electrochemical phase map** with **acidity ($\text{pH}$)** on the horizontal axis and **electrical potential ($E$)** on the vertical axis—analogous to how a pressure–temperature phase diagram indicates whether water is solid, liquid, or vapor. At every $(\text{pH}, U)$ coordinate, equilibrium thermodynamics determines which combination of solid phases and dissolved ions has the lowest Gibbs free energy:

* **RHE vs. SHE Voltage Scales:** Electrochemists measure voltage relative to the **Standard Hydrogen Electrode (SHE)**, which stays fixed, or the **Reversible Hydrogen Electrode (RHE)**, which shifts automatically with pH so that water splitting always begins at exactly $1.23\text{ V}_{\text{RHE}}$ regardless of acidity. The two scales are linked at room temperature ($298.15\text{ K}$) by the **Nernst relation**:
  $$E_{\text{SHE}} = E_{\text{RHE}} - \frac{2.303\,R T}{F}\,\text{pH} \approx E_{\text{RHE}} - 0.05916\,\text{pH}$$
* **Pourbaix Decomposition Energy ($\Delta G_{\text{pbx}}$):** At each grid point $(\text{pH}, E_{\text{SHE}})$, the filter computes the thermodynamic driving force for a candidate solid to dissolve or transform into the most stable aqueous/solid equilibrium products:
  $$\Delta G_{\text{pbx}}(\text{pH}, E_{\text{SHE}}) = \Delta G_{\text{pbx}}(\text{candidate}) - \Delta G_{\text{pbx}}(\text{equilibrium hull})$$
  * $\Delta G_{\text{pbx}} = 0.00\text{ eV/atom}$ means the material is **thermodynamically immune** to corrosion at that operating point.
  * $0 < \Delta G_{\text{pbx}} \le 0.10\text{ eV/atom}$ represents a standard **electrochemical metastability window** — materials inside this margin often survive experimentally via slow dissolution kinetics or thin self-passivating oxide skins (e.g., passive $\text{TiO}_2$ or $\text{Ta}_2\text{O}_5$ surface films).
  * $\Delta G_{\text{pbx}} > 0.10\text{ eV/atom}$ indicates a strong thermodynamic driving force for rapid corrosion/dissolution.

Because a catalyst must survive across the *entire* acidic OER operating window, Filter 2 evaluates $\Delta G_{\text{pbx}}$ on a dense grid covering **$\text{pH} \in [0.0, 3.0]$** (step `0.25`, 13 values) and **$U \in [1.23, 2.00]\text{ V}_{\text{RHE}}$** (step `0.05 V`, 17 values, yielding **221 grid points** per material) and checks the **worst-case maximum**:

$$\text{acid\_pass} \iff \max_{(\text{pH},\, U) \in \text{Grid}} \Delta G_{\text{pbx}}(\text{pH}, U) \le 0.10\text{ eV/atom}$$

### 4.2 Code Implementation & Model Architecture

* **No Trained ML Model Inside Filter 2:** Filter 2 itself is **100% deterministic classical thermodynamics** powered by `pymatgen.analysis.pourbaix_diagram.PourbaixDiagram`. Competing solid phases come from Materials Project DFT, and aqueous ion free energies come from experimental NIST/NBS thermochemical tables calibrated to MP DFT inside Pymatgen.
* **Key Modules:**
  * `src/filters/acid_stability/config.py`: Defines `GridConfig` (`ph_min=0.0, ph_max=3.0, ph_step=0.25`, `potential_rhe_min=1.23, potential_rhe_max=2.00, potential_step=0.05`) and `AcidFilterConfig` (`ion_concentration_M=1e-6`, `filter_solids=True`, `stability_threshold_ev_per_atom=0.10`, `cache_dir="data/mp_cache/pourbaix"`).
  * `src/filters/acid_stability/pourbaix.py` (`evaluate_acid_stability`):
    * Extracts normalized non-H/O metal fractions (`non_ho_composition`) and loads cached Pourbaix reference entries from `data/mp_cache/pourbaix/<chemsys>.json.gz` (61 cached systems; queries `MPRester.get_pourbaix_entries()` only on cache miss).
    * Supports two evaluation modes:
      1. **`mode="generated"` (default whenever `e_form_per_atom_ev` is present in the database):** Constructs a `PourbaixEntry` directly from the candidate's Filter 1 formation energy (`make_generated_entry`), inserts it into the cached Pourbaix diagram (replacing any entry with the same ID), and evaluates all 221 $(\text{pH}, U)$ points offline in ~0.2–1.5 seconds.
      2. **`mode="mp-id"`:** Fetches the native MP2020 DFT entry directly from the Materials Project API when no formation energy is provided.
    * Records `delta_g_pbx_min`, `delta_g_pbx_mean`, `delta_g_pbx_max`, `stable_everywhere` ($\Delta G_{\text{pbx, max}} \le 10^{-6}$), and the list of competing `equilibrium_species`.
  * `scripts/03_run_acid_filter.py`: Runs in `.venv-downloader` over `materials_db.csv` or a Stage 1 CSV, automatically skipping structures that failed Filter 1 unless overridden.

### 4.3 Tunable Parameters

| Parameter | Location | Current Default | Effect of Increasing / Tightening | Effect of Decreasing / Loosening |
| :--- | :--- | :---: | :--- | :--- |
| `stability_threshold_ev_per_atom` | `AcidFilterConfig` (`--threshold`) | `0.10` eV/atom | **Higher ($0.20\text{–}0.50$):** Admits more kinetically passivated oxides (e.g., materials that leach a minor element to form a stable surface shell), at the risk of passing dissolving materials. | **Lower ($0.00\text{–}0.05$):** Demands near-absolute thermodynamic immunity; rejects useful metastable catalysts. |
| `potential_rhe_max` | `GridConfig` (`--potential-max`) | `2.00` V vs. RHE | Higher voltage (`2.20 V`) stresses extreme high-current-density PEMWE operation (accelerating transpassive dissolution like $\text{RuO}_2 \to \text{RuO}_4$). | Lower voltage (`1.60–1.80 V`) represents moderate OER operation and passes significantly more Mn/Co/Fe oxides. |
| `ph_min` / `ph_max` | `GridConfig` | `0.0` / `3.0` | Raising `ph_min` (e.g. `pH 1–3`) reflects milder acid environments; lowering to `0.0` enforces harsh concentrated-acid PEMWE survival. | Narrowing the pH range reduces worst-case penalties at extreme acidity. |
| `ion_concentration_M` | `AcidFilterConfig` (`--ion-conc`) | `1e-6` M | Higher dissolved ion concentration (`1e-4 M`) makes solid phases look slightly more stable (via Le Chatelier's principle / Nernst log term). | Lower (`1e-8 M`) represents ultra-pure flowing electrolyte and penalizes dissolution slightly more strongly. |
| `ph_step` / `potential_step` | `GridConfig` | `0.25` / `0.05` V | Finer grid gives smoother boundary resolution (negligible effect on worst-case corners since $\Delta G_{\text{pbx}}$ is piecewise linear). | Coarser grid speeds up large batches slightly with almost zero change in `max` value. |

### 4.4 Validation Status (Filter 2)

Transparent assessment of what has — and has **not** — been validated for Filter 2:

* **What IS verified:**
  * Unit and integration tests verify RHE-to-SHE conversion, non-H/O composition normalization, offline caching, and deterministic evaluation across all 221 grid points (`0` errors across all `373` bulk-passing structures in `materials_db.csv`).
  * Qualitative physical sanity checks match textbook electrochemistry: $\text{IrO}_2$ (`mp-2723`) and $\text{IrO}_3$ (`mp-1097041`) are thermodynamically immune across the full window ($\Delta G_{\text{pbx, max}} = 0.000\text{ eV/atom}$), whereas rutile $\text{RuO}_2$ (`mp-825`) fails at high potential ($\Delta G_{\text{pbx, max}} = 1.132\text{ eV/atom}$, correctly reflecting its well-known experimental anodic corrosion to volatile/soluble $\text{RuO}_4$ above $\sim 1.4\text{ V}_{\text{RHE}}$). Similarly, valve-metal frameworks (`Nb`, `Ti`, `Sn`, `Ta`) exhibit far higher pass rates than unprotected `Mn` or `Cr` oxides (Section 6.3).
* **What has NOT yet been formally validated (Critical Nuances):**
  1. **Upstream MACE Energy Propagation:** Even though the Pourbaix engine itself uses **no trained ML model**, in `mode="generated"` (which is automatically selected for all `matgen` *and* DB-evaluated MP rows because `bulk_e_form_per_atom_ev` is populated by Filter 1), Filter 2 injects **MACE-MP's formation energy** into a **Materials Project DFT Pourbaix diagram**. Consequently, MACE's `+23.8 meV/atom` systematic upward bias (and up to `+35 meV/atom` on Co/Ni/Fe) shifts $\Delta G_{\text{pbx}}$ upward by the same amount, potentially rejecting borderline materials sitting near `0.07–0.10 eV/atom` in true DFT. A systematic MACE-fed vs. pure-DFT Pourbaix comparison has not yet been run (proposed in Section 7.3).
  2. **Thermodynamics vs. Corrosion Kinetics:** Pourbaix diagrams only measure bulk thermodynamic equilibrium; they cannot predict *dissolution rates* or *kinetically self-passivating surface layers* (a major active research topic in acidic OER). The reference script `reference_repos/acid_stability/Acid_stability-main/validate_previous.py` only compares against a prior computational solid-retention screen, not experimental ICP-MS dissolution measurements.

---

## 5. Filter 3: Surface & Electrocatalytic OER Activity (`FAIRChem UMA` / `MACE-MP` + CHE)

### 5.1 Conceptual Explanation

A material that survives bulk synthesis (Filter 1) and resists dissolution in acid (Filter 2) may still be catalytically inactive—rutile $\text{TiO}_2$ and $\text{SnO}_2$ pass both filters readily, yet exhibit negligible OER activity. Catalysis occurs on the **exposed 2D crystal surface**, where water molecules bind, shed protons and electrons, and eventually release $\text{O}_2$ gas.

#### The 4-Step OER Mechanism & Binding-Strength Balance
In the standard **Adsorbate Evolution Mechanism (AEM)**, converting two $\text{H}_2\text{O}$ molecules into one $\text{O}_2$ molecule proceeds through four sequential proton-coupled electron transfer steps on an active surface site (denoted $*$):

1. $\text{H}_2\text{O} + * \longrightarrow *\text{OH} + \text{H}^+ + e^-$ $\qquad (\Delta G_1 = \Delta G_{*\text{OH}})$
2. $*\text{OH} \longrightarrow *\text{O} + \text{H}^+ + e^-$ $\qquad (\Delta G_2 = \Delta G_{*\text{O}} - \Delta G_{*\text{OH}})$
3. $*\text{O} + \text{H}_2\text{O} \longrightarrow *\text{OOH} + \text{H}^+ + e^-$ $\qquad (\Delta G_3 = \Delta G_{*\text{OOH}} - \Delta G_{*\text{O}})$
4. $*\text{OOH} \longrightarrow * + \text{O}_2 + \text{H}^+ + e^-$ $\qquad (\Delta G_4 = 4.92\text{ eV} - \Delta G_{*\text{OOH}})$

The four reaction free energies necessarily sum to the exact experimental free energy required to split two water molecules: $\Delta G_1 + \Delta G_2 + \Delta G_3 + \Delta G_4 = 4.92\text{ eV}$ (which equals $4 \times 1.23\text{ eV}$, defining water's thermodynamic equilibrium voltage $U_{\text{eq}} = 1.23\text{ V}$).

* **Overpotential ($\eta_{\text{OER}}$):** The four reaction steps can be visualized as a four-step energy staircase totaling `4.92 eV` in height (Figure 5). An **ideal catalyst** distributes this climb into four equal steps of `1.23 eV` each, meaning that an applied potential of $1.23\text{ V}$ eliminates all thermodynamic barriers ($\eta_{\text{OER}} = 0\text{ V}$). On any real surface, however, the step heights are uneven:
  * If the surface binds oxygen intermediates **too weakly** (like $\text{TiO}_2$), steps 1 or 2 create a steep thermodynamic barrier ($\Delta G_2 = 2.07\text{ eV}$).
  * If the surface binds intermediates **too strongly** (like $\text{Nb}/\text{Ta}$ sub-surfaces), the surface traps oxygen tightly and steps 3 or 4 become the bottleneck ($\Delta G_4 > 2.5\text{ eV}$).
  * The **Potential-Determining Step (PDS)** is whichever of the four steps is tallest, $\max(\Delta G_1, \Delta G_2, \Delta G_3, \Delta G_4)$. The extra voltage needed *beyond* $1.23\text{ V}$ to make that hardest step go downhill is the **theoretical overpotential**:
    $$\eta_{\text{OER}} = \frac{\max(\Delta G_1, \Delta G_2, \Delta G_3, \Delta G_4)}{e} - 1.23\text{ V}$$
  * Lower $\eta_{\text{OER}}$ corresponds to lower wasted electrical energy and higher catalytic activity. Because of universal **adsorbate scaling relations** ($\Delta G_{*\text{OOH}} \approx \Delta G_{*\text{OH}} + 3.2\text{ eV}$ on conventional oxides), even the best single-site AEM catalysts face a theoretical lower floor around $\eta_{\text{OER}} \approx 0.30\text{–}0.37\text{ V}$.

![CHE OER Free-Energy Staircase](figures/05_oer_free_energy_diagram.png)
*Figure 5: Quantitative CHE free-energy profiles at the equilibrium potential $U = 1.23\text{ V}_{\text{RHE}}$ computed with FAIRChem UMA (`oc22`). An ideal catalyst (dashed black) remains flat at zero energy. Active `mp-2723` $\text{IrO}_2$ ($\eta = 0.36\text{ V}$) and generated `matgen-00064` $\text{TiMnO}_4$ ($\eta = 0.43\text{ V}$) exhibit small uphill barriers, whereas inactive rutile `mp-2657` $\text{TiO}_2$ incurs a steep `+0.84 eV` barrier on the $*\text{OH} \to *\text{O}$ step ($\eta = 0.84\text{ V}$).*

#### The Computational Hydrogen Electrode (CHE) Formulation
Directly simulating solvated protons ($\text{H}^+$) and electrons ($e^-$) in explicit liquid water is computationally prohibitive. Nørskov's **Computational Hydrogen Electrode (CHE)** framework avoids this requirement: at $U = 0\text{ V}_{\text{RHE}}$, a proton–electron pair $(\text{H}^+ + e^-)$ is in exact thermodynamic equilibrium with half a hydrogen gas molecule ($\frac{1}{2}\text{H}_2$). Therefore, every intermediate's adsorption energy can be referenced solely to isolated gas-phase $\text{H}_2\text{O}$ and $\text{H}_2$ molecules computed with the *same* MLIP calculator, plus standard zero-point energy and entropy corrections ($\Delta\text{ZPE} - T\Delta S$):

$$\Delta G_{\text{ads}} = \bigl(E_{\text{slab+ads}} - E_{\text{clean slab}} - E_{\text{ref}}(\text{H}_2\text{O}, \text{H}_2)\bigr) + (\Delta\text{ZPE} - T\Delta S)$$

where $E_{\text{ref}}(*\text{OH}) = E_{\text{H}_2\text{O}} - \frac{1}{2}E_{\text{H}_2}$, $E_{\text{ref}}(*\text{O}) = E_{\text{H}_2\text{O}} - E_{\text{H}_2}$, and $E_{\text{ref}}(*\text{OOH}) = 2E_{\text{H}_2\text{O}} - \frac{3}{2}E_{\text{H}_2}$. Notably, $\text{O}_2$ gas—which is prone to large systematic errors in both DFT and MLIPs—is **never directly computed**; step 4 is closed using the exact experimental water-splitting energy (`4.92 eV`).

### 5.2 Code Implementation & Model Architecture

Filter 3 lives in (`src/filters/surface_activity/` + `scripts/04_run_surface_filter.py`):

1. **Bulk Standardization & Multi-Slab Triage (`slabs.py`):**
   * Standardizes the relaxed bulk crystal (`SpacegroupAnalyzer` primitive cell reduction) and enumerates all unique low-index Miller planes up to `max_miller_index = 1` (e.g., `(100)`, `(001)`, `(110)`, `(101)`, `(111)`) with `min_slab_size_A = 10.0 Å` and `min_vacuum_size_A = 15.0 Å`.
   * Deduplicates slabs and ranks them deterministically: **symmetric slabs first → stoichiometric slabs → lowest Miller index norm ($h^2+k^2+l^2$) → smallest atom count → smallest surface area**, falling back gracefully to asymmetric slabs for low-symmetry `P1` MatterGen structures.
2. **Active-Site Detection & Adsorbate Placement (`adsorbates.py`):**
   * Uses `pymatgen.analysis.adsorption.AdsorbateSiteFinder` across `ontop`, `bridge`, and `hollow` geometries (`height_A = 2.0 Å`), deduplicates laterally equivalent sites under 2D periodic boundary conditions (`deduplicate_tolerance_A = 0.35 Å`), and prioritizes **exposed surface metal sites** (`prefer_metal_sites = True`) over bare lattice oxygen sites.
   * Places `OH`, `O`, and `OOH` molecules on up to `max_sites_per_slab` unique sites, rejecting pre-relaxation overlaps (`min_distance_A = 0.75 Å`) and tagging adsorbate atom indices cleanly.
3. **Pluggable MLIP Relaxation Engine (`relaxer.py`) — MACE-MP vs. FAIRChem UMA (`oc22`):**
   * Supports two interchangeable backends via `load_calculator()`:
     * **`mace` (`MACE-MP medium`):** Trained primarily on bulk crystals (`MPtrj`). Runs on CPU in `.venv`.
     * **`fairchem` (`UMA uma-s-1p2p1`, `task="oc22"`):** Meta FAIR's Universal Models for Atoms foundation model explicitly trained with an **Open Catalyst 2022 (`oc22`) oxide-surface catalysis head** (oxide slabs + OER/ORR adsorbates). Runs on CUDA GPU in `.venv-uma` using `inference_settings="batch"` (auto-falling back cleanly on Windows where Linux `triton` is unavailable).
   * Freezes the bottom `40%` of substrate slab atoms (`FixAtoms`, strictly scoped to `idx < n_slab_atoms` so adsorbate atoms are never accidentally frozen) to mimic rigid bulk support beneath the relaxing surface layers, and optimizes with ASE `FIRE` (`fmax = 0.05 eV/Å`, `max_steps = 350`).
   * Automatically computes and caches gas-phase $\text{H}_2\text{O}$ and $\text{H}_2$ reference energies inside a `15 Å` vacuum box (`gas_fmax = 0.01 eV/Å`), keyed by a SHA-256 hash of exact model provenance so references are computed only once per model.
4. **Strict Post-Relaxation Geometric Quality Control (`validate_relaxed_configuration`):**
   Before any relaxed energy is allowed to enter the CHE equations, it must pass **seven automated physics checks**:
   * Finite energy & forces, and strict optimizer convergence (`require_convergence = True`).
   * **No desorption:** minimum adsorbate–slab distance $\le 2.70\text{ \AA}$.
   * **No post-relaxation overlap:** minimum adsorbate–slab distance $\ge 0.70\text{ \AA}$.
   * **No intramolecular dissociation:** $d_{\text{O–H}} \le 1.40\text{ \AA}$ for $*\text{OH}$ and $*\text{OOH}$; $d_{\text{O–O}} \le 1.90\text{ \AA}$ for $*\text{OOH}$ (catches spontaneous $*\text{OOH} \to *\text{O} + *\text{OH}$ splitting, which would otherwise produce artificially low, unphysical overpotentials).
   * **No severe surface reconstruction:** maximum displacement of any free substrate atom $\le 1.50\text{ \AA}$.
5. **Dual-Mode CHE Energetics & Checkpointing (`oer.py` & `04_run_surface_filter.py`):**
   * Applies standard ZPE–TS corrections (`OH: +0.35 eV`, `O: +0.05 eV`, `OOH: +0.40 eV`) and computes both **strict `same_site` matches** (all three intermediates on the exact same site) and **`per_slab_min`** (lowest-energy valid $*\text{OH}$, $*\text{O}$, $*\text{OOH}$ on a given facet).
   * Selects the lowest valid $\eta_{\text{OER}}$ across all evaluated slabs/sites, marks `surface_pass = (eta_OER <= 0.50 V)`, saves full trajectories (`.extxyz`), FIRE logs, `slabs.csv`, `energies.csv`, and `oer_candidates.csv`, and checkpoints immediately to `results/database/materials_db.csv`.

### 5.3 Tunable Parameters

| Parameter | Location | Default (`config.py` / Overnight) | Effect of Increasing / Tightening | Effect of Decreasing / Loosening |
| :--- | :--- | :---: | :--- | :--- |
| `backend` / `fairchem_task` | `RelaxationConfig` (`--backend`) | `"mace"` (`config`) / `"fairchem"` (`oc22` in overnight) | `fairchem (oc22)` is **6.5× faster** on GPU and specifically trained on oxide electrocatalysis slabs. | `mace` runs on CPU without HF auth, but is trained mainly on bulk crystals (`MPtrj`) rather than oxide surfaces. |
| `max_slabs` | `SlabConfig` (`--max-slabs`) | `6` (`4` in overnight) | Explores more facets (crucial so active facets like rutile `(110)` and `(101)` are not missed); linear runtime increase. | Faster (`2`), but risks missing the active facet completely (as seen in initial `RuO2` / `IrO2` test). |
| `max_sites_per_slab` | `AdsorbateConfig` (`--max-sites`) | `6` (`4` in overnight) | Samples more distinct coordination environments (`ontop`, `bridge`, `hollow`); linear runtime increase. | Faster (`2`), risks missing the true active metal site on multi-metal oxides. |
| `max_steps` | `RelaxationConfig` (`--max-steps`) | `350` | Higher (`400–500`) rescues slow-converging `*OOH` geometries from QC rejection. | Lower (`150–200`) speeds up runs, but caused high `*OOH` non-convergence failures in initial UMA tests. |
| `overpotential_threshold_V` | `CHEConfig` (`--overpotential-threshold`) | `0.50` V | Higher (`0.60–0.75 V`): Permissive shortlist capturing candidates that may improve under solvation/coverage effects. | Lower (`0.40 V`): Ultra-strict shortlist near theoretical AEM scaling-relation floor. |
| `max_adsorbate_surface_dist_A` | `QCConfig` | `2.70` Å | Loosening admits weak physisorbed states. | Tightening (`2.20–2.40 Å`) rejected legitimate `Ir–O` / `Ru–O` `*OOH` distances (~2.45–2.60 Å) on oxide surfaces. |
| `max_slab_reconstruction_A` | `QCConfig` | `1.50` Å | Allows flexible surface oxygen relaxation on open frameworks. | Tighter (`1.0 Å`) enforces rigid surfaces, rejecting mobile oxide terminations. |
| `min_slab_size_A` / `fix_bottom_fraction` | `SlabConfig` / `RelaxationConfig` | `10.0` Å / `0.40` | Thicker slabs (`12–15 Å`) better approximate bulk convergence at quadratic-to-linear compute cost. | Thinner slabs (`8 Å`) run faster but introduce finite-size quantum/elastic artifacts. |

### 5.4 Validation Status (Filter 3)

**Transparent Disclosure:** Filter 3 has undergone **the least validation of the three filters** to date. Specifically:

* **What HAS been verified:**
  1. **Software & Physics Unit Tests (`tests/test_surface_activity.py`, 10/10 passing):** Verifies exact CHE algebra and cycle closure (`4.92 eV`), asymmetric slab fallback on `matgen-00001`, every post-relaxation QC rejection condition (unconverged, desorbed, dissociated `*OH`/`*OOH`, reconstructed slab), and end-to-end execution with a deterministic calculator.
  2. **4-Oxide Sanity Check (`IrO2`, `RuO2`, `TiO2`, `SnO2`) + MACE vs. UMA Comparison:** Confirmed that tuned `UMA (oc22)` correctly separates active `IrO2` (`0.36 V`, PASS) from inactive `TiO2` (`0.84 V`, FAIL) and `SnO2` (`0.84 V`, FAIL), and reproduces anatase `TiO2` across independent structures (`matgen-00019` `0.772 V` vs. `mp-390` `0.776 V`).
  3. **Known Physical Discrepancy Observed on Bare-Slab `RuO2`:** Both MACE-MP (`0.706 V`) and tuned UMA (`0.724 V`) predict `RuO2` (`mp-825`) above the `0.50 V` threshold on a **bare** `(110)` slab. In real OER catalysis literature, rutile $\text{RuO}_2(110)$ only achieves its famous low overpotential ($\sim 0.37\text{–}0.42\text{ V}$) under **high operating `*O` spectator coverage** (where adjacent bridge sites are pre-covered by oxygen under anodic bias) and with **explicit/implicit water solvation** stabilizing `*OOH` via hydrogen bonding (~`0.2–0.3 eV`). Because Filter 3 currently screens bare vacuum slabs without spectator oxygen or solvation, it is systematically conservative on surfaces that rely on coverage-dependent mechanisms.
* **What has NOT yet been validated:**
  * No large-scale parity benchmark has been run yet comparing UMA `oc22` adsorption energies ($\Delta G_{*\text{OH}}, \Delta G_{*\text{O}}, \Delta G_{*\text{OOH}}$) against **spin-polarized DFT+U** across 15–20 diverse oxides (especially open-shell $3d$ mixed oxides like `matgen-00064` $\text{TiMnO}_4$).
  * While 26 oxides (17 MP benchmarks and all 9 valid MatterGen dual-pass crystals) have been screened through Filter 3 with tuned `UMA (oc22)` (Sections 6.4–6.5), systematic spin-polarized DFT+U parity validation of adsorption free energies remains a primary next step (Section 7.3).

---

## 6. Pipeline Performance Analysis

This section evaluates end-to-end pipeline behavior across all **554** tracked materials (`379` Materials Project benchmark oxides and `175` MatterGen-generated crystals) recorded in `results/database/materials_db.csv`, covering Filter 1 bulk stability (`519` completed convex hulls), Filter 2 acid stability (`373/373` bulk-passing oxides), and Filter 3 surface OER screening (`26` oxides evaluated with tuned `FAIRChem UMA oc22`, including `100%` of valid generated dual-pass structures).

### 6.1 Overall Screening Funnel (`554` Structures)

Figure 1 summarizes the cumulative attrition across both benchmark and generated datasets.

![Screening Pipeline Funnel](figures/01_pipeline_funnel.png)
*Figure 1: End-to-end screening funnel comparing Materials Project benchmark oxides (`n = 379`) and MatterGen-generated crystals (`n = 175`). All 9 physically valid MatterGen dual-pass crystals and 17 representative MP benchmarks have been evaluated through Filter 3 with FAIRChem UMA (`oc22`).*

| Pipeline Stage | MP Benchmarks (`n = 379`) | MatterGen Generated (`n = 175`) | Combined Total (`n = 554`) |
| :--- | :---: | :---: | :---: |
| **Input / Generated Structures** | `379` (100.0%) | `175` (100.0%) | `554` (100.0%) |
| **Filter 1 Evaluated (Valid Hull)** | `379` (100.0%) | `140` (80.0%)\* | `519` (93.7%) |
| **Filter 1 Passed ($E_{\text{hull}} \le 0.08$)** | **`346`** (91.3%) | **`27`** (15.4% raw / 18.6% valid)\*\* | **`373`** (67.3%) |
| **Filter 2 Evaluated (on Bulk-Pass)** | `346` (100% of Bulk-Pass) | `27` (100% of Bulk-Pass) | `373` (100% of Bulk-Pass) |
| **Filter 2 Dual-Pass ($\Delta G_{\text{pbx}} \le 0.10$)** | **`139`** (36.7% of total; 40.2% of F1) | **`10`** (5.7% of total; 37.0% of F1)\*\* | **`149`** (26.9%) |
| **Filter 3 UMA Evaluated** | `17` (`16` dual-pass + `mp-825` ref) | **`9`** (**100%** of valid dual-pass) | **`26`** |
| **Passed ALL 3 Filters ($\eta_{\text{OER}} \le 0.50\text{ V}$)** | **`2`** (`IrO3`, `IrO2`) | **`2`** (`1` unique $Cmmm$ $\text{TiMnO}_4$) | **`4`** (`3` unique phases) |

*\*35 MatterGen structures completed MACE relaxation but produced `NaN` hull energies due to two diagnosed root causes detailed in Section 6.2.*  
*\*\*Includes 1 unconverged MACE relaxation anomaly (`matgen-00071`), yielding **26** physically valid Bulk-Pass and **9** physically valid Dual-Pass MatterGen crystals—all 9 of which completed Filter 3.*

---

### 6.2 Stage 0 & Filter 1 Analysis: Bulk Stability & Diagnostic Findings

Figure 2 presents the Filter 1 validation results across all 379 MP benchmarks alongside the cutoff calibration curve and element-wise error breakdown.

![Filter 1 Bulk Stability Validation](figures/02_bulk_mace_vs_dft_validation.png)
*Figure 2: Filter 1 validation against Materials Project DFT (`n = 379`). (a) Parity plot showing MACE-MP's consistent positive offset (`+23.8 meV/atom`), especially on magnetic $3d$ metals (orange). (b) Calibration curve motivating the shift from `0.05` (`64.6%`) to `0.08 eV/atom` (`91.3%`). (c) Element-wise MAE and signed bias relative to thermal energy $k_B T$.*

#### Key Empirical Findings on MatterGen Structures (`n = 175`)
1. **Substantially Lower Bulk Pass Rate than Known Benchmarks — As Expected:** Among the `140` MatterGen crystals with completed convex hulls, `26` converged structures passed at $E_{\text{hull}} \le 0.08\text{ eV/atom}$ (**18.6%**). Highest bulk-pass yields came from **`Fe-Nb-O` (`8/20 = 40%`, median $E_{\text{hull}} = 0.103\text{ eV/at}$)**, **`Cr-Mn-O-Ti` (`3/10 = 30%`, median `0.096`)**, and **`Mn-O-Ti` (`7/29 = 24%`, median `0.155`)**, whereas binary/ternary sub-spaces like `O-Ta` (`1/26`, median `0.295`) and `O-Ta-Ti` (`2/20`, median `0.229`) produced more high-energy disordered phases.
2. **Diagnostic Discovery #1 — Quaternary Cache Bug Dropped 26 Valid Generated Crystals:** Auditing the `35` MatterGen rows with `bulk_e_hull = NaN` revealed two distinct causes:
   * **9 crystals** (`C-O-Ta` [4], `Al-Mn-O-Ti` [1], `Co-Na-O-Ta` [1], `N-O-Ta` [1], `C-N-O-Ta` [1], `O-P-Sb` [1]) were generated *before* `enforce_chemsys=True` was added to `CrystalValidator`, containing hallucinated off-target elements.
   * **26 crystals** (`14` in `Ni-O-Sb-Sn` and `12` in `Mn-O-Sn-Ta`) were completely valid target oxides that failed `PhaseDiagram(entries)` with `Missing terminal entries for elements ['O']`. Inspection of `data/mp_cache/` confirmed that three quaternary cache files (`Ni-O-Sb-Sn.json.gz`, `Mn-O-Sn-Ta.json.gz`, and `Co-O-Ta-Ti.json.gz`) are missing the unary oxygen (`O`) entry, and `hull.py` currently loads *only* the exact quaternary file without merging unary caches. Fixing this single bug will immediately recover 26 already-relaxed quaternary crystals with zero new MACE compute (Section 7.2).
3. **Diagnostic Discovery #2 — Unconverged MACE Explosion (`matgen-00071`):** Out of 140 evaluated MatterGen structures, `138` converged (`bulk_converged=True`) and `2` hit the 200-step limit (`matgen-00028` and `matgen-00071`). On `matgen-00071` ($\text{Mn}_2\text{O}_4\text{Ti}_6$), MACE experienced an unphysical force/energy explosion (`energy_total_ev = -2.54 × 10^10 eV`), which caused `hull.py` to compute $E_{\text{hull}} = 0.000\text{ eV/atom}$ and erroneously mark both `bulk_pass=True` and `acid_pass=True`. Filter 3 safely caught and skipped it via `skip_unconverged_bulk=True`, confirming the need to add a convergence and physical-energy sanity guard directly inside Filter 1 (Section 7.2).

---

### 6.3 Filter 2 Analysis: Acid Stability Across All `373` Bulk-Passing Oxides

All `373` bulk-passing oxides (`346` MP + `27` MatterGen) have been evaluated through Filter 2 across all 221 $(\text{pH}, U)$ grid points with `0` errors. Figure 3 displays pass rates by constituent element and the distribution of worst-case $\Delta G_{\text{pbx, max}}$.

![Filter 2 Acid Stability Analysis](figures/03_acid_stability_analysis.png)
*Figure 3: Filter 2 Pourbaix acid stability across all `373` bulk-passing oxides ($\text{pH } 0\text{–}3$, $1.23\text{–}2.00\text{ V}_{\text{RHE}}$). (a) Pass rates grouped by chemical family (valve/post-transition blue vs. $3d$ orange vs. PGM purple). (b) Distribution of $\Delta G_{\text{pbx, max}}$ highlighting thermodynamically immune phases (`94`), metastable passing phases (`55`), and corroding phases (`224`).*

#### Key Empirical Findings (Filter 2)
* **Strong Selectivity (~60% Attrition):** Overall, **`149/373` (`39.9%`)** pass Filter 2 — `139/346` (**40.2%**) for MP benchmarks and `10/27` (**37.0%**, or `9/26 = 34.6%` excluding `matgen-00071`) for MatterGen crystals. The passing rate of real vs. generated crystals of this filter seems to be similar, although the very low number of samples must be kept in mind.
* **Bimodal Immune vs. Corroding Distribution:** Among the `149` passing oxides, **`94` (`63.1%`)** are strictly **thermodynamically immune everywhere** ($\Delta G_{\text{pbx, max}} = 0.000\text{ eV/atom}$), while **`55` (`36.9%`)** fall inside the $0 < \Delta G_{\text{pbx, max}} \le 0.10\text{ eV/atom}$ metastability window.
* **Chemical Validation of the Valve-Metal Hypothesis:**
  * **Niobium (`Nb`, 55.8% pass, median $\Delta G_{\text{pbx, max}} = 0.040\text{ eV/at}$)**, **Titanium (`Ti`, 45.2%)**, **Tin (`Sn`, 44.8%)**, and **Tantalum (`Ta`, 43.9%)** show the strongest acid resilience among earth-abundant elements.
  * **Manganese (`Mn`, 17.8% pass, median `0.320 eV/at`)** and **Chromium (`Cr`, 0/5 = 0.0%, median `0.813 eV/at`)** suffer severe anodic dissolution (forming $\text{MnO}_4^-$ / $\text{Cr}_2\text{O}_7^{2-}$ at $1.8\text{–}2.0\text{ V}_{\text{RHE}}$). Notably, the *only* surviving MatterGen Mn-containing candidates (`matgen-00064` $\text{TiMnO}_4$ and `matgen-00079` $\text{Mn}_2\text{O}_8\text{Ti}_2$, $\Delta G_{\text{pbx, max}} \approx 0.076\text{ eV/at}$) sit inside the Ti-passivated `Ti-Mn-O` space, directly supporting the mixed-metal stabilization hypothesis.
  * **MatterGen Dual-Pass Yield by Space:** The `9` physically valid MatterGen dual-pass crystals span four families: **`Fe-Nb-O` (4: `matgen-00059`, `00113`, `00118`, `00121`)**, **`Mn-O-Ti` (2: `matgen-00064`, `00079`)**, **`O-Ta-Ti` (2: `matgen-00008`, `00133`)**, and **`O-Ti` (1: `matgen-00019`)**.

---

### 6.4 Filter 3 Analysis: Backend Benchmark & Full UMA Screening Dataset (`n = 26`)

#### A. MACE-MP (CPU) vs. FAIRChem UMA `oc22` (GPU) 4-Oxide Benchmark
To select the optimal Filter 3 backend and calibrate slab and step budgets, four canonical rutile oxides—two experimentally active references (`IrO2`, `RuO2`) and two inactive valve/post-transition oxides (`TiO2`, `SnO2`)—were benchmarked across three configurations (Figure 4a):

| Material | Formula | MACE-MP `medium` (CPU, `2×4`, 200 st) | UMA `oc22` Initial (GPU, `2×4`, 200 st) | UMA `oc22` Tuned (GPU, `4×4`, 350 st) | Experimental Expectation |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `mp-2723` | $\text{IrO}_2$ | **0.408 V (PASS)** *(22.7 min)* | 0.503 V (FAIL) *(4.8 min)* | **0.359 V (PASS)** *(20.6 min)* | Active acidic OER benchmark |
| `mp-825` | $\text{RuO}_2$ | 0.706 V (FAIL) *(21.2 min)* | 1.190 V (FAIL) *(4.7 min)* | 0.724 V (FAIL) *(19.2 min)* | Active (requires `*O` coverage; corrodes in acid) |
| `mp-2657` | $\text{TiO}_2$ | 0.730 V (FAIL) *(22.5 min)* | 0.835 V (FAIL) *(3.8 min)* | 0.835 V (FAIL) *(18.3 min)* | Inactive passivating oxide |
| `mp-856` | $\text{SnO}_2$ | 0.735 V (FAIL) *(43.2 min)* | 0.841 V (FAIL) *(3.7 min)* | 0.841 V (FAIL) *(19.1 min)* | Inactive passivating oxide |
| **Total Time** | — | **109.6 min (6,575 s)** | **16.9 min (1,017 s) — 6.5× faster** | **77.2 min (4,632 s)** | — |

**Key Engineering Lessons from the Benchmark:**
1. **6.5× Speedup Enables Thorough Facet Sampling:** At matched settings (`2 slabs × 4 sites`, `200 steps`), GPU-accelerated `UMA (oc22)` ran **6.5× faster** than CPU `MACE-MP` (`16.9 min` vs. `109.6 min`).
2. **Why Tuning (`max_slabs=4`, `max_steps=350`, `max_dist=2.70 Å`) Was Essential:** At `max_slabs=2` and `max_steps=200`, UMA missed the catalytically active rutile `(110)` and `(101)` facets and hit the 200-step FIRE cap on `*OOH`, causing `IrO2` to fail narrowly (`0.503 V`) and `RuO2` to spike to `1.190 V`. Raising the budget to `4 slabs × 4 sites` and `350 steps` (and relaxing desorption QC from `2.40` to `2.70 Å`) dropped `IrO2` cleanly to **`0.359 V` (PASS, `(101)` bridge site)** and brought `RuO2` down to `0.724 V` (`(110)` bridge site), matching MACE-MP (`0.706 V`) while keeping inactive `TiO2` and `SnO2` firmly rejected (`0.84 V`).
3. **Observed Wall-Time Budget:** Across all **26** tuned UMA crystal runs in the database, total relaxation wall time averaged **19.0 min/crystal** (median `18.2 min`, range `8.2–54.8 min`, scaling primarily with slab atom count and unit-cell complexity).

#### B. Complete UMA Screening Results (`n = 26`: All 9 Valid MatterGen + 17 MP Benchmarks)

![Filter 3 MACE vs UMA and Full Screening Dataset](figures/04_surface_oer_mace_vs_uma.png)
*Figure 4: Filter 3 performance. (a) Head-to-head comparison of MACE-MP vs. UMA `oc22` (initial and tuned) on the 4 rutile references. (b) Ranked theoretical OER overpotentials across all 25 oxides with converged complete intermediate sets (`16` MP + `9` MatterGen); the 26th crystal (`mp-554791`, cubic $\text{RuO}_4$) failed post-relaxation QC.*

| Rank | Material ID | Source | Formula (Space Group) | $E_{\text{hull}}$ (eV/at) | $\Delta G_{\text{pbx, max}}$ (eV/at) | $\eta_{\text{OER}}$ (V) | Best Facet & Site | All 3 Pass? |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :--- | :---: |
| 1 | `mp-1097041` | MP | $\text{IrO}_3$ ($Cmcm$) | 0.000 | 0.000 | **0.311** | `(001)` bridge | **YES** |
| 2 | `mp-2723` | MP | $\text{IrO}_2$ ($P4_2/mnm$) | 0.005 | 0.000 | **0.359** | `(101)` bridge | **YES** |
| 3 | **`matgen-00079`**† | **MatterGen** | **$\text{TiMnO}_4$ ($Cmmm$)** | **0.062** | **0.076** | **0.431** | **`(100)` bridge** | **YES** |
| 4 | **`matgen-00064`**† | **MatterGen** | **$\text{TiMnO}_4$ ($Cmmm$)** | **0.062** | **0.076** | **0.434** | **`(100)` bridge** | **YES** |
| 5 | `mp-1705` | MP | $\text{Sb}_2\text{O}_5$ ($C2/c$) | 0.000 | 0.000 | 0.548 | `(1-10)` per-slab min | No (Tier 2) |
| 6 | `matgen-00118`‡ | MatterGen | $\text{NbFeO}_4$ ($Cmmm$) | 0.055 | 0.000 | 0.565 | `(110)` bridge | No (Tier 2) |
| 7 | `mp-31755` | MP | $\text{Ta}_2\text{FeO}_6$ ($P4_2/mnm$) | 0.004 | 0.072 | 0.572 | `(101)` per-slab min | No (Tier 2) |
| 8 | `mp-32308` | MP | $\text{Ta}_2\text{NiO}_6$ ($P4_2/mnm$) | 0.006 | 0.000 | 0.597 | `(101)` per-slab min | No (Tier 2) |
| 9 | `matgen-00113` | MatterGen | $\text{NbFeO}_4$ ($P2/c$) | 0.032 | 0.000 | 0.650 | `(001)` ontop | No (Tier 2) |
| 10 | `mp-1218072` | MP | $\text{Ta}_4\text{FeCoO}_{12}$ ($Cmmm$) | 0.009 | 0.038 | 0.669 | `(101)` ontop | No (Tier 2) |
| 11 | `matgen-00059`‡ | MatterGen | $\text{NbFeO}_4$ ($Cmmm$) | 0.055 | 0.000 | 0.708 | `(101)` ontop | No (F3) |
| 12 | `mp-825` | MP | $\text{RuO}_2$ ($P4_2/mnm$) | 0.014 | 1.132 | 0.724 | `(110)` bridge | No (F2, F3) |
| 13 | `mp-1099073` | MP | $\text{Ti}_{15}\text{NbO}_{32}$ ($P\bar{4}m2$) | 0.000 | 0.000 | 0.728 | `(001)` bridge | No (F3) |
| 14 | `matgen-00121` | MatterGen | $\text{Nb}_2\text{FeO}_6$ ($C2/m$) | 0.042 | 0.035 | 0.760 | `(001)` bridge | No (F3) |
| 15 | `matgen-00019` | MatterGen | $\text{TiO}_2$ ($I4_1/amd$) | 0.009 | 0.000 | 0.772 | `(100)` per-slab min | No (F3) |
| 16 | `mp-390` | MP | $\text{TiO}_2$ ($I4_1/amd$) | 0.009 | 0.000 | 0.776 | `(100)` per-slab min | No (F3) |
| 17 | `mp-2657` | MP | $\text{TiO}_2$ ($P4_2/mnm$) | 0.050 | 0.000 | 0.835 | `(001)` ontop | No (F3) |
| 18 | `mp-856` | MP | $\text{SnO}_2$ ($P4_2/mnm$) | 0.011 | 0.000 | 0.841 | `(001)` ontop | No (F3) |
| 19 | `mp-554278` | MP | $\text{TiO}_2$ ($C2/m$) | 0.008 | 0.000 | 0.993 | `(100)` ontop | No (F3) |
| 20 | `matgen-00008` | MatterGen | $\text{TaTi}_3\text{O}_8$ ($C2/m$) | 0.000 | 0.055 | 1.045 | `(100)` ontop | No (F3) |
| 21 | `mp-1595` | MP | $\text{Nb}_2\text{O}_5$ ($C2/m$) | 0.005 | 0.000 | 1.072 | `(1-10)` bridge | No (F3) |
| 22 | `mp-1238961` | MP | $\text{Ta}_2\text{O}_5$ ($P2/m$) | 0.008 | 0.000 | 1.130 | `(001)` ontop | No (F3) |
| 23 | `matgen-00133` | MatterGen | $\text{TaTi}_3\text{O}_8$ ($P2$) | 0.000 | 0.052 | 1.278 | `(010)` ontop | No (F3) |
| 24 | `mp-547094` | MP | $\text{RuO}_4$ ($C2/c$) | 0.000 | 0.000 | 1.654 | `(100)` bridge | No (F3) |
| 25 | `mp-780456` | MP | $\text{Ta}_2\text{Nb}_3\text{O}_{12}$ ($Pbcn$) | 0.000 | 0.000 | 2.222 | `(100)` ontop | No (F3) |
| 26 | `mp-554791` | MP | $\text{RuO}_4$ ($P\bar{4}3n$) | 0.007 | 0.000 | *QC Fail* | *14/48 configs valid* | No (F3) |

*†`matgen-00079` and `matgen-00064` are post-relaxation polymorph duplicates ($Cmmm$ $\text{TiMnO}_4$, `StructureMatcher` RMS = `0.00072`).*  
*‡`matgen-00118` and `matgen-00059` are post-relaxation polymorph duplicates ($Cmmm$ $\text{NbFeO}_4$, `StructureMatcher` RMS = `0.00044`).*

---

### 6.5 Chemical-Family Trends, Structural Uniqueness, QC Diagnostics & Candidate Shortlist

Figure 6 synthesizes chemical-family OER activity across the 25 oxides with valid overpotentials alongside aggregate post-relaxation quality-control diagnostics across all 26 crystals (`1,212` adsorbate relaxations).

![Chemical Family OER Trends and Post-Relaxation QC Breakdown](figures/06_oer_family_and_qc_breakdown.png)
*Figure 6: (a) Theoretical OER overpotential grouped by chemical family across the 25 converged UMA oxides, illustrating the `~320 mV` median activity improvement from doping $3d$ transition metals into acid-stable valve-metal hosts. (b) Aggregate post-relaxation QC outcomes across all `1,212` adsorbate configurations evaluated across the 26 crystals.*

#### A. Chemical-Family Activity Trends (Validating the Mixed-Metal Hypothesis)

| Chemical Family | Crystals (`n`) | Min $\eta_{\text{OER}}$ (V) | Median $\eta_{\text{OER}}$ (V) | Mean $\eta_{\text{OER}}$ (V) | Pass ($\le 0.50\text{ V}$) | Tier-2 Near-Miss ($0.50\text{–}0.70\text{ V}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ir-based PGM Controls** (`Ir-O`) | 2 | 0.311 | **0.335** | 0.335 | 2 (100%) | 0 |
| **$3d$-Doped Valve Oxides** (`Ti/Nb/Ta + Mn/Fe/Co/Ni`) | 9 | 0.431 | **0.597** | 0.598 | 2 (22%) | 5 (56%) |
| **Pure Valve / Post-Transition Oxides** (`Ti/Nb/Ta/Sn/Sb`) | 12 | 0.548 | **0.917** | 1.020 | 0 (0%) | 1 (8%) |
| **Ru-based PGM Oxides** (`Ru-O`, bare slab) | 2\* | 0.724 | **1.189** | 1.189 | 0 (0%) | 0 |

*\*Excludes `mp-554791` (cubic $\text{RuO}_4$), which failed post-relaxation QC with no complete intermediate set.*

The separation between chemical families is sharp and physically consistent:
* **Pure valve-metal and post-transition oxides** (`TiO2`, `SnO2`, `Nb2O5`, `Ta2O5`, `TaTi3O8`, `Ta2Nb3O12`, `Ti15NbO32`, `Sb2O5`) pass Filters 1 and 2 easily, but fail Filter 3 decisively (median $\eta_{\text{OER}} = \mathbf{0.917\text{ V}}$, `0/12` passing).
* **Embedding $3d$ transition metals ($\text{Mn}, \text{Fe}, \text{Ni}, \text{Co}$) into valve-metal hosts** lowers the median OER overpotential by **320 mV** (from `0.917 V` down to **`0.597 V`**) while preserving acidic Pourbaix stability. Every single earth-abundant candidate below `0.70 V`—aside from `mp-1705` ($\text{Sb}_2\text{O}_5$, `0.548 V`)—belongs to this mixed $3d$/valve-metal class.

#### B. Structural Uniqueness, Reproducibility & Sampling Sensitivity Across All 9 MatterGen Crystals
Running `pymatgen.analysis.structure_matcher.StructureMatcher` (`ltol=0.2, stol=0.3, angle_tol=5.0`) on all 9 relaxed MatterGen dual-pass crystals against each other and against all 379 MP benchmarks revealed four important operational insights:

1. **High Novelty vs. Known Benchmarks (`6/7` Unique Polymorphs Novel):** Of the 9 valid dual-pass MatterGen structures, **7** are structurally distinct polymorphs. Only `matgen-00019` matched an existing MP benchmark (anatase $\text{TiO}_2$, `mp-390` / `mp-34688`), while all **6** unique mixed-metal polymorphs ($Cmmm$ $\text{TiMnO}_4$, $Cmmm$ $\text{NbFeO}_4$, $P2/c$ $\text{NbFeO}_4$, $C2/m$ $\text{Nb}_2\text{FeO}_6$, $C2/m$ $\text{TaTi}_3\text{O}_8$, and $P2$ $\text{TaTi}_3\text{O}_8$) had **zero structural matches** among the 379 MP benchmarks.
2. **Organic Pipeline Reproducibility (Two Independent Checks):**
   * `matgen-00019` vs. `mp-390` (anatase $\text{TiO}_2$, $I4_1/amd$): produced virtually identical metrics across all three filters ($E_{\text{hull}} = 0.00919$ vs. `0.00921 eV/at`, $\Delta G_{\text{pbx}} = 0.000$ vs. `0.000 eV/at`, identical `(100)` facet, and $\eta_{\text{OER}} = 0.7718$ vs. `0.7761 V` — **4.3 mV difference**).
   * `matgen-00079` vs. `matgen-00064` ($Cmmm$ $\text{TiMnO}_4$, RMS = `0.00072`): independently rediscovered by MatterGen and evaluated in separate UMA runs, agreeing within **`3.0 mV`** (`0.4305` vs. `0.4335 V`) on the same `(100)` bridge active site (`35/45` QC configs passing in both).
3. **Facet-Sampling Sensitivity Exposed (`matgen-00059` vs. `matgen-00118`):** Although `matgen-00059` and `matgen-00118` relaxed to the exact same $Cmmm$ $\text{NbFeO}_4$ crystal (`RMS = 0.00044`, $E_{\text{hull}} = 0.05493$ vs. `0.05502 eV/at`), Filter 3 produced a **`142 mV` difference** (`0.7077 V` on `(101)` ontop vs. `0.5653 V` on `(110)` bridge). Sub-milliangstrom coordinate perturbations in raw `P1`-generated cells altered slab/site tie-breaking under `max_slabs=4`, causing `matgen-00118` to sample the more active `(110)` facet while `matgen-00059` did not. This directly motivates deterministic bulk symmetrization prior to slab cleavage and a per-`(h,k,l)` termination diversity cap (Section 7.2).
4. **Termination-Duplication Bottleneck (`matgen-00133`):** On `matgen-00133` ($P2$ $\text{TaTi}_3\text{O}_8$), `slabs.py` allocated all 4 slab slots to four distinct shift terminations of the *same* `[0, 1, 0]` Miller plane because it had the smallest atom count, skipping `[1, 0, 0]`, `[0, 0, 1]`, and `[1, 1, 0]` completely.

#### C. Post-Relaxation QC Breakdown (`1,212` Adsorbate Relaxations)
Across all 26 UMA-evaluated crystals, **872 of 1,212 adsorbate relaxations (`71.9%`)** passed all seven post-relaxation quality-control checks, while **340 (`28.1%`)** were rejected (non-exclusive failure tags, Figure 6b):
* **Desorption ($d_{\min} > 2.70\text{ \AA}$): `172` configs (`14.2%`)** — the most frequent failure mode, concentrated on weakly binding pure valve-metal facets (`TiO2`, `Nb2O5`, `Ta2O5`) and molecular $\text{RuO}_4$.
* **Surface reconstruction ($\Delta r_{\text{slab}} > 1.50\text{ \AA}$): `94` configs (`7.8%`)** — reflecting flexible or unstable surface terminations that rearrange heavily upon adsorption.
* **Optimizer non-convergence (350-step cap): `61` configs (`5.0%`)** — predominantly bulky `*OOH` intermediates on low-symmetry slabs.
* **Intramolecular `*OOH` dissociation (`54` configs, `4.5%`) and `*OH` dissociation (`2` configs, `0.2%`)** — confirming the critical value of post-relaxation bond checks; without them, spontaneous `*OOH -> *O + *OH` splitting would generate artificially low, unphysical overpotentials.
* **Molecular Crystal Rejection (`mp-554791`, cubic $\text{RuO}_4$, $P\bar{4}3n$):** Only `14/48` configurations survived QC, leaving no complete `*OH`/`*O`/`*OOH` set. Physically, solid $\text{RuO}_4$ is a volatile molecular crystal (melting point ~25 °C) rather than an extended rigid oxide lattice, so QC rejection is the correct physical behavior.

#### D. Prioritized Candidate Shortlist for Spin-Polarized DFT+U Verification

| Priority Tier | Candidate ID(s) | Origin | Formula (Space Group) | $E_{\text{hull}}$ (eV/at) | $\Delta G_{\text{pbx, max}}$ (eV/at) | $\eta_{\text{OER}}$ (V) | Rationale for DFT+U Follow-Up |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **Tier 1 (All 3 Pass)** | `matgen-00079` / `matgen-00064` | MatterGen (novel vs. MP benchmarks) | $\text{TiMnO}_4$ ($Cmmm$) | 0.062 | 0.076 | **0.431–0.434** | Sole earth-abundant phase passing all 3 filters; independently reproduced within 3 mV; requires spin-polarized DFT+U check on Mn oxidation/spin state. |
| **Tier 2 (Near-Miss)** | `mp-1705` | MP Benchmark | $\text{Sb}_2\text{O}_5$ ($C2/c$) | 0.000 | 0.000 | **0.548** | Thermodynamically immune in acid; closest non-PGM main-group oxide to `0.50 V`. |
| **Tier 2 (Near-Miss)** | `matgen-00118` (`00059`) | MatterGen (novel) | $\text{NbFeO}_4$ ($Cmmm$) | 0.055 | 0.000 | **0.565** | Strictly immune in acid ($\Delta G_{\text{pbx}} = 0.000$); active `(110)` bridge site within 65 mV of cutoff. |
| **Tier 2 (Near-Miss)** | `mp-31755` | MP Benchmark | $\text{Ta}_2\text{FeO}_6$ ($P4_2/mnm$) | 0.004 | 0.072 | **0.572** | Trirutile valve-stabilized Fe oxide within 72 mV of cutoff; strong solvation/coverage candidate. |
| **Tier 2 (Near-Miss)** | `mp-32308` | MP Benchmark | $\text{Ta}_2\text{NiO}_6$ ($P4_2/mnm$) | 0.006 | 0.000 | **0.597** | Trirutile valve-stabilized Ni oxide strictly immune in acid (`dG_pbx = 0.000`). |
| **Tier 2 (Near-Miss)** | `matgen-00113` | MatterGen (novel) | $\text{NbFeO}_4$ ($P2/c$) | 0.032 | 0.000 | **0.650** | Distinct monoclinic polymorph of $\text{NbFeO}_4$ with lower bulk $E_{\text{hull}}$ (`0.032 eV/at`) and full acid immunity. |
| **Tier 2 (Near-Miss)** | `mp-1218072` | MP Benchmark | $\text{Ta}_4\text{FeCoO}_{12}$ ($Cmmm$) | 0.009 | 0.038 | **0.669** | Quaternary dual-$3d$ (Fe/Co) tantalate combining low $E_{\text{hull}}$, acid stability, and moderate $\eta_{\text{OER}}$. |
| **PGM Controls** | `mp-1097041`, `mp-2723` | MP Benchmarks | $\text{IrO}_3$ ($Cmcm$), $\text{IrO}_2$ ($P4_2/mnm$) | 0.000, 0.005 | 0.000, 0.000 | **0.311, 0.359** | Positive experimental controls verifying pipeline recall on known acidic OER catalysts. |

---

## 7. Efficiency–Accuracy Trade-Offs, Proposed Improvements & Validation Roadmap

### 7.1 Efficiency vs. Accuracy Trade-Offs Across Every Stage

Every stage of this pipeline balances computational wall time (on a 4 GB laptop GPU + CPU) against physical fidelity. Table 7.1 maps the exact control knobs available to shift the pipeline toward **faster throughput** or **higher accuracy**.

| Stage | Current Bottleneck & Runtime | How to Gain **Efficiency** (Sacrificing Accuracy) | How to Gain **Accuracy** (Sacrificing Efficiency) |
| :--- | :--- | :--- | :--- |
| **Stage 0: MatterGen** | Reverse diffusion: `~114 s/crystal` on 4 GB GPU (`batch_size=2`). | Increase `batch_size` on larger GPUs (16–24 GB VRAM); use `"chemical_system_energy_above_hull"` to filter unstable phases during generation; enable hard early duplicate rejection (`audit_mode=False`, saves ~15 s/dup but incurs **40% FDR**). | Lower `diffusion_guidance_factor` (`1.2–1.3`) to prevent mode collapse and explore richer polymorphs; keep `audit_mode=True` and deduplicate *after* MACE relaxation (`0%` false rejects). |
| **Filter 1: Bulk Stability** | MACE-MP CPU relaxation: `~15–30 s/crystal`. | Use `mace-mp (small)`, looser `fmax=0.10 eV/Å`, or run MACE on CUDA GPU (3–5× speedup). | Switch to **Self-Consistent Pure-MACE Hull** (eliminates `+23.8 meV/atom` MP2020 mixing bias); use `mace-mp (large)` or `UMA (omat)` with `fmax=0.01 eV/Å`; verify final shortlist with **spin-polarized DFT+U** (hours/crystal). |
| **Filter 2: Acid Stability** | Deterministic Pymatgen Pourbaix: `~0.2–1.5 s/crystal` (offline cached). | Coarsen grid (`ph_step=0.5`, `potential_step=0.10`) or evaluate only the 4 extreme corners of the $(\text{pH}, U)$ box (valid since $\Delta G_{\text{pbx}}$ is piecewise linear). | Feed **DFT-relaxed** (not MACE-relaxed) formation energies for borderline materials (`0.05–0.15 eV/at`); couple with **surface Pourbaix diagrams** (modeling surface oxidation/passivation rather than bulk dissolution). |
| **Filter 3: Surface OER** | **Dominant bottleneck:** `~18–19 min/crystal` with UMA `oc22` (`4×4`, 350 steps); `~110 min` for 4 oxides on CPU MACE. | **Two-stage funnel inside Filter 3:** Fast prescreen (`max_slabs=2, max_sites=2, max_steps=150`, ~5 min/crystal) to prune clearly inactive insulators ($\eta > 1.2\text{ V}$), followed by deep screening only for promising oxides; or compute only `*OH` and `*O` first and estimate `*OOH` via scaling relations. | Increase `max_slabs=6–8` with `(h,k,l)` diversity cap, `max_sites=6`, `max_steps=400`, thicker slabs (`12–15 Å`), and **pre-relax bulk with UMA (`--pre-relax-bulk`)**; add **high `*O` spectator coverage**, **implicit/explicit solvation**, and **spin-polarized DFT+U** verification of the top ~5–10 hits. |

---

### 7.2 Data-Driven Pipeline Improvements (Prioritized Engineering & Scientific Backlog)

Each improvement below is motivated directly by concrete failure modes observed in Section 6:

#### Priority 1 — Immediate Zero/Low-Cost Bug Fixes
1. **Fix Quaternary Cache Unary Fallback in `src/filters/bulk_stability/hull.py`:**
   * *Problem observed (Section 6.2):* Three quaternary caches (`Ni-O-Sb-Sn`, `Mn-O-Sn-Ta`, `Co-O-Ta-Ti`) lacked the unary `O` reference entry, causing **26 valid MatterGen crystals** to drop out with `bulk_e_hull = NaN`.
   * *Fix:* Update `hull.py` so that after loading an exact `<chemsys>.json.gz` file, it verifies all constituent elements have unary terminal entries and automatically merges missing unaries/subsystems from other files in `data/mp_cache/` (and update `scripts/00_download_mp_refs.py` to always include `O` and metal unaries). Re-running `--recompute-hull` recovers all 26 crystals in `< 1 minute`.
2. **Add Convergence & Physical-Energy Sanity Guard in `hull.py`:**
   * *Problem observed (Section 6.2):* Unconverged `matgen-00071` exploded to `-2.54 × 10^10 eV` and falsely passed Filters 1 and 2 (`bulk_pass=True`, `acid_pass=True`).
   * *Fix:* Require `converged == True` (or `max_force <= 0.25 eV/Å`) and plausible per-atom energy bounds (e.g., `-25 <= energy_per_atom_ev <= +5 eV/atom`) before marking `bulk_pass = True`.
3. **Add Per-`(h,k,l)` Termination Diversity Cap & Deterministic Symmetrization in `src/filters/surface_activity/slabs.py`:**
   * *Problems observed (Section 6.5B):* On `matgen-00133`, all 4 slab slots were consumed by 4 shift terminations of `[0, 1, 0]`, skipping other low-index facets completely. Furthermore, structurally identical relaxed duplicates `matgen-00059` and `matgen-00118` ($Cmmm$ $\text{NbFeO}_4$, `RMS = 0.00044`) diverged by `142 mV` (`0.708 V` vs. `0.565 V`) because sub-mÅ coordinate noise altered slab/site tie-breaking.
   * *Fix:* Add `max_terminations_per_hkl: int = 2` (default `1` or `2`) to `SlabConfig` so `max_slabs=4` guarantees at least 2–4 distinct crystallographic orientations (e.g., `(100)`, `(001)`, `(110)`, `(101)`), and symmetrize relaxed bulk cells (`SpacegroupAnalyzer.get_refined_structure()`) prior to slab cleavage so identical crystals always generate identical slab queues.

#### Priority 2 — Medium-Term Accuracy Upgrades
4. **Implement the Self-Consistent Pure-MACE Convex Hull (`docs/future_steps/self_consistent_bulk_filter_spec.md`):**
   * *Motivation:* Pre-relaxing the `165` unique competing reference phases in `data/mp_cache/` with `MACE-MP` (~1.4 hours on CPU, ~15 min on GPU — a one-time investment) eliminates cross-method DFT/MACE mixing and `MaterialsProject2020Compatibility` Hubbard-$U$ approximations entirely, directly targeting the `+23.8 meV/atom` systematic bias.
5. **Continuous Tiered Scoring Instead of Hard Binary Cutoffs:**
   * *Motivation:* Six earth-abundant dual-pass oxides (`mp-1705` $\text{Sb}_2\text{O}_5$ `0.548 V`, `matgen-00118` $\text{NbFeO}_4$ `0.565 V`, `mp-31755` $\text{Ta}_2\text{FeO}_6$ `0.572 V`, `mp-32308` $\text{Ta}_2\text{NiO}_6$ `0.597 V`, `matgen-00113` $\text{NbFeO}_4$ `0.650 V`, and `mp-1218072` $\text{Ta}_4\text{FeCoO}_{12}$ `0.669 V`) sit just above `0.50 V`, well within typical MLIP surface error bars (`~0.10–0.15 eV`) and facet-sampling variance. Adopting tiered flags (**Tier 1 Strong:** $\eta \le 0.50\text{ V}$; **Tier 2 Promising/DFT-Check:** $0.50 < \eta \le 0.70\text{ V}$) prevents high-value candidates from being discarded by a single hard cutoff.
6. **Two-Stage Hierarchical Screening Inside Filter 3:**
   * Run a fast UMA triage (`2` distinct `(h,k,l)` slabs × `2` sites, `150` steps, ~4–5 min/crystal) to prune clearly inactive oxides ($\eta > 1.1\text{ V}$), then automatically promote promising candidates ($\eta \le 0.9\text{ V}$) to full `6`-slab / `6`-site / `350`-step evaluation. This cuts average wall time by ~2–3× while *increasing* facet coverage on top candidates.
7. **Post-Relaxation Deduplication Before Filter 3:**
   * *Problem observed (Section 6.5B):* Three of the nine MatterGen Filter 3 runs evaluated post-relaxation duplicates (`matgen-00019` == `mp-390`, `matgen-00079` == `matgen-00064`, and `matgen-00118` == `matgen-00059`), consuming ~60 minutes of redundant GPU time.
   * *Fix:* Run automated `StructureMatcher` clustering on relaxed dual-pass structures in `materials_db.csv` *before* launching Filter 3 so expensive surface screening runs only once per unique crystal polymorph.
8. **GPU Memory Hygiene, Per-Crystal Checkpointing in Filters 1–2 & Linux Cluster Deployment:**
   * *Problem observed:* Extended unattended multi-hour CUDA runs on the 4 GB Windows laptop GPU (`RTX A1000`, `torch 2.13.0+cu130`) encountered kernel-mode driver crashes (`BSOD 0x0000001E / STATUS_ACCESS_VIOLATION`) after ~2–4 hours of continuous load. Although Filter 3's per-crystal checkpointing preserved 100% of completed crystals, uninterrupted high-throughput campaigns require greater runtime stability.
   * *Fix:* Insert explicit `gc.collect()` and `torch.cuda.empty_cache()` calls between crystals in `04_run_surface_filter.py`, extend per-crystal database checkpointing to `02_run_bulk_filter.py` and `03_run_acid_filter.py`, and deploy large production batches onto Linux GPU cluster nodes with higher VRAM (`batch_size` scaling for MatterGen and parallel crystal workers for UMA).

#### Priority 3 — Deeper Catalysis Physics & Generative Exploration (Longer-Term Research Extensions)
9. **Operating Surface Coverage (`*O` Spectators) & Solvation Corrections in Filter 3:**
   * Under OER anode voltages ($> 1.5\text{ V}_{\text{RHE}}$), active metal-oxide surfaces are rarely bare — bridge sites are typically oxidized (`*O`-covered), and surrounding liquid water stabilizes `*OOH` via hydrogen bonding (~`0.2–0.3 eV`). Modeling a pre-oxidized surface (surface Pourbaix termination) and adding calibrated solvation corrections (or explicit water bilayers for final hits) directly resolves the bare-slab `RuO2` (`0.724 V`) discrepancy.
10. **Lattice Oxygen Mechanism (LOM) & Electrical Conductivity Screening:**
    * Some high-activity acidic OER oxides operate via lattice-oxygen participation rather than pure AEM, and practical catalysts also need electrical conductivity (small DFT band gap / metallic DOS). Adding a fast electronic band-gap check (e.g., via `MEGNet`/`CHGNet` or DFT) on dual-pass candidates would filter out wide-gap insulators (like pure $\text{Ta}_2\text{Nb}_3\text{O}_{12}$, `2.22 V`, or $\text{Nb}_2\text{O}_5$ / $\text{Ta}_2\text{O}_5$, `> 1.07 V`) before running 20-minute surface relaxations.
11. **Mitigating MatterGen Prototype Repetition & Scaling Generative Diversity:**
    * *Problem observed (Sections 2.5 & 6.5B):* Even after lowering `diffusion_guidance_factor` from `2.0` to `1.6`, MatterGen repeatedly converged onto the same low-energy prototypes inside constrained ternary spaces—three of the nine dual-pass generated structures were post-relaxation repeats (`matgen-00064` == `matgen-00079` $Cmmm$ $\text{TiMnO}_4$, `matgen-00059` == `matgen-00118` $Cmmm$ $\text{NbFeO}_4$, and `matgen-00019` == `mp-390` anatase $\text{TiO}_2$). At larger generation scales (thousands of crystals), unchecked prototype repetition causes diminishing returns in novel discoveries per GPU hour and warrants dedicated investigation.
    * *Model and sampling levers for greater structural variety:*
      * **Guidance and stochasticity tuning:** Systematically sweep lower `diffusion_guidance_factor` settings (`1.0–1.3`), vary random seeds across batches, and adjust reverse-diffusion stochasticity (e.g., corrector/Langevin noise levels in the MatterGen sampler) to escape dominant ground-state basins.
      * **Metastable-target conditioning & model diversity:** Benchmark the `chemical_system_energy_above_hull` checkpoint using a modest nonzero stability target (e.g., `0.03–0.06 eV/atom`) to encourage novel metastable polymorphs rather than collapsing onto known $0.00\text{ eV/atom}$ ground states; complement MatterGen with space-group conditioning, domain-specific fine-tuning on acid-stable oxide prototypes, or an independent generative/enumeration backend (such as `DiffCSP` or targeted cation-substitution templates).
    * *Expanding to larger and richer chemical spaces:*
      * Simple ternary spaces (`Ti-Mn-O`, `Nb-Fe-O`) have relatively few distinct stable structural basins, making mode collapse inherently more likely. Shifting generation budgets toward **quaternary (4-element) and quinary (5-element) spaces** and introducing additional acid-tolerant host or dopant elements (e.g., `W`, `Mo`, `Zr`, `Hf`, `Bi`, `Ce`, or broader combinations of `Ti/Ta/Nb/Sn/Sb` with `Mn/Fe/Co/Ni/Cr`) opens an exponentially larger configuration space where repeated structures become far rarer.
    * *Downstream implications for Filters 1, 2, and 3:*
      * **Filter 1 (Bulk Stability):** Expanding chemical spaces requires caching all constituent unary, binary, ternary, and higher-order Materials Project reference phases in `data/mp_cache/` (making the unary-fallback fix in Item 1 mandatory). Higher-order phase diagrams also introduce more competing decomposition pathways—typically reducing the raw bulk pass rate—and produce larger, lower-symmetry unit cells that require higher `FIRE` step limits (`max_steps > 200`) and expand the reference pool if a self-consistent pure-MACE hull (Item 4) is built.
      * **Filter 2 (Acid Stability):** Pourbaix diagram construction scales combinatorially with the number of non-H/O elements. While binary and ternary oxides evaluate in `< 1 s`, 4- and 5-metal Pourbaix diagrams involve far more multi-entry solid/ion combinations, increasing both MP API cache sizes and Pymatgen solver runtime, and requiring verification that newly added elements have reliable aqueous ion thermochemical data in Pymatgen.
      * **Filter 3 (Surface OER Activity):** Lower-symmetry, multi-element quaternary/quinary crystals generally yield larger slabs and many chemically inequivalent surface metal sites (`Ti` vs. `Ta` vs. `Co` vs. `Mn` terminations). This increases per-crystal UMA runtime toward the `30–60+ min` regime and raises the risk that a fixed `max_slabs=4, max_sites=4` budget misses the catalytically active site—amplifying the importance of per-`(h,k,l)` termination diversity (Item 3), two-stage hierarchical surface triage (Item 6), post-relaxation deduplication (Item 7), and multi-GPU cluster execution (Item 8).

---

### 7.3 Proposed Validation Roadmap (Filters 2, 3 & End-to-End Blind Benchmark)

Because only Filter 1 has been benchmarked against ground-truth data so far, the following three-part validation plan should be executed before starting to use the pipeline for its purpose:

#### 1. Filter 2 Validation (Pourbaix Accuracy & Kinetic Gap)
* **MACE-Fed vs. Pure-DFT Pourbaix Sensitivity Audit:** Evaluate all `346` bulk-passing MP benchmark oxides twice through Filter 2 — once with MACE-MP `e_form_per_atom_ev` (`mode="generated"`, current pipeline) and once with native Materials Project DFT energies (`mode="mp-id"`). Measure the exact false-negative rate caused by MACE's `+23.8 meV/atom` bias propagating into $\Delta G_{\text{pbx}}$ and determine whether `acid_stability_threshold` should be calibrated slightly (e.g., `0.12–0.13 eV/atom`) when fed by MACE.
* **Experimental Corrosion Cross-Check:** Compile a curated literature set of ~20–30 experimentally tested acidic OER oxides (including known acid-stable catalysts like $\text{IrO}_2$, $\text{MnSb}_2\text{O}_6$, $\text{CoSb}_2\text{O}_6$, $\text{Fe}_2\text{TiO}_5$, and known dissolving oxides like $\text{RuO}_2$, $\text{Co}_3\text{O}_4$, $\text{NiO}$, $\text{MnO}_2$) and compare their experimental stability numbers (S-numbers / ICP-MS dissolution rates) against predicted $\Delta G_{\text{pbx, max}}$.

#### 2. Filter 3 Validation (UMA `oc22` vs. Spin-Polarized DFT+U)
* **Adsorption-Energy Parity Benchmark:** Select ~15–20 diverse oxides spanning valve metals, $3d$ magnetic mixed oxides (`Ti-Mn-O`, `Fe-Nb-O`, `Ta-Co-O`), and PGM references (`IrO2`, `RuO2`). Compute $\Delta G_{*\text{OH}}$, $\Delta G_{*\text{O}}$, $\Delta G_{*\text{OOH}}$, and $\eta_{\text{OER}}$ with **spin-polarized PBE+U (VASP or Quantum ESPRESSO)** on the exact same relaxed slab and active site selected by UMA `oc22`.
* **Key Validation Metrics:** Measure MAE and Spearman rank correlation ($\rho$) for $\Delta G_{\text{ads}}$ and $\eta_{\text{OER}}$, check whether UMA `oc22` obeys expected oxide scaling relations ($\Delta G_{*\text{OOH}} - \Delta G_{*\text{OH}} \approx 3.2\text{ eV}$), and verify whether magnetic $3d$ oxides (like `matgen-00064` $\text{TiMnO}_4$) suffer spin-state errors similar to those seen in Filter 1.

#### 3. End-to-End Out-of-Distribution (Non-MP) Blind Benchmark
* **The Data-Leakage Problem:** Both `MACE-MP` (trained on `MPtrj`) and Materials Project convex-hull/Pourbaix caches already contain almost all MP benchmark oxides. Passing `mp-2723` ($\text{IrO}_2$) therefore tests *in-distribution* recall rather than true *generalization* to genuinely novel MatterGen crystals.
* **Proposed Blind Validation Protocol:** Select **3–5 experimentally well-characterized acidic OER oxides that are NOT present in Materials Project** (for example: newly reported quaternary/doped rutile, pyrochlore, or antimonate OER catalysts from 2023–2026 literature such as substituted $\text{Co}_x\text{Mn}_{1-x}\text{Sb}_2\text{O}_6$, $\text{Ti}$-stabilized $\text{MnO}_x$ polymorphs, or $\text{Ta}/\text{Nb}$-doped mixed oxides taken from ICSD/COD/crystallographic supplementary files — or, as a complementary controlled test, perform **strict leave-one-out holdouts** by stripping a known non-MP-trained polymorph from `data/mp_cache/`).
* **Execution & Acceptance Criteria:** Feed the raw unrelaxed CIF directly into `scripts/run_screening_pipeline.py` (Filters 1 → 2 → 3) completely blind, without manual intervention, and compare:
  1. Predicted relaxed lattice parameters vs. experimental XRD.
  2. Predicted $E_{\text{hull}}$ vs. known synthesizability (should pass $\le 0.08\text{ eV/atom}$).
  3. Predicted $\Delta G_{\text{pbx, max}}$ vs. experimental acidic durability (should match observed stability/corrosion behavior).
  4. Predicted $\eta_{\text{OER}}$ and active facet vs. published DFT/experimental overpotential rankings.

---

## 8. Appendix: Quick-Reference Scientific Glossary

| Term | Conceptual Explanation |
| :--- | :--- |
| **Unit Cell & CIF** | The smallest repeating 3D building block of a crystal (defined by box lengths $a, b, c$, angles $\alpha, \beta, \gamma$, and atomic coordinates). Stored in standard `.cif` text files. |
| **Miller Indices `(h k l)`** | Three integers specifying the orientation of a flat plane sliced through a 3D crystal lattice (e.g., `(100)` is a cube face, `(110)` is a diagonal slice). Different planes expose different atoms and catalytic activities. |
| **DFT (Density Functional Theory)** | First-principles quantum-mechanical simulation that calculates a crystal's total energy and atomic forces from electron density. Highly accurate, but orders of magnitude slower than ML models. |
| **Spin-Polarized DFT+U** | An enhanced form of DFT needed for magnetic $3d$ metals ($\text{Fe}, \text{Co}, \text{Ni}, \text{Mn}$). Accounts for electron spin alignment (magnetism) and adds a Hubbard $U$ correction to fix artificial electron delocalization in $d$-orbitals. |
| **MLIP (Machine-Learning Interatomic Potential)** | A neural network (`MACE-MP`, `FAIRChem UMA`) trained on massive DFT datasets to predict atomic energies, forces, and stresses at ~1,000–10,000× the speed of DFT. |
| **Convex Hull & $E_{\text{hull}}$** | The lowest-energy envelope formed by all competing solid phases in a chemical system. $E_{\text{hull}}$ (eV/atom) is how far a candidate sits *above* that floor: `0.00` = true ground state; $\le 0.08$ = plausibly synthesizable metastable crystal; $> 0.10$ = likely decomposes. |
| **Pourbaix Diagram ($\text{pH}$–$U$ Map)** | An electrochemical phase map showing whether a solid material stays intact or dissolves into aqueous ions as a function of acidity ($\text{pH}$) and applied electrical voltage ($U$). |
| **RHE vs. SHE** | Two voltage reference scales in electrochemistry. `SHE` (Standard Hydrogen Electrode) is fixed; `RHE` (Reversible Hydrogen Electrode) shifts with pH ($E_{\text{SHE}} = E_{\text{RHE}} - 0.05916\,\text{pH}$) so water splitting always starts at $1.23\text{ V}_{\text{RHE}}$. |
| **$\Delta G_{\text{pbx}}$** | Pourbaix decomposition energy (eV/atom): the thermodynamic driving force for a crystal to corrode/dissolve at a given $(\text{pH}, U)$. Lower is more corrosion-resistant. |
| **OER & Overpotential ($\eta_{\text{OER}}$)** | **OER** (Oxygen Evolution Reaction) splits water into $\text{O}_2$ at the anode. Water splitting theoretically requires $1.23\text{ V}$; **overpotential** ($\eta_{\text{OER}}$) is the *extra* voltage wasted to overcome the hardest surface reaction step. Lower $\eta_{\text{OER}}$ = better catalyst. |
| **CHE (Computational Hydrogen Electrode)** | A thermodynamic framework that avoids simulating aqueous protons/electrons directly by referencing OER surface intermediates ($*\text{OH}$, $*\text{O}$, $*\text{OOH}$) to gas-phase $\text{H}_2\text{O}$ and $\text{H}_2$ energies. |
| **Valve Metal** | Metals such as $\text{Ti}, \text{Ta}, \text{Nb}$ that spontaneously form ultra-stable, corrosion-resistant oxide layers in strong acid. |
| **Mode Collapse (Diffusion)** | A failure mode in generative AI where high guidance forces the model to repeatedly generate the exact same common crystal prototype instead of diverse novel structures. |
