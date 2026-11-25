# Context & Master Prompt for Gemini Notebook: Neural Network Crystal Generation

This document is specifically structured to be uploaded or pasted directly into a **Gemini Notebook** (e.g., Google NotebookLM or a Gemini workspace) that contains your academic literature on neural network crystal generation.

It is divided into two distinct sections:
1. **Part 1: Codebase & Pipeline Context** — Gives Gemini Notebook a complete understanding of how this repository works, the screening funnel, hardware constraints, data formats, and how downstream filters interact with generated crystals.
2. **Part 2: Master Research & Specification Prompt** — Instructs Gemini Notebook to analyze your papers (specifically evaluating **OMatG, PLAID++, Chemeleon, and MatterGen**), demystify the generation mechanics, determine optimal chemical spaces for acidic OER catalysts, and synthesize a turnkey implementation blueprint (`ai_instructions/crystal_generation_spec.md`) for our autonomous coding agent.

---

# Part 1: Repository Architecture & Pipeline Context

## 1. Scientific Mission: Acidic OER Iridium Replacement
The mission of this repository (`Ir_Replacement_Project`) is the computational discovery of novel, earth-abundant solid-state crystalline catalysts to replace iridium ($\text{Ir}$) in the acidic **Oxygen Evolution Reaction (OER)** for proton exchange membrane (PEM) water electrolysis.

Key electrochemical challenges:
* Under acidic conditions ($\text{pH} \le 2$) and high anodic potentials ($U \ge 1.5\text{ V vs. RHE}$), nearly all non-noble transition metals dissolve.
* State-of-the-art benchmark catalysts rely on scarce precious metals ($\text{IrO}_2$, $\text{RuO}_2$).
* Target search spaces focus on **complex multinary transition metal oxides** (combinations of $\text{Ti, Mn, Fe, Co, Ni, Nb, Ta, Sn, Sb, Pb, Bi, Ce, O}$) where acid-stable valve metal matrices ($\text{Ti, Ta, Nb, Sn, Sb}$) stabilize catalytically active $3d$ transition metal centers ($\text{Co, Ni, Mn, Fe}$).

## 2. The Computational Screening Funnel
Candidate crystals are screened through a multi-stage funnel:

```
┌─────────────────────────────────────────────────────────────┐
│ Stage 0: Generative Neural Network (TARGET OF THIS MODULE)  │
│ Generates novel 3D periodic crystal structures (.cif)       │
└──────────────────────────────┬──────────────────────────────┘
                               │ Writes to data/raw_cifs/generated/
                               ▼
┌─────────────────────────────────────────────────────────────┐
│ Stage 1: Bulk Thermodynamic Stability Filter (Implemented)  │
│ - Geometric relaxation with MACE-MP interatomic potential    │
│ - Variable-cell FIRE optimization (|F| ≤ 0.05 eV/Å)         │
│ - Convex Hull analysis via Pymatgen (E_hull ≤ 0.08 eV/atom)  │
└──────────────────────────────┬──────────────────────────────┘
                               │ Passed structures -> results/01_bulk_stability/
                               ▼
┌─────────────────────────────────────────────────────────────┐
│ Stage 2: Acid Electrochemical Stability (In Development)    │
│ - Pourbaix diagram dissolution analysis at OER pH & voltage │
│ - Solid-passivation vs aqueous-dissolution verification      │
└──────────────────────────────┬──────────────────────────────┘
                               │ Acid-stable candidates
                               ▼
┌─────────────────────────────────────────────────────────────┐
│ Stage 3: Surface & Electrocatalytic Activity (In Dev)       │
│ - Surface slab generation and OER intermediate adsorption   │
│ - ΔG_O*, ΔG_OH*, ΔG_OOH* binding energies & overpotential   │
└─────────────────────────────────────────────────────────────┘
```

## 3. Current Pipeline State & The Integration Interface
* **Current State:** The pipeline has been validated on 379 Materials Project benchmark crystals (`data/benchmarks/candidates.csv`), with reference thermodynamic phase diagrams pre-cached offline in `data/mp_cache/` (31 maximal chemical subsystems).
* **The Missing Link:** The pipeline needs a generative model to produce *novel, unindexed* crystal candidates.
* **The Output Interface:** The generative module must output valid Crystallographic Information Files (`.cif`) into:
  ```text
  data/raw_cifs/generated/<candidate_id>.cif
  ```
* **Downstream Execution:** Once CIF files are written, the existing bulk filter evaluates them with a single command:
  ```powershell
  .venv\Scripts\python scripts/02_run_bulk_filter.py --input-dir data/raw_cifs/generated
  ```

## 4. Technical Environment & Compute Constraints
* **Operating System:** Windows 11 (PowerShell environment).
* **Python Version:** `3.12` (tested with Python `3.12.7`).
* **Compute:** NVIDIA CUDA GPU available for inference (CPU fallback supported).
* **Virtual Environments:**
  - `.venv`: Main simulation environment containing `torch==2.15.0`, `mace-torch==0.3.17`, `ase==3.29.0`, `pymatgen==2026.10.24`, `scipy==1.17.1`, `numpy==1.26.4`.
  - `.venv-downloader`: Dedicated environment for Materials Project API querying (`mp-api==0.47.0`).
  - *Generative Isolation:* If the recommended generative model requires pinned versions (such as `torch-geometric`, `torch-scatter`, or older PyTorch), it can be placed in its own virtual environment (e.g., `.venv-generative` with `requirements-generative.txt`).

## 5. Repository Layout
```text
Ir_Replacement_Project/
├── ai_instructions/          # Specs and instructions for autonomous coding agents
├── configs/                  # Model and filter configurations
├── data/
│   ├── benchmarks/           # candidates.csv (benchmark candidate list)
│   ├── mp_cache/             # Pre-cached convex hull reference data (.json.gz)
│   └── raw_cifs/
│       ├── benchmarks/       # Benchmark CIF files from Materials Project
│       └── generated/        # TARGET DROP FOLDER FOR GENERATED CIFs
├── docs/                     # Methodology and technical reports
├── future_steps/             # Roadmap specifications
├── results/
│   └── 01_bulk_stability/   # Relaxed CIFs (*_relaxed.cif) and metadata (*_relaxed_meta.json)
├── scripts/
│   ├── 00_download_mp_refs.py
│   ├── 01_download_benchmark_cifs.py
│   ├── 02_run_bulk_filter.py # MACE relaxation + convex hull runner
│   └── analysis/             # Benchmark statistical analysis
├── src/
│   ├── bulk_stability/       # Cache management & chemical system utilities
│   ├── filters/              # Filter implementations (MACE relaxer.py, hull.py)
│   └── utils/                # Element space helpers and entry extractors
├── GEMINI.md                 # Agent execution & safety policy
└── requirements.txt          # Main simulation dependencies
```

---

# Part 2: Master Research & Specification Prompt for Gemini Notebook

> ### Copy and Paste the Prompt Below into Your Gemini Notebook:

---

**Role:** You are acting as the Chief AI Materials Scientist and Generative Modeling Architect. You have access to academic literature and technical documentation on generative AI for crystalline materials—specifically covering **OMatG (Open Materials Generator / OMat24 models), PLAID++, Chemeleon, and MatterGen**.

**Task:** Synthesize the research literature in the context of the `Ir_Replacement_Project` described above, resolve foundational generative design questions, and create a complete, self-contained implementation specification file titled:
`ai_instructions/crystal_generation_spec.md`

This specification will be given directly to an autonomous AI coding agent operating in the workspace to implement the crystal generation module end-to-end.

---

### Step 1: Model Selection & Justification (Pick the Best Model)
Evaluate the 4 candidate models against our project constraints:
1. **MatterGen** (Microsoft Research)
2. **OMatG / OMat24 Generative Models** (Meta FAIR / Open Materials 2024)
3. **PLAID++**
4. **Chemeleon**

**Evaluation Criteria:**
* **Pre-trained Checkpoint Availability:** Must have publicly downloadable, ready-to-use pre-trained weights (trained on MP, Alexandria, or OMat24). We will **NOT** train from scratch.
* **Ease of Inference:** Must support a straightforward Python/PyTorch inference pipeline that can run locally on an NVIDIA GPU or CPU under Windows/PowerShell.
* **Multi-Element Oxide Capability:** Must handle complex oxides containing 3 to 5 distinct element types with realistic lattice geometry and atomic packings.
* **Structural Validity:** Must output periodic 3D crystal structures (lattice vectors, fractional coordinates, space group symmetry) cleanly exportable to `.cif` format.

**Decision Output:** Select **ONE** definitive model that is best suited for immediate implementation right now. Clearly explain why it was chosen over the other three.

---

### Step 2: Demystifying Crystal Generation & Required Inputs
Explain clearly how this generative model works in practice and what inputs are needed to generate crystals:

1. **How Generation Works:**
   * How does the model represent a periodic crystal (fractional coordinates $\mathbf{r}_i \in [0, 1)^3$, unit cell lattice matrix $\mathbf{L} \in \mathbb{R}^{3 \times 3}$, and atomic species $z_i$)?
   * How does the sampling loop work (e.g., reverse diffusion steps, denoising score matching, or autoregressive generation)?
2. **What Inputs Must Be Provided to the Generator:**
   * Does the model support **unconditional generation** (sampling random stable crystals without constraints)?
   * Does it support **composition-conditioned generation** (e.g., providing a chemical formula or element list like `{"Ti": 1, "Mn": 1, "O": 3}` or chemical system `Ti-Mn-O`)?
   * Does it require an initial cell volume, space group, or number of atoms per unit cell?
   * **Recommendation:** What is the most reliable, practical input mode for our automated screening pipeline?

---

### Step 3: Determining the Target Chemical Space for Acidic OER
The user wants the system to intelligently identify which chemical element combinations are most promising for replacing Iridium in acidic water oxidation:

1. **Electrochemical & Thermodynamic Principles:**
   * Why do $3d$ transition metals ($\text{Co, Ni, Mn, Fe}$) offer high intrinsic catalytic activity but suffer severe dissolution under acidic OER conditions ($\text{pH} \le 2$, $U \ge 1.5\text{ V}$)?
   * How do acid-stable passivating valve metals ($\text{Ti, Nb, Ta, Sn, Sb, Pb, Bi, Ce}$) protect active sites through protective matrix formation or dopant stabilization?
2. **Recommended Chemical Systems:**
   * Propose a curated list of **5 to 10 specific multinary chemical spaces** (e.g., $\text{Ti-Mn-O}$, $\text{Ta-Co-O}$, $\text{Sn-Sb-Ni-O}$, $\text{Nb-Fe-O}$, $\text{Ti-Ta-Co-O}$) that the generative model should target first.
   * Provide chemical rationale (Pourbaix stability, d-band center tuning, conductivity, and known active structural motifs like rutile, spinel, or pyrochlore).

---

### Step 4: The Turnkey Implementation Specification (`crystal_generation_spec.md`)
Synthesize your findings into a comprehensive, production-grade specification file formatted with clear headings, code blocks, and instructions:

```markdown
# Specification: De Novo Crystal Generation Module for Iridium-Replacement Catalysts

## 1. Overview & Selected Architecture
[Summary of selected model, pre-trained weights location, and why it fits our pipeline]

## 2. Environment & Dependency Setup
- Specify whether to use existing `.venv` or create `.venv-generative`.
- Exact pip packages, version requirements, and installation commands for Windows PowerShell.

## 3. Directory Layout to Implement
Define exact file paths:
- `src/generative/config.py`
- `src/generative/model_loader.py`
- `src/generative/sampler.py`
- `src/generative/validator.py`
- `configs/generative.yaml`
- `scripts/03_generate_crystals.py`
- `tests/test_generative.py`

## 4. Step-by-Step Implementation Guide
For each file:
- Detailed class and function signatures with type hints.
- Logic for downloading and caching pre-trained checkpoints locally.
- Sampling loop implementation (batch size, diffusion steps, temperature/guidance scale).
- Conversion from model tensors to `ase.Atoms` or `pymatgen.core.Structure`.
- Sanity validation checks before disk writing:
  * Minimum interatomic distance check (e.g., $d_{\min} \ge 1.2\text{ \AA}$ to avoid unphysical overlaps).
  * Oxidation/electronegativity reasonableness.
  * Structure write to `data/raw_cifs/generated/{model_name}_{composition}_{uuid}.cif`.

## 5. CLI Interface Design (`scripts/03_generate_crystals.py`)
Define CLI arguments:
- `--elements` or `--formula` (target chemical space)
- `--num-samples` (number of candidate crystals to sample)
- `--output-dir` (default: `data/raw_cifs/generated`)
- `--batch-size`, `--device` (cuda / cpu)
- `--seed`

## 6. End-to-End Verification Protocol
- Unit tests to mock model sampling.
- Test run generating 5 sample CIFs.
- Handoff test: running `.venv\Scripts\python scripts/02_run_bulk_filter.py --input-dir data/raw_cifs/generated` on the newly generated crystals to verify seamless integration with MACE relaxation.
```

---

*Ensure all instructions are rigorous, unambiguous, and executable by an autonomous coding agent.*
