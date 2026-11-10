# Technical Report: Thermodynamic Compatibility, Pseudopotential Mismatches, and Hubbard U Corrections in MLIP-Driven Phase Diagrams

**Date:** 2026-11-10  
**Project:** Iridium-Replacement Catalyst Screening Pipeline  
**Module:** Filter 1 (Bulk Stability: MACE Relaxation + Pymatgen Convex Hull)

---

## 1. Executive Summary

When evaluating crystal structures relaxed by machine learning interatomic potentials (MLIPs, specifically **MACE-MP**) against the **Materials Project (MP)** thermodynamic convex hull, we observed systematic failures where known, stable ground-state oxides exhibited artificially high energy above hull values ($E_{\text{hull}} > 0.4 - 1.4\text{ eV/atom}$).

Our investigation revealed that the issue does **not** stem from the crystal structures or the MACE relaxation (which converged with high geometric fidelity to known DFT ground states). Instead, the discrepancy arises from the **`pymatgen.analysis.compatibility.MaterialsProject2020Compatibility`** scheme, which was originally authored strictly for VASP density functional theory (DFT) outputs:

1. **Failure Mode 1 (Resolved - Pseudopotential Validation):** `check_potcar=True` (default) rejects any MLIP structure containing semi-core pseudopotential elements (`Ti_pv`, `Nb_pv`, etc.) because ML potentials do not generate VASP `POTCAR` files. This stripped the **$-0.7\text{ eV}$ per Oxygen atom** anion correction, inflating $E_{\text{hull}}$ by $\sim +0.45\text{ eV/atom}$. Setting `check_potcar=False` solved this for $d^0$, post-transition, and $5d$ oxides ($\text{Nb-O}$, $\text{Ti-O}$, $\text{Sb-O}$, $\text{Sn-O}$, $\text{Ir-O}$), bringing their $E_{\text{hull}}$ to $0.005 - 0.03\text{ eV/atom}$ (100% pass rate).
2. **Failure Mode 2 (Identified - Hubbard U Mixing Incompatibility):** The remaining 50% of candidate failures consist exclusively of $3d$ transition metal oxides containing **$\text{Fe}$, $\text{Mn}$, and $\text{Co}$**. In Materials Project, these elements must be treated with $\text{GGA}+U$. Passing them as `"run_type": "GGA"` causes `MaterialsProject2020Compatibility` to reject them as invalid calculations, stripping both the oxide anion correction and the $\text{GGA}/\text{GGA}+U$ elemental mixing correction (penalizing candidates by **$> 1.2\text{ eV/atom}$**).

---

## 2. Experimental Data: 10 Random Benchmark Samples

The table below summarizes the 10 candidate materials randomly sampled from `data/benchmarks/candidates.csv` evaluated through MACE relaxation and convex hull calculation:

| Material ID | Formula | Chemical Space | Initial $E_{\text{hull}}$ (`check_potcar=True`) | Updated $E_{\text{hull}}$ (`check_potcar=False`) | Status | Primary Reason |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`mp-1470`** | $\text{Nb}_{24}\text{O}_{58}$ | $\text{Nb-O}$ | $0.4918\text{ eV/at}$ | **$0.0059\text{ eV/at}$** | **PASSED** | Correct oxide correction applied |
| **`mp-1220489`** | $\text{Nb}_2\text{O}_{16}\text{Sb}_6$ | $\text{Nb-Sb-O}$ | $0.4713\text{ eV/at}$ | **$0.0132\text{ eV/at}$** | **PASSED** | Correct oxide correction applied |
| **`mp-766361`** | $\text{Nb}_{20}\text{O}_{50}$ | $\text{Nb-O}$ | $0.5049\text{ eV/at}$ | **$0.0142\text{ eV/at}$** | **PASSED** | Correct oxide correction applied |
| **`mp-1217129`** | $\text{NbO}_8\text{Ti}_3$ | $\text{Nb-Ti-O}$ | $0.4838\text{ eV/at}$ | **$0.0257\text{ eV/at}$** | **PASSED** | Correct oxide correction applied |
| **`mp-978114`** | $\text{Sn}_{10}\text{O}_{12}$ | $\text{Sn-O}$ | $0.4123\text{ eV/at}$ | **$0.0376\text{ eV/at}$** | **PASSED** | Correct oxide correction applied |
| `mp-1101114` | $\text{Co}_6\text{O}_{30}\text{Ti}_{12}$ | $\text{Co-Ti-O}$ | $0.6795\text{ eV/at}$ | $0.6795\text{ eV/at}$ | FAILED | Contains $\text{Co}$ ($3d$ transition metal, missing $+U$ mixing) |
| `mp-18759` | $\text{Mn}_6\text{O}_8$ | $\text{Mn-O}$ | $1.1350\text{ eV/at}$ | $1.1350\text{ eV/at}$ | FAILED | Contains $\text{Mn}$ ($3d$ transition metal, missing $+U$ mixing) |
| `mp-760003` | $\text{Fe}_{18}\text{O}_{32}\text{Ti}_6$ | $\text{Fe-Ti-O}$ | $1.1780\text{ eV/at}$ | $1.1780\text{ eV/at}$ | FAILED | Contains $\text{Fe}$ ($3d$ transition metal, missing $+U$ mixing) |
| `mp-1216930` | $\text{Fe}_5\text{O}_8\text{Ti}$ | $\text{Fe-Ti-O}$ | $1.2644\text{ eV/at}$ | $1.2644\text{ eV/at}$ | FAILED | Contains $\text{Fe}$ ($3d$ transition metal, missing $+U$ mixing) |
| `mp-19770` | $\text{Fe}_4\text{O}_6$ ($\text{Fe}_2\text{O}_3$) | $\text{Fe-O}$ | $1.4436\text{ eV/at}$ | $1.4436\text{ eV/at}$ | FAILED | Contains $\text{Fe}$ ($3d$ transition metal, missing $+U$ mixing) |

---

## 3. Detailed Root-Cause Analysis

### Problem 1: The VASP Pseudopotential Check (`check_potcar`)

#### Symptoms
Whenever a candidate structure containing Titanium (`Ti`), Niobium (`Nb`), Vanadium (`V`), or Zirconium (`Zr`) was processed, `compute_hull.py` printed:
```text
Warning: Candidate entry <material_id> was filtered out by compatibility scheme.
```
Consequently, $E_{\text{hull}}$ hovered around $0.45 - 0.52\text{ eV/atom}$ for materials known to be ground states in Materials Project.

#### Origin
To run `pymatgen` compatibility checks, `compute_hull.py` had constructed mock VASP parameters:
```python
mock_parameters = {
    "run_type": "GGA",
    "is_hubbard": False,
    "potcar_spec": [
        {"titel": f"PAW_PBE {el.symbol}", "hash": None}
        for el in struct.composition.elements
    ],
}
```
When `MaterialsProject2020Compatibility.process_entry(raw_candidate)` runs, it invokes internal POTCAR verification rules:
```python
# pymatgen/analysis/compatibility/__init__.py line 213
raise CompatibilityError(f"Incompatible POTCAR {psp_settings}, expected {expected_psp}")
# Error: Incompatible POTCAR {'Ti', 'O'}, expected {'Ti_pv', 'O'}
```
Because Materials Project standard DFT runs for elements like $\text{Ti}$ and $\text{Nb}$ used semi-core pseudopotentials (`Ti_pv` with $3p$ electrons in valence, `Nb_pv` with $4p$ electrons in valence), the mock string `PAW_PBE Ti` was rejected.

#### How It Was Fixed
In standardized machine learning potential benchmark suites (such as **Matbench Discovery**, Riebesell et al., 2023–2024), ML potential outputs have no VASP POTCAR files. The standard method used by Matbench Discovery is:
```python
compat = MaterialsProject2020Compatibility(check_potcar=False)
```
Disabling the POTCAR name check allows `pymatgen` to bypass VASP file validation and successfully apply the composition-based **MP2020 anion oxide correction** ($-0.702\text{ eV}$ per $\text{O}$ atom).

---

### Problem 2: Hubbard U and Functional Mixing Incompatibility ($3d$ Metals)

#### Symptoms
Even with `check_potcar=False`, materials containing **$\text{Fe}$, $\text{Mn}$, and $\text{Co}$** failed with enormous $E_{\text{hull}}$ values:
- $\text{Fe}_2\text{O}_3$ (`mp-19770`): $E_{\text{hull}} = 1.4436\text{ eV/atom}$
- $\text{Fe-Ti-O}$ (`mp-760003`): $E_{\text{hull}} = 1.1780\text{ eV/atom}$
- $\text{Mn-O}$ (`mp-18759`): $E_{\text{hull}} = 1.1350\text{ eV/atom}$

#### Origin & Physical Mechanism
1. **The Materials Project Calculation Standard**:
   Materials Project computes transition metals in oxygen environments using **$\text{GGA}+U$** (PBE+U) to counteract the self-interaction error of localized $3d$ electrons:
   - $\text{Fe}$: $U = 5.3\text{ eV}$
   - $\text{Mn}$: $U = 3.9\text{ eV}$
   - $\text{Co}$: $U = 3.32\text{ eV}$
   - $\text{Ni}$: $U = 6.2\text{ eV}$
2. **Elemental vs Oxide References**:
   Pure metallic Iron ($\text{Fe}$) is computed with standard **$\text{GGA}$** ($U=0$), while Iron Oxide ($\text{Fe}_2\text{O}_3$) is computed with **$\text{GGA}+U$**. To put both on the same convex hull, Materials Project derives an **energy mixing correction** (typically $\sim -1.8\text{ eV}$ per $\text{Fe}$ atom in oxides).
3. **What `MaterialsProject2020Compatibility` Did**:
   When our code fed an iron oxide structure with:
   ```python
   parameters = {"run_type": "GGA", "is_hubbard": False}
   ```
   `MaterialsProject2020Compatibility` inspected the entry and determined that:
   > *"An iron oxide calculated in pure GGA without Hubbard U is an invalid/unsupported calculation under the MP2020 scheme."*

   It therefore returned `None`.
4. **The Consequence**:
   Because `process_entry` returned `None`, the candidate had **both corrections completely omitted**:
   - Oxide anion correction: discarded ($-4.12\text{ eV}$)
   - $\text{GGA}/\text{GGA}+U$ mixing correction: discarded ($-9.02\text{ eV}$)
   - **Total missing correction: $-13.14\text{ eV}$ over 10 atoms $= 1.314\text{ eV/atom}$!**
   
   Subtracting $1.314\text{ eV/atom}$ from the initial $1.4436\text{ eV/atom}$ leaves the true intrinsic MACE error at only **$\sim 0.129\text{ eV/atom}$**.

---

## 4. How the Competing Reference Hulls Are Structured

When querying Materials Project (`mp-api`), each cached chemical system (e.g. `Ir-O.json.gz`, `Co-Fe-O-Ta.json.gz`) contains:
1. **Ground States (`is_stable=True`):**
   Only phases with $E_{\text{above\_hull}} = 0$ are retained. In $\text{Ir-O}$, there are 4 entries: $\text{O}_2$ gas (`mp-12957`), $\text{Ir}$ metal (`mp-101`), rutile $\text{IrO}_2$ (`mp-2723`), and $\text{IrO}_3$ (`mp-1097041`).
2. **Pre-Applied Corrections:**
   In modern `mp-api` (specifically the `GGA_GGA+U_R2SCAN` unified phase diagram), all reference entries already have their respective MP2020 corrections and SCAN/PBE energy alignment offsets embedded into `entry.correction`.
3. **Convex Hull Invariant:**
   To obtain a valid distance to the hull ($E_{\text{hull}}$), the candidate entry must have an identical correction scheme applied to its raw energy. If the reference hull has $-0.7\text{ eV/O}$ and $-1.8\text{ eV/Fe}$ baked in, the candidate must also have those adjustments applied.

---

## 5. Potential Solutions to Explore

To achieve accurate stability filtering for $3d$ transition metal oxides ($\text{Fe, Mn, Co, Ni}$), three strategies can be evaluated:

### Option A: Standard Matbench / MP Parameterization
Assign the canonical Materials Project Hubbard parameters to the candidate entry when transition metals are present in an oxide:
```python
hubbards = {"Fe": 5.3, "Mn": 3.9, "Co": 3.32, "Ni": 6.2, "V": 3.25, "Mo": 4.38}
candidate_elements = {el.symbol for el in comp.elements}
active_hubbards = {el: hubbards[el] for el in candidate_elements if el in hubbards}

is_oxide = "O" in candidate_elements
use_hubbard = bool(is_oxide and active_hubbards)

parameters = {
    "run_type": "GGA+U" if use_hubbard else "GGA",
    "is_hubbard": use_hubbard,
    "hubbards": active_hubbards if use_hubbard else {},
}
```
*Rationale:* MACE-MP-0 was trained on the MPtrj dataset where oxide structures of these transition metals were calculated with $\text{GGA}+U$. Their energies therefore conceptually match the $\text{GGA}+U$ energy surface.

### Option B: Pure Chemical-Potential / Formation Energy Calibration
Instead of relying on `MaterialsProject2020Compatibility` to guess VASP parameters, calibrate elemental chemical potentials $\mu_i$ directly for the MACE potential against the unary MP endpoints ($\text{Fe, Co, Mn, O}_2$), and build the convex hull using MACE-self-consistent references.

### Option C: Shift Threshold for $3d$ Oxides
Acknowledge the known systematic offset between uncorrected MLIP energies and MP2020 $+U$ mixing schemes by using a relaxed screening threshold (e.g. $E_{\text{hull}} \le 0.15\text{ eV/atom}$) specifically for candidate oxides containing localized $3d$ centers.

---

## 6. Prompt for Further AI / Gemini Research

Copy and paste the prompt below into a Gemini session to conduct deeper literature and theoretical analysis:

````markdown
I am developing an automated screening pipeline for electrochemical catalysts (Iridium-replacement candidates for acidic OER). The workflow takes crystal structures (either from Materials Project or generative diffusion models), relaxes them with MACE-MP (medium), and evaluates their thermodynamic stability (energy above hull, E_hull) against Materials Project phase diagrams using pymatgen.

I have encountered a significant methodology issue regarding pymatgen's `MaterialsProject2020Compatibility`:

1. Context:
   - For non-Hubbard oxides (e.g. Nb-O, Ti-O, Sb-O, Sn-O, Ir-O), setting `MaterialsProject2020Compatibility(check_potcar=False)` correctly applies the MP2020 anion oxide correction (-0.702 eV per O atom) and yields accurate E_hull values (< 0.03 eV/atom) matching MP ground truth.
   - For 3d transition metal oxides (Fe-O, Mn-O, Co-O), the candidate entry fails because `MaterialsProject2020Compatibility` requires GGA+U (e.g. U=5.3 eV for Fe, 3.9 eV for Mn). If passed as pure GGA, compat.process_entry() returns None, discarding both the -0.7 eV/O oxide correction and the -1.8 eV/Fe GGA/GGA+U mixing correction. This inflates E_hull by > 1.2 eV/atom (e.g. Fe2O3 has E_hull = 1.44 eV/atom instead of ~0.0 eV/atom).

2. Questions for Research:
   a) How does the Matbench Discovery benchmark framework (or similar MLIP evaluation pipelines) treat MACE-MP-0 energies when constructing phase diagrams with MP2020Compatibility?
   b) Since MACE-MP-0 was trained on MPtrj (which contains a mix of GGA, GGA+U for transition metal oxides, and R2SCAN), what `parameters` dictionary (`run_type`, `is_hubbard`, `hubbards`) should be assigned to a ComputedStructureEntry from a MACE-relaxed structure so that `MaterialsProject2020Compatibility` applies the proper energy corrections without rejection?
   c) Is it standard practice to synthesize mock Hubbard parameters (`"run_type": "GGA+U"`, `"is_hubbard": True`, `"hubbards": {"Fe": 5.3}`) for oxide candidates, or is there an alternative recommended workflow in pymatgen (e.g. using `MaterialsProject2020Compatibility` with specific flags, or using uncorrected phase diagrams)?
   d) What is the expected intrinsic error of MACE-MP-0 for transition metal oxide formation energies compared to MP DFT?
````
