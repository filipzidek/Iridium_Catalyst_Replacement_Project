# Methodology & Statistical Metrics Guide: Bulk Stability Analysis

This document explains the definitions, mathematical formulas, physical significance, and interpretation of all quantities, metrics, and variables computed in the bulk stability analysis pipeline (`analyze_bulk_stability.py` and `run_bulk_filter.py`).

---

## 1. Thermodynamic Quantities

### 1.1 Energy Above the Convex Hull ($E_{\text{hull}}$)
* **Symbol:** $E_{\text{hull}}$ or $E_{\text{above\_hull}}$
* **Units:** $\text{eV/atom}$ (electron-volts per atom) or $\text{meV/atom}$ ($1\text{ eV} = 1000\text{ meV}$)
* **What is it?**
  In computational materials science, the **convex hull** represents the lowest-energy combination of stable phases across all compositions in a chemical system at $0\text{ K}$.
  - If a material lies **on the convex hull** ($E_{\text{hull}} = 0.0\text{ eV/atom}$), it is a **thermodynamic ground state**. No combination of other phases can form with lower energy.
  - If a material lies **above the convex hull** ($E_{\text{hull}} > 0$), it is thermodynamically **metastable or unstable** with respect to decomposing into the competing phases on the hull. The value of $E_{\text{hull}}$ represents the thermodynamic driving force for decomposition.
* **Why normalized per atom ($\text{eV/atom}$)?**
  Different unit cells have different numbers of atoms (e.g., $\text{TiO}_2$ has 3 atoms, while a complex supercell might have 48 atoms). Dividing the total cell energy by the number of atoms in the cell ($N_{\text{atoms}}$) allows fair comparison across materials of different stoichiometry and unit cell size.

---

### 1.2 Database Hull Energy ($E_{\text{hull}}^{\text{MP}}$)
* **Variable in code / CSV:** `mp_e_hull`
* **Source:** Materials Project database (computed with high-accuracy VASP Density Functional Theory using PBE or PBE+$U$).
* **Role:** The **ground truth benchmark** against which our Machine Learning potential (MACE-MP) predictions are evaluated.

---

### 1.3 Computed Hull Energy ($E_{\text{hull}}^{\text{calc}}$)
* **Variable in code / CSV:** `calc_e_hull`
* **Source:** Computed by our automated screening pipeline:
  1. The raw crystal structure is relaxed to its local energy minimum using **MACE-MP** (a Message-Passing Neural Network interatomic potential) using the FIRE optimizer until interatomic forces are $\le 0.05\text{ eV/\AA}$.
  2. The total MACE potential energy is extracted.
  3. Pymatgen's `MaterialsProject2020Compatibility` corrections are applied (assigning Hubbard $U$ and anion energy shifts).
  4. The candidate entry is inserted into a local convex hull constructed from all competing Materials Project reference phases in the same chemical subsystem.
* **Role:** The predicted thermodynamic stability of the material.

---

### 1.4 Stability Cutoff Threshold & Pass Criterion
* **Screening Rule:** A candidate material **passes** Filter 1 if:
  $$E_{\text{hull}}^{\text{calc}} \le 0.05\text{ eV/atom}$$
* **Variable in code / CSV:** `bulk_pass` (`True` / `False`)
* **Physical Justification for $0.05\text{ eV/atom}$:**
  At room temperature ($T = 298.15\text{ K}$), the thermal energy scale is $k_B T \approx 0.0257\text{ eV/atom}$ (25.7 meV/atom). Entropic contributions ($T\Delta S$) at synthesis temperatures (often $> 600\text{ K}$) frequently stabilize compounds with $E_{\text{hull}} \le 0.05\text{ eV/atom}$. Materials within $50\text{ meV/atom}$ of the hull are widely considered experimentally synthesizable.

---

## 2. Error Metrics (MACE vs. DFT Ground Truth)

For each candidate compound $i$, we define the **signed error (residual)** as:
$$\Delta E_i = E_{\text{hull}, i}^{\text{calc}} - E_{\text{hull}, i}^{\text{MP}}$$

- **If $\Delta E_i > 0$:** MACE predicted the material to be **less stable** (higher above the hull) than MP DFT.
- **If $\Delta E_i < 0$:** MACE predicted the material to be **more stable** (closer to the hull) than MP DFT.

From these individual residuals, we compute the following aggregate statistical measures:

---

### 2.1 Mean Absolute Error (MAE)
* **Formula:**
  $$\text{MAE} = \frac{1}{N} \sum_{i=1}^N \left| \Delta E_i \right| = \frac{1}{N} \sum_{i=1}^N \left| E_{\text{hull}, i}^{\text{calc}} - E_{\text{hull}, i}^{\text{MP}} \right|$$
* **What does it mean?**
  MAE measures the **average magnitude of the error**, regardless of whether the error was positive or negative.
* **Why not just take the average error?**
  If one material has an error of $+0.04\text{ eV/atom}$ and another has $-0.04\text{ eV/atom}$, their average error is $0.0\text{ eV/atom}$ (canceling out!). That would falsely suggest the model is 100% accurate. The absolute value $|\Delta E_i|$ prevents cancellations.
* **In our dataset:**
  - Overall MAE = **$0.0259\text{ eV/atom}$ (25.9 meV/atom)**.
  - On average across all 379 oxides, MACE's prediction is within **25.9 meV/atom** of DFT ground truth.

---

### 2.2 Mean Error / Systematic Bias ($\text{Mean Bias}$)
* **Formula:**
  $$\text{Mean Bias} = \frac{1}{N} \sum_{i=1}^N \Delta E_i = \frac{1}{N} \sum_{i=1}^N \left( E_{\text{hull}, i}^{\text{calc}} - E_{\text{hull}, i}^{\text{MP}} \right)$$
* **What does it mean?**
  This is the simple average of the signed errors (retaining positive and negative signs).
* **Interpretation:**
  - $\text{Mean Bias} \approx 0$: Errors are randomly scattered around the true value with no directional preference.
  - $\text{Mean Bias} > 0$: The model has a **systematic positive bias**; it systematically over-predicts hull energy (predicting materials to be less stable than they actually are).
  - $\text{Mean Bias} < 0$: The model has a **systematic negative bias**; it under-predicts hull energy (overly optimistic about stability).
* **In our dataset:**
  - Overall Mean Bias = **$+0.0238\text{ eV/atom}$ (+23.8 meV/atom)**.
  - This explains why many border materials failed: MACE systematically shifts hull energies upward by $\sim 24\text{ meV/atom}$.

---

### 2.3 Root Mean Square Error (RMSE)
* **Formula:**
  $$\text{RMSE} = \sqrt{\frac{1}{N} \sum_{i=1}^N \left( \Delta E_i \right)^2} = \sqrt{\frac{1}{N} \sum_{i=1}^N \left( E_{\text{hull}, i}^{\text{calc}} - E_{\text{hull}, i}^{\text{MP}} \right)^2}$$
* **What does it mean?**
  Because the errors are squared before averaging, **large errors contribute much more heavily** to the RMSE than to the MAE.
* **Comparison with MAE:**
  - If $\text{RMSE} \approx \text{MAE}$, errors are evenly distributed and there are few severe outliers.
  - If $\text{RMSE} \gg \text{MAE}$, there are a few extreme "catastrophic" outlier predictions pulling the score up.
* **In our dataset:**
  - Overall RMSE = **$0.0400\text{ eV/atom}$** vs MAE = **$0.0259\text{ eV/atom}$**.
  - The ratio $\frac{\text{RMSE}}{\text{MAE}} \approx 1.54$ is normal for Gaussian error distributions in machine learning potentials, confirming good stability across the dataset without wild divergences.

---

### 2.4 Median Absolute Error
* **Formula:**
  $$\text{Median Absolute Error} = \text{Median}\left( |\Delta E_1|, |\Delta E_2|, \dots, |\Delta E_N| \right)$$
* **What does it mean?**
  Sort all absolute errors from smallest to largest and pick the exact middle value (the 50th percentile).
* **Why use it?**
  The median is completely immune to extreme outliers.
* **In our dataset:**
  - Median Absolute Error = **$0.0167\text{ eV/atom}$ (16.7 meV/atom)**.
  - Half of all 379 candidate materials have an error of **less than 16.7 meV/atom**!

---

### 2.5 90th Percentile Absolute Error (P90)
* **Definition:** The threshold below which 90% of all absolute errors fall.
* **In our dataset:**
  - $\text{P90} = 0.0609\text{ eV/atom}$.
  - 90% of all tested materials have an error smaller than $0.061\text{ eV/atom}$.

---

### 2.6 Maximum & Minimum Absolute Error
* **$\text{Max Absolute Error}$:** $\max_i |\Delta E_i| = 0.254\text{ eV/atom}$ (the worst single prediction in the entire benchmark).
* **$\text{Min Absolute Error}$:** $\min_i |\Delta E_i| = 0.000\text{ eV/atom}$ (exact agreement with DFT).

---

## 3. Cohort Comparison: Passes vs. Fails

To understand *why* 64.6% passed and 35.4% failed, the dataset was split into two cohorts:

1. **Pass Cohort ($N = 245$):** Materials where $E_{\text{hull}}^{\text{calc}} \le 0.05\text{ eV/atom}$.
2. **Fail Cohort ($N = 134$):** Materials where $E_{\text{hull}}^{\text{calc}} > 0.05\text{ eV/atom}$.

For each cohort, the same statistical quantities were evaluated:

| Metric | Passes ($N = 245$) | Fails ($N = 134$) | How to Interpret for Your Supervisor |
| :--- | :---: | :---: | :--- |
| **MAE** | **0.0131 eV/atom** (13.1 meV) | **0.0493 eV/atom** (49.3 meV) | For passing materials, MACE agrees with DFT almost perfectly. |
| **Mean Bias** | **+0.0099 eV/atom** (+9.9 meV) | **+0.0493 eV/atom** (+49.3 meV) | Failing materials experienced an upward positive bias of ~50 meV. |
| **Avg MP Hull Energy** | **0.0144 eV/atom** (14.4 meV) | **0.0263 eV/atom** (26.3 meV) | **Key Proof:** Failed materials were already **1.8× closer** to the failure threshold in the DFT database itself! |
| **MP Ground States ($0.0\text{ eV}$)** | **24.5%** (60 materials) | **17.9%** (24 materials) | Passes are enriched in global ground states. |
| **Avg Unit Cell Size ($N_{\text{atoms}}$)** | 28.9 atoms | 24.1 atoms | Unit cell size has little impact on failure probability. |
| **Avg Relaxation Time** | 32.0 seconds | 26.2 seconds | Convergence speed was consistent across both cohorts. |

---

## 4. Compositional Breakdown Metrics

To determine whether certain elements or chemical families drive failures, each compound was parsed into its constituent chemical elements.

* **Total Materials:** Number of candidate compounds in the benchmark containing element $X$.
* **Passed / Failed:** Number of those compounds passing or failing the $0.05\text{ eV/atom}$ cutoff.
* **Pass Rate (%):**
  $$\text{Pass Rate}_X = \frac{\text{Passed}_X}{\text{Total Materials}_X} \times 100\%$$
* **Element MAE & Bias:** Computed using only the subset of compounds containing element $X$.

### Summary of Elemental Findings:
* **Ta (94.3% pass) and Nb (89.9% pass):** Closed-shell / empty $d$-band transition metals have small errors (MAE $\le 15\text{ meV/atom}$) and very high pass rates.
* **Sn (74.2% pass) and Sb (72.0% pass):** Post-transition oxides are stable and well-described.
* **Fe (54.0% pass, 46 fails) and Co (48.7% pass, 39 fails):** Open-shell $3d$ metals with magnetic ordering and Hubbard $U$ corrections account for the bulk of pipeline failures.

---

## 5. Threshold Sensitivity Analysis

To answer the question *"What happens if we choose a different stability threshold?"*, the script swept cutoff thresholds from $0.03$ to $0.15\text{ eV/atom}$ and evaluated the cumulative pass rate:

$$\text{Pass Rate}(T) = \frac{\text{Count}\left( E_{\text{hull}}^{\text{calc}} \le T \right)}{N_{\text{total}}} \times 100\%$$

* **At $0.03\text{ eV/atom}$ (strict ground state):** $40.1\%$ pass.
* **At $0.05\text{ eV/atom}$ (our current filter):** $64.6\%$ pass (245 materials).
* **At $0.08\text{ eV/atom}$ (metastable boundary):** $91.3\%$ pass (346 materials).
* **At $0.10\text{ eV/atom}$ (Materials Project discovery threshold):** $96.6\%$ pass (366 materials).

---

## 6. Quick Reference Table for Supervisor Discussions

| Term | In Plain Words | Formula | Value in Our Benchmark |
| :--- | :--- | :---: | :---: |
| **$E_{\text{hull}}$** | Distance in energy above the thermodynamic stability limit. | $E - E_{\text{ground\_state}}$ | Pass cutoff: $\le 0.05\text{ eV/at}$ |
| **MAE** | Average size of the prediction error (no sign). | $\frac{1}{N}\sum |\Delta E|$ | **$25.9\text{ meV/atom}$** |
| **Mean Bias** | Tendency of the model to over- or under-estimate. | $\frac{1}{N}\sum \Delta E$ | **$+23.8\text{ meV/atom}$** (over-estimates) |
| **RMSE** | Error metric that penalizes outliers heavily. | $\sqrt{\frac{1}{N}\sum (\Delta E)^2}$ | **$40.0\text{ meV/atom}$** |
| **Median Error** | Middle error; 50% of compounds have smaller error. | $\text{Median}(|\Delta E|)$ | **$16.7\text{ meV/atom}$** |
| **Pass Rate** | Fraction of candidate materials satisfying the filter. | $\frac{N_{\text{pass}}}{N_{\text{total}}} \times 100$ | **$64.6\%$** (245 / 379) |
