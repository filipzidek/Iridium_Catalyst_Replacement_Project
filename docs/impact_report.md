# Iridium Catalyst Replacement Project — Impact Report

**Supervising Company:** Omterra | **Project Team:** Filip Zidek, Xinran Ge | **Date:** December 18, 2026

## 1. Executive Summary

Scaling green hydrogen via **Proton Exchange Membrane Water Electrolysis (PEMWE)** is essential for decarbonizing European industry and heavy transport. Commercial PEMWE anodes currently rely on **iridium oxide ($\text{IrO}_2$)** to catalyze the Oxygen Evolution Reaction (OER) in strong acid. Because global iridium production is only ~7–8 tonnes/year and concentrated in constrained foreign supply chains, iridium scarcity creates a severe cost and scale-up bottleneck.

To address this challenge for Omterra, this project built and validated an **AI-accelerated computational catalyst screening pipeline** running on a single 4 GB workstation GPU (architected for future Linux GPU cluster scaling). By pairing generative crystal AI (**MatterGen**), Machine-Learning Interatomic Potentials (**MACE-MP** and **FAIRChem UMA `oc22`**), and electrochemical thermodynamics (**Pymatgen**), the pipeline invents and filters earth-abundant oxide candidates **orders of magnitude faster** than conventional Density Functional Theory (DFT).

## 2. Technical Implementation & Key Results

The modular four-stage pipeline tracks **554** oxide structures (`379` Materials Project benchmarks and `175` generated crystals) with offline reference caching, automated quality control, and a cumulative master database:

* **Stage 0 — Crystal Generation (`MatterGen`):** Generated **175** validated 3D oxides across 7 target chemical spaces (`Ti-Mn-O`, `Ta-Co-O`, `Sn-Sb-Ni-O`, `Nb-Fe-O`, `Ti-Ta-Co-O`, `Ti-Cr-Mn-O`, `Ta-Sn-Mn-O`), embedding active $3d$ metals into corrosion-resistant valve-metal or antimony-tin oxide hosts.
* **Filter 1 — Bulk Stability (`MACE-MP` + Convex Hull):** Relaxes crystals (`~15–30 s/crystal`) and computes energy above hull ($E_{\text{hull}}$). Validated on 379 benchmarks against DFT (**MAE = 25.9 meV/atom**), calibrating the cutoff to **$E_{\text{hull}} \le 0.08\text{ eV/atom}$** (`91.3%` recall). **373/554** passed (`346` MP, `27` generated).
* **Filter 2 — Acid Stability (Pourbaix):** Evaluates aqueous corrosion resistance across 221 points ($\text{pH } 0\text{–}3$, $1.23\text{–}2.00\text{ V}_{\text{RHE}}$; `< 1.5 s/crystal`), retaining **149** dual-pass oxides (`139` MP, `9` valid generated + `1` unconverged artifact).
* **Filter 3 — Surface OER Activity (`FAIRChem UMA oc22` + CHE):** Cleaves low-index slabs, relaxes OER intermediates ($*\text{OH}, *\text{O}, *\text{OOH}$) **6.5× faster** on GPU than CPU `MACE-MP`, applies 7 post-relaxation QC checks (`872/1,212 = 71.9%` valid), and computes theoretical overpotential ($\eta_{\text{OER}} \le 0.50\text{ V}$). Screened **26 oxides** (`100%` of the `9` valid generated dual-pass crystals + `17` benchmarks) at **19.0 min/crystal** (~8.2 GPU-hours total).

**Core Scientific Outcomes:** The pipeline discovered **1 unique novel earth-abundant oxide** passing all three filters—orthorhombic ($Cmmm$) **$\text{TiMnO}_4$** (`matgen-00079` / `00064`, independently reproduced within `3 mV` at **$\eta_{\text{OER}} = 0.431\text{–}0.434\text{ V}$**, vs. $\text{IrO}_2$ at `0.359 V`)—plus **6 Tier-2 earth-abundant near-misses** (`0.55–0.67 V`, including novel $Cmmm$/$P2/c$ $\text{NbFeO}_4$ and trirutile $\text{Ta}_2\text{FeO}_6$, $\text{Ta}_2\text{NiO}_6$, $\text{Ta}_4\text{FeCoO}_{12}$). Crucially, $3d$-doping acid-stable valve-metal hosts reduced median $\eta_{\text{OER}}$ by **320 mV** (`0.917 V` $\rightarrow$ `0.597 V`), quantitatively validating the mixed-metal stabilization hypothesis.

## 3. Regional Impact (Switzerland & Europe)

Replacing iridium catalysts and accelerating discovery via AI delivers direct economic, supply-chain, and climate benefits for Omterra, Swiss cleantech R&D, and regional green hydrogen deployment:

| Impact Dimension | Scope | Estimated Quantitative Impact |
| :--- | :--- | :--- |
| **R&D Screening Efficiency** | Per oxide / 26 surface-screened oxides | **Efficiency $\uparrow > 99\%$** (`19 min` GPU vs. `1–2 weeks` / `50k CPU-h` DFT); **CHF 26,000** HPC cost avoided |
| **Catalyst Raw-Metal Cost** | Per **100 MW** regional PEMWE | **Cost $\downarrow 99.9\%$** (**Savings $\uparrow$ CHF 7.5M** per 100 MW; **CHF 75M per GW**) |
| **Critical Mineral Security** | Per **100 MW** regional PEMWE | **50 kg Ir saved** (~0.7% of annual global Ir output), cutting foreign PGM exposure |
| **Direct Embodied Emissions** | Avoided Ir mining per **100 MW** | **Emissions $\downarrow$ 500,000 kg CO₂e** (`500 t CO₂e` cradle-to-gate mining savings) |
| **Enabled Decarbonization** | Green vs. grey H₂ per **100 MW** | **Emissions $\downarrow$ 71,700,000 kg CO₂/yr** (`71.7 kt CO₂/yr` from `7,960 t/yr` green H₂) |

By compressing candidate triage from months of HPC simulation into hours on accessible GPU hardware, Omterra and regional research partners can focus laboratory synthesis strictly on high-potential compositions, improving R&D return on investment while removing a primary CAPEX and mineral-supply barrier to Swiss hydro- and solar-powered hydrogen infrastructure.

## 4. Assumptions & Path to Realization

* **Deployment & Cost:** 100 MW (`100,000 kW`) regional PEMWE benchmark; commercial loading of `0.5 g Ir/kW` (`50 kg Ir / 100 MW`) at `CHF 150,000/kg`; earth-abundant replacement priced at `CHF 20/kg` at 2× loading (`1.0 g/kW` $\rightarrow$ `CHF 2,000` total active-metal cost).
* **Emissions:** Embodied mining footprint of `10,000 kg CO₂e/kg Ir` (~`10 kg CO₂e/kg` for Ti/Mn oxides); 100 MW PEMWE at `50%` capacity factor (`4,380 h/yr`) and `55 kWh/kg H₂` producing `~7,960 t H₂/yr`, displacing grey H₂ (`10 kg CO₂/kg H₂`) with renewable electrolysis (`1 kg CO₂/kg H₂` lifecycle $\rightarrow$ net `9 kg CO₂/kg H₂` indirect abatement).
* **R&D Compute:** Conventional spin-polarized DFT+U surface screening assumed at `50,000 CPU-h/crystal` (`~52` slab/adsorbate relaxations) at `CHF 0.02/CPU-h` (`CHF 1,000/crystal` vs. `< CHF 0.10` electricity on a 4 GB laptop GPU).
* **Validation Caveat:** Identified oxides (`Cmmm` $\text{TiMnO}_4$ and Tier-2 hits) are computational candidates requiring three follow-up steps detailed in [project_final_report.md](project_final_report.md): spin-polarized DFT+U verification, blind benchmarking on known non-Materials-Project acidic OER oxides, and experimental synthesis/durability testing.
