# Overnight Generation & Pre-Relaxation Deduplication Benchmark Report

**Execution Timestamp:** 2026-12-01T03:50:27Z  
**Total Candidates Evaluated:** 112

---

## 1. Classification Fidelity (Confusion Matrix)

| Metric | Count / Score | Scientific Interpretation |
| :--- | :---: | :--- |
| **True Positives (TP)** | **6** | Correctly flagged duplicates. *(Early rejection would save relaxation compute)* |
| **False Positives (FP)** | **4** | **FLAGGED WRONG (Genuinely UNIQUE novel crystal!).** *(Lost discovery under early rejection!)* |
| **True Negatives (TN)** | **102** | Correctly flagged unique novel structures. |
| **False Negatives (FN)** | **0** | Uncaught duplicates that collapsed during relaxation. |
| **Precision** | **60.0%** | When pre-filter flags a duplicate, probability it is truly a duplicate. |
| **Recall** | **100.0%** | Fraction of actual duplicates detected before relaxation. |
| **False Reject Rate (FDR)** | **40.0%** | Percentage of flagged candidates that were actually novel crystals. |

---

## 2. Compute Wall-Time Breakdown

* **Total Generation Wall Time:** 12736.3 s (~212.3 min)
* **Total MACE Relaxation Time:** 1648.3 s (~27.5 min)
* **Average Time per Structure:**
  * Generation: **113.72 s**
  * In-Flight Pre-Check: **4.735 ms** (0.0042% overhead)
  * Relaxation: **14.72 s**
* **Time Spent on Verified Duplicates:**
  * Generation: 621.3 s
  * Relaxation: 38.8 s

---

## 3. Early Rejection Economics: Trade-Off Analysis

* **Relaxation Compute Saved by Early Rejection:** **88.3 s** (~1.5 min)
* **Cost in Lost Unique Discoveries:** **4 unique crystal(s)**
* **Discovery Yield Comparison:**
  * **Strategy A (No Early Rejection - Current Benchmark):** Yielded **106 unique crystals** (26.53 novel crystals / GPU hour).
  * **Strategy B (With Early Rejection Active):** Projected yield of **102 unique crystals** (25.68 novel crystals / GPU hour).

---
*Telemetry files saved to:*
* Detailed metrics: `results/uniqueness_benchmark/detailed_metrics.csv`
* Summary report: `results/uniqueness_benchmark/summary_report.json`
