# Overnight Generation & Pre-Relaxation Deduplication Benchmark Report

**Execution Timestamp:** 2026-11-24T17:39:25Z  
**Total Candidates Evaluated:** 2

---

## 1. Classification Fidelity (Confusion Matrix)

| Metric | Count / Score | Scientific Interpretation |
| :--- | :---: | :--- |
| **True Positives (TP)** | **0** | Correctly flagged duplicates. *(Early rejection would save relaxation compute)* |
| **False Positives (FP)** | **0** | **FLAGGED WRONG (Genuinely UNIQUE novel crystal!).** *(Lost discovery under early rejection!)* |
| **True Negatives (TN)** | **0** | Correctly flagged unique novel structures. |
| **False Negatives (FN)** | **2** | Uncaught duplicates that collapsed during relaxation. |
| **Precision** | **0.0%** | When pre-filter flags a duplicate, probability it is truly a duplicate. |
| **Recall** | **0.0%** | Fraction of actual duplicates detected before relaxation. |
| **False Reject Rate (FDR)** | **0.0%** | Percentage of flagged candidates that were actually novel crystals. |

---

## 2. Compute Wall-Time Breakdown

* **Total Generation Wall Time:** 0.0 s (~0.0 min)
* **Total MACE Relaxation Time:** 16.9 s (~0.3 min)
* **Average Time per Structure:**
  * Generation: **0.0 s**
  * In-Flight Pre-Check: **0.0 ms** (0.0000% overhead)
  * Relaxation: **8.45 s**
* **Time Spent on Verified Duplicates:**
  * Generation: 0.0 s
  * Relaxation: 16.9 s

---

## 3. Early Rejection Economics: Trade-Off Analysis

* **Relaxation Compute Saved by Early Rejection:** **0.0 s** (~0.0 min)
* **Cost in Lost Unique Discoveries:** **0 unique crystal(s)**
* **Discovery Yield Comparison:**
  * **Strategy A (No Early Rejection - Current Benchmark):** Yielded **0 unique crystals** (0.0 novel crystals / GPU hour).
  * **Strategy B (With Early Rejection Active):** Projected yield of **0 unique crystals** (0.0 novel crystals / GPU hour).

---
*Telemetry files saved to:*
* Detailed metrics: `results/uniqueness_benchmark/detailed_metrics.csv`
* Summary report: `results/uniqueness_benchmark/summary_report.json`
