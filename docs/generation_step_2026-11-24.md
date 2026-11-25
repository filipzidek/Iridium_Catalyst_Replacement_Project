# Summary of Generation Step (2026-11-24)

## 1. Wall Time and Throughput
* Ten crystal samples required 53 minutes of total wall time.
* Average generation time is 5.3 minutes for each valid crystal.
* In 8 hours, the generator produces approximately 84 to 90 valid crystals.
* Crystals write to disk immediately after validation.
* An early stop does not lose already generated crystals.

## 2. Materials Project Cache Update
* Sample `matgen-00009` failed earlier because Chromium (`Cr`) was missing from the cache.
* We downloaded four missing quaternary chemical systems:
  * `Cr-Mn-O-Ti`
  * `Ni-O-Sb-Sn`
  * `Co-O-Ta-Ti`
  * `Mn-O-Sn-Ta`
* All 7 target chemical spaces now have complete offline reference data in `data/mp_cache/`.
* Sample `matgen-00009` now passes the bulk stability filter ($E_{\text{hull}} = 0.0709\text{ eV/atom}$).

## 3. Duplication and Mode Collapse
* Sample `matgen-00002` and sample `matgen-00003` are identical crystals.
* Both samples are cubic perovskite $\text{Ti}_3\text{MnO}_4$.
* A high guidance factor (`diffusion_guidance_factor = 2.0`) caused mode collapse.
* High guidance forces the diffusion trajectory into the most common database prototype.
* Simple ternary spaces have few ground states.
* Complex quaternary spaces have many states and do not easily duplicate.

## 4. Guidance Factor Optimization
* The MatterGen default guidance factor is `0.0`.
* A guidance factor of `1.2` to `1.3` prevents mode collapse.
* Lower guidance increases crystal diversity and finds more polymorphs.

## 5. Compute Time Optimization and Trade-Off
* Crystal diffusion takes approximately 150 seconds for each structure.
* In-flight uniqueness checks take 5 milliseconds using formula indexing.
* MACE-MP relaxation takes 15 seconds for each structure.
* Rejection after generation only saves the 15-second relaxation step.
* Rejection cannot save the 150-second diffusion step.
* Early rejection before relaxation risks false positives (discarding true novel crystals).
* Shadow audit mode is now active: it flags predicted duplicates, but continues relaxation.
* The script `scripts/run_overnight_benchmark.py` will record:
  * True Positives (correct duplicate flags)
  * False Positives (wrong duplicate flags / lost discoveries)
  * Time spent on duplicates
  * Net compute savings

## 6. Overnight Execution Command
* Execute the 8-hour overnight run with:
  ```powershell
  .\.venv-generative\Scripts\python scripts/run_overnight_benchmark.py --total-samples 84
  ```
