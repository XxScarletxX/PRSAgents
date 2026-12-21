# Key results and interpretation notes

These numbers were computed from the user-provided completed `outputs.zip`. They are validation/CV results, **not held-out test** performance.

## Stage 3 audit
- Completed runs: 40 Qwen and 40 fixed-search runs (10 replicates × 4 scenarios).
- Qwen used 1 candidate in 6 runs, 2 in 32 runs, and 3 in 2 runs. Fixed search used 12 candidates in every run.
- Qwen fell back to Stage 2 due to failure to finalize in 14 runs. This is separate from an evidence-based decision to retain Stage 2.
- Qwen retained a changed configuration in 2 of 40 runs; fixed search retained a changed configuration in 6 of 40.
- Candidate budgets were equal **allowances**, not equal actual search effort. A graph that implies Qwen evaluated 12 candidates would be misleading.

## Validation MSE improvements (Stage 2 minus final selected method; mean ± paired SE)

### shared_effects
- qwen: 0.000000 ± 0.000000
- fixed: 0.000019 ± 0.000019
### ancestry_dependent
- qwen: 0.000039 ± 0.000039
- fixed: 0.000292 ± 0.000292
### locus_varying
- qwen: 0.000005 ± 0.000005
- fixed: 0.000491 ± 0.000356
### nonlinear_link
- qwen: 0.000000 ± 0.000000
- fixed: 0.000241 ± 0.000238

## Important reporting constraints
- The actual final selected model (after validation fallback) is used to compute each controller’s validation performance. Do not report the rejected proposed candidate as the selected model.
- Stage 1 transfer accuracy uses separate labeled transfer cohorts; it is not the held-out target-test accuracy.
- Stage 2/3 plots use paired replicate differences and standard errors; avoid drawing conclusions from one replicate.
- True admixture-tercile R², calibration slope on held-out test, and oracle comparisons require information unavailable in this outputs archive.
- If you improve the Qwen controller and rerun, keep the old outputs archived and freeze the final evaluation protocol before interpreting new results.

## Additional optional analyses (updated notebooks)

These values are derived from the same completed saved outputs and refer to **validation/source-transfer**, not hidden test labels.

### Stage 1 — directional portability asymmetry
- This paired, directional contrast shows how $R^2(A\to B)$ differs from $R^2(B\to A)$; each value is averaged over 10 independent replicates with SE in `directional_transfer_asymmetry_summary.csv`.
- It is a **descriptive contrast across different evaluation cohorts**, not a causal estimate of ancestry matching or source-size effects. The updated notebook plots `shared_effects` versus `ancestry_dependent` side-by-side.

### Stage 2 — expert mixing entropy
- Mean normalized five-expert gate entropy (mean ± SE across ten replicates):
  - Shared effects: **0.867 ± 0.012**
  - Ancestry dependent: **0.866 ± 0.010**
  - Locus varying: **0.860 ± 0.007**
  - Nonlinear link: **0.913 ± 0.012**
- Values closer to 1 imply **more even mixing**, not higher accuracy. The PC1–PC2 maps show a *representative single replicate* for each scenario; PCA axes should not be pooled across independent replicates.

### Stage 3 — decisions after CV and validation
| Controller | Runs | Tried a nonbaseline configuration | Proposed a nonbaseline configuration | Retained a nonbaseline configuration | Validation rejected proposal | Controller fallback |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen | 40 | 34 | 4 | 2 | 2 | 14 |
| Fixed search | 40 | 40 | 20 | 6 | 14 | 0 |

- Qwen mean wall time: **0.579 minutes/run**; fixed search: **0.361 minutes/run**, even though Qwen evaluated **1.9** candidates/run on average and fixed search evaluated **12**. These are observed runtimes under different realized search effort, not a controlled speed comparison with equal candidate counts.
- The replicate dot plot uses **the final retained model** after validation confirmation. Zero MSE improvement usually means Stage 2 was retained.
- Qwen fallback due to not finalizing is distinct from a candidate that was proposed and **rejected by validation**.
