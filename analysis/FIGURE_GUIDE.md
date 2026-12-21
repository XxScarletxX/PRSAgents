# Overleaf figure selection guide

The notebooks export all figures at 250 DPI. Only place the most important in the 6–8-page main report.

| Report section | Suggested figure from `analysis_outputs/figures/` | Why |
| --- | --- | --- |
| Stage 1 | `stage1/shared_vs_ancestry_transfer.png` | Direct transfer portability comparison (two heatmaps) |
| Stage 2 | `stage2/paired_moeprs_contrasts.png` | Paired gains vs three baselines |
| Stage 2 | `stage2/gate_weights_vs_pc1_pc2_replicate0.png` | Required gates vs PC1/PC2; label as one representative replicate |
| Stage 2 | `stage2/learning_curves_all_scenarios.png` | Required training-size sweep |
| Stage 3 | `stage3/stage3_validation_mse_gains_by_scenario.png` | Qwen vs fixed search vs frozen Stage 2 |
| Stage 3 | `stage3/stage3_budget_utilization_fallbacks.png` | Crucial agent budget limitation and fallbacks |

Optional / supplementary: Stage 1 individual scenario heatmaps; Stage 2 EM likelihood diagnostic and MoEPRS-vs-MultiPRS learning-curve deltas; Stage 3 search trajectories (the Qwen curve ends where its actual evaluated candidates end).

For Overleaf, place images under e.g. `figures/` and use:

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=\columnwidth]{figures/stage3_validation_mse_gains_by_scenario.png}
  \caption{Paired validation MSE improvement over the frozen Stage 2 incumbent; error bars show standard errors across ten independent replicates.}
  \label{fig:stage3-improvement}
\end{figure}
```

Full multi-panel figures can be wide for a two-column report. Use `figure*` and `width=\textwidth` where necessary; otherwise crop or make a reduced subset.


## Additional optional / creative figures

| Figure | Owner | Include when… |
| --- | --- | --- |
| `stage1/directional_portability_asymmetry_shared_vs_ancestry.png` | E | You want to discuss directionality of cross-population transfer (note different evaluated cohorts). |
| `stage2/gate_entropy_pc1_pc2_representative_replicate.png` | E | The existing gate-weight plots are difficult to interpret; show how evenly the five experts are mixed. |
| `stage2/gate_entropy_mean_by_scenario.png` | E | Differences in gate concentration across scenarios are meaningful relative to replicate SE. |
| `stage3/stage3_agent_decision_funnel.png` | J | **Recommended**: illustrates where the agent stopped or returned to Stage 2. |
| `stage3/stage3_per_replicate_validation_mse_improvements.png` | J | Paired improvements appear driven by just a few replicates. |
| `stage3/stage3_runtime_vs_search_and_gain.png` | J | Discuss compute/agent overhead and early stopping. |

All plots are based on source-transfer or **validation** data, not hidden test labels. Do not report the Stage 2 gate entropy as a measured admixture proportion or the Stage 3 candidate budget as fully consumed by Qwen.
