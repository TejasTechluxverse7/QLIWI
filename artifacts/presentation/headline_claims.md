# QLIWI Headline Claims (Verified 20-Seed Measurements)

1. **Outage Reduction vs. Strongest-SINR:** Across 20 paired seeds ($U=8$), QLIWI achieves user-level outage probability `0.0291 ± 0.0086` vs. `0.0597 ± 0.0209` for `Strongest` (a `-51.3%` change), supported by `partB_01_main_comparison.csv` and `fig_01_main_comparison.png`.

2. **Handover & Ping-Pong Suppression vs. Greedy:** QLIWI reduces handover rate to `0.0809 ± 0.0114` and ping-pong rate to `0.0066 ± 0.0025` compared with `Reliability Greedy` (`0.1030 ± 0.0147` handover, `0.0198 ± 0.0062` ping-pong), supported by `partB_01_main_comparison.csv` and `fig_02_tradeoff_pareto.png`.

3. **Throughput vs. Outage Trade-off Against Baselines:** QLIWI achieves `643.48 ± 42.01 Mbps` sum throughput vs. `626.85 ± 41.53 Mbps` for `Reliability Greedy` and `644.45 ± 42.21 Mbps` for `Strongest`; QLIWI is slightly below `Strongest` on raw throughput and higher than `Reliability Greedy` on outage (`0.0291` vs. `0.0225`) because `lam_h=0.3` penalizes handovers rather than chasing every transient AP switch, supported by `partB_01_main_comparison.csv`.

4. **Near-Exact QUBO Optimality & Zero Violations:** Zone-decomposed QLIWI attains `0.004% ± 0.013%` QUBO optimality gap relative to exact `OR-Tools ILP` (`-28.960`) with `0.0` constraint violations across all seeds, while randomly initialized `PSO` yields `0.006%` gap, supported by `partB_01_main_comparison.csv`.

5. **Causal LSTM vs. Baselines & Closed-Loop Behavior:** On `4` held-out test episodes (`12/4/4` train/val/test split), `LSTM` achieves ROC-AUC `0.9793` and Brier score `0.0523` vs. `Logistic Regression` (AUC `0.9783`, Brier `0.0538`) and `Persistence` (AUC `0.9376`, Brier `0.0621`); in closed-loop QLIWI (`partB_04_end_to_end_outage.csv`), hard `{0,1}` `Persistence` yields lower outage (`0.0197`) than soft-calibrated `LSTM` (`0.0291`), while `LSTM` yields fewer handovers (`0.0809` vs. `0.0891`) and ping-pong events (`0.0066` vs. `0.0097`), supported by `partB_04_predictor_metrics.csv`, `partB_04_end_to_end_outage.csv`, and `fig_04_predictor_evaluation.png`.

6. **LSTM Impact in Closed-Loop Ablation:** Removing the LSTM predictor (`w/o LSTM`) changes outage by `+104.3%` (`0.0594 ± 0.0177`, paired Wilcoxon `p=7.629e-06`, Cohen's `d_z=1.11`), supported by `partB_05_ablation_table.csv` and `fig_05_ablations.png`.

7. **Handover Penalty Ablation:** Removing `lam_h` (`w/o handover term`) increases handover rate by `+29.3%` (`p=1.526e-05`, `d_z=1.50`) and ping-pong rate by `+200.0%` (`p=1.526e-05`), supported by `partB_05_ablation_table.csv` and `fig_03_lambda_h_pareto.png`.

8. **Convex Refinement vs. Equal-Share & Naive Allocation:** Replacing CVXPY refinement with equal-airtime/equal-power (`w/o refinement (equal alloc)`) shifts throughput by `+0.00%` (`p=0.08255`), whereas `naive allocation` (wasting airtime on occluded links at nominal power) shifts throughput by `-2.62%` (`p=1.907e-06`), supported by `partB_05_ablation_table.csv`.

9. **Scalability & Runtime Crossover Observation:** At `U=40` (`200` qubits), `OR-Tools ILP` (`78.35 ms`), `Full SA` (`105.56 ms`), and `Decomposed SA` (`175.22 ms`) all maintain `0.0` constraint violations (`0.058%` gap); with fixed per-zone sweeps=160, Decomposed SA does not cross below Full SA runtime up to `U=40` because 4 zone + border sub-solves execute more total sweeps, though decomposition remains essential to keep QAOA subproblems within `<=10-15` qubits.

10. **QAOA Warm-Start & Noise Sensitivity:** On 9-qubit full-QUBO instances (`U=3, A=3`, `shots=1024`), warm-started `p=3` ideal QAOA achieves `P(opt)=0.266 ± 0.094` (approx. ratio `0.908`) vs. cold-start `p=1` (`P(opt)=0.017 ± 0.001`), dropping to `0.120` under `depolarizing=0.01, readout=0.02`, supported by `partB_08_qaoa_study.csv`, `partB_08_qaoa_heatmap.csv`, and `fig_08_qaoa_study.png`.
