# 12-Slide Presentation Outline

1. **Title & Motivation — Hybrid LiFi/WiFi Reliability Challenge**
   - Indoor VLC physical capacity vs. FOV/tilt/ICI/blockage outages and vertical handover ping-pong.
2. **System Architecture & Channel Physics**
   - 3D Lambertian LOS VLC (tilt, concentrator, shot/thermal/ambient noise, ICI) + TGax 5 GHz Wi-Fi; RWP mobility (`qliwi/channel.py`, `qliwi/mobility.py`).
3. **Causal Blockage Prediction (LSTM vs. Baselines)**
   - Episode-level 12/4/4 split, 19 causal features; `fig_04_predictor_evaluation.png` + `partB_04_predictor_metrics.csv`.
4. **QUBO Formulation & Penalty Feasibility Guarantee**
   - Expected throughput, handover penalty $\lambda_h$, load balancing $\mu$, adaptive penalty bound $P_{\text{pen}}$, and `OR-Tools` $O(UA)$ unary reformulation.
5. **Zone Decomposition & CVXPY Convex Refinement**
   - Room-zone sub-QUBOs + border re-optimization; proportional-fair perspective optimization (`-rel_entr`) respecting airtime, AP power, and $R_{\min}$.
6. **Main Baseline Comparison (20 Paired Seeds)**
   - QLIWI vs. Strongest, Hysteresis HO (`0-6 dB`), Reliability Greedy, ILP, SA, PSO, GA, PPO, DQN, Ocean SA sampler; `fig_01_main_comparison.png` + `partB_01_main_comparison.csv`.
7. **Throughput–Outage–Handover Pareto Trade-offs**
   - 2D error-bar Pareto scatter & $\lambda_h$ sweep; `fig_02_tradeoff_pareto.png` + `fig_03_lambda_h_pareto.png`.
8. **Component Ablation & Statistical Significance**
   - Paired Wilcoxon tests & effect sizes across LSTM, $\lambda_h$, CVXPY refinement vs. equal/naive allocation, decomposition, and warm start; `fig_05_ablations.png` + `partB_05_ablation_table.csv`.
9. **Scalability ($U = 4$ to $40$, 20–200 Qubits)**
   - Log-scale runtime, throughput, outage, and optimality gap across ILP, SA, Decomposed SA, GA; `fig_06_scalability.png` + `partB_06_scalability.csv`.
10. **Environmental Sensitivity Sweeps & Qualitative Timeline**
    - Speed, crowd density, AP density, receiver noise (`fig_07_sensitivity_sweeps.png`) + single-seed trajectory & ping-pong suppression (`fig_09_qualitative_timeseries.png`).
11. **Qiskit Aer QAOA Study ($p=1\text{--}3$, Noise Heatmap) & Handover Latency**
    - Cold vs. warm-start QAOA $P(\text{opt})$, feasibility, approx. ratio, depth/2Q gates (`fig_08_qaoa_study.png`) + vertical/horizontal handover interruption (`fig_10_handover_latency.png`).
12. **Headline Conclusions, Honest Limitations & Future Work**
    - Synthesizes `headline_claims.md` and `limitations.md` (no quantum speedup claimed; classical ILP/SA fast, QAOA benchmarked on Aer).
