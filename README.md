# QLIWI: Hybrid Classical–Quantum Intelligent Optimization for Reliable LiFi/WiFi Networks

A modular, reproducible Python research framework for mobility-aware, blockage-predictive user–AP association and convex resource refinement in indoor hybrid Li-Fi (VLC) + Wi-Fi networks.

QLIWI upgrades the single-file starter script [`qliwi.py`](qliwi.py) (preserved untouched for reference) into a validated benchmark suite spanning physical 3D optical/RF channel modeling, Random Waypoint mobility, causal PyTorch LSTM blockage forecasting, constrained QUBO optimization (`OR-Tools` ILP, Simulated Annealing, Genetic Algorithm, Discrete PSO, `dimod`/`dwave-samplers` Ocean SA, PPO/DQN RL, RSS/SINR Hysteresis + TTT, and `Qiskit Aer` noisy QAOA), room-zone decomposition, and `CVXPY` proportional-fair airtime/power refinement.

---

## Table of Contents

- [Repository Layout](#repository-layout)
- [System Architecture & Pipeline](#system-architecture--pipeline)
- [Mathematical Formulation](#mathematical-formulation)
- [Metric Definitions](#metric-definitions)
- [Verified 20-Seed Benchmark Results](#verified-20-seed-benchmark-results)
- [Honest Limitations & Scientific Scope](#honest-limitations--scientific-scope)
- [Installation, CLI Usage & Tests](#installation-cli-usage--tests)
- [License](#license)

---

## Repository Layout

```text
.
├── qliwi/
│   ├── config.py           # Documented physical, mobility, predictor, QUBO, QAOA & refine dataclasses
│   ├── channel.py          # 3D Lambertian VLC (shot/thermal/ambient noise, ICI, DCO-OFDM) + TGax Wi-Fi
│   ├── mobility.py         # Random Waypoint (RWP) mobility + AR(1) device tilt & heading dynamics
│   ├── dataset.py          # Reproducible multi-episode time-series generator & 19-feature causal extractor
│   ├── predictor.py        # PyTorch LSTM, Logistic Regression, Persistence, calibration & episode splits
│   ├── qubo.py             # Symmetric build_qubo(), penalty feasibility bounds, Ising map & room-zone partition
│   ├── solvers.py          # ILP, SA, Decomposed SA, GA, PSO, Hysteresis+TTT, PPO/DQN, Ocean SA & Aer QAOA
│   ├── refine.py           # CVXPY proportional-fair airtime/power refinement + equal/naive fallbacks
│   ├── metrics.py          # Throughput, Jain fairness, outage, HO, ping-pong, interruption latency & Wilcoxon CI
│   ├── experiments.py      # Multi-seed simulation loop, parameter sweeps, ablations & CLI experiment runner
│   ├── presentation.py     # Presentation-grade 20-seed benchmark suite, 12 figures & Part C reports
│   └── main.py             # CLI entry point (--mode quick | full | presentation | dataset | train-lstm)
├── tests/                  # 18 pytest unit & integration tests covering physics, predictors, QUBO/QAOA, CVXPY
├── paper/                  # IEEEtran LaTeX manuscript (qliwi_ieee.tex), BibTeX, PDF builder & 7-page IEEE PDF
├── artifacts/presentation/ # Complete 20-seed CSVs, 300-DPI PNG/PDF plots, checkpoints, dataset & Part C docs
├── qliwi.py                # Original 131-line starter baseline script (preserved unchanged)
├── requirements.txt        # Python package dependencies
├── .gitignore              # Excludes .venv, caches, stale pre-presentation artifacts & seed pickle cache
└── LICENSE                 # GNU General Public License v3.0
```

---

## System Architecture & Pipeline

Each discrete simulation slot $t$ ($0.5\text{ s}$) executes a four-stage closed-loop pipeline in an indoor $8\text{ m} \times 8\text{ m}$ room with a $2\times 2$ ceiling Li-Fi LED array (at `(2,2), (2,6), (6,2), (6,6)` m, height separation `2.5 m`) and one centered IEEE 802.11ax 5 GHz Wi-Fi AP (at `(4,4)` m):

1. **Physical Channel & Mobility ([`channel.py`](qliwi/channel.py), [`mobility.py`](qliwi/mobility.py)):**
   Users move under a 2D Random Waypoint (RWP) model with pause states and AR(1)-correlated polar tilt angles ($\rho = 0.85$, mean $20^\circ$, std $10^\circ$, capped at $60^\circ$). Optical LOS gain incorporates transmitter Lambertian emission ($m = 1$ at $\Phi_{1/2}=60^\circ$), receiver half-angle FOV ($\Psi_c = 60^\circ$), optical bandpass filter ($T_s=1.0$) and non-imaging concentrator ($n_c=1.5$), shot + FET thermal + ambient photocurrent noise ($I_{\text{bg}} = 740\text{ }\mu\text{A}$), full co-channel inter-cell interference (ICI), and DCO-OFDM capacity. Physical occlusions follow a distance- and tilt-dependent Markov Gilbert–Elliott process.
2. **Causal Blockage Prediction ([`dataset.py`](qliwi/dataset.py), [`predictor.py`](qliwi/predictor.py)):**
   Without peering into future states, a 2-layer PyTorch LSTM (`hidden_size=32`, `LayerNorm`, `dropout=0.15`) consumes the past $k$ slots of 19 causal link/mobility features per $(u, a)$ pair and predicts next-slot occlusion probability $\hat{P}_{t,u,a}^{\text{block}}$, benchmarked against Logistic Regression and Persistence on strict episode-level splits (`12` train / `4` val / `4` test episodes across seeds `2000..2019`).
3. **Reliability-Aware QUBO Association & Zone Decomposition ([`qubo.py`](qliwi/qubo.py), [`solvers.py`](qliwi/solvers.py)):**
   Expected throughput $W_{u,a} = R_{u,a}(1 - \hat{P}_{u,a}^{\text{block}})$ is normalized and combined with handover penalty $\lambda_h$ (`0.3`), AP load-balancing ($\mu_{\text{LiFi}}=0.08$, $\mu_{\text{WiFi}}=0.02$), and one-hot assignment constraints ($P_{\text{pen}}=3.0$, with optional adaptive feasibility bound `minimum_feasible_penalty`). Room-zone decomposition groups users by spatial quadrant (4 Li-Fi zones sharing Wi-Fi), solves each zone sub-QUBO independently, and re-optimizes border users near zone boundaries (`|x - L/2| < border_width` or `|y - L/2| < border_width`).
4. **Convex Post-Association Refinement ([`refine.py`](qliwi/refine.py)):**
   Given the integer association $\mathbf{a}$ and active unblocked links, `CVXPY` jointly optimizes user airtime shares $\tau_u$ and time-averaged AP transmit power allocations $e_u = \tau_u p_u$ per AP via perspective log-throughput maximization ($\sum_u \log(R_u + \epsilon)$), enforcing AP power budgets (`12 W` max / `1 W` minimum LED illumination for Li-Fi; `0.1 W` Wi-Fi), simplex airtime limits ($\sum_{u \in \mathcal{U}_a} \tau_u \le 1$), and minimum-rate QoS ($R_{\min} = 2.0\text{ Mbps}$, falling back gracefully when infeasible).

---

## Mathematical Formulation

- **VLC Lambertian DC Gain & DCO-OFDM Rate ([`channel.py`](qliwi/channel.py)):**
  $$H_{\text{LOS}}(0) = \frac{(m+1) A_{\text{pd}}}{2\pi d^2} \cos^m(\phi) \, T_s \, g(\psi) \cos(\psi) \cdot \mathbb{I}(0 < \psi \le \Psi_c), \quad g(\psi) = \frac{n_c^2}{\sin^2(\Psi_c)}$$
  $$R_{u,k}^{\text{LiFi}} = \frac{B_{\text{VLC}}}{2} \log_2\!\left(1 + \frac{e}{2\pi} \cdot \frac{(\kappa R_{\text{pd}} P_k H_{u,k})^2}{\text{ICI}_{u,k} + \sigma_{\text{shot}}^2 + \sigma_{\text{thermal}}^2}\right)$$
- **Symmetrized QUBO Energy Objective ([`qubo.py`](qliwi/qubo.py)):**
  $$E(\mathbf{x}) = \mathbf{x}^\top Q \mathbf{x} = -\sum_{u,a} \tilde{W}_{u,a} x_{u,a} + \lambda_h \sum_{u, a \neq a^{\text{prev}}_u} x_{u,a} + \sum_{a} \mu_a \left(\sum_{u} x_{u,a}\right)^2 + P_{\text{pen}} \sum_{u} \left(\sum_{a} x_{u,a} - 1\right)^2 - U P_{\text{pen}}$$
- **Solvers Compared ([`solvers.py`](qliwi/solvers.py)):**
  `Strongest-SINR`, `Hysteresis HO` (RSS/SINR hysteresis margin `0–6 dB` + `TTT=2`), `Reliability Greedy`, `OR-Tools ILP` (exact $O(UA)$ CP-SAT unary reformulation), `Full SA` (hybrid one-hot + single-bitflip Simulated Annealing), `QLIWI (Decomp SA)` (zone-decomposed SA), `PSO (Random Init)` (discrete softmax/categorical PSO), `GA` (feasibility-preserving one-hot Genetic Algorithm), `PPO` & `DQN` (`120` training episodes each), `Ocean SA sampler (classical)` (`dimod`/`dwave-samplers`), `Brute Force` (small instances), and `Qiskit Aer` QAOA (`p=1..3`, COBYLA, warm/cold start, depolarizing + readout noise).

---

## Metric Definitions

To avoid conflating physical link occlusion with end-user service failure ([`config.py`](qliwi/config.py), [`metrics.py`](qliwi/metrics.py)):
- **Link-level blockage rate:** Fraction of all $(t, u, a)$ user–AP–slot links experiencing physical line-of-sight occlusion ($B_{t,u,a} = 1$).
- **User-level outage probability:** Fraction of $(t, u)$ user-slot intervals in which a user's *realized* throughput on its assigned serving AP falls strictly below the QoS threshold ($R_{\min} = 2.0\text{ Mbps}$).
- **Handover & Ping-Pong Rates:** Fraction of transitions changing serving AP per user-slot; ping-pong counts reversals $A \to B \to A$ within $\le 2$ slots normalized per eligible user-slot pair.
- **Handover Service Interruption:** Weighted sum $50\text{ ms} \times N_{\text{vertical}} + 15\text{ ms} \times N_{\text{horizontal}}$ per episode (`Li-Fi <-> Wi-Fi` vs. `Li-Fi <-> Li-Fi`).

---

## Verified 20-Seed Benchmark Results

All presentation deliverables live in [`artifacts/presentation/`](artifacts/presentation) and are logged across **20 paired seeds (`100..119`)** with **Student-$t$ 95% confidence intervals** in [`config_dump.json`](artifacts/presentation/config_dump.json) (see also [`headline_claims.md`](artifacts/presentation/headline_claims.md), [`limitations.md`](artifacts/presentation/limitations.md), and [`slides_outline.md`](artifacts/presentation/slides_outline.md)).

### 1. Main 11-Method Comparison (`U=8, T=20`, [CSV](artifacts/presentation/partB_01_main_comparison.csv))

| Method | Sum Throughput (Mbps) | User Outage Prob | Handover Rate | Ping-Pong Rate | Jain Fairness | Runtime/Slot (ms) | QUBO Opt Gap vs ILP | Violations |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **QLIWI (Decomp SA)** | `643.48 ± 42.01` | `0.0291 ± 0.0086` | `0.0809 ± 0.0114` | `0.0066 ± 0.0025` | `0.767 ± 0.050` | `52.27 ± 7.16` | `+0.004%` | `0.0` |
| **OR-Tools ILP** | `643.27 ± 42.25` | `0.0291 ± 0.0086` | `0.0803 ± 0.0113` | `0.0063 ± 0.0023` | `0.766 ± 0.050` | `15.47 ± 1.42` | `0.000%` | `0.0` |
| **Full SA** | `643.27 ± 42.25` | `0.0291 ± 0.0086` | `0.0803 ± 0.0113` | `0.0063 ± 0.0023` | `0.766 ± 0.050` | `23.79 ± 3.21` | `0.000%` | `0.0` |
| **PSO (Random Init)** | `643.81 ± 42.52` | `0.0294 ± 0.0087` | `0.0809 ± 0.0114` | `0.0063 ± 0.0023` | `0.768 ± 0.050` | `17.26 ± 2.00` | `+0.006%` | `0.0` |
| **GA** | `643.50 ± 42.29` | `0.0291 ± 0.0086` | `0.0809 ± 0.0112` | `0.0069 ± 0.0028` | `0.766 ± 0.050` | `98.49 ± 13.65` | `-0.002%` | `0.0` |
| **Strongest** | `644.45 ± 42.21` | `0.0597 ± 0.0209` | `0.1089 ± 0.0141` | `0.0163 ± 0.0053` | `0.782 ± 0.047` | `0.039 ± 0.004` | `+0.323%` | `0.0` |
| **Reliability Greedy** | `626.85 ± 41.53` | `0.0225 ± 0.0069` | `0.1030 ± 0.0147` | `0.0198 ± 0.0062` | `0.773 ± 0.049` | `0.048 ± 0.006` | `-0.118%` | `0.0` |
| **Hysteresis HO (`3 dB`)** | `261.45 ± 35.20` | `0.0203 ± 0.0076` | `0.0109 ± 0.0048` | `0.0000 ± 0.0000` | `0.854 ± 0.061` | `0.053 ± 0.006` | `+1.584%` | `0.0` |
| **PPO (`120` eps)** | `200.00 ± 0.00` | `0.0159 ± 0.0068` | `0.0000 ± 0.0000` | `0.0000 ± 0.0000` | `0.996 ± 0.002` | `2.26 ± 0.29` | `+1.833%` | `0.0` |
| **DQN (`120` eps)** | `535.06 ± 41.69` | `0.0269 ± 0.0075` | `0.0632 ± 0.0092` | `0.0063 ± 0.0035` | `0.724 ± 0.047` | `2.00 ± 0.29` | `+0.341%` | `0.0` |
| **Ocean SA sampler (classical)** | `629.11 ± 42.70` | `0.0394 ± 0.0099` | `0.1059 ± 0.0102` | `0.0122 ± 0.0033` | `0.769 ± 0.045` | `102.59 ± 8.24` | `+0.489%` | `0.0` |

![Main Comparison](artifacts/presentation/fig_01_main_comparison.png)

### 2. Pareto Trade-offs & $\lambda_h$ Sweep ([Pareto CSV](artifacts/presentation/partB_02_tradeoff_points.csv), [Sweep CSV](artifacts/presentation/partB_03_lambda_h_sweep.csv))

![Throughput and Outage vs Handover Pareto](artifacts/presentation/fig_02_tradeoff_pareto.png)

### 3. Predictor Evaluation & Closed-Loop Impact ([Metrics CSV](artifacts/presentation/partB_04_predictor_metrics.csv), [Closed-Loop CSV](artifacts/presentation/partB_04_end_to_end_outage.csv))

On `4` held-out test episodes (`2240` samples from the `12/4/4` episode split):
- **Classification & Calibration:** `LSTM` attains ROC-AUC `0.9793` and Brier `0.0523` (Accuracy `0.9371`, F1 `0.9343`) vs. `Logistic Regression` (AUC `0.9783`, Brier `0.0538`) and `Persistence` (AUC `0.9376`, Brier `0.0621`).
- **Closed-Loop QLIWI Outage (20 seeds):** `Oracle` `0.0044 ± 0.0040`, `Persistence` `0.0197 ± 0.0057`, `Logistic Regression` `0.0256 ± 0.0074`, `LSTM` `0.0291 ± 0.0086`, and `No Predictor` `0.0594 ± 0.0177`. Hard `{0,1}` persistence slightly lowers closed-loop outage under sticky blockage chains, whereas soft-calibrated LSTM produces lower handover (`0.0809` vs. `0.0891`) and ping-pong (`0.0066` vs. `0.0097`) rates.

![Predictor ROC, Calibration, and Closed-Loop Outage](artifacts/presentation/fig_04_predictor_evaluation.png)

### 4. Component Ablations ([Ablation CSV](artifacts/presentation/partB_05_ablation_table.csv))

- **Removing LSTM (`w/o LSTM`):** Outage increases `+104.3%` (`0.0594 ± 0.0177`, paired Wilcoxon $p=7.629\times 10^{-6}$, Cohen's $d_z=1.11$).
- **Removing handover penalty (`w/o handover term`):** Handover rate rises `+29.3%` ($p=1.526\times 10^{-5}$, $d_z=1.50$) and ping-pong triples (`+200.0%`, $p=1.526\times 10^{-5}$).
- **Refinement Ablation:** `w/o refinement (equal alloc)` (equal airtime/power across active unblocked users) matches CVXPY within `+0.00%` ($p=0.08255$), confirming equal TDMA is near Kelly-optimal when $R_{\min}=2\text{ Mbps}$ is slack, while `naive allocation` drops throughput by `-2.62%` ($p=1.907\times 10^{-6}$).

### 5. Scalability (`U = 4..40`, `20–200` Qubits, [CSV](artifacts/presentation/partB_06_scalability.csv)) & Qualitative Timeline ([CSV](artifacts/presentation/partB_09_timeseries.csv))

At $U=40$ (`200` qubits), `OR-Tools ILP` (`78.35 ms`), `Full SA` (`105.56 ms`), and `QLIWI (Decomp SA)` (`175.22 ms`, gap `+0.058%`) all keep `0.0` violations while `GA` degrades (`+0.612%` gap, `0.1026` outage).

![Qualitative Room Trajectory, AP Association Timeline & Causal LSTM Prediction](artifacts/presentation/fig_09_qualitative_timeseries.png)

### 6. QAOA Warm-Start & Noise Study (`U=3`, `9` & `15` Qubits, `1024` Shots, [Study CSV](artifacts/presentation/partB_08_qaoa_study.csv), [Noise Grid CSV](artifacts/presentation/partB_08_qaoa_heatmap.csv))

On 9-qubit full-QUBO instances (`U=3, A=3`), warm-started `p=3` ideal Aer QAOA improves `P(opt)` from `0.017 ± 0.001` (`p=1` cold, approx. ratio `0.757`) to `0.266 ± 0.094` (`p=3` warm, approx. ratio `0.908`), dropping to `0.120 ± 0.034` under depolarizing noise `0.01` + readout error `0.02` (`p=2` warm). On 15-qubit `U3_A5` (`p=3`, depth `50`, `135` two-qubit gates), warm-start reaches `P(opt) = 0.205 ± 0.049` (approx. ratio `0.887`) vs. `0.022 ± 0.024` cold.

![QAOA Study and Depolarizing/Readout Noise Heatmaps](artifacts/presentation/fig_08_qaoa_study.png)

---

## Honest Limitations & Scientific Scope

Detailed verbatim claims and caveats are documented in [`limitations.md`](artifacts/presentation/limitations.md) and [`headline_claims.md`](artifacts/presentation/headline_claims.md):
1. **Synthetic Data Only:** All mobility traces, indoor optical/RF channels, and Markov occlusions are simulated rather than captured on physical hardware testbeds.
2. **Simulator-Only QAOA (No Real QPU Runs):** QAOA results ($p=1\text{--}3$, $\le 15$ qubits) come from `Qiskit Aer` statevector/density-matrix simulation (`shots=1024`); `Ocean SA sampler (classical)` runs classically via `dwave-samplers`.
3. **No Quantum Advantage Claimed:** Classical exact `OR-Tools ILP` (`15.47 ms` at $U=8$, `78.35 ms` at $U=40$) and `Full SA` solve all tested scales faster and to equal or better objective than simulated QAOA.
4. **No Decomposed-SA Runtime Crossover Up to `U=40`:** Solving 4 zone subproblems + border refinement with fixed sweeps executes more total SA sweeps than solving the full vector (`175.22 ms` vs. `105.56 ms` at $U=40$), though decomposition bounds subproblem qubit counts for near-term variational hardware.
5. **Where Baselines Beat QLIWI:** `Strongest` achieves slightly higher raw sum throughput (`644.45` vs. `643.48 Mbps`, at `2.05x` the outage), `Reliability Greedy` achieves lower user outage (`0.0225` vs. `0.0291`, with lower throughput `626.85 Mbps` and higher ping-pong `0.0198`), `Persistence` yields lower closed-loop outage (`0.0197` vs. `0.0291`), and `PPO` (`120` episodes) collapses to a zero-handover all-Wi-Fi policy (`200.00 Mbps`).

---

## Installation, CLI Usage & Tests

```powershell
# 1. Create and activate virtual environment (Python 3.10+)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Run the full verification suite (18 tests: physics, LSTM/LogReg/Persistence, QUBO/SA/PSO/Hysteresis/QAOA, CVXPY)
.\.venv\Scripts\python.exe -m pytest tests/ -v
# Expected: 18 passed

# 3. CLI workflows
.\.venv\Scripts\python.exe -m qliwi.main --mode dataset --output-dir artifacts
.\.venv\Scripts\python.exe -m qliwi.main --mode train-lstm --output-dir artifacts
.\.venv\Scripts\python.exe -m qliwi.main --mode quick --output-dir artifacts
.\.venv\Scripts\python.exe -m qliwi.main --mode presentation --seeds 20 --steps 20 --epochs 16 --rl-episodes 120 --output-dir artifacts/presentation

# 4. Rebuild 7-page two-column IEEE PDF from verified results
.\.venv\Scripts\python.exe paper\build_ieee_pdf.py
```

See [`paper/qliwi_ieee.pdf`](paper/qliwi_ieee.pdf) and the IEEEtran source [`paper/qliwi_ieee.tex`](paper/qliwi_ieee.tex) ([`references.bib`](paper/references.bib)) for the full IEEE-style research paper.

---

## License

Distributed under the **GNU General Public License v3.0**. See [`LICENSE`](LICENSE) for full terms.
