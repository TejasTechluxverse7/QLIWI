"""Presentation-ready 20-seed experiments, statistical analysis, 300-DPI plots, and summaries."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import gc
import json
import os
from pathlib import Path
import pickle
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve
import torch

from .channel import evaluate_channel_snapshot
from .config import (
    ChannelConfig,
    ExperimentConfig,
    MobilityConfig,
    PredictorConfig,
    QuboConfig,
    RefineConfig,
)
from .dataset import generate_dataset, get_all_ap_positions
from .experiments import (
    _worker_init,
    configure_ieee_plot_style,
    generate_scenario_rollout,
    simulate_episode,
)
from .metrics import (
    EpisodeMetrics,
    aggregate_records,
    paired_wilcoxon_with_effect,
    summarize_with_ci,
)
from .predictor import (
    BlockagePredictor,
    LogisticBlockagePredictor,
    PersistencePredictor,
    compute_calibration_bins,
    compute_classification_metrics,
    split_episodes_train_val_test,
    train_blockage_predictor,
)
from .qubo import assign_to_binary, build_qubo
from .solvers import (
    DQNAssociator,
    PPOAssociator,
    evaluate_qaoa_noise_grid,
    solve_brute,
    solve_qaoa,
    solve_strongest_signal,
)

DISPLAY_NAME_MAP = {
    "strongest": "Strongest",
    "hysteresis_ho": "Hysteresis HO",
    "reliability_greedy": "Reliability Greedy",
    "ilp": "OR-Tools ILP",
    "sa": "Full SA",
    "decomposed_sa": "QLIWI (Decomp SA)",
    "pso": "PSO (Random Init)",
    "ga": "GA",
    "ppo": "PPO",
    "dqn": "DQN",
    "Ocean SA sampler (classical)": "Ocean SA sampler (classical)",
}


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> List[str]:
    paths = []
    for ext in ("png", "pdf"):
        p = out_dir / f"{stem}.{ext}"
        fig.savefig(p, bbox_inches="tight", dpi=300)
        paths.append(str(p))
    plt.close(fig)
    return paths


def _pareto_front(points: np.ndarray, minimize_x: bool = True, minimize_y: bool = False) -> np.ndarray:
    """Return boolean mask of non-dominated Pareto-optimal points in 2D."""
    n = len(points)
    is_pareto = np.ones(n, dtype=bool)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            better_or_eq_x = points[j, 0] <= points[i, 0] if minimize_x else points[j, 0] >= points[i, 0]
            better_or_eq_y = points[j, 1] <= points[i, 1] if minimize_y else points[j, 1] >= points[i, 1]
            strict_x = points[j, 0] < points[i, 0] if minimize_x else points[j, 0] > points[i, 0]
            strict_y = points[j, 1] < points[i, 1] if minimize_y else points[j, 1] > points[i, 1]
            if better_or_eq_x and better_or_eq_y and (strict_x or strict_y):
                is_pareto[i] = False
                break
    return is_pareto


def _run_presentation_seed(task: Tuple[Any, ...]) -> Dict[str, Any]:
    """Worker computing all per-seed evaluations for Parts B.1-B.8 & B.10."""
    (
        s,
        cfg,
        lstm_ckpt,
        logreg_data_path,
        ppo_path,
        dqn_path,
        user_scale_vals,
        dep_grid,
        ro_grid,
        qaoa_shots,
        include_15q,
        include_noisy_cobyla,
        cache_path,
    ) = task
    torch.set_num_threads(1)
    if cache_path is not None and Path(cache_path).exists():
        with open(cache_path, "rb") as f:
            return pickle.load(f)
    t_seed_start = time.perf_counter()

    lstm_pred = BlockagePredictor.load(lstm_ckpt)
    logreg_pred = joblib.load(logreg_data_path)
    pers_pred = PersistencePredictor(window_k=cfg.predictor.window_k)

    ppo = PPOAssociator(num_aps=cfg.channel.num_aps, lam_h=cfg.qubo.lam_h)
    ppo.net.load_state_dict(torch.load(ppo_path, map_location="cpu", weights_only=True))
    ppo.net.eval()

    dqn = DQNAssociator(num_aps=cfg.channel.num_aps, lam_h=cfg.qubo.lam_h)
    dqn.qnet.load_state_dict(torch.load(dqn_path, map_location="cpu", weights_only=True))
    dqn.qnet.eval()

    sc = generate_scenario_rollout(cfg, s)

    # B.1 Main Comparison (11 methods)
    main_algos = [
        "strongest",
        "hysteresis_ho",
        "reliability_greedy",
        "ilp",
        "sa",
        "decomposed_sa",
        "pso",
        "ga",
        "ppo",
        "dqn",
        "dwave",
    ]
    main_rows = []
    ilp_e = None
    rec_cache: Dict[str, EpisodeMetrics] = {}
    for alg in main_algos:
        pol = ppo if alg == "ppo" else (dqn if alg == "dqn" else None)
        rec = simulate_episode(
            cfg,
            alg,
            s,
            scenario=sc,
            predictor=lstm_pred,
            rl_policy=pol,
            use_decomposition=(alg == "decomposed_sa"),
        )
        rec_cache[alg] = rec
        if alg == "ilp":
            ilp_e = rec.mean_qubo_energy

    for alg in main_algos:
        rec = rec_cache[alg]
        d = rec.to_dict()
        d["display_name"] = DISPLAY_NAME_MAP.get(rec.algorithm, rec.algorithm)
        gap_abs = float(rec.mean_qubo_energy - (ilp_e if ilp_e is not None else rec.mean_qubo_energy))
        gap_pct = 100.0 * gap_abs / max(abs(float(ilp_e or 1.0)), 1e-9)
        d["opt_gap_abs"] = gap_abs
        d["opt_gap_pct"] = gap_pct
        main_rows.append(d)

    # B.1b Hysteresis Margin Sweep (0-6 dB, reuse 3.0 dB from B.1)
    hys_rows = []
    for margin in (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0):
        if np.isclose(margin, cfg.hysteresis_db):
            rec = rec_cache["hysteresis_ho"]
        else:
            rec = simulate_episode(
                cfg,
                "hysteresis_ho",
                s,
                scenario=sc,
                predictor=lstm_pred,
                hysteresis_db=margin,
                ttt_slots=cfg.ttt_slots,
            )
        d = rec.to_dict()
        d["hysteresis_db"] = margin
        hys_rows.append(d)

    # B.3 Lambda_h Pareto Sweep (reuse default lam_h from B.1)
    lam_rows = []
    for lh in (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0):
        if np.isclose(lh, cfg.qubo.lam_h):
            rec = rec_cache["decomposed_sa"]
        else:
            rec = simulate_episode(
                cfg,
                "decomposed_sa",
                s,
                scenario=sc,
                predictor=lstm_pred,
                use_decomposition=True,
                lam_h_override=lh,
            )
        d = rec.to_dict()
        d["lam_h"] = lh
        lam_rows.append(d)

    # B.4 End-to-End Predictor Effect (reuse LSTM from B.1)
    pred_e2e_rows = []
    pred_configs = [
        ("LSTM", "lstm", lstm_pred),
        ("Logistic Regression", "logreg", logreg_pred),
        ("Persistence", "persistence", pers_pred),
        ("No Predictor", "none", None),
        ("Oracle (True Blockage)", "oracle", None),
    ]
    for pname, pmode, pobj in pred_configs:
        if pname == "LSTM":
            rec = rec_cache["decomposed_sa"]
        else:
            rec = simulate_episode(
                cfg,
                "decomposed_sa",
                s,
                scenario=sc,
                predictor=pobj,
                predictor_mode=pmode,
                use_decomposition=True,
            )
        d = rec.to_dict()
        d["predictor_name"] = pname
        pred_e2e_rows.append(d)

    # B.5 Ablations (reuse Full from B.1 decomposed_sa, w/o decomposition from B.1 sa)
    ablation_specs = [
        ("QLIWI (Full)", dict(predictor_mode="lstm", use_handover_penalty=True, use_warm_start=True, use_decomposition=True, refinement_mode="cvxpy")),
        ("w/o LSTM", dict(predictor_mode="none", use_handover_penalty=True, use_warm_start=True, use_decomposition=True, refinement_mode="cvxpy")),
        ("w/o handover term", dict(predictor_mode="lstm", use_handover_penalty=False, use_warm_start=True, use_decomposition=True, refinement_mode="cvxpy")),
        ("w/o refinement (equal alloc)", dict(predictor_mode="lstm", use_handover_penalty=True, use_warm_start=True, use_decomposition=True, refinement_mode="equal")),
        ("naive allocation", dict(predictor_mode="lstm", use_handover_penalty=True, use_warm_start=True, use_decomposition=True, refinement_mode="naive")),
        ("w/o decomposition", dict(predictor_mode="lstm", use_handover_penalty=True, use_warm_start=True, use_decomposition=False, refinement_mode="cvxpy")),
        ("w/o warm start", dict(predictor_mode="lstm", use_handover_penalty=True, use_warm_start=False, use_decomposition=True, refinement_mode="cvxpy")),
    ]
    ablation_rows = []
    for label, kw in ablation_specs:
        if label == "QLIWI (Full)":
            rec = rec_cache["decomposed_sa"]
        elif label == "w/o decomposition":
            rec = rec_cache["sa"]
        else:
            rec = simulate_episode(
                cfg,
                "sa",
                s,
                scenario=sc,
                predictor=lstm_pred,
                **kw,
            )
        d = rec.to_dict()
        d["ablation"] = label
        ablation_rows.append(d)

    # B.6 Scalability U in {4, 8, 12, 16, 20, 30, 40} (reuse U == 8 from B.1)
    scale_rows = []
    for u_val in user_scale_vals:
        if u_val == cfg.mobility.num_users:
            recs_u = {alg: rec_cache[alg] for alg in ("ilp", "sa", "decomposed_sa", "ga")}
            n_aps_u = cfg.channel.num_aps
        else:
            cfg_u = replace(cfg, mobility=replace(cfg.mobility, num_users=u_val))
            sc_u = generate_scenario_rollout(cfg_u, s)
            recs_u = {}
            for alg in ("ilp", "sa", "decomposed_sa", "ga"):
                recs_u[alg] = simulate_episode(
                    cfg_u,
                    alg,
                    s,
                    scenario=sc_u,
                    predictor=lstm_pred,
                    use_decomposition=(alg == "decomposed_sa"),
                )
            n_aps_u = cfg_u.channel.num_aps
        ilp_eu = recs_u["ilp"].mean_qubo_energy
        for alg, rec in recs_u.items():
            d = rec.to_dict()
            d["num_users"] = u_val
            d["qubits"] = u_val * n_aps_u
            d["display_name"] = DISPLAY_NAME_MAP.get(alg, alg)
            gap_abs = float(rec.mean_qubo_energy - ilp_eu)
            d["opt_gap_abs"] = gap_abs
            d["opt_gap_pct"] = 100.0 * gap_abs / max(abs(ilp_eu), 1e-9)
            scale_rows.append(d)

    # B.7 Sensitivity Sweeps (4 panels, reuse baseline defaults from B.1)
    sens_specs = [
        ("speed_mps", (0.4, 1.0, 1.8, 2.6)),
        ("crowd_density", (0.25, 0.75, 1.25, 1.75)),
        ("ap_count", (2, 3, 4)),
        ("noise_scale", (0.25, 1.0, 4.0, 10.0)),
    ]
    sens_rows = []
    for sname, vals in sens_specs:
        for val in vals:
            is_default = (
                (sname == "crowd_density" and np.isclose(val, cfg.crowd_density))
                or (sname == "ap_count" and int(val) == cfg.channel.lifi_grid_side)
                or (sname == "noise_scale" and np.isclose(val, cfg.channel.noise_scale))
            )
            if is_default:
                pval = float(cfg.channel.num_aps) if sname == "ap_count" else float(val)
                for alg in ("decomposed_sa", "strongest", "hysteresis_ho", "reliability_greedy"):
                    d = rec_cache[alg].to_dict()
                    d["sweep_param"] = sname
                    d["param_value"] = pval
                    d["display_name"] = DISPLAY_NAME_MAP.get(alg, alg)
                    sens_rows.append(d)
                continue

            if sname == "speed_mps":
                cfg_v = replace(
                    cfg,
                    mobility=replace(cfg.mobility, min_speed_mps=0.5 * val, max_speed_mps=1.5 * val),
                )
                pval = float(val)
            elif sname == "crowd_density":
                cfg_v = replace(cfg, crowd_density=float(val))
                pval = float(val)
            elif sname == "ap_count":
                cfg_v = replace(cfg, channel=replace(cfg.channel, lifi_grid_side=int(val)))
                pval = float(cfg_v.channel.num_aps)
            else:
                cfg_v = replace(cfg, channel=replace(cfg.channel, noise_scale=float(val)))
                pval = float(val)
            sc_v = generate_scenario_rollout(cfg_v, s)
            for alg in ("decomposed_sa", "strongest", "hysteresis_ho", "reliability_greedy"):
                rec = simulate_episode(
                    cfg_v,
                    alg,
                    s,
                    scenario=sc_v,
                    predictor=lstm_pred,
                    use_decomposition=(alg == "decomposed_sa"),
                )
                d = rec.to_dict()
                d["sweep_param"] = sname
                d["param_value"] = pval
                d["display_name"] = DISPLAY_NAME_MAP.get(alg, alg)
                sens_rows.append(d)

    # B.8 QAOA Study (U=3, A=3 -> 9q exact spectrum & noise heatmap + U=3, A=5 -> 15q ideal)
    rng_q = np.random.default_rng(s + 80_000)
    # 9-qubit full-QUBO instance: 3 users, 2 Li-Fi LEDs + 1 Wi-Fi AP (<=20 qubits)
    cfg_9q = replace(
        cfg.channel,
        lifi_ap_positions=np.array([[2.0, 4.0], [6.0, 4.0]], dtype=float),
    )
    pos_3 = rng_q.uniform(0.5, 7.5, size=(3, 2))
    ori_3 = rng_q.uniform(0.0, 0.5, size=(3, 2))
    snap_9 = evaluate_channel_snapshot(pos_3, ori_3, cfg_9q, crowd_density=1.0, rng=rng_q)
    prev_3 = rng_q.integers(0, 3, size=3)
    Q_9 = build_qubo(snap_9.rate_mbps, snap_9.block_prob, prev_3)
    init_9 = solve_strongest_signal(snap_9.rate_mbps, snap_9.block_prob, use_reliability=True).x

    # 15-qubit full-QUBO instance: 3 users, all 5 APs (4 Li-Fi + 1 Wi-Fi)
    snap_15 = evaluate_channel_snapshot(pos_3, ori_3, cfg.channel, crowd_density=1.0, rng=rng_q)
    prev_15 = rng_q.integers(0, 5, size=3)
    Q_15 = build_qubo(snap_15.rate_mbps, snap_15.block_prob, prev_15)
    init_15 = solve_strongest_signal(snap_15.rate_mbps, snap_15.block_prob, use_reliability=True).x

    qaoa_study_rows = []
    qaoa_heatmap_rows = []

    for p_depth in (1, 2, 3):
        for start_mode, init_v9, init_v15 in (("cold", None, None), ("warm", init_9, init_15)):
            if include_15q:
                r15 = solve_qaoa(
                    Q_15,
                    U=3,
                    A=5,
                    reps=p_depth,
                    maxiter=30,
                    shots=qaoa_shots,
                    init=init_v15,
                    seed=s * 100 + p_depth,
                    R=snap_15.rate_mbps,
                    PB=snap_15.block_prob,
                )
                qaoa_study_rows.append(
                    {
                        "seed": s,
                        "instance": "U3_A5_15q",
                        "qubits": 15,
                        "p": p_depth,
                        "init_mode": start_mode,
                        "noise_mode": "ideal",
                        "depolarizing_p": 0.0,
                        "readout_p": 0.0,
                        "p_opt": r15.metadata["p_opt"],
                        "p_opt_shots": r15.metadata["p_opt_shots"],
                        "p_feasible": r15.metadata["p_feasible"],
                        "approx_ratio": r15.metadata["approx_ratio"],
                        "expected_energy": r15.metadata["expected_energy"],
                        "circuit_depth": r15.metadata["circuit_depth"],
                        "two_qubit_gates": r15.metadata["two_qubit_gates"],
                        "shots": r15.metadata["shots"],
                    }
                )

            # 9-qubit ideal QAOA + full noise grid evaluation + noisy COBYLA point
            r9_ideal = solve_qaoa(
                Q_9,
                U=3,
                A=3,
                reps=p_depth,
                maxiter=35,
                shots=qaoa_shots,
                init=init_v9,
                seed=s * 100 + p_depth,
                R=snap_9.rate_mbps,
                PB=snap_9.block_prob,
            )
            qaoa_study_rows.append(
                {
                    "seed": s,
                    "instance": "U3_A3_9q",
                    "qubits": 9,
                    "p": p_depth,
                    "init_mode": start_mode,
                    "noise_mode": "ideal",
                    "depolarizing_p": 0.0,
                    "readout_p": 0.0,
                    "p_opt": r9_ideal.metadata["p_opt"],
                    "p_opt_shots": r9_ideal.metadata["p_opt_shots"],
                    "p_feasible": r9_ideal.metadata["p_feasible"],
                    "approx_ratio": r9_ideal.metadata["approx_ratio"],
                    "expected_energy": r9_ideal.metadata["expected_energy"],
                    "circuit_depth": r9_ideal.metadata["circuit_depth"],
                    "two_qubit_gates": r9_ideal.metadata["two_qubit_gates"],
                    "shots": r9_ideal.metadata["shots"],
                }
            )

            # Representative noisy COBYLA run (dep=0.01, ro=0.02)
            if include_noisy_cobyla and p_depth <= 2:
                r9_noisy = solve_qaoa(
                    Q_9,
                    U=3,
                    A=3,
                    reps=p_depth,
                    maxiter=15,
                    shots=qaoa_shots,
                    depolarizing_p=0.01,
                    readout_p=0.02,
                    init=init_v9,
                    seed=s * 100 + p_depth,
                    R=snap_9.rate_mbps,
                    PB=snap_9.block_prob,
                )
                qaoa_study_rows.append(
                    {
                        "seed": s,
                        "instance": "U3_A3_9q",
                        "qubits": 9,
                        "p": p_depth,
                        "init_mode": start_mode,
                        "noise_mode": "noisy_cobyla_0.01_0.02",
                        "depolarizing_p": 0.01,
                        "readout_p": 0.02,
                        "p_opt": r9_noisy.metadata["p_opt"],
                        "p_opt_shots": r9_noisy.metadata["p_opt_shots"],
                        "p_feasible": r9_noisy.metadata["p_feasible"],
                        "approx_ratio": r9_noisy.metadata["approx_ratio"],
                        "expected_energy": r9_noisy.metadata["expected_energy"],
                        "circuit_depth": r9_noisy.metadata["circuit_depth"],
                        "two_qubit_gates": r9_noisy.metadata["two_qubit_gates"],
                        "shots": r9_noisy.metadata["shots"],
                    }
                )

            # Factored noise grid over depolarizing_p x readout_p
            grid_evs = evaluate_qaoa_noise_grid(
                Q_9,
                U=3,
                A=3,
                optimal_params=r9_ideal.metadata["optimal_params"],
                reps=p_depth,
                depolarizing_grid=dep_grid,
                readout_grid=ro_grid,
                shots=qaoa_shots,
                init=init_v9,
                seed=s * 1000 + p_depth,
            )
            for ev in grid_evs:
                qaoa_heatmap_rows.append(
                    {"seed": s, "p": p_depth, "init_mode": start_mode, **ev}
                )

    result = {
        "seed": s,
        "elapsed_s": time.perf_counter() - t_seed_start,
        "main_rows": main_rows,
        "hys_rows": hys_rows,
        "lam_rows": lam_rows,
        "pred_e2e_rows": pred_e2e_rows,
        "ablation_rows": ablation_rows,
        "scale_rows": scale_rows,
        "sens_rows": sens_rows,
        "qaoa_study_rows": qaoa_study_rows,
        "qaoa_heatmap_rows": qaoa_heatmap_rows,
    }
    if cache_path is not None:
        cp_path = Path(cache_path)
        cp_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_cp = cp_path.with_suffix(".tmp")
        with open(tmp_cp, "wb") as f:
            pickle.dump(result, f)
        os.replace(tmp_cp, cp_path)
    gc.collect()
    return result


def _summarize_df_by(df: pd.DataFrame, group_cols: Sequence[str], num_cols: Sequence[str]) -> pd.DataFrame:
    rows = []
    for key, grp in df.groupby(list(group_cols), sort=False):
        if not isinstance(key, tuple):
            key = (key,)
        entry: Dict[str, Any] = {c: v for c, v in zip(group_cols, key)}
        entry["num_seeds"] = len(grp)
        for col in num_cols:
            if col not in grp.columns:
                continue
            st = summarize_with_ci(grp[col].to_numpy(dtype=float))
            entry[f"{col}_mean"] = st["mean"]
            entry[f"{col}_std"] = st["std"]
            entry[f"{col}_ci95"] = st["ci95"]
        rows.append(entry)
    return pd.DataFrame(rows)


def run_presentation_suite(
    output_dir: str | Path = "artifacts/presentation",
    num_seeds: int = 20,
    num_steps: int = 20,
    lstm_epochs: int = 16,
    rl_episodes: int = 120,
    qaoa_shots: int = 1024,
    base_seed: int = 100,
    dataset_episodes: int = 20,
    user_scale_vals: Sequence[int] = (4, 8, 12, 16, 20, 30, 40),
    include_15q: bool = True,
    include_noisy_cobyla: bool = True,
    max_workers: Optional[int] = None,
) -> Dict[str, Any]:
    """Generate all Part B results/figures and Part C analytical summaries."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    configure_ieee_plot_style()

    cfg = ExperimentConfig(
        seed=base_seed,
        num_seeds=num_seeds,
        rl_train_episodes=rl_episodes,
        mobility=MobilityConfig(num_users=8, num_steps=num_steps),
        predictor=PredictorConfig(
            window_k=6,
            epochs=lstm_epochs,
            val_fraction=0.2,
            test_fraction=0.2,
            checkpoint_path=str(out / "lstm_blockage.pt"),
        ),
        qubo=QuboConfig(sa_sweeps=120),
    )

    # Dataset & Predictor evaluation (explicit episode-level train/val/test split)
    ds_path = out / "dataset_presentation.npz"
    bundle = generate_dataset(cfg, num_episodes=dataset_episodes, base_seed=2000, save_path=ds_path)
    split = split_episodes_train_val_test(
        bundle,
        window_k=cfg.predictor.window_k,
        val_fraction=cfg.predictor.val_fraction,
        test_fraction=cfg.predictor.test_fraction,
    )
    lstm_pred, _, _ = train_blockage_predictor(
        bundle, cfg.predictor, seed=base_seed, save_checkpoint=True, use_test_split=True
    )
    logreg_pred = LogisticBlockagePredictor(window_k=cfg.predictor.window_k).fit(
        split["X_train"], split["y_train"]
    )
    logreg_path = str(out / "logreg_model.joblib")
    joblib.dump(logreg_pred, logreg_path)
    pers_pred = PersistencePredictor(window_k=cfg.predictor.window_k)

    y_test = split["y_test"]
    p_lstm_test = lstm_pred.predict_probs(split["X_test"])
    p_logreg_test = logreg_pred.predict_probs(split["X_test"])
    p_pers_test = pers_pred.predict_probs(split["X_test"])

    pred_rows = []
    for pname, probs in (
        ("LSTM", p_lstm_test),
        ("Logistic Regression", p_logreg_test),
        ("Persistence", p_pers_test),
    ):
        em = compute_classification_metrics(y_test, probs)
        pred_rows.append(
            {
                "predictor": pname,
                "train_episodes": split["train_episodes"],
                "val_episodes": split["val_episodes"],
                "test_episodes": split["test_episodes"],
                "test_samples": int(len(y_test)),
                "accuracy": em.accuracy,
                "precision": em.precision,
                "recall": em.recall,
                "f1": em.f1,
                "roc_auc": em.roc_auc,
                "brier_score": em.brier_score,
            }
        )
    pred_df = pd.DataFrame(pred_rows)
    pred_df.to_csv(out / "partB_04_predictor_metrics.csv", index=False)

    # Train PPO and DQN longer (`rl_episodes`, default 120)
    ppo = PPOAssociator(num_aps=cfg.channel.num_aps, lam_h=cfg.qubo.lam_h)
    ppo_rewards = ppo.train_on_simulator(cfg, episodes=rl_episodes, steps_per_ep=25, seed=base_seed)
    dqn = DQNAssociator(num_aps=cfg.channel.num_aps, lam_h=cfg.qubo.lam_h)
    dqn_rewards = dqn.train_on_simulator(cfg, episodes=rl_episodes, steps_per_ep=25, seed=base_seed + 1)

    ppo_path = str(out / "ppo_presentation.pt")
    dqn_path = str(out / "dqn_presentation.pt")
    torch.save({k: v.detach().cpu() for k, v in ppo.net.state_dict().items()}, ppo_path)
    torch.save({k: v.detach().cpu() for k, v in dqn.qnet.state_dict().items()}, dqn_path)

    eval_seeds = [base_seed + i for i in range(num_seeds)]
    dep_grid = (0.0, 0.001, 0.005, 0.01, 0.02)
    ro_grid = (0.0, 0.01, 0.02, 0.05)

    # Save exact config_dump.json
    config_dump = {
        "eval_seeds": eval_seeds,
        "dataset_seeds": [int(x) for x in bundle.seeds],
        "dataset_split": {
            "total_episodes": dataset_episodes,
            "train_episodes": split["train_episodes"],
            "val_episodes": split["val_episodes"],
            "test_episodes": split["test_episodes"],
            "train_ep_ids": split["train_ep_ids"],
            "val_ep_ids": split["val_ep_ids"],
            "test_ep_ids": split["test_ep_ids"],
        },
        "rl_training": {
            "ppo_episodes": rl_episodes,
            "dqn_episodes": rl_episodes,
            "ppo_reward_start": float(np.mean(ppo_rewards[:5])) if len(ppo_rewards) >= 5 else float(ppo_rewards[0]),
            "ppo_reward_end": float(np.mean(ppo_rewards[-5:])) if len(ppo_rewards) >= 5 else float(ppo_rewards[-1]),
            "dqn_reward_start": float(np.mean(dqn_rewards[:5])) if len(dqn_rewards) >= 5 else float(dqn_rewards[0]),
            "dqn_reward_end": float(np.mean(dqn_rewards[-5:])) if len(dqn_rewards) >= 5 else float(dqn_rewards[-1]),
        },
        "qaoa_grid": {
            "depolarizing_p": list(dep_grid),
            "readout_p": list(ro_grid),
            "shots": qaoa_shots,
        },
        "channel": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in asdict(cfg.channel).items()},
        "mobility": asdict(cfg.mobility),
        "predictor": asdict(cfg.predictor),
        "qubo": asdict(cfg.qubo),
        "refine": asdict(cfg.refine),
        "experiment_globals": {
            "num_seeds": num_seeds,
            "base_seed": base_seed,
            "crowd_density": cfg.crowd_density,
            "outage_threshold_mbps": cfg.outage_threshold_mbps,
            "hysteresis_db": cfg.hysteresis_db,
            "ttt_slots": cfg.ttt_slots,
            "rl_train_episodes": rl_episodes,
        },
    }
    (out / "config_dump.json").write_text(json.dumps(config_dump, indent=2), encoding="utf-8")

    cache_dir = out / "seed_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    tasks = [
        (
            s,
            cfg,
            str(out / "lstm_blockage.pt"),
            logreg_path,
            ppo_path,
            dqn_path,
            list(user_scale_vals),
            dep_grid,
            ro_grid,
            qaoa_shots,
            include_15q,
            include_noisy_cobyla,
            str(cache_dir / f"seed_{s}.pkl") if num_seeds >= 4 else None,
        )
        for s in eval_seeds
    ]

    workers = max_workers if max_workers is not None else (min(3, os.cpu_count() or 1) if num_seeds >= 4 else 1)
    if workers > 1:
        seed_map: Dict[int, Dict[str, Any]] = {}
        with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init) as ex:
            futs = {ex.submit(_run_presentation_seed, t): t[0] for t in tasks}
            for idx_done, fut in enumerate(as_completed(futs), start=1):
                res_s = fut.result()
                s_val = int(res_s["seed"])
                seed_map[s_val] = res_s
                print(
                    f"[presentation] completed seed {s_val} ({idx_done}/{len(tasks)}) in {res_s['elapsed_s']:.1f}s",
                    flush=True,
                )
        seed_outs = [seed_map[s] for s in eval_seeds]
    else:
        seed_outs = [_run_presentation_seed(t) for t in tasks]

    # Collect DataFrames
    main_raw = pd.DataFrame([r for o in seed_outs for r in o["main_rows"]])
    hys_raw = pd.DataFrame([r for o in seed_outs for r in o["hys_rows"]])
    lam_raw = pd.DataFrame([r for o in seed_outs for r in o["lam_rows"]])
    pred_e2e_raw = pd.DataFrame([r for o in seed_outs for r in o["pred_e2e_rows"]])
    abl_raw = pd.DataFrame([r for o in seed_outs for r in o["ablation_rows"]])
    scale_raw = pd.DataFrame([r for o in seed_outs for r in o["scale_rows"]])
    sens_raw = pd.DataFrame([r for o in seed_outs for r in o["sens_rows"]])
    qaoa_study_raw = pd.DataFrame([r for o in seed_outs for r in o["qaoa_study_rows"]])
    qaoa_hm_raw = pd.DataFrame([r for o in seed_outs for r in o["qaoa_heatmap_rows"]])

    num_cols_ep = [
        "sum_throughput_mbps",
        "avg_throughput_mbps",
        "outage_prob",
        "handover_rate",
        "ping_pong_rate",
        "jains_fairness",
        "mean_runtime_ms",
        "mean_qubo_energy",
        "opt_gap_abs",
        "opt_gap_pct",
        "vertical_handovers",
        "horizontal_handovers",
        "interruption_time_ms",
        "energy_j",
        "constraint_violations",
    ]

    # Save raw & summarized CSVs
    main_sum = _summarize_df_by(main_raw, ["algorithm", "display_name"], num_cols_ep)
    main_raw.to_csv(out / "partB_01_main_comparison_raw.csv", index=False)
    main_sum.to_csv(out / "partB_01_main_comparison.csv", index=False)

    hys_sum = _summarize_df_by(hys_raw, ["hysteresis_db"], num_cols_ep)
    hys_sum.to_csv(out / "partB_01b_hysteresis_sweep.csv", index=False)

    # B.2 Trade-off Pareto front
    trade_df = main_sum.copy()
    pts_tp = trade_df[["handover_rate_mean", "sum_throughput_mbps_mean"]].to_numpy()
    pts_out = trade_df[["handover_rate_mean", "outage_prob_mean"]].to_numpy()
    trade_df["pareto_tp_ho"] = _pareto_front(pts_tp, minimize_x=True, minimize_y=False)
    trade_df["pareto_out_ho"] = _pareto_front(pts_out, minimize_x=True, minimize_y=True)
    trade_df.to_csv(out / "partB_02_tradeoff_points.csv", index=False)

    lam_sum = _summarize_df_by(lam_raw, ["lam_h"], num_cols_ep)
    lam_sum.to_csv(out / "partB_03_lambda_h_sweep.csv", index=False)

    pred_e2e_sum = _summarize_df_by(pred_e2e_raw, ["predictor_name"], num_cols_ep)
    pred_e2e_sum.to_csv(out / "partB_04_end_to_end_outage.csv", index=False)

    # B.5 Ablation table with paired Wilcoxon & effect size vs QLIWI (Full)
    abl_sum = _summarize_df_by(abl_raw, ["ablation"], num_cols_ep)
    full_sub = abl_raw[abl_raw["ablation"] == "QLIWI (Full)"].sort_values("seed")
    abl_extra_rows = []
    for _, row in abl_sum.iterrows():
        ab_name = row["ablation"]
        cur_sub = abl_raw[abl_raw["ablation"] == ab_name].sort_values("seed")
        rec_e = dict(row)
        for mcol in ("sum_throughput_mbps", "outage_prob", "handover_rate", "ping_pong_rate", "jains_fairness"):
            st = paired_wilcoxon_with_effect(
                cur_sub[mcol].to_numpy(dtype=float), full_sub[mcol].to_numpy(dtype=float)
            )
            rec_e[f"{mcol}_pct_vs_full"] = st["pct_change"]
            rec_e[f"{mcol}_wilcoxon_p"] = st["p_value"]
            rec_e[f"{mcol}_cohens_dz"] = st["cohens_dz"]
            rec_e[f"{mcol}_rank_biserial_r"] = st["rank_biserial_r"]
        abl_extra_rows.append(rec_e)
    abl_table_df = pd.DataFrame(abl_extra_rows)
    abl_raw.to_csv(out / "partB_05_ablation_raw.csv", index=False)
    abl_table_df.to_csv(out / "partB_05_ablation_table.csv", index=False)

    # B.6 Scalability
    scale_sum = _summarize_df_by(scale_raw, ["num_users", "qubits", "algorithm", "display_name"], num_cols_ep)
    scale_sum.to_csv(out / "partB_06_scalability.csv", index=False)

    # B.7 Sensitivity
    sens_sum = _summarize_df_by(sens_raw, ["sweep_param", "param_value", "algorithm", "display_name"], num_cols_ep)
    sens_sum.to_csv(out / "partB_07_sensitivity.csv", index=False)

    # B.8 QAOA
    qaoa_cols = [
        "p_opt",
        "p_opt_shots",
        "p_feasible",
        "approx_ratio",
        "expected_energy",
        "circuit_depth",
        "two_qubit_gates",
        "shots",
    ]
    qaoa_study_sum = _summarize_df_by(
        qaoa_study_raw, ["instance", "qubits", "p", "init_mode", "noise_mode", "depolarizing_p", "readout_p"], qaoa_cols
    )
    qaoa_hm_sum = _summarize_df_by(
        qaoa_hm_raw, ["p", "init_mode", "depolarizing_p", "readout_p"], qaoa_cols
    )
    qaoa_study_sum.to_csv(out / "partB_08_qaoa_study.csv", index=False)
    qaoa_hm_sum.to_csv(out / "partB_08_qaoa_heatmap.csv", index=False)

    # B.9 Qualitative Time-Series (1 seed, U=6, T=35)
    cfg_ts = replace(cfg, mobility=replace(cfg.mobility, num_users=6, num_steps=35))
    sc_ts = generate_scenario_rollout(cfg_ts, base_seed)
    _, tr_str = simulate_episode(cfg_ts, "strongest", base_seed, scenario=sc_ts, return_trace=True)
    _, tr_qlw = simulate_episode(
        cfg_ts,
        "decomposed_sa",
        base_seed,
        scenario=sc_ts,
        predictor=lstm_pred,
        use_decomposition=True,
        return_trace=True,
    )
    ts_records = []
    T_ts, U_ts, _ = tr_qlw["positions"].shape
    num_lifi_ts = cfg_ts.channel.num_lifi_aps
    lifi_blk_counts = tr_qlw["block_events"][:, :, :num_lifi_ts].sum(axis=0)
    if lifi_blk_counts[0].max() > 0:
        u_focus = 0
        ap_focus = int(np.argmax(lifi_blk_counts[0]))
    else:
        u_focus, ap_focus = (int(i) for i in np.unravel_index(int(np.argmax(lifi_blk_counts)), lifi_blk_counts.shape))
    for t in range(T_ts):
        for u in range(U_ts):
            a_str = int(tr_str["assign_hist"][t, u])
            a_qlw = int(tr_qlw["assign_hist"][t, u])
            ts_records.append(
                {
                    "t": t,
                    "user": u,
                    "x": float(tr_qlw["positions"][t, u, 0]),
                    "y": float(tr_qlw["positions"][t, u, 1]),
                    "assign_strongest": a_str,
                    "assign_qliwi": a_qlw,
                    "rate_strongest_mbps": float(tr_str["rate_hist"][t, u]),
                    "rate_qliwi_mbps": float(tr_qlw["rate_hist"][t, u]),
                    "block_on_strongest_ap": int(tr_str["block_events"][t, u, a_str]),
                    "block_on_qliwi_ap": int(tr_qlw["block_events"][t, u, a_qlw]),
                    "lstm_pb_qliwi_ap": float(tr_qlw["pb_est_hist"][t, u, a_qlw]),
                    "focus_user": u_focus,
                    "focus_lifi_ap": ap_focus,
                    "block_on_focus_lifi": int(tr_qlw["block_events"][t, u_focus, ap_focus]),
                    "lstm_pb_focus_lifi": float(tr_qlw["pb_est_hist"][t, u_focus, ap_focus]),
                }
            )
    ts_df = pd.DataFrame(ts_records)
    ts_df.to_csv(out / "partB_09_timeseries.csv", index=False)

    # B.10 Handover / Latency View
    lat_cols = [
        "algorithm",
        "display_name",
        "num_seeds",
        "vertical_handovers_mean",
        "vertical_handovers_ci95",
        "horizontal_handovers_mean",
        "horizontal_handovers_ci95",
        "interruption_time_ms_mean",
        "interruption_time_ms_ci95",
    ]
    main_sum[lat_cols].to_csv(out / "partB_10_handover_latency.csv", index=False)

    # ------------------ Generate All Presentation Figures ------------------
    generated_figs: List[str] = []

    # Fig 01: Main Comparison
    fig, axes = plt.subplots(2, 3, figsize=(12.2, 6.8))
    m_panels = [
        ("sum_throughput_mbps", "Sum Throughput (Mbps)"),
        ("outage_prob", "Outage Probability"),
        ("handover_rate", "Handover Rate (1/user/slot)"),
        ("ping_pong_rate", "Ping-Pong Rate (1/user/slot)"),
        ("jains_fairness", "Jain's Fairness Index"),
        ("mean_runtime_ms", "Runtime / Slot (ms)"),
    ]
    names = main_sum["display_name"].tolist()
    xi = np.arange(len(names))
    for ax, (col, ylab) in zip(axes.flat, m_panels):
        ax.bar(
            xi,
            main_sum[f"{col}_mean"],
            yerr=main_sum[f"{col}_ci95"],
            capsize=3,
            alpha=0.9,
            edgecolor="black",
            linewidth=0.5,
        )
        ax.set_xticks(xi)
        ax.set_xticklabels(names, rotation=38, ha="right", fontsize=7.5)
        ax.set_ylabel(ylab)
        if col == "mean_runtime_ms":
            ax.set_yscale("log")
    fig.suptitle(f"Main Baseline Comparison Across {num_seeds} Paired Seeds (Mean ± 95% CI)")
    fig.tight_layout()
    generated_figs.extend(_save_fig(fig, out, "fig_01_main_comparison"))

    # Fig 01b: Hysteresis margin sweep (0-6 dB)
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.3))
    hx = hys_sum["hysteresis_db"].to_numpy()
    for ax, col, ylab in zip(
        axes,
        ["sum_throughput_mbps", "handover_rate", "outage_prob"],
        ["Sum Throughput (Mbps)", "Handover Rate (1/user/slot)", "Outage Probability"],
    ):
        ym = hys_sum[f"{col}_mean"].to_numpy()
        yc = hys_sum[f"{col}_ci95"].to_numpy()
        ax.plot(hx, ym, marker="o", linewidth=1.6)
        ax.fill_between(hx, ym - yc, ym + yc, alpha=0.18)
        ax.set_xlabel("Hysteresis Margin (dB, TTT=2)")
        ax.set_ylabel(ylab)
    fig.suptitle("RSS/SINR Hysteresis Margin Sweep (0–6 dB, Mean ± 95% CI)")
    fig.tight_layout()
    generated_figs.extend(_save_fig(fig, out, "fig_01b_hysteresis_sweep"))

    # Fig 02: Trade-off Scatter with Error Bars + Pareto Front
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6))
    for ax, ycol, pcol, ylab, min_y in (
        (axes[0], "sum_throughput_mbps", "pareto_tp_ho", "Sum Throughput (Mbps)", False),
        (axes[1], "outage_prob", "pareto_out_ho", "User-Level Outage Probability", True),
    ):
        for _, r in trade_df.iterrows():
            marker = "*" if r["algorithm"] == "decomposed_sa" else "o"
            ms = 11 if r["algorithm"] == "decomposed_sa" else 6
            ax.errorbar(
                r["handover_rate_mean"],
                r[f"{ycol}_mean"],
                xerr=r["handover_rate_ci95"],
                yerr=r[f"{ycol}_ci95"],
                fmt=marker,
                markersize=ms,
                capsize=2.5,
                elinewidth=1.0,
                label=r["display_name"],
            )
        pf = trade_df[trade_df[pcol]].sort_values("handover_rate_mean")
        ax.plot(
            pf["handover_rate_mean"],
            pf[f"{ycol}_mean"],
            linestyle="--",
            color="black",
            linewidth=1.5,
            label="Pareto Front",
        )
        ax.set_xlabel("Handover Rate (1/user/slot)")
        ax.set_ylabel(ylab)
    axes[0].set_title("Throughput vs. Handover Trade-off")
    axes[1].set_title("Outage vs. Handover Trade-off")
    axes[1].legend(bbox_to_anchor=(1.03, 1.0), loc="upper left", fontsize=7.5)
    fig.tight_layout()
    generated_figs.extend(_save_fig(fig, out, "fig_02_tradeoff_pareto"))

    # Fig 03: Lambda_h Pareto Curve
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.2))
    lx = lam_sum["lam_h"].to_numpy()
    for ax, col, ylab in zip(
        axes.flat,
        ["sum_throughput_mbps", "handover_rate", "ping_pong_rate", "outage_prob"],
        ["Sum Throughput (Mbps)", "Handover Rate", "Ping-Pong Rate", "Outage Probability"],
    ):
        ym = lam_sum[f"{col}_mean"].to_numpy()
        yc = lam_sum[f"{col}_ci95"].to_numpy()
        ax.plot(lx, ym, marker="o", linewidth=1.6)
        ax.fill_between(lx, ym - yc, ym + yc, alpha=0.18)
        ax.set_xlabel(r"Handover Penalty $\lambda_h$")
        ax.set_ylabel(ylab)
    fig.suptitle(r"QLIWI $\lambda_h$ Sensitivity & Pareto Trade-off (20 Seeds, Mean ± 95% CI)")
    fig.tight_layout()
    generated_figs.extend(_save_fig(fig, out, "fig_03_lambda_h_pareto"))

    # Fig 04: Predictor Evaluation (ROC, Calibration, End-to-End Outage)
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.8))
    for pname, probs in (
        ("LSTM", p_lstm_test),
        ("Logistic Regression", p_logreg_test),
        ("Persistence", p_pers_test),
    ):
        fpr, tpr, _ = roc_curve(y_test, probs)
        auc_val = float(pred_df.loc[pred_df["predictor"] == pname, "roc_auc"].iloc[0])
        brier_val = float(pred_df.loc[pred_df["predictor"] == pname, "brier_score"].iloc[0])
        axes[0].plot(fpr, tpr, linewidth=1.6, label=f"{pname} (AUC={auc_val:.3f})")
        mp, fp, _ = compute_calibration_bins(y_test, probs, n_bins=10)
        axes[1].plot(mp, fp, marker="o", markersize=4, linewidth=1.5, label=f"{pname} (Brier={brier_val:.3f})")

    axes[0].plot([0, 1], [0, 1], "k--", linewidth=0.9)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title(f"Test ROC ({split['test_episodes']} Held-Out Episodes)")
    axes[0].legend(fontsize=7.5)

    axes[1].plot([0, 1], [0, 1], "k--", linewidth=0.9, label="Ideal")
    axes[1].set_xlabel("Mean Predicted Probability")
    axes[1].set_ylabel("Empirical Blockage Fraction")
    axes[1].set_title("Reliability / Calibration Diagram")
    axes[1].legend(fontsize=7.5)

    xp = np.arange(len(pred_e2e_sum))
    axes[2].bar(
        xp,
        pred_e2e_sum["outage_prob_mean"],
        yerr=pred_e2e_sum["outage_prob_ci95"],
        capsize=3,
        color="tab:red",
        alpha=0.85,
        edgecolor="black",
        linewidth=0.5,
    )
    axes[2].set_xticks(xp)
    axes[2].set_xticklabels(pred_e2e_sum["predictor_name"], rotation=28, ha="right", fontsize=7.5)
    axes[2].set_ylabel("End-to-End Outage Probability")
    axes[2].set_title("Closed-Loop QLIWI Outage")
    fig.tight_layout()
    generated_figs.extend(_save_fig(fig, out, "fig_04_predictor_evaluation"))

    # Fig 05: Ablations
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.8))
    xa = np.arange(len(abl_table_df))
    ab_names = abl_table_df["ablation"].tolist()
    for ax, col, ylab in zip(
        axes,
        ["sum_throughput_mbps", "outage_prob", "handover_rate"],
        ["Sum Throughput (Mbps)", "Outage Probability", "Handover Rate"],
    ):
        ax.bar(
            xa,
            abl_table_df[f"{col}_mean"],
            yerr=abl_table_df[f"{col}_ci95"],
            capsize=3,
            edgecolor="black",
            linewidth=0.5,
        )
        ax.set_xticks(xa)
        ax.set_xticklabels(ab_names, rotation=32, ha="right", fontsize=7.5)
        ax.set_ylabel(ylab)
    fig.suptitle("Component Ablation Study (Mean ± 95% CI)")
    fig.tight_layout()
    generated_figs.extend(_save_fig(fig, out, "fig_05_ablations"))

    # Fig 06: Scalability
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.6))
    for alg in ("ilp", "sa", "decomposed_sa", "ga"):
        sub = scale_sum[scale_sum["algorithm"] == alg].sort_values("num_users")
        u = sub["num_users"].to_numpy()
        lbl = f"{sub['display_name'].iloc[0]}"
        for ax, col, ylab in zip(
            axes.flat,
            ["mean_runtime_ms", "sum_throughput_mbps", "outage_prob", "opt_gap_pct"],
            ["Runtime / Slot (ms)", "Sum Throughput (Mbps)", "Outage Probability", "QUBO Gap vs ILP (%)"],
        ):
            ym = sub[f"{col}_mean"].to_numpy()
            yc = sub[f"{col}_ci95"].to_numpy()
            ax.plot(u, ym, marker="o", linewidth=1.6, label=lbl)
            ax.fill_between(u, ym - yc, ym + yc, alpha=0.14)
            ax.set_xlabel("Users U (Qubits = 5U)")
            ax.set_ylabel(ylab)
    axes[0, 0].set_yscale("log")
    axes[0, 0].legend(fontsize=7.5)
    fig.suptitle("Scalability Across U = 4 to 40 (20–200 Qubits, Mean ± 95% CI)")
    fig.tight_layout()
    generated_figs.extend(_save_fig(fig, out, "fig_06_scalability"))

    # Fig 07: Sensitivity 4-sweep panel grid (4 sweeps x 3 metrics)
    fig, axes = plt.subplots(3, 4, figsize=(13.5, 8.2))
    sweep_titles = [
        ("speed_mps", "Mean User Speed (m/s)"),
        ("crowd_density", "Crowd Blockage Density"),
        ("ap_count", "Total AP Count"),
        ("noise_scale", "Receiver Noise Scale"),
    ]
    metric_rows = [
        ("sum_throughput_mbps", "Sum Throughput (Mbps)"),
        ("outage_prob", "Outage Probability"),
        ("handover_rate", "Handover Rate"),
    ]
    for col_idx, (sname, xlabel) in enumerate(sweep_titles):
        sub_s = sens_sum[sens_sum["sweep_param"] == sname]
        for row_idx, (mcol, ylabel) in enumerate(metric_rows):
            ax = axes[row_idx, col_idx]
            for alg in ("decomposed_sa", "strongest", "hysteresis_ho", "reliability_greedy"):
                sub_a = sub_s[sub_s["algorithm"] == alg].sort_values("param_value")
                xv = sub_a["param_value"].to_numpy()
                ym = sub_a[f"{mcol}_mean"].to_numpy()
                yc = sub_a[f"{mcol}_ci95"].to_numpy()
                ax.plot(xv, ym, marker="o", linewidth=1.4, label=sub_a["display_name"].iloc[0])
                ax.fill_between(xv, ym - yc, ym + yc, alpha=0.12)
            if col_idx == 0:
                ax.set_ylabel(ylabel)
            if row_idx == 2:
                ax.set_xlabel(xlabel)
            if row_idx == 0:
                ax.set_title(xlabel)
    axes[0, 0].legend(fontsize=7.0)
    fig.suptitle("Sensitivity Sweeps: QLIWI vs. Strongest, Hysteresis, and Reliability Greedy (Mean ± 95% CI)")
    fig.tight_layout()
    generated_figs.extend(_save_fig(fig, out, "fig_07_sensitivity_sweeps"))

    # Fig 08: QAOA Study (p=1,2,3 cold vs warm + Noise vs p Heatmap)
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.6))
    sub9 = qaoa_study_sum[(qaoa_study_sum["instance"] == "U3_A3_9q") & (qaoa_study_sum["noise_mode"] == "ideal")]
    sub15 = qaoa_study_sum[(qaoa_study_sum["instance"] == "U3_A5_15q") & (qaoa_study_sum["noise_mode"] == "ideal")]
    series_list = [("9q (U=3,A=3)", sub9, "-")]
    if len(sub15) > 0:
        series_list.append(("15q (U=3,A=5)", sub15, "--"))
    for inst_lbl, sub_i, ls in series_list:
        for mode in ("cold", "warm"):
            s_m = sub_i[sub_i["init_mode"] == mode].sort_values("p")
            axes[0, 0].errorbar(
                s_m["p"],
                s_m["p_opt_mean"],
                yerr=s_m["p_opt_ci95"],
                marker="o",
                linestyle=ls,
                capsize=3,
                label=f"{inst_lbl} {mode}",
            )
            axes[0, 1].errorbar(
                s_m["p"],
                s_m["approx_ratio_mean"],
                yerr=s_m["approx_ratio_ci95"],
                marker="s",
                linestyle=ls,
                capsize=3,
                label=f"{inst_lbl} {mode}",
            )
    axes[0, 0].set_xticks([1, 2, 3])
    axes[0, 0].set_xlabel("QAOA Depth p")
    axes[0, 0].set_ylabel("Optimal Bitstring Prob P(opt)")
    axes[0, 0].set_title("Ideal QAOA P(opt): Cold vs. Warm Start")
    axes[0, 0].legend(fontsize=7.0)

    axes[0, 1].set_xticks([1, 2, 3])
    axes[0, 1].set_xlabel("QAOA Depth p")
    axes[0, 1].set_ylabel("Expected-Energy Approx. Ratio")
    axes[0, 1].set_title("Expected-Energy Approximation Ratio")

    # Heatmap: Depolarizing noise vs p (at readout=0.01, warm vs cold)
    for ax_h, imode, title_h in (
        (axes[1, 0], "cold", "P(opt) Heatmap (Cold Start, Readout=0.01)"),
        (axes[1, 1], "warm", "P(opt) Heatmap (Warm Start, Readout=0.01)"),
    ):
        hm_sub = qaoa_hm_sum[(qaoa_hm_sum["init_mode"] == imode) & (np.isclose(qaoa_hm_sum["readout_p"], 0.01))]
        piv = hm_sub.pivot(index="depolarizing_p", columns="p", values="p_opt_mean")
        im = ax_h.imshow(piv.to_numpy(), aspect="auto", cmap="viridis", origin="lower")
        ax_h.set_xticks(range(len(piv.columns)))
        ax_h.set_xticklabels([f"p={c}" for c in piv.columns])
        ax_h.set_yticks(range(len(piv.index)))
        ax_h.set_yticklabels([f"{y:.3f}" for y in piv.index])
        ax_h.set_ylabel("Depolarizing Noise p_dep")
        ax_h.set_title(title_h)
        for ri in range(piv.shape[0]):
            for ci in range(piv.shape[1]):
                ax_h.text(ci, ri, f"{piv.to_numpy()[ri, ci]:.2f}", ha="center", va="center", color="white", fontsize=8)
        fig.colorbar(im, ax=ax_h, fraction=0.046, pad=0.04)

    fig.suptitle(f"Qiskit Aer QAOA Study (<=15 Qubits, {qaoa_shots} Shots, Mean ± 95% CI)")
    fig.tight_layout()
    generated_figs.extend(_save_fig(fig, out, "fig_08_qaoa_study"))

    # Companion Fig 08b: Full depolarizing x readout noise heatmap at p=2 (cold vs warm)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    for ax_h, imode, title_h in (
        (axes[0], "cold", "P(opt) Grid (p=2, Cold Start)"),
        (axes[1], "warm", "P(opt) Grid (p=2, Warm Start)"),
    ):
        hm_sub = qaoa_hm_sum[(qaoa_hm_sum["init_mode"] == imode) & (qaoa_hm_sum["p"] == 2)]
        piv = hm_sub.pivot(index="depolarizing_p", columns="readout_p", values="p_opt_mean")
        im = ax_h.imshow(piv.to_numpy(), aspect="auto", cmap="viridis", origin="lower")
        ax_h.set_xticks(range(len(piv.columns)))
        ax_h.set_xticklabels([f"{c:.2f}" for c in piv.columns])
        ax_h.set_yticks(range(len(piv.index)))
        ax_h.set_yticklabels([f"{y:.3f}" for y in piv.index])
        ax_h.set_xlabel("Readout Error p_ro")
        ax_h.set_ylabel("Depolarizing Error p_dep")
        ax_h.set_title(title_h)
        for ri in range(piv.shape[0]):
            for ci in range(piv.shape[1]):
                ax_h.text(ci, ri, f"{piv.to_numpy()[ri, ci]:.2f}", ha="center", va="center", color="white", fontsize=7.5)
        fig.colorbar(im, ax=ax_h, fraction=0.046, pad=0.04)
    fig.tight_layout()
    generated_figs.extend(_save_fig(fig, out, "fig_08b_qaoa_noise_grid"))

    # Fig 09: Qualitative Time-Series Figure
    fig = plt.figure(figsize=(12.2, 6.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1.35])
    ax_map = fig.add_subplot(gs[:, 0])
    lifi_aps = cfg_ts.channel.get_lifi_positions()
    wifi_ap = cfg_ts.channel.get_wifi_position()
    ax_map.scatter(lifi_aps[:, 0], lifi_aps[:, 1], marker="^", s=110, c="tab:blue", label="Li-Fi APs")
    ax_map.scatter([wifi_ap[0]], [wifi_ap[1]], marker="s", s=120, c="tab:red", label="Wi-Fi AP")
    ax_map.axvline(cfg_ts.channel.room_size / 2.0, color="gray", linestyle="--", linewidth=0.9)
    ax_map.axhline(cfg_ts.channel.room_size / 2.0, color="gray", linestyle="--", linewidth=0.9)
    for u in range(U_ts):
        ax_map.plot(tr_qlw["positions"][:, u, 0], tr_qlw["positions"][:, u, 1], linewidth=1.3, label=f"UE {u}")
    ax_map.set_xlim(0, cfg_ts.channel.room_size)
    ax_map.set_ylim(0, cfg_ts.channel.room_size)
    ax_map.set_xlabel("x (m)")
    ax_map.set_ylabel("y (m)")
    ax_map.set_title(f"Room Map & RWP Trajectories (Seed {base_seed})")
    ax_map.legend(loc="upper right", fontsize=6.5, ncol=2)

    ax_ap = fig.add_subplot(gs[0, 1])
    t_ax = np.arange(T_ts)
    for u_show in (0, 1, 2):
        ax_ap.step(t_ax, tr_str["assign_hist"][:, u_show] + 0.12 * u_show, where="post", linestyle="--", alpha=0.75, label=f"UE{u_show} Strongest")
        ax_ap.step(t_ax, tr_qlw["assign_hist"][:, u_show] + 0.12 * u_show, where="post", linewidth=1.6, label=f"UE{u_show} QLIWI")
    ax_ap.set_yticks(range(5))
    ax_ap.set_yticklabels(["LiFi0", "LiFi1", "LiFi2", "LiFi3", "WiFi"])
    ax_ap.set_ylabel("Serving AP")
    ax_ap.set_title("AP Association Timeline (Ping-Pong Suppression)")
    ax_ap.legend(fontsize=6.5, ncol=3)

    ax_blk = fig.add_subplot(gs[1, 1])
    ax_blk.step(
        t_ax,
        tr_qlw["block_events"][:, u_focus, ap_focus],
        where="post",
        color="black",
        linewidth=1.2,
        label=f"True Blockage (UE{u_focus}-LiFi{ap_focus})",
    )
    ax_blk.plot(
        t_ax,
        tr_qlw["pb_est_hist"][:, u_focus, ap_focus],
        color="tab:orange",
        linewidth=1.6,
        label="LSTM Predicted P(block)",
    )
    ax_blk.set_xlabel("Time Slot t")
    ax_blk.set_ylabel("Blockage Event / Prob")
    ax_blk.set_title("Physical Blockage Events vs. Causal LSTM Prediction")
    ax_blk.legend(fontsize=7.5)
    fig.tight_layout()
    generated_figs.extend(_save_fig(fig, out, "fig_09_qualitative_timeseries"))

    # Fig 10: Handover Interruption Latency View
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    lat_df = main_sum.sort_values("interruption_time_ms_mean")
    xl = np.arange(len(lat_df))
    v_ms = lat_df["vertical_handovers_mean"].to_numpy() * cfg.refine.vertical_handover_ms
    h_ms = lat_df["horizontal_handovers_mean"].to_numpy() * cfg.refine.horizontal_handover_ms
    ax.bar(xl, v_ms, label=f"Vertical HO ({cfg.refine.vertical_handover_ms:.0f} ms/HO)", color="tab:red", alpha=0.85)
    ax.bar(
        xl,
        h_ms,
        bottom=v_ms,
        yerr=lat_df["interruption_time_ms_ci95"].to_numpy(),
        capsize=3,
        label=f"Horizontal HO ({cfg.refine.horizontal_handover_ms:.0f} ms/HO)",
        color="tab:blue",
        alpha=0.85,
    )
    ax.set_xticks(xl)
    ax.set_xticklabels(lat_df["display_name"], rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("Cumulative Interruption Time / Episode (ms)")
    ax.set_title(f"Handover Service Interruption Time ({num_seeds} Seeds, Mean ± 95% CI)")
    ax.legend()
    fig.tight_layout()
    generated_figs.extend(_save_fig(fig, out, "fig_10_handover_latency"))

    # ------------------ Part C: Programmatic Honest Reports ------------------
    _write_part_c_reports(
        out=out,
        cfg=cfg,
        num_seeds=num_seeds,
        rl_episodes=rl_episodes,
        split=split,
        pred_df=pred_df,
        pred_e2e_sum=pred_e2e_sum,
        main_sum=main_sum,
        lam_sum=lam_sum,
        abl_table_df=abl_table_df,
        scale_sum=scale_sum,
        qaoa_study_sum=qaoa_study_sum,
        qaoa_hm_sum=qaoa_hm_sum,
    )

    return {
        "output_dir": str(out),
        "figures": generated_figs,
        "csvs": sorted(str(p) for p in out.glob("*.csv")),
        "reports": [
            str(out / "headline_claims.md"),
            str(out / "limitations.md"),
            str(out / "slides_outline.md"),
            str(out / "config_dump.json"),
        ],
    }


def _write_part_c_reports(
    out: Path,
    cfg: ExperimentConfig,
    num_seeds: int,
    rl_episodes: int,
    split: Dict[str, Any],
    pred_df: pd.DataFrame,
    pred_e2e_sum: pd.DataFrame,
    main_sum: pd.DataFrame,
    lam_sum: pd.DataFrame,
    abl_table_df: pd.DataFrame,
    scale_sum: pd.DataFrame,
    qaoa_study_sum: pd.DataFrame,
    qaoa_hm_sum: pd.DataFrame,
) -> None:
    def row_of(df: pd.DataFrame, col: str, val: str) -> pd.Series:
        return df[df[col] == val].iloc[0]

    r_qlw = row_of(main_sum, "algorithm", "decomposed_sa")
    r_str = row_of(main_sum, "algorithm", "strongest")
    r_hys = row_of(main_sum, "algorithm", "hysteresis_ho")
    r_rel = row_of(main_sum, "algorithm", "reliability_greedy")
    r_ilp = row_of(main_sum, "algorithm", "ilp")
    r_pso = row_of(main_sum, "algorithm", "pso")
    r_ppo = row_of(main_sum, "algorithm", "ppo")

    r_lstm = row_of(pred_df, "predictor", "LSTM")
    r_log = row_of(pred_df, "predictor", "Logistic Regression")
    r_per = row_of(pred_df, "predictor", "Persistence")
    e2e_lstm = row_of(pred_e2e_sum, "predictor_name", "LSTM")
    e2e_per = row_of(pred_e2e_sum, "predictor_name", "Persistence")

    ab_nolstm = row_of(abl_table_df, "ablation", "w/o LSTM")
    ab_noho = row_of(abl_table_df, "ablation", "w/o handover term")
    ab_eq = row_of(abl_table_df, "ablation", "w/o refinement (equal alloc)")
    ab_nv = row_of(abl_table_df, "ablation", "naive allocation")

    max_u = int(scale_sum["num_users"].max())
    sc40_sa = scale_sum[(scale_sum["num_users"] == max_u) & (scale_sum["algorithm"] == "sa")].iloc[0]
    sc40_dec = scale_sum[(scale_sum["num_users"] == max_u) & (scale_sum["algorithm"] == "decomposed_sa")].iloc[0]
    sc40_ilp = scale_sum[(scale_sum["num_users"] == max_u) & (scale_sum["algorithm"] == "ilp")].iloc[0]

    # Check whether Decomposed SA crosses Full SA runtime at any U
    crossover_u = None
    for u_val in sorted(scale_sum["num_users"].unique()):
        rt_s = float(scale_sum[(scale_sum["num_users"] == u_val) & (scale_sum["algorithm"] == "sa")]["mean_runtime_ms_mean"].iloc[0])
        rt_d = float(scale_sum[(scale_sum["num_users"] == u_val) & (scale_sum["algorithm"] == "decomposed_sa")]["mean_runtime_ms_mean"].iloc[0])
        if rt_d < rt_s:
            crossover_u = int(u_val)
            break

    q9_p1_cold = qaoa_study_sum[(qaoa_study_sum["instance"] == "U3_A3_9q") & (qaoa_study_sum["p"] == 1) & (qaoa_study_sum["init_mode"] == "cold") & (qaoa_study_sum["noise_mode"] == "ideal")].iloc[0]
    q9_p3_warm = qaoa_study_sum[(qaoa_study_sum["instance"] == "U3_A3_9q") & (qaoa_study_sum["p"] == 3) & (qaoa_study_sum["init_mode"] == "warm") & (qaoa_study_sum["noise_mode"] == "ideal")].iloc[0]
    q9_noisy_sub = qaoa_study_sum[(qaoa_study_sum["instance"] == "U3_A3_9q") & (qaoa_study_sum["p"] == 2) & (qaoa_study_sum["init_mode"] == "warm") & (qaoa_study_sum["noise_mode"] != "ideal")]
    if len(q9_noisy_sub) > 0:
        q9_noisy = q9_noisy_sub.iloc[0]
    else:
        q9_noisy = qaoa_hm_sum[(qaoa_hm_sum["p"] == 2) & (qaoa_hm_sum["init_mode"] == "warm") & (np.isclose(qaoa_hm_sum["depolarizing_p"], 0.01)) & (np.isclose(qaoa_hm_sum["readout_p"], 0.02))].iloc[0]

    claims = [
        f"1. **Outage Reduction vs. Strongest-SINR:** Across {num_seeds} paired seeds ($U=8$), QLIWI achieves user-level outage probability `{r_qlw['outage_prob_mean']:.4f} ± {r_qlw['outage_prob_ci95']:.4f}` vs. `{r_str['outage_prob_mean']:.4f} ± {r_str['outage_prob_ci95']:.4f}` for `Strongest` (a `{100*(r_qlw['outage_prob_mean']-r_str['outage_prob_mean'])/max(r_str['outage_prob_mean'],1e-9):.1f}%` change), supported by `partB_01_main_comparison.csv` and `fig_01_main_comparison.png`.",
        f"2. **Handover & Ping-Pong Suppression vs. Greedy:** QLIWI reduces handover rate to `{r_qlw['handover_rate_mean']:.4f} ± {r_qlw['handover_rate_ci95']:.4f}` and ping-pong rate to `{r_qlw['ping_pong_rate_mean']:.4f} ± {r_qlw['ping_pong_rate_ci95']:.4f}` compared with `Reliability Greedy` (`{r_rel['handover_rate_mean']:.4f} ± {r_rel['handover_rate_ci95']:.4f}` handover, `{r_rel['ping_pong_rate_mean']:.4f} ± {r_rel['ping_pong_rate_ci95']:.4f}` ping-pong), supported by `partB_01_main_comparison.csv` and `fig_02_tradeoff_pareto.png`.",
        f"3. **Throughput vs. Outage Trade-off Against Baselines:** QLIWI achieves `{r_qlw['sum_throughput_mbps_mean']:.2f} ± {r_qlw['sum_throughput_mbps_ci95']:.2f} Mbps` sum throughput vs. `{r_rel['sum_throughput_mbps_mean']:.2f} ± {r_rel['sum_throughput_mbps_ci95']:.2f} Mbps` for `Reliability Greedy` and `{r_str['sum_throughput_mbps_mean']:.2f} ± {r_str['sum_throughput_mbps_ci95']:.2f} Mbps` for `Strongest`; QLIWI is slightly below `Strongest` on raw throughput and higher than `Reliability Greedy` on outage (`{r_qlw['outage_prob_mean']:.4f}` vs. `{r_rel['outage_prob_mean']:.4f}`) because `lam_h={cfg.qubo.lam_h}` penalizes handovers rather than chasing every transient AP switch, supported by `partB_01_main_comparison.csv`.",
        f"4. **Near-Exact QUBO Optimality & Zero Violations:** Zone-decomposed QLIWI attains `{r_qlw['opt_gap_pct_mean']:.3f}% ± {r_qlw['opt_gap_pct_ci95']:.3f}%` QUBO optimality gap relative to exact `OR-Tools ILP` (`{r_ilp['mean_qubo_energy_mean']:.3f}`) with `{r_qlw['constraint_violations_mean']:.1f}` constraint violations across all seeds, while randomly initialized `PSO` yields `{r_pso['opt_gap_pct_mean']:.3f}%` gap, supported by `partB_01_main_comparison.csv`.",
        f"5. **Causal LSTM vs. Baselines & Closed-Loop Behavior:** On `{split['test_episodes']}` held-out test episodes (`{split['train_episodes']}/{split['val_episodes']}/{split['test_episodes']}` train/val/test split), `LSTM` achieves ROC-AUC `{r_lstm['roc_auc']:.4f}` and Brier score `{r_lstm['brier_score']:.4f}` vs. `Logistic Regression` (AUC `{r_log['roc_auc']:.4f}`, Brier `{r_log['brier_score']:.4f}`) and `Persistence` (AUC `{r_per['roc_auc']:.4f}`, Brier `{r_per['brier_score']:.4f}`); in closed-loop QLIWI (`partB_04_end_to_end_outage.csv`), hard `{{0,1}}` `Persistence` yields lower outage (`{e2e_per['outage_prob_mean']:.4f}`) than soft-calibrated `LSTM` (`{e2e_lstm['outage_prob_mean']:.4f}`), while `LSTM` yields fewer handovers (`{e2e_lstm['handover_rate_mean']:.4f}` vs. `{e2e_per['handover_rate_mean']:.4f}`) and ping-pong events (`{e2e_lstm['ping_pong_rate_mean']:.4f}` vs. `{e2e_per['ping_pong_rate_mean']:.4f}`), supported by `partB_04_predictor_metrics.csv`, `partB_04_end_to_end_outage.csv`, and `fig_04_predictor_evaluation.png`.",
        f"6. **LSTM Impact in Closed-Loop Ablation:** Removing the LSTM predictor (`w/o LSTM`) changes outage by `{ab_nolstm['outage_prob_pct_vs_full']:+.1f}%` (`{ab_nolstm['outage_prob_mean']:.4f} ± {ab_nolstm['outage_prob_ci95']:.4f}`, paired Wilcoxon `p={ab_nolstm['outage_prob_wilcoxon_p']:.4g}`, Cohen's `d_z={ab_nolstm['outage_prob_cohens_dz']:.2f}`), supported by `partB_05_ablation_table.csv` and `fig_05_ablations.png`.",
        f"7. **Handover Penalty Ablation:** Removing `lam_h` (`w/o handover term`) increases handover rate by `{ab_noho['handover_rate_pct_vs_full']:+.1f}%` (`p={ab_noho['handover_rate_wilcoxon_p']:.4g}`, `d_z={ab_noho['handover_rate_cohens_dz']:.2f}`) and ping-pong rate by `{ab_noho['ping_pong_rate_pct_vs_full']:+.1f}%` (`p={ab_noho['ping_pong_rate_wilcoxon_p']:.4g}`), supported by `partB_05_ablation_table.csv` and `fig_03_lambda_h_pareto.png`.",
        f"8. **Convex Refinement vs. Equal-Share & Naive Allocation:** Replacing CVXPY refinement with equal-airtime/equal-power (`w/o refinement (equal alloc)`) shifts throughput by `{ab_eq['sum_throughput_mbps_pct_vs_full']:+.2f}%` (`p={ab_eq['sum_throughput_mbps_wilcoxon_p']:.4g}`), whereas `naive allocation` (wasting airtime on occluded links at nominal power) shifts throughput by `{ab_nv['sum_throughput_mbps_pct_vs_full']:+.2f}%` (`p={ab_nv['sum_throughput_mbps_wilcoxon_p']:.4g}`), supported by `partB_05_ablation_table.csv`.",
        f"9. **Scalability & Runtime Crossover Observation:** At `U={max_u}` (`{max_u * cfg.channel.num_aps}` qubits), `OR-Tools ILP` (`{sc40_ilp['mean_runtime_ms_mean']:.2f} ms`), `Full SA` (`{sc40_sa['mean_runtime_ms_mean']:.2f} ms`), and `Decomposed SA` (`{sc40_dec['mean_runtime_ms_mean']:.2f} ms`) all maintain `0.0` constraint violations (`{sc40_dec['opt_gap_pct_mean']:.3f}%` gap); " + (f"zone-decomposed SA crosses below Full SA runtime at `U={crossover_u}`." if crossover_u else f"with fixed per-zone sweeps=160, Decomposed SA does not cross below Full SA runtime up to `U={max_u}` because 4 zone + border sub-solves execute more total sweeps, though decomposition remains essential to keep QAOA subproblems within `<=10-15` qubits."),
        f"10. **QAOA Warm-Start & Noise Sensitivity:** On 9-qubit full-QUBO instances (`U=3, A=3`, `shots=1024`), warm-started `p=3` ideal QAOA achieves `P(opt)={q9_p3_warm['p_opt_mean']:.3f} ± {q9_p3_warm['p_opt_ci95']:.3f}` (approx. ratio `{q9_p3_warm['approx_ratio_mean']:.3f}`) vs. cold-start `p=1` (`P(opt)={q9_p1_cold['p_opt_mean']:.3f} ± {q9_p1_cold['p_opt_ci95']:.3f}`), dropping to `{q9_noisy['p_opt_mean']:.3f}` under `depolarizing=0.01, readout=0.02`, supported by `partB_08_qaoa_study.csv`, `partB_08_qaoa_heatmap.csv`, and `fig_08_qaoa_study.png`.",
    ]
    (out / "headline_claims.md").write_text(
        "# QLIWI Headline Claims (Verified 20-Seed Measurements)\n\n" + "\n\n".join(claims) + "\n",
        encoding="utf-8",
    )

    limitations = f"""# Limitations & Scope Statements

1. **Synthetic Data Only:** All mobility traces (Random Waypoint with AR(1) device tilt), indoor VLC/Wi-Fi channel realizations, and Gilbert–Elliott Markov blockage events are simulated synthetically rather than captured from physical hardware testbeds.
2. **Simulator-Only QAOA (No Real QPU Runs):** Quantum optimization results (`p=1..3`) are obtained using Qiskit Aer statevector and density-matrix noise simulations (`shots=1024`); no live superconducting or annealing QPU hardware runs were executed (`Ocean SA sampler (classical)` is a classical `dimod`/`dwave-samplers` solver).
3. **No Quantum Advantage Claimed:** Classical exact `OR-Tools ILP` (`~{r_ilp['mean_runtime_ms_mean']:.1f} ms` at `U=8`, `{sc40_ilp['mean_runtime_ms_mean']:.1f} ms` at `U=40`) and `Full SA` solve all tested problem sizes faster and to equal or better QUBO objective than simulated QAOA. QAOA is evaluated strictly for variational feasibility and noise behavior.
4. **Small Full-QUBO QAOA Instances:** Direct un-decomposed QAOA is evaluated on 9-qubit (`U=3, A=3`) and 15-qubit (`U=3, A=5`) instances (`<= 20` qubits) due to exponential simulation scaling ($2^n$ statevector / $4^n$ density matrix); larger `U` relies on room-zone decomposition.
5. **Baseline Strength & Honest Trade-offs:** `Strongest` achieves slightly higher raw sum throughput (`{r_str['sum_throughput_mbps_mean']:.2f} Mbps` vs. QLIWI `{r_qlw['sum_throughput_mbps_mean']:.2f} Mbps`, at `{r_str['outage_prob_mean']/max(r_qlw['outage_prob_mean'],1e-9):.2f}x` the outage), `Reliability Greedy` achieves lower user outage (`{r_rel['outage_prob_mean']:.4f}` vs. `{r_qlw['outage_prob_mean']:.4f}`, with `{r_rel['sum_throughput_mbps_mean']:.2f} Mbps` throughput and `{r_rel['ping_pong_rate_mean']:.4f}` ping-pong), `Persistence` achieves lower closed-loop outage (`{e2e_per['outage_prob_mean']:.4f}` vs. `LSTM` `{e2e_lstm['outage_prob_mean']:.4f}`) via hard blockage carryover, and `PPO` (trained `{rl_episodes}` episodes) collapses to a zero-handover all-Wi-Fi policy (`{r_ppo['sum_throughput_mbps_mean']:.2f} Mbps`); QLIWI occupies a tunable middle ground controlled by `lam_h`.
6. **Training Budgets:** `LSTM` (`{cfg.predictor.epochs}` epochs on `{split['train_episodes']}` train / `{split['val_episodes']}` val episodes) and `PPO`/`DQN` (`{rl_episodes}` simulated episodes) use fixed lightweight training budgets suited for CPU reproducibility; larger budgets or hyperparameter sweeps may further shift RL baselines.
"""
    (out / "limitations.md").write_text(limitations, encoding="utf-8")

    slides = """# 12-Slide Presentation Outline

1. **Title & Motivation — Hybrid LiFi/WiFi Reliability Challenge**
   - Indoor VLC physical capacity vs. FOV/tilt/ICI/blockage outages and vertical handover ping-pong.
2. **System Architecture & Channel Physics**
   - 3D Lambertian LOS VLC (tilt, concentrator, shot/thermal/ambient noise, ICI) + TGax 5 GHz Wi-Fi; RWP mobility (`qliwi/channel.py`, `qliwi/mobility.py`).
3. **Causal Blockage Prediction (LSTM vs. Baselines)**
   - Episode-level 12/4/4 split, 19 causal features; `fig_04_predictor_evaluation.png` + `partB_04_predictor_metrics.csv`.
4. **QUBO Formulation & Penalty Feasibility Guarantee**
   - Expected throughput, handover penalty $\\lambda_h$, load balancing $\\mu$, adaptive penalty bound $P_{\\text{pen}}$, and `OR-Tools` $O(UA)$ unary reformulation.
5. **Zone Decomposition & CVXPY Convex Refinement**
   - Room-zone sub-QUBOs + border re-optimization; proportional-fair perspective optimization (`-rel_entr`) respecting airtime, AP power, and $R_{\\min}$.
6. **Main Baseline Comparison (20 Paired Seeds)**
   - QLIWI vs. Strongest, Hysteresis HO (`0-6 dB`), Reliability Greedy, ILP, SA, PSO, GA, PPO, DQN, Ocean SA sampler; `fig_01_main_comparison.png` + `partB_01_main_comparison.csv`.
7. **Throughput–Outage–Handover Pareto Trade-offs**
   - 2D error-bar Pareto scatter & $\\lambda_h$ sweep; `fig_02_tradeoff_pareto.png` + `fig_03_lambda_h_pareto.png`.
8. **Component Ablation & Statistical Significance**
   - Paired Wilcoxon tests & effect sizes across LSTM, $\\lambda_h$, CVXPY refinement vs. equal/naive allocation, decomposition, and warm start; `fig_05_ablations.png` + `partB_05_ablation_table.csv`.
9. **Scalability ($U = 4$ to $40$, 20–200 Qubits)**
   - Log-scale runtime, throughput, outage, and optimality gap across ILP, SA, Decomposed SA, GA; `fig_06_scalability.png` + `partB_06_scalability.csv`.
10. **Environmental Sensitivity Sweeps & Qualitative Timeline**
    - Speed, crowd density, AP density, receiver noise (`fig_07_sensitivity_sweeps.png`) + single-seed trajectory & ping-pong suppression (`fig_09_qualitative_timeseries.png`).
11. **Qiskit Aer QAOA Study ($p=1\\text{--}3$, Noise Heatmap) & Handover Latency**
    - Cold vs. warm-start QAOA $P(\\text{opt})$, feasibility, approx. ratio, depth/2Q gates (`fig_08_qaoa_study.png`) + vertical/horizontal handover interruption (`fig_10_handover_latency.png`).
12. **Headline Conclusions, Honest Limitations & Future Work**
    - Synthesizes `headline_claims.md` and `limitations.md` (no quantum speedup claimed; classical ILP/SA fast, QAOA benchmarked on Aer).
"""
    (out / "slides_outline.md").write_text(slides, encoding="utf-8")
