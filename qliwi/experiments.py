"""Reproducible multi-seed benchmarks, parameter sweeps, ablations, and IEEE plots."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .channel import ChannelSnapshot, evaluate_channel_snapshot
from .config import ChannelConfig, ExperimentConfig, MobilityConfig, PredictorConfig, QuboConfig, RefineConfig
from .dataset import (
    DatasetBundle,
    build_step_pair_features,
    generate_dataset,
    get_all_ap_positions,
    step_blockage_markov,
)
from .metrics import (
    EpisodeMetrics,
    aggregate_records,
    compute_episode_metrics,
    compute_slot_energy_j,
)
from .mobility import MobilityTrace, RandomWaypointMobility
from .predictor import (
    BlockagePredictor,
    EvaluationMetrics,
    LogisticBlockagePredictor,
    PersistencePredictor,
    train_blockage_predictor,
)
from .qubo import assign_to_binary, build_qubo, tune_penalty_weights
from .refine import equal_share_allocation, naive_allocation, refine_resources_cvxpy
from .solvers import (
    DQNAssociator,
    HysteresisHandoverPolicy,
    PPOAssociator,
    SolverResult,
    solve_brute,
    solve_dwave,
    solve_ga,
    solve_ilp,
    solve_pso,
    solve_qaoa,
    solve_rl,
    solve_sa,
    solve_strongest_signal,
    solve_zone_decomposed,
)


def configure_ieee_plot_style() -> None:
    """Apply clean IEEE-ready publication figure aesthetics."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 7.5,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.dpi": 150,
            "savefig.dpi": 300,
        }
    )


def generate_scenario_rollout(
    cfg: ExperimentConfig, seed: int
) -> Tuple[MobilityTrace, List[ChannelSnapshot], np.ndarray]:
    """Pre-generate exact mobility, channel snapshots, and blockage realizations for `seed`."""
    mob_rng = np.random.default_rng(seed)
    env_rng = np.random.default_rng(seed + 50_000)
    trace = RandomWaypointMobility(cfg.mobility, cfg.channel, rng=mob_rng).simulate(
        cfg.mobility.num_steps
    )
    T, U, _ = trace.positions.shape
    A = cfg.channel.num_aps
    snaps: List[ChannelSnapshot] = []
    block_events = np.zeros((T, U, A), dtype=np.uint8)
    prev_block = None
    shadow_db = env_rng.normal(0.0, cfg.channel.wifi_shadowing_std_db, size=U)

    for t in range(T):
        if cfg.channel.wifi_shadowing_std_db > 0.0:
            shadow_db = 0.85 * shadow_db + np.sqrt(1.0 - 0.85 ** 2) * env_rng.normal(
                0.0, cfg.channel.wifi_shadowing_std_db, size=U
            )
        snap = evaluate_channel_snapshot(
            trace.positions[t],
            trace.orientations[t],
            cfg.channel,
            crowd_density=cfg.crowd_density,
            shadowing_db=shadow_db,
            rng=env_rng,
        )
        b_t = step_blockage_markov(prev_block, snap.block_prob, cfg.channel.block_persistence, env_rng)
        prev_block = b_t
        snaps.append(snap)
        block_events[t] = b_t

    return trace, snaps, block_events


def simulate_episode(
    cfg: ExperimentConfig,
    algorithm: str,
    seed: int,
    scenario: Optional[Tuple[MobilityTrace, List[ChannelSnapshot], np.ndarray]] = None,
    predictor: Optional[BlockagePredictor | LogisticBlockagePredictor | PersistencePredictor] = None,
    rl_policy: Optional[PPOAssociator | DQNAssociator] = None,
    use_lstm: bool = True,
    use_handover_penalty: bool = True,
    use_warm_start: bool = True,
    use_decomposition: bool = False,
    use_refinement: bool = True,
    refinement_mode: Optional[str] = None,
    predictor_mode: Optional[str] = None,
    lam_h_override: Optional[float] = None,
    hysteresis_db: Optional[float] = None,
    ttt_slots: Optional[int] = None,
    qaoa_reps: Optional[int] = None,
    qaoa_depolarizing_p: Optional[float] = None,
    qaoa_readout_p: Optional[float] = None,
    qaoa_shots: int = 512,
    qaoa_maxiter: int = 25,
    adaptive_penalty: bool = True,
    return_trace: bool = False,
) -> EpisodeMetrics | Tuple[EpisodeMetrics, Dict[str, Any]]:
    """Run a single closed-loop multi-slot simulation for `algorithm` on `seed`."""
    if scenario is None:
        trace, snaps, block_events = generate_scenario_rollout(cfg, seed)
    else:
        trace, snaps, block_events = scenario

    T, U, _ = trace.positions.shape
    A = cfg.channel.num_aps
    ap_pos = get_all_ap_positions(cfg.channel)
    window_k = getattr(predictor, "window_k", cfg.predictor.window_k) if predictor is not None else cfg.predictor.window_k

    rate_hist = np.zeros((T, U), dtype=float)
    assign_hist = np.zeros((T, U), dtype=int)
    pb_est_hist = np.zeros((T, U, A), dtype=float)
    slot_energies = np.zeros(T, dtype=float)
    slot_runtimes = np.zeros(T, dtype=float)
    slot_qubo_e = np.zeros(T, dtype=float)
    slot_viol = np.zeros(T, dtype=int)

    feat_history: List[np.ndarray] = []
    prev_assign: Optional[np.ndarray] = None

    if lam_h_override is not None:
        lam_h = float(lam_h_override)
    else:
        lam_h = cfg.qubo.lam_h if use_handover_penalty else 0.0

    ref_mode = refinement_mode if refinement_mode is not None else ("cvxpy" if use_refinement else "equal")
    pred_mode = predictor_mode if predictor_mode is not None else ("model" if use_lstm else "static")

    reps = qaoa_reps if qaoa_reps is not None else cfg.qubo.qaoa_reps
    dep_p = qaoa_depolarizing_p if qaoa_depolarizing_p is not None else cfg.qubo.qaoa_depolarizing_p
    ro_p = qaoa_readout_p if qaoa_readout_p is not None else cfg.qubo.qaoa_readout_p

    hys_policy = HysteresisHandoverPolicy(
        hysteresis_db=cfg.hysteresis_db if hysteresis_db is None else hysteresis_db,
        ttt_slots=cfg.ttt_slots if ttt_slots is None else ttt_slots,
    )

    for t in range(T):
        snap = snaps[t]
        R = snap.rate_mbps

        if pred_mode == "oracle":
            PB_est = block_events[t].astype(float)
        elif pred_mode == "none":
            PB_est = np.zeros((U, A), dtype=float)
        elif pred_mode == "persistence":
            if len(feat_history) >= 1:
                PB_est = PersistencePredictor(window_k).predict_pair_matrix(np.stack(feat_history[-1:], axis=0))
            else:
                PB_est = snap.block_prob
        elif pred_mode in ("model", "lstm", "logreg"):
            if predictor is not None and len(feat_history) >= window_k:
                win = np.stack(feat_history[-window_k:], axis=0)
                PB_est = predictor.predict_pair_matrix(win)
            else:
                PB_est = snap.block_prob
        else:
            # "static": instantaneous physical geometry prior without temporal learning
            PB_est = snap.block_prob

        pb_est_hist[t] = PB_est

        Q = build_qubo(
            R,
            PB_est,
            prev_assign,
            lam_h=lam_h,
            P_pen=cfg.qubo.p_pen,
            mu=cfg.qubo.mu_lifi,
            mu_w=cfg.qubo.mu_wifi,
            adaptive_penalty=adaptive_penalty,
        )

        init_x = (
            assign_to_binary(np.argmax(R * (1.0 - PB_est), axis=1), A)
            if use_warm_start
            else None
        )

        if algorithm == "strongest":
            res = solve_strongest_signal(R, PB_est, Q=Q, use_reliability=False)
        elif algorithm == "hysteresis_ho":
            res = hys_policy.step(snap.sinr_db, prev_assign, Q=Q)
        elif algorithm == "reliability_greedy":
            res = solve_strongest_signal(R, PB_est, Q=Q, use_reliability=True)
        elif algorithm == "brute":
            res = solve_brute(Q, U=U, A=A, R=R, PB=PB_est)
        elif algorithm == "sa":
            if use_decomposition:
                res = solve_zone_decomposed(
                    Q,
                    U=U,
                    A=A,
                    positions=trace.positions[t],
                    room_size=cfg.channel.room_size,
                    sub_solver="sa",
                    init=init_x,
                    seed=seed * 1000 + t,
                    R=R,
                    PB=PB_est,
                    sub_kwargs={"sweeps": cfg.qubo.sa_sweeps, "T0": cfg.qubo.sa_t0, "T1": cfg.qubo.sa_t1},
                )
            else:
                res = solve_sa(
                    Q,
                    U=U,
                    A=A,
                    sweeps=cfg.qubo.sa_sweeps,
                    T0=cfg.qubo.sa_t0,
                    T1=cfg.qubo.sa_t1,
                    init=init_x,
                    seed=seed * 1000 + t,
                    R=R,
                    PB=PB_est,
                )
        elif algorithm == "ga":
            res = solve_ga(
                Q, U=U, A=A, init=init_x, seed=seed * 1000 + t, R=R, PB=PB_est
            )
        elif algorithm == "pso":
            # Random initialization (init=None) so PSO searches independently of reliability_greedy
            res = solve_pso(
                Q, U=U, A=A, init=None, seed=seed * 1000 + t, R=R, PB=PB_est
            )
        elif algorithm == "ilp":
            res = solve_ilp(Q, U=U, A=A, time_limit_s=2.0, R=R, PB=PB_est)
        elif algorithm in ("dwave", "ocean_sa", "Ocean SA sampler (classical)"):
            res = solve_dwave(Q, U=U, A=A, num_reads=150, seed=seed * 1000 + t, R=R, PB=PB_est)
        elif algorithm in ("ppo", "dqn"):
            if rl_policy is None:
                raise ValueError(f"rl_policy must be provided for algorithm='{algorithm}'")
            res = solve_rl(R, PB_est, prev_assign, rl_policy, Q=Q)
        elif algorithm == "qaoa":
            qaoa_kw = {
                "reps": reps,
                "maxiter": qaoa_maxiter,
                "shots": qaoa_shots,
                "depolarizing_p": dep_p,
                "readout_p": ro_p,
            }
            if use_decomposition or U * A > 10:
                max_u_q = 1 if dep_p > 0.0 else max(1, 10 // A)
                res = solve_zone_decomposed(
                    Q,
                    U=U,
                    A=A,
                    positions=trace.positions[t],
                    room_size=cfg.channel.room_size,
                    sub_solver="qaoa",
                    max_sub_users=max_u_q,
                    init=init_x,
                    seed=seed * 1000 + t,
                    R=R,
                    PB=PB_est,
                    sub_kwargs=qaoa_kw,
                )
            else:
                res = solve_qaoa(
                    Q,
                    U=U,
                    A=A,
                    init=init_x,
                    seed=seed * 1000 + t,
                    R=R,
                    PB=PB_est,
                    **qaoa_kw,
                )
        elif algorithm == "decomposed_sa":
            res = solve_zone_decomposed(
                Q,
                U=U,
                A=A,
                positions=trace.positions[t],
                room_size=cfg.channel.room_size,
                sub_solver="sa",
                init=init_x,
                seed=seed * 1000 + t,
                R=R,
                PB=PB_est,
                sub_kwargs={"sweeps": cfg.qubo.sa_sweeps, "T0": cfg.qubo.sa_t0, "T1": cfg.qubo.sa_t1},
            )
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}")

        assign = res.assign
        b_real = block_events[t]
        if ref_mode == "cvxpy":
            ref = refine_resources_cvxpy(
                assign, snap, cfg.channel, cfg.refine, block_prob=PB_est, block_mask=b_real
            )
        elif ref_mode == "equal":
            ref = equal_share_allocation(
                assign, snap, cfg.channel, cfg.refine, block_mask=b_real
            )
        elif ref_mode == "naive":
            ref = naive_allocation(
                assign, snap.rate_mbps, cfg.channel, cfg.refine, block_mask=b_real
            )
        else:
            raise ValueError(f"Unknown refinement_mode: {ref_mode}")

        ho_t = np.zeros(U, dtype=np.uint8)
        ho_count = 0
        if prev_assign is not None:
            ho_t = (assign != prev_assign).astype(np.uint8)
            ho_count = int(np.sum(ho_t))

        rate_hist[t] = ref.refined_rates_mbps
        assign_hist[t] = assign
        slot_energies[t] = compute_slot_energy_j(
            assign, ref.ap_powers_w, ho_count, trace.dt_s, cfg.channel, cfg.refine
        )
        slot_runtimes[t] = res.runtime_s
        slot_qubo_e[t] = res.repaired_energy
        slot_viol[t] = res.violations

        step_feat = build_step_pair_features(
            positions=trace.positions[t],
            velocities=trace.velocities[t],
            speeds=trace.speeds[t],
            orientations=trace.orientations[t],
            channel_gain=np.hstack([snap.lifi_gain, snap.wifi_gain[:, None]]),
            sinr_db=snap.sinr_db,
            rate_mbps=snap.rate_mbps,
            blockage_events=b_real,
            associations=assign,
            handover_events=ho_t,
            ap_positions=ap_pos,
            room_size=cfg.channel.room_size,
        )
        feat_history.append(step_feat)
        prev_assign = assign

    display_alg = "Ocean SA sampler (classical)" if algorithm == "dwave" else algorithm
    metrics = compute_episode_metrics(
        algorithm=display_alg,
        seed=seed,
        rate_history=rate_hist,
        assign_history=assign_hist,
        slot_energies_j=slot_energies,
        slot_runtimes_s=slot_runtimes,
        slot_qubo_energies=slot_qubo_e,
        slot_violations=slot_viol,
        dt_s=trace.dt_s,
        outage_threshold_mbps=cfg.outage_threshold_mbps,
        wifi_ap_idx=A - 1,
        vertical_handover_ms=cfg.refine.vertical_handover_ms,
        horizontal_handover_ms=cfg.refine.horizontal_handover_ms,
    )
    if return_trace:
        return metrics, {
            "positions": trace.positions,
            "assign_hist": assign_hist,
            "rate_hist": rate_hist,
            "block_events": block_events,
            "pb_est_hist": pb_est_hist,
        }
    return metrics


def _save_table(rows: Sequence[Dict[str, Any]], csv_path: Path) -> pd.DataFrame:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(list(rows))
    df.to_csv(csv_path, index=False)
    return df


def _worker_init() -> None:
    """Keep BLAS/OpenMP/PyTorch single-threaded per worker process on Windows."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)


def _eval_seed_bundle(task: Tuple[Any, ...]) -> Dict[str, Any]:
    """Top-level picklable worker executing all scenario simulations for one random seed."""
    (
        s,
        cfg,
        ckpt_path,
        ppo_path,
        dqn_path,
        baseline_algos,
        user_sweep_values,
        sweep_specs_desc,
        qaoa_steps,
    ) = task
    torch.set_num_threads(1)

    predictor = BlockagePredictor.load(ckpt_path) if ckpt_path is not None else None
    ppo = None
    if ppo_path is not None:
        ppo = PPOAssociator(num_aps=cfg.channel.num_aps, lam_h=cfg.qubo.lam_h)
        ppo.net.load_state_dict(torch.load(ppo_path, map_location="cpu", weights_only=True))
        ppo.net.eval()
    dqn = None
    if dqn_path is not None:
        dqn = DQNAssociator(num_aps=cfg.channel.num_aps, lam_h=cfg.qubo.lam_h)
        dqn.qnet.load_state_dict(torch.load(dqn_path, map_location="cpu", weights_only=True))
        dqn.qnet.eval()

    sc = generate_scenario_rollout(cfg, s)

    # Baselines
    baseline_records: List[EpisodeMetrics] = []
    for alg in baseline_algos:
        pol = ppo if alg == "ppo" else (dqn if alg == "dqn" else None)
        rec = simulate_episode(
            cfg,
            alg,
            s,
            scenario=sc,
            predictor=predictor,
            rl_policy=pol,
            use_decomposition=(alg == "decomposed_sa"),
        )
        baseline_records.append(rec)

    # User sweep
    user_records: List[Dict[str, Any]] = []
    for u_val in user_sweep_values:
        cfg_u = replace(cfg, mobility=replace(cfg.mobility, num_users=u_val))
        sc_u = generate_scenario_rollout(cfg_u, s)
        for alg in ("strongest", "ilp", "ppo", "sa", "decomposed_sa"):
            rec = simulate_episode(
                cfg_u,
                alg,
                s,
                scenario=sc_u,
                predictor=predictor,
                rl_policy=ppo if alg == "ppo" else None,
                use_decomposition=(alg == "decomposed_sa"),
            )
            d = rec.to_dict()
            d["num_users"] = u_val
            user_records.append(d)

    # Channel & mobility sweeps
    sweep_rows: Dict[str, List[Dict[str, Any]]] = {name: [] for name, _ in sweep_specs_desc}
    for sweep_name, vals in sweep_specs_desc:
        for val in vals:
            if sweep_name == "ap_count":
                cfg_v = replace(cfg, channel=replace(cfg.channel, lifi_grid_side=val))
                param_val = cfg_v.channel.num_aps
            elif sweep_name == "speed_mps":
                cfg_v = replace(
                    cfg,
                    mobility=replace(cfg.mobility, min_speed_mps=0.5 * val, max_speed_mps=1.5 * val),
                )
                param_val = val
            elif sweep_name == "crowd_density":
                cfg_v = replace(cfg, crowd_density=val)
                param_val = val
            elif sweep_name == "noise_scale":
                cfg_v = replace(cfg, channel=replace(cfg.channel, noise_scale=val))
                param_val = val
            else:
                raise ValueError(sweep_name)

            sc_v = generate_scenario_rollout(cfg_v, s)
            for alg in ("strongest", "sa", "decomposed_sa"):
                rec = simulate_episode(
                    cfg_v,
                    alg,
                    s,
                    scenario=sc_v,
                    predictor=predictor,
                    use_decomposition=(alg == "decomposed_sa"),
                )
                d = rec.to_dict()
                d[sweep_name] = param_val
                sweep_rows[sweep_name].append(d)

    # QAOA & decomposition sweep (U=4)
    cfg_qaoa = replace(
        cfg,
        mobility=replace(cfg.mobility, num_users=4, num_steps=max(qaoa_steps, 3)),
        predictor=replace(cfg.predictor, window_k=min(4, max(2, qaoa_steps - 1))),
    )
    sc_q = generate_scenario_rollout(cfg_qaoa, s)
    qaoa_rows: List[Dict[str, Any]] = []
    for alg_ref in ("brute", "sa", "decomposed_sa"):
        rec_r = simulate_episode(
            cfg_qaoa,
            alg_ref,
            s,
            scenario=sc_q,
            use_lstm=False,
            use_decomposition=(alg_ref == "decomposed_sa"),
        )
        d = rec_r.to_dict()
        d["variant"] = alg_ref
        d["qaoa_reps"] = 0
        d["noise_level"] = "none"
        qaoa_rows.append(d)

    qaoa_configs = [
        ("qaoa_p1_ideal", 1, 0.0, 0.0),
        ("qaoa_p2_ideal", 2, 0.0, 0.0),
        ("qaoa_p3_ideal", 3, 0.0, 0.0),
        ("qaoa_p2_noisy", 2, 0.01, 0.02),
    ]
    for label, p_depth, dep_p, ro_p in qaoa_configs:
        rec_q = simulate_episode(
            cfg_qaoa,
            "qaoa",
            s,
            scenario=sc_q,
            use_lstm=False,
            use_decomposition=True,
            qaoa_reps=p_depth,
            qaoa_depolarizing_p=dep_p,
            qaoa_readout_p=ro_p,
            qaoa_shots=256,
            qaoa_maxiter=18,
        )
        d = rec_q.to_dict()
        d["variant"] = label
        d["qaoa_reps"] = p_depth
        d["noise_level"] = "noisy" if dep_p > 0 else "ideal"
        qaoa_rows.append(d)

    # Ablations
    ablation_variants = [
        ("QLIWI (Full)", dict(use_lstm=True, use_handover_penalty=True, use_warm_start=True, use_decomposition=True, refinement_mode="cvxpy")),
        ("w/o LSTM Predictor", dict(use_lstm=False, use_handover_penalty=True, use_warm_start=True, use_decomposition=True, refinement_mode="cvxpy")),
        ("w/o Handover Penalty", dict(use_lstm=True, use_handover_penalty=False, use_warm_start=True, use_decomposition=True, refinement_mode="cvxpy")),
        ("w/o Warm Start", dict(use_lstm=True, use_handover_penalty=True, use_warm_start=False, use_decomposition=True, refinement_mode="cvxpy")),
        ("w/o Decomposition", dict(use_lstm=True, use_handover_penalty=True, use_warm_start=True, use_decomposition=False, refinement_mode="cvxpy")),
        ("w/o Refinement (Equal Alloc)", dict(use_lstm=True, use_handover_penalty=True, use_warm_start=True, use_decomposition=True, refinement_mode="equal")),
        ("Naive Allocation", dict(use_lstm=True, use_handover_penalty=True, use_warm_start=True, use_decomposition=True, refinement_mode="naive")),
    ]
    ablation_rows: List[Dict[str, Any]] = []
    for label, flags in ablation_variants:
        rec = simulate_episode(
            cfg,
            "sa",
            s,
            scenario=sc,
            predictor=predictor,
            **flags,
        )
        d = rec.to_dict()
        d["ablation"] = label
        ablation_rows.append(d)

    t_idx = min(10, cfg.mobility.num_steps - 1)
    pen_scenario = (sc[1][t_idx].rate_mbps, sc[1][t_idx].block_prob, None)

    return {
        "baseline_records": baseline_records,
        "user_records": user_records,
        "sweep_rows": sweep_rows,
        "qaoa_rows": qaoa_rows,
        "ablation_rows": ablation_rows,
        "pen_scenario": pen_scenario,
    }


def run_all_experiments(
    output_dir: str | Path = "artifacts",
    num_seeds: int = 20,
    num_steps: int = 25,
    lstm_epochs: int = 12,
    rl_episodes: int = 120,
    qaoa_steps: int = 3,
    base_seed: int = 100,
    user_sweep_values: Sequence[int] = (4, 8, 12, 16, 24, 32, 40),
    sweep_points: Optional[int] = None,
    max_workers: Optional[int] = None,
) -> Dict[str, Any]:
    """Execute dataset generation, LSTM training, all benchmarks, sweeps, ablations, and plots."""
    out = Path(output_dir)
    data_dir = out / "data"
    res_dir = out / "results"
    fig_dir = out / "figures"
    ckpt_dir = out / "checkpoints"
    for d in (data_dir, res_dir, fig_dir, ckpt_dir):
        d.mkdir(parents=True, exist_ok=True)

    cfg = ExperimentConfig(
        seed=base_seed,
        num_seeds=num_seeds,
        mobility=MobilityConfig(num_users=8, num_steps=num_steps),
        predictor=PredictorConfig(
            window_k=8,
            epochs=lstm_epochs,
            checkpoint_path=str(ckpt_dir / "lstm_blockage.pt"),
        ),
    )

    # 1. Generate dataset & train LSTM predictor
    ds_path = data_dir / "qliwi_dataset.npz"
    bundle = generate_dataset(cfg, num_episodes=15, base_seed=2000, save_path=ds_path)
    predictor, lstm_hist, lstm_metrics = train_blockage_predictor(
        bundle, cfg.predictor, seed=base_seed, save_checkpoint=True
    )

    # 2. Train PPO and DQN baselines
    ppo = PPOAssociator(num_aps=cfg.channel.num_aps, lam_h=cfg.qubo.lam_h)
    ppo.train_on_simulator(cfg, episodes=rl_episodes, steps_per_ep=25, seed=base_seed)
    dqn = DQNAssociator(num_aps=cfg.channel.num_aps, lam_h=cfg.qubo.lam_h)
    dqn.train_on_simulator(cfg, episodes=rl_episodes, steps_per_ep=25, seed=base_seed + 1)

    seeds = [base_seed + s for s in range(num_seeds)]
    baseline_algos = [
        "strongest",
        "hysteresis_ho",
        "reliability_greedy",
        "ga",
        "pso",
        "ilp",
        "dwave",
        "ppo",
        "dqn",
        "sa",
        "decomposed_sa",
    ]
    sweep_specs_desc = [
        ("ap_count", [2, 3, 4][:sweep_points]),
        ("speed_mps", [0.4, 1.0, 1.8, 2.6][:sweep_points]),
        ("crowd_density", [0.25, 0.75, 1.25, 1.75][:sweep_points]),
        ("noise_scale", [0.25, 1.0, 4.0, 10.0][:sweep_points]),
    ]

    ppo_path = str(ckpt_dir / "ppo_associator.pt")
    dqn_path = str(ckpt_dir / "dqn_associator.pt")
    torch.save({k: v.detach().cpu() for k, v in ppo.net.state_dict().items()}, ppo_path)
    torch.save({k: v.detach().cpu() for k, v in dqn.qnet.state_dict().items()}, dqn_path)

    tasks = [
        (
            s,
            cfg,
            str(ckpt_dir / "lstm_blockage.pt"),
            ppo_path,
            dqn_path,
            baseline_algos,
            list(user_sweep_values),
            sweep_specs_desc,
            qaoa_steps,
        )
        for s in seeds
    ]

    workers = max_workers if max_workers is not None else (min(4, os.cpu_count() or 1) if num_seeds >= 4 else 1)
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init) as ex:
            seed_outputs = list(ex.map(_eval_seed_bundle, tasks))
    else:
        seed_outputs = [_eval_seed_bundle(t) for t in tasks]

    baseline_records: List[EpisodeMetrics] = []
    user_records: List[Dict[str, Any]] = []
    sweep_rows_all: Dict[str, List[Dict[str, Any]]] = {name: [] for name, _ in sweep_specs_desc}
    qaoa_rows: List[Dict[str, Any]] = []
    ablation_rows: List[Dict[str, Any]] = []
    pen_scenarios = []

    for out_s in seed_outputs:
        baseline_records.extend(out_s["baseline_records"])
        user_records.extend(out_s["user_records"])
        for name in sweep_rows_all:
            sweep_rows_all[name].extend(out_s["sweep_rows"][name])
        qaoa_rows.extend(out_s["qaoa_rows"])
        ablation_rows.extend(out_s["ablation_rows"])
        if len(pen_scenarios) < 10:
            pen_scenarios.append(out_s["pen_scenario"])

    baseline_summary = aggregate_records(baseline_records, ("algorithm",))
    _save_table([r.to_dict() for r in baseline_records], res_dir / "baselines_raw.csv")
    _save_table(baseline_summary, res_dir / "baselines_summary.csv")

    user_summary = aggregate_records(user_records, ("num_users", "algorithm"))
    _save_table(user_records, res_dir / "sweep_users_raw.csv")
    _save_table(user_summary, res_dir / "sweep_users_summary.csv")

    sweep_tables: Dict[str, pd.DataFrame] = {}
    for sweep_name, rows in sweep_rows_all.items():
        summ = aggregate_records(rows, (sweep_name, "algorithm"))
        _save_table(rows, res_dir / f"sweep_{sweep_name}_raw.csv")
        sweep_tables[sweep_name] = _save_table(summ, res_dir / f"sweep_{sweep_name}_summary.csv")

    penalty_tuning = tune_penalty_weights(
        pen_scenarios,
        p_pen_grid=(1.5, 3.0, 6.0),
        mu_grid=(0.04, 0.08, 0.16),
        lam_h_grid=(0.15, 0.3, 0.5),
    )
    _save_table(penalty_tuning["records"], res_dir / "penalty_tuning.csv")

    qaoa_summary = aggregate_records(qaoa_rows, ("variant",))
    _save_table(qaoa_rows, res_dir / "qaoa_sweep_raw.csv")
    _save_table(qaoa_summary, res_dir / "qaoa_sweep_summary.csv")

    ablation_summary = aggregate_records(ablation_rows, ("ablation",))
    _save_table(ablation_rows, res_dir / "ablations_raw.csv")
    _save_table(ablation_summary, res_dir / "ablations_summary.csv")

    plot_paths = generate_all_plots(
        fig_dir=fig_dir,
        baseline_df=pd.DataFrame(baseline_summary),
        user_df=pd.DataFrame(user_summary),
        sweep_tables=sweep_tables,
        qaoa_df=pd.DataFrame(qaoa_summary),
        ablation_df=pd.DataFrame(ablation_summary),
        lstm_hist=lstm_hist,
        lstm_metrics=lstm_metrics,
    )

    return {
        "dataset_path": str(ds_path),
        "lstm_metrics": lstm_metrics.__dict__,
        "penalty_best": penalty_tuning["best_params"],
        "baseline_summary": baseline_summary,
        "ablation_summary": ablation_summary,
        "qaoa_summary": qaoa_summary,
        "plots": plot_paths,
    }


def _save_fig(fig: plt.Figure, fig_dir: Path, stem: str) -> List[str]:
    paths = []
    for ext in ("png", "pdf"):
        p = fig_dir / f"{stem}.{ext}"
        fig.savefig(p, bbox_inches="tight")
        paths.append(str(p))
    plt.close(fig)
    return paths


def generate_all_plots(
    fig_dir: Path,
    baseline_df: pd.DataFrame,
    user_df: pd.DataFrame,
    sweep_tables: Dict[str, pd.DataFrame],
    qaoa_df: pd.DataFrame,
    ablation_df: pd.DataFrame,
    lstm_hist: Dict[str, List[float]],
    lstm_metrics: EvaluationMetrics,
) -> List[str]:
    """Generate IEEE-grade matplotlib figures from actual experiment outputs."""
    configure_ieee_plot_style()
    saved: List[str] = []

    # Fig 1: Multi-panel baseline comparison
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.5))
    panels = [
        ("sum_throughput_mbps", "Network Throughput (Mbps)"),
        ("jains_fairness", "Jain's Fairness Index"),
        ("outage_prob", "Outage Probability"),
        ("handover_rate", "Handover Rate (1/user/slot)"),
        ("ping_pong_rate", "Ping-Pong Rate (1/user/slot)"),
        ("energy_j", "Episode Energy (J)"),
    ]
    algs = baseline_df["algorithm"].tolist()
    x = np.arange(len(algs))
    for ax, (col, ylabel) in zip(axes.flat, panels):
        means = baseline_df[f"{col}_mean"].to_numpy()
        ci95 = baseline_df[f"{col}_ci95"].to_numpy()
        ax.bar(x, means, yerr=ci95, capsize=3, alpha=0.88, edgecolor="black", linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(algs, rotation=35, ha="right")
        ax.set_ylabel(ylabel)
    fig.suptitle("Baseline Algorithm Comparison (Mean ± 95% CI)")
    fig.tight_layout()
    saved.extend(_save_fig(fig, fig_dir, "fig1_baseline_comparison"))

    # Fig 2: User scaling U = 4 .. 40
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6))
    for alg in user_df["algorithm"].unique():
        sub = user_df[user_df["algorithm"] == alg].sort_values("num_users")
        u = sub["num_users"].to_numpy()
        for ax, col, ylabel in zip(
            axes,
            ["sum_throughput_mbps", "jains_fairness", "mean_runtime_ms"],
            ["Network Throughput (Mbps)", "Jain's Fairness Index", "Solver Runtime / Slot (ms)"],
        ):
            m = sub[f"{col}_mean"].to_numpy()
            ci = sub[f"{col}_ci95"].to_numpy()
            ax.plot(u, m, marker="o", linewidth=1.6, label=alg)
            ax.fill_between(u, m - ci, m + ci, alpha=0.15)
            ax.set_xlabel("Number of Users (U)")
            ax.set_ylabel(ylabel)
    axes[2].set_yscale("log")
    axes[0].legend(frameon=True)
    fig.suptitle("Scalability Across User Counts U = 4 to 40 (Mean ± 95% CI)")
    fig.tight_layout()
    saved.extend(_save_fig(fig, fig_dir, "fig2_user_scaling"))

    # Fig 3: 2x2 Channel & mobility sweeps
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6.8))
    sweep_labels = {
        "ap_count": "Total AP Count (Li-Fi + Wi-Fi)",
        "speed_mps": "Mean User Speed Scale (m/s)",
        "crowd_density": "Blockage Crowd Density",
        "noise_scale": "Receiver Noise Multiplier",
    }
    for ax, (sname, xlabel) in zip(axes.flat, sweep_labels.items()):
        df_s = sweep_tables[sname]
        for alg in df_s["algorithm"].unique():
            sub = df_s[df_s["algorithm"] == alg].sort_values(sname)
            xv = sub[sname].to_numpy()
            m = sub["sum_throughput_mbps_mean"].to_numpy()
            ci = sub["sum_throughput_mbps_ci95"].to_numpy()
            ax.plot(xv, m, marker="s", linewidth=1.6, label=alg)
            ax.fill_between(xv, m - ci, m + ci, alpha=0.15)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Network Throughput (Mbps)")
        ax.legend(frameon=True)
    fig.suptitle("Sensitivity to AP Density, Speed, Blockage Density, and Noise (Mean ± 95% CI)")
    fig.tight_layout()
    saved.extend(_save_fig(fig, fig_dir, "fig3_channel_sweeps"))

    # Fig 4: QAOA depths (p=1..3) + Aer noise & Decomposition vs Exact
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.8))
    variants = qaoa_df["variant"].tolist()
    xq = np.arange(len(variants))
    axes[0].bar(
        xq,
        qaoa_df["mean_qubo_energy_mean"].to_numpy(),
        yerr=qaoa_df["mean_qubo_energy_ci95"].to_numpy(),
        capsize=3,
        edgecolor="black",
        linewidth=0.5,
    )
    axes[0].set_xticks(xq)
    axes[0].set_xticklabels(variants, rotation=30, ha="right")
    axes[0].set_ylabel("Mean QUBO Objective E(x)")
    axes[0].set_title("QUBO Energy: Exact, Decomposed, & QAOA")

    axes[1].bar(
        xq,
        qaoa_df["sum_throughput_mbps_mean"].to_numpy(),
        yerr=qaoa_df["sum_throughput_mbps_ci95"].to_numpy(),
        capsize=3,
        color="tab:orange",
        edgecolor="black",
        linewidth=0.5,
    )
    axes[1].set_xticks(xq)
    axes[1].set_xticklabels(variants, rotation=30, ha="right")
    axes[1].set_ylabel("Network Throughput (Mbps)")
    axes[1].set_title("Realized Throughput Across QAOA Depths & Noise")
    fig.tight_layout()
    saved.extend(_save_fig(fig, fig_dir, "fig4_qaoa_and_decomposition"))

    # Fig 5: Ablation study & LSTM training convergence
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8))
    abl_names = ablation_df["ablation"].tolist()
    xa = np.arange(len(abl_names))
    for ax, col, ylabel in zip(
        axes[:2],
        ["sum_throughput_mbps", "handover_rate"],
        ["Network Throughput (Mbps)", "Handover Rate (1/user/slot)"],
    ):
        ax.bar(
            xa,
            ablation_df[f"{col}_mean"].to_numpy(),
            yerr=ablation_df[f"{col}_ci95"].to_numpy(),
            capsize=3,
            edgecolor="black",
            linewidth=0.5,
        )
        ax.set_xticks(xa)
        ax.set_xticklabels(abl_names, rotation=30, ha="right")
        ax.set_ylabel(ylabel)
    ep = np.arange(1, len(lstm_hist["train_loss"]) + 1)
    axes[2].plot(ep, lstm_hist["train_loss"], label="Train BCE", marker="o", markersize=3)
    axes[2].plot(ep, lstm_hist["val_loss"], label="Val BCE", marker="s", markersize=3)
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("BCE Loss")
    axes[2].set_title(
        f"LSTM (AUC={lstm_metrics.roc_auc:.3f}, Brier={lstm_metrics.brier_score:.3f})"
    )
    axes[2].legend(frameon=True)
    fig.suptitle("Ablation Analysis & LSTM Blockage Predictor Training")
    fig.tight_layout()
    saved.extend(_save_fig(fig, fig_dir, "fig5_ablations_and_lstm"))

    return saved
