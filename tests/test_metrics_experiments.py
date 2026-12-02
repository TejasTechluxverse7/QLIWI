"""Tests for metrics aggregation and end-to-end simulation pipeline."""

import numpy as np

from qliwi.config import ExperimentConfig, MobilityConfig, PredictorConfig
from qliwi.experiments import run_all_experiments, simulate_episode
from qliwi.metrics import (
    compute_handover_and_pingpong,
    compute_handover_interruption_totals,
    jains_fairness_index,
    paired_wilcoxon_with_effect,
    summarize_with_ci,
)
from qliwi.presentation import run_presentation_suite


def test_metrics_formulas():
    assert np.isclose(jains_fairness_index(np.array([10.0, 10.0, 10.0])), 1.0)
    assert np.isclose(jains_fairness_index(np.array([10.0, 0.0])), 0.5)

    # User 0 switches 0 -> 1 -> 0 (1 ping-pong in 2 handovers); User 1 stays at 2
    hist = np.array([[0, 2], [1, 2], [0, 2], [0, 2]], dtype=int)
    ho_rate, pp_rate, ho_cnt = compute_handover_and_pingpong(hist)
    assert ho_cnt == 2
    assert np.isclose(ho_rate, 2 / (2 * 3))
    assert np.isclose(pp_rate, 1 / (2 * 2))

    ci = summarize_with_ci([1.0, 2.0, 3.0, 4.0, 5.0])
    assert np.isclose(ci["mean"], 3.0)
    assert ci["ci95"] > 0.0

    nv, nh, ms = compute_handover_interruption_totals(hist, wifi_ap_idx=2, vertical_ms=50.0, horizontal_ms=15.0)
    assert nv == 0 and nh == 2 and np.isclose(ms, 30.0)
    w = paired_wilcoxon_with_effect([10.0, 12.0, 11.0, 13.0, 14.0], [8.0, 9.0, 9.0, 10.0, 11.0])
    assert w["p_value"] < 0.1 and w["pct_change"] > 0.0


def test_presentation_smoke_outputs(tmp_path):
    res = run_presentation_suite(
        output_dir=tmp_path,
        num_seeds=1,
        num_steps=10,
        lstm_epochs=2,
        rl_episodes=4,
        qaoa_shots=128,
        dataset_episodes=6,
        user_scale_vals=(4, 8),
        include_15q=False,
        include_noisy_cobyla=False,
        max_workers=1,
    )
    assert (tmp_path / "config_dump.json").exists()
    assert (tmp_path / "headline_claims.md").exists()
    assert (tmp_path / "limitations.md").exists()
    assert (tmp_path / "slides_outline.md").exists()
    assert (tmp_path / "partB_01_main_comparison.csv").exists()
    assert (tmp_path / "partB_05_ablation_table.csv").exists()
    assert (tmp_path / "partB_08_qaoa_heatmap.csv").exists()
    assert (tmp_path / "fig_08b_qaoa_noise_grid.png").exists()


def test_end_to_end_smoke_experiments(tmp_path):
    summary = run_all_experiments(
        output_dir=tmp_path,
        num_seeds=2,
        num_steps=10,
        lstm_epochs=3,
        rl_episodes=3,
        qaoa_steps=2,
        user_sweep_values=(4, 16, 40),
        sweep_points=2,
    )
    assert (tmp_path / "data" / "qliwi_dataset.npz").exists()
    assert (tmp_path / "checkpoints" / "lstm_blockage.pt").exists()
    assert (tmp_path / "results" / "baselines_summary.csv").exists()
    assert (tmp_path / "results" / "ablations_summary.csv").exists()
    assert len(summary["plots"]) == 10  # 5 figures x (png + pdf)
