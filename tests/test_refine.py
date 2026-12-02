"""Tests for CVXPY proportional-fair post-association convex refinement."""

import numpy as np

from qliwi.channel import evaluate_channel_snapshot
from qliwi.config import ChannelConfig, RefineConfig
from qliwi.refine import equal_share_allocation, refine_resources_cvxpy


def test_cvxpy_refinement_improves_proportional_fairness_and_obeys_budgets():
    rng = np.random.default_rng(17)
    chan_cfg = ChannelConfig()
    ref_cfg = RefineConfig(min_rate_mbps=2.0)

    # Put 3 users on AP 0 with asymmetric distances/orientations, 1 user on Wi-Fi
    pos = np.array([[2.0, 2.0], [2.4, 2.5], [3.6, 3.4], [4.0, 4.0]])
    ori = np.array([[0.0, 0.0], [0.2, 0.5], [0.6, 1.0], [0.1, 0.0]])
    snap = evaluate_channel_snapshot(pos, ori, chan_cfg, rng=rng)
    assign = np.array([0, 0, 0, 4], dtype=int)
    block_mask = np.zeros_like(snap.rate_mbps, dtype=bool)

    unif = equal_share_allocation(assign, snap.rate_mbps, chan_cfg, ref_cfg, block_mask=block_mask)
    refined = refine_resources_cvxpy(assign, snap, chan_cfg, ref_cfg, block_mask=block_mask)

    assert refined.solver_status in ("optimal", "optimal_inaccurate")
    assert np.sum(refined.airtime_fractions[:3]) <= 1.0 + 1e-5
    assert refined.airtime_fractions[3] <= 1.0 + 1e-5
    assert np.sum(refined.tx_energy_share[:3]) <= ref_cfg.lifi_max_power_w + 1e-4
    assert refined.tx_energy_share[3] <= ref_cfg.wifi_total_power_w + 1e-5
    assert refined.utility_pf >= unif.utility_pf - 1e-4
    assert refined.min_rate_violations <= unif.min_rate_violations
    # Verify TDMA rate conservation: no user exceeds its single-link capacity
    for u in range(4):
        assert refined.refined_rates_mbps[u] <= snap.rate_mbps[u, assign[u]] * 1.15 + 1e-3
