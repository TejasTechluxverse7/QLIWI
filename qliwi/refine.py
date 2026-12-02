"""CVXPY post-association convex resource refinement (joint time-slot & power)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import warnings
import cvxpy as cp
import numpy as np

from .channel import ChannelSnapshot
from .config import ChannelConfig, RefineConfig


@dataclass
class RefinementResult:
    """Output from CVXPY proportional-fair post-association optimization."""

    refined_rates_mbps: np.ndarray     # (U,) optimized user throughputs (Mbps)
    airtime_fractions: np.ndarray      # (U,) per-user AP time-slot shares tau_u in [0, 1]
    tx_energy_share: np.ndarray        # (U,) per-user average AP power allocation e_u = tau_u * p_u
    ap_powers_w: np.ndarray            # (A,) total AP average transmit power used (W)
    utility_pf: float                  # sum_u log(R_u + eps)
    min_rate_violations: int           # Number of users below min_rate_mbps
    solver_status: str


def naive_allocation(
    assign: np.ndarray,
    rate_matrix_mbps: np.ndarray,
    chan_cfg: ChannelConfig,
    ref_cfg: RefineConfig,
    block_mask: Optional[np.ndarray] = None,
) -> RefinementResult:
    """Legacy naive baseline: blind 1/n_a airtime split including blocked users at nominal power."""
    U, A = rate_matrix_mbps.shape
    tau = np.zeros(U, dtype=float)
    e_share = np.zeros(U, dtype=float)
    rates = np.zeros(U, dtype=float)
    ap_powers = np.zeros(A, dtype=float)

    for a in range(A):
        users_a = np.where(assign == a)[0]
        if len(users_a) == 0:
            ap_powers[a] = ref_cfg.idle_power_w if a < A - 1 else 0.0
            continue
        p_nom = chan_cfg.lifi_tx_power_w if a < A - 1 else ref_cfg.wifi_total_power_w
        ap_powers[a] = p_nom
        frac = 1.0 / len(users_a)
        for u in users_a:
            tau[u] = frac
            e_share[u] = frac * p_nom
            ok = True if block_mask is None else (not bool(block_mask[u, a]))
            rates[u] = frac * float(rate_matrix_mbps[u, a]) if ok else 0.0

    util = float(np.sum(np.log(rates + ref_cfg.eps)))
    viol = int(np.sum(rates < ref_cfg.min_rate_mbps - 1e-6))
    return RefinementResult(
        refined_rates_mbps=rates,
        airtime_fractions=tau,
        tx_energy_share=e_share,
        ap_powers_w=ap_powers,
        utility_pf=util,
        min_rate_violations=viol,
        solver_status="naive",
    )


def equal_share_allocation(
    assign: np.ndarray,
    snap_or_rates: ChannelSnapshot | np.ndarray,
    chan_cfg: ChannelConfig,
    ref_cfg: RefineConfig,
    block_mask: Optional[np.ndarray] = None,
) -> RefinementResult:
    """Reasonable equal-airtime + equal-power heuristic across active unblocked users per AP.

    Uses the same AP power budget as CVXPY (`lifi_max_power_w` / `wifi_total_power_w`)
    and skips blocked links when scheduling airtime, isolating the gain of CVXPY's
    non-uniform proportional-fair time-slot and power optimization.
    """
    if isinstance(snap_or_rates, ChannelSnapshot):
        rates_mat = snap_or_rates.rate_mbps
    else:
        rates_mat = np.asarray(snap_or_rates, dtype=float)

    U, A = rates_mat.shape
    tau = np.zeros(U, dtype=float)
    e_share = np.zeros(U, dtype=float)
    rates = np.zeros(U, dtype=float)
    ap_powers = np.zeros(A, dtype=float)

    for a in range(A):
        users_a = np.where(assign == a)[0]
        if len(users_a) == 0:
            ap_powers[a] = ref_cfg.idle_power_w if a < A - 1 else 0.0
            continue

        p_budget = ref_cfg.lifi_max_power_w if a < A - 1 else ref_cfg.wifi_total_power_w
        p_nom = chan_cfg.lifi_tx_power_w if a < A - 1 else ref_cfg.wifi_total_power_w
        active = [
            u
            for u in users_a
            if (block_mask is None or not bool(block_mask[u, a])) and float(rates_mat[u, a]) > 1e-9
        ]
        if len(active) == 0:
            ap_powers[a] = ref_cfg.lifi_min_power_w if a < A - 1 else 0.0
            continue

        ap_powers[a] = p_budget
        frac = 1.0 / len(active)
        bw = (
            0.5 * chan_cfg.lifi_bandwidth_hz / 1e6
            if a < A - 1
            else chan_cfg.wifi_mac_efficiency * (chan_cfg.wifi_bandwidth_hz / 1e6)
        )
        for u in active:
            tau[u] = frac
            e_share[u] = frac * p_budget
            r_full = float(rates_mat[u, a])
            eff_sinr = 2.0 ** (r_full / max(bw, 1e-6)) - 1.0
            alpha_u = eff_sinr / max(p_nom, 1e-9)
            rates[u] = frac * bw * np.log2(1.0 + alpha_u * p_budget)

    util = float(np.sum(np.log(rates + ref_cfg.eps)))
    viol = int(np.sum(rates < ref_cfg.min_rate_mbps - 1e-6))
    return RefinementResult(
        refined_rates_mbps=rates,
        airtime_fractions=tau,
        tx_energy_share=e_share,
        ap_powers_w=ap_powers,
        utility_pf=util,
        min_rate_violations=viol,
        solver_status="equal_heuristic",
    )


def refine_resources_cvxpy(
    assign: np.ndarray,
    snap: ChannelSnapshot,
    chan_cfg: ChannelConfig,
    ref_cfg: RefineConfig,
    block_prob: Optional[np.ndarray] = None,
    block_mask: Optional[np.ndarray] = None,
) -> RefinementResult:
    """Optimize per-user time-slot fractions and AP power allocation via CVXPY.

    Maximizes proportional-fair utility:
        sum_u log(R_u + eps) - M * sum_u slack_u
    where user rate uses the concave perspective of Shannon/DCO-OFDM capacity:
        R_u(tau_u, e_u) = (B_eff_u / ln 2) * (-rel_entr(tau_u, tau_u + alpha_u * e_u))
    Subject to:
        sum_{u in U_a} tau_u <= 1          (bandwidth / time-slot budget per AP)
        sum_{u in U_a} e_u   <= P_max, a    (AP average power budget)
        e_u <= P_peak, a * tau_u            (instantaneous slot power limit)
        R_u + slack_u >= R_min              (softened minimum QoS rate constraint)
    """
    U, A = snap.rate_mbps.shape
    pb = snap.block_prob if block_prob is None else block_prob

    alpha = np.zeros(U, dtype=float)
    bw_eff_mhz = np.zeros(U, dtype=float)
    p_nom_u = np.zeros(U, dtype=float)
    p_max_u = np.zeros(U, dtype=float)

    for u in range(U):
        a = int(assign[u])
        rel_factor = (
            1.0
            if (block_mask is not None or block_prob is None)
            else max(0.05, 1.0 - float(pb[u, a]))
        )
        if block_mask is not None and bool(block_mask[u, a]):
            alpha[u] = 0.0
            bw_eff_mhz[u] = 1.0
            p_nom_u[u] = chan_cfg.lifi_tx_power_w if a < A - 1 else ref_cfg.wifi_total_power_w
            p_max_u[u] = ref_cfg.lifi_max_power_w if a < A - 1 else ref_cfg.wifi_total_power_w
            continue

        r_full = float(snap.rate_mbps[u, a])
        if a < A - 1:
            p_nom = chan_cfg.lifi_tx_power_w
            bw = 0.5 * chan_cfg.lifi_bandwidth_hz / 1e6
            p_max = ref_cfg.lifi_max_power_w
        else:
            p_nom = ref_cfg.wifi_total_power_w
            bw = chan_cfg.wifi_mac_efficiency * (chan_cfg.wifi_bandwidth_hz / 1e6)
            p_max = ref_cfg.wifi_total_power_w

        eff_sinr = (2.0 ** (r_full / max(bw, 1e-6)) - 1.0) * rel_factor
        alpha[u] = eff_sinr / max(p_nom, 1e-9)
        bw_eff_mhz[u] = bw
        p_nom_u[u] = p_nom
        p_max_u[u] = p_max

    tau_val = np.zeros(U, dtype=float)
    e_val = np.zeros(U, dtype=float)
    ap_powers = np.zeros(A, dtype=float)
    statuses: list[str] = []

    for a in range(A):
        users_a = np.where(assign == a)[0]
        if len(users_a) == 0:
            ap_powers[a] = ref_cfg.idle_power_w if a < A - 1 else 0.0
            continue

        p_ap_budget = ref_cfg.lifi_max_power_w if a < A - 1 else ref_cfg.wifi_total_power_w
        active_sub = [u for u in users_a if alpha[u] > 1e-12]
        if len(active_sub) == 0:
            ap_powers[a] = ref_cfg.lifi_min_power_w if a < A - 1 else 0.0
            continue

        if len(active_sub) == 1:
            u0 = active_sub[0]
            tau_val[u0] = 1.0
            e_val[u0] = min(p_ap_budget, p_max_u[u0])
            min_p = ref_cfg.lifi_min_power_w if a < A - 1 else 0.0
            ap_powers[a] = max(min_p, float(e_val[u0]))
            statuses.append("analytic")
            continue

        idx_sub = np.asarray(active_sub, dtype=int)
        m = len(idx_sub)
        tau_sub = cp.Variable(m, nonneg=True)
        e_sub = cp.Variable(m, nonneg=True)
        slack_sub = cp.Variable(m, nonneg=True)

        alpha_sub = alpha[idx_sub]
        bw_sub = bw_eff_mhz[idx_sub]
        pmax_sub = p_max_u[idx_sub]

        R_sub = cp.multiply(
            bw_sub / np.log(2.0),
            -cp.rel_entr(tau_sub, tau_sub + cp.multiply(alpha_sub, e_sub)),
        )
        constraints = [
            cp.sum(tau_sub) <= 1.0,
            cp.sum(e_sub) <= p_ap_budget,
            e_sub <= cp.multiply(pmax_sub, tau_sub),
            R_sub + slack_sub >= ref_cfg.min_rate_mbps,
        ]
        obj = cp.Maximize(cp.sum(cp.log(R_sub + ref_cfg.eps)) - 25.0 * cp.sum(slack_sub))
        prob = cp.Problem(obj, constraints)

        solved = False
        for solver in (cp.CLARABEL, cp.SCS):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    prob.solve(solver=solver)
                statuses.append(str(prob.status))
                if prob.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) and tau_sub.value is not None:
                    tau_val[idx_sub] = np.clip(np.asarray(tau_sub.value, dtype=float), 0.0, 1.0)
                    e_val[idx_sub] = np.clip(np.asarray(e_sub.value, dtype=float), 0.0, pmax_sub)
                    solved = True
                    break
            except Exception:
                continue

        if not solved:
            frac = 1.0 / m
            tau_val[idx_sub] = frac
            e_val[idx_sub] = frac * p_ap_budget

        min_p = ref_cfg.lifi_min_power_w if a < A - 1 else 0.0
        ap_powers[a] = max(min_p, float(np.sum(e_val[idx_sub])))

    # True TDMA-weighted achieved rate: tau_u * B_eff_u * log2(1 + alpha_u * e_u / tau_u)
    rates_out = np.zeros(U, dtype=float)
    for u in range(U):
        if alpha[u] > 1e-12 and tau_val[u] > 1e-9:
            rates_out[u] = tau_val[u] * bw_eff_mhz[u] * np.log2(1.0 + alpha[u] * e_val[u] / tau_val[u])

    status = (
        "optimal"
        if all(s in ("optimal", "analytic", "optimal_inaccurate") for s in statuses)
        else (statuses[0] if statuses else "analytic")
    )
    util = float(np.sum(np.log(rates_out + ref_cfg.eps)))
    viol = int(np.sum(rates_out < ref_cfg.min_rate_mbps - 1e-3))
    return RefinementResult(
        refined_rates_mbps=rates_out,
        airtime_fractions=tau_val,
        tx_energy_share=e_val,
        ap_powers_w=ap_powers,
        utility_pf=util,
        min_rate_violations=viol,
        solver_status=status,
    )
