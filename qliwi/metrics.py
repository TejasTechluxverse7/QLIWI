"""Network performance metrics, statistical CI aggregation, and paired hypothesis tests.

Metric Definitions:
  - Link-level blockage rate: fraction of (t, u, a) user-AP-slot links occluded (B[t,u,a] == 1).
  - User-level outage probability: fraction of (t, u) user-slots where the user's realized
    throughput on its assigned serving AP falls below `outage_threshold_mbps` (e.g., 2.0 Mbps).
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, Iterable, List, Sequence
import numpy as np
from scipy import stats

from .config import ChannelConfig, RefineConfig


@dataclass
class EpisodeMetrics:
    """Complete per-episode evaluation metrics required for IEEE evaluation."""

    algorithm: str
    seed: int
    sum_throughput_mbps: float       # Mean total network throughput per slot (Mbps)
    avg_throughput_mbps: float       # Mean per-user throughput per slot (Mbps)
    jains_fairness: float            # Jain's fairness index across user mean rates in [0, 1]
    outage_prob: float               # User-level outage: fraction of (t,u) with rate < R_min
    handover_rate: float             # Handovers per user per slot
    ping_pong_rate: float            # Ping-pong handovers (A->B->A within <=2 slots) per user per slot
    vertical_handovers: int          # Count of inter-RAT Li-Fi <-> Wi-Fi handovers in episode
    horizontal_handovers: int        # Count of intra-RAT Li-Fi <-> Li-Fi handovers in episode
    interruption_time_ms: float      # Cumulative handover service interruption time (ms)
    energy_j: float                  # Total episode network energy consumption (Joules)
    mean_power_w: float              # Mean network power consumption (Watts)
    mean_runtime_ms: float           # Mean solver (+ refinement) runtime per slot (ms)
    mean_qubo_energy: float          # Mean QUBO objective x^T Q x per slot
    constraint_violations: int       # Total raw QUBO constraint violations before repair

    def to_dict(self) -> Dict[str, float | int | str]:
        return asdict(self)


def jains_fairness_index(user_rates: np.ndarray) -> float:
    """Compute Jain's fairness index: (sum r_u)^2 / (U * sum r_u^2)."""
    r = np.asarray(user_rates, dtype=float)
    U = len(r)
    if U == 0:
        return 0.0
    s = float(np.sum(r))
    s2 = float(np.sum(r ** 2))
    if s2 <= 1e-12:
        return 0.0
    return float((s ** 2) / (U * s2))


def compute_handover_and_pingpong(
    assign_history: np.ndarray, ping_pong_window: int = 2
) -> tuple[float, float, int]:
    """Compute handover rate, ping-pong rate, and total handover count.

    Args:
        assign_history: (T, U) integer AP assignment trajectory.
        ping_pong_window: Max steps between leaving an AP and returning to it.
    """
    T, U = assign_history.shape
    if T <= 1 or U == 0:
        return 0.0, 0.0, 0

    ho_count = int(np.sum(assign_history[1:] != assign_history[:-1]))
    ho_rate = ho_count / float(U * (T - 1))

    pp_count = 0
    if T > 2:
        for t in range(2, T):
            for u in range(U):
                if assign_history[t, u] != assign_history[t - 1, u]:
                    start = max(0, t - ping_pong_window)
                    if np.any(assign_history[start : t - 1, u] == assign_history[t, u]):
                        pp_count += 1
        pp_rate = pp_count / float(U * (T - 2))
    else:
        pp_rate = 0.0

    return float(ho_rate), float(pp_rate), ho_count


def compute_handover_interruption_totals(
    assign_history: np.ndarray,
    wifi_ap_idx: int,
    vertical_ms: float = 50.0,
    horizontal_ms: float = 15.0,
) -> tuple[int, int, float]:
    """Count vertical (Li-Fi <-> Wi-Fi) and horizontal (Li-Fi <-> Li-Fi) handovers and total ms."""
    T, U = assign_history.shape
    if T <= 1 or U == 0:
        return 0, 0, 0.0
    prev_a = assign_history[:-1]
    curr_a = assign_history[1:]
    changed = prev_a != curr_a
    is_vert = changed & ((prev_a == wifi_ap_idx) | (curr_a == wifi_ap_idx))
    is_horiz = changed & (~is_vert)
    n_vert = int(np.sum(is_vert))
    n_horiz = int(np.sum(is_horiz))
    total_ms = float(n_vert * vertical_ms + n_horiz * horizontal_ms)
    return n_vert, n_horiz, total_ms


def compute_slot_energy_j(
    assign: np.ndarray,
    ap_powers_w: np.ndarray,
    handovers_in_slot: int,
    dt_s: float,
    chan_cfg: ChannelConfig,
    ref_cfg: RefineConfig,
) -> float:
    """Compute physical slot energy consumption (J) across APs, UEs, and handover signaling."""
    A = chan_cfg.num_aps
    p_total_w = 0.0

    for a in range(A):
        active = bool(np.any(assign == a))
        if a < A - 1:
            p_total_w += float(ap_powers_w[a]) if active else ref_cfg.idle_power_w
        else:
            p_total_w += (ref_cfg.wifi_active_power_w + float(ap_powers_w[a])) if active else 0.0

    n_wifi = int(np.sum(assign == A - 1))
    n_lifi = len(assign) - n_wifi
    p_total_w += n_lifi * ref_cfg.ue_lifi_rx_power_w + n_wifi * ref_cfg.ue_wifi_rx_power_w

    return float(p_total_w * dt_s + handovers_in_slot * ref_cfg.handover_energy_j)


def compute_episode_metrics(
    algorithm: str,
    seed: int,
    rate_history: np.ndarray,
    assign_history: np.ndarray,
    slot_energies_j: Sequence[float],
    slot_runtimes_s: Sequence[float],
    slot_qubo_energies: Sequence[float],
    slot_violations: Sequence[int],
    dt_s: float,
    outage_threshold_mbps: float = 2.0,
    wifi_ap_idx: int = 4,
    vertical_handover_ms: float = 50.0,
    horizontal_handover_ms: float = 15.0,
) -> EpisodeMetrics:
    """Aggregate per-slot traces into a complete EpisodeMetrics record."""
    T, _ = rate_history.shape
    sum_tp = float(np.mean(np.sum(rate_history, axis=1)))
    avg_tp = float(np.mean(rate_history))
    user_mean_rates = np.mean(rate_history, axis=0)
    fairness = jains_fairness_index(user_mean_rates)
    outage = float(np.mean(rate_history < outage_threshold_mbps))
    ho_rate, pp_rate, _ = compute_handover_and_pingpong(assign_history)
    n_vert, n_horiz, interr_ms = compute_handover_interruption_totals(
        assign_history,
        wifi_ap_idx=wifi_ap_idx,
        vertical_ms=vertical_handover_ms,
        horizontal_ms=horizontal_handover_ms,
    )
    total_e = float(np.sum(slot_energies_j))
    mean_pw = total_e / max(T * dt_s, 1e-9)

    return EpisodeMetrics(
        algorithm=algorithm,
        seed=seed,
        sum_throughput_mbps=sum_tp,
        avg_throughput_mbps=avg_tp,
        jains_fairness=fairness,
        outage_prob=outage,
        handover_rate=ho_rate,
        ping_pong_rate=pp_rate,
        vertical_handovers=n_vert,
        horizontal_handovers=n_horiz,
        interruption_time_ms=interr_ms,
        energy_j=total_e,
        mean_power_w=mean_pw,
        mean_runtime_ms=float(np.mean(slot_runtimes_s) * 1000.0),
        mean_qubo_energy=float(np.mean(slot_qubo_energies)),
        constraint_violations=int(np.sum(slot_violations)),
    )


def summarize_with_ci(values: Sequence[float], confidence: float = 0.95) -> Dict[str, float]:
    """Compute mean, std, and two-sided Student-t confidence interval half-width."""
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    if n == 0:
        return {"mean": 0.0, "std": 0.0, "ci95": 0.0, "n": 0}
    mean = float(np.mean(arr))
    if n == 1:
        return {"mean": mean, "std": 0.0, "ci95": 0.0, "n": 1}
    std = float(np.std(arr, ddof=1))
    t_crit = float(stats.t.ppf(0.5 + confidence / 2.0, df=n - 1))
    ci = t_crit * std / np.sqrt(n)
    return {"mean": mean, "std": std, "ci95": float(ci), "n": int(n)}


def paired_wilcoxon_with_effect(
    variant_vals: Sequence[float], baseline_vals: Sequence[float]
) -> Dict[str, float]:
    """Compute paired % change, Wilcoxon signed-rank p-value, Cohen's d_z, and rank-biserial r."""
    v = np.asarray(variant_vals, dtype=float)
    b = np.asarray(baseline_vals, dtype=float)
    diff = v - b
    b_mean = float(np.mean(b))
    pct_change = 0.0 if abs(b_mean) < 1e-12 else float(100.0 * np.mean(diff) / abs(b_mean))

    nz = diff[np.abs(diff) > 1e-12]
    if len(nz) == 0:
        return {
            "pct_change": pct_change,
            "wilcoxon_stat": 0.0,
            "p_value": 1.0,
            "cohens_dz": 0.0,
            "rank_biserial_r": 0.0,
        }

    res = stats.wilcoxon(nz, zero_method="wilcox", alternative="two-sided")
    stat = float(res.statistic)
    pval = float(res.pvalue)
    sd_diff = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
    cohens_dz = 0.0 if sd_diff < 1e-12 else float(np.mean(diff) / sd_diff)

    n_nz = len(nz)
    total_rank_sum = 0.5 * n_nz * (n_nz + 1)
    ranks = stats.rankdata(np.abs(nz))
    w_pos = float(np.sum(ranks[nz > 0]))
    w_neg = float(np.sum(ranks[nz < 0]))
    rank_biserial = float((w_pos - w_neg) / max(total_rank_sum, 1e-12))

    return {
        "pct_change": pct_change,
        "wilcoxon_stat": stat,
        "p_value": pval,
        "cohens_dz": cohens_dz,
        "rank_biserial_r": rank_biserial,
    }


def aggregate_records(
    records: Iterable[EpisodeMetrics], group_keys: Sequence[str] = ("algorithm",)
) -> List[Dict[str, object]]:
    """Aggregate EpisodeMetrics records by group keys with mean ± 95% CI for every numeric metric."""
    metric_fields = [
        "sum_throughput_mbps",
        "avg_throughput_mbps",
        "jains_fairness",
        "outage_prob",
        "handover_rate",
        "ping_pong_rate",
        "vertical_handovers",
        "horizontal_handovers",
        "interruption_time_ms",
        "energy_j",
        "mean_power_w",
        "mean_runtime_ms",
        "mean_qubo_energy",
        "constraint_violations",
    ]
    buckets: Dict[tuple, List[Dict[str, object]]] = {}
    for rec in records:
        d = rec.to_dict() if isinstance(rec, EpisodeMetrics) else dict(rec)
        key = tuple(d[k] for k in group_keys)
        buckets.setdefault(key, []).append(d)

    summary = []
    for key, rows in buckets.items():
        entry: Dict[str, object] = {k: v for k, v in zip(group_keys, key)}
        entry["num_seeds"] = len(rows)
        for mf in metric_fields:
            if mf not in rows[0]:
                continue
            st = summarize_with_ci([float(r[mf]) for r in rows])
            entry[f"{mf}_mean"] = st["mean"]
            entry[f"{mf}_std"] = st["std"]
            entry[f"{mf}_ci95"] = st["ci95"]
        summary.append(entry)
    return summary
