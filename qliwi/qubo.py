"""QUBO formulation, constraint validation, Ising mapping, zone decomposition, and tuning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np


@dataclass
class QuboProblem:
    """Container holding a QUBO matrix and problem metadata."""

    Q: np.ndarray              # (U*A, U*A) symmetric QUBO matrix
    num_users: int
    num_aps: int
    offset: float = 0.0        # Constant offset so x^T Q x + offset matches exact objective
    R: Optional[np.ndarray] = None
    PB: Optional[np.ndarray] = None
    prev: Optional[np.ndarray] = None


@dataclass
class ConstraintReport:
    """Feasibility diagnostics for a binary QUBO solution vector x."""

    violations: int            # Number of users where sum_a x_{u,a} != 1
    unassigned_users: int
    multi_assigned_users: int
    is_feasible: bool


def build_qubo(
    R: np.ndarray,
    PB: np.ndarray,
    prev: Optional[np.ndarray] = None,
    lam_h: float = 0.3,
    P_pen: float = 3.0,
    mu: float = 0.08,
    mu_w: float = 0.02,
    fairness_weights: Optional[np.ndarray] = None,
    adaptive_penalty: bool = False,
    return_problem: bool = False,
) -> np.ndarray | QuboProblem:
    """Build symmetric QUBO matrix Q such that E(x) = x^T Q x.

    Preserves the starter `qliwi.py` formulation:
      - Reliability-weighted normalized expected throughput reward: -W[u,a] * x[u,a]
      - Handover penalty: +lam_h * x[u,a] for a != prev[u]
      - One-hot constraint penalty: P_pen * sum_u (sum_a x[u,a] - 1)^2
      - AP congestion / load-balancing penalty: sum_a mu_a * (sum_u x[u,a])^2

    Args:
        R: (U, A) achievable rate matrix (Mbps).
        PB: (U, A) blockage probability matrix in [0, 1] (ground-truth or LSTM-predicted).
        prev: (U,) previous AP assignment indices, or None on initial slot.
        lam_h: Handover penalty weight.
        P_pen: One-hot constraint penalty weight.
        mu: Li-Fi AP congestion penalty weight.
        mu_w: Wi-Fi AP congestion penalty weight.
        fairness_weights: Optional (U,) proportional-fair weights multiplying W[u, a].
        adaptive_penalty: If True, ensures P_pen exceeds the theoretical feasibility bound
            as U scales up (e.g., U=4..40).
        return_problem: If True, returns a QuboProblem dataclass including constant offset.
    """
    R_arr = np.asarray(R, dtype=float)
    PB_arr = np.clip(np.asarray(PB, dtype=float), 0.0, 1.0)
    U, A = R_arr.shape
    n = U * A

    W = R_arr * (1.0 - PB_arr)
    w_max = float(W.max())
    W = W / (w_max + 1e-9)
    if fairness_weights is not None:
        fw = np.asarray(fairness_weights, dtype=float).reshape(U, 1)
        W = W * fw
        fw_max = float(W.max())
        if fw_max > 1e-9:
            W = W / fw_max

    if adaptive_penalty:
        min_req = minimum_feasible_penalty(
            U=U, lam_h=lam_h, mu_lifi=mu, mu_wifi=mu_w, max_reward=float(W.max())
        )
        P_eff = max(float(P_pen), float(min_req))
    else:
        P_eff = float(P_pen)

    Q = np.zeros((n, n), dtype=float)

    def idx(u: int, a: int) -> int:
        return u * A + a

    def add(i: int, j: int, c: float) -> None:
        if i == j:
            Q[i, i] += c
        else:
            Q[i, j] += 0.5 * c
            Q[j, i] += 0.5 * c

    for u in range(U):
        for a in range(A):
            i = idx(u, a)
            add(i, i, -W[u, a])
            if prev is not None and a != int(prev[u]):
                add(i, i, lam_h)
            add(i, i, -P_eff)
            for b in range(a + 1, A):
                add(i, idx(u, b), 2.0 * P_eff)

    for a in range(A):
        m = mu_w if a == A - 1 else mu
        for u in range(U):
            add(idx(u, a), idx(u, a), m)
            for v in range(u + 1, U):
                add(idx(u, a), idx(v, a), 2.0 * m)

    if return_problem:
        return QuboProblem(
            Q=Q,
            num_users=U,
            num_aps=A,
            offset=float(U * P_eff),
            R=R_arr,
            PB=PB_arr,
            prev=None if prev is None else np.asarray(prev, dtype=int),
        )
    return Q


def minimum_feasible_penalty(
    U: int,
    lam_h: float,
    mu_lifi: float,
    mu_wifi: float,
    max_reward: float = 1.0,
    safety_margin: float = 1.25,
) -> float:
    """Compute a theoretical lower bound on P_pen guaranteeing one-hot feasibility.

    Turning off a user's single active bit removes at most lam_h + mu_max * (2*U - 1)
    of cost, while turning on an extra bit gains at most max_reward. Scaling by
    `safety_margin` guarantees every infeasible bitstring has higher QUBO energy than
    its nearest valid one-hot assignment.
    """
    mu_max = max(float(mu_lifi), float(mu_wifi))
    drop_gain = float(lam_h) + mu_max * max(1, 2 * U - 1)
    add_gain = float(max_reward)
    return safety_margin * max(add_gain, drop_gain, 1.0)


def check_constraints(x: np.ndarray, U: int, A: Optional[int] = None) -> ConstraintReport:
    """Count one-hot user-AP association constraint violations in binary vector x."""
    x_bin = (np.asarray(x, dtype=float) >= 0.5).astype(int)
    if A is None:
        A = len(x_bin) // U
    X = x_bin.reshape(U, A)
    row_sums = X.sum(axis=1)
    unassigned = int(np.sum(row_sums == 0))
    multi = int(np.sum(row_sums > 1))
    violations = int(np.sum(row_sums != 1))
    return ConstraintReport(
        violations=violations,
        unassigned_users=unassigned,
        multi_assigned_users=multi,
        is_feasible=(violations == 0),
    )


def decode(
    x: np.ndarray,
    U: int,
    A: Optional[int] = None,
    R: Optional[np.ndarray] = None,
    PB: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Decode binary QUBO vector x into per-user AP assignments (U,).

    For feasible one-hot rows, returns the unique active AP. If a row is infeasible
    (e.g. all zeros or multiple ones from noisy QAOA), repairs using R*(1-PB) when
    available or falls back to argmax(row).
    """
    x_arr = np.asarray(x, dtype=float)
    if A is None:
        A = len(x_arr) // U
    X = x_arr.reshape(U, A)
    assign = np.argmax(X, axis=1)
    if R is not None:
        W = np.asarray(R, dtype=float) * (1.0 - (0.0 if PB is None else np.asarray(PB, dtype=float)))
        row_sums = (X >= 0.5).sum(axis=1)
        for u in range(U):
            if row_sums[u] == 0:
                assign[u] = int(np.argmax(W[u]))
            elif row_sums[u] > 1:
                active = np.where(X[u] >= 0.5)[0]
                assign[u] = int(active[np.argmax(W[u, active])])
    return assign.astype(int)


def assign_to_binary(assign: Sequence[int], A: int) -> np.ndarray:
    """Convert integer assignment vector (U,) into one-hot binary vector (U*A,)."""
    U = len(assign)
    x = np.zeros(U * A, dtype=float)
    for u, a in enumerate(assign):
        x[u * A + int(a)] = 1.0
    return x


def qubo_energy(Q: np.ndarray, x: np.ndarray, offset: float = 0.0) -> float:
    """Evaluate x^T Q x + offset."""
    xv = np.asarray(x, dtype=float)
    return float(xv @ Q @ xv + offset)


def qubo_to_ising(
    Q: np.ndarray, offset: float = 0.0
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Convert symmetric QUBO matrix Q into Ising model (h, J, ising_offset).

    Convention: x_i = (1 - s_i) / 2 with s_i in {+1, -1} (Z eigenvalue).
    Then x^T Q x + offset == ising_offset + sum_i h_i s_i + sum_{i<j} J_{ij} s_i s_j.
    """
    Q_sym = 0.5 * (np.asarray(Q, dtype=float) + np.asarray(Q, dtype=float).T)
    n = Q_sym.shape[0]
    diag = np.diag(Q_sym)
    iu = np.triu_indices(n, k=1)

    ising_offset = float(offset + 0.5 * np.sum(diag) + 0.5 * np.sum(Q_sym[iu]))
    h = -0.5 * np.sum(Q_sym, axis=1)
    J = np.zeros((n, n), dtype=float)
    J[iu] = 0.5 * Q_sym[iu]
    J[(iu[1], iu[0])] = 0.5 * Q_sym[iu]
    return h, J, ising_offset


def extract_subqubo(
    Q: np.ndarray,
    active_indices: Sequence[int],
    fixed_x: np.ndarray,
) -> Tuple[np.ndarray, float]:
    """Extract exact conditional sub-QUBO on `active_indices` with all other bits fixed.

    Since x_i^2 = x_i for x_i in {0, 1}:
        x^T Q x = x_S^T Q_sub x_S + const,
    where Q_sub[p, p] += 2 * (Q_{S, S^c} x_{S^c})_p.
    """
    Q_sym = 0.5 * (Q + Q.T)
    n = Q_sym.shape[0]
    active = np.asarray(active_indices, dtype=int)
    mask = np.ones(n, dtype=bool)
    mask[active] = False
    fixed_idx = np.where(mask)[0]

    Q_sub = Q_sym[np.ix_(active, active)].copy()
    const = 0.0
    if len(fixed_idx) > 0:
        xf = np.asarray(fixed_x[fixed_idx], dtype=float)
        Q_sf = Q_sym[np.ix_(active, fixed_idx)]
        linear_shift = 2.0 * (Q_sf @ xf)
        Q_sub[np.diag_indices_from(Q_sub)] += linear_shift
        const = float(xf @ Q_sym[np.ix_(fixed_idx, fixed_idx)] @ xf)
    return Q_sub, const


def assign_room_zones(
    positions: np.ndarray, room_size: float, zone_grid: int = 2
) -> np.ndarray:
    """Assign each user to a spatial room zone ID in 0 .. zone_grid^2 - 1."""
    step = room_size / zone_grid
    zx = np.clip((positions[:, 0] // step).astype(int), 0, zone_grid - 1)
    zy = np.clip((positions[:, 1] // step).astype(int), 0, zone_grid - 1)
    return zx * zone_grid + zy


def identify_border_users(
    positions: np.ndarray,
    room_size: float,
    zone_grid: int = 2,
    border_margin: float = 1.0,
) -> np.ndarray:
    """Return boolean mask of users located within `border_margin` of any internal zone boundary."""
    if zone_grid <= 1:
        return np.zeros(len(positions), dtype=bool)
    step = room_size / zone_grid
    boundaries = [k * step for k in range(1, zone_grid)]
    is_border = np.zeros(len(positions), dtype=bool)
    for b in boundaries:
        is_border |= np.abs(positions[:, 0] - b) <= border_margin
        is_border |= np.abs(positions[:, 1] - b) <= border_margin
    return is_border


def tune_penalty_weights(
    scenarios: List[Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]],
    p_pen_grid: Sequence[float] = (1.5, 3.0, 5.0, 8.0),
    mu_grid: Sequence[float] = (0.04, 0.08, 0.16),
    lam_h_grid: Sequence[float] = (0.15, 0.3, 0.5),
) -> Dict[str, object]:
    """Grid-search QUBO penalty weights over scenarios using Simulated Annealing / exact check.

    Selects weights with zero constraint violations and highest reliability-adjusted
    throughput minus handover cost.
    """
    from .solvers import solve_sa

    best_score = -np.inf
    best_params: Dict[str, float] = {}
    records = []

    for p_pen in p_pen_grid:
        for mu in mu_grid:
            for lam_h in lam_h_grid:
                total_tp = 0.0
                total_ho = 0
                total_viol = 0
                n_users_total = 0

                for idx_s, (R, PB, prev) in enumerate(scenarios):
                    U, A = R.shape
                    mu_w = 0.25 * mu
                    Q = build_qubo(R, PB, prev, lam_h=lam_h, P_pen=p_pen, mu=mu, mu_w=mu_w)
                    res = solve_sa(Q, U=U, A=A, sweeps=200, seed=100 + idx_s, R=R, PB=PB)
                    total_viol += res.violations
                    assign = res.assign
                    for u, a in enumerate(assign):
                        n_a = max(1, int(np.sum(assign == a)))
                        total_tp += float(R[u, a] * (1.0 - PB[u, a]) / n_a)
                    if prev is not None:
                        total_ho += int(np.sum(assign != prev))
                    n_users_total += U

                mean_tp = total_tp / max(1, len(scenarios))
                ho_rate = total_ho / max(1, n_users_total)
                # Composite validation score prioritizing feasibility, throughput, low handover
                score = mean_tp * (1.0 - 0.15 * ho_rate) - 1000.0 * total_viol
                rec = {
                    "P_pen": float(p_pen),
                    "mu": float(mu),
                    "mu_w": float(0.25 * mu),
                    "lam_h": float(lam_h),
                    "mean_expected_throughput": float(mean_tp),
                    "handover_rate": float(ho_rate),
                    "violations": int(total_viol),
                    "score": float(score),
                }
                records.append(rec)
                if score > best_score:
                    best_score = score
                    best_params = {
                        "P_pen": float(p_pen),
                        "mu": float(mu),
                        "mu_w": float(0.25 * mu),
                        "lam_h": float(lam_h),
                    }

    return {"best_params": best_params, "best_score": float(best_score), "records": records}
