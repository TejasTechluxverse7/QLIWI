"""Classical, exact, metaheuristic, RL, QAOA (Qiskit/Aer), D-Wave, and decomposed solvers."""

from __future__ import annotations

from dataclasses import dataclass, field
import itertools
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np
import torch
from torch import nn

from .channel import evaluate_channel_snapshot
from .config import ExperimentConfig
from .mobility import RandomWaypointMobility
from .qubo import (
    assign_room_zones,
    assign_to_binary,
    build_qubo,
    check_constraints,
    decode,
    extract_subqubo,
    identify_border_users,
    qubo_energy,
    qubo_to_ising,
)


@dataclass
class SolverResult:
    """Unified output structure across all association solvers."""

    x: np.ndarray                 # Raw binary decision vector (U*A,)
    assign: np.ndarray            # Decoded / repaired integer AP assignments (U,)
    energy: float                 # Raw QUBO energy x^T Q x
    repaired_energy: float        # QUBO energy of repaired one-hot vector
    violations: int               # Raw one-hot constraint violations before repair
    runtime_s: float              # Wall-clock solve time (seconds)
    solver_name: str
    metadata: Dict[str, Any] = field(default_factory=dict)


def _finalize_result(
    x: np.ndarray,
    Q: np.ndarray,
    U: int,
    A: int,
    t0: float,
    name: str,
    R: Optional[np.ndarray] = None,
    PB: Optional[np.ndarray] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> SolverResult:
    x_bin = (np.asarray(x, dtype=float) >= 0.5).astype(float)
    rep = check_constraints(x_bin, U, A)
    assign = decode(x_bin, U, A, R=R, PB=PB)
    x_rep = assign_to_binary(assign, A)
    return SolverResult(
        x=x_bin,
        assign=assign,
        energy=qubo_energy(Q, x_bin),
        repaired_energy=qubo_energy(Q, x_rep),
        violations=rep.violations,
        runtime_s=time.perf_counter() - t0,
        solver_name=name,
        metadata=metadata or {},
    )


class HysteresisHandoverPolicy:
    """3GPP-style RSS/SINR handover policy with hysteresis margin (dB) and Time-To-Trigger."""

    def __init__(self, hysteresis_db: float = 3.0, ttt_slots: int = 2) -> None:
        self.hysteresis_db = float(hysteresis_db)
        self.ttt_slots = max(1, int(ttt_slots))
        self._ttt_target: Optional[np.ndarray] = None
        self._ttt_count: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._ttt_target = None
        self._ttt_count = None

    def step(
        self,
        sinr_db: np.ndarray,
        prev: Optional[np.ndarray],
        Q: Optional[np.ndarray] = None,
    ) -> SolverResult:
        t0 = time.perf_counter()
        U, A = sinr_db.shape
        if prev is None:
            assign = np.argmax(sinr_db, axis=1).astype(int)
            self._ttt_target = assign.copy()
            self._ttt_count = np.zeros(U, dtype=int)
        else:
            if self._ttt_target is None or len(self._ttt_target) != U:
                self._ttt_target = prev.astype(int).copy()
                self._ttt_count = np.zeros(U, dtype=int)
            assign = prev.astype(int).copy()
            best_aps = np.argmax(sinr_db, axis=1).astype(int)
            for u in range(U):
                cur_a = int(prev[u])
                cand_a = int(best_aps[u])
                if cand_a == cur_a:
                    self._ttt_count[u] = 0
                    self._ttt_target[u] = cur_a
                    continue
                margin_ok = float(sinr_db[u, cand_a]) >= float(sinr_db[u, cur_a]) + self.hysteresis_db
                if margin_ok:
                    if int(self._ttt_target[u]) == cand_a:
                        self._ttt_count[u] += 1
                    else:
                        self._ttt_target[u] = cand_a
                        self._ttt_count[u] = 1
                    if self._ttt_count[u] >= self.ttt_slots:
                        assign[u] = cand_a
                        self._ttt_count[u] = 0
                else:
                    self._ttt_count[u] = 0
                    self._ttt_target[u] = cur_a

        x = assign_to_binary(assign, A)
        e = qubo_energy(Q, x) if Q is not None else 0.0
        return SolverResult(
            x=x,
            assign=assign,
            energy=e,
            repaired_energy=e,
            violations=0,
            runtime_s=time.perf_counter() - t0,
            solver_name="hysteresis_ho",
            metadata={"hysteresis_db": self.hysteresis_db, "ttt_slots": self.ttt_slots},
        )


def solve_hysteresis_sinr(
    sinr_db: np.ndarray,
    prev: Optional[np.ndarray],
    hysteresis_db: float = 3.0,
    Q: Optional[np.ndarray] = None,
) -> SolverResult:
    """Stateless single-step SINR hysteresis baseline (TTT=1)."""
    return HysteresisHandoverPolicy(hysteresis_db=hysteresis_db, ttt_slots=1).step(
        sinr_db, prev, Q=Q
    )


def solve_strongest_signal(
    R: np.ndarray,
    PB: Optional[np.ndarray] = None,
    Q: Optional[np.ndarray] = None,
    use_reliability: bool = False,
) -> SolverResult:
    """Greedy per-user baseline selecting argmax R (or R*(1-PB) if use_reliability=True)."""
    t0 = time.perf_counter()
    U, A = R.shape
    score = R * (1.0 - PB) if (use_reliability and PB is not None) else R
    assign = np.argmax(score, axis=1).astype(int)
    x = assign_to_binary(assign, A)
    e = qubo_energy(Q, x) if Q is not None else 0.0
    name = "reliability_greedy" if use_reliability else "strongest"
    return SolverResult(
        x=x,
        assign=assign,
        energy=e,
        repaired_energy=e,
        violations=0,
        runtime_s=time.perf_counter() - t0,
        solver_name=name,
    )


def solve_brute(
    Q: np.ndarray,
    U: int,
    A: Optional[int] = None,
    R: Optional[np.ndarray] = None,
    PB: Optional[np.ndarray] = None,
) -> SolverResult:
    """Exact enumeration over all A^U one-hot assignments (small instances only)."""
    t0 = time.perf_counter()
    if A is None:
        A = len(Q) // U
    if A ** U > 2_000_000:
        raise ValueError(f"Brute force infeasible for A^U = {A}^{U}")

    best_e = float("inf")
    best_x = None
    best_combo = None
    for combo in itertools.product(range(A), repeat=U):
        x = assign_to_binary(combo, A)
        e = float(x @ Q @ x)
        if e < best_e:
            best_e = e
            best_x = x
            best_combo = combo

    return SolverResult(
        x=best_x,
        assign=np.array(best_combo, dtype=int),
        energy=best_e,
        repaired_energy=best_e,
        violations=0,
        runtime_s=time.perf_counter() - t0,
        solver_name="brute",
    )


def solve_sa(
    Q: np.ndarray,
    U: int,
    A: Optional[int] = None,
    sweeps: int = 160,
    T0: float = 2.0,
    T1: float = 0.01,
    init: Optional[np.ndarray] = None,
    proposal: str = "hybrid",
    seed: int = 0,
    R: Optional[np.ndarray] = None,
    PB: Optional[np.ndarray] = None,
) -> SolverResult:
    """Simulated Annealing solver with bit-flip or hybrid (bit-flip + one-hot swap) moves.

    Note: `proposal='hybrid'` allows warm-started one-hot solutions to transition directly
    between valid AP assignments without crossing the +P_pen infeasibility barrier.
    """
    import math

    t0 = time.perf_counter()
    if A is None:
        A = len(Q) // U
    n = U * A
    rng = np.random.default_rng(seed)

    if init is not None:
        x = (np.asarray(init, dtype=float) >= 0.5).astype(float)
    else:
        if proposal == "hybrid":
            x = assign_to_binary(rng.integers(0, A, size=U), A)
        else:
            x = rng.integers(0, 2, size=n).astype(float)

    Q_sym = np.ascontiguousarray(0.5 * (Q + Q.T), dtype=float)
    diag = np.diag(Q_sym).copy()
    E = float(x @ Q_sym @ x)
    best_x = x.copy()
    best_E = E
    grad = Q_sym @ x

    for s in range(sweeps):
        T = T0 * ((T1 / max(T0, 1e-12)) ** (s / max(1, sweeps)))
        inv_T = 1.0 / max(T, 1e-12)
        do_bitflip = (proposal == "bitflip") or (proposal == "hybrid" and (s % 10 == 0))
        if do_bitflip:
            order = rng.permutation(n)
            rand_u = rng.random(n)
            for idx_k in range(n):
                i = int(order[idx_k])
                delta_xi = 1.0 - 2.0 * x[i]
                dE = delta_xi * (diag[i] + 2.0 * (grad[i] - diag[i] * x[i]))
                if dE < 0.0 or rand_u[idx_k] < math.exp(-max(0.0, dE) * inv_T):
                    x[i] += delta_xi
                    grad += delta_xi * Q_sym[i]
                    E += dE
                    if E < best_E:
                        best_E = E
                        best_x = x.copy()
        else:
            X = x.reshape(U, A)
            u_order = rng.permutation(U)
            rand_u = rng.random(U)
            a_offsets = rng.integers(0, A - 1, size=U)
            for idx_k in range(U):
                u = int(u_order[idx_k])
                row = X[u]
                a_old = int(np.argmax(row))
                if row[a_old] < 0.5 or np.sum(row >= 0.5) != 1:
                    continue
                a_new = int(a_offsets[idx_k])
                if a_new >= a_old:
                    a_new += 1
                i_old = u * A + a_old
                i_new = u * A + a_new
                dE = (
                    (diag[i_new] - diag[i_old])
                    + 2.0 * (grad[i_new] - grad[i_old] + diag[i_old] - Q_sym[i_old, i_new])
                )
                if dE < 0.0 or rand_u[idx_k] < math.exp(-max(0.0, dE) * inv_T):
                    x[i_old] = 0.0
                    x[i_new] = 1.0
                    grad += Q_sym[i_new] - Q_sym[i_old]
                    E += dE
                    if E < best_E:
                        best_E = E
                        best_x = x.copy()

    return _finalize_result(
        best_x, Q_sym, U, A, t0, "sa", R=R, PB=PB, metadata={"proposal": proposal, "sweeps": sweeps}
    )


def solve_ga(
    Q: np.ndarray,
    U: int,
    A: Optional[int] = None,
    pop_size: int = 36,
    generations: int = 45,
    crossover_rate: float = 0.85,
    mutation_rate: float = 0.12,
    init: Optional[np.ndarray] = None,
    seed: int = 0,
    R: Optional[np.ndarray] = None,
    PB: Optional[np.ndarray] = None,
) -> SolverResult:
    """Genetic Algorithm over valid user-AP integer assignments minimizing exact QUBO energy."""
    t0 = time.perf_counter()
    if A is None:
        A = len(Q) // U
    Q_sym = 0.5 * (Q + Q.T)
    rng = np.random.default_rng(seed)

    pop = rng.integers(0, A, size=(pop_size, U), dtype=int)
    if init is not None:
        pop[0] = decode(init, U, A, R=R, PB=PB)

    def eval_pop(p: np.ndarray) -> np.ndarray:
        X = np.zeros((len(p), U * A), dtype=float)
        rows = np.arange(len(p))[:, None]
        cols = np.arange(U)[None, :] * A + p
        X[rows, cols] = 1.0
        # Vectorized x^T Q x via BLAS matrix multiply
        return np.sum((X @ Q_sym) * X, axis=1)

    energies = eval_pop(pop)
    best_idx = int(np.argmin(energies))
    best_assign = pop[best_idx].copy()
    best_e = float(energies[best_idx])

    for _ in range(generations):
        elite_order = np.argsort(energies)
        next_pop = [pop[elite_order[0]].copy(), pop[elite_order[1]].copy()]

        while len(next_pop) < pop_size:
            # Tournament selection (k=3)
            c1 = rng.integers(0, pop_size, size=3)
            c2 = rng.integers(0, pop_size, size=3)
            p1 = pop[c1[int(np.argmin(energies[c1]))]]
            p2 = pop[c2[int(np.argmin(energies[c2]))]]

            if rng.random() < crossover_rate:
                mask = rng.random(U) < 0.5
                ch1 = np.where(mask, p1, p2)
                ch2 = np.where(mask, p2, p1)
            else:
                ch1, ch2 = p1.copy(), p2.copy()

            for ch in (ch1, ch2):
                mut_mask = rng.random(U) < mutation_rate
                if np.any(mut_mask):
                    ch[mut_mask] = rng.integers(0, A, size=int(np.sum(mut_mask)))
                next_pop.append(ch)
                if len(next_pop) >= pop_size:
                    break

        pop = np.array(next_pop[:pop_size], dtype=int)
        energies = eval_pop(pop)
        cur_best = int(np.argmin(energies))
        if float(energies[cur_best]) < best_e:
            best_e = float(energies[cur_best])
            best_assign = pop[cur_best].copy()

    best_x = assign_to_binary(best_assign, A)
    return _finalize_result(
        best_x, Q_sym, U, A, t0, "ga", R=R, PB=PB, metadata={"generations": generations}
    )


def solve_pso(
    Q: np.ndarray,
    U: int,
    A: Optional[int] = None,
    swarm_size: int = 30,
    iterations: int = 50,
    w_inertia: float = 0.70,
    c1: float = 1.5,
    c2: float = 1.5,
    init: Optional[np.ndarray] = None,
    seed: int = 0,
    R: Optional[np.ndarray] = None,
    PB: Optional[np.ndarray] = None,
) -> SolverResult:
    """Discrete Softmax/Categorical Particle Swarm Optimization over valid AP assignments.

    Each particle evolves continuous preference logits Z in R^{U x A} from purely random
    initialization (unless `init` is explicitly provided), sampling valid one-hot
    assignments via temperature-annealed softmax so every particle remains feasible and
    explores the QUBO energy landscape rather than collapsing onto an initial bitstring.
    """
    t0 = time.perf_counter()
    if A is None:
        A = len(Q) // U
    Q_sym = 0.5 * (Q + Q.T)
    rng = np.random.default_rng(seed)

    logits = rng.normal(0.0, 1.0, size=(swarm_size, U, A))
    vel = rng.uniform(-0.5, 0.5, size=(swarm_size, U, A))

    if init is not None:
        init_assign = decode(init, U, A, R=R, PB=PB)
        logits[0] = -1.5
        logits[0, np.arange(U), init_assign] = 1.5

    def logits_to_assign(L: np.ndarray, temp: float) -> np.ndarray:
        scaled = np.clip(L / max(temp, 1e-3), -15.0, 15.0)
        scaled -= np.max(scaled, axis=2, keepdims=True)
        probs = np.exp(scaled)
        probs /= np.sum(probs, axis=2, keepdims=True)
        # First particle evaluates deterministic argmax exploitation; others sample stochastically
        assigns = np.argmax(L, axis=2).astype(int)
        u_grid = rng.random((swarm_size - 1, U))
        cdf = np.cumsum(probs[1:], axis=2)
        assigns[1:] = np.argmax(cdf >= u_grid[:, :, None], axis=2)
        return assigns

    def eval_assign_batch(assigns: np.ndarray) -> np.ndarray:
        X = np.zeros((len(assigns), U * A), dtype=float)
        rows = np.arange(len(assigns))[:, None]
        cols = np.arange(U)[None, :] * A + assigns
        X[rows, cols] = 1.0
        return np.sum((X @ Q_sym) * X, axis=1)

    def assign_to_logits(assigns: np.ndarray) -> np.ndarray:
        target = np.full((len(assigns), U, A), -1.5, dtype=float)
        rows = np.arange(len(assigns))[:, None]
        cols = np.arange(U)[None, :]
        target[rows, cols, assigns] = 1.5
        return target

    cur_assign = logits_to_assign(logits, temp=1.2)
    energies = eval_assign_batch(cur_assign)

    pbest_assign = cur_assign.copy()
    pbest_logits = assign_to_logits(pbest_assign)
    pbest_e = energies.copy()

    gbest_idx = int(np.argmin(pbest_e))
    gbest_assign = pbest_assign[gbest_idx].copy()
    gbest_logits = pbest_logits[gbest_idx].copy()
    gbest_e = float(pbest_e[gbest_idx])

    for it in range(iterations):
        temp = 1.2 - 0.95 * (it / max(1, iterations - 1))
        r1 = rng.random((swarm_size, U, A))
        r2 = rng.random((swarm_size, U, A))
        vel = np.clip(
            w_inertia * vel
            + c1 * r1 * (pbest_logits - logits)
            + c2 * r2 * (gbest_logits[None, :, :] - logits),
            -3.0,
            3.0,
        )
        logits = np.clip(logits + vel, -5.0, 5.0)
        cur_assign = logits_to_assign(logits, temp=temp)
        energies = eval_assign_batch(cur_assign)

        improved = energies < pbest_e
        if np.any(improved):
            pbest_e[improved] = energies[improved]
            pbest_assign[improved] = cur_assign[improved]
            pbest_logits[improved] = assign_to_logits(cur_assign[improved])

        cur_g = int(np.argmin(pbest_e))
        if float(pbest_e[cur_g]) < gbest_e:
            gbest_e = float(pbest_e[cur_g])
            gbest_assign = pbest_assign[cur_g].copy()
            gbest_logits = pbest_logits[cur_g].copy()

    gbest_x = assign_to_binary(gbest_assign, A)
    return _finalize_result(
        gbest_x,
        Q_sym,
        U,
        A,
        t0,
        "pso",
        R=R,
        PB=PB,
        metadata={"iterations": iterations, "swarm_size": swarm_size, "warm_started": init is not None},
    )


def _detect_separable_ap_congestion(Q_sym: np.ndarray, U: int, A: int) -> Optional[np.ndarray]:
    """Detect if inter-user coupling in Q_sym equals uniform mu_a >= 0 per AP."""
    if U < 2:
        return None
    mu = np.zeros(A, dtype=float)
    for a in range(A):
        vals = []
        for u in range(U):
            for v in range(u + 1, U):
                vals.append(float(Q_sym[u * A + a, v * A + a]))
                for b in range(A):
                    if b != a and abs(float(Q_sym[u * A + a, v * A + b])) > 1e-9:
                        return None
        v_arr = np.asarray(vals, dtype=float)
        if np.max(np.abs(v_arr - v_arr[0])) > 1e-9 or v_arr[0] < -1e-12:
            return None
        mu[a] = max(0.0, float(v_arr[0]))
    return mu


def solve_ilp(
    Q: np.ndarray,
    U: int,
    A: Optional[int] = None,
    time_limit_s: float = 5.0,
    R: Optional[np.ndarray] = None,
    PB: Optional[np.ndarray] = None,
) -> SolverResult:
    """Exact OR-Tools CP-SAT ILP solver for binary QUBO with one-hot constraints.

    Uses an exact O(U*A) unary convex reformulation n_a^2 = sum_k (2k-1)*y_{a,k}
    whenever inter-user couplings are separable per AP (provably optimal in ~50 ms
    even at U=40), and falls back to exact McCormick linearization for general Q.
    """
    from ortools.sat.python import cp_model

    t0 = time.perf_counter()
    if A is None:
        A = len(Q) // U
    n = U * A
    Q_sym = 0.5 * (Q + Q.T)

    model = cp_model.CpModel()
    x_vars = [model.NewBoolVar(f"x_{i}") for i in range(n)]

    for u in range(U):
        model.Add(sum(x_vars[u * A + a] for a in range(A)) == 1)

    scale = 10_000
    obj_terms = []
    mu_sep = _detect_separable_ap_congestion(Q_sym, U, A)

    if mu_sep is not None:
        for a in range(A):
            y_vars = [model.NewBoolVar(f"y_{a}_{k}") for k in range(U)]
            model.Add(sum(y_vars) == sum(x_vars[u * A + a] for u in range(U)))
            for k in range(U - 1):
                model.Add(y_vars[k] >= y_vars[k + 1])
            for k in range(U):
                c_y = int(round(float(mu_sep[a]) * (2 * k + 1) * scale))
                if c_y != 0:
                    obj_terms.append(c_y * y_vars[k])
            for u in range(U):
                i = u * A + a
                c_lin = int(round((float(Q_sym[i, i]) - float(mu_sep[a])) * scale))
                if c_lin != 0:
                    obj_terms.append(c_lin * x_vars[i])
    else:
        for i in range(n):
            c_lin = int(round(float(Q_sym[i, i]) * scale))
            if c_lin != 0:
                obj_terms.append(c_lin * x_vars[i])

        for i in range(n):
            u_i = i // A
            for j in range(i + 1, n):
                u_j = j // A
                if u_i == u_j:
                    continue
                coeff = 2.0 * float(Q_sym[i, j])
                c_quad = int(round(coeff * scale))
                if c_quad == 0:
                    continue
                w = model.NewBoolVar(f"w_{i}_{j}")
                model.Add(w <= x_vars[i])
                model.Add(w <= x_vars[j])
                model.Add(w >= x_vars[i] + x_vars[j] - 1)
                obj_terms.append(c_quad * w)

    model.Minimize(sum(obj_terms))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit_s)
    solver.parameters.num_search_workers = 1
    status = solver.Solve(model)

    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        x_sol = np.array([float(solver.Value(v)) for v in x_vars], dtype=float)
    else:
        x_sol = assign_to_binary(np.zeros(U, dtype=int), A)

    return _finalize_result(
        x_sol,
        Q_sym,
        U,
        A,
        t0,
        "ilp",
        R=R,
        PB=PB,
        metadata={"status": solver.StatusName(status), "unary": mu_sep is not None},
    )


def _build_qaoa_operator(Q: np.ndarray, offset: float = 0.0):
    """Build Qiskit SparsePauliOp for QUBO E(x) = x^T Q x + offset (little-endian)."""
    from qiskit.quantum_info import SparsePauliOp

    h, J, ising_const = qubo_to_ising(Q, offset=offset)
    n = len(h)
    paulis: List[Tuple[str, float]] = []

    for i in range(n):
        if abs(h[i]) > 1e-12:
            chars = ["I"] * n
            chars[n - 1 - i] = "Z"
            paulis.append(("".join(chars), float(h[i])))

    for i in range(n):
        for j in range(i + 1, n):
            if abs(J[i, j]) > 1e-12:
                chars = ["I"] * n
                chars[n - 1 - i] = "Z"
                chars[n - 1 - j] = "Z"
                paulis.append(("".join(chars), float(J[i, j])))

    if not paulis:
        paulis.append(("I" * n, 0.0))

    return SparsePauliOp.from_list(paulis), float(ising_const)


def _build_aer_noise_model(depolarizing_p: float, readout_p: float):
    """Construct optional Qiskit Aer NoiseModel with depolarizing + readout errors."""
    from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error

    if depolarizing_p <= 0.0 and readout_p <= 0.0:
        return None

    nm = NoiseModel()
    if depolarizing_p > 0.0:
        err1 = depolarizing_error(min(float(depolarizing_p), 0.74), 1)
        err2 = depolarizing_error(min(2.0 * float(depolarizing_p), 0.93), 2)
        nm.add_all_qubit_quantum_error(err1, ["rx", "ry", "rz", "h", "sx", "x"])
        nm.add_all_qubit_quantum_error(err2, ["cx", "cz", "rzz", "ecr"])
    if readout_p > 0.0:
        p = min(float(readout_p), 0.49)
        ro = ReadoutError([[1.0 - p, p], [p, 1.0 - p]])
        nm.add_all_qubit_readout_error(ro)
    return nm


def _apply_symmetric_readout_noise(probs: np.ndarray, readout_p: float) -> np.ndarray:
    """Apply exact independent symmetric readout bit-flip channel across all n qubits."""
    if readout_p <= 0.0:
        return probs
    p = min(float(readout_p), 0.49)
    n = int(round(np.log2(len(probs))))
    R_mat = np.array([[1.0 - p, p], [p, 1.0 - p]], dtype=float)
    tensor = probs.reshape((2,) * n)
    for axis in range(n):
        tensor = np.tensordot(tensor, R_mat, axes=([axis], [0]))
        tensor = np.moveaxis(tensor, -1, axis)
    return tensor.reshape(-1)


def _build_native_qaoa_circuit(
    h: np.ndarray,
    J: np.ndarray,
    reps: int,
    init_thetas: Optional[np.ndarray] = None,
) -> "Tuple[Any, Any, Any]":
    """Build native Qiskit QAOA QuantumCircuit with exact (h, J) Ising Hamiltonian."""
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector

    n = len(h)
    gammas = ParameterVector("gamma", reps)
    betas = ParameterVector("beta", reps)
    qc = QuantumCircuit(n)

    if init_thetas is not None:
        for q in range(n):
            qc.ry(float(init_thetas[q]), q)
    else:
        qc.h(range(n))

    for layer in range(reps):
        g = gammas[layer]
        b = betas[layer]
        for q in range(n):
            if abs(h[q]) > 1e-12:
                qc.rz(2.0 * float(h[q]) * g, q)
        for i in range(n):
            for j in range(i + 1, n):
                if abs(J[i, j]) > 1e-12:
                    qc.rzz(2.0 * float(J[i, j]) * g, i, j)
        if init_thetas is not None:
            for q in range(n):
                th = float(init_thetas[q])
                qc.ry(-th, q)
                qc.rz(-2.0 * b, q)
                qc.ry(th, q)
        else:
            for q in range(n):
                qc.rx(2.0 * b, q)

    return qc, gammas, betas


_AER_SIM_CACHE: Dict[Tuple[str, float, float], Any] = {}


def _get_aer_simulator(method: str, depolarizing_p: float, readout_p: float):
    """Return cached AerSimulator instance to avoid repeated C++ backend initialization."""
    from qiskit_aer import AerSimulator

    key = (method, round(float(depolarizing_p), 8), round(float(readout_p), 8))
    if key not in _AER_SIM_CACHE:
        nm = _build_aer_noise_model(depolarizing_p, readout_p)
        _AER_SIM_CACHE[key] = AerSimulator(
            method=method,
            noise_model=nm,
            max_parallel_threads=1,
        ) if nm is not None else AerSimulator(method=method, max_parallel_threads=1)
    return _AER_SIM_CACHE[key]


def solve_qaoa(
    Q: np.ndarray,
    U: int,
    A: Optional[int] = None,
    reps: int = 1,
    maxiter: int = 60,
    shots: int = 1024,
    depolarizing_p: float = 0.0,
    readout_p: float = 0.0,
    init: Optional[np.ndarray] = None,
    warm_start_eps: float = 0.25,
    cvar_alpha: float = 0.25,
    seed: int = 0,
    max_qubits: int = 18,
    R: Optional[np.ndarray] = None,
    PB: Optional[np.ndarray] = None,
) -> SolverResult:
    """QAOA solver using native Qiskit QAOA circuits + COBYLA + AerSimulator (ideal or noisy)."""
    from qiskit import transpile
    from scipy.optimize import minimize

    t0 = time.perf_counter()
    if A is None:
        A = len(Q) // U
    n = U * A
    if n > max_qubits:
        raise ValueError(
            f"Direct QAOA simulation requires {n} qubits (> max_qubits={max_qubits}). "
            "Use solve_zone_decomposed(..., sub_solver='qaoa') for larger instances."
        )

    Q_sym = 0.5 * (Q + Q.T)
    h, J, _ = qubo_to_ising(Q_sym)

    init_thetas = None
    if init is not None:
        init_bin = (np.asarray(init, dtype=float) >= 0.5).astype(float)
        c_vals = np.where(init_bin > 0.5, 1.0 - warm_start_eps, warm_start_eps)
        init_thetas = 2.0 * np.arcsin(np.sqrt(np.clip(c_vals, 1e-4, 1.0 - 1e-4)))

    ansatz, gammas, betas = _build_native_qaoa_circuit(h, J, reps=reps, init_thetas=init_thetas)

    # Only build gate-noise model for Aer; readout noise is applied analytically if density_matrix
    use_exact_probs = (n <= 15 and depolarizing_p <= 0.0) or (n <= 12)

    if use_exact_probs:
        if depolarizing_p > 0.0:
            sim = _get_aer_simulator("density_matrix", depolarizing_p, 0.0)
        else:
            sim = _get_aer_simulator("statevector", 0.0, 0.0)
        ansatz.save_probabilities()
        basis_bits = ((np.arange(1 << n)[:, None] >> np.arange(n)[None, :]) & 1).astype(float)
        all_energies = np.sum((basis_bits @ Q_sym) * basis_bits, axis=1)
        e_order = np.argsort(all_energies)
        all_energies_sorted = all_energies[e_order]
    else:
        sim = _get_aer_simulator("automatic", depolarizing_p, readout_p)
        ansatz.measure_all()

    t_qc = transpile(ansatz, sim, optimization_level=0, seed_transpiler=seed)
    param_order = list(gammas) + list(betas)
    ops_count = t_qc.count_ops()
    two_qubit_gates = int(
        sum(ops_count.get(g_name, 0) for g_name in ("rzz", "cx", "cz", "ecr", "iswap"))
    )
    circuit_depth = int(t_qc.depth())

    best_sample_x = assign_to_binary(np.zeros(U, dtype=int), A)
    best_sample_e = float("inf")
    eval_count = 0
    rng = np.random.default_rng(seed)

    def bitstring_to_vec(bs: str) -> np.ndarray:
        return np.array([1.0 if ch == "1" else 0.0 for ch in bs[::-1]], dtype=float)

    def _run_circuit_stats(
        theta_vec: np.ndarray, draw_seed: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], float]:
        bind_map = {p: float(v) for p, v in zip(param_order, theta_vec)}
        bound_qc = t_qc.assign_parameters(bind_map, inplace=False)
        if use_exact_probs:
            probs = np.asarray(sim.run(bound_qc).result().data(0)["probabilities"], dtype=float)
            probs = np.maximum(probs, 0.0)
            probs /= max(float(np.sum(probs)), 1e-12)
            probs = _apply_symmetric_readout_noise(probs, readout_p)
            sampled_idx = rng.choice(len(probs), size=shots, p=probs)
            uniq_idx, cnts = np.unique(sampled_idx, return_counts=True)
            sample_vecs = basis_bits[uniq_idx]
            sample_es = all_energies[uniq_idx]
            exp_e = float(np.sum(probs * all_energies))
            return sample_vecs, sample_es, cnts.astype(float), probs, exp_e
        counts = sim.run(bound_qc, shots=shots, seed_simulator=draw_seed).result().get_counts()
        vecs, es, cnts = [], [], []
        for bs, cnt in counts.items():
            xv = bitstring_to_vec(bs)
            ev = float(xv @ Q_sym @ xv)
            vecs.append(xv)
            es.append(ev)
            cnts.append(float(cnt))
        vecs_arr = np.asarray(vecs, dtype=float)
        es_arr = np.asarray(es, dtype=float)
        cnts_arr = np.asarray(cnts, dtype=float)
        exp_e = float(np.sum(es_arr * cnts_arr) / max(float(np.sum(cnts_arr)), 1e-12))
        return vecs_arr, es_arr, cnts_arr, None, exp_e

    def objective(theta_vec: np.ndarray) -> float:
        nonlocal best_sample_x, best_sample_e, eval_count
        eval_count += 1
        sample_vecs, sample_es, cnts_arr, probs, _ = _run_circuit_stats(
            theta_vec, seed + eval_count
        )
        loc_best = int(np.argmin(sample_es))
        if float(sample_es[loc_best]) < best_sample_e:
            best_sample_e = float(sample_es[loc_best])
            best_sample_x = sample_vecs[loc_best].copy()

        if use_exact_probs and probs is not None:
            p_sorted = probs[e_order]
            cum = np.cumsum(p_sorted)
            mask = cum <= cvar_alpha
            if not np.any(mask):
                return float(all_energies_sorted[0])
            w_sub = p_sorted[mask]
            return float(np.sum(w_sub * all_energies_sorted[mask]) / max(float(np.sum(w_sub)), 1e-12))

        order = np.argsort(sample_es)
        cutoff = max(1, int(np.ceil(cvar_alpha * shots)))
        acc_cnt = 0.0
        cvar_sum = 0.0
        for idx_s in order:
            take = min(cnts_arr[idx_s], cutoff - acc_cnt)
            cvar_sum += take * sample_es[idx_s]
            acc_cnt += take
            if acc_cnt >= cutoff:
                break
        return cvar_sum / max(1.0, acc_cnt)

    x0 = np.concatenate(
        [
            rng.uniform(0.05, 0.5, size=reps),  # gammas
            rng.uniform(0.1, 0.8, size=reps),   # betas
        ]
    )
    res = minimize(
        objective,
        x0,
        method="COBYLA",
        options={"maxiter": maxiter, "rhobeg": 0.35},
    )

    # Evaluate final optimized circuit distribution (not just best sample)
    fin_vecs, fin_es, fin_cnts, fin_probs, exp_energy = _run_circuit_stats(
        res.x, seed + 99_999
    )
    fin_feas = np.array([check_constraints(v, U, A).is_feasible for v in fin_vecs], dtype=bool)
    p_feasible_shots = float(np.sum(fin_cnts[fin_feas]) / max(float(np.sum(fin_cnts)), 1e-12))

    if use_exact_probs and fin_probs is not None:
        e_min = float(np.min(all_energies))
        e_max = float(np.max(all_energies))
        opt_mask = all_energies <= e_min + 1e-7
        feas_mask = np.sum(basis_bits.reshape(len(basis_bits), U, A), axis=2) == 1
        feas_all = np.all(feas_mask, axis=1)
        p_opt = float(np.sum(fin_probs[opt_mask]))
        p_feasible = float(np.sum(fin_probs[feas_all]))
        p_opt_shots = float(
            np.sum(fin_cnts[fin_es <= e_min + 1e-7]) / max(float(np.sum(fin_cnts)), 1e-12)
        )
    else:
        # Compute exact valid-state minimum via brute force when feasible (n <= 18)
        try:
            b_res = solve_brute(Q_sym, U=U, A=A)
            e_min = float(b_res.energy)
        except Exception:
            e_min = float(np.min(fin_es))
        # Upper energy bound across valid/sampled bitstrings
        e_max = float(max(np.max(fin_es), float(np.sum(np.abs(Q_sym)))))
        p_opt_shots = float(
            np.sum(fin_cnts[fin_es <= e_min + 1e-7]) / max(float(np.sum(fin_cnts)), 1e-12)
        )
        p_opt = p_opt_shots
        p_feasible = p_feasible_shots

    approx_ratio = float((e_max - exp_energy) / max(e_max - e_min, 1e-9))

    return _finalize_result(
        best_sample_x,
        Q_sym,
        U,
        A,
        t0,
        f"qaoa_p{reps}",
        R=R,
        PB=PB,
        metadata={
            "reps": reps,
            "shots": shots,
            "cobyla_evals": eval_count,
            "cobyla_fun": float(res.fun),
            "depolarizing_p": depolarizing_p,
            "readout_p": readout_p,
            "warm_started": init is not None,
            "p_opt": p_opt,
            "p_opt_shots": p_opt_shots,
            "p_feasible": p_feasible,
            "p_feasible_shots": p_feasible_shots,
            "expected_energy": exp_energy,
            "approx_ratio": approx_ratio,
            "circuit_depth": circuit_depth,
            "two_qubit_gates": two_qubit_gates,
            "optimal_params": np.asarray(res.x, dtype=float).tolist(),
        },
    )


def evaluate_qaoa_noise_point(
    Q: np.ndarray,
    U: int,
    A: int,
    optimal_params: Sequence[float],
    reps: int,
    depolarizing_p: float,
    readout_p: float,
    shots: int = 1024,
    init: Optional[np.ndarray] = None,
    warm_start_eps: float = 0.25,
    seed: int = 0,
) -> Dict[str, Any]:
    """Evaluate a fixed-parameter QAOA circuit under Aer depolarizing + readout noise."""
    from qiskit import transpile

    n = U * A
    Q_sym = 0.5 * (Q + Q.T)
    h, J, _ = qubo_to_ising(Q_sym)

    init_thetas = None
    if init is not None:
        init_bin = (np.asarray(init, dtype=float) >= 0.5).astype(float)
        c_vals = np.where(init_bin > 0.5, 1.0 - warm_start_eps, warm_start_eps)
        init_thetas = 2.0 * np.arcsin(np.sqrt(np.clip(c_vals, 1e-4, 1.0 - 1e-4)))

    ansatz, gammas, betas = _build_native_qaoa_circuit(h, J, reps=reps, init_thetas=init_thetas)
    if depolarizing_p > 0.0:
        sim = _get_aer_simulator("density_matrix", depolarizing_p, 0.0)
    else:
        sim = _get_aer_simulator("statevector", 0.0, 0.0)
    ansatz.save_probabilities()

    t_qc = transpile(ansatz, sim, optimization_level=0, seed_transpiler=seed)
    param_order = list(gammas) + list(betas)
    ops_count = t_qc.count_ops()
    two_qubit_gates = int(
        sum(ops_count.get(g_name, 0) for g_name in ("rzz", "cx", "cz", "ecr", "iswap"))
    )
    circuit_depth = int(t_qc.depth())

    bind_map = {p: float(v) for p, v in zip(param_order, optimal_params)}
    bound_qc = t_qc.assign_parameters(bind_map, inplace=False)
    probs = np.asarray(sim.run(bound_qc).result().data(0)["probabilities"], dtype=float)
    probs = np.maximum(probs, 0.0)
    probs /= max(float(np.sum(probs)), 1e-12)
    probs = _apply_symmetric_readout_noise(probs, readout_p)

    basis_bits = ((np.arange(1 << n)[:, None] >> np.arange(n)[None, :]) & 1).astype(float)
    all_energies = np.sum((basis_bits @ Q_sym) * basis_bits, axis=1)
    e_min = float(np.min(all_energies))
    e_max = float(np.max(all_energies))
    exp_energy = float(np.sum(probs * all_energies))

    rng = np.random.default_rng(seed)
    sampled_idx = rng.choice(len(probs), size=shots, p=probs)
    sampled_e = all_energies[sampled_idx]
    sampled_bits = basis_bits[sampled_idx].reshape(shots, U, A)
    sampled_feas = np.all(np.sum(sampled_bits, axis=2) == 1, axis=1)

    opt_mask_all = all_energies <= e_min + 1e-7
    feas_mask_all = np.all(np.sum(basis_bits.reshape(len(basis_bits), U, A), axis=2) == 1, axis=1)

    return {
        "p_opt": float(np.sum(probs[opt_mask_all])),
        "p_opt_shots": float(np.mean(sampled_e <= e_min + 1e-7)),
        "p_feasible": float(np.sum(probs[feas_mask_all])),
        "p_feasible_shots": float(np.mean(sampled_feas)),
        "expected_energy": exp_energy,
        "approx_ratio": float((e_max - exp_energy) / max(e_max - e_min, 1e-9)),
        "circuit_depth": circuit_depth,
        "two_qubit_gates": two_qubit_gates,
        "shots": int(shots),
    }


def evaluate_qaoa_noise_grid(
    Q: np.ndarray,
    U: int,
    A: int,
    optimal_params: Sequence[float],
    reps: int,
    depolarizing_grid: Sequence[float],
    readout_grid: Sequence[float],
    shots: int = 1024,
    init: Optional[np.ndarray] = None,
    warm_start_eps: float = 0.25,
    seed: int = 0,
) -> List[Dict[str, Any]]:
    """Evaluate a fixed-parameter QAOA circuit over all (depolarizing_p, readout_p) pairs.

    Runs Aer density-matrix / statevector simulation once per depolarizing_p and applies
    the exact readout error tensor channel across readout_grid to avoid redundant density
    matrix evolutions.
    """
    from qiskit import transpile

    n = U * A
    Q_sym = 0.5 * (Q + Q.T)
    h, J, _ = qubo_to_ising(Q_sym)

    init_thetas = None
    if init is not None:
        init_bin = (np.asarray(init, dtype=float) >= 0.5).astype(float)
        c_vals = np.where(init_bin > 0.5, 1.0 - warm_start_eps, warm_start_eps)
        init_thetas = 2.0 * np.arcsin(np.sqrt(np.clip(c_vals, 1e-4, 1.0 - 1e-4)))

    ansatz, gammas, betas = _build_native_qaoa_circuit(h, J, reps=reps, init_thetas=init_thetas)
    ansatz.save_probabilities()

    basis_bits = ((np.arange(1 << n)[:, None] >> np.arange(n)[None, :]) & 1).astype(float)
    all_energies = np.sum((basis_bits @ Q_sym) * basis_bits, axis=1)
    e_min = float(np.min(all_energies))
    e_max = float(np.max(all_energies))
    opt_mask_all = all_energies <= e_min + 1e-7
    feas_mask_all = np.all(np.sum(basis_bits.reshape(len(basis_bits), U, A), axis=2) == 1, axis=1)

    results: List[Dict[str, Any]] = []
    rng = np.random.default_rng(seed)

    for dep_p in depolarizing_grid:
        sim = (
            _get_aer_simulator("density_matrix", dep_p, 0.0)
            if dep_p > 0.0
            else _get_aer_simulator("statevector", 0.0, 0.0)
        )
        t_qc = transpile(ansatz, sim, optimization_level=0, seed_transpiler=seed)
        param_order = list(gammas) + list(betas)
        ops_count = t_qc.count_ops()
        two_qubit_gates = int(
            sum(ops_count.get(g_name, 0) for g_name in ("rzz", "cx", "cz", "ecr", "iswap"))
        )
        circuit_depth = int(t_qc.depth())
        bind_map = {p: float(v) for p, v in zip(param_order, optimal_params)}
        bound_qc = t_qc.assign_parameters(bind_map, inplace=False)
        probs_q = np.asarray(sim.run(bound_qc).result().data(0)["probabilities"], dtype=float)
        probs_q = np.maximum(probs_q, 0.0)
        probs_q /= max(float(np.sum(probs_q)), 1e-12)

        for ro_p in readout_grid:
            probs = _apply_symmetric_readout_noise(probs_q, ro_p)
            exp_energy = float(np.sum(probs * all_energies))
            sampled_idx = rng.choice(len(probs), size=shots, p=probs)
            sampled_e = all_energies[sampled_idx]
            sampled_bits = basis_bits[sampled_idx].reshape(shots, U, A)
            sampled_feas = np.all(np.sum(sampled_bits, axis=2) == 1, axis=1)
            results.append(
                {
                    "depolarizing_p": float(dep_p),
                    "readout_p": float(ro_p),
                    "p_opt": float(np.sum(probs[opt_mask_all])),
                    "p_opt_shots": float(np.mean(sampled_e <= e_min + 1e-7)),
                    "p_feasible": float(np.sum(probs[feas_mask_all])),
                    "p_feasible_shots": float(np.mean(sampled_feas)),
                    "expected_energy": exp_energy,
                    "approx_ratio": float((e_max - exp_energy) / max(e_max - e_min, 1e-9)),
                    "circuit_depth": circuit_depth,
                    "two_qubit_gates": two_qubit_gates,
                    "shots": int(shots),
                }
            )
    return results


def solve_dwave(
    Q: np.ndarray,
    U: int,
    A: Optional[int] = None,
    num_reads: int = 200,
    use_qpu: bool = False,
    seed: int = 0,
    R: Optional[np.ndarray] = None,
    PB: Optional[np.ndarray] = None,
) -> SolverResult:
    """Optional D-Wave solver via dimod BQM + dwave-samplers (or DWaveSampler QPU)."""
    import dimod
    from dwave.samplers import SimulatedAnnealingSampler

    t0 = time.perf_counter()
    if A is None:
        A = len(Q) // U
    Q_sym = 0.5 * (Q + Q.T)
    n = U * A

    qubo_dict: Dict[Tuple[int, int], float] = {}
    for i in range(n):
        if abs(Q_sym[i, i]) > 1e-12:
            qubo_dict[(i, i)] = float(Q_sym[i, i])
        for j in range(i + 1, n):
            val = 2.0 * float(Q_sym[i, j])
            if abs(val) > 1e-12:
                qubo_dict[(i, j)] = val

    bqm = dimod.BinaryQuadraticModel.from_qubo(qubo_dict)
    backend_used = "dwave_sa_sampler"
    if use_qpu:
        try:
            from dwave.system import DWaveSampler, EmbeddingComposite

            sampler = EmbeddingComposite(DWaveSampler())
            sampleset = sampler.sample(bqm, num_reads=num_reads)
            backend_used = "dwave_qpu"
        except Exception:
            sampler = SimulatedAnnealingSampler()
            sampleset = sampler.sample(bqm, num_reads=num_reads, seed=seed)
    else:
        sampler = SimulatedAnnealingSampler()
        sampleset = sampler.sample(bqm, num_reads=num_reads, seed=seed)

    best_sample = sampleset.first.sample
    x_sol = np.array([float(best_sample.get(i, 0)) for i in range(n)], dtype=float)
    return _finalize_result(
        x_sol,
        Q_sym,
        U,
        A,
        t0,
        "Ocean SA sampler (classical)",
        R=R,
        PB=PB,
        metadata={"backend": backend_used},
    )


class _PPOActorCritic(nn.Module):
    def __init__(self, state_dim: int, num_aps: int, hidden: int = 64) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
        )
        self.actor = nn.Linear(hidden, num_aps)
        self.critic = nn.Linear(hidden, 1)

    def forward(self, s: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.backbone(s)
        return self.actor(h), self.critic(h).squeeze(-1)


class _BaseRLAssociator:
    """Shared contextual state builder and rollout helper for PPO and DQN associators."""

    def __init__(self, num_aps: int, lam_h: float = 0.3) -> None:
        self.num_aps = num_aps
        self.lam_h = lam_h
        self.state_dim = 5 * num_aps + 1

    def _build_user_state(
        self,
        u: int,
        U: int,
        R: np.ndarray,
        PB: np.ndarray,
        prev: Optional[np.ndarray],
        loads: np.ndarray,
    ) -> np.ndarray:
        A = self.num_aps
        exp_r = (R[u] * (1.0 - PB[u])) / 150.0
        raw_r = R[u] / 150.0
        pb_u = PB[u]
        prev_oh = np.zeros(A, dtype=np.float32)
        if prev is not None:
            prev_oh[int(prev[u])] = 1.0
        load_frac = loads.astype(np.float32) / max(1, U)
        u_feat = np.array([U / 40.0], dtype=np.float32)
        return np.concatenate([exp_r, raw_r, pb_u, prev_oh, load_frac, u_feat]).astype(np.float32)


class PPOAssociator(_BaseRLAssociator):
    """Contextual PPO policy for sequential multi-user Li-Fi/Wi-Fi association."""

    def __init__(self, num_aps: int, lam_h: float = 0.3, hidden: int = 96) -> None:
        super().__init__(num_aps=num_aps, lam_h=lam_h)
        self.net = _PPOActorCritic(self.state_dim, num_aps, hidden=hidden)
        self.trained_episodes: int = 0

    def select_assignments(
        self,
        R: np.ndarray,
        PB: np.ndarray,
        prev: Optional[np.ndarray],
        deterministic: bool = True,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        U, A = R.shape
        loads = np.zeros(A, dtype=float)
        assign = np.zeros(U, dtype=int)
        self.net.eval()
        with torch.no_grad():
            for u in range(U):
                s = torch.from_numpy(self._build_user_state(u, U, R, PB, prev, loads)).unsqueeze(0)
                logits, _ = self.net(s)
                if deterministic:
                    a = int(torch.argmax(logits, dim=-1).item())
                else:
                    probs = torch.softmax(logits, dim=-1).squeeze(0).numpy()
                    a = int((rng or np.random.default_rng()).choice(A, p=probs))
                assign[u] = a
                loads[a] += 1.0
        return assign

    def train_on_simulator(
        self,
        cfg: ExperimentConfig,
        episodes: int = 120,
        steps_per_ep: int = 25,
        lr: float = 2e-3,
        seed: int = 42,
    ) -> List[float]:
        """Train PPO policy directly on physical channel + RWP mobility rollouts."""
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, episodes))
        A = cfg.channel.num_aps
        mu_lifi = cfg.qubo.mu_lifi
        mu_wifi = cfg.qubo.mu_wifi
        ep_rewards: List[float] = []

        self.net.train()
        for ep in range(episodes):
            trace = RandomWaypointMobility(cfg.mobility, cfg.channel, seed=seed + ep).simulate(
                steps_per_ep
            )
            U = trace.positions.shape[1]
            prev = None
            states, actions, old_logps, rewards, values = [], [], [], [], []

            for t in range(steps_per_ep):
                snap = evaluate_channel_snapshot(
                    trace.positions[t], trace.orientations[t], cfg.channel, cfg.crowd_density, rng=rng
                )
                R = snap.rate_mbps
                PB = snap.block_prob
                W = (R * (1.0 - PB)) / (float((R * (1.0 - PB)).max()) + 1e-9)
                loads = np.zeros(A, dtype=float)
                assign = np.zeros(U, dtype=int)

                for u in range(U):
                    s_np = self._build_user_state(u, U, R, PB, prev, loads)
                    s_t = torch.from_numpy(s_np).unsqueeze(0)
                    logits, val = self.net(s_t)
                    dist = torch.distributions.Categorical(logits=logits.squeeze(0))
                    act = dist.sample()
                    a = int(act.item())
                    # Exact marginal QUBO utility matching build_qubo objective
                    m_a = mu_wifi if a == A - 1 else mu_lifi
                    cong_pen = m_a * (2.0 * loads[a] + 1.0)
                    ho_pen = self.lam_h if (prev is not None and a != int(prev[u])) else 0.0
                    rew = float(W[u, a]) - ho_pen - cong_pen

                    assign[u] = a
                    loads[a] += 1.0
                    states.append(s_np)
                    actions.append(a)
                    old_logps.append(float(dist.log_prob(act).item()))
                    values.append(float(val.item()))
                    rewards.append(rew)

                prev = assign

            ep_rewards.append(float(np.mean(rewards)))
            S = torch.tensor(np.array(states), dtype=torch.float32)
            ACT = torch.tensor(actions, dtype=torch.long)
            OLD_LP = torch.tensor(old_logps, dtype=torch.float32)
            RET = torch.tensor(rewards, dtype=torch.float32)
            ADV = RET - torch.tensor(values, dtype=torch.float32)
            ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)

            for _ in range(5):
                logits, vals = self.net(S)
                dist = torch.distributions.Categorical(logits=logits)
                new_lp = dist.log_prob(ACT)
                ratio = torch.exp(new_lp - OLD_LP)
                surr1 = ratio * ADV
                surr2 = torch.clamp(ratio, 0.8, 1.2) * ADV
                loss = (
                    -torch.min(surr1, surr2).mean()
                    + 0.5 * nn.functional.mse_loss(vals, RET)
                    - 0.01 * dist.entropy().mean()
                )
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
            scheduler.step()

        self.trained_episodes += episodes
        self.net.eval()
        return ep_rewards


class DQNAssociator(_BaseRLAssociator):
    """Contextual DQN Q-network baseline with replay buffer and target network."""

    def __init__(self, num_aps: int, lam_h: float = 0.3, hidden: int = 96) -> None:
        super().__init__(num_aps=num_aps, lam_h=lam_h)
        self.qnet = nn.Sequential(
            nn.Linear(self.state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_aps),
        )
        self.trained_episodes: int = 0

    def select_assignments(
        self,
        R: np.ndarray,
        PB: np.ndarray,
        prev: Optional[np.ndarray],
        deterministic: bool = True,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        U, A = R.shape
        loads = np.zeros(A, dtype=float)
        assign = np.zeros(U, dtype=int)
        self.qnet.eval()
        with torch.no_grad():
            for u in range(U):
                s = torch.from_numpy(self._build_user_state(u, U, R, PB, prev, loads)).unsqueeze(0)
                q_vals = self.qnet(s).squeeze(0)
                if deterministic:
                    a = int(torch.argmax(q_vals).item())
                else:
                    a = int((rng or np.random.default_rng()).integers(0, A))
                assign[u] = a
                loads[a] += 1.0
        return assign

    def train_on_simulator(
        self,
        cfg: ExperimentConfig,
        episodes: int = 120,
        steps_per_ep: int = 25,
        lr: float = 1e-3,
        seed: int = 42,
    ) -> List[float]:
        from collections import deque

        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        opt = torch.optim.Adam(self.qnet.parameters(), lr=lr)
        A = cfg.channel.num_aps
        mu_lifi = cfg.qubo.mu_lifi
        mu_wifi = cfg.qubo.mu_wifi
        replay_s: deque = deque(maxlen=15_000)
        replay_a: deque = deque(maxlen=15_000)
        replay_r: deque = deque(maxlen=15_000)
        ep_rewards: List[float] = []

        self.qnet.train()
        for ep in range(episodes):
            eps = max(0.05, 0.6 * (1.0 - ep / max(1, episodes)))
            trace = RandomWaypointMobility(cfg.mobility, cfg.channel, seed=seed + ep).simulate(
                steps_per_ep
            )
            U = trace.positions.shape[1]
            prev = None
            ep_r = []

            for t in range(steps_per_ep):
                snap = evaluate_channel_snapshot(
                    trace.positions[t], trace.orientations[t], cfg.channel, cfg.crowd_density, rng=rng
                )
                R, PB = snap.rate_mbps, snap.block_prob
                W = (R * (1.0 - PB)) / (float((R * (1.0 - PB)).max()) + 1e-9)
                loads = np.zeros(A, dtype=float)
                assign = np.zeros(U, dtype=int)
                for u in range(U):
                    s_np = self._build_user_state(u, U, R, PB, prev, loads)
                    if rng.random() < eps:
                        a = int(rng.integers(0, A))
                    else:
                        with torch.no_grad():
                            a = int(torch.argmax(self.qnet(torch.from_numpy(s_np).unsqueeze(0))).item())
                    m_a = mu_wifi if a == A - 1 else mu_lifi
                    rew = float(W[u, a]) - (
                        self.lam_h if (prev is not None and a != int(prev[u])) else 0.0
                    ) - m_a * (2.0 * loads[a] + 1.0)
                    assign[u] = a
                    loads[a] += 1.0
                    replay_s.append(s_np)
                    replay_a.append(a)
                    replay_r.append(rew)
                    ep_r.append(rew)
                prev = assign

            ep_rewards.append(float(np.mean(ep_r)))
            if len(replay_s) >= 128:
                s_arr = np.array(replay_s, dtype=np.float32)
                a_arr = np.array(replay_a, dtype=np.int64)
                r_arr = np.array(replay_r, dtype=np.float32)
                for _ in range(10):
                    idx = rng.integers(0, len(s_arr), size=min(256, len(s_arr)))
                    S = torch.from_numpy(s_arr[idx])
                    ACT = torch.from_numpy(a_arr[idx])
                    REW = torch.from_numpy(r_arr[idx])
                    q_pred = self.qnet(S).gather(1, ACT.unsqueeze(1)).squeeze(1)
                    loss = nn.functional.smooth_l1_loss(q_pred, REW)
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.qnet.parameters(), 1.0)
                    opt.step()

        self.trained_episodes += episodes
        self.qnet.eval()
        return ep_rewards


def solve_rl(
    R: np.ndarray,
    PB: np.ndarray,
    prev: Optional[np.ndarray],
    policy: PPOAssociator | DQNAssociator,
    Q: Optional[np.ndarray] = None,
) -> SolverResult:
    """Inference with a trained PPOAssociator or DQNAssociator policy."""
    t0 = time.perf_counter()
    U, A = R.shape
    assign = policy.select_assignments(R, PB, prev, deterministic=True)
    x = assign_to_binary(assign, A)
    e = qubo_energy(Q, x) if Q is not None else 0.0
    name = "dqn" if isinstance(policy, DQNAssociator) else "ppo"
    return SolverResult(
        x=x,
        assign=assign,
        energy=e,
        repaired_energy=e,
        violations=0,
        runtime_s=time.perf_counter() - t0,
        solver_name=name,
    )


def _run_sub_solver(
    sub_solver: str,
    Q_sub: np.ndarray,
    u_sub: int,
    A: int,
    init_sub: Optional[np.ndarray],
    seed: int,
    R_sub: Optional[np.ndarray],
    PB_sub: Optional[np.ndarray],
    sub_kwargs: Dict[str, Any],
) -> SolverResult:
    if sub_solver == "sa":
        return solve_sa(Q_sub, U=u_sub, A=A, init=init_sub, seed=seed, R=R_sub, PB=PB_sub, **sub_kwargs)
    if sub_solver == "brute":
        return solve_brute(Q_sub, U=u_sub, A=A, R=R_sub, PB=PB_sub)
    if sub_solver == "ilp":
        return solve_ilp(Q_sub, U=u_sub, A=A, R=R_sub, PB=PB_sub, **sub_kwargs)
    if sub_solver == "ga":
        return solve_ga(Q_sub, U=u_sub, A=A, init=init_sub, seed=seed, R=R_sub, PB=PB_sub, **sub_kwargs)
    if sub_solver == "qaoa":
        return solve_qaoa(Q_sub, U=u_sub, A=A, init=init_sub, seed=seed, R=R_sub, PB=PB_sub, **sub_kwargs)
    if sub_solver == "dwave":
        return solve_dwave(Q_sub, U=u_sub, A=A, seed=seed, R=R_sub, PB=PB_sub, **sub_kwargs)
    raise ValueError(f"Unsupported sub_solver: {sub_solver}")


def solve_zone_decomposed(
    Q: np.ndarray,
    U: int,
    A: int,
    positions: np.ndarray,
    room_size: float,
    sub_solver: str = "sa",
    zone_grid: int = 2,
    border_margin: float = 1.0,
    max_sub_users: int = 3,
    init: Optional[np.ndarray] = None,
    seed: int = 0,
    R: Optional[np.ndarray] = None,
    PB: Optional[np.ndarray] = None,
    sub_kwargs: Optional[Dict[str, Any]] = None,
) -> SolverResult:
    """Room-zone decomposition QUBO solver with border-user re-optimization.

    1. Groups users by spatial room zone.
    2. Solves each zone's conditional sub-QUBO separately (splitting into micro-batches
       of <= max_sub_users if required by QAOA qubit budgets or exact brute force).
    3. Re-optimizes border users near zone boundaries with interior assignments fixed.
    """
    t0 = time.perf_counter()
    Q_sym = 0.5 * (Q + Q.T)
    kwargs = dict(sub_kwargs or {})

    if init is not None:
        x_curr = (np.asarray(init, dtype=float) >= 0.5).astype(float)
    elif R is not None:
        pb_eff = 0.0 if PB is None else PB
        greedy_assign = np.argmax(R * (1.0 - pb_eff), axis=1)
        x_curr = assign_to_binary(greedy_assign, A)
    else:
        x_curr = assign_to_binary(np.zeros(U, dtype=int), A)

    zones = assign_room_zones(positions, room_size, zone_grid=zone_grid)
    total_raw_viol = 0

    def solve_user_group(users: np.ndarray, step_seed: int) -> None:
        nonlocal total_raw_viol
        if len(users) == 0:
            return
        limit = max_sub_users if sub_solver in ("qaoa", "brute") else len(users)
        for start in range(0, len(users), limit):
            batch = users[start : start + limit]
            var_idx = [int(u * A + a) for u in batch for a in range(A)]
            Q_sub, _ = extract_subqubo(Q_sym, var_idx, x_curr)
            init_sub = x_curr[var_idx] if init is not None else None
            R_sub = R[batch] if R is not None else None
            PB_sub = PB[batch] if PB is not None else None
            sub_res = _run_sub_solver(
                sub_solver,
                Q_sub,
                len(batch),
                A,
                init_sub,
                step_seed + start,
                R_sub,
                PB_sub,
                kwargs,
            )
            total_raw_viol += sub_res.violations
            x_curr[var_idx] = assign_to_binary(sub_res.assign, A)

    # Phase 1: Solve each room zone
    for z in np.unique(zones):
        u_zone = np.where(zones == z)[0]
        solve_user_group(u_zone, seed + int(z) * 17)

    # Phase 2: Re-optimize border users with interior assignments fixed
    border_mask = identify_border_users(
        positions, room_size, zone_grid=zone_grid, border_margin=border_margin
    )
    border_users = np.where(border_mask)[0]
    if len(border_users) > 0:
        solve_user_group(border_users, seed + 999)

    assign = decode(x_curr, U, A, R=R, PB=PB)
    x_final = assign_to_binary(assign, A)
    e = qubo_energy(Q_sym, x_final)
    return SolverResult(
        x=x_final,
        assign=assign,
        energy=e,
        repaired_energy=e,
        violations=total_raw_viol,
        runtime_s=time.perf_counter() - t0,
        solver_name=f"decomposed_{sub_solver}",
        metadata={
            "num_zones": int(len(np.unique(zones))),
            "num_border_users": int(len(border_users)),
            "sub_solver": sub_solver,
        },
    )
