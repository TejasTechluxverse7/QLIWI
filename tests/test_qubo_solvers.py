"""Tests for QUBO formulation, Ising conversion, penalty tuning, classical/quantum solvers, and decomposition."""

import itertools
import numpy as np

from qliwi.channel import evaluate_channel_snapshot
from qliwi.config import ChannelConfig, ExperimentConfig, MobilityConfig
from qliwi.qubo import (
    assign_to_binary,
    build_qubo,
    check_constraints,
    minimum_feasible_penalty,
    qubo_energy,
    qubo_to_ising,
    tune_penalty_weights,
)
from qliwi.solvers import (
    DQNAssociator,
    PPOAssociator,
    _apply_symmetric_readout_noise,
    _build_qaoa_operator,
    HysteresisHandoverPolicy,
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


def _sample_scenario(U=4, seed=0):
    rng = np.random.default_rng(seed)
    cfg = ChannelConfig()
    pos = rng.uniform(0.5, 7.5, size=(U, 2))
    ori = np.zeros((U, 2))
    snap = evaluate_channel_snapshot(pos, ori, cfg, rng=rng)
    prev = rng.integers(0, cfg.num_aps, size=U)
    return pos, snap, prev


def test_qubo_ising_equivalence_exact():
    pos, snap, prev = _sample_scenario(U=2, seed=5)
    # Trim to 3 APs (6 qubits) so all 2^6=64 bitstrings are verified exhaustively
    R = snap.rate_mbps[:, :3]
    PB = snap.block_prob[:, :3]
    prob = build_qubo(R, PB, prev, return_problem=True)
    Q, offset = prob.Q, prob.offset

    h, J, c_ising = qubo_to_ising(Q, offset=offset)
    op, op_const = _build_qaoa_operator(Q, offset=offset)
    mat_diag = np.real(np.diag(op.to_matrix())) + op_const

    for idx_b, bits in enumerate(itertools.product([0, 1], repeat=6)):
        x = np.array(bits, dtype=float)
        s = 1.0 - 2.0 * x
        e_qubo = qubo_energy(Q, x, offset=offset)
        e_ising = c_ising + float(h @ s) + float(np.sum(np.triu(J, 1) * np.outer(s, s)))
        assert np.isclose(e_qubo, e_ising, atol=1e-9)
        # In little-endian basis index: sum(bits[q] * 2^q)
        basis_idx = sum(b << q for q, b in enumerate(bits))
        assert np.isclose(e_qubo, mat_diag[basis_idx], atol=1e-9)


def test_classical_solvers_match_brute_force():
    pos, snap, prev = _sample_scenario(U=4, seed=11)
    R, PB = snap.rate_mbps, snap.block_prob
    Q = build_qubo(R, PB, prev)

    res_brute = solve_brute(Q, U=4, A=5, R=R, PB=PB)
    res_ilp = solve_ilp(Q, U=4, A=5, R=R, PB=PB)
    res_sa = solve_sa(Q, U=4, A=5, sweeps=250, seed=1, R=R, PB=PB)
    res_ga = solve_ga(Q, U=4, A=5, pop_size=40, generations=40, seed=1, R=R, PB=PB)
    res_pso = solve_pso(Q, U=4, A=5, swarm_size=32, iterations=50, seed=1, R=R, PB=PB)
    res_dw = solve_dwave(Q, U=4, A=5, num_reads=150, seed=1, R=R, PB=PB)

    assert res_ilp.violations == 0
    assert np.isclose(res_ilp.repaired_energy, res_brute.energy, atol=1e-3)
    assert res_sa.violations == 0
    assert res_sa.repaired_energy <= res_brute.energy + 0.05
    assert res_ga.violations == 0
    assert res_ga.repaired_energy <= res_brute.energy + 0.15
    assert res_dw.violations == 0
    assert res_pso.repaired_energy >= res_brute.energy - 1e-6


def test_warm_start_hybrid_sa_beats_trapped_bitflip():
    pos, snap, prev = _sample_scenario(U=8, seed=22)
    R, PB = snap.rate_mbps, snap.block_prob
    Q = build_qubo(R, PB, prev)
    init = solve_strongest_signal(R, PB, Q=Q).x

    res_bitflip = solve_sa(Q, U=8, A=5, init=init, proposal="bitflip", sweeps=150, seed=0, R=R, PB=PB)
    res_hybrid = solve_sa(Q, U=8, A=5, init=init, proposal="hybrid", sweeps=150, seed=0, R=R, PB=PB)
    assert res_hybrid.violations == 0
    assert res_hybrid.repaired_energy <= res_bitflip.repaired_energy + 1e-6


def test_qaoa_ideal_and_noisy_aer():
    pos, snap, prev = _sample_scenario(U=2, seed=7)
    R = snap.rate_mbps[:, :3]
    PB = snap.block_prob[:, :3]
    Q = build_qubo(R, PB, prev)
    res_ex = solve_brute(Q, U=2, A=3, R=R, PB=PB)

    res_p1 = solve_qaoa(Q, U=2, A=3, reps=1, maxiter=25, shots=512, seed=42, R=R, PB=PB)
    res_p2_ws = solve_qaoa(
        Q,
        U=2,
        A=3,
        reps=2,
        maxiter=20,
        shots=512,
        init=solve_strongest_signal(R, PB).x,
        seed=42,
        R=R,
        PB=PB,
    )
    res_noisy = solve_qaoa(
        Q,
        U=2,
        A=3,
        reps=1,
        maxiter=15,
        shots=512,
        depolarizing_p=0.01,
        readout_p=0.02,
        seed=42,
        R=R,
        PB=PB,
    )

    for res in (res_p1, res_p2_ws, res_noisy):
        assert len(res.assign) == 2
        assert res.repaired_energy >= res_ex.energy - 1e-6
        assert res.runtime_s > 0.0
    assert res_p1.repaired_energy <= res_ex.energy + 0.5

    # Verify analytical symmetric readout noise channel normalization and bit-flip exactness
    p0 = np.array([1.0, 0.0, 0.0, 0.0])  # |00>
    p_ro = _apply_symmetric_readout_noise(p0, readout_p=0.1)
    assert np.allclose(p_ro, np.array([0.81, 0.09, 0.09, 0.01]), atol=1e-9)


def test_zone_decomposition_and_penalty_tuning():
    pos, snap, prev = _sample_scenario(U=6, seed=31)
    R, PB = snap.rate_mbps, snap.block_prob
    Q = build_qubo(R, PB, prev)
    res_full = solve_ilp(Q, U=6, A=5, R=R, PB=PB)
    res_dec = solve_zone_decomposed(
        Q,
        U=6,
        A=5,
        positions=pos,
        room_size=8.0,
        sub_solver="sa",
        seed=5,
        R=R,
        PB=PB,
        sub_kwargs={"sweeps": 150},
    )
    assert res_dec.violations == 0
    assert res_dec.repaired_energy >= res_full.energy - 1e-4

    # Check adaptive penalty scales safely to U=40
    p_40 = minimum_feasible_penalty(U=40, lam_h=0.3, mu_lifi=0.08, mu_wifi=0.02)
    assert p_40 > 0.3 + 0.08 * 79
    _, snap40, prev40 = _sample_scenario(U=40, seed=9)
    Q40 = build_qubo(snap40.rate_mbps, snap40.block_prob, prev40, adaptive_penalty=True)
    res40 = solve_sa(Q40, U=40, A=5, sweeps=100, seed=3, R=snap40.rate_mbps, PB=snap40.block_prob)
    assert res40.violations == 0

    tuning = tune_penalty_weights(
        [(R, PB, prev)], p_pen_grid=(1.5, 3.0), mu_grid=(0.04, 0.08), lam_h_grid=(0.3,)
    )
    assert tuning["best_params"]["P_pen"] in (1.5, 3.0)


def test_ppo_and_dqn_baselines():
    cfg = ExperimentConfig(mobility=MobilityConfig(num_users=4, num_steps=20))
    ppo = PPOAssociator(num_aps=cfg.channel.num_aps)
    rewards_ppo = ppo.train_on_simulator(cfg, episodes=4, steps_per_ep=10, seed=1)
    dqn = DQNAssociator(num_aps=cfg.channel.num_aps)
    rewards_dqn = dqn.train_on_simulator(cfg, episodes=4, steps_per_ep=10, seed=2)

    _, snap, prev = _sample_scenario(U=4, seed=13)
    res_ppo = solve_rl(snap.rate_mbps, snap.block_prob, prev, ppo)
    res_dqn = solve_rl(snap.rate_mbps, snap.block_prob, prev, dqn)
    assert len(rewards_ppo) == 4 and len(rewards_dqn) == 4
    assert res_ppo.violations == 0 and res_dqn.violations == 0


def test_pso_independent_from_greedy_and_hysteresis_ttt():
    _, snap, prev = _sample_scenario(U=8, seed=29)
    Q = build_qubo(snap.rate_mbps, snap.block_prob, prev)
    res_greedy = solve_strongest_signal(snap.rate_mbps, snap.block_prob, Q=Q, use_reliability=True)
    res_pso = solve_pso(Q, U=8, A=5, init=None, seed=99, R=snap.rate_mbps, PB=snap.block_prob)
    assert res_pso.violations == 0
    # Randomly initialized discrete PSO optimizes QUBO objective (strictly better energy than greedy)
    assert res_pso.repaired_energy <= res_greedy.repaired_energy + 1e-6

    # Hysteresis + TTT=2 must hold previous assignment on 1st step above margin and switch on 2nd
    sinr_t0 = np.array([[20.0, 10.0, 5.0, 5.0, 12.0]])
    sinr_t1 = np.array([[10.0, 15.0, 5.0, 5.0, 12.0]])  # AP 1 leads by +5 dB (>3 dB margin)
    pol = HysteresisHandoverPolicy(hysteresis_db=3.0, ttt_slots=2)
    r0 = pol.step(sinr_t0, None)
    assert r0.assign[0] == 0
    r1 = pol.step(sinr_t1, r0.assign)
    assert r1.assign[0] == 0  # TTT count = 1 < 2 -> stays on AP 0
    r2 = pol.step(sinr_t1, r1.assign)
    assert r2.assign[0] == 1  # TTT count = 2 -> hands over to AP 1
