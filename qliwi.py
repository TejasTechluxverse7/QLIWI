"""
QLIWI starter: reliability- and handover-aware Li-Fi/Wi-Fi AP assignment as QUBO.
Solvers: simulated annealing (quantum-inspired), brute force (small), strongest-signal baseline.
Swap `solve_sa` for QAOA / D-Wave (see README notes at bottom).
Requires: numpy only.
"""
import numpy as np, itertools, time

rng = np.random.default_rng(0)

# ---------------- 1. System model ----------------
ROOM = 8.0; H = 2.5           # room size (m), ceiling-user height diff (m)
LIFI_APS = np.array([[x, y] for x in (2, 6) for y in (2, 6)], float)  # 4 LEDs
A = len(LIFI_APS) + 1         # last index = Wi-Fi AP
WIFI_RATE = 150.0             # Mbps shared
FOV = np.deg2rad(60)

def lifi_rate(pos, ap):
    """Lambertian LOS -> simplified Shannon rate (Mbps). Replace with full SINR model."""
    d = np.sqrt(np.sum((pos - ap) ** 2) + H ** 2)
    cos_phi = H / d
    if np.arccos(cos_phi) > FOV: return 0.0
    m = 1.0                                    # Lambertian order
    gain = (m + 1) / (2 * np.pi * d ** 2) * cos_phi ** (m + 1) * 1e-4 * 1e3
    snr = 1e4 * gain ** 2 * 1e3
    return 20.0 * np.log2(1 + snr)             # 20 MHz bandwidth

def block_prob(pos, ap, density):
    """Blockage grows with distance and crowd density (replace by learned predictor)."""
    d = np.linalg.norm(pos - ap)
    return float(np.clip(density * (0.05 + 0.08 * d), 0, 0.95))

def rate_matrix(P, density):
    U = len(P); R = np.zeros((U, A)); PB = np.zeros((U, A))
    for u in range(U):
        for a in range(A - 1):
            R[u, a] = lifi_rate(P[u], LIFI_APS[a]); PB[u, a] = block_prob(P[u], LIFI_APS[a], density)
        R[u, -1] = WIFI_RATE / 4; PB[u, -1] = 0.02
    return R, PB

# ---------------- 2. QUBO formulation ----------------
def build_qubo(R, PB, prev, lam_h=0.3, P_pen=3.0, mu=0.08, mu_w=0.02):
    """x[u,a] -> index u*A+a.  Symmetric Q so that E = x^T Q x."""
    U = R.shape[0]; n = U * A; Q = np.zeros((n, n))
    W = R * (1 - PB); W = W / (W.max() + 1e-9)        # expected, reliability-weighted reward
    idx = lambda u, a: u * A + a
    def add(i, j, c):
        if i == j: Q[i, i] += c
        else: Q[i, j] += c / 2; Q[j, i] += c / 2
    for u in range(U):
        for a in range(A):
            i = idx(u, a)
            add(i, i, -W[u, a])                              # throughput reward
            if prev is not None and a != prev[u]: add(i, i, lam_h)   # handover penalty
            add(i, i, -P_pen)                                # one-hot: P(sum x - 1)^2
            for b in range(a + 1, A): add(i, idx(u, b), 2 * P_pen)
    for a in range(A):                                       # congestion: mu (sum_u x_ua)^2
        m = mu_w if a == A - 1 else mu
        for u in range(U):
            add(idx(u, a), idx(u, a), m)
            for v in range(u + 1, U): add(idx(u, a), idx(v, a), 2 * m)
    return Q

def decode(x, U):
    X = x.reshape(U, A); return np.argmax(X, axis=1)

# ---------------- 3. Solvers ----------------
def solve_sa(Q, sweeps=300, T0=2.0, T1=0.01, init=None):
    n = len(Q); x = (init.copy() if init is not None else rng.integers(0, 2, n)).astype(float)
    diag = np.diag(Q).copy(); best, bestE = x.copy(), x @ Q @ x
    E = bestE
    for s in range(sweeps):
        T = T0 * (T1 / T0) ** (s / sweeps)
        for i in rng.permutation(n):
            dE = (1 - 2 * x[i]) * (diag[i] + 2 * (Q[i] @ x - Q[i, i] * x[i]))
            if dE < 0 or rng.random() < np.exp(-dE / T):
                x[i] = 1 - x[i]; E += dE
                if E < bestE: bestE, best = E, x.copy()
    return best

def solve_brute(Q, U):
    """Exact on tiny instances: enumerate one-AP-per-user assignments (optimality-gap reference)."""
    bestE, best = np.inf, None
    for combo in itertools.product(range(A), repeat=U):
        x = np.zeros(U * A)
        for u, a in enumerate(combo): x[u * A + a] = 1
        E = x @ Q @ x
        if E < bestE: bestE, best = E, combo
    return np.array(best), bestE

def strongest_signal(R, PB): return np.argmax(R, axis=1)

def warm_start_from(assign, U):
    x = np.zeros(U * A)
    for u, a in enumerate(assign): x[u * A + a] = 1
    return x

# ---------------- 4. Simulation loop ----------------
def evaluate(assign, R, PB):
    """Realized throughput: Li-Fi link dies if blocked; Wi-Fi shared among its users."""
    tp = 0.0; n_w = max(1, np.sum(assign == A - 1))
    for u, a in enumerate(assign):
        if a == A - 1: tp += WIFI_RATE / n_w
        else:
            n_a = np.sum(assign == a)
            if rng.random() > PB[u, a]: tp += R[u, a] / n_a
    return tp

def run(method, U=8, T=60, speed=0.5, density=1.0, seed=1):
    global rng; rng = np.random.default_rng(seed)
    P = rng.uniform(0, ROOM, (U, 2)); prev = None; tps, hos = [], 0
    for t in range(T):
        P = np.clip(P + rng.normal(0, speed, P.shape), 0, ROOM)
        R, PB = rate_matrix(P, density)
        if method == "strongest": assign = strongest_signal(R, PB)
        else:
            Q = build_qubo(R, PB, prev, lam_h=0.0 if method == "qubo_nohand" else 0.3)
            init = warm_start_from(strongest_signal(R, PB), U) if method == "qubo_warm" else None
            assign = decode(solve_sa(Q, init=init), U)
        if prev is not None: hos += np.sum(assign != prev)
        tps.append(evaluate(assign, R, PB)); prev = assign
    return np.mean(tps), hos / (U * (T - 1))

if __name__ == "__main__":
    # sanity check: SA vs exact on a tiny instance
    P = rng.uniform(0, ROOM, (4, 2)); R, PB = rate_matrix(P, 1.0); Q = build_qubo(R, PB, None)
    a_ex, E_ex = solve_brute(Q, 4); x = solve_sa(Q); print("optimality gap:", x @ Q @ x - E_ex)
    # method comparison over seeds
    for m in ["strongest", "qubo_nohand", "qubo", "qubo_warm"]:
        res = np.array([run(m, seed=s) for s in range(5)])
        print(f"{m:12s} throughput {res[:,0].mean():7.1f} ± {res[:,0].std():5.1f} Mbps | handover rate {res[:,1].mean():.3f}")
