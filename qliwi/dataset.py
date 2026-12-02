"""Reproducible time-series dataset generator and causal sequence builder."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Dict, Tuple
import numpy as np

from .channel import evaluate_channel_snapshot
from .config import ChannelConfig, ExperimentConfig
from .mobility import RandomWaypointMobility

FEATURE_DIM = 19


@dataclass
class DatasetBundle:
    """Multi-episode time-series dataset for mobility, channel, blockage, and associations."""

    positions: np.ndarray            # (E, T, U, 2)
    velocities: np.ndarray           # (E, T, U, 2)
    speeds: np.ndarray               # (E, T, U)
    orientations: np.ndarray         # (E, T, U, 2)
    lifi_gain: np.ndarray            # (E, T, U, K)
    wifi_gain: np.ndarray            # (E, T, U)
    channel_gain: np.ndarray         # (E, T, U, A)
    sinr_db: np.ndarray              # (E, T, U, A)
    rate_mbps: np.ndarray            # (E, T, U, A)
    physical_block_prob: np.ndarray  # (E, T, U, A)
    blockage_events: np.ndarray      # (E, T, U, A) uint8 in {0, 1}
    associations: np.ndarray         # (E, T, U) int64 AP indices
    handover_events: np.ndarray      # (E, T, U) uint8 in {0, 1}
    ap_positions: np.ndarray         # (A, 2)
    seeds: np.ndarray                # (E,)
    room_size: float
    dt_s: float

    def save(self, path: str | Path) -> Path:
        """Save dataset arrays to compressed .npz and metadata to .meta.json."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_path,
            positions=self.positions,
            velocities=self.velocities,
            speeds=self.speeds,
            orientations=self.orientations,
            lifi_gain=self.lifi_gain,
            wifi_gain=self.wifi_gain,
            channel_gain=self.channel_gain,
            sinr_db=self.sinr_db,
            rate_mbps=self.rate_mbps,
            physical_block_prob=self.physical_block_prob,
            blockage_events=self.blockage_events,
            associations=self.associations,
            handover_events=self.handover_events,
            ap_positions=self.ap_positions,
            seeds=self.seeds,
            room_size=np.array([self.room_size], dtype=float),
            dt_s=np.array([self.dt_s], dtype=float),
        )
        meta_path = out_path.with_suffix(".meta.json")
        meta = {
            "episodes": int(self.positions.shape[0]),
            "steps": int(self.positions.shape[1]),
            "users": int(self.positions.shape[2]),
            "aps": int(self.channel_gain.shape[3]),
            "room_size": float(self.room_size),
            "dt_s": float(self.dt_s),
            "seeds": [int(s) for s in self.seeds],
            "mean_blockage_rate": float(self.blockage_events.mean()),
            "mean_handover_rate": float(self.handover_events[:, 1:].mean())
            if self.handover_events.shape[1] > 1
            else 0.0,
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> "DatasetBundle":
        """Load dataset arrays from a saved .npz archive."""
        with np.load(path, allow_pickle=False) as d:
            return cls(
                positions=d["positions"],
                velocities=d["velocities"],
                speeds=d["speeds"],
                orientations=d["orientations"],
                lifi_gain=d["lifi_gain"],
                wifi_gain=d["wifi_gain"],
                channel_gain=d["channel_gain"],
                sinr_db=d["sinr_db"],
                rate_mbps=d["rate_mbps"],
                physical_block_prob=d["physical_block_prob"],
                blockage_events=d["blockage_events"],
                associations=d["associations"],
                handover_events=d["handover_events"],
                ap_positions=d["ap_positions"],
                seeds=d["seeds"],
                room_size=float(d["room_size"][0]),
                dt_s=float(d["dt_s"][0]),
            )


def step_blockage_markov(
    prev_block: np.ndarray | None,
    phys_prob: np.ndarray,
    persistence: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample correlated Gilbert-Elliott blockage events with stationary mean `phys_prob`."""
    if prev_block is None:
        return (rng.random(phys_prob.shape) < phys_prob).astype(np.uint8)
    alpha = float(np.clip(persistence, 0.0, 0.99))
    trans_prob = alpha * prev_block + (1.0 - alpha) * phys_prob
    return (rng.random(phys_prob.shape) < trans_prob).astype(np.uint8)


def get_all_ap_positions(chan_cfg: ChannelConfig) -> np.ndarray:
    """Return stacked (A, 2) array of Li-Fi AP coordinates followed by Wi-Fi AP coordinate."""
    return np.vstack([chan_cfg.get_lifi_positions(), chan_cfg.get_wifi_position()[None, :]])


def build_step_pair_features(
    positions: np.ndarray,
    velocities: np.ndarray,
    speeds: np.ndarray,
    orientations: np.ndarray,
    channel_gain: np.ndarray,
    sinr_db: np.ndarray,
    rate_mbps: np.ndarray,
    blockage_events: np.ndarray,
    associations: np.ndarray,
    handover_events: np.ndarray,
    ap_positions: np.ndarray,
    room_size: float,
) -> np.ndarray:
    """Build (U, A, FEATURE_DIM) causal per-pair feature tensor for one time step."""
    U, A = channel_gain.shape
    feats = np.zeros((U, A, FEATURE_DIM), dtype=np.float32)

    px = (positions[:, 0:1] / room_size)  # (U, 1)
    py = (positions[:, 1:2] / room_size)
    vx = velocities[:, 0:1]
    vy = velocities[:, 1:2]
    sp = speeds[:, None]
    theta_norm = orientations[:, 0:1] / (np.pi / 2.0)
    sin_w = np.sin(orientations[:, 1:2])
    cos_w = np.cos(orientations[:, 1:2])

    dx = (ap_positions[None, :, 0] - positions[:, None, 0]) / room_size  # (U, A)
    dy = (ap_positions[None, :, 1] - positions[:, None, 1]) / room_size
    dist_m = np.sqrt(
        (ap_positions[None, :, 0] - positions[:, None, 0]) ** 2
        + (ap_positions[None, :, 1] - positions[:, None, 1]) ** 2
    )
    dist_norm = dist_m / room_size
    # Radial velocity toward AP (positive when approaching)
    rad_vel = (
        (ap_positions[None, :, 0] - positions[:, None, 0]) * vx
        + (ap_positions[None, :, 1] - positions[:, None, 1]) * vy
    ) / np.maximum(dist_m, 1e-3)

    log_gain = np.log10(np.maximum(channel_gain, 1e-15)) / 15.0
    sinr_norm = np.clip(sinr_db, -20.0, 60.0) / 40.0
    rate_norm = np.clip(rate_mbps, 0.0, 300.0) / 200.0

    assoc_onehot = np.zeros((U, A), dtype=np.float32)
    assoc_onehot[np.arange(U), associations] = 1.0
    ho_mat = np.broadcast_to(handover_events[:, None], (U, A))
    is_wifi = np.zeros((U, A), dtype=np.float32)
    is_wifi[:, -1] = 1.0

    feats[:, :, 0] = px
    feats[:, :, 1] = py
    feats[:, :, 2] = vx
    feats[:, :, 3] = vy
    feats[:, :, 4] = sp
    feats[:, :, 5] = theta_norm
    feats[:, :, 6] = sin_w
    feats[:, :, 7] = cos_w
    feats[:, :, 8] = dx
    feats[:, :, 9] = dy
    feats[:, :, 10] = dist_norm
    feats[:, :, 11] = rad_vel
    feats[:, :, 12] = log_gain
    feats[:, :, 13] = sinr_norm
    feats[:, :, 14] = rate_norm
    feats[:, :, 15] = blockage_events.astype(np.float32)
    feats[:, :, 16] = assoc_onehot
    feats[:, :, 17] = ho_mat.astype(np.float32)
    feats[:, :, 18] = is_wifi
    return feats


def generate_episode(cfg: ExperimentConfig, seed: int) -> Dict[str, np.ndarray]:
    """Simulate a single reproducible episode and collect time-series observations."""
    rng = np.random.default_rng(seed)
    mob = RandomWaypointMobility(cfg.mobility, cfg.channel, rng=rng)
    trace = mob.simulate(cfg.mobility.num_steps)

    T = trace.positions.shape[0]
    U = trace.positions.shape[1]
    K = cfg.channel.num_lifi_aps
    A = cfg.channel.num_aps

    lifi_gain = np.zeros((T, U, K), dtype=np.float32)
    wifi_gain = np.zeros((T, U), dtype=np.float32)
    channel_gain = np.zeros((T, U, A), dtype=np.float32)
    sinr_db = np.zeros((T, U, A), dtype=np.float32)
    rate_mbps = np.zeros((T, U, A), dtype=np.float32)
    phys_pb = np.zeros((T, U, A), dtype=np.float32)
    blockage = np.zeros((T, U, A), dtype=np.uint8)
    associations = np.zeros((T, U), dtype=np.int64)
    handovers = np.zeros((T, U), dtype=np.uint8)

    prev_block = None
    prev_assoc = None
    # Smoothly correlated shadowing per user for Wi-Fi
    shadow_db = rng.normal(0.0, cfg.channel.wifi_shadowing_std_db, size=U)

    for t in range(T):
        if cfg.channel.wifi_shadowing_std_db > 0.0:
            shadow_db = 0.85 * shadow_db + np.sqrt(1.0 - 0.85 ** 2) * rng.normal(
                0.0, cfg.channel.wifi_shadowing_std_db, size=U
            )
        snap = evaluate_channel_snapshot(
            trace.positions[t],
            trace.orientations[t],
            cfg.channel,
            crowd_density=cfg.crowd_density,
            shadowing_db=shadow_db,
            rng=rng,
        )
        b_t = step_blockage_markov(
            prev_block, snap.block_prob, cfg.channel.block_persistence, rng
        )
        prev_block = b_t

        # Reference association policy for dataset logging (reliability-weighted expected rate + hysteresis)
        expected_rate = snap.rate_mbps * (1.0 - snap.block_prob)
        if prev_assoc is not None:
            scores = expected_rate.copy()
            scores[np.arange(U), prev_assoc] *= 1.15
            assoc_t = np.argmax(scores, axis=1)
            handovers[t] = (assoc_t != prev_assoc).astype(np.uint8)
        else:
            assoc_t = np.argmax(expected_rate, axis=1)
        prev_assoc = assoc_t

        lifi_gain[t] = snap.lifi_gain
        wifi_gain[t] = snap.wifi_gain
        channel_gain[t, :, :K] = snap.lifi_gain
        channel_gain[t, :, -1] = snap.wifi_gain
        sinr_db[t] = snap.sinr_db
        rate_mbps[t] = snap.rate_mbps
        phys_pb[t] = snap.block_prob
        blockage[t] = b_t
        associations[t] = assoc_t

    return {
        "positions": trace.positions.astype(np.float32),
        "velocities": trace.velocities.astype(np.float32),
        "speeds": trace.speeds.astype(np.float32),
        "orientations": trace.orientations.astype(np.float32),
        "lifi_gain": lifi_gain,
        "wifi_gain": wifi_gain,
        "channel_gain": channel_gain,
        "sinr_db": sinr_db,
        "rate_mbps": rate_mbps,
        "physical_block_prob": phys_pb,
        "blockage_events": blockage,
        "associations": associations,
        "handover_events": handovers,
    }


def generate_dataset(
    cfg: ExperimentConfig,
    num_episodes: int = 12,
    base_seed: int = 1000,
    save_path: str | Path | None = None,
) -> DatasetBundle:
    """Generate a multi-episode DatasetBundle with reproducible seeds."""
    seeds = np.array([base_seed + i for i in range(num_episodes)], dtype=np.int64)
    episodes = [generate_episode(cfg, int(s)) for s in seeds]

    bundle = DatasetBundle(
        positions=np.stack([ep["positions"] for ep in episodes], axis=0),
        velocities=np.stack([ep["velocities"] for ep in episodes], axis=0),
        speeds=np.stack([ep["speeds"] for ep in episodes], axis=0),
        orientations=np.stack([ep["orientations"] for ep in episodes], axis=0),
        lifi_gain=np.stack([ep["lifi_gain"] for ep in episodes], axis=0),
        wifi_gain=np.stack([ep["wifi_gain"] for ep in episodes], axis=0),
        channel_gain=np.stack([ep["channel_gain"] for ep in episodes], axis=0),
        sinr_db=np.stack([ep["sinr_db"] for ep in episodes], axis=0),
        rate_mbps=np.stack([ep["rate_mbps"] for ep in episodes], axis=0),
        physical_block_prob=np.stack([ep["physical_block_prob"] for ep in episodes], axis=0),
        blockage_events=np.stack([ep["blockage_events"] for ep in episodes], axis=0),
        associations=np.stack([ep["associations"] for ep in episodes], axis=0),
        handover_events=np.stack([ep["handover_events"] for ep in episodes], axis=0),
        ap_positions=get_all_ap_positions(cfg.channel).astype(np.float32),
        seeds=seeds,
        room_size=float(cfg.channel.room_size),
        dt_s=float(cfg.mobility.dt_s),
    )
    if save_path is not None:
        bundle.save(save_path)
    return bundle


def extract_pair_sequences(
    bundle: DatasetBundle, window_k: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert DatasetBundle into causal (X, y, episode_ids) sliding-window samples.

    For target slot t in [window_k, T-1], input window uses strictly slots [t-window_k, ..., t-1].
    """
    E, T, U, A = bundle.channel_gain.shape
    if T <= window_k:
        raise ValueError(f"Episode steps T={T} must exceed window_k={window_k}")

    all_X = []
    all_y = []
    all_ep = []

    for e in range(E):
        step_feats = np.zeros((T, U, A, FEATURE_DIM), dtype=np.float32)
        for t in range(T):
            step_feats[t] = build_step_pair_features(
                positions=bundle.positions[e, t],
                velocities=bundle.velocities[e, t],
                speeds=bundle.speeds[e, t],
                orientations=bundle.orientations[e, t],
                channel_gain=bundle.channel_gain[e, t],
                sinr_db=bundle.sinr_db[e, t],
                rate_mbps=bundle.rate_mbps[e, t],
                blockage_events=bundle.blockage_events[e, t],
                associations=bundle.associations[e, t],
                handover_events=bundle.handover_events[e, t],
                ap_positions=bundle.ap_positions,
                room_size=bundle.room_size,
            )

        # Build windows: (T - k, U, A, k, F) -> flatten (T-k)*U*A samples
        for t in range(window_k, T):
            win = np.transpose(step_feats[t - window_k : t], (1, 2, 0, 3))  # (U, A, k, F)
            all_X.append(win.reshape(U * A, window_k, FEATURE_DIM))
            all_y.append(bundle.blockage_events[e, t].reshape(U * A).astype(np.float32))
            all_ep.append(np.full(U * A, e, dtype=np.int64))

    X = np.concatenate(all_X, axis=0)
    y = np.concatenate(all_y, axis=0)
    ep_ids = np.concatenate(all_ep, axis=0)
    return X, y, ep_ids
