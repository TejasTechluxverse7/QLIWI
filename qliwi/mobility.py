"""Random Waypoint (RWP) mobility and correlated device orientation models."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .config import ChannelConfig, MobilityConfig


@dataclass
class MobilityTrace:
    """Time-series mobility trace for U users over T discrete time slots."""

    positions: np.ndarray      # (T, U, 2) coordinates in meters
    velocities: np.ndarray     # (T, U, 2) velocity vectors in m/s
    speeds: np.ndarray         # (T, U) scalar speeds in m/s
    orientations: np.ndarray   # (T, U, 2) (tilt_theta_rad, azimuth_omega_rad)
    waypoints: np.ndarray      # (T, U, 2) active waypoints
    paused: np.ndarray         # (T, U) boolean pause indicator
    dt_s: float                # Time-step duration (s)


class RandomWaypointMobility:
    """2D Random Waypoint Mobility Model with AR(1) device tilt & heading orientation."""

    def __init__(
        self,
        mob_cfg: MobilityConfig,
        chan_cfg: ChannelConfig,
        rng: np.random.Generator | None = None,
        seed: int = 0,
    ) -> None:
        self.mob_cfg = mob_cfg
        self.chan_cfg = chan_cfg
        self.rng = rng if rng is not None else np.random.default_rng(seed)

    def _sample_points(self, count: int) -> np.ndarray:
        m = self.mob_cfg.boundary_margin
        hi = self.chan_cfg.room_size - m
        if hi <= m:
            raise ValueError("boundary_margin must be smaller than room_size / 2")
        return self.rng.uniform(m, hi, size=(count, 2))

    def _sample_speeds(self, count: int) -> np.ndarray:
        return self.rng.uniform(
            self.mob_cfg.min_speed_mps, self.mob_cfg.max_speed_mps, size=count
        )

    def simulate(self, num_steps: int | None = None) -> MobilityTrace:
        """Generate a complete T-step Random Waypoint mobility trajectory."""
        T = int(num_steps if num_steps is not None else self.mob_cfg.num_steps)
        U = int(self.mob_cfg.num_users)
        dt = float(self.mob_cfg.dt_s)

        pos = self._sample_points(U)
        wp = self._sample_points(U)
        speed_cmd = self._sample_speeds(U)
        pause_rem = np.zeros(U, dtype=int)

        # Initialize tilt & azimuth orientation
        mean_theta = np.deg2rad(self.chan_cfg.tilt_mean_deg)
        std_theta = np.deg2rad(self.chan_cfg.tilt_std_deg)
        max_theta = np.deg2rad(self.chan_cfg.tilt_max_deg)
        rho = float(self.chan_cfg.orientation_ar_rho)

        theta = np.clip(self.rng.normal(mean_theta, std_theta, size=U), 0.0, max_theta)
        delta_init = wp - pos
        omega = np.arctan2(delta_init[:, 1], delta_init[:, 0])

        positions = np.zeros((T, U, 2), dtype=float)
        velocities = np.zeros((T, U, 2), dtype=float)
        speeds = np.zeros((T, U), dtype=float)
        orientations = np.zeros((T, U, 2), dtype=float)
        waypoints = np.zeros((T, U, 2), dtype=float)
        paused = np.zeros((T, U), dtype=bool)

        for t in range(T):
            vel = np.zeros((U, 2), dtype=float)
            is_paused = pause_rem > 0

            for u in range(U):
                if pause_rem[u] > 0:
                    pause_rem[u] -= 1
                    if pause_rem[u] == 0:
                        wp[u] = self._sample_points(1)[0]
                        speed_cmd[u] = float(self._sample_speeds(1)[0])
                    continue

                diff = wp[u] - pos[u]
                dist = float(np.linalg.norm(diff))
                step_dist = float(speed_cmd[u] * dt)

                if dist <= 1e-12 or dist <= step_dist:
                    vel[u] = diff / max(dt, 1e-9)
                    pos[u] = wp[u].copy()
                    if self.rng.random() < self.mob_cfg.pause_prob:
                        pause_rem[u] = int(
                            self.rng.integers(
                                self.mob_cfg.min_pause_steps,
                                self.mob_cfg.max_pause_steps + 1,
                            )
                        )
                    else:
                        wp[u] = self._sample_points(1)[0]
                        speed_cmd[u] = float(self._sample_speeds(1)[0])
                else:
                    direction = diff / dist
                    vel[u] = direction * speed_cmd[u]
                    pos[u] = pos[u] + vel[u] * dt

            # AR(1) evolution of polar tilt angle around mean_theta
            innov_std = std_theta * np.sqrt(max(0.0, 1.0 - rho ** 2))
            theta = np.clip(
                mean_theta + rho * (theta - mean_theta) + self.rng.normal(0.0, innov_std, size=U),
                0.0,
                max_theta,
            )

            # Azimuth follows walking direction smoothly when moving; drifts slightly when paused
            sp = np.linalg.norm(vel, axis=1)
            moving = sp > 1e-6
            target_omega = np.where(moving, np.arctan2(vel[:, 1], vel[:, 0]), omega)
            # Shortest angular difference
            ang_diff = np.arctan2(np.sin(target_omega - omega), np.cos(target_omega - omega))
            omega = omega + (1.0 - rho) * ang_diff + self.rng.normal(0.0, 0.08, size=U)
            omega = np.arctan2(np.sin(omega), np.cos(omega))

            positions[t] = pos
            velocities[t] = vel
            speeds[t] = sp
            orientations[t, :, 0] = theta
            orientations[t, :, 1] = omega
            waypoints[t] = wp
            paused[t] = is_paused

        return MobilityTrace(
            positions=positions,
            velocities=velocities,
            speeds=speeds,
            orientations=orientations,
            waypoints=waypoints,
            paused=paused,
            dt_s=dt,
        )
