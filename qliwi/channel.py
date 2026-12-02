"""Physical Lambertian VLC (Li-Fi) and indoor IEEE 802.11 Wi-Fi channel models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import numpy as np

from .config import ChannelConfig

# Physical constants (SI)
BOLTZMANN_K = 1.380649e-23  # J/K
ELECTRON_Q = 1.602176634e-19  # C
SPEED_OF_LIGHT = 299792458.0  # m/s


@dataclass
class ChannelSnapshot:
    """Instantaneous physical channel state across all users and APs."""

    lifi_gain: np.ndarray        # (U, K) optical DC channel gain H_LOS(0)
    wifi_gain: np.ndarray        # (U,) linear RF channel gain |h|^2
    sinr_linear: np.ndarray      # (U, A) linear SINR (electrical for Li-Fi, RF for Wi-Fi)
    sinr_db: np.ndarray          # (U, A) SINR in dB
    rate_mbps: np.ndarray        # (U, A) achievable per-link capacity (Mbps)
    block_prob: np.ndarray       # (U, A) physical blockage/outage probability in [0, 1]
    noise_var_lifi: np.ndarray   # (U, K) total Li-Fi electrical noise variance (A^2)
    ici_power_lifi: np.ndarray   # (U, K) Li-Fi co-channel interference power (A^2)


def lambertian_order(semi_angle_deg: float) -> float:
    """Compute Lambertian emission order m = -ln(2) / ln(cos(Phi_{1/2}))."""
    phi_half = np.deg2rad(semi_angle_deg)
    return float(-np.log(2.0) / np.log(np.cos(phi_half)))


def concentrator_gain(fov_deg: float, refractive_index: float) -> float:
    """Non-imaging optical concentrator gain g(psi) = n_c^2 / sin^2(Psi_c)."""
    fov_rad = np.deg2rad(fov_deg)
    return float((refractive_index ** 2) / (np.sin(fov_rad) ** 2))


def compute_lifi_channel_gains(
    positions: np.ndarray,
    orientations: np.ndarray,
    cfg: ChannelConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute 3D Lambertian LOS optical channel gains H_LOS(0) for all (U, K) pairs.

    Args:
        positions: (U, 2) user horizontal coordinates (m).
        orientations: (U, 2) array of (tilt_theta_rad, azimuth_omega_rad).
        cfg: ChannelConfig with LED and photodetector geometry.

    Returns:
        gain: (U, K) optical DC gain.
        cos_phi: (U, K) cosine of irradiance angle.
        cos_psi: (U, K) cosine of receiver incidence angle.
    """
    aps = cfg.get_lifi_positions()  # (K, 2)
    dx = aps[None, :, 0] - positions[:, None, 0]  # (U, K) from UE to AP
    dy = aps[None, :, 1] - positions[:, None, 1]  # (U, K)
    dz = cfg.ceiling_height_diff
    dist = np.sqrt(dx ** 2 + dy ** 2 + dz ** 2)  # (U, K)

    # LED points straight downward: irradiance vector (-dx, -dy, -dz) dot (0, 0, -1) / d = dz / d
    cos_phi = np.clip(dz / dist, 0.0, 1.0)

    # UE receiver normal n_ue = (sin(theta)cos(omega), sin(theta)sin(omega), cos(theta))
    theta = orientations[:, 0:1]  # (U, 1)
    omega = orientations[:, 1:2]  # (U, 1)
    nx = np.sin(theta) * np.cos(omega)
    ny = np.sin(theta) * np.sin(omega)
    nz = np.cos(theta)
    cos_psi = (dx * nx + dy * ny + dz * nz) / dist

    fov_rad = np.deg2rad(cfg.fov_deg)
    psi = np.arccos(np.clip(cos_psi, -1.0, 1.0))
    in_fov = (cos_psi > 0.0) & (psi <= fov_rad)

    m = lambertian_order(cfg.lifi_semi_angle_deg)
    g_c = concentrator_gain(cfg.fov_deg, cfg.concentrator_ri)
    ts = cfg.optical_filter_gain

    gain = np.where(
        in_fov,
        ((m + 1.0) * cfg.pd_area_m2 / (2.0 * np.pi * (dist ** 2)))
        * (cos_phi ** m)
        * ts
        * g_c
        * np.maximum(cos_psi, 0.0),
        0.0,
    )
    return gain, cos_phi, cos_psi


def compute_lifi_noise_and_sinr(
    gain: np.ndarray,
    cfg: ChannelConfig,
    tx_powers_w: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute Li-Fi shot + thermal + ambient noise, ICI, SINR, and DCO-OFDM rate.

    Noise model follows Komine & Nakagawa (IEEE Trans. Consum. Electron., 2004).
    Achievable optical IM/DD capacity uses the DCO-OFDM lower bound:
        R = 0.5 * B * log2(1 + (e / (2 * pi)) * SINR)
    """
    u_count, k_count = gain.shape
    if tx_powers_w is None:
        p_tx = np.full(k_count, cfg.lifi_tx_power_w, dtype=float)
    else:
        p_tx = np.asarray(tx_powers_w, dtype=float)

    # Received electrical signal photocurrents (U, K)
    rx_optical_w = gain * p_tx[None, :]  # (U, K)
    eff_resp = cfg.oe_conversion_factor * cfg.pd_responsivity_a_w
    elec_power = (eff_resp * rx_optical_w) ** 2  # (U, K) in A^2

    # Co-channel Inter-Cell Interference (ICI) according to frequency reuse grouping
    reuse = max(1, int(cfg.frequency_reuse))
    if reuse == 1:
        total_elec = np.sum(elec_power, axis=1, keepdims=True)
        ici_power = np.maximum(0.0, total_elec - elec_power) * cfg.ici_factor
        total_rx_opt = np.sum(rx_optical_w, axis=1, keepdims=True)
    else:
        # Assign APs cyclically to `reuse` orthogonal optical sub-bands
        groups = np.arange(k_count) % reuse
        ici_power = np.zeros_like(elec_power)
        total_rx_opt = np.zeros_like(rx_optical_w)
        for g in range(reuse):
            mask = (groups == g)[None, :]
            g_elec = np.sum(elec_power * mask, axis=1, keepdims=True)
            g_opt = np.sum(rx_optical_w * mask, axis=1, keepdims=True)
            ici_power += mask * np.maximum(0.0, g_elec - elec_power) * cfg.ici_factor
            total_rx_opt += mask * g_opt

    # Effective baseband noise bandwidth for DCO-OFDM (0.5 * modulation BW if Nyquist)
    bw_noise = 0.5 * cfg.lifi_bandwidth_hz

    # Shot noise: signal + ambient background photocurrent
    shot_var = (
        2.0
        * ELECTRON_Q
        * (cfg.pd_responsivity_a_w * total_rx_opt + cfg.ambient_photocurrent_a * cfg.noise_bw_factor_i2)
        * bw_noise
    )
    if shot_var.shape[1] == 1:
        shot_var = np.broadcast_to(shot_var, (u_count, k_count)).copy()

    # Thermal noise: feedback + FET channel noise (Komine & Nakagawa Eq. 9)
    eta_a = cfg.pd_capacitance_per_area * cfg.pd_area_m2
    thermal_var_scalar = (
        (8.0 * np.pi * BOLTZMANN_K * cfg.temperature_k / cfg.fet_open_loop_gain)
        * eta_a
        * cfg.noise_bw_factor_i2
        * (bw_noise ** 2)
        + (
            16.0
            * (np.pi ** 2)
            * BOLTZMANN_K
            * cfg.temperature_k
            * cfg.fet_channel_noise_factor
            / cfg.fet_transconductance_s
        )
        * (eta_a ** 2)
        * cfg.noise_bw_factor_i3
        * (bw_noise ** 3)
    )
    noise_var = cfg.noise_scale * (shot_var + thermal_var_scalar)

    sinr = elec_power / np.maximum(ici_power + noise_var, 1e-30)
    # DCO-OFDM achievable rate (Mbps)
    rate_mbps = (0.5 * cfg.lifi_bandwidth_hz / 1e6) * np.log2(
        1.0 + (np.e / (2.0 * np.pi)) * sinr
    )
    return noise_var, ici_power, sinr, rate_mbps


def compute_wifi_channel(
    positions: np.ndarray,
    cfg: ChannelConfig,
    shadowing_db: Optional[np.ndarray] = None,
    rng: Optional[np.random.Generator] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute indoor IEEE 802.11ax Wi-Fi gain, SNR, and link capacity (Mbps)."""
    wifi_pos = cfg.get_wifi_position()
    dx = positions[:, 0] - wifi_pos[0]
    dy = positions[:, 1] - wifi_pos[1]
    d = np.maximum(np.sqrt(dx ** 2 + dy ** 2 + cfg.ceiling_height_diff ** 2), 1.0)

    # Free-space path loss at 1 m + indoor breakpoint slope (TGax indoor model)
    fspl_1m = 20.0 * np.log10(4.0 * np.pi * cfg.wifi_carrier_hz / SPEED_OF_LIGHT)
    bp = cfg.wifi_breakpoint_m
    pl_db = np.where(
        d <= bp,
        fspl_1m + 20.0 * np.log10(d),
        fspl_1m + 20.0 * np.log10(bp) + 35.0 * np.log10(d / bp),
    )

    if shadowing_db is None:
        if rng is not None and cfg.wifi_shadowing_std_db > 0.0:
            shadowing_db = rng.normal(0.0, cfg.wifi_shadowing_std_db, size=len(positions))
        else:
            shadowing_db = np.zeros(len(positions), dtype=float)

    rx_power_dbm = cfg.wifi_tx_power_dbm - pl_db + shadowing_db
    # Thermal noise floor in dBm: -174 dBm/Hz + 10*log10(B) + NF
    noise_dbm = -174.0 + 10.0 * np.log10(cfg.wifi_bandwidth_hz) + cfg.wifi_noise_figure_db
    # Apply noise_scale consistently in dB
    noise_dbm += 10.0 * np.log10(max(cfg.noise_scale, 1e-12))

    snr_db = rx_power_dbm - noise_dbm
    snr_linear = 10.0 ** (snr_db / 10.0)
    wifi_gain = 10.0 ** ((-pl_db + shadowing_db) / 10.0)

    raw_rate = cfg.wifi_mac_efficiency * (cfg.wifi_bandwidth_hz / 1e6) * np.log2(1.0 + snr_linear)
    rate_mbps = np.minimum(raw_rate, cfg.wifi_max_rate_mbps)
    return wifi_gain, snr_linear, rate_mbps


def compute_physical_block_prob(
    positions: np.ndarray,
    orientations: np.ndarray,
    cos_psi: np.ndarray,
    cfg: ChannelConfig,
    crowd_density: float = 1.0,
) -> np.ndarray:
    """Compute instantaneous physical blockage/occlusion probability (U, A).

    Blockage likelihood increases with 2D distance (more human blockers along the path),
    severe device tilt, and out-of-FOV condition; Wi-Fi retains low RF blockage.
    """
    aps = cfg.get_lifi_positions()
    horiz_dist = np.linalg.norm(positions[:, None, :] - aps[None, :, :], axis=2)  # (U, K)
    theta = np.abs(orientations[:, 0:1])  # (U, 1) rad

    p_lifi = crowd_density * (
        cfg.base_block_prob
        + cfg.block_dist_coeff * horiz_dist
        + cfg.block_tilt_coeff * (theta / (np.pi / 2.0))
    )
    # Out-of-FOV links are effectively unavailable (probability 0.99)
    p_lifi = np.where(cos_psi > np.cos(np.deg2rad(cfg.fov_deg)), p_lifi, 0.99)
    p_lifi = np.clip(p_lifi, 0.0, 0.99)

    p_wifi = np.full((len(positions), 1), np.clip(cfg.wifi_block_prob * crowd_density, 0.0, 0.5))
    return np.hstack([p_lifi, p_wifi])


def evaluate_channel_snapshot(
    positions: np.ndarray,
    orientations: np.ndarray,
    cfg: ChannelConfig,
    crowd_density: float = 1.0,
    shadowing_db: Optional[np.ndarray] = None,
    rng: Optional[np.random.Generator] = None,
    tx_powers_w: Optional[np.ndarray] = None,
) -> ChannelSnapshot:
    """Evaluate full hybrid Li-Fi + Wi-Fi channel gains, SINRs, rates, and blockage probs."""
    lifi_gain, _, cos_psi = compute_lifi_channel_gains(positions, orientations, cfg)
    noise_var, ici_power, sinr_lifi, rate_lifi = compute_lifi_noise_and_sinr(
        lifi_gain, cfg, tx_powers_w=tx_powers_w
    )
    wifi_gain, sinr_wifi, rate_wifi = compute_wifi_channel(
        positions, cfg, shadowing_db=shadowing_db, rng=rng
    )

    sinr_linear = np.hstack([sinr_lifi, sinr_wifi[:, None]])
    sinr_db = 10.0 * np.log10(np.maximum(sinr_linear, 1e-12))
    rate_mbps = np.hstack([rate_lifi, rate_wifi[:, None]])
    block_prob = compute_physical_block_prob(
        positions, orientations, cos_psi, cfg, crowd_density=crowd_density
    )

    return ChannelSnapshot(
        lifi_gain=lifi_gain,
        wifi_gain=wifi_gain,
        sinr_linear=sinr_linear,
        sinr_db=sinr_db,
        rate_mbps=rate_mbps,
        block_prob=block_prob,
        noise_var_lifi=noise_var,
        ici_power_lifi=ici_power,
    )


def lifi_rate(
    pos: np.ndarray,
    ap: np.ndarray,
    cfg: Optional[ChannelConfig] = None,
    tilt_rad: float = 0.0,
    azimuth_rad: float = 0.0,
) -> float:
    """Single-link Lambertian VLC rate (Mbps) helper replacing starter `lifi_rate`."""
    if cfg is None:
        cfg = ChannelConfig()
    local_cfg = ChannelConfig(**{**cfg.__dict__, "lifi_ap_positions": np.asarray([ap], dtype=float)})
    snap = evaluate_channel_snapshot(
        positions=np.asarray([pos], dtype=float),
        orientations=np.array([[tilt_rad, azimuth_rad]], dtype=float),
        cfg=local_cfg,
    )
    return float(snap.rate_mbps[0, 0])
