"""Configuration dataclasses and documented physical constants for QLIWI."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple
import numpy as np


@dataclass
class ChannelConfig:
    """Physical parameters for the indoor hybrid Li-Fi (VLC) + Wi-Fi network."""

    # Geometry
    room_size: float = 8.0             # Room width/length (m)
    ceiling_height_diff: float = 2.5   # Vertical separation H between APs and UE plane (m)
    lifi_grid_side: int = 2            # 2x2 = 4 Li-Fi LEDs by default (configurable for AP sweeps)
    lifi_ap_positions: np.ndarray | None = None  # Optional explicit (K, 2) Li-Fi AP coordinates

    # Li-Fi / VLC optical transmitter & receiver (IEEE VLC standards)
    lifi_tx_power_w: float = 10.0          # Optical transmit power per LED AP (W)
    lifi_semi_angle_deg: float = 60.0      # LED half-power semi-angle Phi_{1/2} (deg), -> m = 1.0
    pd_area_m2: float = 1e-4               # Photodiode active area A_pd (1 cm^2 = 1e-4 m^2)
    pd_responsivity_a_w: float = 0.53      # Silicon PIN photodiode responsivity R_pd (A/W)
    optical_filter_gain: float = 1.0       # Optical bandpass filter gain T_s
    concentrator_ri: float = 1.5           # Optical concentrator refractive index n_c
    fov_deg: float = 60.0                  # Receiver half-angle Field of View Psi_c (deg)
    lifi_bandwidth_hz: float = 40e6        # LED electrical modulation bandwidth (40 MHz -> 20 MHz effective DCO-OFDM BW)
    oe_conversion_factor: float = 0.5      # DCO-OFDM optical-to-electrical modulation scale kappa
    frequency_reuse: int = 1               # 1 = full co-channel ICI from neighboring LEDs
    ici_factor: float = 1.0                # Scaling on co-channel interference (1.0 = physical full ICI)

    # Physical noise parameters (Komine & Nakagawa 2004; Soltani et al. 2019)
    ambient_photocurrent_a: float = 740e-6 # Background ambient light current I_bg (A), e.g., 740 uA indoor office
    noise_bw_factor_i2: float = 0.562      # Noise-bandwidth factor I_2
    noise_bw_factor_i3: float = 0.0868     # Noise-bandwidth factor I_3
    temperature_k: float = 295.0           # Receiver temperature T_k (K)
    fet_open_loop_gain: float = 10.0       # Open-loop voltage gain G_ol
    pd_capacitance_per_area: float = 1.12e-6  # Fixed capacitance per unit area eta (F/m^2 = 112 pF/cm^2)
    fet_channel_noise_factor: float = 1.5  # FET channel noise factor Gamma
    fet_transconductance_s: float = 0.03   # FET transconductance g_m (30 mS)
    noise_scale: float = 1.0               # Multiplier for noise-level sensitivity sweeps

    # Random device orientation (tilt polar & azimuth)
    tilt_mean_deg: float = 20.0            # Mean polar tilt angle theta from vertical (deg)
    tilt_std_deg: float = 10.0             # Std dev of polar tilt angle (deg)
    tilt_max_deg: float = 60.0             # Truncation cap for tilt angle (deg)
    orientation_ar_rho: float = 0.85       # Temporal AR(1) correlation for smooth orientation evolution

    # Wi-Fi (IEEE 802.11ax indoor 5 GHz)
    wifi_ap_pos: Tuple[float, float] | None = None
    wifi_tx_power_dbm: float = 20.0        # 100 mW EIRP
    wifi_carrier_hz: float = 5.0e9         # 5 GHz band
    wifi_bandwidth_hz: float = 40.0e6      # 40 MHz channel
    wifi_noise_figure_db: float = 7.0      # Receiver noise figure (dB)
    wifi_breakpoint_m: float = 5.0         # Indoor TGax breakpoint distance (m)
    wifi_shadowing_std_db: float = 2.0     # Log-normal shadowing std (dB)
    wifi_mac_efficiency: float = 0.55      # MAC/protocol overhead efficiency
    wifi_max_rate_mbps: float = 200.0      # Practical single-stream/2-stream ceiling (Mbps)

    # Dynamic blockage model parameters (used as ground-truth physical blockage process)
    base_block_prob: float = 0.03          # Baseline LOS occlusion probability
    block_dist_coeff: float = 0.055        # Distance sensitivity per meter
    block_tilt_coeff: float = 0.15         # Orientation-induced self/hand blockage sensitivity
    block_persistence: float = 0.72        # Temporal Markov persistence of occlusion state
    wifi_block_prob: float = 0.01          # RF Wi-Fi outage/deep-fade probability

    def get_lifi_positions(self) -> np.ndarray:
        """Return (K, 2) array of Li-Fi LED AP coordinates inside the room."""
        if self.lifi_ap_positions is not None:
            return np.asarray(self.lifi_ap_positions, dtype=float)
        g = self.lifi_grid_side
        step = self.room_size / g
        coords = np.linspace(step / 2.0, self.room_size - step / 2.0, g)
        return np.array([[x, y] for x in coords for y in coords], dtype=float)

    def get_wifi_position(self) -> np.ndarray:
        """Return (2,) array for the Wi-Fi AP coordinate (room center by default)."""
        if self.wifi_ap_pos is not None:
            return np.asarray(self.wifi_ap_pos, dtype=float)
        return np.array([self.room_size / 2.0, self.room_size / 2.0], dtype=float)

    @property
    def num_lifi_aps(self) -> int:
        return len(self.get_lifi_positions())

    @property
    def num_aps(self) -> int:
        return self.num_lifi_aps + 1  # Last AP index is always Wi-Fi


@dataclass
class MobilityConfig:
    """Random Waypoint (RWP) mobility parameters."""

    num_users: int = 8
    num_steps: int = 120
    dt_s: float = 0.5                  # Slot duration (s)
    min_speed_mps: float = 0.4         # Minimum walking speed (m/s)
    max_speed_mps: float = 1.6         # Maximum walking speed (m/s)
    pause_prob: float = 0.15           # Probability of pausing at a waypoint
    min_pause_steps: int = 1
    max_pause_steps: int = 4
    boundary_margin: float = 0.25      # Keep waypoints inside room walls (m)


@dataclass
class PredictorConfig:
    """PyTorch LSTM and baseline blockage predictor hyperparameters."""

    window_k: int = 8                  # Lookback window length k time slots
    hidden_size: int = 32
    num_layers: int = 2
    dropout: float = 0.15
    batch_size: int = 128
    epochs: int = 20
    lr: float = 1e-3
    weight_decay: float = 1e-4
    val_fraction: float = 0.2
    test_fraction: float = 0.2
    checkpoint_path: str = "artifacts/checkpoints/lstm_blockage.pt"


@dataclass
class QuboConfig:
    """QUBO objective & solver configuration (preserving starter defaults)."""

    lam_h: float = 0.3                 # Handover penalty weight
    p_pen: float = 3.0                 # One-hot constraint penalty P_pen
    mu_lifi: float = 0.08              # Li-Fi AP load/congestion penalty mu
    mu_wifi: float = 0.02              # Wi-Fi AP load/congestion penalty mu_w
    reliability_exponent: float = 1.0  # Weighting on (1 - PB)
    sa_sweeps: int = 160
    sa_t0: float = 2.0
    sa_t1: float = 0.01
    qaoa_reps: int = 1                 # QAOA circuit depth p in {1, 2, 3}
    qaoa_maxiter: int = 60
    qaoa_shots: int = 1024
    qaoa_depolarizing_p: float = 0.0   # Optional depolarizing noise probability
    qaoa_readout_p: float = 0.0        # Optional readout bit-flip probability


@dataclass
class RefineConfig:
    """CVXPY convex post-association power / time-slot refinement settings."""

    min_rate_mbps: float = 2.0         # Per-user minimum QoS rate constraint (Mbps)
    eps: float = 1e-3                  # Smoothing epsilon in sum log(R_u + eps)
    lifi_max_power_w: float = 12.0     # Per-AP total power budget (W)
    lifi_min_power_w: float = 1.0      # Minimum illumination constraint per LED (W)
    wifi_total_power_w: float = 0.1    # Wi-Fi total transmit power budget (W)
    active_power_w: float = 10.0       # Nominal active Li-Fi AP power for energy metric (W)
    idle_power_w: float = 2.0          # Dimmed idle LED power (W)
    wifi_active_power_w: float = 2.0   # Wi-Fi AP radio + baseband active power (W)
    ue_lifi_rx_power_w: float = 0.15   # UE Li-Fi receiver power (W)
    ue_wifi_rx_power_w: float = 0.35   # UE Wi-Fi receiver power (W)
    handover_energy_j: float = 0.05    # Signaling energy per handover event (J)
    vertical_handover_ms: float = 50.0 # Inter-RAT Li-Fi <-> Wi-Fi service interruption (ms)
    horizontal_handover_ms: float = 15.0  # Intra-RAT Li-Fi <-> Li-Fi handover interruption (ms)


@dataclass
class ExperimentConfig:
    """Top-level reproducible experiment configuration.

    Definitions:
      - Link-level blockage rate: fraction of (t, u, a) user-AP links occluded (B[t,u,a] == 1).
      - User-level outage probability: fraction of (t, u) user slots with realized
        serving rate < outage_threshold_mbps.
    """

    seed: int = 42
    num_seeds: int = 20
    crowd_density: float = 1.0
    outage_threshold_mbps: float = 2.0
    hysteresis_db: float = 3.0
    ttt_slots: int = 2
    rl_train_episodes: int = 120
    channel: ChannelConfig = field(default_factory=ChannelConfig)
    mobility: MobilityConfig = field(default_factory=MobilityConfig)
    predictor: PredictorConfig = field(default_factory=PredictorConfig)
    qubo: QuboConfig = field(default_factory=QuboConfig)
    refine: RefineConfig = field(default_factory=RefineConfig)
