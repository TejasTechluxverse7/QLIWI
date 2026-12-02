"""Unit tests for physical VLC/WiFi channel and Random Waypoint mobility models."""

import numpy as np

from qliwi.channel import (
    concentrator_gain,
    evaluate_channel_snapshot,
    lambertian_order,
    lifi_rate,
)
from qliwi.config import ChannelConfig, MobilityConfig
from qliwi.mobility import RandomWaypointMobility


def test_lambertian_order_and_concentrator():
    assert np.isclose(lambertian_order(60.0), 1.0, atol=1e-6)
    g = concentrator_gain(60.0, 1.5)
    assert np.isclose(g, 1.5 ** 2 / (np.sin(np.deg2rad(60.0)) ** 2), atol=1e-6)


def test_fov_cutoff_and_tilt_effect():
    cfg = ChannelConfig()
    # Directly below AP (2, 2) with zero tilt -> high rate
    r_center = lifi_rate(np.array([2.0, 2.0]), np.array([2.0, 2.0]), cfg, tilt_rad=0.0)
    assert r_center > 50.0

    # Far corner (8, 8) relative to (2, 2): horizontal dist = sqrt(72)=8.48m, H=2.5m -> phi=73.6 deg > FOV 60 deg
    r_oob = lifi_rate(np.array([8.0, 8.0]), np.array([2.0, 2.0]), cfg, tilt_rad=0.0)
    assert r_oob == 0.0

    # Severe tilt away from AP reduces rate
    r_tilted = lifi_rate(
        np.array([2.0, 2.0]),
        np.array([2.0, 2.0]),
        cfg,
        tilt_rad=np.deg2rad(50.0),
        azimuth_rad=0.0,
    )
    assert 0.0 < r_tilted < r_center


def test_channel_snapshot_shapes_and_ici():
    cfg = ChannelConfig()
    pos = np.array([[2.0, 2.0], [4.0, 4.0], [6.0, 6.0]])
    ori = np.zeros((3, 2))
    snap = evaluate_channel_snapshot(pos, ori, cfg, crowd_density=1.0, rng=np.random.default_rng(0))

    assert snap.lifi_gain.shape == (3, 4)
    assert snap.wifi_gain.shape == (3,)
    assert snap.sinr_linear.shape == (3, 5)
    assert snap.rate_mbps.shape == (3, 5)
    assert snap.block_prob.shape == (3, 5)
    assert np.all(snap.noise_var_lifi > 0.0)
    # At room center (4,4), all 4 LEDs create strong ICI so SINR < 1
    assert snap.sinr_linear[1, 0] < 1.0
    # Under LED (2,2), AP 0 dominates ICI
    assert snap.sinr_linear[0, 0] > 10.0
    assert np.all((snap.block_prob >= 0.0) & (snap.block_prob <= 1.0))


def test_rwp_mobility_reproducibility_and_bounds():
    chan_cfg = ChannelConfig()
    mob_cfg = MobilityConfig(num_users=6, num_steps=40, min_speed_mps=0.5, max_speed_mps=1.5)
    t1 = RandomWaypointMobility(mob_cfg, chan_cfg, seed=123).simulate()
    t2 = RandomWaypointMobility(mob_cfg, chan_cfg, seed=123).simulate()

    assert np.allclose(t1.positions, t2.positions)
    assert np.allclose(t1.orientations, t2.orientations)
    assert t1.positions.shape == (40, 6, 2)
    assert t1.velocities.shape == (40, 6, 2)
    assert np.all(t1.positions >= mob_cfg.boundary_margin - 1e-9)
    assert np.all(t1.positions <= chan_cfg.room_size - mob_cfg.boundary_margin + 1e-9)
    assert np.all(t1.speeds <= mob_cfg.max_speed_mps + 1e-6)
