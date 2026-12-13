import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from amber_slam.inertial import ErrorStateFilter, Noise, State, consistency, preintegrate, propagate
from amber_slam.sensors import Imu

noise = Noise(0.01, 0.02, 0.001, 0.003)
g = np.array([0.0, 0.0, -9.81])


def difference(x: State, y: State) -> np.ndarray:
    return np.r_[
        x.p - y.p,
        x.v - y.v,
        Rotation.from_matrix(y.R.T @ x.R).as_rotvec(),
        x.bg - y.bg,
        x.ba - y.ba,
    ]


def test_discrete_jacobian_and_preintegration() -> None:
    start = State().inject(np.arange(15) * 0.01)
    obs = Imu(np.array([1.0, 2.0, -0.3]), np.array([0.1, 0.2, 9.0]))
    x, f, q = propagate(start, obs, 0.03, noise, g)
    for direction in np.eye(15):
        perturbed = propagate(start.inject(1e-7 * direction), obs, 0.03, noise, g)[0]
        np.testing.assert_allclose(difference(perturbed, x) / 1e-7, f @ direction, atol=3e-8)
    assert np.linalg.eigvalsh(q).min() > -1e-12
    samples = [(0.01, obs)] * 30
    delta = preintegrate(samples, noise, start.bg, start.ba)
    biased = start.inject(np.r_[np.zeros(9), np.ones(6) * 1e-5])
    for initial in (start, biased):
        truth = initial
        for dt, imu in samples:
            truth = propagate(truth, imu, dt, noise, g)[0]
        np.testing.assert_allclose(difference(delta.apply(initial, g), truth), 0, atol=1e-9)
    assert np.linalg.eigvalsh(delta.covariance).min() > 0


def test_stationary_update_and_gating() -> None:
    kf = ErrorStateFilter(State(), np.eye(15), noise, g)
    for _ in range(20):
        kf.predict(Imu(np.zeros(3), -g), 0.01)
    np.testing.assert_allclose(kf.state.p, 0)
    before = kf.p.copy()
    assert not kf.update_position(np.full(3, 100.0), np.eye(3), gate=10)[1]
    np.testing.assert_array_equal(kf.p, before)
    nis, accepted = kf.update_position(np.ones(3), np.eye(3))
    assert accepted and nis == pytest.approx(consistency(np.ones(3), before[:3, :3] + np.eye(3))[0])
    assert np.trace(kf.p) < np.trace(before) and np.linalg.eigvalsh(kf.p).min() > 0
    with pytest.raises(ValueError):
        kf.predict(Imu(g, g), -1)


def test_seeded_consistency() -> None:
    rng = np.random.default_rng(7)
    trials = [consistency(r, np.eye(3)) for r in rng.standard_normal((1000, 3))]
    assert 0.92 < np.mean([inside for _, inside in trials]) < 0.98


def test_antenna_jacobian() -> None:
    start = State().inject(np.arange(15) * 0.04)
    arm = np.array([1.0, 0.5, -0.3])

    def antenna(state: State) -> np.ndarray:
        return state.p + state.R @ arm

    h = np.column_stack(
        [
            (antenna(start.inject(1e-7 * d)) - antenna(start.inject(-1e-7 * d))) / 2e-7
            for d in np.eye(15)
        ]
    )
    kf = ErrorStateFilter(start, np.eye(15), noise, g)
    residual = np.array([0.25, -0.15, 0.04])
    kf.update_position(antenna(start) + residual, np.eye(3), lever_arm=arm)
    np.testing.assert_allclose(
        difference(kf.state, start), h.T @ np.linalg.solve(h @ h.T + np.eye(3), residual), atol=1e-8
    )


def test_gnss_ins() -> None:
    from amber_slam.gnss import GnssIns
    from amber_slam.sensors import Calibration, Gnss, Packet

    mount = np.eye(4)
    mount[0, 3] = 1
    rig = {"a": Calibration("gnss", mount, "sat", 5), "i": Calibration("imu", np.eye(4), "host", 0)}
    kf = ErrorStateFilter(State(v=np.array([1.0, 0, 0])), np.eye(15), noise, g)
    method = GnssIns(rig, kf, max_gap_ns=100000000, gate=10)
    method.push(Packet("a", -10, Gnss(np.zeros(3), np.eye(3))))
    for i in range(3):
        method.push(Packet("i", i * 100000000, Imu(np.zeros(3), -g)))
        measurement = np.array([1.05 + i / 10, 1000.0 if i == 1 else 0.0, 0.0])
        method.push(Packet("a", i * 100000000 + 50000000 - 5, Gnss(measurement, np.eye(3))))
    with pytest.raises(ValueError, match="Stale"):
        method.push(Packet("a", 400000000, Gnss(np.zeros(3), np.eye(3))))
    trajectory = method.finish()
    np.testing.assert_allclose(trajectory.poses[:, 0, 3], [1.05, 1.15, 1.25])
    assert method.diagnostics["rejected"] == 1 and method.diagnostics["before_imu"] == 1
    assert method.online is trajectory
    method.close()
    method.close()
