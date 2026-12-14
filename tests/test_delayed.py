import numpy as np
import pytest

from slam_lab.delayed import LagFilter
from slam_lab.inertial import ErrorStateFilter, Noise, State
from slam_lab.sensors import Imu


def initial() -> ErrorStateFilter:
    return ErrorStateFilter(
        State(), np.eye(15) * 0.1, Noise(0.01, 0.1, 0.001, 0.001), np.array([0.0, 0.0, -9.81])
    )


def sample() -> Imu:
    return Imu(np.array([0.0, 0.0, 0.02]), np.array([0.4, 0.0, 9.81]))


@pytest.mark.parametrize("ns", [10_000_000, 12_000_000, 25_000_000])
def test_delayed_update_matches_in_order_reference(ns: int) -> None:
    lag = LagFilter(initial(), 0)
    ordered = initial()
    pos = np.array([0.03, 0.01, 0.02])
    lever = np.array([0.02, 0.01, 0.01])
    r = np.eye(3) * 0.01
    ticks = list(range(5_000_000, 26_000_000, 5_000_000))
    for tick in ticks:
        value = sample()
        lag.predict(tick, value)
        value.accel[:] = 1000
    last = 0
    for t in sorted(set(ticks + [ns])):
        ordered.predict(sample(), (t - last) * 1e-9)
        last = t
        if t == ns:
            ordered.update_position(pos, r, lever_arm=lever)
    report = lag.correct(ns, pos, r, lever_arm=lever)
    assert report.accepted and report.replayed == sum(t > ns for t in ticks)
    assert report.delay_ns == ticks[-1] - ns
    state, p = lag.estimate()
    for name in ("p", "v", "R", "ba", "bg"):
        np.testing.assert_allclose(getattr(state, name), getattr(ordered.state, name))
    np.testing.assert_allclose(p, ordered.p)
    assert np.linalg.eigvalsh(p).min() > 0
    with pytest.raises(ValueError):
        lag.correct(ns, pos, r)


def test_rejects_gaps_outliers_and_stale_corrections() -> None:
    lag = LagFilter(initial(), 0, capacity=2)
    for i in range(1, 7):
        lag.predict(i * 5_000_000, sample())
    assert lag.oldest_ns == 20_000_000
    state, p = lag.estimate()
    for t in [19_999_999, 30_000_001]:
        with pytest.raises(ValueError):
            lag.correct(t, np.zeros(3), np.eye(3))
    with pytest.raises(ValueError):
        lag.predict(90_000_000, sample())
    assert not lag.correct(21_000_000, np.full(3, 100.0), np.eye(3), gate=10).accepted
    after, cov = lag.estimate()
    np.testing.assert_array_equal(after.p, state.p)
    np.testing.assert_array_equal(cov, p)
    assert lag.correct(20_000_000, np.zeros(3), np.eye(3)).accepted
    assert lag.timestamp_ns == 30_000_000
