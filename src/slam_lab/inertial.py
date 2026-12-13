"""Float64 inertial reference. Local right attitude errors, world position and velocity."""

from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import chi2

from .contracts import Array
from .geometry import skew
from .sensors import Imu


def right_jacobian(phi: Array) -> Array:
    theta = np.linalg.norm(phi)
    w = skew(phi)
    if theta < 1e-5:
        return np.eye(3) - 0.5 * w + w @ w / 6
    return (
        np.eye(3)
        - (1 - np.cos(theta)) / theta**2 * w
        + (theta - np.sin(theta)) / theta**3 * (w @ w)
    )


def vector(x: Array) -> Array:
    if x.shape != (3,) or not np.isfinite(x).all():
        raise ValueError("Expected finite 3-vector")
    return np.asarray(x, dtype=float)


def covariance(p: Array, n: int) -> Array:
    if (
        p.shape != (n, n)
        or not np.isfinite(p).all()
        or not np.allclose(p, p.T, atol=1e-12)
        or np.linalg.eigvalsh(p).min() < -1e-12
    ):
        raise ValueError("Invalid covariance")
    return (p + p.T) / 2


@dataclass(frozen=True)
class State:
    p: Array = field(default_factory=lambda: np.zeros(3))
    v: Array = field(default_factory=lambda: np.zeros(3))
    R: Array = field(default_factory=lambda: np.eye(3))  # body -> world
    bg: Array = field(default_factory=lambda: np.zeros(3))
    ba: Array = field(default_factory=lambda: np.zeros(3))

    def __post_init__(self) -> None:
        for x in (self.p, self.v, self.bg, self.ba):
            vector(x)
        if (
            self.R.shape != (3, 3)
            or not np.allclose(self.R.T @ self.R, np.eye(3), atol=1e-8)
            or np.linalg.det(self.R) < 0
        ):
            raise ValueError("Expected SO(3)")

    def inject(self, dx: Array) -> "State":
        p, v, w, bg, ba = np.split(dx, 5)
        return State(
            self.p + p,
            self.v + v,
            self.R @ Rotation.from_rotvec(w).as_matrix(),
            self.bg + bg,
            self.ba + ba,
        )


@dataclass(frozen=True)
class Noise:
    """Continuous standard deviations per sqrt(Hz), then bias random walks."""

    gyro: float
    accel: float
    gyro_walk: float
    accel_walk: float

    def variances(self) -> Array:
        sigmas = np.array([self.gyro, self.accel, self.gyro_walk, self.accel_walk])
        if not np.isfinite(sigmas).all() or np.any(sigmas < 0):
            raise ValueError("Invalid noise")
        return np.repeat(sigmas**2, 3)


def propagate(
    state: State, imu: Imu, dt: float, noise: Noise, gravity: Array
) -> tuple[State, Array, Array]:
    """Constant world acceleration over dt using the start attitude. Returns state, F, Q."""
    if dt <= 0 or not np.isfinite(dt):
        raise ValueError("Expected positive finite dt")
    phi = (vector(imu.gyro) - state.bg) * dt
    a = vector(imu.accel) - state.ba
    acc = state.R @ a + vector(gravity)
    delta = Rotation.from_rotvec(phi).as_matrix()
    next_state = State(
        state.p + state.v * dt + 0.5 * acc * dt**2,
        state.v + acc * dt,
        state.R @ delta,
        state.bg,
        state.ba,
    )
    f = np.eye(15)
    f[:3, 3:6] = np.eye(3) * dt
    for rows, weight in ((slice(0, 3), 0.5 * dt**2), (slice(3, 6), dt)):
        f[rows, 6:9] = -weight * state.R @ skew(a)
        f[rows, 12:15] = -weight * state.R
    f[6:9, 6:9] = delta.T
    f[6:9, 9:12] = -dt * right_jacobian(phi)
    g = np.zeros((15, 12))
    g[:9, :6] = f[:9, 9:] / dt
    g[9:, 6:] = np.eye(6)
    return next_state, f, (g * noise.variances()) @ g.T * dt


@dataclass(frozen=True)
class Delta:
    duration: float
    local: State
    covariance: Array
    bias_jacobian: Array  # d[dp,dv,dtheta]/d[bg,ba]

    def apply(self, start: State, gravity: Array) -> State:
        corrections = self.bias_jacobian @ np.r_[start.bg - self.local.bg, start.ba - self.local.ba]
        dp, dv, dtheta = np.split(corrections, 3)
        t = self.duration
        return State(
            start.p + start.v * t + 0.5 * gravity * t * t + start.R @ (self.local.p + dp),
            start.v + gravity * t + start.R @ (self.local.v + dv),
            start.R @ self.local.R @ Rotation.from_rotvec(dtheta).as_matrix(),
            start.bg,
            start.ba,
        )


def preintegrate(samples: Iterable[tuple[float, Imu]], noise: Noise, bg: Array, ba: Array) -> Delta:
    local = State(bg=bg, ba=ba)
    p = np.zeros((15, 15))
    jac = np.eye(15)
    t = 0.0
    for dt, imu in samples:
        local, f, q = propagate(local, imu, dt, noise, np.zeros(3))
        jac = f @ jac
        p = f @ p @ f.T + q
        t += dt
    if not t:
        raise ValueError("Empty interval")
    return Delta(t, local, covariance(p, 15), jac[:9, 9:])


def consistency(residual: Array, p: Array, level: float = 0.95) -> tuple[float, bool]:
    """NEES or NIS and central chi-square interval membership on a supplied observable subspace."""
    if (
        residual.ndim != 1
        or not residual.size
        or not np.isfinite(residual).all()
        or not 0 < level < 1
    ):
        raise ValueError("Invalid residual or confidence")
    n = len(residual)
    z = np.linalg.solve(np.linalg.cholesky(covariance(p, n)), residual)
    low, high = chi2.interval(level, n)
    return float(z @ z), bool(low <= z @ z <= high)


class ErrorStateFilter:
    def __init__(self, state: State, p: Array, noise: Noise, gravity: Array) -> None:
        self.state = state
        self.p = covariance(p, 15)
        self.noise = noise
        self.gravity = vector(gravity)

    def predict(self, imu: Imu, dt: float) -> None:
        state, f, q = propagate(self.state, imu, dt, self.noise, self.gravity)
        self.p = covariance(f @ self.p @ f.T + q, 15)
        self.state = state

    def update_position(
        self,
        position: Array,
        r: Array,
        *,
        gate: float | None = None,
        lever_arm: Array | None = None,
    ) -> tuple[float, bool]:
        """ENU fix with optional body-frame antenna offset and squared Mahalanobis gate."""
        r = covariance(r, 3)
        if np.linalg.eigvalsh(r).min() <= 0 or (
            gate is not None and (gate <= 0 or not np.isfinite(gate))
        ):
            raise ValueError("Invalid measurement covariance or gate")
        offset = np.zeros(3) if lever_arm is None else vector(lever_arm)
        y = vector(position) - (self.state.p + self.state.R @ offset)
        h = np.eye(3, 15)
        h[:, 6:9] = -self.state.R @ skew(offset)
        s = h @ self.p @ h.T + r
        nis = float(y @ np.linalg.solve(s, y))
        if gate is not None and nis > gate:
            return nis, False
        k = np.linalg.solve(s, h @ self.p).T
        dx = k @ y
        a = np.eye(15) - k @ h
        p = a @ self.p @ a.T + k @ r @ k.T
        reset = np.eye(15)
        reset[6:9, 6:9] = right_jacobian(dx[6:9])
        state = self.state.inject(dx)
        self.p = covariance(reset @ p @ reset.T, 15)
        self.state = state
        return nis, True
