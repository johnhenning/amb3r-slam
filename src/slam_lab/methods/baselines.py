"""Synthetic ENU localization comparisons independent of dataset replay."""

from functools import partial
from typing import Any

import numpy as np
from robolab_methods import Method, serve

from ..contracts import Array
from ..inertial import ErrorStateFilter, Noise, State
from ..sensors import Imu

_HZ = 50
_GRAVITY = np.array([0.0, 0.0, -9.81])
_NOISE = Noise(gyro=0.0005, accel=0.01, gyro_walk=0.0, accel_walk=0.0)


def _fixture(seed: int, steps: int, sigma: float) -> tuple[list[Imu], Array, Array]:
    """Fixed attitude, zero start velocity. Sample IMU at interval midpoints."""
    rng = np.random.default_rng(seed)
    time = np.arange(1, steps + 1)[:, None] / _HZ
    frequency = np.array([0.6, 0.35, 0.0])
    truth = 3 * (1 - np.cos(time * frequency))
    force = 3 * frequency**2 * np.cos((time - 0.5 / _HZ) * frequency) - _GRAVITY
    force += rng.normal(0, _NOISE.accel * np.sqrt(_HZ), force.shape)
    gyro = rng.normal(0, _NOISE.gyro * np.sqrt(_HZ), force.shape)
    fixes = truth + rng.normal(0, sigma, truth.shape)
    return [Imu(w, a) for w, a in zip(gyro, force, strict=True)], fixes, truth


def _estimate(mode: str, samples: list[Imu], fixes: dict[int, Array], sigma: float) -> Array:
    estimator = ErrorStateFilter(State(), np.zeros((15, 15)), _NOISE, _GRAVITY)
    covariance = sigma**2 * np.eye(3)
    held = np.zeros(3)
    positions = []
    for step, sample in enumerate(samples, start=1):
        if mode == "hold":
            held = fixes.get(step, held)
            positions.append(held)
        else:
            estimator.predict(sample, 1 / _HZ)
            if mode == "fused" and step in fixes:
                estimator.update_position(fixes[step], covariance)
            positions.append(estimator.state.p)
    return np.stack(positions)


def _run(mode: str, seed: int, config: dict[str, Any]) -> dict[str, Any]:
    if unknown := config.keys() - {"steps", "fix_every", "fix_sigma_m"}:
        raise ValueError(f"Unknown options: {sorted(unknown)}")
    steps = config.get("steps", 500)
    interval = config.get("fix_every", 25)
    sigma = config.get("fix_sigma_m", 0.25)
    if type(steps) is not int or not 1 <= steps <= 5000:
        raise ValueError("Expected 1 to 5000 steps")
    if type(interval) is not int or not 1 <= interval <= 5000:
        raise ValueError("Expected fix_every between 1 and 5000")
    if type(sigma) not in (float, int) or not 0.001 <= sigma <= 100:
        raise ValueError("Expected fix_sigma_m between 0.001 and 100")
    samples, candidates, truth = _fixture(seed, steps, sigma)
    fixes = {i: candidates[i - 1] for i in range(interval, steps + 1, interval)}
    estimates = _estimate(mode, samples, fixes, sigma)
    error = np.linalg.norm(estimates - truth, axis=1)
    return {
        "metrics": {
            "rmse_m": float(np.sqrt(np.mean(error**2))),
            "max_error_m": float(error.max()),
            "final_error_m": float(error[-1]),
        },
        "steps": steps,
        "estimates": len(estimates),
        "duration_s": steps / _HZ,
        "fix_every": interval,
        "fix_sigma_m": sigma,
        "available_fixes": len(fixes),
    }


def methods() -> list[Method]:
    return [
        Method("inertial", "IMU dead reckoning", partial(_run, "inertial")),
        Method("hold", "Hold the last position fix", partial(_run, "hold")),
        Method("fused", "IMU error-state filter with position fixes", partial(_run, "fused")),
    ]


def main() -> None:
    serve("slam-baselines", methods())
