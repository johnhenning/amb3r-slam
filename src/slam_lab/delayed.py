"""Single-owner, bounded IMU replay for delayed metric position measurements."""

from collections import deque
from copy import deepcopy
from dataclasses import dataclass

from .contracts import Array
from .inertial import ErrorStateFilter, State
from .sensors import Imu


@dataclass(frozen=True)
class _Snapshot:
    ns: int
    state: State
    covariance: Array
    incoming: Imu | None


@dataclass(frozen=True)
class Update:
    accepted: bool
    nis: float
    replayed: int
    delay_ns: int


class LagFilter:
    """Propagate at IMU rate. Correct in capture order, even between IMU ticks.

    Each IMU value describes the interval ending at its timestamp. An
    accepted fix becomes the new history floor. Metric positions and their
    covariance must already be expressed in the filter world frame.
    """

    def __init__(
        self,
        initial: ErrorStateFilter,
        start_ns: int,
        *,
        capacity: int = 64,
        max_step_ns: int = 20_000_000,
    ) -> None:
        if capacity < 1 or max_step_ns < 1 or start_ns < 0:
            raise ValueError("Invalid history bounds")
        self._filter = deepcopy(initial)
        self._max_step = max_step_ns
        self._history: deque[_Snapshot] = deque(
            [_Snapshot(start_ns, self._filter.state, self._filter.p, None)], maxlen=capacity + 1
        )
        self._last_fix = -1

    @property
    def timestamp_ns(self) -> int:
        return self._history[-1].ns

    @property
    def oldest_ns(self) -> int:
        return self._history[0].ns

    def estimate(self) -> tuple[State, Array]:
        return deepcopy(self._filter.state), self._filter.p.copy()

    def predict(self, end_ns: int, imu: Imu) -> None:
        dt = end_ns - self.timestamp_ns
        if not 0 < dt <= self._max_step:
            raise ValueError("Invalid or missing IMU interval")
        value = Imu(imu.gyro.copy(), imu.accel.copy())
        self._filter.predict(value, dt * 1e-9)
        self._history.append(_Snapshot(end_ns, self._filter.state, self._filter.p, value))

    def correct(
        self,
        ns: int,
        position: Array,
        covariance: Array,
        *,
        gate: float | None = None,
        lever_arm: Array | None = None,
    ) -> Update:
        if ns <= self._last_fix or ns < self.oldest_ns or ns > self.timestamp_ns:
            raise ValueError("Stale, duplicate or future measurement")
        delay = self.timestamp_ns - ns
        before = next(s for s in reversed(self._history) if s.ns <= ns)
        suffix = [s for s in self._history if s.ns > ns]
        candidate = ErrorStateFilter(
            before.state, before.covariance, self._filter.noise, self._filter.gravity
        )
        if before.ns < ns:
            incoming = suffix[0].incoming
            assert incoming is not None
            candidate.predict(incoming, (ns - before.ns) * 1e-9)
        nis, accepted = candidate.update_position(
            position, covariance, gate=gate, lever_arm=lever_arm
        )
        if not accepted:
            return Update(False, nis, 0, delay)
        # Commit only after all predictions and covariance checks succeed.
        history = deque(
            [_Snapshot(ns, candidate.state, candidate.p, None)], maxlen=self._history.maxlen
        )
        for s in suffix:
            assert s.incoming is not None
            candidate.predict(s.incoming, (s.ns - history[-1].ns) * 1e-9)
            history.append(_Snapshot(s.ns, candidate.state, candidate.p, s.incoming))
        self._history = history
        self._filter = candidate
        self._last_fix = ns
        return Update(True, nis, len(suffix), delay)
