"""Graph-owned submap cache and incremental trajectory materialization."""

from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

from .backend import HierarchicalBackend, SlamConfig, Submap
from .contracts import Array, GraphReport
from .geometry import Sim3, average_poses
from .graph import PoseGraph
from .graph_batch import GraphObjective
from .types import GeometryModel


class WindowGraph(PoseGraph):
    """Optimize a moving suffix, retaining edges crossing its fixed boundary.

    Run a global solve periodically and on every new loop. This is a
    fixed-prefix approximation between full solves, not marginalization.
    """

    def __init__(self, config: SlamConfig, width: int = 6, period: int = 8) -> None:
        super().__init__(metric=config.metric, whiten=config.whiten, batched=True)
        if width < 1 or period < 1:
            raise ValueError("Invalid optimization horizon")
        self.width, self.period = width, period
        self.local_solves = 0

    def optimize(self, max_nfev: int = 30) -> GraphReport:
        end = len(self.nodes)
        first = end - self.width
        if (
            first <= 1
            or end % self.period == 0
            or any(e.j == end - 1 and e.kind == "loop" for e in self.edges)
        ):
            return super().optimize(max_nfev)
        # Slice the residual rows once, retaining contributions to every free node.
        graph = PoseGraph(
            metric=self.metric,
            huber=self.huber,
            whiten=self.whiten,
            baseline_floor=self.baseline_floor,
        )
        graph.nodes = self.nodes
        graph.edges = [e for e in self.edges if e.j >= first]
        if not graph.edges:
            return super().optimize(max_nfev)
        objective = GraphObjective(graph)
        dof = objective.dof
        fixed = np.zeros((first - 1) * dof)

        def residual(x: Array) -> Array:
            return objective(np.concatenate((fixed, x)))

        x = np.zeros(self.width * dof)
        mask = lil_matrix((7 * len(graph.edges), len(x)), dtype=int)
        for i, edge in enumerate(graph.edges):
            for j in (edge.i, edge.j):
                if j >= first:
                    k = (j - first) * dof
                    mask[7 * i : 7 * i + 7, k : k + dof] = 1
        initial = residual(x)
        result = least_squares(
            residual, x, jac_sparsity=mask.tocsr(), bounds=(-2.0, 2.0), max_nfev=max_nfev
        )
        before, after = float(initial @ initial), float(result.fun @ result.fun)
        if np.isfinite(after) and after <= before:
            self.nodes[first:] = [
                node @ Sim3.exp(np.r_[dx, 0.0] if self.metric else dx)
                for node, dx in zip(self.nodes[first:], result.x.reshape(-1, dof), strict=True)
            ]
        self.local_solves += 1
        return {
            "initial_cost": before,
            "final_cost": after,
            "success": bool(result.success),
            "evaluations": result.nfev,
        }


class ResidentBackend(HierarchicalBackend):
    """Dense data bounded by the cache plus one pending immutable snapshot."""

    def __init__(
        self, model: GeometryModel, directory: Path, config: SlamConfig, *, capacity: int = 8
    ) -> None:
        if capacity < 2:
            raise ValueError("Keep at least two submaps")
        super().__init__(model, directory, config)
        self.capacity = capacity
        self._recent: OrderedDict[int, Submap] = OrderedDict()
        self._rows: list[tuple[Array, Array]] = []
        self._used: list[Sim3] = []
        self._parts: dict[int, dict[int, tuple[Array, float]]] = {}
        self._poses: dict[int, Array] = {}
        self._writer = ThreadPoolExecutor(1, thread_name_prefix="submap-save")
        self._save: Future[None] | None = None
        self._pair: tuple[int, int, Sim3] | None = None
        self.reloads = 0

    def _align(self, source: Submap, target: Submap) -> Sim3:
        if self._pair is None or self._pair[:2] != (source.index, target.index):
            self._pair = (source.index, target.index, super()._align(source, target))
        return self._pair[2]

    def _join(self) -> None:
        if self._save is not None:
            future, self._save = self._save, None
            future.result()

    def _remember(self, submap: Submap) -> None:
        self._recent[submap.index] = submap
        if len(self._recent) > self.capacity:
            self._recent.popitem(last=False)

    def _persist(self, current: Submap) -> None:
        self._join()
        self._remember(current)
        self._rows.append((current.ids.copy(), current.poses.copy()))
        self._save = self._writer.submit(current.save, self._path(current.index))

    def flush(self) -> None:
        try:
            self._join()
        finally:
            self._writer.shutdown()

    def _load(self, index: int) -> Submap:
        if index not in self._recent:
            # A context or loop query can evict even the most recently submitted map.
            if index == len(self._rows) - 1:
                self._join()
            self.reloads += 1
            self._remember(super()._load(index))
        self._recent.move_to_end(index)
        return self._recent[index]

    def trajectory(self) -> dict[int, Array]:
        changed = set()
        for i, node in enumerate(self.graph.nodes):
            if i < len(self._used) and self._used[i] is node:
                continue
            ids, poses = self._rows[i]
            mid = (len(ids) - 1) / 2
            for j, (frame, pose) in enumerate(zip(ids, poses, strict=True)):
                weight = max(0.05, 1 - abs(j - mid) / (mid + 1))
                self._parts.setdefault(int(frame), {})[i] = (node.pose(pose), weight)
                changed.add(int(frame))
        self._used = list(self.graph.nodes)
        for frame in changed:
            pairs = list(self._parts[frame].values())
            self._poses[frame] = average_poses([p for p, _ in pairs], [w for _, w in pairs])
        return self._poses.copy()


def incremental(model: GeometryModel, directory: Path, config: SlamConfig) -> ResidentBackend:
    backend = ResidentBackend(model, directory, config)
    backend.graph = WindowGraph(config)
    return backend
