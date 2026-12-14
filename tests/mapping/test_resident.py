from pathlib import Path

import numpy as np
import pytest

from slam_lab.backend import HierarchicalBackend, SlamConfig, Submap
from slam_lab.mapping.resident import ResidentBackend, WindowGraph, incremental
from slam_lab.runtime import SlamSystem
from slam_lab.types import Frame
from tests.support import OracleModel


@pytest.mark.parametrize("concurrent", [False, True])
def test_equivalence(tmp_path: Path, concurrent: bool) -> None:
    cfg = SlamConfig(
        window=6,
        stride=1,
        batched_graph=True,
        enable_long_context=False,
        enable_loops=False,
        graph_iterations=2,
    )
    trajectories = []
    for i, factory in enumerate([HierarchicalBackend, ResidentBackend, incremental]):
        with SlamSystem(
            OracleModel(),
            OracleModel(),
            tmp_path / str(i),
            cfg,
            concurrent,
            backend_factory=factory,
        ) as core:
            for j in range(25):
                core.push(Frame(j, j / 30, np.zeros((32, 32, 3), np.uint8)))
        trajectories.append(core.trajectory())
        assert len(list(core.backend.submap_directory.glob("*.npz"))) == core.backend.count
        if isinstance(core.backend, ResidentBackend):
            assert core.backend.reloads == 0
            assert len(core.backend._recent) <= 8
            assert len(core.backend.trajectory()) == 25
        if isinstance(core.backend.graph, WindowGraph):
            assert core.backend.graph.local_solves > 0
    np.testing.assert_allclose(trajectories[1], trajectories[0], atol=1e-8)
    np.testing.assert_allclose(trajectories[2], trajectories[0], atol=1e-6)


def test_failed_persistence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(self: Submap, path: Path) -> None:
        raise OSError("full disk")

    monkeypatch.setattr(Submap, "save", fail)
    with (
        pytest.raises(OSError, match="full disk"),
        SlamSystem(OracleModel(), OracleModel(), tmp_path, backend_factory=ResidentBackend) as core,
    ):
        for i in range(4):
            core.push(Frame(i, i / 30, np.zeros((32, 32, 3), np.uint8)))
    assert core.closed


def test_one_alignment_per_span(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Adjacent submaps use the same transform for initialization and the span-1 edge."""
    from slam_lab import backend
    from slam_lab.geometry import Sim3

    align = backend.align_submaps
    pairs: list[tuple[int, int]] = []

    def measure(source: Submap, target: Submap, metric: bool = False) -> Sim3:
        pairs.append((target.index, source.index))
        return align(source, target, metric)

    monkeypatch.setattr(backend, "align_submaps", measure)
    cfg = SlamConfig(window=6, stride=1, enable_long_context=False, enable_loops=False)
    with SlamSystem(OracleModel(), OracleModel(), tmp_path, cfg, asynchronous=False) as core:
        for j in range(12):
            core.push(Frame(j, j / 30, np.zeros((32, 32, 3), np.uint8)))
    edges = core.backend.graph.edges
    assert {edge.kind for edge in edges} == {"span-1", "span-2"}
    assert pairs == [(edge.i, edge.j) for edge in edges]
