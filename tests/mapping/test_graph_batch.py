import numpy as np
import pytest

from slam_lab.geometry import Sim3
from slam_lab.mapping.graph import Edge, PoseGraph
from slam_lab.mapping.graph_batch import GraphObjective, tangent_translation


@pytest.mark.parametrize("metric", [False, True])
@pytest.mark.parametrize("whiten", [False, True])
def test_graph_matches_scalar(metric: bool, whiten: bool) -> None:
    rng = np.random.default_rng(41)
    graph = PoseGraph(metric=metric, whiten=whiten, huber=0.18)

    def pose() -> Sim3:
        x = rng.normal(size=7) * 0.25
        if metric:
            x[6] = 0
        return Sim3.exp(x)

    graph.nodes = [pose() for _ in range(6)]
    for j in range(1, 6):
        for i in range(j):
            graph.add_edge(Edge(i, j, pose(), float(rng.uniform(0.01, 1))))
    objective = GraphObjective(graph)
    dof = 6 if metric else 7
    for magnitude in (0, 1e-9, 0.2, 1.8):
        x = rng.uniform(-magnitude, magnitude, (5, dof))
        nodes = [graph.nodes[0]] + [
            n @ Sim3.exp(np.r_[v, 0.0] if metric else v)
            for n, v in zip(graph.nodes[1:], x, strict=True)
        ]
        np.testing.assert_allclose(
            objective(x.ravel()), graph.residuals(nodes), atol=2e-12, rtol=2e-12
        )


def test_translation_limits() -> None:
    w = np.array([[0, 0, 0], [0, 0, 0], [1e-14, 0, 0], [0, np.pi, 0], [0, 0, -1.2]])
    s = np.array([0.0, 1.0, -1e-13, 0.0, -2.0])
    v = np.arange(15, dtype=float).reshape(-1, 3)
    t = tangent_translation(v, w, s)
    expected = [Sim3.exp(x).translation for x in np.column_stack((v, w, s))]
    np.testing.assert_allclose(t, expected, atol=1e-12)
    np.testing.assert_allclose(tangent_translation(t, w, s, inverse=True), v, atol=1e-12)


@pytest.mark.parametrize("metric", [False, True])
def test_solve(metric: bool) -> None:
    graph = PoseGraph(metric=metric, batched=True)
    truth = [Sim3.exp([i * 0.3, 0.02 * i * i, 0.01, 0, 0, i * 0.1, 0]) for i in range(5)]
    graph.nodes = [truth[0]] + [
        t @ Sim3.exp([0.01, 0, 0.02, 0, 0.02, 0, 0 if metric else 0.01]) for t in truth[1:]
    ]
    for j in range(1, len(truth)):
        graph.add_edge(Edge(j - 1, j, truth[j - 1].inverse() @ truth[j]))
    graph.add_edge(Edge(0, 4, truth[0].inverse() @ truth[4], kind="loop"))
    report = graph.optimize()
    assert graph.nodes[0] is truth[0]
    assert report["final_cost"] < 1e-12
    assert np.linalg.norm(graph.residuals(graph.nodes)) < 1e-6
