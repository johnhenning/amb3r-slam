import json

import pytest

from slam_lab.methods.baselines import methods


def test_paired_localization() -> None:
    scores = {}
    config = {"fix_sigma_m": 0.05}
    for method in methods():
        run = method.run(41, config)
        assert run == method.run(41, config)
        assert run != method.run(10, config)
        json.dumps(run, allow_nan=False)
        assert run["steps"] == run["estimates"] == 500
        assert run["available_fixes"] == 20
        scores[method.name] = run["metrics"]["rmse_m"]
    assert 0 < scores["fused"] < min(scores["inertial"], scores["hold"])


def test_no_fixes_and_independent_streams() -> None:
    inertial, hold, fused = methods()
    config = {"steps": 50, "fix_every": 51}
    run = fused.run(20, config)
    assert run["available_fixes"] == 0
    assert run == inertial.run(20, config)
    assert hold.run(20, config) == hold.run(21, config)
    assert run["metrics"] == inertial.run(20, {"steps": 50, "fix_sigma_m": 1})["metrics"]


def test_bad_config() -> None:
    for config in ({"steps": False}, {"fix_every": 0}, {"fix_sigma_m": float("nan")}, {"extra": 1}):
        with pytest.raises(ValueError):
            methods()[0].run(41, config)
