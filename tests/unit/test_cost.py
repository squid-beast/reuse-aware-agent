import json
from pathlib import Path

import pytest

from eval.cost import MissingCost, api_calls, instance_cost


def _traj(tmp_path: Path, stats: object) -> Path:
    p = tmp_path / "x.traj.json"
    p.write_text(json.dumps({"info": {"model_stats": stats}}))
    return p


def test_T08_cost_present_and_missing(tmp_path: Path) -> None:
    ok = _traj(tmp_path, {"instance_cost": 0.0123, "api_calls": 7})
    assert instance_cost(ok) == 0.0123
    assert api_calls(ok) == 7
    assert instance_cost(_traj(tmp_path, {"instance_cost": 0.0, "api_calls": 0})) == 0.0
    for bad in ({}, {"api_calls": 3}, {"instance_cost": "0.1", "api_calls": True}, None):
        p = _traj(tmp_path, bad)
        with pytest.raises(MissingCost):
            instance_cost(p)
    with pytest.raises(MissingCost):
        api_calls(_traj(tmp_path, {"instance_cost": 1.0}))
    with pytest.raises(MissingCost):
        api_calls(_traj(tmp_path, {"api_calls": 2.5}))
    (tmp_path / "no-info.json").write_text("{}")
    with pytest.raises(MissingCost):
        instance_cost(tmp_path / "no-info.json")


def test_T08_not_finite_negative_or_flag_raises(tmp_path: Path) -> None:
    # json.loads accepts NaN and Infinity; a NaN cost would also slip past a 1 % comparison.
    for cost in (float("nan"), float("inf"), -1.5, True):
        with pytest.raises(MissingCost):
            instance_cost(_traj(tmp_path, {"instance_cost": cost, "api_calls": 1}))
    for calls in (float("nan"), float("inf"), -3, True):
        with pytest.raises(MissingCost):
            api_calls(_traj(tmp_path, {"instance_cost": 0.1, "api_calls": calls}))
