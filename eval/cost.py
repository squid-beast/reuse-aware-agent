"""Read cost and call count from a mini-swe-agent 2.4.6 trajectory file.

The agent writes `info.model_stats.instance_cost` and `info.model_stats.api_calls` in
`DefaultAgent.serialize` (src/minisweagent/agents/default.py, lines 164-168 at tag v2.4.6).
"""

import json
import math
from pathlib import Path


class MissingCost(KeyError):
    """The trajectory has no usable number at the requested key."""


def _stat(traj_path: Path, key: str) -> int | float:
    data = json.loads(traj_path.read_text())
    try:
        v = data["info"]["model_stats"][key]
    except (KeyError, TypeError) as e:
        raise MissingCost(f"{traj_path}: info.model_stats.{key} is missing") from e
    # bool is an int subclass; a flag is not a cost. json.loads accepts NaN and Infinity, and a
    # NaN would slip past every comparison downstream.
    if isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v) or v < 0:
        raise MissingCost(f"{traj_path}: info.model_stats.{key} is not a finite number >= 0: {v!r}")
    return v


def instance_cost(traj_path: Path) -> float:
    """USD cost the agent recorded; a recorded 0.0 is returned as 0.0, a missing one raises."""
    return float(_stat(traj_path, "instance_cost"))


def api_calls(traj_path: Path) -> int:
    """Model calls the agent recorded; must be a whole number."""
    v = _stat(traj_path, "api_calls")
    if int(v) != v:
        raise MissingCost(f"{traj_path}: info.model_stats.api_calls is not whole: {v!r}")
    return int(v)
