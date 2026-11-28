import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _ignored(path: str) -> bool:
    # --no-index: the path need not exist or be tracked; exit 0 = ignored, 1 = not.
    proc = subprocess.run(["git", "check-ignore", "-q", "--no-index", path], cwd=ROOT, check=False)
    assert proc.returncode in (0, 1), proc.returncode
    return proc.returncode == 0


@pytest.mark.parametrize(
    "path",
    [
        "runs/r1/i1/i1.traj.json",
        "runs/r2/baseline/django__django-11099/django__django-11099.traj.json",
        "runs/batch/run-older/i1/i1.traj.json",
        "runs/r1/raw/x",
        "runs/r2/baseline/raw/x",
    ],
)
def test_run_trajectories_and_raw_are_ignored(path: str) -> None:
    assert _ignored(path)


@pytest.mark.parametrize(
    "path",
    [
        "runs/.gitkeep",
        "runs/r1/calls.jsonl",
        "runs/r1/preds.json",
        "runs/r2/baseline/calls.jsonl",
        "runs/r2/baseline/preds.json",
        "runs/r2/baseline/unpriced.jsonl",
    ],
)
def test_run_logs_and_predictions_are_not_ignored(path: str) -> None:
    assert not _ignored(path)
