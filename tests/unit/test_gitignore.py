import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    # A fresh repository holding only the project's .gitignore: the test needs no .git in the
    # checkout (a release archive), and no local or global exclude file can flip a case. Per
    # test, so conftest's hermetic git settings apply to git init too, and with no template,
    # so no info/exclude is seeded.
    subprocess.run(["git", "init", "-q", "--template="], cwd=tmp_path, check=True)
    shutil.copy(ROOT / ".gitignore", tmp_path / ".gitignore")
    return tmp_path


def _ignored(repo: Path, path: str) -> bool:
    # --no-index: the path need not exist or be tracked; exit 0 = ignored, 1 = not.
    proc = subprocess.run(
        ["git", "-c", "core.excludesFile=/dev/null", "check-ignore", "-q", "--no-index", path],
        cwd=repo,
        check=False,
    )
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
        "runs/r1/minisweagent.log",
        "runs/r2/baseline/minisweagent.log",
        "runs/runner.lock",
        "runs/r1/raw/harness/logs/run_evaluation/g1/x/report.json",
    ],
)
def test_run_trajectories_raw_output_and_logs_are_ignored(repo: Path, path: str) -> None:
    assert _ignored(repo, path)


@pytest.mark.parametrize(
    "path",
    [
        "runs/.gitkeep",
        "runs/r1/calls.jsonl",
        "runs/r1/preds.json",
        "runs/r2/baseline/calls.jsonl",
        "runs/r2/baseline/preds.json",
        "runs/r2/baseline/unpriced.jsonl",
        "runs/r1/manifest.json",
        "runs/r1/grades/anthropic__claude-haiku-5-5.g1.json",
    ],
)
def test_run_records_and_predictions_are_not_ignored(repo: Path, path: str) -> None:
    assert not _ignored(repo, path)


@pytest.mark.parametrize("path", ["runs/r/manifest.json.ab12cd.tmp", "data/images.json.ab12cd.tmp"])
def test_a_write_json_temp_file_a_kill_left_is_ignored(repo: Path, path: str) -> None:
    assert _ignored(repo, path)
