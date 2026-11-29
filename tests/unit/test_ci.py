import re
from pathlib import Path

CI = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "ci.yml"


def _ci() -> str:
    return CI.read_text(encoding="utf-8")


def test_ci_check_job_is_never_skipped() -> None:
    # GitHub counts a job skipped by `if` as passing a required check (about protected
    # branches), so a skipped run on a commit could stand in for that commit's failed one. A
    # skipped step, or one allowed to fail, would turn a failed check green the same way.
    jobs = _ci().split("\njobs:\n", 1)[1]
    skips = re.compile(r"^\s+(-\s+)?(if|continue-on-error):")
    assert [line for line in jobs.splitlines() if skips.match(line)] == []
    # An edit reruns the checks; it is also how GitHub reports a retarget to another base.
    assert "types: [opened, synchronize, reopened, edited]" in _ci()


def test_ci_concurrency_is_per_pull_request_and_push() -> None:
    # The pull request number is unique in the repo, unlike a branch name that forks share; a
    # push to main falls back to its own run id, and an edit never cancels a run.
    text = _ci()
    assert "group: ${{ github.workflow }}-${{ github.event.number || github.run_id }}" in text
    assert "cancel-in-progress: ${{ github.event.action != 'edited' }}" in text
