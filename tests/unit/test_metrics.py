import json
import signal
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import pytest

from eval import metrics
from eval.golden_reuse import GitError, PatchError, golden_reuse

ROOT = Path(__file__).resolve().parents[2]
MODEL = "anthropic/claude-haiku-5-5"
GOLDEN = {"normalize_whitespace", "shout"}

TEXT = '''\
def normalize_whitespace(text, collapse=True):
    """Strip the text and lowercase it."""
    cleaned = text.strip().lower()
    if collapse:
        cleaned = " ".join(cleaned.split())
    return cleaned


def merge(left, right):
    out = dict(left)
    out.update(right)
    return out


def shout(text):
    return text.upper()
'''
APP = """\
from pkg.text import normalize_whitespace, shout


def greet(name):
    return "hi " + shout(name)
"""
TEST = """\
def wave_check(name):
    print("wave", name)
    print("again")
    return name
"""
# The agent's change. greet calls normalize_whitespace instead of shout. tidy is a renamed copy
# of normalize_whitespace, wave a copy of the test helper wave_check, and merge_copy a copy of
# merge as it was before the patch changed it; the test file gains test_tidy.
AFTER = {
    "pkg/app.py": APP.replace("shout(name)", "normalize_whitespace(name)")
    + """

def tidy(s, squash=True):
    out = s.strip().lower()
    if squash:
        out = " ".join(out.split())
    return out


def wave(name):
    print("wave", name)
    print("again")
    return name
""",
    "pkg/text.py": TEXT.replace("out.update(right)", "out.update(right or {})")
    + """

def merge_copy(a, b):
    out = dict(a)
    out.update(b)
    return out
""",
    "tests/test_text.py": TEST
    + """

def test_tidy():
    out = "x"
    out = out.strip()
    assert out == "x"
""",
}
# Files an agent may submit beside its fix, which a human patch never holds: a script at the
# root that calls shout and copies normalize_whitespace, a new test that calls shout, and the
# image the script saved. A new module in the package is library code, as in a human patch.
SCRATCH = {
    "reproduce_issue.py": """\
from pkg.text import shout


def check(t, c=True):
    out = t.strip().lower()
    if c:
        out = " ".join(out.split())
    return out


print(shout("x"), check(" A  B "))
""",
    "tests/test_core.py": """\
from pkg.text import shout


def test_shout():
    assert shout("a") == "A"
""",
    "out.png": b"\x89PNG\r\n\x1a\n\x00\x00",
    "pkg/extra.py": """\
from pkg.text import merge


def combine(a, b):
    return merge(a, b)
""",
}
# Library files an agent could write that our parse and function listing cannot read: a coding
# line that names a codec that is not a text encoding, and a default argument nested past the
# recursion limit, which ast.unparse reaches when the function listing writes the signature.
UNREADABLE = {
    "pkg/rot.py": "# coding: rot13\ndef rot():\n    pass\n",
    "pkg/deep.py": f"def deep(x={'-' * 600}1):\n    return x\n",
}
REPORT = "anthropic__claude-haiku-5-5.run-01.json"
REPORT_IDS = (
    "submitted_ids",
    "completed_ids",
    "incomplete_ids",
    "resolved_ids",
    "unresolved_ids",
    "empty_patch_ids",
    "error_ids",
)
# (task, started_at, latency_ms, tokens_in, tokens_out, cost_usd); t2's row sits between t1's.
CALLS = [
    ("t1", "2026-11-28T09:00:00+00:00", 100.0, 1000, 50, 0.25),
    ("t2", "2026-11-28T09:00:05+00:00", 300.0, 900, 40, 0.0625),
    ("t1", "2026-11-28T09:00:10+00:00", 200.0, 2000, 60, 0.5),
    ("t1", "2026-11-28T09:00:20+00:00", 400.0, 3000, 70, 0.125),
]


def _git(cwd: Path, *args: str) -> str:
    done = subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)
    return done.stdout


def _write(root: Path, files: dict[str, str | bytes]) -> None:
    for name, data in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        if isinstance(data, bytes):
            (root / name).write_bytes(data)
        else:
            (root / name).write_text(data, encoding="utf-8")


def _repo(
    tmp_path: Path,
    after: dict[str, str | bytes] = AFTER,
    extra_base: dict[str, str | bytes] | None = None,
) -> tuple[Path, str, str]:
    # (repo, base commit, the agent's patch). mini-swe-agent 2.4.6 submits what the agent
    # wrote to patch.txt; its SWE-bench config asks for `git diff -- <source files>`, without
    # tests or scripts (config/benchmarks/swebench.yaml lines 77-101). git add -A, then git
    # diff --cached, is the patch of an agent that ignores that, new files and all.
    repo = tmp_path / "repo"
    base_files = {
        "pkg/__init__.py": "",
        "pkg/text.py": TEXT,
        "pkg/app.py": APP,
        **(extra_base or {}),
    }
    _write(repo, {**base_files, "tests/test_text.py": TEST})
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "base")
    base = _git(repo, "rev-parse", "HEAD").strip()
    _write(repo, after)
    _git(repo, "add", "-A")
    return repo, base, _git(repo, "diff", "--cached")


def _traj(
    run: Path, task_id: str, cost: float, calls: int, status: str | None, **info: str
) -> Path:
    # The keys mini-swe-agent 2.4.6 writes: DefaultAgent.serialize, plus the exit status,
    # submission and, after an exception, exception_str that process_instance merges in.
    data = {
        "info": {
            "model_stats": {"instance_cost": cost, "api_calls": calls},
            "exit_status": status,
            "submission": "",
            **info,
        },
        "messages": [],
        "trajectory_format": "mini-swe-agent-1.1",
        "instance_id": task_id,
    }
    path = run / task_id / f"{task_id}.traj.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _run(tmp_path: Path, patch: str) -> Path:
    # t1 submitted `patch` and the harness resolved it; t2 ran out of steps with no patch.
    run = tmp_path / "run-01"
    run.mkdir()
    rows = [
        {
            "task_id": task,
            "step": step,
            "started_at": at,
            "latency_ms": ms,
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "cost_usd": cost,
            "cached": False,
            "model": MODEL,
        }
        for step, (task, at, ms, tokens_in, tokens_out, cost) in enumerate(CALLS, 1)
    ]
    (run / "calls.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")
    preds = {
        task: {"model_name_or_path": MODEL, "instance_id": task, "model_patch": text}
        for task, text in (("t1", patch), ("t2", ""))
    }
    (run / "preds.json").write_text(json.dumps(preds, indent=2), encoding="utf-8")
    # 0.88 is within 1 % of the 0.875 the calls cost.
    _traj(run, "t1", 0.88, 3, "Submitted", submission=patch)
    _traj(run, "t2", 0.0625, 1, "LimitsExceeded")
    (run / "grades").mkdir()
    _report(
        run,
        submitted_ids=["t1", "t2"],
        completed_ids=["t1"],
        resolved_ids=["t1"],
        empty_patch_ids=["t2"],
    )
    return run


def _report(run: Path, **ids: list[str]) -> None:
    # The harness report in grades/, with the id lists of make_run_report; one not given is empty.
    assert set(ids) <= set(REPORT_IDS), ids
    report = {name: ids.get(name, []) for name in REPORT_IDS}
    (run / "grades" / REPORT).write_text(json.dumps({**report, "schema_version": 2}))


def _measure(run: Path, repo: Path, base: str, task_id: str, patch: str, strict: set[str]) -> dict:
    return metrics.task_metrics(
        run, GOLDEN, patch, task_id=task_id, golden_strict=strict, repo_dir=repo, base_commit=base
    )


def _submitted(run: Path, patch: str) -> None:
    # t1's trajectory as a run that submitted `patch`: preds.json and the trajectory agree.
    _traj(run, "t1", 0.88, 3, "Submitted", submission=patch)


def test_task_metrics_from_run_folder(tmp_path: Path) -> None:
    repo, base, patch = _repo(tmp_path)
    run = _run(tmp_path, patch)
    assert metrics.agent_patch(run, "t1") == patch

    got = _measure(run, repo, base, "t1", patch, {"normalize_whitespace"})
    # Reuse: greet's normalize_whitespace(); tidy's and wave's calls are builtin-type methods and
    # print. New functions in indexed files: tidy, wave and merge_copy, not tests/'s test_tidy.
    # Near-duplicates: only tidy. wave matches wave_check, which is test code, and merge_copy
    # matches merge as it was, which the patch changed: neither is in the pool.
    assert got == {
        "task_id": "t1",
        "outcome": "resolved",
        "resolved": True,
        "resolve_time_s": 20.4,
        "steps": 3,
        "llm_calls": 3,
        "tokens_in": 6000,
        "tokens_out": 180,
        "cost_usd": 0.875,
        "latency_p50_ms": 200.0,
        "latency_p95_ms": 380.0,
        "error": "",
        "golden_size": 2,
        "reuse_hits": 1,
        "reuse_recall": 0.5,
        "golden_strict_size": 1,
        "reuse_recall_strict": 1.0,
        "new_functions": 3,
        "near_duplicates": 1,
    }


def test_task_metrics_counts_library_files_only(tmp_path: Path) -> None:
    repo, base, patch = _repo(tmp_path, {**AFTER, **SCRATCH})
    run = _run(tmp_path, patch)
    golden = GOLDEN | {"merge"}
    # The whole patch: the image does not apply, and without it the root script's and the
    # test's shout() would make the recall 1.0.
    with pytest.raises(PatchError, match="does not apply"):
        golden_reuse(repo, base, patch)
    no_image = _git(repo, "diff", "--cached", "--", ".", ":(exclude)out.png")
    assert golden_reuse(repo, base, no_image).reuse == golden

    got = metrics.task_metrics(
        run,
        golden,
        patch,
        task_id="t1",
        golden_strict={"merge", "shout"},
        repo_dir=repo,
        base_commit=base,
    )
    # pkg/ only: greet's normalize_whitespace() and the new module's merge(). New functions:
    # tidy, wave, merge_copy and the new module's combine; the root script's check, a copy of
    # normalize_whitespace, is neither new nor a near-duplicate.
    assert {
        k: got[k] for k in ("outcome", "reuse_hits", "reuse_recall", "reuse_recall_strict")
    } == {
        "outcome": "resolved",
        "reuse_hits": 2,
        "reuse_recall": 2 / 3,
        "reuse_recall_strict": 0.5,
    }
    assert (got["new_functions"], got["near_duplicates"]) == (4, 1)

    # Scratch files alone: a patch with nothing to measure reuses nothing; no patch_error.
    scratch = _git(repo, "diff", "--cached", "--", "reproduce_issue.py", "tests", "out.png")
    _submitted(run, scratch)
    got = metrics.task_metrics(
        run,
        golden,
        scratch,
        task_id="t1",
        golden_strict={"merge", "shout"},
        repo_dir=repo,
        base_commit=base,
    )
    keys = ("outcome", "reuse_hits", "reuse_recall", "reuse_recall_strict", "new_functions")
    assert [got[k] for k in (*keys, "near_duplicates")] == ["resolved", 0, 0.0, 0.0, 0, 0]


def test_task_metrics_outcomes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo, base, patch = _repo(tmp_path)
    run = _run(tmp_path, patch)

    # t2 ran out of steps and submitted nothing: recall 0, strict recall 0 as it has a strict set.
    assert _measure(run, repo, base, "t2", metrics.agent_patch(run, "t2"), {"shout"}) == {
        "task_id": "t2",
        "outcome": "no_patch",
        "resolved": False,
        "resolve_time_s": None,
        "steps": 1,
        "llm_calls": 1,
        "tokens_in": 900,
        "tokens_out": 40,
        "cost_usd": 0.0625,
        "latency_p50_ms": 300.0,
        "latency_p95_ms": 300.0,
        "error": "LimitsExceeded",
        "golden_size": 2,
        "reuse_hits": 0,
        "reuse_recall": 0.0,
        "golden_strict_size": 1,
        "reuse_recall_strict": 0.0,
        "new_functions": 0,
        "near_duplicates": 0,
    }
    # Without a strict set, strict recall stays empty, never 0.
    assert _measure(run, repo, base, "t2", "", set())["reuse_recall_strict"] is None

    # A patch that does not apply at base_commit: the reuse and function counts stay empty.
    bad = patch.replace(" def greet(name):", " def greeting(name):")
    # The harness report grades t1 as resolved and wins over our strict PatchError; the reuse
    # cells stay empty and the error keeps the text.
    _submitted(run, bad)
    graded = _measure(run, repo, base, "t1", bad, {"normalize_whitespace"})
    assert (graded["outcome"], graded["resolved"]) == ("resolved", True)
    assert graded["reuse_recall"] is None
    assert graded["error"].startswith("PatchError: ")
    (run / "grades").rename(tmp_path / "grades-elsewhere")
    t1 = _measure(run, repo, base, "t1", bad, {"normalize_whitespace"})
    assert t1["outcome"] == "patch_error"
    assert t1["error"].startswith("PatchError: ") and "\n" not in t1["error"]
    for key in ("reuse_hits", "reuse_recall", "reuse_recall_strict", "new_functions"):
        assert t1[key] is None, key
    assert t1["near_duplicates"] is None
    assert (t1["golden_size"], t1["steps"], t1["resolve_time_s"]) == (2, 3, 20.4)
    # The exit status of a run that did not submit stays, first. No repo path, temporary
    # worktree or home directory reaches the CSV: tempfile.tempdir and HOME are moved so that
    # the worktree sits under the home.
    (tmp_path / "tmp").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "tmp"))
    monkeypatch.setenv("HOME", str(tmp_path))
    _traj(run, "t1", 0.88, 3, "LimitsExceeded")
    t1 = _measure(run, repo, base, "t1", bad, {"normalize_whitespace"})
    assert t1["outcome"] == "patch_error"
    check = "git apply --whitespace=nowarn --check --numstat -z"
    assert t1["error"].startswith(
        f"LimitsExceeded; PatchError: patch for {repo.name} at {base} does not apply: {check} "
        "failed in <worktree> (exit 1): "
    )
    assert str(tmp_path) not in t1["error"]
    # With HOME=/ the home directory is no prefix to drop: each "/" would become "~".
    monkeypatch.setenv("HOME", "/")
    t1 = _measure(run, repo, base, "t1", bad, {"normalize_whitespace"})
    assert "pkg/app.py" in t1["error"] and "~" not in t1["error"]
    # A patch git does not read file by file as its diff --git lines say is not measured, so a
    # file's diff never goes out with a test file's: here a test file's diff without a diff
    # --git line, and a test file's hunk that claims one line more than it has.
    plain = "--- a/tests/test_text.py\n+++ b/tests/test_text.py\n@@ -1 +1 @@\n-x\n+y\n"
    for bad in (patch + plain, patch.replace("@@ -2,3 +2,9 @@", "@@ -2,3 +2,10 @@")):
        _submitted(run, bad)
        t1 = _measure(run, repo, base, "t1", bad, {"normalize_whitespace"})
        assert (t1["outcome"], t1["reuse_recall"]) == ("patch_error", None)

    # No harness report: resolved stays empty and the outcome is not_graded, never unresolved.
    _submitted(run, patch)
    t1 = _measure(run, repo, base, "t1", patch, {"normalize_whitespace"})
    assert (t1["outcome"], t1["resolved"], t1["reuse_recall"]) == ("not_graded", None, 0.5)


def test_task_metrics_notes_skipped_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The patch leaves pkg/app.py unparsable and adds two library files no Python reads:
    # golden_reuse skips the three, so the measure is partial and the CSV's error says so. The
    # function listing leaves them out too, each with a log line, and counts no function of
    # them. pkg/old.py never parsed, so the golden set misses it as well: it is not counted.
    after = {**AFTER, "pkg/app.py": "def broken(:\n", **UNREADABLE}
    repo, base, patch = _repo(tmp_path, after, extra_base={"pkg/old.py": "def old(:\n"})
    run = _run(tmp_path, patch)
    t1 = _measure(run, repo, base, "t1", patch, {"normalize_whitespace"})
    # merge_copy is the one new function left.
    assert (t1["outcome"], t1["error"], t1["new_functions"]) == ("resolved", "skipped 3 files", 1)
    logs = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    files = [log for log in logs if "path" in log]
    assert sorted((f["path"], f["stage"], f["error"].split(":")[0]) for f in files) == [
        ("pkg/app.py", "after the patch", "SyntaxError"),
        ("pkg/deep.py", "after the patch", "RecursionError"),
        ("pkg/old.py", "after the patch", "SyntaxError"),
        ("pkg/old.py", "at base_commit", "SyntaxError"),
        ("pkg/rot.py", "after the patch", "LookupError"),
    ]


def test_task_metrics_raises(tmp_path: Path) -> None:
    repo, base, patch = _repo(tmp_path)
    run = _run(tmp_path, patch)
    with pytest.raises(ValueError, match="golden set is empty"):
        metrics.task_metrics(
            run, set(), patch, task_id="t1", golden_strict=set(), repo_dir=repo, base_commit=base
        )
    with pytest.raises(GitError, match="has no .git"):
        _measure(run, tmp_path / "no-repo", base, "t1", patch, set())

    # mini-swe-agent's own cost, 0.9, is 2.9 % above the 0.875 the calls cost.
    _traj(run, "t1", 0.9, 3, "Submitted", submission=patch)
    with pytest.raises(ValueError, match="1 %"):
        _measure(run, repo, base, "t1", patch, set())
    _traj(run, "t1", 0.875, 3, "Submitted", submission=patch)

    (run / "grades" / "second.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="more than one harness report"):
        _measure(run, repo, base, "t1", patch, set())


def test_task_metrics_refuses_runs_it_cannot_explain(tmp_path: Path) -> None:
    repo, base, patch = _repo(tmp_path)
    run = _run(tmp_path, patch)
    # mini-swe-agent writes a preds.json entry for every task it processes, so a task without
    # one never ran: it is no agent failure.
    with pytest.raises(KeyError, match="t3"):
        metrics.agent_patch(run, "t3")

    # The adapter or the environment raised (a spend cap hit, an unpriced call, retries used
    # up): mini-swe-agent records an empty patch and the exception's class name as the exit
    # status, None after an interrupt. That says nothing of the agent.
    for status in ("SpendCapExceeded", "CostUnknown", "MissingUsage", "RateLimitError", None):
        _traj(run, "t2", 0.0625, 1, status, exception_str="the call failed")
        with pytest.raises(ValueError, match=rf"t2: exit status {status!r} .*rerun it"):
            _measure(run, repo, base, "t2", "", {"shout"})
    # The ways the agent ends a run itself are agent outcomes: no patch, recall 0.
    for status in ("LimitsExceeded", "TimeExceeded", "RepeatedFormatError"):
        _traj(run, "t2", 0.0625, 1, status)
        t2 = _measure(run, repo, base, "t2", "", {"shout"})
        assert (t2["outcome"], t2["error"], t2["reuse_recall"]) == ("no_patch", status, 0.0)
    # A preds.json entry of "" without a trajectory or a call: the environment failed before
    # the agent existed, so nothing called the model (process_instance, swebench.py lines 145-176).
    preds = json.loads((run / "preds.json").read_text(encoding="utf-8"))
    preds["t3"] = {"model_name_or_path": MODEL, "instance_id": "t3", "model_patch": ""}
    (run / "preds.json").write_text(json.dumps(preds), encoding="utf-8")
    with pytest.raises(ValueError, match="t3: no trajectory .*rerun it"):
        _measure(run, repo, base, "t3", metrics.agent_patch(run, "t3"), {"shout"})
    # The trajectory submitted a patch that preds.json does not hold, or another one, or none
    # while preds.json holds one: the two files come from different runs.
    with pytest.raises(ValueError, match="t1: .*preds.json"):
        _measure(run, repo, base, "t1", "", {"normalize_whitespace"})
    for submission in (patch.replace("greet", "great"), ""):
        _submitted(run, submission)
        with pytest.raises(ValueError, match="t1: .*preds.json"):
            _measure(run, repo, base, "t1", patch, {"normalize_whitespace"})
    _submitted(run, patch)

    # Experiment runs leave the response cache off, so a call served from it is an error.
    rows = [json.loads(line) for line in (run / "calls.jsonl").read_text().splitlines()]
    rows[2]["cached"] = True  # t1's second call
    (run / "calls.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="t1: .*cache"):
        _measure(run, repo, base, "t1", patch, {"normalize_whitespace"})


def test_task_metrics_takes_each_grade(tmp_path: Path) -> None:
    repo, base, patch = _repo(tmp_path)
    run = _run(tmp_path, patch)
    for ids, outcome in (("unresolved_ids", "unresolved"), ("error_ids", "harness_error")):
        _report(run, submitted_ids=["t1"], **{ids: ["t1"]})
        t1 = _measure(run, repo, base, "t1", patch, {"normalize_whitespace"})
        assert (t1["outcome"], t1["resolved"], t1["reuse_recall"]) == (outcome, False, 0.5)

    # A report that does not grade t1 (make_run_report lists an instance with no prediction as
    # incomplete) comes from other predictions, or the harness never finished t1: whether our
    # check rejects the patch or accepts it, that raises, never a resolved=False row.
    _report(run, incomplete_ids=["t1"])
    bad = patch.replace(" def greet(name):", " def greeting(name):")
    for submitted in (bad, patch):
        _submitted(run, submitted)
        with pytest.raises(ValueError, match="does not grade t1"):
            _measure(run, repo, base, "t1", submitted, {"normalize_whitespace"})

    # A patch our check rejects takes whatever grade the report gives it, reuse cells empty.
    _submitted(run, bad)
    for ids, outcome in (("unresolved_ids", "unresolved"), ("error_ids", "harness_error")):
        _report(run, submitted_ids=["t1"], **{ids: ["t1"]})
        t1 = _measure(run, repo, base, "t1", bad, {"normalize_whitespace"})
        assert (t1["outcome"], t1["resolved"], t1["reuse_recall"]) == (outcome, False, None)
        assert t1["error"].startswith("PatchError: ")


def test_task_metrics_no_patch_under_every_report(tmp_path: Path) -> None:
    repo, base, patch = _repo(tmp_path)
    run = _run(tmp_path, patch)
    # SWE-bench lists an empty patch under empty_patch_ids; a whitespace-only one it may try and
    # fail to apply (error_ids). Either way the agent submitted nothing: no_patch, recall 0.
    for ids in ("empty_patch_ids", "unresolved_ids", "error_ids"):
        _report(run, **{ids: ["t2"]})
        t2 = _measure(run, repo, base, "t2", "", {"shout"})
        assert (t2["outcome"], t2["resolved"], t2["reuse_recall"]) == ("no_patch", False, 0.0)
    # It can never resolve one, so such a report comes from other predictions.
    _report(run, resolved_ids=["t2"])
    with pytest.raises(ValueError, match="t2: .*resolves it, yet preds.json holds no patch"):
        _measure(run, repo, base, "t2", "", {"shout"})
    # Without a report, resolved stays empty.
    (run / "grades" / REPORT).unlink()
    t2 = _measure(run, repo, base, "t2", "", {"shout"})
    assert (t2["outcome"], t2["resolved"], t2["reuse_recall"]) == ("no_patch", None, 0.0)
    # A run that submitted an empty patch is no_patch too, with no exit status in the error.
    _traj(run, "t2", 0.0625, 1, "Submitted")
    t2 = _measure(run, repo, base, "t2", "", {"shout"})
    assert (t2["outcome"], t2["error"], t2["reuse_recall"]) == ("no_patch", "", 0.0)


@pytest.mark.parametrize("failure", ["timeout", "signal"])
def test_task_metrics_git_timeout_or_kill_is_a_git_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    repo, base, patch = _repo(tmp_path)
    run = _run(tmp_path, patch)
    real_run = subprocess.run

    def flaky(args: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        # Only git apply fails, and not because of the patch: it times out, or a signal ends it
        # (the OOM killer's SIGKILL).
        if args[:2] == ["git", "apply"]:
            if failure == "timeout":
                raise subprocess.TimeoutExpired(args, kw["timeout"])
            return subprocess.CompletedProcess(args, -signal.SIGKILL, "", "")
        return real_run(args, **kw)

    monkeypatch.setattr(subprocess, "run", flaky)
    # The split into the library part is the first git apply: a GitError, never a PatchError.
    with pytest.raises(GitError, match="git apply --whitespace=nowarn --numstat -z"):
        _measure(run, repo, base, "t1", patch, {"normalize_whitespace"})


def test_append_rows(tmp_path: Path) -> None:
    for name, columns in (("runs.csv", metrics.RUNS_COLUMNS), ("reuse.csv", metrics.REUSE_COLUMNS)):
        header = ",".join(columns)
        # The committed files start with the same header.
        assert (ROOT / "results" / name).read_text(encoding="utf-8").splitlines()[0] == header
        (tmp_path / name).write_text(header + "\n", encoding="utf-8")
    run = {
        "run_id": "run-01",
        "started_at_utc": "2026-11-28T09:00:00+00:00",
        "git_commit": "c" * 40,
        "poc": "A",
        "variant": "tfidf",
        "model": MODEL,
    }
    task = {
        "task_id": "t1",
        "outcome": "patch_error",
        "resolved": True,
        "resolve_time_s": 20.4,
        "steps": 3,
        "llm_calls": 3,
        "tokens_in": 6000,
        "tokens_out": 180,
        "cost_usd": 0.875,
        "latency_p50_ms": 200.0,
        "latency_p95_ms": 380.0,
        "error": "PatchError: a, b",
        "golden_size": 2,
        "reuse_hits": None,
        "reuse_recall": None,
        "golden_strict_size": 0,
        "reuse_recall_strict": None,
        "new_functions": None,
        "near_duplicates": None,
    }
    metrics.append_rows(tmp_path, run, [task])
    assert (tmp_path / "runs.csv").read_text(encoding="utf-8").splitlines()[1:] == [
        f"run-01,2026-11-28T09:00:00+00:00,{'c' * 40},A,tfidf,{MODEL},t1,patch_error,20.4,3,3,"
        '6000,180,0.875,200.0,380.0,"PatchError: a, b"'
    ]
    assert (tmp_path / "reuse.csv").read_text(encoding="utf-8").splitlines()[1:] == [
        "run-01,t1,tfidf,2,,,0,,,"
    ]

    files = [tmp_path / "runs.csv", tmp_path / "reuse.csv"]
    before = [path.read_bytes() for path in files]
    # t1 is already there, so t2 is not written either.
    with pytest.raises(ValueError, match=r"\('run-01', 't1'\)"):
        metrics.append_rows(tmp_path, run, [{**task, "task_id": "t2"}, task])
    with pytest.raises(ValueError, match=r"\('run-01', 't2'\)"):
        metrics.append_rows(tmp_path, run, [{**task, "task_id": "t2"}] * 2)
    (tmp_path / "reuse.csv").write_text("run_id,task_id\n", encoding="utf-8")
    with pytest.raises(ValueError, match="header"):
        metrics.append_rows(tmp_path, run, [{**task, "task_id": "t2"}])
    assert (tmp_path / "runs.csv").read_bytes() == before[0]


def test_task_metrics_refuses_a_folder_with_two_attempts(tmp_path: Path) -> None:
    repo, base, patch = _repo(tmp_path)
    run = _run(tmp_path, patch)
    # A rerun into the same folder: calls.jsonl is append-only, so a call of the first attempt
    # stays beside the three the rerun's trajectory made.
    rows = (run / "calls.jsonl").read_text(encoding="utf-8").splitlines()
    (run / "calls.jsonl").write_text("\n".join([rows[0], *rows]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="t1: 4 calls.jsonl rows, but the trajectory made 3"):
        _measure(run, repo, base, "t1", patch, {"normalize_whitespace"})


def test_task_metrics_refuses_a_call_without_a_finite_cost(tmp_path: Path) -> None:
    repo, base, patch = _repo(tmp_path)
    run = _run(tmp_path, patch)
    calls = run / "calls.jsonl"
    rows = [json.loads(line) for line in calls.read_text(encoding="utf-8").splitlines()]
    # json.loads reads NaN and Infinity, and a NaN cost passes every comparison of the 1 % check;
    # a flag, a null and a numeric string are no cost either.
    for cost in (float("nan"), float("inf"), -0.5, True, None, "0.25"):
        rows[0]["cost_usd"] = cost
        calls.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        with pytest.raises(ValueError, match=r"t1: calls.jsonl steps \[1\] have no finite"):
            _measure(run, repo, base, "t1", patch, {"normalize_whitespace"})
    # A cost of exactly 0 is a finite number >= 0, as spent_usd counts it.
    rows[0]["cost_usd"] = 0.0
    calls.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    _traj(run, "t1", 0.625, 3, "Submitted", submission=patch)
    assert _measure(run, repo, base, "t1", patch, {"normalize_whitespace"})["cost_usd"] == 0.625


def test_task_metrics_notes_unpriced_attempts(tmp_path: Path) -> None:
    repo, base, patch = _repo(tmp_path)
    run = _run(tmp_path, patch)
    # Two of t1's attempts timed out and may have been billed; the third row is t2's.
    rows = [
        {"task_id": t, "step": 1, "started_at": "x", "error": "Timeout", "estimate_usd": 0.01}
        for t in ("t1", "t1", "t2")
    ]
    (run / "unpriced.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")
    t1 = _measure(run, repo, base, "t1", patch, {"normalize_whitespace"})
    assert (t1["outcome"], t1["error"], t1["cost_usd"]) == (
        "resolved",
        "2 unpriced attempts",
        0.875,
    )


def test_task_metrics_notes_a_changed_file_unread_at_base(tmp_path: Path) -> None:
    # pkg/cr.py holds a bare carriage return, so golden_reuse cannot read the file the patch
    # changes at base_commit: its calls go unmeasured, and the CSV says so.
    after = {**AFTER, "pkg/cr.py": b"x = 1\ry = 3\n"}
    repo, base, _ = _repo(tmp_path, after, extra_base={"pkg/cr.py": b"x = 1\ry = 2\n"})
    # Read as bytes: text mode's universal newlines would turn the patch's \r into a line end.
    diff = subprocess.run(["git", "diff", "--cached"], cwd=repo, check=True, capture_output=True)
    patch = diff.stdout.decode("utf-8")
    assert "x = 1\ry = 3" in patch
    run = _run(tmp_path, patch)
    t1 = _measure(run, repo, base, "t1", patch, {"normalize_whitespace"})
    assert (t1["outcome"], t1["error"]) == ("resolved", "skipped 1 files")


def test_task_metrics_notes_functions_near_duplicates_skipped(tmp_path: Path) -> None:
    # A new function nested past the recursion limit, which normalize cannot walk.
    deep = "def total(a):\n    x = " + " + ".join(["a"] * 600) + "\n    y = x\n    return y\n"
    repo, base, patch = _repo(tmp_path, {**AFTER, "pkg/deep_sum.py": deep})
    run = _run(tmp_path, patch)
    t1 = _measure(run, repo, base, "t1", patch, {"normalize_whitespace"})
    assert (t1["outcome"], t1["error"]) == ("resolved", "near-duplicates skipped 1 functions")


def test_scrub_writes_the_home_directory_as_tilde(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # runs.csv is committed: a path under the home folder, neither the repo nor a worktree,
    # must not name the user.
    monkeypatch.setenv("HOME", str(tmp_path))
    assert metrics._scrub(f"read {tmp_path}/x.py failed", Path("r")) == "read ~/x.py failed"


def test_scrub_keeps_the_text_for_a_repo_dir_without_a_name() -> None:
    # "." and "/" have no name to write in their place; replacing them would eat every dot or
    # slash of the message.
    text = "patch for . at abc: a.py/b.py failed"
    assert metrics._scrub(text, Path(".")) == text
    assert metrics._scrub("x/y.py", Path("/")) == "x/y.py"
