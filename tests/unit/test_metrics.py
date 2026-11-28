import json
import subprocess
import tempfile
from pathlib import Path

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


def _repo(tmp_path: Path, after: dict[str, str | bytes] = AFTER) -> tuple[Path, str, str]:
    # (repo, base commit, the agent's patch). mini-swe-agent 2.4.6 submits what the agent
    # wrote to patch.txt; its SWE-bench config asks for `git diff -- <source files>`, without
    # tests or scripts (config/benchmarks/swebench.yaml lines 77-101). git add -A, then git
    # diff --cached, is the patch of an agent that ignores that, new files and all.
    repo = tmp_path / "repo"
    base_files = {"pkg/__init__.py": "", "pkg/text.py": TEXT, "pkg/app.py": APP}
    _write(repo, {**base_files, "tests/test_text.py": TEST})
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "base")
    base = _git(repo, "rev-parse", "HEAD").strip()
    _write(repo, after)
    _git(repo, "add", "-A")
    return repo, base, _git(repo, "diff", "--cached")


def _traj(run: Path, task_id: str, cost: float, calls: int, status: str) -> Path:
    # The keys mini-swe-agent 2.4.6 writes: DefaultAgent.serialize, plus the exit status and
    # submission that process_instance merges in.
    data = {
        "info": {
            "model_stats": {"instance_cost": cost, "api_calls": calls},
            "exit_status": status,
            "submission": "",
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
    _traj(run, "t1", 0.88, 3, "Submitted")
    _traj(run, "t2", 0.0625, 1, "LimitsExceeded")
    (run / "grades").mkdir()
    report = {
        "submitted_ids": ["t1", "t2"],
        "completed_ids": ["t1"],
        "resolved_ids": ["t1"],
        "unresolved_ids": [],
        "empty_patch_ids": ["t2"],
        "error_ids": [],
        "schema_version": 2,
    }
    (run / "grades" / "anthropic__claude-haiku-5-5.run-01.json").write_text(json.dumps(report))
    return run


def _measure(run: Path, repo: Path, base: str, task_id: str, patch: str, strict: set[str]) -> dict:
    return metrics.task_metrics(
        run, GOLDEN, patch, task_id=task_id, golden_strict=strict, repo_dir=repo, base_commit=base
    )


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

    # t3 never started (no trajectory, no call, not in preds.json); it is kept, not dropped.
    # Without a strict set, strict recall stays empty, never 0.
    assert metrics.agent_patch(run, "t3") == ""
    assert _measure(run, repo, base, "t3", "", set()) == {
        "task_id": "t3",
        "outcome": "no_patch",
        "resolved": False,
        "resolve_time_s": None,
        "steps": None,
        "llm_calls": 0,
        "tokens_in": 0,
        "tokens_out": 0,
        "cost_usd": 0.0,
        "latency_p50_ms": None,
        "latency_p95_ms": None,
        "error": "no trajectory",
        "golden_size": 2,
        "reuse_hits": 0,
        "reuse_recall": 0.0,
        "golden_strict_size": 0,
        "reuse_recall_strict": None,
        "new_functions": 0,
        "near_duplicates": 0,
    }

    # A patch that does not apply at base_commit: the reuse and function counts stay empty.
    bad = patch.replace(" def greet(name):", " def greeting(name):")
    # The harness report grades t1 as resolved and wins over our strict PatchError; the reuse
    # cells stay empty and the error keeps the text.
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
    # The exit status of a run that did not submit stays, first; no repo path or home directory
    # reaches the CSV. TMPDIR and HOME are moved so the worktree path sits under the home.
    (tmp_path / "tmp").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "tmp"))
    monkeypatch.setenv("HOME", str(tmp_path))
    _traj(run, "t1", 0.88, 3, "LimitsExceeded")
    t1 = _measure(run, repo, base, "t1", bad, {"normalize_whitespace"})
    assert t1["outcome"] == "patch_error"
    assert t1["error"].startswith("LimitsExceeded; PatchError: ")
    assert str(repo) not in t1["error"] and repo.name in t1["error"]
    assert "~/tmp/golden-reuse-" in t1["error"] and str(tmp_path) not in t1["error"]
    _traj(run, "t1", 0.88, 3, "Submitted")
    # A patch git does not read file by file as its diff --git lines say is not measured, so a
    # file's diff never goes out with a test file's: here a test file's diff without a diff
    # --git line, and a test file's hunk that claims one line more than it has.
    plain = "--- a/tests/test_text.py\n+++ b/tests/test_text.py\n@@ -1 +1 @@\n-x\n+y\n"
    for bad in (patch + plain, patch.replace("@@ -2,3 +2,9 @@", "@@ -2,3 +2,10 @@")):
        t1 = _measure(run, repo, base, "t1", bad, {"normalize_whitespace"})
        assert (t1["outcome"], t1["reuse_recall"]) == ("patch_error", None)

    # No harness report: resolved stays empty and the outcome is not_graded, never unresolved.
    t1 = _measure(run, repo, base, "t1", patch, {"normalize_whitespace"})
    assert (t1["outcome"], t1["resolved"], t1["reuse_recall"]) == ("not_graded", None, 0.5)


def test_task_metrics_notes_skipped_files(tmp_path: Path) -> None:
    # A library file the patch leaves unparsable is skipped by golden_reuse: the measure is
    # partial, and the CSV's error says so.
    repo, base, patch = _repo(tmp_path, {**AFTER, "pkg/app.py": "def broken(:\n"})
    run = _run(tmp_path, patch)
    t1 = _measure(run, repo, base, "t1", patch, {"normalize_whitespace"})
    assert t1["outcome"] == "resolved"
    assert t1["error"] == "skipped 1 files"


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
    _traj(run, "t1", 0.9, 3, "Submitted")
    with pytest.raises(ValueError, match="1 %"):
        _measure(run, repo, base, "t1", patch, set())
    _traj(run, "t1", 0.875, 3, "Submitted")

    (run / "t2" / "t2.traj.json").unlink()
    with pytest.raises(ValueError, match="no trajectory"):
        _measure(run, repo, base, "t2", "", set())

    (run / "grades" / "second.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="more than one harness report"):
        _measure(run, repo, base, "t1", patch, set())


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
