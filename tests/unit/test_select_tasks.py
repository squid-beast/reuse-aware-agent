import hashlib
import json
import random
import signal
import subprocess
import sys
import types
from pathlib import Path
from typing import Any, NoReturn

import pytest

from eval import select_tasks as sel


def _git(cwd: Path, *args: str) -> str:
    done = subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)
    return done.stdout.strip()


HELPERS = ("helper", "step_a", "step_b", "step_c", "step_d")
HELPER = "\n\n".join(f"def {name}(x):\n    return x\n" for name in HELPERS)
APP = "from helper import helper\n\n\ndef run(x):\n    return x\n"
_HEAD = "--- a/app.py\n+++ b/app.py\n@@ -4,2 +4,2 @@\n def run(x):\n-    return x\n"
PATCH_CALL = _HEAD + "+    return helper(x)\n"
PATCH_NO_CALL = _HEAD + "+    return len(x)\n"
# Calls all five helpers, none in alphabetical order.
PATCH_MANY = _HEAD + "+    return step_d(step_b(helper(step_c(step_a(x)))))\n"
# Its context line is `def run(y):`, which app.py does not have, so git apply rejects it.
PATCH_BAD = _HEAD.replace("run(x)", "run(y)") + "+    return helper(x)\n"


def _rows(tmp_path: Path) -> list[dict[str, str]]:
    # Five tasks on one fixture repo; t1 and t3 add only a builtin call, so their reuse set is
    # empty. Seed 0 walks them in the order t3, t2, t1, t5, t4.
    repo = tmp_path / "src_repo"
    repo.mkdir()
    (repo / "helper.py").write_text(HELPER)
    (repo / "app.py").write_text(APP)
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "base")
    base = _git(repo, "rev-parse", "HEAD")
    patches = {"t1": PATCH_NO_CALL, "t2": PATCH_CALL, "t3": PATCH_NO_CALL}
    return [
        {
            "instance_id": f"t{i}",
            "repo": str(repo),
            "base_commit": base,
            "patch": patches.get(f"t{i}", PATCH_CALL),
        }
        for i in range(1, 6)
    ]


def _audit(path: Path, tasks: dict[str, Any] | None = None) -> Path:
    # An audit file shaped like data/golden_audit.json; it lists no task unless told to.
    audit = {"version": 1, "rule": "a call that is no repo function", "tasks": tasks or {}}
    path.write_text(json.dumps(audit, indent=1, sort_keys=True) + "\n")
    return path


def _run(
    tmp_path: Path, rows: list[dict[str, str]], n: int | None, audit: Path | None = None, **kw: int
) -> dict:
    audit = audit or _audit(tmp_path / "no-audit.json")
    return sel.select_tasks(rows, n, 0, tmp_path / "repos", tmp_path / "golden", audit=audit, **kw)


def _logged(capsys: pytest.CaptureFixture[str]) -> list[dict[str, Any]]:
    # The JSON log lines written to stderr since the last read.
    return [json.loads(line) for line in capsys.readouterr().err.splitlines()]


def _order() -> list[str]:
    order = [f"t{i}" for i in range(1, 6)]
    random.Random(0).shuffle(order)
    return order


def test_select_follows_seed_order_and_stops_at_n(tmp_path: Path) -> None:
    rows = _rows(tmp_path)
    order = _order()
    out = _run(tmp_path, rows, 2)
    # Walk the shuffled order by hand: skip the ids whose patch has no reuse, take two.
    expected = [i for i in order if i in {"t2", "t4", "t5"}][:2]
    assert [t["instance_id"] for t in out["tasks"]] == expected
    assert out["stopped_reason"] == "found 2"
    assert out["examined"] == order.index(expected[-1]) + 1
    assert out["tasks"][0]["reuse"] == ["helper"]
    assert out["revision"] == sel.REVISION and out["seed"] == 0


def test_select_counts_skips_and_exhausts(tmp_path: Path) -> None:
    out = _run(tmp_path, _rows(tmp_path), 30)
    assert out["examined"] == 5
    assert out["skipped"] == {"empty reuse set": 2}
    assert len(out["tasks"]) == 3
    assert out["stopped_reason"] == "exhausted 5 tasks"


def test_select_cache_guard_stops_and_keeps_results(tmp_path: Path) -> None:
    out = _run(tmp_path, _rows(tmp_path), 30, limit_bytes=1)
    assert out["stopped_reason"].startswith("cache over")
    assert out["examined"] == 1


def test_select_records_skipped_files(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rows = _rows(tmp_path)
    # z.py, committed to the repo, and a.py, which every patch adds, do not parse.
    repo = Path(rows[0]["repo"])
    (repo / "z.py").write_text("def z(:\n")
    _git(repo, "add", "z.py")
    _git(repo, "commit", "-q", "-m", "z")
    head = _git(repo, "rev-parse", "HEAD")
    for r in rows:
        r["base_commit"] = head
        r["patch"] += "--- /dev/null\n+++ b/a.py\n@@ -0,0 +1 @@\n+def a(:\n"
    first = _run(tmp_path, rows, 2)
    entry = json.loads((tmp_path / "golden" / "t2.json").read_text())
    # Sorted, though golden_reuse lists z.py, skipped at base_commit, first.
    assert [s.split(": ")[:2] for s in entry["skipped"]] == [
        ["a.py after the patch", "SyntaxError"],
        ["z.py at base_commit", "SyntaxError"],
    ]
    # Each task's log line counts them, whether it was computed or read from the cache.
    n = first["examined"]
    assert [(line["cached"], line["skipped"]) for line in _logged(capsys)] == [(False, 2)] * n
    assert _run(tmp_path, rows, 2) == first
    assert [(line["cached"], line["skipped"]) for line in _logged(capsys)] == [(True, 2)] * n


def test_select_cached_rerun_ignores_the_cache_guard(tmp_path: Path) -> None:
    rows = _rows(tmp_path)
    first = _run(tmp_path, rows, 2)
    # The guard runs only before a task that is not cached, and a rerun computes none.
    assert _run(tmp_path, rows, 2, limit_bytes=1) == first


def test_select_clone_failure_stops(tmp_path: Path) -> None:
    rows = _rows(tmp_path)
    # A file:// URL goes to git as is, and git fails to clone a repo that does not exist.
    rows[0]["repo"] = f"file://{tmp_path / 'missing'}"
    out = _run(tmp_path, rows, 30)
    assert out["stopped_reason"] == f"clone failed: file://{tmp_path / 'missing'}"
    assert out["examined"] == _order().index("t1")


def test_select_rerun_uses_cache(tmp_path: Path) -> None:
    rows = _rows(tmp_path)
    first = _run(tmp_path, rows, 2)
    for r in rows:  # a broken repo would fail a fresh computation
        r["repo"] = str(tmp_path / "gone")
    assert _run(tmp_path, rows, 2) == first


def test_select_patch_error_is_a_cached_skip(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = _rows(tmp_path)
    rows[0]["patch"] = PATCH_BAD  # t1
    out = _run(tmp_path, rows, 30)
    assert out["skipped"] == {"empty reuse set": 1, "patch error": 1}
    assert out["stopped_reason"] == "exhausted 5 tasks"
    [log] = [line for line in _logged(capsys) if line["instance_id"] == "t1"]
    assert log["outcome"] == "patch error" and "does not apply" in log["error"]
    entry = json.loads((tmp_path / "golden" / "t1.json").read_text())
    assert (entry["outcome"], entry["error"]) == ("patch error", log["error"])
    assert entry["skipped"] == [] and log["skipped"] == 0
    # The patch fails the same way every time, so a rerun takes the skip from the cache: the
    # repo is gone, and a fresh computation would raise.
    for r in rows:
        r["repo"] = str(tmp_path / "gone")
    assert _run(tmp_path, rows, 30) == out
    [log] = [line for line in _logged(capsys) if line["instance_id"] == "t1"]
    assert log["cached"] is True and log["error"] == entry["error"]


def test_select_git_failure_stops_and_caches_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = _rows(tmp_path)
    base = rows[0]["base_commit"]
    rows[0]["base_commit"] = "0" * 40  # t1: the clone lacks it and the fetch of it fails
    out = _run(tmp_path, rows, 30)
    assert out["stopped_reason"] == "git failed: t1"
    assert out["examined"] == _order().index("t1")
    assert sorted(p.name for p in (tmp_path / "golden").iterdir()) == ["t2.json", "t3.json"]
    [log] = [line for line in _logged(capsys) if line["instance_id"] == "t1"]
    assert log["outcome"] == "git failed" and "git fetch origin" in log["error"]
    # Nothing is cached for t1, so once git works again a rerun retries it and keeps exactly
    # what a run without the failure keeps.
    rows[0]["base_commit"] = base
    audit = _audit(tmp_path / "no-audit.json")
    clean = sel.select_tasks(rows, 30, 0, tmp_path / "repos2", tmp_path / "golden2", audit=audit)
    assert _run(tmp_path, rows, 30) == clean


@pytest.mark.parametrize("failure", ["timeout", "signal"])
def test_select_git_apply_timeout_or_kill_stops_and_caches_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    failure: str,
) -> None:
    rows = _rows(tmp_path)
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
    out = _run(tmp_path, rows, 30)
    first = _order()[0]
    assert out["stopped_reason"] == f"git failed: {first}"
    assert out["examined"] == 0 and out["tasks"] == []
    # Not a cached patch error: nothing is written, so a rerun retries the task.
    assert list((tmp_path / "golden").iterdir()) == []
    [log] = [line for line in _logged(capsys) if line["instance_id"] == first]
    assert log["outcome"] == "git failed" and "git apply" in log["error"]


def test_select_apply_failing_after_its_check_stops_and_caches_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = _rows(tmp_path)
    real_run = subprocess.run

    def disk_full(args: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        # `git apply --check` passes, so the patch is fine; the real apply then fails to write.
        if args == ["git", "apply", "-v", "--whitespace=nowarn"]:
            error = "error: unable to write file 'app.py': No space left on device"
            return subprocess.CompletedProcess(args, 1, "", error)
        return real_run(args, **kw)

    monkeypatch.setattr(subprocess, "run", disk_full)
    out = _run(tmp_path, rows, 30)
    first = _order()[0]
    assert out["stopped_reason"] == f"git failed: {first}"
    assert out["examined"] == 0 and out["tasks"] == []
    assert list((tmp_path / "golden").iterdir()) == []
    [log] = [line for line in _logged(capsys) if line["instance_id"] == first]
    assert log["outcome"] == "git failed" and "No space left" in log["error"]


def test_select_stale_cache_entry_is_recomputed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = _rows(tmp_path)
    first = _run(tmp_path, rows, 30)
    golden = tmp_path / "golden"
    # Each entry now claims an empty reuse set for a task that has one; only its stamp says
    # whether it may be trusted.
    stale = {
        "t2": {"extractor_version": sel.EXTRACTOR_VERSION - 1, "revision": sel.REVISION},
        "t4": {"extractor_version": sel.EXTRACTOR_VERSION, "revision": "0" * 40},
        "t5": {},  # written before entries carried either field
    }
    for iid, stamp in stale.items():
        entry = json.loads((golden / f"{iid}.json").read_text())
        entry = {k: v for k, v in entry.items() if k not in ("extractor_version", "revision")}
        entry.update(stamp, outcome="empty reuse set")
        (golden / f"{iid}.json").write_text(json.dumps(entry))
    capsys.readouterr()
    assert _run(tmp_path, rows, 30) == first
    assert {line["instance_id"] for line in _logged(capsys) if not line["cached"]} == set(stale)
    for iid in stale:
        entry = json.loads((golden / f"{iid}.json").read_text())
        stamp = (entry["extractor_version"], entry["revision"], entry["outcome"])
        assert stamp == (sel.EXTRACTOR_VERSION, sel.REVISION, "kept")


def test_select_audit_removal_lets_the_next_task_in(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = _rows(tmp_path)
    order = _order()
    with_reuse = [i for i in order if i in {"t2", "t4", "t5"}]
    # The audit finds that helper, the one name of the first task with a reuse set, is no repo
    # function there.
    gone = {"audited": True, "remove": {"helper": "`helper(x)` calls a local variable"}}
    audit = _audit(tmp_path / "audit.json", {with_reuse[0]: gone})
    out = _run(tmp_path, rows, 2, audit=audit)
    assert [t["instance_id"] for t in out["tasks"]] == with_reuse[1:]
    assert out["examined"] == order.index(with_reuse[-1]) + 1
    assert out["skipped"] == {"empty after audit": 1, "empty reuse set": 2}
    [log] = [line for line in _logged(capsys) if line["instance_id"] == with_reuse[0]]
    assert log["outcome"] == "empty after audit"
    # The cache keeps what the extractor found, so without the removal a rerun keeps the task
    # again from the cache alone: the repo is gone, and a fresh computation would raise.
    entry = json.loads((tmp_path / "golden" / f"{with_reuse[0]}.json").read_text())
    assert (entry["outcome"], entry["reuse"]) == ("kept", ["helper"])
    for r in rows:
        r["repo"] = str(tmp_path / "gone")
    again = _run(tmp_path, rows, 2)
    assert [t["instance_id"] for t in again["tasks"]] == with_reuse[:2]


def test_select_audit_marks_unlisted_tasks(tmp_path: Path) -> None:
    rows = _rows(tmp_path)
    # app.py now calls helper, and every patch wraps that call in step_a: reuse is
    # {helper, step_a}, reuse_strict only {step_a}, the one call added beyond those removed.
    repo = Path(rows[0]["repo"])
    (repo / "app.py").write_text(APP.replace("return x", "return helper(x)"))
    _git(repo, "commit", "-qam", "call helper")
    head = _git(repo, "rev-parse", "HEAD")
    patch = "--- a/app.py\n+++ b/app.py\n@@ -5 +5 @@\n-    return helper(x)\n"
    for r in rows:
        r["base_commit"], r["patch"] = head, patch + "+    return step_a(helper(x))\n"
    listed, unlisted = _order()[:2]
    why = "`step_a(helper(x))` calls a local variable"
    audit = _audit(tmp_path / "audit.json", {listed: {"audited": True, "remove": {"step_a": why}}})
    out = _run(tmp_path, rows, 2, audit=audit)
    fields = ("instance_id", "reuse", "reuse_strict", "golden", "golden_strict", "audited")
    both = ["helper", "step_a"]
    assert [tuple(t[k] for k in fields) for t in out["tasks"]] == [
        (listed, both, ["step_a"], ["helper"], [], True),
        (unlisted, both, ["step_a"], both, ["step_a"], False),
    ]
    assert out["audit_file"] == str(audit)
    assert out["audit_sha256"] == hashlib.sha256(audit.read_bytes()).hexdigest()
    # A missing audit file stops the selection before it looks at any task.
    with pytest.raises(FileNotFoundError):
        sel.select_tasks(rows, 2, 0, tmp_path / "r", tmp_path / "g", audit=tmp_path / "none")
    assert not (tmp_path / "g").exists()


def test_select_cache_write_is_atomic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rows = _rows(tmp_path)

    def torn(self: Path, data: str, *args: Any, **kwargs: Any) -> NoReturn:
        with self.open("w", encoding="utf-8") as f:
            f.write(data[: len(data) // 2])
        raise OSError("disk full")

    # The first cache write stops halfway, as in a crash or a full disk.
    monkeypatch.setattr(Path, "write_text", torn)
    with pytest.raises(OSError, match="disk full"):
        _run(tmp_path, rows, 1)
    # Only a finished write may become <id>.json, the file a rerun trusts.
    assert list((tmp_path / "golden").glob("*.json")) == []


def test_select_load_rows_reads_the_pinned_dataset(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, str, str]] = []
    row = {"instance_id": "i", "repo": "o/n", "base_commit": "c", "patch": "p", "hints_text": ""}

    def load_dataset(path: str, *, split: str, revision: str) -> list[dict[str, str]]:
        calls.append((path, split, revision))
        return [row]

    # A stand-in module: no network, and the real datasets package is never imported.
    fake = types.ModuleType("datasets")
    fake.load_dataset = load_dataset  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "datasets", fake)
    assert sel.load_rows() == [
        {"instance_id": "i", "repo": "o/n", "base_commit": "c", "patch": "p"}
    ]
    revision = "c104f840cc67f8b6eec6f759ebc8b2693d585d4a"
    assert calls == [("princeton-nlp/SWE-bench_Verified", "test", revision)]


def test_select_main_writes_sorted_json(tmp_path: Path) -> None:
    rows = _rows(tmp_path)
    for r in rows:
        r["patch"] = PATCH_MANY
    first = _order()[0]
    remove = {"step_c": "`step_c(step_a(x))` calls a local variable"}
    audit = _audit(tmp_path / "audit.json", {first: {"audited": True, "remove": remove}})
    out = tmp_path / "out" / "tasks.json"
    argv = ["--n", "1", "--out", str(out), "--repos", str(tmp_path / "r"), "--audit", str(audit)]
    sel.main([*argv, "--golden", str(tmp_path / "g")], loader=lambda: rows)
    data = json.loads(out.read_text())
    assert set(data) == {
        "dataset",
        "revision",
        "extractor_version",
        "audit_file",
        "audit_sha256",
        "seed",
        "examined",
        "stopped_reason",
        "skipped",
        "tasks",
    }
    assert data["extractor_version"] == sel.EXTRACTOR_VERSION
    assert data["audit_file"] == str(audit)
    # Every patch reuses all five helpers, so the first id in seed order is the one kept.
    names = sorted(HELPERS)
    golden = [name for name in names if name != "step_c"]
    assert data["tasks"] == [
        {
            "instance_id": first,
            "repo": rows[0]["repo"],
            "base_commit": rows[0]["base_commit"],
            "reuse": names,
            "reuse_strict": names,
            "reuse_unfiltered": names,
            "new_functions": [],
            "golden": golden,
            "golden_strict": golden,
            "audited": True,
        }
    ]
    assert all(v == sorted(v) for t in data["tasks"] for v in t.values() if isinstance(v, list))
    # The rerun answers from the cache, the audit included, and must write the same bytes.
    before = out.read_bytes()
    sel.main([*argv, "--golden", str(tmp_path / "g")], loader=lambda: rows)
    assert out.read_bytes() == before


def test_select_main_early_stop_keeps_out_and_exits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = _rows(tmp_path)
    # GIT_ALLOW_PROTOCOL=file: git refuses https before it connects, so cloning owner/name
    # fails offline and the walk stops before it has the 2 tasks asked for.
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "file")
    for r in rows:
        r["repo"] = "owner/name"
    out = tmp_path / "tasks.json"
    out.write_text('{"tasks": "an earlier, complete selection"}\n')
    before = out.read_bytes()
    audit = _audit(tmp_path / "audit.json")
    argv = ["--n", "2", "--out", str(out), "--repos", str(tmp_path / "r"), "--audit", str(audit)]
    with pytest.raises(SystemExit) as stop:
        sel.main([*argv, "--golden", str(tmp_path / "g")], loader=lambda: rows)
    assert "clone failed: owner/name" in str(stop.value)
    assert out.read_bytes() == before
    assert list(tmp_path.glob("tasks.json*")) == [out]
    assert _logged(capsys)[-1] == {
        "event": "not saved",
        "kept": 0,
        "out": str(out),
        "stopped": "clone failed: owner/name",
    }


def test_T32_all_keeps_every_task_with_a_golden_set(tmp_path: Path) -> None:
    rows = _rows(tmp_path)
    out = _run(tmp_path, rows, None)
    # Every task with a reuse set, in seed order, and the walk ends only when it runs out.
    assert [t["instance_id"] for t in out["tasks"]] == [
        i for i in _order() if i in {"t2", "t4", "t5"}
    ]
    assert (out["examined"], out["stopped_reason"]) == (5, "exhausted 5 tasks")


def test_T32_all_writes_only_audited_candidates(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = _rows(tmp_path)
    kept = [i for i in _order() if i in {"t2", "t4", "t5"}]
    out = tmp_path / "round2" / "candidates.json"
    argv = ["--all", "--out", str(out), "--repos", str(tmp_path / "r"), "--golden"]
    argv += [str(tmp_path / "g")]
    # One kept task is missing from the audit: nothing is written.
    checked = {"audited": True, "remove": {}}
    audit = _audit(tmp_path / "audit.json", dict.fromkeys(kept[:2], checked))
    with pytest.raises(SystemExit) as stop:
        sel.main([*argv, "--audit", str(audit)], loader=lambda: rows)
    assert "1 kept tasks are not in" in str(stop.value)
    assert not out.parent.exists()
    assert _logged(capsys)[-1] == {
        "event": "not saved",
        "kept": 3,
        "out": str(out),
        "unaudited": kept[2:],
    }
    # Once the audit lists it, every kept task is written, in seed order.
    audit = _audit(tmp_path / "audit.json", dict.fromkeys(kept, checked))
    sel.main([*argv, "--audit", str(audit)], loader=lambda: rows)
    data = json.loads(out.read_text())
    assert [t["instance_id"] for t in data["tasks"]] == kept
    assert all(t["audited"] for t in data["tasks"])
    assert (data["examined"], data["stopped_reason"], data["seed"]) == (5, "exhausted 5 tasks", 0)
    # --all and --n contradict each other.
    with pytest.raises(SystemExit):
        sel.main([*argv, "--n", "2", "--audit", str(audit)], loader=lambda: rows)


def test_T32_all_early_stop_writes_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rows = _rows(tmp_path)
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "file")
    for r in rows:
        r["repo"] = "owner/name"
    out = tmp_path / "candidates.json"
    argv = ["--all", "--out", str(out), "--repos", str(tmp_path / "r")]
    argv += ["--golden", str(tmp_path / "g"), "--audit", str(_audit(tmp_path / "a.json"))]
    with pytest.raises(SystemExit) as stop:
        sel.main(argv, loader=lambda: rows)
    assert "stopped with 0 of all tasks (clone failed: owner/name)" in str(stop.value)
    assert not out.exists()
