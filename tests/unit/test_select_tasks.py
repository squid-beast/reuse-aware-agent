import json
import os
import random
import subprocess
from pathlib import Path

import pytest

from eval import select_tasks as sel


@pytest.fixture(autouse=True)
def _hermetic_git(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    for who in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{who}_NAME", "Fixture")
        monkeypatch.setenv(f"GIT_{who}_EMAIL", "fixture@example.com")
        monkeypatch.setenv(f"GIT_{who}_DATE", "@1767225600 +0000")


def _git(cwd: Path, *args: str) -> str:
    done = subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)
    return done.stdout.strip()


HELPER = "def helper(x):\n    return x\n"
APP = "from helper import helper\n\n\ndef run(x):\n    return x\n"
_HEAD = "--- a/app.py\n+++ b/app.py\n@@ -4,2 +4,2 @@\n def run(x):\n-    return x\n"
PATCH_CALL = _HEAD + "+    return helper(x)\n"
PATCH_NO_CALL = _HEAD + "+    return len(x)\n"


def _rows(tmp_path: Path) -> list[dict[str, str]]:
    # Five tasks on one fixture repo; t1 and t3 add only a builtin call, so their reuse set is
    # empty.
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


def _run(tmp_path: Path, rows: list[dict[str, str]], n: int, **kw: int) -> dict:
    return sel.select_tasks(rows, n, 0, tmp_path / "repos", tmp_path / "golden", **kw)


def test_select_follows_seed_order_and_stops_at_n(tmp_path: Path) -> None:
    rows = _rows(tmp_path)
    order = sorted(r["instance_id"] for r in rows)
    random.Random(0).shuffle(order)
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


def test_select_clone_failure_stops(tmp_path: Path) -> None:
    rows = _rows(tmp_path)
    # A file:// URL goes to git as is, and git fails to clone a repo that does not exist.
    rows[0]["repo"] = f"file://{tmp_path / 'missing'}"
    order = sorted(r["instance_id"] for r in rows)
    random.Random(0).shuffle(order)
    out = _run(tmp_path, rows, 30)
    assert out["stopped_reason"] == f"clone failed: file://{tmp_path / 'missing'}"
    assert out["examined"] == order.index("t1")


def test_select_rerun_uses_cache(tmp_path: Path) -> None:
    rows = _rows(tmp_path)
    first = _run(tmp_path, rows, 2)
    for r in rows:  # a broken repo would fail a fresh computation
        r["repo"] = str(tmp_path / "gone")
    assert _run(tmp_path, rows, 2) == first


def test_select_main_writes_sorted_json(tmp_path: Path) -> None:
    rows = _rows(tmp_path)
    out = tmp_path / "out" / "tasks.json"
    argv = ["--n", "1", "--out", str(out), "--repos", str(tmp_path / "r"), "--golden"]
    sel.main([*argv, str(tmp_path / "g")], loader=lambda: rows)
    data = json.loads(out.read_text())
    assert set(data) == {
        "dataset",
        "revision",
        "seed",
        "examined",
        "stopped_reason",
        "skipped",
        "tasks",
    }
