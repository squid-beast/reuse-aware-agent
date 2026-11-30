import csv
import json
import re
import subprocess
from pathlib import Path

import pytest

from eval import analysis, lists
from eval.metrics import task_sha256

TEXT = """\
def normalize_whitespace(text):
    return " ".join(text.split())


def merge(left, right):
    return {**left, **right}


def shout(text):
    return text.upper()
"""
APP = """\
from pkg.text import normalize_whitespace, shout


def greet(name):
    return "hi " + name
"""
# The agent's patch calls a golden function and a planted one; merge stays uncalled.
CALLING = APP.replace('"hi " + name', '"hi " + shout(normalize_whitespace(name))')


def _git(cwd: Path, *args: str) -> str:
    done = subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)
    return done.stdout


def _func(name: str) -> dict[str, object]:
    sig = f"{name}(x)"
    return {"path": "pkg/text.py", "qualname": name, "name": name, "line": 1, "signature": sig}


def _root(tmp_path: Path, patch: str = CALLING) -> tuple[Path, list[dict]]:
    # A repo at its base commit, two tasks on it, the agent's patch for the first, none for the
    # second; data/blocks/ with the planted list for both and an embeddings list for the first.
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    for name, text in (("__init__.py", ""), ("text.py", TEXT), ("app.py", APP)):
        (repo / "pkg" / name).write_text(text, encoding="utf-8")
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "base")
    base = _git(repo, "rev-parse", "HEAD").strip()
    (repo / "pkg" / "app.py").write_text(patch, encoding="utf-8")
    diff = _git(repo, "diff")
    _git(repo, "checkout", "-q", "--", ".")
    tasks = [
        {"instance_id": iid, "repo": str(repo), "base_commit": base, "golden": [golden]}
        for iid, golden in (("o__r-1", "normalize_whitespace"), ("o__r-2", "merge"))
    ]
    (tmp_path / "tasks.json").write_text(json.dumps({"tasks": tasks}), encoding="utf-8")
    blocks = tmp_path / "blocks"
    blocks.mkdir()
    funcs = [_func(n) for n in ("normalize_whitespace", "merge", "shout")]
    planted = [{"instance_id": t["instance_id"], "functions": funcs, "planted": ["shout"]}
               for t in tasks]  # fmt: skip
    shown = [{"instance_id": "o__r-1", "functions": funcs[:2]}]
    for name, block in (("planted", planted), ("embeddings", shown)):
        (blocks / f"{name}.json").write_text(json.dumps({"tasks": block}), encoding="utf-8")
    return diff, tasks


def _run(tmp_path: Path, run_id: str, variant: str, diff: str, tasks: list[dict], **kw) -> Path:
    run = tmp_path / "runs" / run_id
    run.mkdir(parents=True)
    manifest = {
        "run_id": run_id,
        "variant": variant,
        "status": "final",
        "instances": [t["instance_id"] for t in tasks],
        "task_sha256": {t["instance_id"]: task_sha256(t) for t in tasks},
    } | kw
    (run / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    preds = {
        t["instance_id"]: {"instance_id": t["instance_id"], "model_patch": p}
        for t, p in zip(tasks, [diff, ""], strict=True)
    }
    (run / "preds.json").write_text(json.dumps(preds), encoding="utf-8")
    return run


def _uptake(tmp_path: Path, run: Path, name: str | None = None) -> list[dict[str, str]]:
    blocks, repos = tmp_path / "blocks", tmp_path / "repos"
    return lists.uptake(run, name, tmp_path / "tasks.json", blocks, repos)


def test_T28_list_uptake_rows(tmp_path: Path) -> None:
    diff, tasks = _root(tmp_path)
    planted = _run(tmp_path, "planted-v1", "planted", diff, tasks)
    rows = _uptake(tmp_path, planted)
    assert rows == [
        {
            "run_id": "planted-v1",
            "list": "planted",
            "task_id": "o__r-1",
            "listed": "normalize_whitespace;merge;shout",
            "golden": "normalize_whitespace",
            "called": "normalize_whitespace;shout",
            "planted": "shout",
            "planted_called": "shout",
            "error": "",
        },
        # No patch: it calls nothing.
        {
            "run_id": "planted-v1",
            "list": "planted",
            "task_id": "o__r-2",
            "listed": "normalize_whitespace;merge;shout",
            "golden": "merge",
            "called": "",
            "planted": "shout",
            "planted_called": "",
            "error": "",
        },
    ]
    # The baseline, which saw no list, against the embeddings list: only the tasks it covers.
    base = _run(tmp_path, "baseline-v1", "baseline", diff, tasks)
    control = _uptake(tmp_path, base, "embeddings")
    assert [(r["task_id"], r["called"], r["planted"]) for r in control] == [
        ("o__r-1", "normalize_whitespace", "")
    ]

    out = tmp_path / "lists.csv"
    lists.write(control, out)
    lists.write(rows, out)
    # Writing a group again replaces it; the file stays sorted by run and list.
    lists.write(rows, out)
    with out.open(newline="", encoding="utf-8") as f:
        written = list(csv.DictReader(f))
    assert [(r["run_id"], r["task_id"]) for r in written] == [
        ("baseline-v1", "o__r-1"),
        ("planted-v1", "o__r-1"),
        ("planted-v1", "o__r-2"),
    ]
    assert written[1:] == rows
    out.write_text("run_id,task_id\n", encoding="utf-8")
    with pytest.raises(ValueError, match="the header is not"):
        lists.write(rows, out)


def test_T28_list_uptake_refusals(tmp_path: Path) -> None:
    diff, tasks = _root(tmp_path)
    cases = [
        (_run(tmp_path, "r1", "planted", diff, tasks, status="stopped"), None, "only a final run"),
        (_run(tmp_path, "r2", "baseline", diff, tasks), None, "ran without a list"),
        (_run(tmp_path, "r3", "planted", diff, tasks), "embeddings", "saw the planted list"),
        # The embeddings list has no o__r-2, which the run ran.
        (_run(tmp_path, "r4", "embeddings", diff, tasks), None, r"no list for \['o__r-2'\]"),
        (_run(tmp_path, "r5", "planted", diff, tasks, task_sha256={}), None, "not the ones it"),
    ]
    for run, name, message in cases:
        with pytest.raises(ValueError, match=message):
            _uptake(tmp_path, run, name)


def test_T28_list_uptake_patch_error(tmp_path: Path) -> None:
    diff, tasks = _root(tmp_path)
    # A hunk whose line counts do not match its lines does not parse.
    broken = re.sub(r"@@ -(\d+),\d+ \+(\d+),\d+ @@", r"@@ -\1,9 +\2,9 @@", diff, count=1)
    assert broken != diff
    row = _uptake(tmp_path, _run(tmp_path, "planted-v1", "planted", broken, tasks))[0]
    assert row["error"].startswith("PatchError: ")
    assert (row["called"], row["planted_called"]) == ("", "")


def test_T28_uptake_rendered() -> None:
    def row(run_id: str, task: str, golden: str, called: str) -> dict:
        cells = {
            "golden": golden,
            "called": called,
            "planted": "",
            "planted_called": "",
            "error": "",
        }
        return {
            "run_id": run_id,
            "list": "embeddings",
            "task_id": task,
            "listed": "a;B.b;C.b;d;e",
        } | cells

    rows = (
        # Two listed methods share the name b: one call by name.
        row("embeddings-v1", "t1", "a;B.b", "B.b;C.b"),
        row("embeddings-v1", "t2", "d", "e"),
        row("baseline-v1", "t1", "a;B.b", "a"),
        row("baseline-v1", "t2", "d", ""),
    )
    inputs = analysis.Inputs([], {}, {}, {}, rows)
    text = analysis._uptake(inputs)
    assert "| `embeddings-v1` | embeddings | 2 | 10 | 3 | 2 | 1 | n/a |" in text
    assert "| `baseline-v1` | embeddings | 2 | 10 | 3 | 1 | 1 | n/a |" in text
    assert (
        "The embeddings list held 3 golden functions on the tasks both runs cover: "
        "`embeddings-v1` called 1; `baseline-v1`, never shown the list, missed 2 of them, and "
        "`embeddings-v1` called 1 of those." in text
    )
