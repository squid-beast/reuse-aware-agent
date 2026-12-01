import csv
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from eval import analysis, scope
from eval.golden_reuse import PatchError, golden_reuse, scope_reuse
from eval.metrics import task_sha256

UTIL = """\
def normalize(text):
    return text.strip()


def shout(text):
    return text.upper()


def merge(left, right):
    return {**left, **right}
"""
FORMS = """\
from pkg.util import merge, normalize, shout


class Form:
    def save(self, commit=True):
        self.save_m2m = self._save_m2m
        return commit

    def _save_m2m(self):
        return None

    persist = _save_m2m

    def make(self):
        class Inner:
            def go(self):
                self.tidy = self.clean

        return Inner

    def clean(self, data):
        value = normalize(data)
        return value


def build(data):
    return merge(data, {})


def loud(data):
    return shout(data)
"""
SHAPES = """\
import functools

from pkg.util import merge, normalize, shout


def outer(data):
    def inner(x):
        return normalize(x)

    return inner(data)


@functools.lru_cache(maxsize=None)
def cached(data):
    return shout(data)


class Box:
    @property
    def size(self):
        return merge({}, {})

    @size.setter
    def size(self, value):
        self.value = normalize(value)

    def drop(self, data):
        data = shout(data)
        data = data.strip()
        return data
"""
GOLDEN = {"normalize", "shout", "merge"}
KEPT = {"pkg/forms.py": FORMS.replace("return value\n", "return value or None\n")}
MODULE = {"pkg/forms.py": FORMS + '\n\nDEFAULT = normalize(" x ")\n'}
EXTRA = {
    "pkg/extra.py": "from pkg.util import merge\n\n\ndef helper(x):\n    return merge(x, {})\n"
}
NESTED = ("        return normalize(x)\n", '        x = x or ""\n        return normalize(x)\n')


def _alias(call: str) -> dict[str, str]:
    return {"pkg/forms.py": FORMS.replace("return value\n", f"{call}\n        return value\n")}


def _shapes(old: str, new: str) -> dict[str, str]:
    assert SHAPES.count(old) == 1
    return {"pkg/shapes.py": SHAPES.replace(old, new)}


def _git(cwd: Path, *args: str) -> str:
    done = subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)
    return done.stdout


def _repo(tmp_path: Path) -> tuple[Path, str]:
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    files = {"__init__.py": "", "util.py": UTIL, "forms.py": FORMS, "shapes.py": SHAPES}
    for name, text in files.items():
        (repo / "pkg" / name).write_text(text, encoding="utf-8")
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "base")
    return repo, _git(repo, "rev-parse", "HEAD").strip()


def _diff(repo: Path, files: dict[str, str | None]) -> str:
    # The patch that writes `files` over the base commit (None deletes one), made in a copy.
    work = repo.with_name(f"work-{len(list(repo.parent.glob('work-*')))}")
    shutil.copytree(repo, work)
    for name, text in files.items():
        if text is None:
            (work / name).unlink()
        else:
            (work / name).write_text(text, encoding="utf-8")
    _git(work, "add", "-A")
    return _git(work, "diff", "--cached")


def _hits(
    repo: Path, base: str, files: dict[str, str | None], golden: set[str]
) -> tuple[set[str], set[str]]:
    # (scope hits, reuse hits) of the patch that writes `files`.
    patch = _diff(repo, files)
    hits = scope_reuse(repo, base, patch, golden).hits
    reuse = golden_reuse(repo, base, patch).reuse & golden
    # Scope recall reads every call reuse recall reads.
    assert reuse <= hits
    return hits, reuse


def test_T31_scope_reads_the_functions_a_patch_edits(tmp_path: Path) -> None:
    repo, base = _repo(tmp_path)
    cases = [
        # The edited Form.clean keeps its normalize call on a line the patch leaves alone; loud,
        # which the patch leaves alone, calls shout.
        (KEPT, {"normalize"}, set()),
        # A renamed function is a new one, so its unchanged body counts.
        ({"pkg/forms.py": FORMS.replace("def build(", "def build_all(")}, {"merge"}, set()),
        # A call on an added line outside any function counts, as for reuse recall.
        (MODULE, {"normalize"}, {"normalize"}),
        # An edit inside a nested function edits the function around it too.
        (_shapes(*NESTED), {"normalize"}, set()),
        # A decorator is part of its function.
        (_shapes("maxsize=None", "maxsize=128"), {"shout"}, set()),
        # The edited setter's calls count, not those of the getter of the same name.
        (_shapes("        self.value", '        value = value or ""\n        self.value'),
         {"normalize"}, set()),
        # A patch that only removes lines edits the function they were in.
        (_shapes("        data = data.strip()\n", ""), {"shout"}, set()),
        # A new file's functions are new; a deleted file calls nothing.
        (EXTRA, {"merge"}, {"merge"}),
        ({"pkg/shapes.py": None}, set(), set()),
    ]  # fmt: skip
    for files, hits, reuse in cases:
        assert _hits(repo, base, files, GOLDEN) == (hits, reuse), files
    # A name the patch defines anew is the new function's, never a golden one.
    new = KEPT["pkg/forms.py"].replace(
        "def loud(", "def normalize(text):\n    return text\n\n\ndef loud("
    )
    assert _hits(repo, base, {"pkg/forms.py": new}, GOLDEN) == (set(), set())


def test_T31_same_class_aliases(tmp_path: Path) -> None:
    repo, base = _repo(tmp_path)
    # Form binds save_m2m and persist to its own _save_m2m: a call of either attribute on self
    # calls it, and a call of it calls a golden name either attribute holds.
    through = _alias("self.save_m2m()")
    assert _hits(repo, base, through, {"_save_m2m"}) == ({"_save_m2m"}, set())
    # Reuse recall keeps only names defined as functions, and no function is named save_m2m.
    assert _hits(repo, base, through, {"save_m2m"}) == ({"save_m2m"}, set())
    direct = _alias("self._save_m2m()")
    assert _hits(repo, base, direct, {"save_m2m", "persist"}) == ({"save_m2m", "persist"}, set())
    assert _hits(repo, base, _alias("self.persist()"), {"_save_m2m"}) == ({"_save_m2m"}, set())
    # Neither a bare call nor a call on another object goes through Form's attribute, and the
    # class inside Form.make binds tidy for its own instances, not for Form's.
    for call in ("save_m2m()", "data.save_m2m()"):
        assert _hits(repo, base, _alias(call), {"_save_m2m"}) == (set(), set())
    assert _hits(repo, base, _alias("self.tidy()"), {"clean"}) == (set(), set())


def test_T31_unreadable_patch_raises(tmp_path: Path) -> None:
    repo, base = _repo(tmp_path)
    # A hunk whose line counts do not match its lines does not parse.
    broken = re.sub(r"@@ -(\d+),\d+ \+(\d+),\d+ @@", r"@@ -\1,9 +\2,9 @@", _diff(repo, KEPT))
    with pytest.raises(PatchError):
        scope_reuse(repo, base, broken, {"normalize"})


def _run(
    root: Path, repo: Path, base: str, run_id: str, patches: list[str], **kw: object
) -> tuple[Path, Path]:
    # A run folder under root/runs with one patch per task, and root/tasks.json, which it ran.
    goldens = (["normalize"], ["merge"], ["shout"], ["shout"])
    tasks = [
        {"instance_id": f"o__r-{n}", "repo": str(repo), "base_commit": base, "golden": golden}
        for n, golden in enumerate(goldens[: len(patches)], 1)
    ]
    tasks_file = root / "tasks.json"
    tasks_file.write_text(json.dumps({"tasks": tasks}), encoding="utf-8")
    run = root / "runs" / run_id
    run.mkdir(parents=True)
    manifest = {
        "run_id": run_id,
        "variant": "baseline",
        "status": "final",
        "instances": [t["instance_id"] for t in tasks],
        "task_sha256": {t["instance_id"]: task_sha256(t) for t in tasks},
    } | kw
    (run / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    preds = {
        t["instance_id"]: {"instance_id": t["instance_id"], "model_patch": p}
        for t, p in zip(tasks, patches, strict=True)
    }
    (run / "preds.json").write_text(json.dumps(preds), encoding="utf-8")
    return run, tasks_file


def test_T31_scope_rows(tmp_path: Path) -> None:
    repo, base = _repo(tmp_path)
    kept = _diff(repo, KEPT)
    broken = re.sub(r"@@ -(\d+),\d+ \+(\d+),\d+ @@", r"@@ -\1,9 +\2,9 @@", kept)
    # The patch leaves pkg/forms.py unparsable, so its calls go unread.
    unparsable = _diff(repo, {"pkg/forms.py": FORMS + "\ndef broken(:\n"})
    run, tasks = _run(tmp_path, repo, base, "baseline-v1", [kept, "", broken, unparsable])
    rows = scope.scope_rows(run, tasks, tmp_path / "repos")
    cells = {"run_id": "baseline-v1", "variant": "baseline", "golden_size": 1, "error": ""}
    assert rows[0] == cells | {
        "task_id": "o__r-1",
        "scope_hits": 1,
        "scope_recall": 1.0,
        "called": "normalize",
    }
    # No patch: it calls nothing.
    assert rows[1] == cells | {
        "task_id": "o__r-2",
        "scope_hits": 0,
        "scope_recall": 0.0,
        "called": "",
    }
    # A patch the recall code cannot read keeps its cells empty, as reuse recall does.
    assert rows[2]["error"].startswith("PatchError: ")
    assert str(repo) not in rows[2]["error"]
    assert (rows[2]["scope_hits"], rows[2]["scope_recall"], rows[2]["called"]) == (None,) * 3
    # A file the patch changes that does not parse is named, as in results/runs.csv.
    assert (rows[3]["scope_hits"], rows[3]["error"]) == (0, "skipped 1 files")

    out = tmp_path / "scope.csv"
    (tmp_path / "b").mkdir()
    other, other_tasks = _run(tmp_path / "b", repo, base, "baseline-v2", [kept])
    scope.write(rows, out)
    scope.write(scope.scope_rows(other, other_tasks, tmp_path / "repos"), out)
    scope.write(rows, out)
    # Writing a run again replaces its rows; the file stays sorted by run, in task order.
    with out.open(newline="", encoding="utf-8") as f:
        written = list(csv.DictReader(f))
    assert [(r["run_id"], r["task_id"]) for r in written] == [
        *(("baseline-v1", f"o__r-{n}") for n in range(1, 5)),
        ("baseline-v2", "o__r-1"),
    ]
    assert written[0] == {k: str(v) for k, v in rows[0].items()}
    out.write_text("run_id,task_id\n", encoding="utf-8")
    with pytest.raises(ValueError, match="the header is not"):
        scope.write(rows, out)


def test_T31_scope_rows_refusals(tmp_path: Path) -> None:
    repo, base = _repo(tmp_path)
    kept = _diff(repo, KEPT)
    for run_id, kw, message in (
        ("r1", {"status": "stopped"}, "only a final run"),
        ("r2", {"task_sha256": {}}, "not the ones it ran"),
    ):
        run, tasks = _run(tmp_path, repo, base, run_id, [kept], **kw)
        with pytest.raises(ValueError, match=message):
            scope.scope_rows(run, tasks, tmp_path / "repos")


def test_T31_e14_waits_for_every_row() -> None:
    def row(run_id: str, task: str, reuse: str, scope_recall: str) -> dict[str, str]:
        cells = {"outcome": "resolved", "reuse_recall": reuse, "scope_recall": scope_recall}
        return {"run_id": run_id, "task_id": task} | cells

    runs = {"baseline": {"t1": row("baseline-v1", "t1", "0.5", "1.0")}}
    others = {"r02-v1": {"t1": row("r02-v1", "t1", "", "")}}
    every = {("baseline-v1", "t1"): {}, ("r02-v1", "t1"): {}}

    def e14(scope_rows: dict, runs: dict = runs) -> str | None:
        inputs = analysis.Inputs([], {}, {}, runs, (), others, (), scope_rows)
        return analysis.checks(inputs).get("E14")

    assert e14(every) == "pass"
    # A task of R02's run has no row yet.
    assert e14({("baseline-v1", "t1"): {}}) is None
    # Reuse recall has a value the scope row lacks.
    blank = {"baseline": {"t1": row("baseline-v1", "t1", "0.5", "")}}
    assert e14(every, blank) is None
