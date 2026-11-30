import json
import random
import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import Any, NoReturn

import datasets
import numpy as np
import pyarrow.parquet as pq
import pytest
from datasets import config as datasets_config
from datasets import load_dataset

from data import make_dataset as md
from data.make_dataset import (
    BLOCK_HEADER,
    module_path,
    reuse_block,
    with_reuse_block,
    write_subset,
)
from eval.golden_reuse import Func
from eval.select_tasks import HARNESS_DATASET, HARNESS_REVISION
from index.retrieve import MODEL, REVISION

FUNCS = [
    Func("norm", "norm", "lib/pkg/text.py", 3, "norm(s) -> str", "\n  Strip s.\n\n  More."),
    Func("run", "Job.run", "src/pkg/job.py", 9, "run(self, n=1)", ""),
]
# The 13 fields of the pinned SWE-bench Verified rows; created_at is the ISO string that the
# JSON reader of pyarrow would turn into a timestamp.
RECORD = {
    "repo": "a/b",
    "instance_id": "a__b-1",
    "base_commit": "0" * 40,
    "patch": "diff --git a/x b/x\n",
    "test_patch": "diff --git a/t b/t\n",
    "problem_statement": "Fix it.\r\nÜber",
    "hints_text": "",
    "created_at": "2022-03-03T15:14:54Z",
    "version": "1.0",
    "FAIL_TO_PASS": '["t1"]',
    "PASS_TO_PASS": "[]",
    "environment_setup_commit": "1" * 40,
    "difficulty": "<15 min fix",
}


@pytest.fixture(autouse=True)
def _hub_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    # A main() call left without its fake loader fails at once instead of downloading. datasets
    # reads these once at import, so set the module values as well as the env.
    for name in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE"):
        monkeypatch.setenv(name, "1")
        monkeypatch.setattr(datasets_config, name, True)


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("lib/matplotlib/axes/_base.py", "matplotlib.axes._base"),
        ("src/_pytest/python.py", "_pytest.python"),
        ("django/db/__init__.py", "django.db"),
        ("utils.py", "utils"),
    ],
)
def test_module_path(path: str, expected: str) -> None:
    assert module_path(path) == expected


def test_reuse_block_lines_and_errors() -> None:
    assert reuse_block(FUNCS) == (
        f"{BLOCK_HEADER}\n- `pkg.text.norm(s) -> str`: Strip s.\n- `pkg.job.Job.run(self, n=1)`"
    )
    with pytest.raises(ValueError):
        reuse_block([])


def test_T06_only_problem_statement_changes() -> None:
    new = with_reuse_block(RECORD, FUNCS)
    assert new is not RECORD
    assert new["problem_statement"] == RECORD["problem_statement"] + "\n\n" + reuse_block(FUNCS)
    for key in RECORD.keys() - {"problem_statement"}:
        assert json.dumps(new[key]) == json.dumps(RECORD[key])
    assert list(new) == list(RECORD)
    assert RECORD["problem_statement"] == "Fix it.\r\nÜber"
    with pytest.raises(KeyError):
        with_reuse_block({"instance_id": "x"}, FUNCS)


def test_write_subset_round_trips_real_schema_offline(tmp_path: Path) -> None:
    records = [RECORD, {**RECORD, "instance_id": "a__b-2", "problem_statement": "Two ✓"}]
    out = tmp_path / "sub" / "dir"
    write_subset(records, out)
    assert (out / "test.parquet").is_file()
    loaded = list(load_dataset(str(out), split="test", cache_dir=str(tmp_path / "cache")))
    assert loaded == records
    json.dumps(loaded)  # what mini-swe-agent receives stays serialisable
    with pytest.raises(ValueError):
        write_subset([], tmp_path / "empty")


# Six library functions at the first commit; the second adds strip_lowercase_whitespace. The
# test file would rank first if the index kept it.
BASE_FILES = {
    "pkg/__init__.py": "",
    "pkg/text.py": (
        "def normalize_whitespace(text: str) -> str:\n"
        '    """Strip the ends and lowercase the text.\n'
        "\n"
        "    Inner runs of whitespace become one space.\n"
        '    """\n'
        '    return " ".join(text.split()).lower()\n'
        "\n"
        "\n"
        "def strip_comments(source: str) -> str:\n"
        '    """Strip comments and blank lines from source."""\n'
        "    return source\n"
        "\n"
        "\n"
        "def lowercase_keys(mapping: dict) -> dict:\n"
        '    """Return a copy of mapping with lowercase keys."""\n'
        "    return mapping\n"
        "\n"
        "\n"
        "class Tokenizer:\n"
        "    def split_words(self, text: str) -> list:\n"
        '        """Split text on whitespace."""\n'
        "        return text.split()\n"
    ),
    "pkg/num.py": (
        "def parse_int(text: str) -> int:\n"
        '    """Parse a whole number."""\n'
        "    return int(text)\n"
        "\n"
        "\n"
        "def clamp(value: float, low: float, high: float) -> float:\n"
        '    """Keep value between low and high."""\n'
        "    return max(low, min(value, high))\n"
    ),
    "tests/test_text.py": (
        'def test_strip_lowercase_whitespace():\n    """Strip and lowercase whitespace."""\n'
    ),
}
NEW_FILE = {
    "pkg/clean.py": (
        "def strip_lowercase_whitespace(text: str) -> str:\n"
        '    """Strip, lowercase and collapse whitespace."""\n'
        "    return text\n"
    )
}
QUERY = "Names keep stray spaces: strip and lowercase whitespace.\r\nÜber"
VARIANTS = ("baseline", "tfidf", "embeddings")


class WordCounts:
    # A fake encoder: a constant, so that no text gets a zero vector, then one count per word.
    words = ("strip", "lowercase", "whitespace", "split", "keys", "comments", "number", "value")

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.array([[1, *(t.lower().count(w) for w in self.words)] for t in texts], float)


def _no_model() -> NoReturn:
    raise AssertionError("a model was loaded")


def _no_harness_rows() -> NoReturn:
    raise AssertionError("the harness rows were loaded")


def _harness_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # The rows swebench 5.0.2 grades with (ADR 0003): the 13 pinned fields, the test lists as
    # lists, and the four columns it builds a test spec from.
    return [
        {
            **row,
            "FAIL_TO_PASS": json.loads(row["FAIL_TO_PASS"]),
            "PASS_TO_PASS": json.loads(row["PASS_TO_PASS"]),
            "image": f"swebench/sweb.eval.x86_64.{row['instance_id']}:latest",
            "eval_script": f"git apply -v - <<'EOF_1'\n{row['test_patch']}\nEOF_1\npytest\n",
            "log_parser": "parse_log_pytest",
            "eval_type": "pass_and_fail",
        }
        for row in rows
    ]


def _git(cwd: Path, *args: str) -> str:
    done = subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)
    return done.stdout.strip()


def _commit(repo: Path, files: dict[str, str]) -> str:
    for name, text in files.items():
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(text, encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "files")
    return _git(repo, "rev-parse", "HEAD")


def _tasks_and_rows(tmp_path: Path) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    # One fixture repo with two commits: task 1 is at the first, task 2 at the second.
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    commits = [_commit(repo, BASE_FILES), _commit(repo, NEW_FILE)]
    golden = ["normalize_whitespace", "strip_lowercase_whitespace"]
    tasks = [
        {"instance_id": f"o__r-{i}", "repo": str(repo), "base_commit": c, "golden": golden}
        for i, c in enumerate(commits, 1)
    ]
    keys = ("instance_id", "repo", "base_commit")
    rows = [{**RECORD, **{k: t[k] for k in keys}, "problem_statement": QUERY} for t in tasks]
    return tasks, rows


def _datasets(out: Path) -> dict[str, bytes]:
    return {v: (out / v / "test.parquet").read_bytes() for v in (*VARIANTS, "harness")}


def _last_log(capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
    return json.loads(capsys.readouterr().err.splitlines()[-1])


def test_T06_blocks_then_datasets_from_the_blocks(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    tasks, rows = _tasks_and_rows(tmp_path)
    harness = _harness_rows(rows)
    tasks_file = tmp_path / "tasks.json"
    tasks_file.write_text(json.dumps({"tasks": tasks}), encoding="utf-8")
    blocks, out = tmp_path / "blocks", tmp_path / "datasets"
    argv = ["--tasks", str(tasks_file), "--blocks", str(blocks), "--out", str(out)]
    caches = ["--repos", str(tmp_path / "repos"), "--emb-cache", str(tmp_path / "emb")]
    # The rows come in reverse task order; the outputs follow the task file.
    md.main(
        [*argv, *caches],
        loader=lambda: rows[::-1],
        make_encoder=WordCounts,
        harness_loader=lambda: harness[::-1],
    )
    assert _last_log(capsys) == {
        "event": "saved",
        "datasets_only": False,
        "blocks": str(blocks),
        "datasets": str(out),
        "tasks": 2,
    }

    written = {p.name: p.read_bytes() for p in blocks.iterdir()}
    assert sorted(written) == ["embeddings.json", "tfidf.json"]
    for data in written.values():
        assert data == (json.dumps(json.loads(data), indent=1, sort_keys=True) + "\n").encode()
    tfidf, emb = (json.loads(written[f"{name}.json"]) for name in ("tfidf", "embeddings"))
    assert {k: v for k, v in tfidf.items() if k != "tasks"} == {
        "retriever": "tfidf",
        "model": md.TFIDF_MODEL,
        "k": 5,
    }
    assert {k: v for k, v in emb.items() if k != "tasks"} == {
        "retriever": "embeddings",
        "model": MODEL,
        "revision": REVISION,
        "k": 5,
    }
    for block in (tfidf, emb):
        first, second = block["tasks"]
        assert (first["instance_id"], second["instance_id"]) == ("o__r-1", "o__r-2")
        for task in block["tasks"]:
            assert set(task) == {"instance_id", "functions", "golden_hits"}
            assert len(task["functions"]) == 5
            # Test code is never shown.
            assert not any(f["path"].startswith("tests/") for f in task["functions"])
        # Each task is indexed at its own base_commit: the second commit's function is shown,
        # first, only for the second task.
        assert "strip_lowercase_whitespace" not in [f["name"] for f in first["functions"]]
        assert second["functions"][0]["name"] == "strip_lowercase_whitespace"
        # doc is the first line of the docstring.
        assert first["functions"][0] == {
            "path": "pkg/text.py",
            "qualname": "normalize_whitespace",
            "name": "normalize_whitespace",
            "line": 1,
            "signature": "normalize_whitespace(text: str) -> str",
            "doc": "Strip the ends and lowercase the text.",
        }
        # Sorted, not in rank order: the shown names that are in the task's golden set.
        assert first["golden_hits"] == ["normalize_whitespace"]
        assert second["golden_hits"] == ["normalize_whitespace", "strip_lowercase_whitespace"]

    datasets = _datasets(out)
    # baseline: the pinned rows unchanged; a variant changes only problem_statement, by the
    # block of its retriever's shown functions.
    assert pq.read_table(out / "baseline" / "test.parquet").to_pylist() == rows
    for name, block in (("tfidf", tfidf), ("embeddings", emb)):
        got = pq.read_table(out / name / "test.parquet").to_pylist()
        for new, row, task in zip(got, rows, block["tasks"], strict=True):
            funcs = [Func(**f) for f in task["functions"]]
            assert new == {**row, "problem_statement": QUERY + "\n\n" + reuse_block(funcs)}
            assert list(new) == list(row)

    # The harness rows of the tasks, in task order, with every column.
    assert pq.read_table(out / "harness" / "test.parquet").to_pylist() == harness

    # A second run on the same inputs writes the same bytes.
    md.main(
        [*argv, *caches],
        loader=lambda: rows,
        make_encoder=WordCounts,
        harness_loader=lambda: harness,
    )
    assert {p.name: p.read_bytes() for p in blocks.iterdir()} == written
    assert _datasets(out) == datasets

    # --datasets-only rebuilds the same files from the saved blocks: no clone, no model.
    only = ["--tasks", str(tasks_file), "--blocks", str(blocks), "--out", str(tmp_path / "only")]
    none = ["--repos", str(tmp_path / "no-repos"), "--emb-cache", str(tmp_path / "no-emb")]
    md.main(
        [*only, *none, "--datasets-only"],
        loader=lambda: rows,
        make_encoder=_no_model,
        harness_loader=lambda: harness,
    )
    assert _datasets(tmp_path / "only") == datasets
    assert {p.name: p.read_bytes() for p in blocks.iterdir()} == written
    assert not (tmp_path / "no-repos").exists() and not (tmp_path / "no-emb").exists()
    # The blocks were only read, so the log line names no blocks path.
    assert _last_log(capsys) == {
        "event": "saved",
        "datasets_only": True,
        "datasets": str(tmp_path / "only"),
        "tasks": 2,
    }

    # Blocks saved for other tasks than the task file's are refused, before any write.
    tasks_file.write_text(json.dumps({"tasks": tasks[:1]}), encoding="utf-8")
    with pytest.raises(ValueError, match="does not list the tasks"):
        md.main(
            [*only, *none, "--datasets-only"],
            loader=lambda: rows,
            make_encoder=_no_model,
            harness_loader=lambda: harness,
        )
    assert _datasets(tmp_path / "only") == datasets


def test_every_task_needs_its_pinned_row(tmp_path: Path) -> None:
    task = {k: RECORD[k] for k in ("instance_id", "repo", "base_commit")}
    tasks_file = tmp_path / "tasks.json"
    tasks_file.write_text(json.dumps({"tasks": [{**task, "golden": ["f"]}]}), encoding="utf-8")
    argv = ["--tasks", str(tasks_file), "--blocks", str(tmp_path / "b"), "--out", str(tmp_path)]
    argv += ["--repos", str(tmp_path / "repos"), "--emb-cache", str(tmp_path / "emb")]
    # Both stop the build before any clone or model, and before the harness rows are loaded.
    other_id = [{**RECORD, "instance_id": "a__b-2"}]
    with pytest.raises(ValueError, match="a__b-1"):
        md.main(
            argv, loader=lambda: other_id, make_encoder=_no_model, harness_loader=_no_harness_rows
        )
    other_commit = [{**RECORD, "base_commit": "1" * 40}]
    with pytest.raises(ValueError, match="base_commit"):
        md.main(
            argv,
            loader=lambda: other_commit,
            make_encoder=_no_model,
            harness_loader=_no_harness_rows,
        )
    assert not (tmp_path / "repos").exists()


def test_T23_harness_rows_written(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tasks = [
        {"instance_id": f"o__r-{i}", "repo": "o/r", "base_commit": str(i) * 40, "golden": ["f"]}
        for i in (1, 2)
    ]
    keys = ("instance_id", "repo", "base_commit")
    rows = [{**RECORD, **{k: t[k] for k in keys}} for t in tasks]
    harness = _harness_rows(rows)
    tasks_file = tmp_path / "tasks.json"
    tasks_file.write_text(json.dumps({"tasks": tasks}), encoding="utf-8")
    blocks = tmp_path / "blocks"
    blocks.mkdir()
    for name in md.RETRIEVERS:
        shown = [
            {"instance_id": t["instance_id"], "functions": [asdict(FUNCS[0])], "golden_hits": []}
            for t in tasks
        ]
        (blocks / f"{name}.json").write_text(json.dumps({"tasks": shown}), encoding="utf-8")

    def argv(out: Path) -> list[str]:
        return ["--tasks", str(tasks_file), "--blocks", str(blocks), "--out", str(out)]

    # --datasets-only, the run host's mode, writes them too; they come in reverse task order.
    out = tmp_path / "datasets"
    md.main(
        [*argv(out), "--datasets-only"],
        loader=lambda: rows,
        make_encoder=_no_model,
        harness_loader=lambda: harness[::-1],
    )
    table = pq.read_table(out / "harness" / "test.parquet")
    assert table.column_names == list(harness[0]) and len(table.column_names) == 17
    assert table.to_pylist() == harness

    # A harness row of another base_commit stops the build before anything is written.
    fresh = tmp_path / "fresh"
    moved = [harness[0], {**harness[1], "base_commit": "f" * 40}]
    with pytest.raises(ValueError, match="o__r-2: task and harness row differ"):
        md.main(
            [*argv(fresh), "--datasets-only"],
            loader=lambda: rows,
            make_encoder=_no_model,
            harness_loader=lambda: moved,
        )
    assert not fresh.exists()

    # The loader reads the revision ADR 0003 pins, with every column of each row.
    seen = []

    def load_dataset(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        seen.append((args, kwargs))
        return harness

    monkeypatch.setattr(datasets, "load_dataset", load_dataset)
    assert md.load_harness_rows() == harness
    assert seen == [((HARNESS_DATASET,), {"split": "test", "revision": HARNESS_REVISION})]
    assert (HARNESS_DATASET, HARNESS_REVISION) == (
        "SWE-bench/SWE-bench_Verified",
        "78f471bf655a3137b2e8a75af1501690ec009ec3",
    )


ROOT = Path(__file__).resolve().parents[2]
# A human patch that edits pkg/edited.py and names `mentioned` on a removed line.
HUMAN = (
    "diff --git a/pkg/edited.py b/pkg/edited.py\n--- a/pkg/edited.py\n+++ b/pkg/edited.py\n"
    "@@ -1,2 +1,2 @@\n import x\n-y = mentioned()\n+y = 2\n"
)


def _fn(name: str, path: str = "pkg/a.py", line: int = 1) -> Func:
    return Func(name, name, path, line, f"{name}()", "")


def test_T29_plant_draws_from_the_bottom_decile() -> None:
    # The least similar six: golden, named by the human patch, in a file it edits, a name two
    # functions define, then two that fit the rule; the rest sit higher.
    low = [
        _fn("gold", line=1),
        _fn("mentioned", line=2),
        _fn("in_edited", "pkg/edited.py", 3),
        _fn("twice", line=4),
        _fn("far_one", line=5),
        _fn("far_two", line=6),
    ]
    high = [_fn("twice", "pkg/b.py", 99)] + [_fn(f"near{i}", line=10 + i) for i in range(53)]
    funcs = low + high
    scores = [i / 100 for i in range(len(funcs))]
    picked = md.plant(funcs, scores, {"gold"}, HUMAN, random.Random("0:x"))
    assert {f.name for f in picked} == {"far_one", "far_two"}
    assert picked == md.plant(funcs, scores, {"gold"}, HUMAN, random.Random("0:x"))
    # Fewer functions: the bottom decile holds only five, one of which fits.
    with pytest.raises(ValueError, match="1 functions to plant, fewer than 2"):
        md.plant(funcs[:50], scores[:50], {"gold"}, HUMAN, random.Random("0:x"))


def test_T30_oracle_lists_the_golden_set_then_the_embedding_list() -> None:
    funcs = [
        _fn("g1", "pkg/a.py", 1),
        _fn("g1", "pkg/edited.py", 2),
        _fn("g2", "pkg/a.py", 3),
        *(_fn(f"s{i}", "pkg/s.py", i) for i in range(1, 6)),
    ]
    # g1's definition in the edited file is the less similar one, and still wins.
    scores = [0.9, 0.1, 0.5, 0.8, 0.7, 0.6, 0.3, 0.2]
    shown = [funcs[3], funcs[2], funcs[4], funcs[5], funcs[6]]
    listed, unindexed = md.oracle(funcs, scores, {"g1", "g2", "gone"}, HUMAN, shown)
    # g2 is not listed twice; the fill stops at K; the list runs by similarity.
    assert [(f.name, f.path) for f in listed] == [
        ("s1", "pkg/s.py"),
        ("s2", "pkg/s.py"),
        ("s3", "pkg/s.py"),
        ("g2", "pkg/a.py"),
        ("g1", "pkg/edited.py"),
    ]
    assert unindexed == ["gone"]
    with pytest.raises(KeyError):
        md.oracle(funcs, scores, set(), HUMAN, [_fn("elsewhere")])


def test_T29_planted_dataset_holds_its_own_tasks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = [{**RECORD, "instance_id": f"a__b-{i}"} for i in (1, 2)]
    blocks = tmp_path / "blocks"
    blocks.mkdir()
    entry = {"functions": [asdict(FUNCS[0])], "golden_hits": []}
    for name in md.RETRIEVERS:
        listed = [{"instance_id": r["instance_id"], **entry} for r in rows]
        (blocks / f"{name}.json").write_text(json.dumps({"tasks": listed}), encoding="utf-8")
    planted = [{"instance_id": "a__b-1", **entry, "planted": ["norm"]}]
    (blocks / "planted.json").write_text(json.dumps({"tasks": planted}), encoding="utf-8")
    monkeypatch.setattr(md, "PLANTED_TASKS", 1)
    md.write_datasets(rows, blocks, tmp_path / "out")
    got = pq.read_table(tmp_path / "out" / "planted" / "test.parquet").to_pylist()
    assert got == [with_reuse_block(rows[0], [FUNCS[0]])]
    # No oracle block, no oracle dataset; a planted list of other tasks is refused.
    assert not (tmp_path / "out" / "oracle").exists()
    monkeypatch.setattr(md, "PLANTED_TASKS", 2)
    with pytest.raises(ValueError, match="planted.json does not list the tasks"):
        md.write_datasets(rows, blocks, tmp_path / "again")


def test_T29_committed_planted_list() -> None:
    # The picks of make derived-blocks, as committed: the first 10 tasks, the embedding list's
    # top 3 as they are, then 2 planted functions outside the golden set and the human patch's
    # calls (the files it edits and its full text were checked when they were drawn).
    tasks = json.loads((ROOT / "data/tasks.json").read_text(encoding="utf-8"))["tasks"]
    emb = json.loads((ROOT / "data/blocks/embeddings.json").read_text(encoding="utf-8"))["tasks"]
    block = json.loads((ROOT / "data/blocks/planted.json").read_text(encoding="utf-8"))
    assert {k: v for k, v in block.items() if k != "tasks"} == {
        "retriever": "planted",
        "from": "embeddings",
        "model": MODEL,
        "revision": REVISION,
        "k": 5,
        "keep": 3,
        "seed": 0,
    }
    assert [t["instance_id"] for t in block["tasks"]] == [t["instance_id"] for t in tasks[:10]]
    for task, shown, entry in zip(tasks, emb, block["tasks"], strict=False):
        top, drawn = entry["functions"][:3], entry["functions"][3:]
        assert top == shown["functions"][:3]
        assert [f["name"] for f in drawn] == entry["planted"] and len(drawn) == 2
        assert not set(entry["planted"]) & {*task["golden"], *task["reuse_unfiltered"]}
        assert entry["golden_hits"] == sorted(set(task["golden"]) & {f["name"] for f in top})


def test_T30_committed_oracle_list() -> None:
    tasks = json.loads((ROOT / "data/tasks.json").read_text(encoding="utf-8"))["tasks"]
    emb = json.loads((ROOT / "data/blocks/embeddings.json").read_text(encoding="utf-8"))["tasks"]
    block = json.loads((ROOT / "data/blocks/oracle.json").read_text(encoding="utf-8"))
    assert [t["instance_id"] for t in block["tasks"]] == [t["instance_id"] for t in tasks]
    for task, shown, entry in zip(tasks, emb, block["tasks"], strict=True):
        golden, names = set(task["golden"]), [f["name"] for f in entry["functions"]]
        assert len(names) == 5 and entry["golden_unindexed"] == []
        assert entry["golden_hits"] == sorted(golden & set(names))
        # Every golden name while it fits, and the rest from the embedding list.
        assert len(entry["golden_hits"]) == min(5, len(golden))
        fill = [f for f in entry["functions"] if f["name"] not in golden]
        assert all(f in shown["functions"] for f in fill)
