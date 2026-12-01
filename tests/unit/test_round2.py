import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any, NoReturn

import numpy as np
import pytest

from data import make_dataset as md
from data import round2
from eval.golden_reuse import Func
from index.build_index import build_index, indexed
from index.retrieve import MODEL, REVISION

ROOT = Path(__file__).resolve().parents[2]

# Names defined twice: helper, save, inner and go; once: clean, _save_m2m, copy (a builtin type's
# method name, so a call of it counts only on the repo's own receivers) and format (a builtin's
# name, so a bare call of it never counts).
FILES = {
    "pkg/__init__.py": "",
    "pkg/a_broken.py": "def broken(:\n",
    "pkg/forms.py": (
        "def helper(x):\n"  # 1
        "    return x\n"
        "\n"
        "\n"
        "def run():\n"  # 5
        "    return helper(1)\n"
        "\n"
        "\n"
        "class Form:\n"  # 9
        "    def save(self):\n"
        "        self.clean()\n"  # 11
        "        return self._save_m2m()\n"
        "\n"
        "    def clean(self):\n"
        "        return None\n"
        "\n"
        "    def _save_m2m(self):\n"  # 17
        "        def inner():\n"
        "            return 1\n"
        "\n"
        "        return inner()\n"  # 21
        "\n"
        "    def copy(self):\n"
        "        return self\n"
        "\n"
        "\n"
        "def build(form):\n"  # 27
        "    return Form.save(\n"
        "        form,\n"
        "    )\n"
    ),
    "pkg/nest.py": (
        "class A:\n"
        "    class In:\n"
        "        def go(self):\n"
        "            return 1\n"
        "\n"
        "\n"
        "class B:\n"
        "    class In:\n"
        "        def go(self):\n"
        "            return 2\n"
        "\n"
        "\n"
        "def format(x):\n"
        "    return In.go(x) or format(x)\n"
    ),
    "pkg/other.py": (
        "from pkg.forms import Form\n"
        "\n"
        "\n"
        "def helper(y):\n"  # 4
        "    return y\n"
        "\n"
        "\n"
        "def inner():\n"  # 8
        "    return 2\n"
        "\n"
        "\n"
        "class Model:\n"  # 12
        "    def save(self):\n"
        "        return None\n"
        "\n"
        "\n"
        "def use(form, data):\n"  # 17
        "    form.save()\n"
        "    data.copy()\n"
        "    return form.clean()\n"
    ),
    "tests/test_forms.py": "from pkg.forms import helper, inner\n\nhelper(2)\ninner()\n",
}


def _tree(tmp_path: Path) -> Path:
    for name, text in FILES.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text, encoding="utf-8")
    return tmp_path


def _func(index: list[Func], path: str, qualname: str) -> Func:
    return next(f for f in index if (f.path, f.qualname) == (path, qualname))


def test_T32_usage_examples_follow_the_rule(tmp_path: Path) -> None:
    tree = _tree(tmp_path)
    index = build_index(tree)
    wanted = {
        # Shared names: only a call the rule can tie to this definition, in its own file.
        ("pkg/forms.py", "helper"): ("pkg/forms.py", 6, "helper(1)"),
        ("pkg/other.py", "helper"): None,
        ("pkg/forms.py", "Form.save"): ("pkg/forms.py", 28, "Form.save(\n        form,\n    )"),
        ("pkg/other.py", "Model.save"): None,
        ("pkg/forms.py", "Form._save_m2m.<locals>.inner"): ("pkg/forms.py", 21, "inner()"),
        ("pkg/other.py", "inner"): None,
        # In.go() names no module-level class, so it ties to neither nested In.
        ("pkg/nest.py", "A.In.go"): None,
        # A name defined once: its first call anywhere that reuse recall's filters keep, and no
        # other, not even a bare call in its own file.
        ("pkg/nest.py", "format"): None,
        ("pkg/forms.py", "Form.clean"): ("pkg/forms.py", 11, "self.clean()"),
        ("pkg/forms.py", "Form._save_m2m"): ("pkg/forms.py", 12, "self._save_m2m()"),
        ("pkg/forms.py", "Form.copy"): None,
    }
    listed = [_func(index, path, qualname) for path, qualname in wanted]
    found = round2.usage_examples(tree, listed, index)
    got = [(e["path"], e["line"], e["call"]) if e else None for e in found]
    assert got == list(wanted.values())


def test_T32_unique_name_example_can_come_from_another_file(tmp_path: Path) -> None:
    tree = _tree(tmp_path)
    (tree / "pkg/forms.py").write_text(FILES["pkg/forms.py"].replace("self.clean()", "pass"))
    index = build_index(tree)
    [example] = round2.usage_examples(tree, [_func(index, "pkg/forms.py", "Form.clean")], index)
    assert example == {"path": "pkg/other.py", "line": 20, "call": "form.clean()"}


class WordCounts:
    # A fake encoder: a constant, so no text gets a zero vector, then one count per word.
    words = ("save", "clean", "helper", "form", "model", "copy")

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.array([[1, *(t.lower().count(w) for w in self.words)] for t in texts], float)


def _git(cwd: Path, *args: str) -> str:
    done = subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)
    return done.stdout.strip()


def _tasks_and_rows(tmp_path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    repo = _tree(tmp_path / "repo")
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "files")
    base = _git(repo, "rev-parse", "HEAD")
    tasks = [
        {"instance_id": f"o__r-{i}", "repo": str(repo), "base_commit": base, "golden": golden}
        for i, golden in ((1, ["clean"]), (2, ["helper", "save"]))
    ]
    queries = ("Saving a form should clean it first.", "The helper of a model copy.")
    rows = [
        {**{k: t[k] for k in ("instance_id", "repo", "base_commit")}, "problem_statement": q}
        for t, q in zip(tasks, queries, strict=True)
    ]
    return tasks, rows


def _no_rows() -> NoReturn:
    raise AssertionError("rows were loaded")


def test_T32_round2_blocks_build_the_v1_list_and_its_examples(tmp_path: Path) -> None:
    tasks, rows = _tasks_and_rows(tmp_path)
    tasks_file = tmp_path / "candidates.json"
    tasks_file.write_text(json.dumps({"tasks": tasks}), encoding="utf-8")
    blocks = tmp_path / "round2" / "blocks"
    argv = ["--tasks", str(tasks_file), "--blocks", str(blocks)]
    argv += ["--repos", str(tmp_path / "repos"), "--emb-cache", str(tmp_path / "emb")]
    round2.main(
        argv, loader=lambda: rows[::-1], make_encoder=WordCounts, harness_loader=lambda: rows
    )
    assert sorted(p.name for p in blocks.iterdir()) == ["embeddings.json", "examples.json"]
    emb = json.loads((blocks / "embeddings.json").read_text(encoding="utf-8"))
    examples = json.loads((blocks / "examples.json").read_text(encoding="utf-8"))
    # The embedding list is make blocks's, built the same way.
    v1 = md.build_blocks(tasks, rows, tmp_path / "repos", WordCounts(), tmp_path / "emb2")
    assert emb == v1["embeddings"]
    assert {k: v for k, v in examples.items() if k != "tasks"} == {
        "from": "embeddings",
        "model": MODEL,
        "revision": REVISION,
        "k": 5,
        "rule": round2.EXAMPLE_RULE,
    }
    assert [t["instance_id"] for t in examples["tasks"]] == [t["instance_id"] for t in tasks]
    for shown, entry in zip(emb["tasks"], examples["tasks"], strict=True):
        pairs = [(f["qualname"], f["path"]) for f in shown["functions"]]
        assert [(f["qualname"], f["path"]) for f in entry["functions"]] == pairs
        for f in entry["functions"]:
            if f["example"] is not None:
                assert f["qualname"].rpartition(".")[2] in f["example"]["call"]


def test_T32_round2_blocks_need_every_harness_row(tmp_path: Path) -> None:
    tasks, rows = _tasks_and_rows(tmp_path)
    tasks_file = tmp_path / "candidates.json"
    tasks_file.write_text(json.dumps({"tasks": tasks}), encoding="utf-8")
    blocks = tmp_path / "blocks"
    argv = ["--tasks", str(tasks_file), "--blocks", str(blocks)]
    with pytest.raises(ValueError, match="no harness row: o__r-2"):
        round2.main(
            argv, loader=lambda: rows, make_encoder=_no_rows, harness_loader=lambda: rows[:1]
        )
    assert not blocks.exists()


def _load(path: str) -> Any:
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def test_T32_committed_candidates() -> None:
    pool, v1 = _load("data/round2/candidates.json"), _load("data/tasks.json")
    pinned = ("dataset", "revision", "extractor_version", "seed")
    assert [pool[k] for k in pinned] == [v1[k] for k in pinned]
    assert (pool["examined"], pool["stopped_reason"]) == (500, "exhausted 500 tasks")
    tasks = pool["tasks"]
    assert all(t["audited"] and t["golden"] for t in tasks)
    assert len({t["instance_id"] for t in tasks}) == len(tasks)
    # The seed order of v1's draw: its 30 tasks come first, as v1 kept them.
    assert tasks[:30] == v1["tasks"]
    # Round 2's audit keeps v1's entries as they are and lists every candidate.
    audit_bytes = (ROOT / "data/round2/golden_audit.json").read_bytes()
    audit, v1_audit = json.loads(audit_bytes), _load("data/golden_audit.json")
    assert pool["audit_file"] == "data/round2/golden_audit.json"
    assert pool["audit_sha256"] == hashlib.sha256(audit_bytes).hexdigest()
    assert {k: audit[k] for k in ("rule", "version")} == {
        k: v1_audit[k] for k in ("rule", "version")
    }
    assert v1_audit["tasks"].items() <= audit["tasks"].items()
    assert all(audit["tasks"][t["instance_id"]]["audited"] for t in tasks)


def test_T32_committed_round2_blocks() -> None:
    pool = _load("data/round2/candidates.json")["tasks"]
    emb, examples = (
        _load("data/round2/blocks/embeddings.json"),
        _load("data/round2/blocks/examples.json"),
    )
    v1 = _load("data/blocks/embeddings.json")
    assert {k: v for k, v in emb.items() if k != "tasks"} == {
        k: v for k, v in v1.items() if k != "tasks"
    }
    assert examples["rule"] == round2.EXAMPLE_RULE
    ids = [t["instance_id"] for t in pool]
    assert [t["instance_id"] for t in emb["tasks"]] == ids
    assert [t["instance_id"] for t in examples["tasks"]] == ids
    # v1's tasks keep their v1 lists.
    assert emb["tasks"][:30] == v1["tasks"]
    for task, shown, entry in zip(pool, emb["tasks"], examples["tasks"], strict=True):
        funcs = shown["functions"]
        assert len(funcs) == 5
        assert shown["golden_hits"] == sorted(set(task["golden"]) & {f["name"] for f in funcs})
        pairs = [(f["qualname"], f["path"]) for f in funcs]
        assert [(f["qualname"], f["path"]) for f in entry["functions"]] == pairs
        for f in entry["functions"]:
            if (example := f["example"]) is not None:
                assert indexed(example["path"])
                assert f["qualname"].rpartition(".")[2] in example["call"]
