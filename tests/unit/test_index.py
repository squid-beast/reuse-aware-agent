import json
import subprocess
from pathlib import Path

import pytest

from eval.golden_reuse import Func, list_functions
from index.build_index import build_index, indexed
from index.retrieve import TfidfRetriever, doc_text

PACKAGE_FILE = (
    "def first(a, b):\n"
    '    """Add a and b."""\n'
    "    return a + b\n"
    "\n"
    "\n"
    "def second(x: int) -> int:\n"
    "    return x\n"
    "\n"
    "\n"
    "class Box:\n"
    "    def __init__(self, value):\n"
    "        self.value = value\n"
    "\n"
    "    def size(self):\n"
    "        return len(self.value)\n"
)

# Each distractor shares one or two words with the T05 query; "whitespace" reaches
# normalize_whitespace only through its name, split into words.
TEXT_FILE = (
    "def normalize_whitespace(text: str) -> str:\n"
    '    """Strip the ends, collapse inner runs of spaces to one and lowercase the text."""\n'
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
)


def _write(root: Path, files: dict[str, str | bytes]) -> None:
    for name, content in files.items():
        file = root / name
        file.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            file.write_bytes(content)
        else:
            file.write_text(content, encoding="utf-8")


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


def test_T04_index_entries(tmp_path: Path) -> None:
    # 2 functions and 1 method in a package file; the __init__ method and the test file are
    # left out.
    _write(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/mod.py": PACKAGE_FILE,
            "tests/test_x.py": "def test_x():\n    pass\n",
        },
    )
    entries = build_index(tmp_path)
    assert [(f.path, f.line, f.qualname) for f in entries] == [
        ("pkg/mod.py", 1, "first"),
        ("pkg/mod.py", 6, "second"),
        ("pkg/mod.py", 14, "Box.size"),
    ]
    for f in entries:
        assert f.path and f.line > 0 and f.signature and f.qualname


def test_indexed_leaves_out_tests_docs_and_vendored_code() -> None:
    left_out = [
        "tests/test_x.py",
        "pkg/tests/helpers.py",
        "astropy/extern/ply/lex.py",
        "sklearn/externals/_arff.py",
        "src/pip/_vendor/six.py",
        "vendor/lib.py",
        "test/util.py",
        "testing/python/approx.py",
        "doc/conf.py",
        "docs/conf.py",
        "examples/plot.py",
        "example/app.py",
        "benchmarks/bench_io.py",
        "asv_bench/benchmarks/indexing.py",
        "conftest.py",
        "pkg/conftest.py",
        "pkg/test_mod.py",
        "pkg/mod_test.py",
    ]
    kept = [
        "pkg/mod.py",
        "_private.py",
        # test/, testing/ and docs/ count only as the first component.
        "django/test/utils.py",
        "lib/matplotlib/testing/compare.py",
        "pkg/docs/build.py",
        "pkg/latest.py",
        "pkg/testing_utils.py",
        "pkg/contest.py",
    ]
    assert [p for p in left_out if indexed(p)] == []
    assert [p for p in kept if not indexed(p)] == []


def test_git_tree_indexes_tracked_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write(tmp_path, {"pkg/a.py": "def a():\n    pass\n", "pkg/deep/b.py": "def b():\n    pass\n"})
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "base")
    _write(tmp_path, {"untracked.py": "def untracked():\n    pass\n"})
    # Under GIT_GLOB_PATHSPECS=1 a pathspec *.py stops at a slash and misses pkg/deep/b.py.
    monkeypatch.setenv("GIT_GLOB_PATHSPECS", "1")
    assert [f.qualname for f in build_index(tmp_path)] == ["a", "b"]


def test_unreadable_files_are_skipped_with_a_log_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "outside.py").write_text("def leaked():\n    pass\n", encoding="utf-8")
    tree = tmp_path / "tree"
    # latin1.py has a PEP 263 coding line, so only a parse from bytes reads its docstring.
    _write(
        tree,
        {
            "ok.py": "def ok():\n    pass\n",
            "broken.py": "def broken(:\n",
            "latin1.py": b'# -*- coding: latin-1 -*-\ndef cafe():\n    """Caf\xe9."""\n',
        },
    )
    # A link inside the tree would index ok() twice; one leading out would read outside.
    (tree / "alias.py").symlink_to(tree / "ok.py")
    (tree / "link.py").symlink_to(tmp_path / "outside.py")
    assert [(f.path, f.doc) for f in build_index(tree)] == [("latin1.py", "Café."), ("ok.py", "")]
    logs = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    assert [(log["path"], log["error"].split(":")[0]) for log in logs] == [
        ("alias.py", "not a regular file in the tree"),
        ("broken.py", "SyntaxError"),
        ("link.py", "not a regular file in the tree"),
    ]
    # A tree with nothing to index is an error, not an empty index.
    with pytest.raises(ValueError, match="no function"):
        build_index(tmp_path / "missing")


def test_doc_text_splits_identifiers() -> None:
    f = Func(
        "getHTTPResponse_code",
        "Client.getHTTPResponse_code",
        "client.py",
        3,
        "getHTTPResponse_code(self, url)",
        "Fetch url.",
    )
    assert doc_text(f) == (
        "get http response code\n"
        "client.get http response code\n"
        "getHTTPResponse_code(self, url)\n"
        "Fetch url."
    )


def test_T05_tfidf_ranks_helper_first() -> None:
    funcs = list_functions(TEXT_FILE, "text.py")
    ranked = TfidfRetriever(funcs).top_k("strip and lowercase whitespace")
    assert ranked[0].name == "normalize_whitespace"


def test_top_k_bounds_and_ties() -> None:
    # Three functions with the same text, out of order: ties go by (path, line).
    same = [
        Func("parse", "parse", "b.py", 1, "parse(text)", "Parse text."),
        Func("parse", "parse", "a.py", 9, "parse(text)", "Parse text."),
        Func("parse", "parse", "a.py", 2, "parse(text)", "Parse text."),
    ]
    retriever = TfidfRetriever(same)
    ranked = retriever.top_k("parse", k=5)
    assert [(f.path, f.line) for f in ranked] == [("a.py", 2), ("a.py", 9), ("b.py", 1)]
    assert retriever.top_k("parse", k=1) == ranked[:1]
    for k in (0, -1):
        with pytest.raises(ValueError, match="k must be at least 1"):
            retriever.top_k("parse", k=k)
    # Every score would be 0, so the order would say nothing.
    with pytest.raises(ValueError, match="no term"):
        retriever.top_k("zzz qqq")
    with pytest.raises(ValueError, match="no function"):
        TfidfRetriever([])
