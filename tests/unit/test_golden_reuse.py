import ast
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, NoReturn

import pytest

from eval import golden_reuse as golden

FIXTURES = Path(__file__).parent / "fixtures" / "golden"


@pytest.fixture(autouse=True)
def _hermetic_git(monkeypatch: pytest.MonkeyPatch) -> None:
    # The user's git config (signing, hooks, line endings) must not reach the test repos; fixed
    # names and dates give the same commit ids on every run.
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    for who in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{who}_NAME", "Fixture")
        monkeypatch.setenv(f"GIT_{who}_EMAIL", "fixture@example.com")
        monkeypatch.setenv(f"GIT_{who}_DATE", "@1767225600 +0000")


def _git(cwd: Path, *args: str) -> str:
    done = subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)
    return done.stdout.strip()


def _repo(tmp_path: Path, extra: dict[str, str] | None = None) -> tuple[Path, str]:
    # The fixture repo (utils.py, app.py) plus `extra` files, in one commit: (repo, commit id).
    repo = tmp_path / "repo"
    shutil.copytree(FIXTURES / "repo", repo)
    for name, text in (extra or {}).items():
        (repo / name).write_text(text, encoding="utf-8")
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "base")
    return repo, _git(repo, "rev-parse", "HEAD")


def _patch(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


def test_T01_golden_set_exact(tmp_path: Path) -> None:
    repo, base = _repo(tmp_path)
    # app.py imports normalize from utils.py; the patch adds `return normalize(x)`.
    result = golden.golden_reuse(repo, base, _patch("t01_normalize.patch"))
    assert result == golden.GoldenResult(
        reuse={"normalize"},
        reuse_strict={"normalize"},
        reuse_unfiltered={"normalize"},
        new_functions=set(),
        skipped=[],
    )


def test_T02_builtins_and_stdlib_excluded(tmp_path: Path) -> None:
    repo, base = _repo(tmp_path)
    # The patch calls len() and os.path.join(). The repo has a `len` method and a `join`
    # function, so only the builtin and standard-library rules keep them out.
    result = golden.golden_reuse(repo, base, _patch("t02_builtins_stdlib.patch"))
    assert result.reuse == set()
    assert result.reuse_strict == set()


def test_T02_builtin_type_methods_excluded(tmp_path: Path) -> None:
    repo, base = _repo(tmp_path)
    # The repo has a Store class with get, append and lower methods, and join and get functions
    # in utils.py. The patch adds ", ".join(x), items.append(y), kwargs.get("k"), s.lower(),
    # self.get() and utils.get() to a Store method. By name all six call a repo function; only
    # the receiver self and the repo module utils make a builtin-type method name count. The
    # line it removes calls kwargs.get() twice: dropped on that side too, so those calls do not
    # cancel self.get() and utils.get() in reuse_strict.
    result = golden.golden_reuse(repo, base, _patch("t02_type_methods.patch"))
    assert result == golden.GoldenResult(
        reuse={"get"},
        reuse_strict={"get"},
        reuse_unfiltered={"append", "get", "join", "lower"},
        new_functions=set(),
        skipped=[],
    )
    # One call per receiver: self, cls, super() and a name imported from the repo keep get;
    # kw and self.x (the immediate receiver is not self) do not.
    calls = "self.get(), cls.get(), super().get(), utils.get(), kw.get(), self.x.get()"
    tree = ast.parse(f"import utils\n\n\ndef f(self, cls, kw):\n    {calls}\n")
    assert golden._kept_calls(tree, {5}, {"utils"}) == ["get"] * 4


def test_T03_patch_defined_helper(tmp_path: Path) -> None:
    repo, base = _repo(tmp_path)
    # The patch defines a top-level helper() in app.py and calls it. app.py already has a
    # Box.helper method: the name existed before the patch, so only the "not newly defined"
    # rule keeps it out of reuse, and only (path, qualname) makes the new helper new.
    result = golden.golden_reuse(repo, base, _patch("t03_helper.patch"))
    assert result.reuse == set()
    assert result.new_functions == {"helper"}


def test_added_and_removed_lines() -> None:
    # pkg/mod.py has two hunks: one whose removed and added lines look like file headers
    # (`--- ...`, `+++ ...`), one ending in "\ No newline at end of file". pkg/new.py is new,
    # old.py is deleted, README.md is not a .py file.
    patch = _patch("diff_parser.patch")
    assert golden.added_lines(patch) == {"pkg/mod.py": {2, 3, 17, 19}, "pkg/new.py": {1, 2, 3}}
    assert golden.removed_lines(patch) == {"pkg/mod.py": {2, 16, 18}, "old.py": {1, 2}}


def test_crlf_patch_gives_the_same_lines() -> None:
    # In a patch saved with CRLF line ends every line, file headers included, ends in \r.
    patch = _patch("diff_parser.patch")
    crlf = patch.replace("\n", "\r\n")
    assert golden.added_lines(crlf) == golden.added_lines(patch)
    assert golden.removed_lines(crlf) == golden.removed_lines(patch)


def test_quoted_path_raises_patch_error(tmp_path: Path) -> None:
    repo, base = _repo(tmp_path)
    # git C-quotes a path with non-ASCII characters ("b/caf\303\251.py"). The parser does not
    # unquote it, so the task fails loudly instead of losing that file's calls.
    with pytest.raises(golden.PatchError) as err:
        golden.golden_reuse(repo, base, _patch("quoted_path.patch"))
    assert '"b/caf\\303\\251.py"' in str(err.value)
    assert isinstance(err.value.__cause__, ValueError)


def test_list_functions() -> None:
    source = (
        "class Shape:\n"
        "    def area(self, scale: float = 1.0) -> float:\n"
        '        """Area of the shape."""\n'
        "\n"
        "        def inner():\n"
        "            pass\n"
        "\n"
        "        return 0.0\n"
        "\n"
        "\n"
        "async def fetch(url, *, timeout=3):\n"
        "    pass\n"
    )
    signature = "area(self, scale: float=1.0) -> float"
    assert golden.list_functions(source, "shapes.py") == [
        golden.Func("area", "Shape.area", "shapes.py", 2, signature, "Area of the shape."),
        golden.Func("inner", "Shape.area.<locals>.inner", "shapes.py", 5, "inner()", ""),
        golden.Func("fetch", "fetch", "shapes.py", 11, "fetch(url, *, timeout=3)", ""),
    ]


def test_called_names_line_of_called_name() -> None:
    source = (
        "def run(x):\n"
        "    total = obj.method(\n"
        "        g(x),\n"
        "    )\n"
        "    return (thing\n"
        "            .attr\n"
        "            .call)(f(f(x)), items[0]())\n"
    )
    # A call belongs to the line of its called name: obj.method(...) counts once, on line 2.
    assert golden.called_names(source, {2, 3, 4}) == ["method", "g"]
    assert golden.called_names(source, {5, 6}) == []
    # x.y.f() and f() both give f; repeats are kept; items[0]() calls no name.
    assert golden.called_names(source, {7}) == ["call", "f", "f"]


def test_third_party_and_dunder_calls_excluded(tmp_path: Path) -> None:
    repo, base = _repo(tmp_path)
    # The patch calls np.asarray(), asarray() imported from numpy and super().__init__(). The
    # repo defines `asarray` and `__init__` too; numpy is neither standard library nor the repo's.
    result = golden.golden_reuse(repo, base, _patch("third_party_dunder.patch"))
    assert result.reuse == set()
    assert result.new_functions == set()
    # The repo's own top-level names: packages (with __init__.py) and modules, at the root or
    # under src/ or lib/.
    paths = [
        "setup.py",
        "django/__init__.py",
        "django/db/models.py",
        "src/flask/__init__.py",
        "lib/matplotlib/__init__.py",
        "lib/pylab.py",
        "docs/conf.py",
    ]
    assert golden._local_names(paths) == {"setup", "django", "flask", "matplotlib", "pylab"}
    # Names bound by imports from outside the repo; relative imports are the repo's own.
    imports = (
        "import os.path\n"
        "import numpy as np\n"
        "from json import loads as load\n"
        "from flask import g\n"
        "from . import views\n"
        "from .utils import normalize\n"
    )
    assert golden._external_names(ast.parse(imports), {"flask"}) == {"os", "np", "load"}


def test_reuse_strict_counts_calls_added_beyond_removed(tmp_path: Path) -> None:
    repo, base = _repo(tmp_path)
    # `return normalize(text)` becomes `return normalize(text).strip()`: normalize is called on
    # an added line, but the removed line called it too, so it is reuse, not strict reuse.
    result = golden.golden_reuse(repo, base, _patch("strict.patch"))
    assert result.reuse == {"normalize"}
    assert result.reuse_strict == set()


def test_unparsable_files_are_skipped(tmp_path: Path) -> None:
    # broken.py does not parse at base_commit; the patch adds bad.py, which does not parse either.
    repo, base = _repo(tmp_path, {"broken.py": "def broken(:\n"})
    patch = _patch("t01_normalize.patch") + _patch("bad_file.patch")
    result = golden.golden_reuse(repo, base, patch)
    assert result.reuse == {"normalize"}
    assert [s.split(": ")[:2] for s in result.skipped] == [
        ["broken.py at base_commit", "SyntaxError"],
        ["bad.py after the patch", "SyntaxError"],
    ]


def test_patch_that_does_not_apply_raises(tmp_path: Path) -> None:
    repo, base = _repo(tmp_path, {"app.py": "def shout(text: str) -> str:\n    return text\n"})
    with pytest.raises(golden.PatchError) as err:
        golden.golden_reuse(repo, base, _patch("t01_normalize.patch"))
    assert str(repo) in str(err.value) and base in str(err.value)
    # The temporary worktree is removed after the error too.
    assert _git(repo, "worktree", "list", "--porcelain").count("worktree ") == 1


def test_ensure_clone_partial_and_cloned_once(tmp_path: Path) -> None:
    source, base = _repo(tmp_path)
    # Let the source serve a real partial clone, and the blobs a later checkout asks for.
    _git(source, "config", "uploadpack.allowFilter", "true")
    _git(source, "config", "uploadpack.allowAnySHA1InWant", "true")
    url, cache = f"file://{source}", tmp_path / "cache"
    clone = golden.ensure_clone(url, cache)
    assert _git(clone, "config", "remote.origin.partialclonefilter") == "blob:none"
    # Before any checkout the file contents are really missing: rev-list prints them as "?<id>".
    missing = _git(clone, "rev-list", "--objects", "--all", "--missing=print")
    assert any(line.startswith("?") for line in missing.splitlines())
    # The worktree checkout fetches the file contents the partial clone left out.
    assert golden.golden_reuse(clone, base, _patch("t01_normalize.patch")).reuse == {"normalize"}
    # The second call reuses the clone: the source is gone, so a new clone would fail.
    shutil.rmtree(source)
    assert golden.ensure_clone(url, cache) == clone


def test_ensure_clone_maps_owner_name_to_github(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # GIT_ALLOW_PROTOCOL=file lets git use local transports only, so it refuses https before it
    # connects: offline, the error shows the URL that owner/name became.
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "file")
    cache = tmp_path / "cache"
    with pytest.raises(golden.GitError) as err:
        golden.ensure_clone("owner/name", cache)
    assert "https://github.com/owner/name.git" in str(err.value)
    # Blank, or neither owner/name, an existing path nor a file:// URL: refused before git runs.
    bad = ["", "  ", "owner", "owner/name/x", "https://github.com/owner/name.git"]
    for repo in [*bad, str(tmp_path / "missing")]:
        with pytest.raises(ValueError):
            golden.ensure_clone(repo, cache)
    # No clone and no hidden temp folder is left in the cache.
    assert list(cache.iterdir()) == []


def test_git_timeout_raises_git_error(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def stalled(args: list[str], **kw: Any) -> NoReturn:
        seen.update(kw)
        raise subprocess.TimeoutExpired(args, kw["timeout"])

    monkeypatch.setattr(subprocess, "run", stalled)
    with pytest.raises(golden.GitError, match="timed out"):
        golden._git("fetch", "origin", "main")
    # A slow HTTP transfer aborts after 60 s under 1000 bytes/s; any git call stops at 30 min.
    assert seen["timeout"] == 1800
    assert seen["env"]["GIT_HTTP_LOW_SPEED_LIMIT"] == "1000"
    assert seen["env"]["GIT_HTTP_LOW_SPEED_TIME"] == "60"


def test_missing_commit_is_fetched(tmp_path: Path) -> None:
    source, _ = _repo(tmp_path)
    # A plain clone has no promisor remote to fetch lazily from, so only golden_reuse's own
    # fetch can bring in a commit made after the clone.
    _git(tmp_path, "clone", "-q", str(source), "clone")
    (source / "extra.py").write_text("def extra() -> None:\n    pass\n", encoding="utf-8")
    _git(source, "add", "extra.py")
    _git(source, "commit", "-q", "-m", "extra")
    head = _git(source, "rev-parse", "HEAD")
    result = golden.golden_reuse(tmp_path / "clone", head, _patch("t01_normalize.patch"))
    assert result.reuse == {"normalize"}
