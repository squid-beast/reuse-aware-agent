import ast
import shutil
import subprocess
from pathlib import Path
from typing import Any, NoReturn

import pytest

from eval import golden_reuse as golden

FIXTURES = Path(__file__).parent / "fixtures" / "golden"


def _git(cwd: Path, *args: str) -> str:
    done = subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)
    return done.stdout.strip()


def _repo(tmp_path: Path, extra: dict[str, str] | None = None) -> tuple[Path, str]:
    # The fixture repo (utils.py, app.py) plus `extra` files, in one commit: (repo, commit id).
    repo = tmp_path / "repo"
    shutil.copytree(FIXTURES / "repo", repo)
    for name, text in (extra or {}).items():
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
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
    # function. join is also a str method, so in reuse the builtin-type rule drops it too;
    # reuse_unfiltered has no such rule, so there only the standard-library rule keeps
    # os.path.join out (and the builtin rule len()).
    result = golden.golden_reuse(repo, base, _patch("t02_builtins_stdlib.patch"))
    assert result.reuse == set()
    assert result.reuse_strict == set()
    assert result.reuse_unfiltered == set()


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


def test_diff_path_outside_the_worktree_raises_patch_error(tmp_path: Path) -> None:
    repo, base = _repo(tmp_path)
    # The parser refuses these paths itself, before git or any read of the file runs.
    for path in ("b/../x.py", "b//abs/x.py"):
        patch = _patch("t01_normalize.patch").replace("+++ b/app.py", f"+++ {path}")
        with pytest.raises(golden.PatchError, match="outside the worktree") as err:
            golden.golden_reuse(repo, base, patch)
        assert isinstance(err.value.__cause__, ValueError)


def test_parser_and_git_must_agree_on_the_files(tmp_path: Path) -> None:
    repo, base = _repo(tmp_path)
    # git skips a ---/+++ pair that no hunk follows and takes the hunk's file from the
    # diff --git line, app.py; the parser gives the hunk to utils.py.
    t01 = _patch("t01_normalize.patch").replace("--- a/app.py\n+++ b/app.py\n", "")
    with pytest.raises(golden.PatchError, match="diff parser and git disagree"):
        golden.golden_reuse(repo, base, "--- a/utils.py\n+++ b/utils.py\n" + t01)


def test_symlinks_are_skipped(tmp_path: Path) -> None:
    # based.py and leaked.py, outside the repo, each define a function. base_commit links to
    # based.py from old_link.py; the patch calls based() in app.py and adds link.py, a link to
    # leaked.py. Read through the links, based would count as reuse and leaked as new.
    for name in ("based", "leaked"):
        (tmp_path / f"{name}.py").write_text(f"def {name}(x):\n    return x\n", encoding="utf-8")
    repo, _ = _repo(tmp_path)
    (repo / "old_link.py").symlink_to(tmp_path / "based.py")
    _git(repo, "add", "old_link.py")
    _git(repo, "commit", "-q", "-m", "link")
    base = _git(repo, "rev-parse", "HEAD")
    link = (
        "diff --git a/link.py b/link.py\n"
        "new file mode 120000\n"
        "--- /dev/null\n"
        "+++ b/link.py\n"
        "@@ -0,0 +1 @@\n"
        f"+{tmp_path / 'leaked.py'}\n"
        "\\ No newline at end of file\n"
    )
    patch = _patch("t01_normalize.patch").replace("normalize(x)", "based(x)") + link
    result = golden.golden_reuse(repo, base, patch)
    assert result.reuse | result.reuse_strict | result.reuse_unfiltered == set()
    assert result.new_functions == set()
    assert [s.split(": ")[0] for s in result.skipped] == [
        "old_link.py at base_commit",
        "link.py after the patch",
    ]


def test_base_commit_must_be_a_full_commit_id(tmp_path: Path) -> None:
    repo, base = _repo(tmp_path)
    # "-x" would reach git as an option; a short id or a ref is no fixed commit.
    for bad in ("-x", "HEAD", base[:12], base.upper()):
        with pytest.raises(ValueError, match="base_commit"):
            golden.golden_reuse(repo, bad, _patch("t01_normalize.patch"))


def test_folder_without_dot_git_raises_git_error(tmp_path: Path) -> None:
    repo, base = _repo(tmp_path)
    # git run in a folder without .git walks up to the repo around it: here the fixture repo,
    # in a real run this research repo.
    (repo / "sub").mkdir()
    with pytest.raises(golden.GitError, match="no .git"):
        golden.golden_reuse(repo / "sub", base, _patch("t01_normalize.patch"))
    cache = tmp_path / "cache"
    (cache / "owner__name").mkdir(parents=True)
    with pytest.raises(golden.GitError, match="no .git"):
        golden.ensure_clone("owner/name", cache)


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


def test_patched_file_that_does_not_parse_at_base_is_skipped(tmp_path: Path) -> None:
    # The patch repairs broken.py, defining broken() and calling normalize() in it. Without
    # the file at base_commit to compare with, none of it counts.
    repo, base = _repo(tmp_path, {"broken.py": "def broken(:\n    pass\n"})
    patch = (
        "--- a/broken.py\n+++ b/broken.py\n@@ -1,2 +1,2 @@\n"
        "-def broken(:\n-    pass\n"
        "+def broken(x):\n+    return normalize(x)\n"
    )
    result = golden.golden_reuse(repo, base, patch)
    assert result.reuse == result.new_functions == set()
    assert [s.split(": ")[:2] for s in result.skipped] == [
        ["broken.py at base_commit", "SyntaxError"]
    ]


def test_deeply_nested_file_is_skipped(tmp_path: Path) -> None:
    # Python 3.11 raises MemoryError, not SyntaxError, for 7000 nested unary minus signs.
    repo, base = _repo(tmp_path, {"deep.py": "x = " + "-" * 7000 + "1\n"})
    result = golden.golden_reuse(repo, base, _patch("t01_normalize.patch"))
    assert result.reuse == {"normalize"}
    assert [s.split(": ")[:2] for s in result.skipped] == [
        ["deep.py at base_commit", "MemoryError"]
    ]


def test_py_files_listed_whatever_the_pathspec_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, base = _repo(tmp_path, {"pkg/deep.py": "def deep(x):\n    return x\n"})
    # Under GIT_GLOB_PATHSPECS=1 a pathspec *.py stops at a slash and misses pkg/deep.py.
    monkeypatch.setenv("GIT_GLOB_PATHSPECS", "1")
    patch = _patch("t01_normalize.patch").replace("normalize(x)", "deep(x)")
    assert golden.golden_reuse(repo, base, patch).reuse == {"deep"}


def test_bare_carriage_return_in_a_touched_file_is_skipped(tmp_path: Path) -> None:
    # git line 2 of cr.py holds a bare carriage return, which ends a line for Python only: the
    # line the patch adds, git line 3, is Python's line 4, and Python's line 3 calls join().
    text = 'from utils import join, normalize\nx = 1\ry = join("a")\nz = 2\n'
    repo, base = _repo(tmp_path, {"cr.py": text})
    patch = (
        "--- a/cr.py\n+++ b/cr.py\n@@ -1,3 +1,3 @@\n"
        " from utils import join, normalize\n"
        ' x = 1\ry = join("a")\n'
        "-z = 2\n"
        '+z = normalize("b")\n'
    )
    result = golden.golden_reuse(repo, base, patch)
    assert result == golden.GoldenResult(
        set(), set(), set(), set(), ["cr.py at base_commit: bare carriage return"]
    )


def test_T01_stale_hunk_header_is_read_where_git_applies_it(tmp_path: Path) -> None:
    repo, base = _repo(tmp_path)
    # A comment in utils.py, then two hunks in app.py: t01's and a normalize() call in helper().
    good = (
        "--- a/utils.py\n+++ b/utils.py\n@@ -7,7 +7,7 @@\n \n \n def join(*parts: str) -> str:\n"
        "-    # Same name as os.path.join.\n+    # The same name as os.path.join.\n"
        '     return "/".join(parts)\n \n \n'
        + _patch("t01_normalize.patch")
        + "@@ -19,4 +20,4 @@ class Box(Bag):\n \n     def helper(self) -> list[str]:\n"
        "         # Same name as the top-level helper the T03 patch adds to this file.\n"
        "-        return self.items\n+        return [normalize(i) for i in self.items]\n"
    )
    # Stale headers, both starts off by the same count as in matplotlib-26342: git applies
    # app.py's hunk 1 four lines above its +start and hunk 2 one line below. Read at the
    # header's numbers, hunk 1's removed line would be where()'s line 13 and hunk 2's added line
    # helper()'s comment.
    stale = good.replace("@@ -6,7 +6,8 @@", "@@ -10,7 +10,8 @@")
    stale = stale.replace("@@ -19,4 +20,4 @@", "@@ -18,4 +19,4 @@")
    want = golden.GoldenResult({"normalize"}, {"normalize"}, {"normalize"}, set(), [])
    assert golden.golden_reuse(repo, base, good) == want
    assert golden.golden_reuse(repo, base, stale) == want


def test_hunk_header_whose_starts_disagree_raises_patch_error(tmp_path: Path) -> None:
    repo, base = _repo(tmp_path, {"tail.py": "from utils import normalize\n\nx = 1"})
    t01 = _patch("t01_normalize.patch")
    # git places a hunk by its +start alone (at the nearest line where its context matches) and
    # its removed lines are read at -start moved as much. With only +start 4 lines off, git
    # applies it 4 lines below +start, so the removed line is read on where()'s line 13; with
    # only -start off, at +start, so it is read on clean()'s line 5 and would cancel normalize
    # in reuse_strict.
    for wrong in (t01.replace("+6,8", "+2,8"), t01.replace("-6,7", "-2,7")):
        with pytest.raises(golden.PatchError, match="where git applied its hunk"):
            golden.golden_reuse(repo, base, wrong)
    result = golden.golden_reuse(repo, base, t01)
    assert result.reuse == result.reuse_strict == {"normalize"}
    # A last line with no newline after it, before and after the patch, is a line too.
    tail = (
        "--- a/tail.py\n+++ b/tail.py\n@@ -3 +3 @@\n-x = 1\n\\ No newline at end of file\n"
        '+x = normalize("a")\n\\ No newline at end of file\n'
    )
    assert golden.golden_reuse(repo, base, tail).reuse_strict == {"normalize"}


def test_T01_crlf_checkout_gives_the_same_golden_set(tmp_path: Path) -> None:
    # With eol=crlf, git checks the .py files out with \r\n line ends while the patch keeps \n.
    repo, base = _repo(tmp_path, {".gitattributes": "*.py text eol=crlf\n"})
    result = golden.golden_reuse(repo, base, _patch("t01_normalize.patch"))
    assert result.reuse == result.reuse_strict == {"normalize"}


def test_added_line_off_its_place_raises_patch_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, base = _repo(tmp_path)
    # A stale pure insertion: git applies it 4 lines above its header. Were the offset report of
    # `git apply -v` lost, its added line would be read on where()'s def; the text check stops it.
    patch = (
        "--- a/app.py\n+++ b/app.py\n@@ -10,6 +10,7 @@\n \n \n def shout(text: str) -> str:\n"
        "+    normalize(text)\n     return text.upper()\n \n \n"
    )
    assert golden.golden_reuse(repo, base, patch).reuse == {"normalize"}
    real = subprocess.run

    def no_offsets(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        done = real(*args, **kwargs)
        if done.stderr:
            done.stderr = done.stderr.replace("Hunk #", "hunk ")
        return done

    monkeypatch.setattr(subprocess, "run", no_offsets)
    with pytest.raises(golden.PatchError, match="where git applied its hunk"):
        golden.golden_reuse(repo, base, patch)


def test_git_ignores_repository_location_variables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, base = _repo(tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    _git(other, "init", "-q")
    # Exported by a hook or a shell, these would point every git call at `other`, which has
    # neither base nor an origin to fetch it from.
    monkeypatch.setenv("GIT_DIR", str(other / ".git"))
    monkeypatch.setenv("GIT_INDEX_FILE", str(other / ".git" / "index"))
    monkeypatch.setenv("GIT_WORK_TREE", str(other))
    assert golden.golden_reuse(repo, base, _patch("t01_normalize.patch")).reuse == {"normalize"}
    # Nothing landed in `other`: no index written there, no file checked out into it.
    assert not (other / ".git" / "index").exists()
    assert [p.name for p in other.iterdir()] == [".git"]
    # Whatever the command, git() uses the repository, index and work tree of its cwd; with
    # GIT_WORK_TREE kept, `git apply --index` in metrics would write into `other`.
    assert Path(golden.git("rev-parse", "--show-toplevel", cwd=repo).strip()) == repo.resolve()
    assert golden.git("rev-parse", "--git-path", "index", cwd=repo).strip() == ".git/index"


def test_changed_line_text_rules() -> None:
    # Line ends: \r\n and \n read the same, on either side.
    assert golden._holds(b"a = 1\r\nb = 2\r\n", {2: "b = 2"})
    assert golden._holds(b"a = 1\nb = 2\n", {2: "b = 2\r"})
    # A form feed inside a line does not end it, as for the parser.
    assert golden._holds(b"a = 1\x0cb\nc = 3\n", {2: "c = 3"})
    # A last line without a newline is a line; the empty string after a final newline is not.
    assert golden._holds(b"a\nb", {2: "b"})
    assert not golden._holds(b"a\n", {2: ""})
    assert not golden._holds(b"a\nb\n", {0: "a"})
    assert not golden._holds(b"a\nb\n", {2: "c"})


def test_two_hunks_changing_one_line_raise_patch_error(tmp_path: Path) -> None:
    repo, base = _repo(tmp_path)
    t01 = _patch("t01_normalize.patch")
    # The same hunk twice: each header claims the lines of the other, so the second hunk's
    # text would replace the first's and one of them would go unchecked.
    twice = t01 + t01[t01.index("@@") :]
    with pytest.raises(ValueError, match="two hunks change line"):
        golden.added_lines(twice)
    with pytest.raises(golden.PatchError, match="does not parse: two hunks change line"):
        golden.golden_reuse(repo, base, twice)


@pytest.mark.parametrize(
    "failure",
    [golden.GitError("git worktree remove failed", 1), OSError(12, "Cannot allocate memory")],
)
def test_failed_worktree_removal_never_hides_the_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: Exception
) -> None:
    repo, base = _repo(tmp_path, {"app.py": "def shout(text: str) -> str:\n    return text\n"})
    real_git = golden.git

    def no_removal(*args: str, **kw: Any) -> str:
        # git fails, or cannot start at all (no memory to fork).
        if args[:2] == ("worktree", "remove"):
            raise failure
        return real_git(*args, **kw)

    monkeypatch.setattr(golden, "git", no_removal)
    # The patch does not apply: its PatchError comes out, not the removal's error.
    with pytest.raises(golden.PatchError, match="does not apply"):
        golden.golden_reuse(repo, base, _patch("t01_normalize.patch"))
    # When the body raised nothing, the failed removal is the error.
    with pytest.raises(type(failure)), golden.worktree(repo, base):
        pass


def test_worktree_prunes_entries_of_removed_folders(tmp_path: Path) -> None:
    repo, base = _repo(tmp_path)
    # A removal that failed leaves the clone an entry for a folder that is gone.
    stale = tmp_path / "stale"
    _git(repo, "worktree", "add", "--detach", str(stale), base)
    shutil.rmtree(stale)
    assert str(stale) in _git(repo, "worktree", "list", "--porcelain")
    with golden.worktree(repo, base):
        assert str(stale) not in _git(repo, "worktree", "list", "--porcelain")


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
        golden.git("fetch", "origin", "main")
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
