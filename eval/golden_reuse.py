import ast
import builtins
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

_BUILTINS = frozenset(dir(builtins))
_HUNK = re.compile(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_GITHUB = re.compile(r"[\w-]+/[\w.-]+")
# Import roots besides the repo root: flask and pytest keep their packages in src/, matplotlib
# in lib/.
_SOURCE_DIRS = ("src", "lib")
# Ways reading or parsing one file can fail; that file is skipped, the task goes on.
_PARSE_ERRORS = (OSError, SyntaxError, ValueError, RecursionError)
# Stands in for the missing side of a new or deleted file: no definitions, no calls.
_EMPTY = ast.Module(body=[], type_ignores=[])


class GitError(RuntimeError):
    pass


class PatchError(RuntimeError):
    pass


@dataclass
class Func:
    name: str
    qualname: str
    path: str
    line: int
    signature: str
    doc: str


@dataclass
class GoldenResult:
    reuse: set[str]
    reuse_strict: set[str]
    new_functions: set[str]
    skipped: list[str]


def list_functions(source: str, path: str) -> list[Func]:
    """Return every function and method defined in `source`, nested ones too, in source order.

    `qualname` follows Python's `__qualname__` (`Cls.method`, `outer.<locals>.inner`), so
    (path, qualname) names one definition. Raises SyntaxError if `source` does not parse.
    """
    return _functions(ast.parse(source, filename=path), path)


def added_lines(patch: str) -> dict[str, set[int]]:
    """Return, per `.py` file the unified diff `patch` adds lines to, their new line numbers.

    Paths lose their first component (`b/`), as with `git apply`. Files that are not `.py`
    files or gain no line are left out. Raises ValueError for a path without that component.
    """
    return _changed_lines(patch)[0]


def removed_lines(patch: str) -> dict[str, set[int]]:
    """Return, per `.py` file the unified diff `patch` removes lines from, their old numbers.

    Paths lose their first component (`a/`), as with `git apply`. Files that are not `.py`
    files or lose no line are left out. Raises ValueError for a path without that component.
    """
    return _changed_lines(patch)[1]


def called_names(source: str, lines: set[int]) -> list[str]:
    """Return the names called on `lines` of `source` in source order: `f()`, `x.y.f()` give f.

    A call belongs to the line of its called name, so a call over several lines counts once.
    Repeats are kept. A call of anything else (`f()()`, `x[0]()`) has no name and is left out.
    Raises SyntaxError if `source` does not parse.
    """
    return [name for name, _root, _bare in _calls(ast.parse(source), lines)]


def golden_reuse(repo_dir: Path, base_commit: str, patch: str) -> GoldenResult:
    """Return the golden reuse set of `patch` on the clone `repo_dir` at `base_commit` (D6).

    reuse holds the names called on the patch's added lines (`f()` and `x.y.f()` give f) that
    a `.py` file defined as a function or method at base_commit and that the patch does not
    define anew. Builtins called by bare name, dunders, and calls through a name bound by an
    import of the standard library or of a third-party package (anything but the repo's own
    top-level packages and modules) never count. reuse_strict is the same, but per file only
    the calls added beyond those removed count. new_functions holds the names of definitions,
    by (path, qualname), that exist only after the patch. A file that does not parse is left
    out and listed in skipped with the reason.

    The patch is applied with `git apply` in a temporary detached worktree, removed afterwards.
    A base_commit missing from the clone is fetched from origin first. Raises PatchError if
    the patch does not apply, GitError if another git command fails.
    """
    added, removed = added_lines(patch), removed_lines(patch)
    touched = added.keys() | removed.keys()
    try:
        # No lazy fetch: in a partial clone it would fetch a missing commit's trees one by one.
        _git("cat-file", "-e", f"{base_commit}^{{commit}}", cwd=repo_dir, no_lazy_fetch=True)
    except GitError:
        _git("fetch", "origin", base_commit, cwd=repo_dir)

    skipped: list[str] = []
    defined: set[str] = set()
    before: dict[str, tuple[ast.Module, set[str]]] = {}
    reuse: set[str] = set()
    strict: set[str] = set()
    new: set[str] = set()
    with _worktree(repo_dir, base_commit) as tree_dir:
        paths = [p for p in _git("ls-files", "-z", "--", "*.py", cwd=tree_dir).split("\0") if p]
        local = _local_names(paths)
        # ponytail: parses every .py file on each call; keep the names per (repo, commit) if
        # task selection gets slow.
        for path in paths:
            parsed = _parse(tree_dir / path, path, "at base_commit", skipped)
            if parsed:
                tree, funcs = parsed
                defined.update(f.name for f in funcs)
                if path in touched:
                    before[path] = (tree, {f.qualname for f in funcs})
        try:
            _git("apply", "--whitespace=nowarn", cwd=tree_dir, stdin=patch)
        except GitError as err:
            raise PatchError(
                f"patch for {repo_dir} at {base_commit} does not apply: {err}"
            ) from err

        at_base = set(paths)
        for path in sorted(touched):
            if path in at_base and path not in before:
                continue  # does not parse at base_commit; already in skipped
            pre_tree, pre_qualnames = before.get(path, (_EMPTY, set()))
            post_tree, post_funcs = _EMPTY, []
            if (tree_dir / path).exists():
                parsed = _parse(tree_dir / path, path, "after the patch", skipped)
                if parsed is None:
                    continue
                post_tree, post_funcs = parsed
            # By (path, qualname), so a changed signature or body is not a new function.
            new.update(f.name for f in post_funcs if f.qualname not in pre_qualnames)
            calls = _kept_calls(post_tree, added.get(path, set()), local)
            gone = _kept_calls(pre_tree, removed.get(path, set()), local)
            reuse.update(calls)
            strict.update(Counter(calls) - Counter(gone))
    keep = defined - new
    return GoldenResult(reuse & keep, strict & keep, new, skipped)


def ensure_clone(repo: str, cache: Path = Path(".cache/repos")) -> Path:
    """Return a clone of `repo` under `cache`; only the first call for a repo clones it.

    `owner/name` means https://github.com/owner/name.git; anything else, such as a local path
    or a file:// URL, goes to git as is. The clone is partial (`--filter=blob:none`) and has no
    checkout: file contents arrive when a worktree needs them. Raises GitError if the clone
    fails.
    """
    url = f"https://github.com/{repo}.git" if _GITHUB.fullmatch(repo) else repo
    dest = cache / re.sub(r"[^\w.-]+", "__", repo).strip("_")
    if dest.exists():
        return dest
    cache.mkdir(parents=True, exist_ok=True)
    # Clone beside dest, then rename: an interrupted clone is never taken for a finished one.
    tmp = Path(tempfile.mkdtemp(prefix=f".{dest.name}.", dir=cache))
    try:
        _git("clone", "--filter=blob:none", "--no-checkout", url, str(tmp))
        tmp.rename(dest)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return dest


def _functions(tree: ast.AST, path: str) -> list[Func]:
    found: list[Func] = []

    def visit(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef):
                qualname = prefix + child.name
                returns = f" -> {ast.unparse(child.returns)}" if child.returns else ""
                signature = f"{child.name}({ast.unparse(child.args)}){returns}"
                doc = ast.get_docstring(child) or ""
                found.append(Func(child.name, qualname, path, child.lineno, signature, doc))
                visit(child, f"{qualname}.<locals>.")
            elif isinstance(child, ast.ClassDef):
                visit(child, f"{prefix}{child.name}.")
            elif not isinstance(child, ast.expr):
                # A def is a statement, so expressions, which can nest very deep, are skipped.
                visit(child, prefix)

    visit(tree, "")
    return found


def _changed_lines(patch: str) -> tuple[dict[str, set[int]], dict[str, set[int]]]:
    added: dict[str, set[int]] = {}
    removed: dict[str, set[int]] = {}
    old_path = new_path = None
    old_no = new_no = old_left = new_left = 0
    # split, not splitlines: splitlines also breaks at a form feed inside a source line.
    for line in patch.split("\n"):
        if old_left > 0 or new_left > 0:
            # Inside a hunk its counts say where it ends, so `--- x` here is a removed line.
            tag = line[:1]
            if tag == "+":
                if new_path:
                    added.setdefault(new_path, set()).add(new_no)
                new_no, new_left = new_no + 1, new_left - 1
            elif tag == "-":
                if old_path:
                    removed.setdefault(old_path, set()).add(old_no)
                old_no, old_left = old_no + 1, old_left - 1
            elif tag != "\\":  # "\ No newline at end of file" is a line of neither file
                old_no, old_left = old_no + 1, old_left - 1
                new_no, new_left = new_no + 1, new_left - 1
        elif line.startswith("--- "):
            old_path = _py_path(line[4:])
        elif line.startswith("+++ "):
            new_path = _py_path(line[4:])
        elif hunk := _HUNK.match(line):
            old_no, old_left = int(hunk[1]), int(hunk[2] or 1)
            new_no, new_left = int(hunk[3]), int(hunk[4] or 1)
    return added, removed


def _py_path(text: str) -> str | None:
    # git ends a path that has a space with a tab; /dev/null is the missing side of a new or
    # deleted file. ponytail: C-quoted paths (non-ASCII names) and CRLF patches are not
    # handled, so such a .py file is missed; unquote and strip \r if a dataset has them.
    path = text.split("\t")[0]
    if path == "/dev/null" or not path.endswith(".py"):
        return None
    _, slash, rest = path.partition("/")
    if not slash:
        raise ValueError(f"diff path without an a/ or b/ prefix: {path!r}")
    return rest


def _calls(tree: ast.AST, lines: set[int]) -> list[tuple[str, str | None, bool]]:
    # One (name, root, bare) per call on `lines`, in source order. root is the leftmost name of
    # x.y.f, None for "".join or f().g; bare means f() rather than x.f().
    found: list[tuple[tuple[int, int], str, str | None, bool]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or node.func.end_lineno not in lines:
            continue
        func = node.func
        where = (func.end_lineno, func.end_col_offset)
        if isinstance(func, ast.Name):
            found.append((where, func.id, func.id, True))
        elif isinstance(func, ast.Attribute):
            root = func.value
            while isinstance(root, ast.Attribute):
                root = root.value
            found.append((where, func.attr, root.id if isinstance(root, ast.Name) else None, False))
    return [(name, root, bare) for _, name, root, bare in sorted(found, key=lambda c: c[0])]


def _kept_calls(tree: ast.AST, lines: set[int], local: set[str]) -> list[str]:
    external = _external_names(tree, local)
    return [
        name
        for name, root, bare in _calls(tree, lines)
        if not (bare and name in _BUILTINS)
        and root not in external
        and not (name.startswith("__") and name.endswith("__"))
    ]


def _external_names(tree: ast.AST, local: set[str]) -> set[str]:
    # Names bound by an import of the standard library or of a third-party package, so that
    # np.asarray() never matches a repo function named asarray. ponytail: per file, not per
    # scope; a name imported from outside anywhere in the file counts as external everywhere.
    def external(module: str) -> bool:
        top = module.split(".")[0]
        return top in sys.stdlib_module_names or top not in local

    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(a.asname or a.name.split(".")[0] for a in node.names if external(a.name))
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and external(node.module or ""):
            names.update(a.asname or a.name for a in node.names)
    return names


def _local_names(paths: Iterable[str]) -> set[str]:
    # The repo's own top-level names: packages (a folder with __init__.py) and modules, at the
    # root or under src/ or lib/.
    names: set[str] = set()
    for path in paths:
        parts = path.split("/")
        for rest in (parts, parts[1:] if parts[0] in _SOURCE_DIRS else []):
            if len(rest) == 1:
                names.add(rest[0].removesuffix(".py"))
            elif len(rest) == 2 and rest[1] == "__init__.py":
                names.add(rest[0])
    return names


def _parse(
    file: Path, path: str, stage: str, skipped: list[str]
) -> tuple[ast.Module, list[Func]] | None:
    try:
        # From bytes, so the parser honours a PEP 263 coding line.
        tree = ast.parse(file.read_bytes(), filename=path)
        return tree, _functions(tree, path)
    except _PARSE_ERRORS as err:
        skipped.append(f"{path} {stage}: {type(err).__name__}: {err}")
        return None


@contextmanager
def _worktree(repo_dir: Path, commit: str) -> Iterator[Path]:
    tmp = Path(tempfile.mkdtemp(prefix="golden-reuse-"))
    tree_dir = tmp / "tree"
    try:
        _git("worktree", "add", "--detach", str(tree_dir), commit, cwd=repo_dir)
        try:
            yield tree_dir
        finally:
            # --force: remove refuses a worktree with changes, and the patch made some.
            _git("worktree", "remove", "--force", str(tree_dir), cwd=repo_dir)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _git(
    *args: str, cwd: Path | None = None, stdin: str | None = None, no_lazy_fetch: bool = False
) -> str:
    # GIT_TERMINAL_PROMPT=0: a repo that asks for credentials fails instead of waiting for input.
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    if no_lazy_fetch:
        env["GIT_NO_LAZY_FETCH"] = "1"
    done = subprocess.run(
        ["git", *args],
        cwd=cwd,
        input=stdin,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    if done.returncode:
        where = cwd or Path.cwd()
        raise GitError(f"git {' '.join(args)} failed in {where}: {done.stderr.strip()}")
    return done.stdout
