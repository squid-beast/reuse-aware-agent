import ast
import builtins
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path

# Bump on any change to the golden rule: task selection recomputes cached results of another
# version.
EXTRACTOR_VERSION = 3

_BUILTINS = frozenset(dir(builtins))
# Public names of the builtin types. By name alone, ", ".join(x) or kwargs.get(k) looks like a
# call of any repo function named join or get, so such a call counts only on a receiver that is
# the repo's own (_OWN_RECEIVERS or a name imported from the repo).
_GENERIC = frozenset(
    name
    for t in (str, bytes, bytearray, list, dict, set, frozenset, tuple, int, float, complex)
    for name in dir(t)
    if not name.startswith("_")
)
_OWN_RECEIVERS = frozenset({"self", "cls", "super()"})
_HUNK = re.compile(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
# What `git apply -v` writes in the C locale (apply.c, git 2.54.0): "Checking patch <file>..."
# opens each file ("<old> => <new>" for a rename), and a hunk git applied elsewhere than at its
# +start adds "Hunk #<n> succeeded at <line> (offset <k> lines)." to it.
_CHECKING = re.compile(r"Checking patch (.+)\.\.\.")
_MOVED = re.compile(r"Hunk #(\d+) succeeded at \d+ \(offset (-?\d+) lines?\)\.")
_GITHUB = re.compile(r"[\w-]+/[\w.-]+")
COMMIT_ID = re.compile(r"[0-9a-f]{40}")
_BARE_CR = re.compile(rb"\r(?!\n)")
# Import roots besides the repo root: flask and pytest keep their packages in src/, matplotlib
# in lib/.
SOURCE_DIRS = ("src", "lib")
# Ways reading or parsing one file can fail; that file is skipped, the task goes on. The
# parser raises MemoryError, not SyntaxError, on valid but very deeply nested code.
PARSE_ERRORS = (OSError, SyntaxError, ValueError, RecursionError, MemoryError)
# Stands in for the missing side of a new or deleted file: no definitions, no calls.
_EMPTY = ast.Module(body=[], type_ignores=[])
# Per .py file of a patch, the text of each changed line by its line number.
_Lines = dict[str, dict[int, str]]
# By (file as `git apply -v` names it, hunk number in that file from 1), the lines git applied
# the hunk off its header's +start.
_Moved = dict[tuple[str, int], int]


class GitError(RuntimeError):
    def __init__(self, message: str, returncode: int | None = None) -> None:
        super().__init__(message)
        # git's exit status: negative when a signal ended git, None when it timed out.
        self.returncode = returncode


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
    reuse_unfiltered: set[str]
    new_functions: set[str]
    skipped: list[str]


@dataclass
class ScopeResult:
    hits: set[str]
    skipped: list[str]


@dataclass
class _Touched:
    # A .py file the patch touches, as (tree, functions, source) at base_commit and after the
    # patch (an empty module on a side where it does not exist), and the lines the patch adds,
    # by their new numbers, and removes, by their old ones, where git applied each hunk.
    path: str
    pre: tuple[ast.Module, list[Func], bytes]
    post: tuple[ast.Module, list[Func], bytes]
    gained: dict[int, str]
    lost: dict[int, str]


@dataclass
class _Read:
    # A patch as _read_patch reads it: the names of every function and method the .py files
    # define at base_commit, the repo's own top-level names, the files it touches and the files
    # left out, with the reason.
    defined: set[str]
    local: set[str]
    touched: list[_Touched]
    skipped: list[str]


def list_functions(source: str | bytes, path: str) -> list[Func]:
    """Return every function and method defined in `source`, nested ones too, in source order.

    `qualname` follows Python's `__qualname__` (`Cls.method`, `outer.<locals>.inner`), so
    (path, qualname) names one definition. Raises SyntaxError if `source` does not parse.
    """
    return functions(ast.parse(source, filename=path), path)


def added_lines(patch: str) -> dict[str, set[int]]:
    """Return, per `.py` file the unified diff `patch` adds lines to, their new line numbers.

    Paths lose their first component (`b/`), as with `git apply`. Files that are not `.py`
    files or gain no line are left out. Raises ValueError for a path without that component,
    for any path that is absolute or has a `..` component after it, for a path git C-quoted
    (non-ASCII or special characters), and when two hunks of a file change the same line.
    """
    return {path: set(lines) for path, lines in _changed_lines(patch)[0].items()}


def removed_lines(patch: str) -> dict[str, set[int]]:
    """Return, per `.py` file the unified diff `patch` removes lines from, their old numbers.

    Paths lose their first component (`a/`), as with `git apply`. Files that are not `.py`
    files or lose no line are left out. Raises ValueError for a path without that component,
    for any path that is absolute or has a `..` component after it, for a path git C-quoted
    (non-ASCII or special characters), and when two hunks of a file change the same line.
    """
    return {path: set(lines) for path, lines in _changed_lines(patch)[1].items()}


def called_names(source: str, lines: set[int]) -> list[str]:
    """Return the names called on `lines` of `source` in source order: `f()`, `x.y.f()` give f.

    A call belongs to the line of its called name, so a call over several lines counts once.
    Repeats are kept. A call of anything else (`f()()`, `x[0]()`) has no name and is left out.
    Raises SyntaxError if `source` does not parse.
    """
    return [name for name, _root, _recv in _calls(ast.parse(source), lines)]


def golden_reuse(repo_dir: Path, base_commit: str, patch: str) -> GoldenResult:
    """Return the golden reuse set of `patch` on the clone `repo_dir` at `base_commit`.

    reuse holds the names called on the patch's added lines (`f()` and `x.y.f()` give f) that
    a `.py` file defined as a function or method at base_commit and that the patch does not
    define anew. Builtins called by bare name, dunders, and calls through a name bound by an
    import of the standard library or of a third-party package (anything but the repo's own
    top-level packages and modules) never count. Nor does `x.f()` when f is a public name of
    a builtin type (str, bytes, bytearray, list, dict, set, frozenset, tuple, int, float,
    complex), unless x is `self`, `cls`, a `super()` call or a name imported from the repo.
    reuse_strict is the same, but per file only the calls added beyond those removed count.
    reuse_unfiltered is reuse without the builtin-type rule, kept for audit. new_functions
    holds the names of definitions, by (path, qualname), that exist only after the patch. A
    file is left out and listed in skipped with the reason when it does not parse, when it is
    a symlink, not a regular file or resolves outside the worktree, or, for a file the patch
    touches, when it has a carriage return not followed by a newline.

    The patch is applied with `git apply` in a temporary detached worktree, removed afterwards.
    A base_commit missing from the clone is fetched from origin first. git places a hunk at its
    header's +start or, when its context does not match there, at the nearest line where it
    does (a header made before the file gained or lost lines above the hunk), so each hunk is
    read at its header's -start and +start moved by the offset `git apply -v` reports.

    Raises ValueError when base_commit is not a full lowercase commit id (40 hex digits).
    Raises PatchError when the patch cannot be parsed (a C-quoted path, a path without an a/ or
    b/ prefix, an absolute path or one with a `..` component, two hunks that change the same
    line of a file), when `git apply --check` rejects
    it at base_commit (an error exit status), when `git apply --numstat` names other `.py`
    files with added or deleted lines than the parser, or when a changed line of a file read
    here does not hold the text the patch gives it where git applied its hunk, after the patch
    for an added line, at base_commit for a removed one (a header whose -start and +start
    disagree). That is a property of the task, so every run gives the same error. Raises
    GitError, which can be transient, when repo_dir has no .git, when a git command times out
    or is ended by a signal (an OOM kill), `git apply` included, when the real `git apply` fails
    after a passing check (a full disk), or when another git command (cat-file and fetch,
    worktree, ls-files) fails.
    """
    read = _read_patch(repo_dir, base_commit, patch)
    new = _new_names(read.touched)
    reuse: set[str] = set()
    strict: set[str] = set()
    unfiltered: set[str] = set()
    for t in read.touched:
        (pre_tree, _, _), (post_tree, _, _) = t.pre, t.post
        calls = _kept_calls(post_tree, set(t.gained), read.local)
        gone = _kept_calls(pre_tree, set(t.lost), read.local)
        reuse.update(calls)
        strict.update(Counter(calls) - Counter(gone))
        unfiltered.update(_kept_calls(post_tree, set(t.gained), read.local, keep_type_methods=True))
    keep = read.defined - new
    return GoldenResult(reuse & keep, strict & keep, unfiltered & keep, new, read.skipped)


def scope_reuse(repo_dir: Path, base_commit: str, patch: str, golden: set[str]) -> ScopeResult:
    """Return the names of `golden` that `patch` calls in its scope, for scope recall.

    The scope (docs/test-cases.md, round 2) is every function the patch edits, after the patch
    from its first decorator (or its def line) to its last line, plus the lines it adds outside
    them. A function is edited when no definition of its qualname in its file at base_commit
    has that text: a new function, or one whose text changed, so also the function around an
    edited nested one. Calls there count as golden_reuse counts the calls on added lines, with
    the same filters, and a name the patch defines anew never counts. A class that binds an
    attribute to one of its own methods, `self.a = self.b` in a method or `a = b` in its body,
    in any .py file after the patch, makes the two names one function: a call of the attribute
    on self, cls or super() (`self.a()`) also calls b, and a golden name a is also called by a
    call of b. Names, as everywhere here, not definitions: which class a self is, is not
    checked. Reads the patch as golden_reuse does, and raises as it does.
    """
    pairs: dict[str, set[tuple[str, str]]] = {}

    def bind(path: str, tree: ast.Module) -> None:
        pairs[path] = _aliases(tree)

    read = _read_patch(repo_dir, base_commit, patch, at_base=bind)
    for t in read.touched:
        pairs[t.path] = _aliases(t.post[0])
    method: dict[str, set[str]] = {}
    for attr, name in (pair for found in pairs.values() for pair in found):
        method.setdefault(attr, set()).add(name)
    new = _new_names(read.touched)
    called: set[str] = set()
    for t in read.touched:
        for name, recv in _kept(t.post[0], _scope_lines(t), read.local):
            if name in new:
                continue
            called.add(name)
            if recv in _OWN_RECEIVERS:
                called.update(method.get(name, set()) - new)
    # As golden_reuse keeps names: defined at base_commit.
    called &= read.defined
    hits = {g for g in golden if ({g} | method.get(g, set())) & called}
    return ScopeResult(hits, read.skipped)


def _read_patch(
    repo_dir: Path,
    base_commit: str,
    patch: str,
    at_base: Callable[[str, ast.Module], None] | None = None,
) -> _Read:
    # The reading golden_reuse describes, up to the calls: every .py file parsed at base_commit
    # (each tree also goes to `at_base`), the patch checked and applied, and each file it touches
    # read on both sides at the lines where git applied its hunks.
    if not COMMIT_ID.fullmatch(base_commit):
        raise ValueError(f"base_commit is not 40 lowercase hex digits: {base_commit!r}")
    where = f"patch for {repo_dir} at {base_commit}"
    try:
        added, removed = _changed_lines(patch)
    except ValueError as err:
        raise PatchError(f"{where} does not parse: {err}") from err
    touched = added.keys() | removed.keys()
    fetch_missing(repo_dir, base_commit)

    skipped: list[str] = []
    defined: set[str] = set()
    before: dict[str, tuple[ast.Module, list[Func], bytes]] = {}
    read: list[_Touched] = []
    with worktree(repo_dir, base_commit) as tree_dir:
        root = tree_dir.resolve()
        # No pathspec: GIT_GLOB_PATHSPECS or GIT_LITERAL_PATHSPECS would change what *.py matches.
        listed = git("ls-files", "-z", cwd=tree_dir).split("\0")
        paths = [p for p in listed if p.endswith(".py")]
        local = _local_names(paths)
        # ponytail: parses every .py file on each call; keep the names per (repo, commit) if
        # task selection gets slow.
        for path in paths:
            parsed = _parse(root, path, "at base_commit", skipped, path in touched)
            if parsed:
                tree, funcs, data = parsed
                defined.update(f.name for f in funcs)
                if path in touched:
                    before[path] = parsed
                if at_base is not None:
                    at_base(path, tree)
        _check_patch(tree_dir, patch, added, removed, where)
        # The check passed, so a failure here is the machine's (a full disk): a GitError. -v
        # reports each hunk git applied off its +start, in English in the C locale.
        applied = _run_git(("apply", "-v", "--whitespace=nowarn"), tree_dir, patch, {"LC_ALL": "C"})
        if moved := _moved_hunks(applied.stderr):
            try:
                added, removed = _changed_lines(patch, moved)
            except ValueError as err:
                raise PatchError(f"{where} does not parse where git applied it: {err}") from err

        at_base_commit = set(paths)
        for path in sorted(touched):
            if path in at_base_commit and path not in before:
                continue  # skipped at base_commit; already in skipped
            pre = before.get(path, (_EMPTY, [], b""))
            post: tuple[ast.Module, list[Func], bytes] = (_EMPTY, [], b"")
            # A dangling link does not exist(), yet it is no deleted file.
            if (tree_dir / path).is_symlink() or (tree_dir / path).exists():
                parsed = _parse(root, path, "after the patch", skipped, True)
                if parsed is None:
                    continue
                post = parsed
            gained, lost = added.get(path, {}), removed.get(path, {})
            # A changed line must hold the patch's text where git applied its hunk; off it (a
            # header whose -start and +start disagree) the calls would come from lines the patch
            # did not change.
            if not (_holds(post[2], gained) and _holds(pre[2], lost)):
                raise PatchError(
                    f"{where}: in {path} a changed line does not hold the patch's text where git "
                    "applied its hunk"
                )
            read.append(_Touched(path, pre, post, gained, lost))
    return _Read(defined, local, read, skipped)


def _new_names(touched: list[_Touched]) -> set[str]:
    # The names of the definitions only the patch makes: by (path, qualname), so a changed
    # signature or body is not a new function.
    new: set[str] = set()
    for t in touched:
        before = {f.qualname for f in t.pre[1]}
        new.update(f.name for f in t.post[1] if f.qualname not in before)
    return new


def _scope_lines(t: _Touched) -> set[int]:
    # The lines of the functions the patch edits in t's file, after it, and the lines it adds.
    unchanged = Counter(source for source, _ in _defs(*t.pre))
    lines = set(t.gained)
    for source, span in _defs(*t.post):
        if unchanged[source]:
            unchanged[source] -= 1
        else:
            lines.update(span)
    return lines


def _defs(
    tree: ast.Module, funcs: list[Func], data: bytes
) -> list[tuple[tuple[str, bytes], range]]:
    # Each function's (qualname, text) and the lines of that text: from its first decorator, or
    # its def line, to its last line, without the first line's indentation. The bytes are split
    # as the parser numbers lines (see _holds).
    nodes = {
        n.lineno: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)
    }
    lines = data.split(b"\n")
    found = []
    for func in funcs:
        # A def is a compound statement, so no two start on the same line.
        node = nodes[func.line]
        first = min([node.lineno, *(d.lineno for d in node.decorator_list)])
        last = node.end_lineno or node.lineno
        text = b"\n".join([lines[first - 1].lstrip(), *lines[first:last]])
        found.append(((func.qualname, text), range(first, last + 1)))
    return found


def _aliases(tree: ast.AST) -> set[tuple[str, str]]:
    # (attribute, method) for each attribute a class binds to one of its own methods: `a = b` in
    # its body, or `self.a = self.b` in one of its methods.
    found: set[tuple[str, str]] = set()
    for cls in ast.walk(tree):
        if not isinstance(cls, ast.ClassDef):
            continue
        defs = [n for n in cls.body if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)]
        methods = {d.name for d in defs}
        for stmt in cls.body:
            if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Name):
                if stmt.value.id in methods:
                    targets = (t.id for t in stmt.targets if isinstance(t, ast.Name))
                    found.update((attr, stmt.value.id) for attr in targets)
        for node in (n for d in defs for n in _outside_classes(d)):
            if isinstance(node, ast.Assign) and (name := _self_attr(node.value)) in methods:
                targets = (_self_attr(t) for t in node.targets)
                found.update((attr, name) for attr in targets if attr)
    return {(attr, name) for attr, name in found if attr != name}


def _outside_classes(node: ast.AST) -> Iterator[ast.AST]:
    # node and every node under it but those of a class inside it, whose self is another
    # instance; a stack, not recursion, as deeply nested code exceeds the recursion limit.
    stack = [node]
    while stack:
        node = stack.pop()
        yield node
        stack.extend(c for c in ast.iter_child_nodes(node) if not isinstance(c, ast.ClassDef))


def _self_attr(node: ast.expr) -> str | None:
    # a for `self.a`, else None.
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        return node.attr if node.value.id == "self" else None
    return None


def ensure_clone(repo: str, cache: Path = Path(".cache/repos")) -> Path:
    """Return a clone of `repo` under `cache`; only the first call for a repo clones it.

    An existing local path or a file:// URL goes to git as is; otherwise `repo` must be
    `owner/name`, which means https://github.com/owner/name.git. Raises ValueError for a blank
    `repo` and for anything else. The clone is partial (`--filter=blob:none`) and has no
    checkout: file contents arrive when a worktree needs them. Raises GitError if the clone
    fails or if the folder for `repo` exists without a .git.
    """
    if not repo.strip():
        raise ValueError("repo is blank")
    if Path(repo).exists() or repo.startswith("file://"):
        url = repo
    elif _GITHUB.fullmatch(repo):
        url = f"https://github.com/{repo}.git"
    else:
        raise ValueError(f"repo is not owner/name, an existing path or a file:// URL: {repo!r}")
    dest = cache / re.sub(r"[^\w.-]+", "__", repo).strip("_")
    if dest.exists():
        _require_dot_git(dest)
        return dest
    cache.mkdir(parents=True, exist_ok=True)
    # Clone beside dest, then rename: an interrupted clone is never taken for a finished one.
    tmp = Path(tempfile.mkdtemp(prefix=f".{dest.name}.", dir=cache))
    try:
        # --: a local path that starts with "-" is still the repository, not an option.
        git("clone", "--filter=blob:none", "--no-checkout", "--", url, str(tmp))
        tmp.rename(dest)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return dest


def functions(tree: ast.AST, path: str) -> list[Func]:
    """Return the functions and methods in the parsed `tree` of `path`, as list_functions does."""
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


def _changed_lines(patch: str, moved: _Moved | None = None) -> tuple[_Lines, _Lines]:
    # The added lines by their new numbers and the removed lines by their old ones; a hunk in
    # `moved` is read that many lines off both starts of its header, where git applied it.
    added: _Lines = {}
    removed: _Lines = {}
    old_path = new_path = old_name = file = None
    old_no = new_no = old_left = new_left = nth = 0

    def put(lines: _Lines, path: str, n: int, text: str) -> None:
        # Two hunks of one file never change the same line. If their headers say so, one
        # hunk's text would replace the other's and that hunk would go unchecked.
        numbered = lines.setdefault(path, {})
        if n in numbered:
            raise ValueError(f"two hunks change line {n} of {path}")
        numbered[n] = text

    # split, not splitlines: splitlines also breaks at a form feed inside a source line.
    for line in patch.split("\n"):
        if old_left > 0 or new_left > 0:
            # Inside a hunk its counts say where it ends, so `--- x` here is a removed line.
            tag = line[:1]
            if tag == "+":
                if new_path:
                    put(added, new_path, new_no, line[1:])
                new_no, new_left = new_no + 1, new_left - 1
            elif tag == "-":
                if old_path:
                    put(removed, old_path, old_no, line[1:])
                old_no, old_left = old_no + 1, old_left - 1
            elif tag != "\\":  # "\ No newline at end of file" is a line of neither file
                old_no, old_left = old_no + 1, old_left - 1
                new_no, new_left = new_no + 1, new_left - 1
        elif line.startswith("--- "):
            old_path, old_name = _py_path(line[4:]), _file_name(line[4:])
        elif line.startswith("+++ "):
            new_path, new_name = _py_path(line[4:]), _file_name(line[4:])
            # As `git apply -v` names the file (say_patch_name in git's apply.c).
            renamed = old_name and new_name and old_name != new_name
            file = f"{old_name} => {new_name}" if renamed else new_name or old_name
            nth = 0
        elif hunk := _HUNK.match(line):
            nth += 1
            shift = moved.get((file, nth), 0) if moved and file else 0
            old_no, old_left = int(hunk[1]) + shift, int(hunk[2] or 1)
            new_no, new_left = int(hunk[3]) + shift, int(hunk[4] or 1)
    return added, removed


def _file_name(text: str) -> str | None:
    # A ---/+++ path without its first component, as git apply names the file; None for
    # /dev/null, the missing side of a new or deleted file.
    path = text.removesuffix("\r").split("\t")[0]
    return None if path == "/dev/null" else path.partition("/")[2]


def _moved_hunks(report: str) -> _Moved:
    # The hunks the report of `git apply -v` says git applied off their +start.
    moved: _Moved = {}
    file = ""
    for line in report.split("\n"):
        if checking := _CHECKING.fullmatch(line):
            file = checking[1]
        elif hunk := _MOVED.fullmatch(line):
            moved[file, int(hunk[1])] = int(hunk[2])
    return moved


def _py_path(text: str) -> str | None:
    # git ends a path that has a space with a tab; /dev/null is the missing side of a new or
    # deleted file; in a CRLF patch every line ends in \r.
    path = text.removesuffix("\r").split("\t")[0]
    if path.startswith('"'):
        # git C-quotes a path with non-ASCII or special characters. Unquoting is not done, so
        # fail rather than miss a .py file (SWE-bench Verified has no such path).
        raise ValueError(f"C-quoted diff path: {path}")
    if path == "/dev/null":
        return None
    _, slash, rest = path.partition("/")
    if rest.startswith("/") or ".." in rest.split("/"):
        # git refuses such a path, but it may skip the header that names it (a ---/+++ pair
        # with no hunk after it) while the parser reads that file after the patch.
        raise ValueError(f"diff path outside the worktree: {path!r}")
    if not path.endswith(".py"):
        return None
    if not slash:
        raise ValueError(f"diff path without an a/ or b/ prefix: {path!r}")
    return rest


def _calls(tree: ast.AST, lines: set[int]) -> list[tuple[str, str | None, str | None]]:
    # One (name, root, receiver) per call on `lines`, in source order. root is the leftmost
    # name of x.y.f, None for "".join or f().g. receiver is None for a bare f(); for x.f() it
    # is "x", "super()" for super().f(), and "" when x is anything else (x.y, "", f()).
    found: list[tuple[tuple[int, int], str, str | None, str | None]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or node.func.end_lineno not in lines:
            continue
        func = node.func
        where = (func.end_lineno, func.end_col_offset)
        if isinstance(func, ast.Name):
            found.append((where, func.id, func.id, None))
        elif isinstance(func, ast.Attribute):
            root = func.value
            while isinstance(root, ast.Attribute):
                root = root.value
            root_id = root.id if isinstance(root, ast.Name) else None
            found.append((where, func.attr, root_id, _receiver(func.value)))
    return [(name, root, recv) for _, name, root, recv in sorted(found, key=lambda c: c[0])]


def _receiver(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "super":
        return "super()"
    return ""


def _kept_calls(
    tree: ast.AST, lines: set[int], local: set[str], keep_type_methods: bool = False
) -> list[str]:
    return [name for name, _ in _kept(tree, lines, local, keep_type_methods)]


def _kept(
    tree: ast.AST, lines: set[int], local: set[str], keep_type_methods: bool = False
) -> list[tuple[str, str | None]]:
    # The calls on `lines` that count, as (name, receiver) (see _calls), in source order.
    external = _external_names(tree, local)
    own = _OWN_RECEIVERS | (_imported_names(tree) - external)
    return [
        (name, recv)
        for name, root, recv in _calls(tree, lines)
        if not (recv is None and name in _BUILTINS)
        and root not in external
        and not (name.startswith("__") and name.endswith("__"))
        and (keep_type_methods or recv is None or name not in _GENERIC or recv in own)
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


def _imported_names(tree: ast.AST) -> set[str]:
    # Every name an import binds in the file; minus _external_names, the repo's own (relative
    # imports included).
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(a.asname or a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            names.update(a.asname or a.name for a in node.names)
    return names


def _local_names(paths: Iterable[str]) -> set[str]:
    # The repo's own top-level names: packages (a folder with __init__.py) and modules, at the
    # root or under src/ or lib/.
    names: set[str] = set()
    for path in paths:
        parts = path.split("/")
        for rest in (parts, parts[1:] if parts[0] in SOURCE_DIRS else []):
            if len(rest) == 1:
                names.add(rest[0].removesuffix(".py"))
            elif len(rest) == 2 and rest[1] == "__init__.py":
                names.add(rest[0])
    return names


def _parse(
    root: Path, path: str, stage: str, skipped: list[str], touched: bool
) -> tuple[ast.Module, list[Func], bytes] | None:
    # The tree, its functions and the source; root is the worktree, resolved.
    file = root / path
    try:
        # A link, or a linked folder on the way, can lead anywhere on the machine.
        if file.is_symlink() or not file.is_file() or not file.resolve().is_relative_to(root):
            reason = "not a regular file in the worktree"
        else:
            # From bytes, so the parser honours a PEP 263 coding line.
            data = file.read_bytes()
            # Python ends a line at a bare \r, git does not, so the diff's line numbers would
            # point at other code; only a touched file's line numbers are used.
            if touched and _BARE_CR.search(data):
                reason = "bare carriage return"
            else:
                tree = ast.parse(data, filename=path)
                return tree, functions(tree, path), data
    except PARSE_ERRORS as err:
        reason = f"{type(err).__name__}: {err}"
    skipped.append(f"{path} {stage}: {reason}")
    return None


def _holds(data: bytes, lines: dict[int, str]) -> bool:
    # Whether line n of the source `data` reads text, for each n: text. Lines are split as the
    # parser numbers them, at \n with a \r\n as one line end (a touched file with a bare \r is
    # skipped), and decoded as git() encodes the patch. A last line without a newline ("\ No
    # newline at end of file") is a line; the empty string after a final newline is not.
    have = data.decode("utf-8", "replace").removesuffix("\n").split("\n")
    return all(
        0 < n <= len(have) and have[n - 1].removesuffix("\r") == text.removesuffix("\r")
        for n, text in lines.items()
    )


def _check_patch(
    tree_dir: Path,
    patch: str,
    added: _Lines,
    removed: _Lines,
    where: str,
) -> None:
    # --check: the patch's own faults surface here, so a failure of the real apply that
    # follows is the machine's. --whitespace=nowarn as in the real apply, so a whitespace
    # setting in the git config cannot fail one and pass the other.
    try:
        out = git(
            "apply", "--whitespace=nowarn", "--check", "--numstat", "-z", cwd=tree_dir, stdin=patch
        )
    except GitError as err:
        # A timeout or a signal (an OOM kill) is not the patch's fault and may not recur:
        # cached as a patch error it would change the selection, so it stays a GitError.
        killed = err.returncode is not None and err.returncode < 0
        if killed or isinstance(err.__cause__, subprocess.TimeoutExpired):
            raise
        raise PatchError(f"{where} does not apply: {err}") from err
    # --numstat names each file once, after the patch (before it when deleted); reversed with
    # -R, the deleted lines show as added lines of the file before the patch (a rename's old path).
    gained = _numstat_paths(out)
    lost = _numstat_paths(git("apply", "-R", "--numstat", "-z", cwd=tree_dir, stdin=patch))
    if gained != added.keys() or lost != removed.keys():
        raise PatchError(
            f"{where}: diff parser and git disagree on the .py files with added lines "
            f"({sorted(added)} vs {sorted(gained)}) or deleted lines "
            f"({sorted(removed)} vs {sorted(lost)})"
        )


def _numstat_paths(out: str) -> set[str]:
    # `git apply --numstat -z` writes "<added>\t<deleted>\t<path>\0" per file; a binary file has
    # "-" for both counts, so a binary .py file, which the parser cannot see, fails the check.
    records = (r.split("\t", 2) for r in out.split("\0") if r)
    return {path for count, _, path in records if count != "0" and path.endswith(".py")}


def _require_dot_git(folder: Path) -> None:
    # Without its own .git, git walks up the parent folders and works on the repo it finds
    # there: this research repo, for a folder under .cache/repos.
    if not (folder / ".git").exists():
        raise GitError(f"{folder} has no .git")


def fetch_missing(repo_dir: Path, commit: str) -> None:
    """Fetch `commit` from origin when the clone `repo_dir` lacks it; GitError if that fails."""
    _require_dot_git(repo_dir)
    try:
        # No lazy fetch: in a partial clone it would fetch a missing commit's trees one by one.
        git("cat-file", "-e", f"{commit}^{{commit}}", cwd=repo_dir, no_lazy_fetch=True)
    except GitError:
        git("fetch", "origin", commit, cwd=repo_dir)


@contextmanager
def worktree(repo_dir: Path, commit: str) -> Iterator[Path]:
    """Yield a temporary detached worktree of the clone `repo_dir` at `commit`.

    The worktree is removed on exit, changes and all. Raises GitError when git fails, but an
    error raised in the body comes out as it is, even when the removal then fails; the entry
    such a removal leaves in the clone is pruned at the next call, once its folder is gone.
    """
    with tempfile.TemporaryDirectory(prefix="golden-reuse-", ignore_cleanup_errors=True) as tmp:
        tree_dir = Path(tmp) / "tree"
        git("worktree", "prune", cwd=repo_dir)
        git("worktree", "add", "--detach", str(tree_dir), commit, cwd=repo_dir)
        # --force: remove refuses a worktree with changes, and the patch made some.
        remove = ("worktree", "remove", "--force", str(tree_dir))
        try:
            yield tree_dir
        except BaseException:
            # The body's error (a PatchError) is the one to see: a failed removal, a GitError or
            # an OSError when git cannot start (no memory to fork), must not replace it.
            with suppress(Exception):
                git(*remove, cwd=repo_dir)
            raise
        git(*remove, cwd=repo_dir)


# git(1), "The Git Repository": the variables that point git at a repository, its objects,
# index, refs or work tree. Set by a hook or a shell, they would point a call at another
# repository than the one it names.
_REPO_ENV = frozenset(
    {
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_COMMON_DIR",
        "GIT_DIR",
        "GIT_INDEX_FILE",
        "GIT_NAMESPACE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_REFERENCE_BACKEND",
        "GIT_WORK_TREE",
    }
)


def git(
    *args: str, cwd: Path | None = None, stdin: str | None = None, no_lazy_fetch: bool = False
) -> str:
    """Return the stdout of git `args` run in `cwd`; raise GitError when git fails or stalls."""
    return _run_git(args, cwd, stdin, {"GIT_NO_LAZY_FETCH": "1"} if no_lazy_fetch else {}).stdout


def _run_git(
    args: tuple[str, ...], cwd: Path | None, stdin: str | None, extra_env: dict[str, str]
) -> subprocess.CompletedProcess[str]:
    # A stalled network must not hang task selection. GIT_TERMINAL_PROMPT=0: a repo that asks
    # for credentials fails instead of waiting for input. The low-speed pair aborts an HTTP
    # transfer that stays under 1000 bytes/s for 60 s; the timeout caps any git call at 30 min.
    env = {
        **{k: v for k, v in os.environ.items() if k not in _REPO_ENV},
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_HTTP_LOW_SPEED_LIMIT": "1000",
        "GIT_HTTP_LOW_SPEED_TIME": "60",
        **extra_env,
    }
    where = cwd or Path.cwd()
    try:
        done = subprocess.run(
            ["git", *args],
            cwd=cwd,
            input=stdin,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=1800,
        )
    except subprocess.TimeoutExpired as err:
        raise GitError(f"git {' '.join(args)} timed out after {err.timeout} s in {where}") from err
    if done.returncode:
        message = f"git {' '.join(args)} failed in {where} (exit {done.returncode})"
        raise GitError(f"{message}: {done.stderr.strip()}", done.returncode)
    return done
