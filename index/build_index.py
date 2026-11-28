import json
import sys
from fnmatch import fnmatchcase
from pathlib import Path

from eval.golden_reuse import _PARSE_ERRORS, Func, _git, list_functions

# The reuse block should suggest only library code, so test code and third-party copies stay out.
_ANY_FOLDER = frozenset({"tests", "extern", "externals", "_vendor", "vendor"})
# Only at the top: django/test/ is library code (django.test).
_TOP_FOLDER = frozenset(
    {"test", "testing", "doc", "docs", "examples", "example", "benchmarks", "asv_bench"}
)
_TEST_FILES = ("conftest.py", "test_*.py", "*_test.py")


def indexed(path: str) -> bool:
    """Return whether the index keeps the file at `path`, relative to the tree, `/`-separated.

    A path is left out when any component is tests, extern, externals, _vendor or vendor, when
    its first component is test, testing, doc, docs, examples, example, benchmarks or
    asv_bench, or when its file name is conftest.py, test_*.py or *_test.py.
    """
    parts = path.split("/")
    return not (
        _ANY_FOLDER.intersection(parts)
        or parts[0] in _TOP_FOLDER
        or any(fnmatchcase(parts[-1], pattern) for pattern in _TEST_FILES)
    )


def build_index(tree: Path) -> list[Func]:
    """Return the functions and methods of the `.py` files under `tree`, sorted by (path, line).

    The files are those `git ls-files` lists when `tree` has a .git (a worktree), else every
    `.py` file under it; paths are relative to `tree`. Only paths that `indexed` keeps count,
    and dunder methods (`__init__`, `__repr__`, ...) are left out; private helpers stay. A
    symlink, a file that is not regular or resolves outside `tree`, and a file that does not
    parse are skipped, each with one JSON line (path, error) on stderr. Raises ValueError when
    nothing is left to index, and GitError when git fails.
    """
    root = tree.resolve()
    if (root / ".git").exists():
        # No pathspec: GIT_GLOB_PATHSPECS or GIT_LITERAL_PATHSPECS would change what *.py matches.
        listed = _git("ls-files", "-z", cwd=root).split("\0")
    else:
        listed = [p.relative_to(root).as_posix() for p in root.rglob("*.py")]
    funcs: list[Func] = []
    for path in sorted(p for p in listed if p.endswith(".py") and indexed(p)):
        file = root / path
        try:
            # A link, or a linked folder on the way, can lead anywhere on the machine.
            if file.is_symlink() or not file.is_file() or not file.resolve().is_relative_to(root):
                error = "not a regular file in the tree"
            else:
                # From bytes, so the parser honours a PEP 263 coding line.
                found = list_functions(file.read_bytes(), path)
                # Golden sets never hold a dunder (golden_reuse drops them); private helpers stay.
                funcs += [
                    f for f in found if not (f.name.startswith("__") and f.name.endswith("__"))
                ]
                continue
        except _PARSE_ERRORS as err:
            error = f"{type(err).__name__}: {err}"
        line = json.dumps({"path": path, "error": error}, sort_keys=True)
        print(line, file=sys.stderr, flush=True)
    if not funcs:
        raise ValueError(f"no function to index under {tree}")
    return sorted(funcs, key=lambda f: (f.path, f.line))
