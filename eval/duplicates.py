import ast
import difflib
import json
import re
import sys
import textwrap

# Fixed before any run (never tuned on results): flag a pair at or above this ratio.
THRESHOLD = 0.9
MIN_STATEMENTS = 3
# Code tokens: identifiers/numbers, or one punctuation character each.
_TOKEN = re.compile(r"\w+|[^\w\s]")


def _drop_docstring(node: ast.AST) -> None:
    body = node.body  # type: ignore[attr-defined]
    if body and isinstance(body[0], ast.Expr):
        v = body[0].value
        if isinstance(v, ast.Constant) and isinstance(v.value, str):
            del body[0]
            if not body:
                body.append(ast.Pass())


class _Normalizer(ast.NodeTransformer):
    def __init__(self) -> None:
        self.depth = 0

    def _scope(self, node: ast.AST) -> ast.AST:
        _drop_docstring(node)
        if self.depth == 0:
            order: dict[str, str] = {}

            # A name declared global is the module's, so it stays. A nonlocal one is a local of
            # an enclosing function, which this one map renames.
            kept = {name for n in ast.walk(node) if isinstance(n, ast.Global) for name in n.names}

            def add(name: str) -> None:
                if name not in kept:
                    order.setdefault(name, f"v{len(order)}")

            # ast.walk is breadth-first; this ordered visit gives first appearance in source.
            def visit(n: ast.AST) -> None:
                if isinstance(n, ast.arg):
                    add(n.arg)
                elif isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                    add(n.id)
                elif isinstance(n, ast.ExceptHandler) and n.name:
                    add(n.name)
                for c in ast.iter_child_nodes(n):
                    visit(c)

            visit(node.args)  # type: ignore[attr-defined]
            for stmt in node.body:  # type: ignore[attr-defined]
                visit(stmt)
            for n in ast.walk(node):
                if isinstance(n, ast.arg) and n.arg in order:
                    n.arg = order[n.arg]
                elif isinstance(n, ast.Name) and n.id in order:
                    n.id = order[n.id]
                elif isinstance(n, ast.ExceptHandler) and n.name in order:
                    n.name = order[n.name]
                elif isinstance(n, ast.Nonlocal):
                    n.names = [order.get(name, name) for name in n.names]
        self.depth += 1
        self.generic_visit(node)
        self.depth -= 1
        return node

    visit_FunctionDef = visit_AsyncFunctionDef = _scope

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
        _drop_docstring(node)
        self.generic_visit(node)
        return node

    def visit_Module(self, node: ast.Module) -> ast.AST:
        _drop_docstring(node)
        self.generic_visit(node)
        return node


def normalize(src: str) -> str:
    """Docstring-free source with each function's arguments and locals renamed v0, v1, ...

    Raises SyntaxError on source that does not parse. Source is dedented first, which lets a
    method cut out of a class parse, unless a column-0 line sits inside a triple-quoted string
    (IndentationError). Names declared global, and nested def names, are kept; a name declared
    nonlocal is renamed like the enclosing function's local it refers to.
    """
    tree = _Normalizer().visit(ast.parse(textwrap.dedent(src)))
    return ast.unparse(ast.fix_missing_locations(tree))


# Top-level body statements of the first function, docstring excluded (nested ones do not).
def _statements(src: str, func_id: str) -> int:
    tree = ast.parse(textwrap.dedent(src))
    fn = next(
        (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)), None
    )
    if fn is None:
        raise ValueError(f"{func_id}: the source has no def")
    _drop_docstring(fn)
    return len(fn.body)


def near_duplicates(
    new: dict[str, str],
    existing: dict[str, str],
    threshold: float = THRESHOLD,
    skipped: list[str] | None = None,
) -> list[tuple[str, str, float]]:
    """Pairs (new_id, existing_id, ratio) whose normalized token streams are >= threshold similar.

    Similarity is difflib.SequenceMatcher(None, a, b, autojunk=False).ratio() over the regex
    tokens of normalize(); functions under 3 statements are skipped so tiny getters never match.
    A function that normalize cannot walk within the recursion limit, or whose f-string Python's
    unparser cannot write back (ValueError), is skipped with a JSON log line on stderr, and its id
    is appended to `skipped` when given.
    """

    def prep(funcs: dict[str, str]) -> dict[str, list[str]]:
        tokens: dict[str, list[str]] = {}
        for k, s in funcs.items():
            if _statements(s, k) < MIN_STATEMENTS:
                continue
            try:
                tokens[k] = _TOKEN.findall(normalize(s))
            # Agent-written code can nest deeper than the visitor recurses (a 600-term sum), and
            # Python 3.11's unparser cannot write back some valid f-strings (a non-printable
            # character in an expression part raises ValueError).
            except (RecursionError, ValueError) as err:
                _log(function=k, error=f"{type(err).__name__}: {err}")
                if skipped is not None:
                    skipped.append(k)
        return tokens

    old = prep(existing)
    out: list[tuple[str, str, float]] = []
    for nid, a in prep(new).items():
        for eid, b in old.items():
            # real_quick_ratio()'s bound, from the two lengths: no matcher is built below it, as
            # building one indexes every token of b.
            if 2.0 * min(len(a), len(b)) / (len(a) + len(b)) < threshold:
                continue
            m = difflib.SequenceMatcher(None, a, b, autojunk=False)
            # The next, tighter upper bound of ratio().
            if m.quick_ratio() < threshold:
                continue
            r = m.ratio()
            if r >= threshold:
                out.append((nid, eid, round(r, 3)))
    return sorted(out, key=lambda t: (-t[2], t[0], t[1]))


def _log(**fields: str) -> None:
    print(json.dumps(fields, sort_keys=True), file=sys.stderr, flush=True)
