"""Round 2's lists (docs/test-cases.md, "Round 2, pre-registered before any run").

`make round2-blocks` reads the candidates (data/round2/candidates.json) and writes two blocks to
data/round2/blocks/: embeddings.json, the v1 embedding list of five built as `make blocks`
builds it, and examples.json, for examples-r2, one call to each listed function from the
repository at the base commit (`usage_examples`). Needs GitHub, Hugging Face and the
`embeddings` group; function vectors are cached in .cache/emb, as for `make blocks`.

`make round2-datasets` (`--datasets-only`) writes each variant's dataset from those blocks and
the pinned rows, and the harness rows, to data/datasets/round2/, with no clone and no model, as
`make datasets` does for v1.
"""

import argparse
import ast
import copy
import importlib.util
import json
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from data.make_dataset import (
    K,
    Row,
    _entry,
    _load_encoder,
    _log,
    _task_rows,
    load_full_rows,
    load_harness_rows,
    reuse_block,
    with_reuse_block,
    write_subset,
)
from eval.golden_reuse import (
    _BUILTINS,
    _GENERIC,
    _OWN_RECEIVERS,
    PARSE_ERRORS,
    Func,
    _external_names,
    _imported_names,
    _local_names,
    _receiver,
    ensure_clone,
    worktree,
)
from index.build_index import build_index, indexed_files, py_files, regular_file
from index.retrieve import MODEL, REVISION, EmbeddingRetriever, Encoder

EXAMPLE_RULE = (
    "The first call in the indexed files, in path order and then source order, that calls the "
    "function. When the indexed files define its name once: a call of that name that reuse "
    "recall's filters keep. Otherwise only a call in the function's own file: a bare f() for a "
    "module-level function, a bare f() inside the function that defines a nested one, and "
    "self.f() or cls.f() inside its class, or C.f() for a module-level class C, for a method."
)

Example = dict[str, Any]

# Round 2's variants (docs/test-cases.md, "Round 2"): each one's issue is the pinned row's,
# followed by the variant's block, and nothing else changes.
VARIANTS = ("baseline-r2", "embeddings-r2", "examples-r2", "search-r2")
# search-r2's block, the one sentence naming the command integrations/round2.py answers.
SEARCH_SENTENCE = (
    "To find existing functions that may help (reuse them if they fit), run "
    "`find_existing <words>` as a command on its own: it prints the 5 functions of this "
    "repository that best match the words."
)


def examples_block(funcs: list[Func], examples: list[Example | None]) -> str:
    """Return reuse_block's list with each function's call, when it has one, below its line.

    A call on one line follows `Called in <path>:<line>:` in backticks; a longer one comes on
    the lines after it as its file has it, each indented by 4 spaces.
    """
    lines = reuse_block(funcs).split("\n")
    if len(lines) != len(funcs) + 1:
        raise ValueError("a listed function's line holds a line break")
    block = lines[:1]
    for line, example in zip(lines[1:], examples, strict=True):
        block.append(line)
        if example is None:
            continue
        where = f"  Called in {example['path']}:{example['line']}:"
        call = example["call"].split("\n")
        block += (
            [f"{where} `{call[0]}`"] if len(call) == 1 else [where, *(f"    {c}" for c in call)]
        )
    return "\n".join(block)


def variant_row(
    variant: str, pinned: Row, funcs: list[Func], examples: list[Example | None]
) -> Row:
    """Return a task's row in `variant`'s dataset: a copy of its `pinned` row whose issue is
    followed by the variant's block. `funcs` is its embedding list, `examples` their calls."""
    if variant == "baseline-r2":
        return copy.deepcopy(pinned)
    if variant == "embeddings-r2":
        # v1's list, as make datasets writes it.
        return with_reuse_block(pinned, funcs)
    if variant == "examples-r2":
        block = examples_block(funcs, examples)
    elif variant == "search-r2":
        block = SEARCH_SENTENCE
    else:
        raise ValueError(f"variant {variant!r} is not one of {list(VARIANTS)}")
    row = copy.deepcopy(pinned)
    row["problem_statement"] = pinned["problem_statement"] + "\n\n" + block
    return row


def committed_lists(
    blocks_dir: Path, ids: list[str]
) -> tuple[list[list[Func]], list[list[Example | None]]]:
    """Return each task's embedding list and its functions' calls, in the order of `ids`.

    From the blocks `make round2-blocks` saved in `blocks_dir`. Raises ValueError when a block
    does not list exactly `ids`, in order, or an examples entry names other functions than the
    list's.
    """
    emb, ex = (
        json.loads((blocks_dir / f"{name}.json").read_text(encoding="utf-8"))
        for name in ("embeddings", "examples")
    )
    for name, block in (("embeddings", emb), ("examples", ex)):
        if [t["instance_id"] for t in block["tasks"]] != ids:
            raise ValueError(f"{blocks_dir / name}.json does not list the tasks, in their order")
    lists = [[Func(**f) for f in t["functions"]] for t in emb["tasks"]]
    for funcs, entry in zip(lists, ex["tasks"], strict=True):
        if [(f["qualname"], f["path"]) for f in entry["functions"]] != [
            (f.qualname, f.path) for f in funcs
        ]:
            raise ValueError(f"{entry['instance_id']}: examples.json does not follow its list")
    return lists, [[f["example"] for f in t["functions"]] for t in ex["tasks"]]


def write_datasets(rows: list[Row], harness: list[Row], blocks_dir: Path, out_dir: Path) -> None:
    """Write out_dir/<variant>/test.parquet for each of VARIANTS, and out_dir/harness/.

    `rows` and `harness` hold each candidate's pinned and harness row, in candidate order; the
    lists and calls come from `blocks_dir` (committed_lists, which raises before anything is
    written).
    """
    lists, calls = committed_lists(blocks_dir, [row["instance_id"] for row in rows])
    for variant in VARIANTS:
        records = [
            variant_row(variant, row, funcs, examples)
            for row, funcs, examples in zip(rows, lists, calls, strict=True)
        ]
        write_subset(records, out_dir / variant)
    write_subset(harness, out_dir / "harness")


@dataclass(frozen=True)
class _Call:
    name: str
    # None for f(); for x.f() the receiver as golden_reuse reads it: "x", "super()", or "".
    receiver: str | None
    # The qualnames of the innermost class and function around the call, as Func.qualname
    # writes them.
    cls: str | None
    fn: str | None
    # Whether reuse recall's filters keep the call (golden_reuse._kept).
    counts: bool
    node: ast.Call


def usage_examples(tree: Path, listed: list[Func], index: list[Func]) -> list[Example | None]:
    """Return one call to each of `listed` in the indexed files of `tree`, or None for none.

    `index` is the tree's index (build_index), which says how many functions share a name. The
    call is the first, in path order and then source order, that EXAMPLE_RULE accepts; each
    example gives its file, its line and its source. A file that is not regular, does not
    decode or does not parse is skipped, as build_index skips it.
    """
    root = tree.resolve()
    defined = Counter(f.name for f in index)
    found: list[Example | None] = [None] * len(listed)
    paths = [p for p in indexed_files(root) if regular_file(root, p)]
    # The repo's own top-level names, as golden_reuse reads them for its filters.
    local = _local_names(py_files(root))
    for path in paths:
        if all(found):
            break
        try:
            source = importlib.util.decode_source((root / path).read_bytes())
            calls = _file_calls(ast.parse(source, filename=path), local)
        except PARSE_ERRORS:
            continue
        for i, f in enumerate(listed):
            if found[i] is None:
                unique = defined[f.name] == 1
                call = next((c for c in calls if _calls_it(f, unique, path, c)), None)
                if call is not None:
                    text = ast.get_source_segment(source, call.node) or ast.unparse(call.node)
                    found[i] = {"path": path, "line": call.node.lineno, "call": text}
    return found


def _calls_it(f: Func, unique: bool, path: str, call: _Call) -> bool:
    # Whether `call`, in the file `path`, calls `f` under EXAMPLE_RULE.
    if call.name != f.name:
        return False
    if unique:
        return call.counts
    if path != f.path:
        return False
    owner = f.qualname.rpartition(".")[0]
    if not owner:
        return call.receiver is None
    if owner.endswith(".<locals>"):
        outer = owner.removesuffix(".<locals>")
        inside = call.fn is not None and (call.fn == outer or call.fn.startswith(owner + "."))
        return call.receiver is None and inside
    # A receiver is a bare name, so C.f() can only name a module-level class.
    own = call.receiver in ("self", "cls") and call.cls == owner
    return own or call.receiver == owner


def _file_calls(tree: ast.Module, local: set[str]) -> list[_Call]:
    # Every named call of `tree` with its scope, in source order. Iterative: an expression can
    # nest deeper than the recursion limit.
    external = _external_names(tree, local)
    own = _OWN_RECEIVERS | (_imported_names(tree) - external)
    found: list[_Call] = []
    stack: list[tuple[ast.AST, str | None, str | None, str]] = [(tree, None, None, "")]
    while stack:
        node, cls, fn, prefix = stack.pop()
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                qualname = prefix + child.name
                stack.append((child, qualname, fn, qualname + "."))
                continue
            if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef):
                qualname = prefix + child.name
                stack.append((child, cls, qualname, qualname + ".<locals>."))
                continue
            if isinstance(child, ast.Call) and (named := _named(child.func)) is not None:
                name, root, recv = named
                # golden_reuse._kept's filters, call by call.
                counts = (
                    not (recv is None and name in _BUILTINS)
                    and root not in external
                    and not (name.startswith("__") and name.endswith("__"))
                    and (recv is None or name not in _GENERIC or recv in own)
                )
                found.append(_Call(name, recv, cls, fn, counts, child))
            stack.append((child, cls, fn, prefix))
    # By the called name's position, as golden_reuse orders calls: x.f().g() lists f, then g.
    return sorted(found, key=lambda c: (c.node.func.end_lineno, c.node.func.end_col_offset))


def _named(func: ast.expr) -> tuple[str, str | None, str | None] | None:
    # (name, root, receiver) as golden_reuse._calls reads a call; None for f()() or x[0]().
    if isinstance(func, ast.Name):
        return func.id, func.id, None
    if isinstance(func, ast.Attribute):
        root = func.value
        while isinstance(root, ast.Attribute):
            root = root.value
        return func.attr, root.id if isinstance(root, ast.Name) else None, _receiver(func.value)
    return None


def build(
    tasks: list[dict[str, Any]], rows: list[Row], repos: Path, encoder: Encoder, emb_cache: Path
) -> dict[str, dict[str, Any]]:
    """Return round 2's embeddings and examples blocks for `tasks`.

    `rows` holds each task's pinned row, in the same order. Each task is indexed in a worktree
    of its clone under `repos` at its base_commit and ranked against its row's
    problem_statement, as build_blocks ranks it: embeddings holds the top K, best first, in
    build_blocks's format. examples holds, per task and in the list's order, each listed
    function's qualname and path and the call usage_examples finds for it, or None.
    """
    meta = {"model": MODEL, "revision": REVISION, "k": K}
    blocks: dict[str, dict[str, Any]] = {
        "embeddings": {"retriever": "embeddings", **meta, "tasks": []},
        "examples": {"from": "embeddings", **meta, "rule": EXAMPLE_RULE, "tasks": []},
    }
    for task, row in zip(tasks, rows, strict=True):
        start, iid = time.monotonic(), task["instance_id"]
        with worktree(ensure_clone(task["repo"], repos), task["base_commit"]) as tree:
            funcs = build_index(tree)
            ranked = EmbeddingRetriever(funcs, encoder, cache_dir=emb_cache)
            top = ranked.top_k(row["problem_statement"], K)
            examples = usage_examples(tree, top, funcs)
        blocks["embeddings"]["tasks"].append(_entry(iid, top, set(task["golden"])))
        shown = [
            {"qualname": f.qualname, "path": f.path, "example": e}
            for f, e in zip(top, examples, strict=True)
        ]
        blocks["examples"]["tasks"].append({"instance_id": iid, "functions": shown})
        _log(
            instance_id=iid,
            functions=len(funcs),
            examples=sum(e is not None for e in examples),
            seconds=round(time.monotonic() - start, 2),
        )
    return blocks


def main(
    argv: list[str] | None = None,
    loader: Callable[[], list[Row]] = load_full_rows,
    make_encoder: Callable[[], Encoder] = _load_encoder,
    harness_loader: Callable[[], list[Row]] = load_harness_rows,
) -> None:
    ap = argparse.ArgumentParser(description="Build round 2's embedding list and usage examples.")
    ap.add_argument("--tasks", type=Path, default=Path("data/round2/candidates.json"))
    ap.add_argument("--blocks", type=Path, default=Path("data/round2/blocks"))
    ap.add_argument("--repos", type=Path, default=Path(".cache/repos"))
    ap.add_argument("--emb-cache", type=Path, default=Path(".cache/emb"))
    ap.add_argument("--out", type=Path, default=Path("data/datasets/round2"))
    # The host that runs the agent writes the datasets only, from the committed blocks, so its
    # numerics cannot change a list.
    ap.add_argument(
        "--datasets-only",
        action="store_true",
        help="write round 2's datasets and harness rows from the saved blocks, no clone, no model",
    )
    args = ap.parse_args(argv)
    tasks = json.loads(args.tasks.read_text(encoding="utf-8"))["tasks"]
    rows = _task_rows(tasks, loader())
    # Round 2 grades every task on these rows (ADR 0003): a task without one stops here.
    harness = _task_rows(tasks, harness_loader(), "harness")
    if args.datasets_only:
        write_datasets(rows, harness, args.blocks, args.out)
        _log(event="saved", datasets=str(args.out), tasks=len(tasks))
        return
    blocks = build(tasks, rows, args.repos, make_encoder(), args.emb_cache)
    # Only after every task: a failed run leaves the saved blocks as they were.
    args.blocks.mkdir(parents=True, exist_ok=True)
    for name, block in blocks.items():
        text = json.dumps(block, indent=1, sort_keys=True) + "\n"
        (args.blocks / f"{name}.json").write_text(text, encoding="utf-8")
    _log(event="saved", blocks=str(args.blocks), tasks=len(tasks))


if __name__ == "__main__":
    main()
