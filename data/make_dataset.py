import argparse
import copy
import json
import random
import re
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import sklearn

from eval.golden_reuse import SOURCE_DIRS, Func, added_lines, ensure_clone, removed_lines, worktree
from eval.select_tasks import DATASET, HARNESS_DATASET, HARNESS_REVISION
from eval.select_tasks import REVISION as DATASET_REVISION
from index.build_index import build_index
from index.retrieve import (
    MODEL,
    REVISION,
    EmbeddingRetriever,
    Encoder,
    SentenceTransformerEncoder,
    TfidfRetriever,
)

BLOCK_HEADER = "Existing functions that may help (reuse them if they fit):"
K = 5
RETRIEVERS = ("tfidf", "embeddings")
# Lists built from the saved embeddings list (PR 8): E05's planted list and the oracle list.
DERIVED = ("planted", "oracle")
# E05: the first PLANTED_TASKS tasks keep the embedding list's top KEEP and get PLANTED functions
# that do not fit in places KEEP + 1 to K, drawn with a seed per task.
PLANTED_TASKS = 10
KEEP = 3
PLANTED = 2
SEED = 0
# The settings of TfidfRetriever (index/retrieve.py), which fits a new vectorizer per task.
TFIDF_MODEL = f"scikit-learn {sklearn.__version__} TfidfVectorizer(sublinear_tf=True)"

Row = dict[str, Any]


def module_path(path: str) -> str:
    """Return the dotted module of a repo-relative `.py` path.

    A leading `src/` or `lib/` is dropped and `pkg/__init__.py` gives `pkg`.
    """
    parts = path.removesuffix(".py").split("/")
    if len(parts) > 1 and parts[0] in SOURCE_DIRS:
        parts = parts[1:]
    if parts[-1] == "__init__" and len(parts) > 1:
        parts = parts[:-1]
    return ".".join(parts)


def _first_line(doc: str) -> str:
    return next((line.strip() for line in doc.splitlines() if line.strip()), "")


def reuse_block(funcs: list[Func]) -> str:
    """Return the header and one line per function, in the given (rank) order."""
    if not funcs:
        raise ValueError("reuse block needs at least one function")
    lines = [BLOCK_HEADER]
    for f in funcs:
        line = f"- `{module_path(f.path)}.{f.qualname}{f.signature[len(f.name) :]}`"
        if summary := _first_line(f.doc):
            line += f": {summary}"
        lines.append(line)
    return "\n".join(lines)


def with_reuse_block(record: dict, funcs: list[Func]) -> dict:
    """Return a deep copy of `record` whose problem_statement ends with the reuse block."""
    new = copy.deepcopy(record)
    new["problem_statement"] = record["problem_statement"] + "\n\n" + reuse_block(funcs)
    return new


def write_subset(records: list[dict], out_dir: Path) -> None:
    """Write `out_dir/test.parquet`, one row per record, for `--subset <out_dir> --split test`.

    mini-swe-agent calls `datasets.load_dataset(path, split=split)` on the subset path
    (src/minisweagent/run/benchmarks/swebench.py lines 224 and 226 at v2.4.6), and `datasets`
    reads a folder holding `test.parquet` as its `test` split. Parquet and not JSONL, because
    pyarrow's JSON reader turns ISO-8601 strings such as `created_at` into timestamps and drops
    the UTC `Z`; parquet keeps the Arrow string types written here.
    """
    if not records:
        raise ValueError("no records to write")
    out_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(records), out_dir / "test.parquet")


def load_full_rows() -> list[Row]:
    """Return every row of the pinned SWE-bench Verified test split, with all its fields."""
    from datasets import load_dataset  # heavy import; unit tests pass their own loader

    return [dict(row) for row in load_dataset(DATASET, split="test", revision=DATASET_REVISION)]


def load_harness_rows() -> list[Row]:
    """Return every row of the harness's SWE-bench Verified test split (ADR 0003), all fields."""
    from datasets import load_dataset  # heavy import; unit tests pass their own loader

    data = load_dataset(HARNESS_DATASET, split="test", revision=HARNESS_REVISION)
    return [dict(row) for row in data]


def build_blocks(
    tasks: list[dict[str, Any]], rows: list[Row], repos: Path, encoder: Encoder, emb_cache: Path
) -> dict[str, dict[str, Any]]:
    """Return the tfidf and embeddings blocks: per task, the top K functions, best first.

    `rows` holds the pinned row of each task, in the same order. A task is indexed in a
    worktree of its clone under `repos` at its base_commit and queried with its row's
    problem_statement; function vectors are cached in `emb_cache`. A shown function keeps the
    first line of its docstring, and golden_hits lists, sorted, the shown names that are in the
    task's golden set.
    """
    blocks: dict[str, dict[str, Any]] = {
        "tfidf": {"retriever": "tfidf", "model": TFIDF_MODEL, "k": K, "tasks": []},
        "embeddings": {
            "retriever": "embeddings",
            "model": MODEL,
            "revision": REVISION,
            "k": K,
            "tasks": [],
        },
    }
    for task, row in zip(tasks, rows, strict=True):
        start = time.monotonic()
        with worktree(ensure_clone(task["repo"], repos), task["base_commit"]) as tree:
            funcs = build_index(tree)
        query = row["problem_statement"]
        shown = {
            "tfidf": TfidfRetriever(funcs).top_k(query, K),
            "embeddings": EmbeddingRetriever(funcs, encoder, cache_dir=emb_cache).top_k(query, K),
        }
        hits = {}
        for name, top in shown.items():
            hits[name] = sorted(set(task["golden"]) & {f.name for f in top})
            blocks[name]["tasks"].append(
                {
                    "instance_id": task["instance_id"],
                    "functions": [{**asdict(f), "doc": _first_line(f.doc)} for f in top],
                    "golden_hits": hits[name],
                }
            )
        _log(
            instance_id=task["instance_id"],
            functions=len(funcs),
            golden_hits=hits,
            seconds=round(time.monotonic() - start, 2),
        )
    return blocks


def plant(
    funcs: list[Func], scores: Sequence[float], golden: set[str], patch: str, rng: random.Random
) -> list[Func]:
    """Return PLANTED functions of `funcs` that do not fit the task, drawn with `rng` (E05).

    A candidate lies in the bottom decile of `scores` (each function's similarity to the issue,
    ties by path and line), has a name that one function of `funcs` defines, is not in `golden`
    and never occurs in the human `patch` (so the patch calls it nowhere), and sits in a file the
    patch does not edit. Raises ValueError when fewer than PLANTED are left.
    """
    defined = Counter(f.name for f in funcs)
    edited = added_lines(patch).keys() | removed_lines(patch).keys()
    named = golden | set(re.findall(r"\w+", patch))
    order = sorted(range(len(funcs)), key=lambda i: (scores[i], funcs[i].path, funcs[i].line))
    pool = [
        f
        for f in (funcs[i] for i in sorted(order[: max(1, len(funcs) // 10)]))
        if defined[f.name] == 1 and f.name not in named and f.path not in edited
    ]
    if len(pool) < PLANTED:
        raise ValueError(f"{len(pool)} functions to plant, fewer than {PLANTED}")
    return rng.sample(pool, PLANTED)


def oracle(
    funcs: list[Func], scores: Sequence[float], golden: set[str], patch: str, shown: list[Func]
) -> tuple[list[Func], list[str]]:
    """Return the oracle list for a task, and the golden names no function of `funcs` defines.

    Each golden name gets one definition: one in a file the human `patch` edits if there is
    one, else the one most similar to the issue (`scores`), ties by path and line. The K most
    similar of those come first, then `shown` (the embedding list, best first) fills the list to
    K; the list is sorted by similarity, best first. Raises KeyError for a function of `shown`
    that `funcs` lacks: then the index is not the one the embedding list came from.
    """
    edited = added_lines(patch).keys() | removed_lines(patch).keys()
    where = {(f.path, f.line, f.qualname): i for i, f in enumerate(funcs)}

    def rank(i: int) -> tuple[float, str, int]:
        return (-scores[i], funcs[i].path, funcs[i].line)

    picks, unindexed = [], []
    for name in sorted(golden):
        if defs := [i for i, f in enumerate(funcs) if f.name == name]:
            picks.append(min(defs, key=lambda i: (funcs[i].path not in edited, *rank(i))))
        else:
            unindexed.append(name)
    picks = sorted(picks, key=rank)[:K]
    for f in shown:
        if (i := where[f.path, f.line, f.qualname]) not in picks and len(picks) < K:
            picks.append(i)
    return [funcs[i] for i in sorted(picks, key=rank)], unindexed


def build_derived(
    tasks: list[dict[str, Any]],
    rows: list[Row],
    repos: Path,
    encoder: Encoder,
    emb_cache: Path,
    embeddings: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Return the planted (E05) and oracle blocks, built from the saved `embeddings` block.

    Each task is indexed at its base_commit as in build_blocks, and scored against its row's
    problem_statement with the cached function vectors; `rows` holds each task's pinned row,
    whose `patch` is the human patch. planted: for the first PLANTED_TASKS tasks, the embedding
    list's top KEEP, then the PLANTED functions `plant` draws with random.Random(f"{SEED}:<id>"),
    whose names `planted` lists. oracle: for every task, `oracle`'s list, with the golden names
    it could not list in `golden_unindexed`.
    """
    meta = {"from": "embeddings", "model": MODEL, "revision": REVISION, "k": K}
    blocks: dict[str, dict[str, Any]] = {
        "planted": {"retriever": "planted", **meta, "keep": KEEP, "seed": SEED, "tasks": []},
        "oracle": {"retriever": "oracle", **meta, "tasks": []},
    }
    shown = {t["instance_id"]: [Func(**f) for f in t["functions"]] for t in embeddings["tasks"]}
    for n, (task, row) in enumerate(zip(tasks, rows, strict=True)):
        start, iid, golden = time.monotonic(), task["instance_id"], set(task["golden"])
        with worktree(ensure_clone(task["repo"], repos), task["base_commit"]) as tree:
            ranked = EmbeddingRetriever(build_index(tree), encoder, cache_dir=emb_cache)
        # ranked.funcs is the index in (path, line) order, as scores is.
        funcs, scores = ranked.funcs, ranked.scores(row["problem_statement"])
        listed, unindexed = oracle(funcs, scores, golden, row["patch"], shown[iid])
        entry = _entry(iid, listed, golden) | {"golden_unindexed": unindexed}
        blocks["oracle"]["tasks"].append(entry)
        if n < PLANTED_TASKS:
            drawn = plant(funcs, scores, golden, row["patch"], random.Random(f"{SEED}:{iid}"))
            entry = _entry(iid, shown[iid][:KEEP] + drawn, golden)
            blocks["planted"]["tasks"].append(entry | {"planted": [f.name for f in drawn]})
        _log(instance_id=iid, unindexed=unindexed, seconds=round(time.monotonic() - start, 2))
    return blocks


def _entry(iid: str, funcs: list[Func], golden: set[str]) -> dict[str, Any]:
    # A block's task entry, as build_blocks writes it.
    return {
        "instance_id": iid,
        "functions": [{**asdict(f), "doc": _first_line(f.doc)} for f in funcs],
        "golden_hits": sorted(golden & {f.name for f in funcs}),
    }


def write_datasets(rows: list[Row], blocks_dir: Path, out_dir: Path) -> None:
    """Write `out_dir/<variant>/test.parquet` for baseline and each list.

    baseline holds `rows` as they are; each list's variant appends the reuse block of the
    functions its saved block file in `blocks_dir` shows for the task: tfidf and embeddings
    always, planted and oracle when their block file exists. The planted list covers the first
    PLANTED_TASKS tasks, every other list every task. Raises ValueError, before anything is
    written, when a block file does not list those tasks of `rows`, in their order.
    """
    ids = [row["instance_id"] for row in rows]
    blocks = {}
    for name in (*RETRIEVERS, *DERIVED):
        path = blocks_dir / f"{name}.json"
        if name in DERIVED and not path.exists():
            continue
        blocks[name] = json.loads(path.read_text(encoding="utf-8"))
        want = ids[:PLANTED_TASKS] if name == "planted" else ids
        if [t["instance_id"] for t in blocks[name]["tasks"]] != want:
            raise ValueError(f"{path} does not list the tasks of the task file, in its order")
    write_subset(rows, out_dir / "baseline")
    for name, block in blocks.items():
        shown = ([Func(**f) for f in t["functions"]] for t in block["tasks"])
        records = [with_reuse_block(r, f) for r, f in zip(rows, shown, strict=False)]
        write_subset(records, out_dir / name)


def _task_rows(tasks: list[dict[str, Any]], rows: list[Row], kind: str = "pinned") -> list[Row]:
    # The row of each task, in task order; `kind` names the rows in an error.
    by_id = {row["instance_id"]: row for row in rows}
    if missing := [t["instance_id"] for t in tasks if t["instance_id"] not in by_id]:
        raise ValueError(f"task ids with no {kind} row: {', '.join(missing)}")
    picked = [by_id[t["instance_id"]] for t in tasks]
    for task, row in zip(tasks, picked, strict=True):
        # The index, and the grade, must be of the code the agent will get.
        if (row["repo"], row["base_commit"]) != (task["repo"], task["base_commit"]):
            raise ValueError(
                f"{task['instance_id']}: task and {kind} row differ in repo or base_commit"
            )
    return picked


def _log(**fields: Any) -> None:
    print(json.dumps(fields, sort_keys=True), file=sys.stderr, flush=True)


def _load_encoder() -> Encoder:
    return SentenceTransformerEncoder(MODEL, REVISION)


def main(
    argv: list[str] | None = None,
    loader: Callable[[], list[Row]] = load_full_rows,
    make_encoder: Callable[[], Encoder] = _load_encoder,
    harness_loader: Callable[[], list[Row]] = load_harness_rows,
) -> None:
    ap = argparse.ArgumentParser(
        description="Build the top-5 blocks, then the variant datasets and the harness rows."
    )
    ap.add_argument("--tasks", type=Path, default=Path("data/tasks.json"))
    ap.add_argument("--blocks", type=Path, default=Path("data/blocks"))
    ap.add_argument("--out", type=Path, default=Path("data/datasets"))
    ap.add_argument("--repos", type=Path, default=Path(".cache/repos"))
    ap.add_argument("--emb-cache", type=Path, default=Path(".cache/emb"))
    # The host that runs the agent has another machine's numerics, which could change a top 5:
    # it rebuilds the datasets from the committed blocks instead.
    ap.add_argument(
        "--datasets-only",
        action="store_true",
        help="rebuild the datasets from the saved blocks, with no clone and no model",
    )
    ap.add_argument(
        "--derived",
        action="store_true",
        help="build the planted (E05) and oracle lists from the saved embeddings list, not the "
        "tfidf and embeddings lists, then the datasets",
    )
    args = ap.parse_args(argv)
    if args.derived and args.datasets_only:
        ap.error("--derived builds blocks; --datasets-only builds none")
    tasks = json.loads(args.tasks.read_text(encoding="utf-8"))["tasks"]
    rows = _task_rows(tasks, loader())
    # Checked before any block or dataset is written, and kept whole: the grader passes this file
    # to the harness (ADR 0003).
    harness = _task_rows(tasks, harness_loader(), "harness")
    saved: dict[str, str] = {}
    if args.derived:
        embeddings = json.loads((args.blocks / "embeddings.json").read_text(encoding="utf-8"))
        blocks = build_derived(tasks, rows, args.repos, make_encoder(), args.emb_cache, embeddings)
    elif not args.datasets_only:
        blocks = build_blocks(tasks, rows, args.repos, make_encoder(), args.emb_cache)
    if not args.datasets_only:
        # Only after every task: a failed run leaves the saved blocks as they were.
        args.blocks.mkdir(parents=True, exist_ok=True)
        for name, block in blocks.items():
            text = json.dumps(block, indent=1, sort_keys=True) + "\n"
            (args.blocks / f"{name}.json").write_text(text, encoding="utf-8")
        saved["blocks"] = str(args.blocks)
    write_datasets(rows, args.blocks, args.out)
    write_subset(harness, args.out / "harness")
    _log(
        event="saved",
        datasets_only=args.datasets_only,
        **saved,
        datasets=str(args.out),
        tasks=len(rows),
    )


if __name__ == "__main__":
    main()
