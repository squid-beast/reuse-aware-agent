import argparse
import hashlib
import json
import os
import random
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from eval.golden_reuse import EXTRACTOR_VERSION, GitError, PatchError, ensure_clone, golden_reuse

DATASET = "princeton-nlp/SWE-bench_Verified"
REVISION = "c104f840cc67f8b6eec6f759ebc8b2693d585d4a"
# The rows the harness grades with (ADR 0003): swebench 5.0.2 builds each test spec from their
# image, eval_script, log_parser and eval_type, which the pinned rows lack.
HARNESS_DATASET = "SWE-bench/SWE-bench_Verified"
HARNESS_REVISION = "78f471bf655a3137b2e8a75af1501690ec009ec3"
LIMIT_BYTES = 20 * 1024**3
_GB = 1024**3
_ROW_FIELDS = ("instance_id", "repo", "base_commit", "patch")
# The extractor's fields of a kept task in data/tasks.json, in this order whether it was
# computed or read from the cache; the audit's golden, golden_strict and audited follow.
_TASK_FIELDS = (
    "instance_id",
    "repo",
    "base_commit",
    "reuse",
    "reuse_strict",
    "reuse_unfiltered",
    "new_functions",
)

Row = dict[str, Any]


def load_rows() -> list[Row]:
    """Return the pinned SWE-bench Verified rows (split test), keeping only the fields needed."""
    from datasets import load_dataset  # heavy import; unit tests pass their own loader

    data = load_dataset(DATASET, split="test", revision=REVISION)
    return [{k: row[k] for k in _ROW_FIELDS} for row in data]


def dir_bytes(path: Path) -> int:
    """Return the summed size of the files under `path`, 0 if it does not exist."""
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) if path.exists() else 0


def _log(**fields: Any) -> None:
    print(json.dumps(fields, sort_keys=True), file=sys.stderr, flush=True)


def select_tasks(
    rows: Iterable[Row],
    n: int | None,
    seed: int,
    repos_dir: Path,
    golden_dir: Path,
    audit: Path,
    limit_bytes: int = LIMIT_BYTES,
) -> dict[str, Any]:
    """Walk `rows` in a seeded shuffle of their sorted ids; keep the first `n` with a golden set.

    With `n` None, every task with a golden set is kept (round 2's candidates).

    A task's result, with the files golden_reuse skipped, is cached in
    `golden_dir/<instance_id>.json` with the extractor version and the dataset revision; a
    rerun reuses an entry only when both match. A patch that golden_reuse rejects (PatchError)
    is a cached skip (`patch error`). The audit file `audit` applies after the cache, which
    keeps the extractor's output: a task's golden set is its reuse set minus the names the
    audit removes for it, golden_strict is reuse_strict minus them, and a task whose golden set
    is empty is skipped (`empty after audit`). A kept task the audit does not list has
    `audited` false. Raises FileNotFoundError, before any task, when `audit` is missing. The
    walk stops when `n` tasks are kept, when a clone or another git command fails or any git
    command times out or is killed (`stopped_reason` names the repo or the task; nothing is
    cached for the task, so a rerun retries it) or when a task that is not cached is next and
    `repos_dir` has passed `limit_bytes`. Returns the content of data/tasks.json.
    """
    audit_bytes = audit.read_bytes()
    reviewed = json.loads(audit_bytes)["tasks"]
    by_id = {r["instance_id"]: r for r in rows}
    ids = sorted(by_id)
    random.Random(seed).shuffle(ids)
    golden_dir.mkdir(parents=True, exist_ok=True)
    over = f"cache over {limit_bytes / _GB:g} GB"
    kept: list[dict[str, Any]] = []
    skipped: Counter[str] = Counter()
    examined = 0
    stopped = ""
    for iid in ids:
        if n is not None and len(kept) >= n:
            break
        row, cached = by_id[iid], golden_dir / f"{iid}.json"
        start, result = time.monotonic(), _read_cache(cached)
        hit = result is not None
        if result is None:
            if dir_bytes(repos_dir) > limit_bytes:
                stopped = over
                break
            try:
                clone = ensure_clone(row["repo"], repos_dir)
            except GitError as err:
                _log(instance_id=iid, repo=row["repo"], outcome="clone failed", error=str(err))
                stopped = f"clone failed: {row['repo']}"
                break
            try:
                result = _compute(row, clone)
            except GitError as err:
                # Possibly transient (network, disk), so stop rather than skip: a passing
                # failure must never change which tasks are kept, and a rerun retries this one.
                _log(instance_id=iid, repo=row["repo"], outcome="git failed", error=str(err))
                stopped = f"git failed: {iid}"
                break
            _write_atomic(cached, json.dumps(result, indent=1, sort_keys=True))
        examined += 1
        outcome = result["outcome"]
        if outcome == "kept":
            # After the cache, so a change to the audit never forces a recomputation.
            entry = reviewed.get(iid, {"audited": False, "remove": {}})
            remove = set(entry["remove"])
            golden = sorted(set(result["reuse"]) - remove)
            if golden:
                task = {k: result[k] for k in _TASK_FIELDS}
                task.update(
                    golden=golden,
                    golden_strict=sorted(set(result["reuse_strict"]) - remove),
                    audited=entry["audited"],
                )
                kept.append(task)
            else:
                outcome = "empty after audit"
        if outcome != "kept":
            skipped[outcome] += 1
        _log(
            instance_id=iid,
            repo=row["repo"],
            outcome=outcome,
            skipped=len(result["skipped"]),
            seconds=round(time.monotonic() - start, 2),
            cached=hit,
            **({"error": result["error"]} if "error" in result else {}),
        )
    if n is not None and len(kept) >= n:
        stopped = f"found {n}"
    elif not stopped:
        stopped = f"exhausted {len(ids)} tasks"
    return {
        "dataset": DATASET,
        "revision": REVISION,
        "extractor_version": EXTRACTOR_VERSION,
        "audit_file": str(audit),
        "audit_sha256": hashlib.sha256(audit_bytes).hexdigest(),
        "seed": seed,
        "examined": examined,
        "stopped_reason": stopped,
        "skipped": dict(sorted(skipped.items())),
        "tasks": kept,
    }


def _compute(row: Row, clone: Path) -> dict[str, Any]:
    # A GitError is left to the caller, which stops the walk.
    base = {k: row[k] for k in ("instance_id", "repo", "base_commit")}
    stamp = {"extractor_version": EXTRACTOR_VERSION, "revision": REVISION}
    try:
        gold = golden_reuse(clone, row["base_commit"], row["patch"])
    except PatchError as err:
        # The patch itself is at fault, so every run fails the same way: a skip worth caching.
        fields = ("reuse", "reuse_strict", "reuse_unfiltered", "new_functions", "skipped")
        empty = {k: [] for k in fields}
        return {**base, **empty, **stamp, "outcome": "patch error", "error": str(err)}
    # skipped (the files left out, with the reason) stays in the cache, out of data/tasks.json.
    sets = {k: sorted(v) for k, v in asdict(gold).items()}
    return {**base, **sets, **stamp, "outcome": "kept" if gold.reuse else "empty reuse set"}


def _read_cache(path: Path) -> dict[str, Any] | None:
    # An entry from another extractor version or dataset revision is stale: recompute it.
    if not path.exists():
        return None
    entry = json.loads(path.read_text(encoding="utf-8"))
    fresh = (
        entry.get("extractor_version") == EXTRACTOR_VERSION and entry.get("revision") == REVISION
    )
    return entry if fresh else None


def _write_atomic(path: Path, text: str) -> None:
    # Write beside the target, then rename over it: a crash mid-write never leaves a truncated
    # entry that a rerun would trust.
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def main(argv: list[str] | None = None, loader: Callable[[], list[Row]] = load_rows) -> None:
    ap = argparse.ArgumentParser(
        description="Select SWE-bench Verified tasks with a golden reuse set."
    )
    size = ap.add_mutually_exclusive_group()
    size.add_argument("--n", type=int, default=30)
    size.add_argument(
        "--all",
        action="store_true",
        help="walk every task and keep each one with a golden set; each must be audited",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("data/tasks.json"))
    ap.add_argument("--repos", type=Path, default=Path(".cache/repos"))
    ap.add_argument("--golden", type=Path, default=Path(".cache/golden"))
    ap.add_argument("--audit", type=Path, default=Path("data/golden_audit.json"))
    args = ap.parse_args(argv)
    n = None if args.all else args.n
    out = select_tasks(loader(), n, args.seed, args.repos, args.golden, args.audit)
    kept, stopped = len(out["tasks"]), out["stopped_reason"]
    if not (stopped.startswith("exhausted") if args.all else stopped == f"found {args.n}"):
        # A partial list must never replace a complete one; a rerun resumes from the cache.
        _log(event="not saved", out=str(args.out), kept=kept, stopped=stopped)
        want = "all" if args.all else args.n
        sys.exit(f"stopped with {kept} of {want} tasks ({stopped}); {args.out} not written")
    unaudited = [t["instance_id"] for t in out["tasks"] if not t["audited"]]
    if args.all and unaudited:
        # Round 2 takes only audited golden sets (docs/test-cases.md, "Round 2").
        _log(event="not saved", out=str(args.out), kept=kept, unaudited=unaudited)
        sys.exit(f"{len(unaudited)} kept tasks are not in {args.audit}; {args.out} not written")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    _write_atomic(args.out, json.dumps(out, indent=1) + "\n")
    _log(event="saved", out=str(args.out), kept=kept, stopped=stopped)


if __name__ == "__main__":
    main()
