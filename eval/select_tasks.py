import argparse
import json
import random
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from eval.golden_reuse import GitError, PatchError, ensure_clone, golden_reuse

DATASET = "princeton-nlp/SWE-bench_Verified"
REVISION = "c104f840cc67f8b6eec6f759ebc8b2693d585d4a"
LIMIT_BYTES = 20 * 1024**3
_GB = 1024**3
_ROW_FIELDS = ("instance_id", "repo", "base_commit", "patch")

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
    n: int,
    seed: int,
    repos_dir: Path,
    golden_dir: Path,
    limit_bytes: int = LIMIT_BYTES,
) -> dict[str, Any]:
    """Walk `rows` in a seeded shuffle of their sorted ids; keep the first `n` with a reuse set.

    A task's result is cached in `golden_dir/<instance_id>.json`, so a rerun skips finished
    tasks. The walk stops when `n` tasks are kept, when a clone fails (that repo is named in
    `stopped_reason`; nothing is cached for the task) or when `repos_dir` passes `limit_bytes`.
    Returns the content of data/tasks.json.
    """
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
        if len(kept) >= n:
            break
        row, cached = by_id[iid], golden_dir / f"{iid}.json"
        start, hit = time.monotonic(), cached.exists()
        if hit:
            result = json.loads(cached.read_text(encoding="utf-8"))
        else:
            if dir_bytes(repos_dir) > limit_bytes:
                stopped = over
                break
            try:
                clone = ensure_clone(row["repo"], repos_dir)
            except GitError as err:
                _log(instance_id=iid, repo=row["repo"], outcome="clone failed", error=str(err))
                stopped = f"clone failed: {row['repo']}"
                break
            result = _compute(row, clone)
            cached.write_text(json.dumps(result, indent=1, sort_keys=True), encoding="utf-8")
        examined += 1
        if result["outcome"] == "kept":
            kept.append({k: v for k, v in result.items() if k != "outcome"})
        else:
            skipped[result["outcome"]] += 1
        _log(
            instance_id=iid,
            repo=row["repo"],
            outcome=result["outcome"],
            seconds=round(time.monotonic() - start, 2),
            cached=hit,
        )
        if len(kept) < n and dir_bytes(repos_dir) > limit_bytes:
            stopped = over
            break
    if len(kept) >= n:
        stopped = f"found {n}"
    elif not stopped:
        stopped = f"exhausted {len(ids)} tasks"
    return {
        "dataset": DATASET,
        "revision": REVISION,
        "seed": seed,
        "examined": examined,
        "stopped_reason": stopped,
        "skipped": dict(sorted(skipped.items())),
        "tasks": kept,
    }


def _compute(row: Row, clone: Path) -> dict[str, Any]:
    base = {k: row[k] for k in ("instance_id", "repo", "base_commit")}
    empty: dict[str, list[str]] = {"reuse": [], "reuse_strict": [], "new_functions": []}
    try:
        gold = golden_reuse(clone, row["base_commit"], row["patch"])
    except PatchError:
        return {**base, **empty, "outcome": "patch does not apply"}
    except GitError:
        return {**base, **empty, "outcome": "git error"}
    sets = {k: sorted(v) for k, v in asdict(gold).items() if k != "skipped"}
    return {**base, **sets, "outcome": "kept" if gold.reuse else "empty reuse set"}


def main(argv: list[str] | None = None, loader: Callable[[], list[Row]] = load_rows) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("data/tasks.json"))
    ap.add_argument("--repos", type=Path, default=Path(".cache/repos"))
    ap.add_argument("--golden", type=Path, default=Path(".cache/golden"))
    args = ap.parse_args(argv)
    out = select_tasks(loader(), args.n, args.seed, args.repos, args.golden)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    _log(event="saved", out=str(args.out), kept=len(out["tasks"]), stopped=out["stopped_reason"])


if __name__ == "__main__":
    main()
