"""Scope recall (E14): the golden functions each of a run's patches calls in the functions it
edits, one row per task in results/scope.csv.

`make scope [RUN=<id>]` reads the run's manifest.json and preds.json (committed), data/tasks.json
and a clone of each task repo (.cache/repos, from GitHub), so it needs no trajectory and runs on
any machine; without RUN it reads every run in results/reuse.csv. `make report` renders the rows
offline. A patch's library part is read as eval/metrics.py reads reuse recall, by
eval.golden_reuse.scope_reuse: no patch, or no library part, calls nothing (scope recall 0), and
a PatchError leaves the cells empty and names the error, as results/reuse.csv does.
"""

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any

from eval.golden_reuse import PatchError, added_lines, ensure_clone, removed_lines, scope_reuse
from eval.metrics import _library_patch, _one_line, _scrub, agent_patch, task_sha256

SCOPE_CSV = Path("results/scope.csv")
REUSE_CSV = Path("results/reuse.csv")
COLUMNS = (
    "run_id",
    "task_id",
    "variant",
    "golden_size",
    "scope_hits",
    "scope_recall",
    "called",
    "error",
)
# Golden names are joined with this; none holds it.
SEP = ";"


def scope_rows(run_dir: Path, tasks: Path, repos: Path) -> list[dict[str, Any]]:
    """Return one row per task of the final run in `run_dir`, in its task order.

    called lists the golden names the task's patch calls in its scope, scope_hits counts them
    and scope_recall is scope_hits / golden_size; None is an empty cell. error holds a
    PatchError, or "skipped N files" when scope_reuse could not read N files the library part
    changes, as in results/runs.csv. Raises ValueError for a run that is not final, a task entry
    other than the one it ran with, or an empty golden set.
    """
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    run_id = manifest["run_id"]
    if manifest["status"] != "final":
        raise ValueError(f"{run_id} is {manifest['status']}: only a final run has every patch")
    entries = {t["instance_id"]: t for t in json.loads(tasks.read_text(encoding="utf-8"))["tasks"]}
    instances = manifest["instances"]
    if changed := [
        i
        for i in instances
        if i not in entries or task_sha256(entries[i]) != manifest["task_sha256"].get(i)
    ]:
        raise ValueError(f"{run_id}: the entries of {changed} in {tasks} are not the ones it ran")
    rows = []
    for iid in instances:
        task = entries[iid]
        golden = set(task["golden"])
        if not golden:
            raise ValueError(f"{iid}: the golden set is empty")
        row = dict.fromkeys(COLUMNS) | {
            "run_id": run_id,
            "task_id": iid,
            "variant": manifest["variant"],
            "golden_size": len(golden),
            "error": "",
        }
        patch = agent_patch(run_dir, iid)
        hits: set[str] = set()
        if patch.strip():
            repo_dir = ensure_clone(task["repo"], repos)
            try:
                library = _library_patch(repo_dir, task["base_commit"], patch, iid)
                # Tests and scripts alone call nothing.
                result = (
                    scope_reuse(repo_dir, task["base_commit"], library, golden) if library else None
                )
            except PatchError as err:
                row["error"] = _scrub(_one_line(f"PatchError: {err}"), repo_dir)
                rows.append(row)
                continue
            if result is not None:
                hits = result.hits
                touched = added_lines(library).keys() | removed_lines(library).keys()
                if broken := [
                    s for s in result.skipped if any(s.startswith(f"{p} ") for p in touched)
                ]:
                    row["error"] = f"skipped {len(broken)} files"
        row |= {
            "scope_hits": len(hits),
            "scope_recall": len(hits) / len(golden),
            "called": SEP.join(sorted(hits)),
        }
        rows.append(row)
    return rows


def write(rows: list[dict[str, Any]], out: Path) -> None:
    """Put `rows` into `out`, replacing the rows of each run they hold.

    The file stays sorted by run_id, each run in task order, and is replaced whole, so a failed
    write leaves it as it was. Raises ValueError when its header is not COLUMNS.
    """
    old: list[dict[str, Any]] = []
    if out.exists():
        with out.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if tuple(reader.fieldnames or ()) != COLUMNS:
                raise ValueError(f"{out}: the header is not {','.join(COLUMNS)}")
            old = list(reader)
    new = {r["run_id"] for r in rows}
    kept = [r for r in old if r["run_id"] not in new]
    tmp = out.with_name(f"{out.name}.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(kept + rows, key=lambda r: r["run_id"]))
    os.replace(tmp, out)


def main(argv: list[str] | None = None) -> None:
    """CLI of `make scope`: write each run's rows, then print one JSON line per run."""
    ap = argparse.ArgumentParser(prog="python -m eval.scope", description=__doc__.split("\n")[0])
    ap.add_argument(
        "--run-dir", type=Path, action="append", help="default: every run in results/reuse.csv"
    )
    ap.add_argument("--tasks", type=Path, default=Path("data/tasks.json"))
    ap.add_argument("--repos", type=Path, default=Path(".cache/repos"))
    ap.add_argument("--out", type=Path, default=SCOPE_CSV)
    args = ap.parse_args(argv)
    if args.run_dir is None:
        with REUSE_CSV.open(newline="", encoding="utf-8") as f:
            args.run_dir = [
                Path("runs") / r for r in sorted({r["run_id"] for r in csv.DictReader(f)})
            ]
    for run_dir in args.run_dir:
        rows = scope_rows(run_dir, args.tasks, args.repos)
        write(rows, args.out)
        summary = {
            "run_id": run_dir.name,
            "rows": len(rows),
            "scope_hits": sum(r["scope_hits"] or 0 for r in rows),
            "errors": sum(bool(r["error"]) for r in rows),
        }
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
