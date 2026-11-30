"""List uptake: which functions of a list a run's patches call, one row per task in
results/lists.csv.

`make lists RUN=<id> [LIST=<list>]` reads the run's manifest.json and preds.json (committed), the
tasks file, the list's committed block (data/blocks/<list>.json) and a clone of each task repo
(.cache/repos, from GitHub), so it needs no trajectory and runs on any machine; `make report`
renders the rows offline. LIST defaults to the run's own variant. A baseline run saw no list: its
rows against a named list, for the tasks that list covers, are the control. A patch calls a listed
function when golden_reuse on the patch's library part, as eval/metrics.py reads reuse, holds the
function's name. eval/metrics.py and the modules it imports stay unchanged (owner question Q10 in
docs/runbook.md): this module only imports them.
"""

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any

from eval.golden_reuse import PatchError, ensure_clone, golden_reuse
from eval.metrics import _library_patch, agent_patch, task_sha256

LISTS_CSV = Path("results/lists.csv")
COLUMNS = (
    "run_id",
    "list",
    "task_id",
    "listed",
    "golden",
    "called",
    "planted",
    "planted_called",
    "error",
)
# Qualnames are joined with this; none holds it.
SEP = ";"


def uptake(
    run_dir: Path, list_name: str | None, tasks: Path, blocks: Path, repos: Path
) -> list[dict[str, str]]:
    """Return the rows of one run against one list, in the run's task order.

    Each row holds the listed qualnames in rank order, those whose name is in the task's golden
    set, those the patch calls, the planted ones (the block's `planted` names, E05) and those of
    them it calls; `error` holds a PatchError, with `called` and `planted_called` empty. Raises
    ValueError for a run that is not final, a baseline run without a list, a list run against
    another list than its own, a list run task the block leaves out, or a task entry other than
    the one the run ran with.
    """
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    run_id, variant = manifest["run_id"], manifest["variant"]
    if manifest["status"] != "final":
        raise ValueError(f"{run_id} is {manifest['status']}: only a final run has every patch")
    name = list_name or variant
    if name == "baseline":
        raise ValueError(f"{run_id} ran without a list: name one with --list")
    if variant not in ("baseline", name):
        raise ValueError(f"{run_id} saw the {variant} list, not {name}")
    shown = {
        t["instance_id"]: t
        for t in json.loads((blocks / f"{name}.json").read_text(encoding="utf-8"))["tasks"]
    }
    entries = {t["instance_id"]: t for t in json.loads(tasks.read_text(encoding="utf-8"))["tasks"]}
    instances = manifest["instances"]
    ids = [i for i in instances if i in shown] if variant == "baseline" else instances
    if missing := [i for i in ids if i not in shown]:
        raise ValueError(f"{blocks / f'{name}.json'} has no list for {missing}")
    if changed := [
        i
        for i in ids
        if i not in entries or task_sha256(entries[i]) != manifest["task_sha256"].get(i)
    ]:
        raise ValueError(f"{run_id}: the entries of {changed} in {tasks} are not the ones it ran")
    rows = []
    for iid in ids:
        task, funcs = entries[iid], shown[iid]["functions"]
        planted = set(shown[iid].get("planted", []))
        row = {
            "run_id": run_id,
            "list": name,
            "task_id": iid,
            "listed": _join(funcs),
            "golden": _join(f for f in funcs if f["name"] in task["golden"]),
            "planted": _join(f for f in funcs if f["name"] in planted),
            "called": "",
            "planted_called": "",
            "error": "",
        }
        try:
            calls = _calls(run_dir, iid, task, repos)
        except PatchError as err:
            row["error"] = " ".join(f"PatchError: {err}".split())
        else:
            row["called"] = _join(f for f in funcs if f["name"] in calls)
            row["planted_called"] = _join(f for f in funcs if f["name"] in calls & planted)
        rows.append(row)
    return rows


def write(rows: list[dict[str, str]], out: Path) -> None:
    """Put `rows` into `out`, replacing the rows of each (run_id, list) they hold.

    The file stays sorted by (run_id, list), each group in task order, and is replaced whole, so
    a failed write leaves it as it was. Raises ValueError when its header is not COLUMNS.
    """
    old: list[dict[str, str]] = []
    if out.exists():
        with out.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if tuple(reader.fieldnames or ()) != COLUMNS:
                raise ValueError(f"{out}: the header is not {','.join(COLUMNS)}")
            old = list(reader)
    new = {(r["run_id"], r["list"]) for r in rows}
    kept = [r for r in old if (r["run_id"], r["list"]) not in new]
    tmp = out.with_name(f"{out.name}.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(kept + rows, key=lambda r: (r["run_id"], r["list"])))
    os.replace(tmp, out)


def _calls(run_dir: Path, iid: str, task: dict[str, Any], repos: Path) -> set[str]:
    patch = agent_patch(run_dir, iid)
    if not patch.strip():
        return set()
    repo_dir = ensure_clone(task["repo"], repos)
    library = _library_patch(repo_dir, task["base_commit"], patch, iid)
    # Tests and scripts alone call nothing the list could hold.
    return golden_reuse(repo_dir, task["base_commit"], library).reuse if library else set()


def _join(funcs: Any) -> str:
    return SEP.join(f["qualname"] for f in funcs)


def main(argv: list[str] | None = None) -> None:
    """CLI of `make lists`: write one run's rows against one list, then print a JSON summary."""
    ap = argparse.ArgumentParser(prog="python -m eval.lists", description=__doc__.split("\n")[0])
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--list", dest="list_name", help="default: the run's own variant")
    ap.add_argument("--tasks", type=Path, default=Path("data/tasks.json"))
    ap.add_argument("--blocks", type=Path, default=Path("data/blocks"))
    ap.add_argument("--repos", type=Path, default=Path(".cache/repos"))
    ap.add_argument("--out", type=Path, default=LISTS_CSV)
    args = ap.parse_args(argv)
    rows = uptake(args.run_dir, args.list_name, args.tasks, args.blocks, args.repos)
    write(rows, args.out)
    summary = {
        "run_id": rows[0]["run_id"] if rows else args.run_dir.name,
        "list": rows[0]["list"] if rows else args.list_name,
        "rows": len(rows),
        "called": sum(len(r["called"].split(SEP)) for r in rows if r["called"]),
        "planted_called": sum(
            len(r["planted_called"].split(SEP)) for r in rows if r["planted_called"]
        ),
        "errors": sum(bool(r["error"]) for r in rows),
    }
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
