"""Round 2's results (docs/test-cases.md, "Round 2, pre-registered before any run").

`make round2-eval` runs where the trajectories and the task clones are: the host, or a machine
the run folders were copied to. It writes results/round2/runs.csv, one row per run that counts
for every covered task, by integrations/round2.py's rule: each variant and run's last attempt,
final, with an agent outcome or the owner's ruling, and graded. A row carries
eval.metrics.task_metrics's columns and eval.scope's scope recall. results/round2/round.json
records the tasks, the tasks covered, whether the round has ended (every task covered, or the
last `make round2-run` stopped at the budget, as its ledger entry says) and the sha256 of the
code and the files that made the rows. A later eval keeps the rows of the runs it has, unless
those changed.

`make report` renders E15 to E18 from those files, offline, at the end of docs/analysis.md's
analysis block; their statuses settle once the round has ended.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from data.round2 import VARIANTS
from eval.analysis import exact_p, table
from eval.cost import instance_cost
from eval.golden_reuse import ensure_clone
from eval.metrics import (
    COST_TOLERANCE,
    _harness_report,
    _is_cost,
    _p50_p95,
    _read_jsonl,
    agent_patch,
    task_metrics,
)
from eval.scope import scope_rows

RESULTS = Path("results/round2")
TASKS = Path("data/round2/tasks.json")
REPOS = Path(".cache/repos")
REPS = 3
# E15 to E17: each variant and the one it is judged against, Holm's correction over the three.
CHECKS = {
    "E15": ("embeddings-r2", "baseline-r2"),
    "E16": ("examples-r2", "embeddings-r2"),
    "E17": ("search-r2", "baseline-r2"),
}
ALPHA = 0.05
# E18: each resolved rate at least the baseline's minus 3 points.
MARGIN = 0.03
# The stops that end a round before every task is covered ("Budget and stop").
STOPS = ("spend_cap", "ec2_hours")
# Below this, two per-task means are equal: each is a mean of 3 rounded ratios.
EPS = 1e-9
# task_metrics's columns (eval/metrics.py), as results/runs.csv and reuse.csv hold them.
MEASURED = (
    "task_id",
    "outcome",
    "resolved",
    "resolve_time_s",
    "steps",
    "llm_calls",
    "tokens_in",
    "tokens_out",
    "cost_usd",
    "latency_p50_ms",
    "latency_p95_ms",
    "golden_size",
    "reuse_hits",
    "reuse_recall",
    "golden_strict_size",
    "reuse_recall_strict",
    "new_functions",
    "near_duplicates",
    "error",
)
COLUMNS = (
    "run_id",
    "task_index",
    "variant",
    "rep",
    "attempt",
    *MEASURED,
    "scope_hits",
    "scope_recall",
)
# The code that makes the rows, by repo path: a change measures every row again.
CODE = (
    "eval/round2.py",
    "eval/metrics.py",
    "eval/scope.py",
    "eval/golden_reuse.py",
    "eval/duplicates.py",
    "eval/cost.py",
    "index/build_index.py",
)
CODE_ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> None:
    """CLI of `make round2-eval`: write results/round2/, then print round.json as one line."""
    ap = argparse.ArgumentParser(prog="python -m eval.round2", description=__doc__.split("\n")[0])
    ap.add_argument("--repos", type=Path, default=REPOS)
    ap.add_argument("--results", type=Path, default=RESULTS)
    args = ap.parse_args(argv)
    print(json.dumps(evaluate(args.results, args.repos)))


def evaluate(results: Path, repos: Path) -> dict[str, Any]:
    """Write `results`/runs.csv and round.json from round 2's run folders; return round.json.

    Every covered task in the tasks file's order (integrations.round2's tasks file and rule),
    its runs in run order: task_metrics on a clone under `repos` and scope_rows for each. A run
    the owner ruled (data/round2/outcomes.json) ends with no patch and an exit status
    task_metrics refuses, so its row comes from its calls and trajectory (_ruled_metrics). The
    round has ended when every task is covered, or when the last `make round2-run` recorded a
    stop of STOPS in its ledger entry. The rows of runs runs.csv holds already are kept when
    round.json names the same code, tasks file and rulings. Raises ValueError, naming each run
    whose metrics raise or that has no grade report, before anything is written.
    """
    # The runner's rule for a run that counts, with mini-swe-agent and the adapter behind it:
    # needed here only, never by make report.
    from integrations import llm
    from integrations import round2 as rounds

    tasks = json.loads(rounds.TASKS.read_text(encoding="utf-8"))["tasks"]
    found = rounds._found()
    ruled = rounds._ruled(found)
    inputs = {name: _sha256(CODE_ROOT / name) for name in CODE} | {
        "tasks": _sha256(rounds.TASKS),
        "outcomes": _sha256(rounds.OUTCOMES) if rounds.OUTCOMES.is_file() else None,
    }
    kept = _kept(results, inputs)
    rows, covered, failed = [], 0, []
    for task in tasks:
        iid = task["instance_id"]
        if any(rounds._plan(iid, found, ruled)):
            continue
        covered += 1
        for rep in range(1, REPS + 1):
            for variant in VARIANTS:
                m = found[iid, variant, rep][-1]
                if (row := kept.get(m["run_id"])) is None:
                    run_dir = llm.RUNS_ROOT / m["run_id"]
                    try:
                        row = _row(run_dir, m, task, ruled, rounds.TASKS, repos)
                    except Exception as err:
                        failed.append((m["run_id"], err))
                        continue
                rows.append(row)
    if failed:
        listed = "; ".join(f"{rid}: {type(err).__name__}: {err}" for rid, err in failed)
        error = ValueError(f"{len(failed)} runs failed, so nothing is written: {listed}")
        raise error from failed[0][1]
    stop = None if covered == len(tasks) else _last_stop(rounds._round_dir() / "hours")
    meta = {
        "tasks": len(tasks),
        "covered": covered,
        "runs": len(rows),
        "ended": covered == len(tasks) or stop in STOPS,
        "stopped": stop if stop in STOPS else None,
        "inputs_sha256": inputs,
    }
    results.mkdir(parents=True, exist_ok=True)
    tmp = results / "runs.csv.tmp"
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, results / "runs.csv")
    tmp = results / "round.json.tmp"
    tmp.write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, results / "round.json")
    return meta


def _last_stop(ledger: Path) -> str | None:
    # How the last `make round2-run` ended, as its ledger entry records it.
    runs = [e for e in map(_read, sorted(ledger.glob("*.json"))) if e["command"] == "run"]
    last = max(runs, key=lambda e: e["start_utc"], default={})
    return last.get("stopped")


def _kept(results: Path, inputs: dict[str, str | None]) -> dict[str, dict[str, str]]:
    # The rows an earlier eval wrote from the same code and files, by run id.
    path, meta = results / "runs.csv", results / "round.json"
    if not path.exists() or not meta.exists():
        return {}
    if _read(meta).get("inputs_sha256") != inputs:
        return {}
    with path.open(newline="", encoding="utf-8") as f:
        return {row["run_id"]: row for row in csv.DictReader(f)}


def _row(
    run_dir: Path, m: dict, task: dict, ruled: dict[str, str], tasks: Path, repos: Path
) -> dict[str, Any]:
    # One run's row: its place in the round, task_metrics's columns and its scope recall.
    iid = task["instance_id"]
    patch = agent_patch(run_dir, iid)
    if m["run_id"] in ruled:
        measured = _ruled_metrics(run_dir, task, patch, ruled[m["run_id"]])
    else:
        measured = task_metrics(
            run_dir,
            set(task["golden"]),
            patch,
            task_id=iid,
            golden_strict=set(task["golden_strict"]),
            repo_dir=ensure_clone(task["repo"], repos),
            base_commit=task["base_commit"],
        )
    # A run that counts is graded; a copy without its grades/ would read as never graded.
    if measured["resolved"] is None:
        raise ValueError(f"{run_dir.name} has no grade report in grades/: copy it, or grade it")
    [scope] = scope_rows(run_dir, tasks, repos)
    place = {k: m["round2"][k] for k in ("task_index", "rep", "attempt")}
    return (
        {"run_id": m["run_id"], "variant": m["variant"], **place}
        | {c: measured[c] for c in MEASURED}
        | {"scope_hits": scope["scope_hits"], "scope_recall": scope["scope_recall"]}
    )


def _ruled_metrics(run_dir: Path, task: dict, patch: str, why: str) -> dict[str, Any]:
    # A ruled run's task_metrics columns, as task_metrics gives a run with no patch, with its
    # checks of the calls: no row from the response cache, each cost finite and >= 0 and
    # within COST_TOLERANCE of the trajectory's, no report that resolves it. steps counts the
    # query that failed too, which has no calls.jsonl row (a run whose first call failed has
    # no calls.jsonl at all). error holds the exit status, the ruling and the unpriced attempts.
    iid = task["instance_id"]
    if patch.strip():
        raise ValueError(f"{run_dir.name}: a ruling covers a run that ended with no patch")
    traj = run_dir / iid / f"{iid}.traj.json"
    info = _read(traj)["info"]
    calls = _task_rows(run_dir / "calls.jsonl", iid)
    if cached := [r["step"] for r in calls if r["cached"]]:
        raise ValueError(f"{run_dir.name}: calls.jsonl steps {cached} came from the cache")
    if bad := [r["step"] for r in calls if not _is_cost(r["cost_usd"])]:
        raise ValueError(f"{run_dir.name}: calls.jsonl steps {bad} have no finite cost_usd >= 0")
    cost = math.fsum(r["cost_usd"] for r in calls)
    if abs(instance_cost(traj) - cost) > COST_TOLERANCE * cost:
        raise ValueError(f"{traj}: instance_cost differs from its calls.jsonl rows' {cost}")
    report = _harness_report(run_dir)
    if report is not None and iid in report["resolved_ids"]:
        raise ValueError(f"{run_dir.name}: its report resolves a run with no patch")
    latency = [r["latency_ms"] for r in calls]
    p50, p95 = _p50_p95(latency) if latency else (None, None)
    golden, strict = set(task["golden"]), set(task["golden_strict"])
    unpriced = _task_rows(run_dir / "unpriced.jsonl", iid)
    notes = [info["exit_status"], f"ruled the agent's own: {why}"]
    return {
        "task_id": iid,
        "outcome": "no_patch",
        "resolved": None if report is None else False,
        "resolve_time_s": None,
        "steps": info["model_stats"]["api_calls"],
        "llm_calls": len(calls),
        "tokens_in": sum(r["tokens_in"] for r in calls),
        "tokens_out": sum(r["tokens_out"] for r in calls),
        "cost_usd": cost,
        "latency_p50_ms": p50,
        "latency_p95_ms": p95,
        "golden_size": len(golden),
        "reuse_hits": 0,
        "reuse_recall": 0.0,
        "golden_strict_size": len(strict),
        "reuse_recall_strict": 0.0 if strict else None,
        "new_functions": 0,
        "near_duplicates": 0,
        "error": "; ".join(notes + ([f"{len(unpriced)} unpriced attempts"] if unpriced else [])),
    }


@dataclass(frozen=True)
class Round:
    """What `make round2-eval` wrote: the tasks file's ids, the covered ones in its order,
    whether the round has ended and at which stop, and each (task, variant)'s runs."""

    ids: list[str]
    covered: list[str]
    ended: bool
    stopped: str | None
    runs: dict[tuple[str, str], list[dict[str, str]]]


def load(root: Path) -> Round | None:
    """Read results/round2/ under `root`; None until make round2-eval has written it.

    Raises ValueError when a row's task is not in data/round2/tasks.json, a covered task lacks
    one row per variant and run, round.json's counts are not the rows', or its end is not the
    covered tasks' (ended when every task is covered, or at a stop of STOPS before).
    """
    path, meta_path = root / RESULTS / "runs.csv", root / RESULTS / "round.json"
    if not path.exists() and not meta_path.exists():
        return None
    meta = _read(meta_path)
    ids = [t["instance_id"] for t in _read(root / TASKS)["tasks"]]
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    runs: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in rows:
        if row["task_id"] not in ids or row["variant"] not in VARIANTS:
            raise ValueError(f"{path}: {row['run_id']} is no run of a task of {TASKS}")
        runs.setdefault((row["task_id"], row["variant"]), []).append(row)
    covered = [iid for iid in ids if any((iid, v) in runs for v in VARIANTS)]
    reps = [str(rep) for rep in range(1, REPS + 1)]
    if bad := [
        f"{iid} {v}"
        for iid in covered
        for v in VARIANTS
        if sorted(r["rep"] for r in runs.get((iid, v), [])) != reps
    ]:
        raise ValueError(f"{path}: not one row per run for {bad}")
    if (meta["tasks"], meta["covered"], meta["runs"]) != (len(ids), len(covered), len(rows)):
        raise ValueError(f"{meta_path} does not count the rows of {path} and {TASKS}")
    complete = len(covered) == len(ids)
    stopped = meta["stopped"]
    wrong_stop = stopped not in (None, *STOPS) or (complete and stopped is not None)
    if meta["ended"] != (complete or stopped in STOPS) or wrong_stop:
        raise ValueError(
            f"{meta_path}: ended {meta['ended']} at {stopped!r}, with {len(covered)} of "
            f"{len(ids)} tasks covered"
        )
    return Round(ids, covered, meta["ended"], stopped, runs)


def per_task(r: Round, variant: str, column: str) -> dict[str, float]:
    """Return each covered task's mean of `column` over its runs of `variant`.

    An empty recall cell (a PatchError) counts as 0, as a run with no patch does ("Tests"); a
    resolved cell is True or False.
    """
    runs = r.runs
    return {t: statistics.fmean(_value(row, column) for row in runs[t, variant]) for t in r.covered}


def compare(r: Round, variant: str, against: str, column: str) -> dict[str, float]:
    """Return `variant` against `against` on `column`'s per-task means: both means, the tasks
    that went up, down or stayed, and the exact two-sided sign test on the changed ones."""
    a, b = per_task(r, variant, column), per_task(r, against, column)
    up = sum(a[t] > b[t] + EPS for t in r.covered)
    down = sum(a[t] < b[t] - EPS for t in r.covered)
    return {
        "mean": statistics.fmean(a.values()),
        "against": statistics.fmean(b.values()),
        "up": up,
        "down": down,
        "same": len(r.covered) - up - down,
        "p": exact_p(up, down),
    }


def holm(ps: dict[str, float]) -> dict[str, float]:
    """Return Holm's adjusted p of each test: in ascending order of p, the running maximum of
    min(1, (m - k + 1) p_k). A test passes Holm's correction at ALPHA when it is below ALPHA."""
    adjusted, running = {}, 0.0
    order = sorted(ps.items(), key=lambda item: (item[1], item[0]))
    for k, (name, p) in enumerate(order, 1):
        running = max(running, min(1.0, (len(ps) - k + 1) * p))
        adjusted[name] = running
    return adjusted


def checks(r: Round | None) -> dict[str, str]:
    """Return E15 to E18's statuses once the round has ended with a covered task; none before.

    E15 to E17 pass when Holm's adjusted p of the scope-recall sign test is below ALPHA, more
    changed tasks went up than down, and the variant's mean is the higher one. E18 passes when
    each variant's resolved rate, its mean over the runs, is at least the baseline's minus
    MARGIN.
    """
    if r is None or not r.ended or not r.covered:
        return {}
    tests = {e: compare(r, v, a, "scope_recall") for e, (v, a) in CHECKS.items()}
    adjusted = holm({e: t["p"] for e, t in tests.items()})
    out = {
        e: "pass"
        if adjusted[e] < ALPHA and t["up"] > t["down"] and t["mean"] > t["against"] + EPS
        else "fail"
        for e, t in tests.items()
    }
    rate = {v: statistics.fmean(per_task(r, v, "resolved").values()) for v in VARIANTS}
    kept = all(rate[v] >= rate["baseline-r2"] - MARGIN - EPS for v in VARIANTS[1:])
    return out | {"E18": "pass" if kept else "fail"}


def render(r: Round | None) -> str:
    """Return round 2's section of docs/analysis.md: E15 to E17's sign tests on scope recall,
    the same tests on reuse recall, and each variant's resolved rate, recalls, cost, tokens
    and steps for E18."""
    head = "## Round 2: E15 to E18"
    if r is None:
        return (
            f"{head}\n\nNo round-2 run is evaluated yet: `make round2-eval` writes "
            "`results/round2/` once the round has covered tasks ([test cases](test-cases.md"
            "#round-2-pre-registered-before-any-run))."
        )
    if not r.covered:
        return f"{head}\n\n0 of {len(r.ids)} tasks covered: no task has all its runs graded yet."
    n = len(r.covered)
    if r.ended and n == len(r.ids):
        state = "the round covered every task"
    else:
        which = (
            f"the first {n} of `data/round2/tasks.json`"
            if r.covered == r.ids[:n]
            else ", ".join(f"`{t}`" for t in r.covered)
        )
        state = (
            f"partial: the round stopped at its budget ({r.stopped}); the tasks covered are {which}"
            if r.ended
            else f"the round goes on, so the numbers are interim and E15 to E18 read not run; the "
            f"tasks covered are {which}"
        )
    intro = (
        f"{n} of {len(r.ids)} tasks covered; {state}. Each covered task has 3 runs of each "
        "variant; a task's value is the mean over its 3 runs, and a run whose patch the recall "
        "code cannot read counts as 0, as one with no patch does. E15 and E17 compare a variant "
        "with `baseline-r2`, E16 compares `examples-r2` with `embeddings-r2`: the exact "
        "two-sided sign test on the tasks that changed, Holm's correction over the three at "
        f"{ALPHA}; a check passes when its adjusted p is below {ALPHA}, more changed tasks went "
        "up than down, and the variant's mean is the higher one."
    )
    verdicts = checks(r)
    tests = {e: compare(r, v, a, "scope_recall") for e, (v, a) in CHECKS.items()}
    adjusted = holm({e: t["p"] for e, t in tests.items()})
    header = ("Check", "Variant", "Against", "Mean scope recall", "Up / down / same", "p")
    scope = table(
        (*header, "Holm p", "Status"),
        [
            (
                e,
                f"`{v}`",
                f"`{a}`",
                f"{tests[e]['mean']:.2f} / {tests[e]['against']:.2f}",
                _changes(tests[e]),
                f"{tests[e]['p']:.3f}",
                f"{adjusted[e]:.3f}",
                verdicts.get(e, "not run"),
            )
            for e, (v, a) in CHECKS.items()
        ],
    )
    reuse = {e: compare(r, v, a, "reuse_recall") for e, (v, a) in CHECKS.items()}
    lines = table(
        ("Variant", "Against", "Mean reuse recall", "Up / down / same", "p"),
        [
            (
                f"`{v}`",
                f"`{a}`",
                f"{reuse[e]['mean']:.2f} / {reuse[e]['against']:.2f}",
                _changes(reuse[e]),
                f"{reuse[e]['p']:.3f}",
            )
            for e, (v, a) in CHECKS.items()
        ],
    )
    rate = {v: statistics.fmean(per_task(r, v, "resolved").values()) for v in VARIANTS}
    summary = table(
        ("Variant", "Resolved", "Reuse recall", "Strict recall", "Scope recall")
        + ("USD per run", "Tokens in", "Tokens out", "Steps"),
        [
            (
                f"`{v}`",
                f"{100 * rate[v]:.1f}%",
                f"{statistics.fmean(per_task(r, v, 'reuse_recall').values()):.2f}",
                _strict(r, v),
                f"{statistics.fmean(per_task(r, v, 'scope_recall').values()):.2f}",
                _mean(r, v, "cost_usd", ".4f"),
                _mean(r, v, "tokens_in", ",.0f"),
                _mean(r, v, "tokens_out", ",.0f"),
                _mean(r, v, "steps", ".1f"),
            )
            for v in VARIANTS
        ],
    )
    floor = 100 * (rate["baseline-r2"] - MARGIN)
    e18 = (
        f"E18: each variant's resolved rate is its mean over the runs, and must be at least the "
        f"baseline's minus {100 * MARGIN:.0f} points ({floor:.1f}%): "
        f"{verdicts.get('E18', 'not run')}. Recalls are means of the per-task means; strict "
        "recall leaves out the tasks with no strict golden set. Cost, tokens and steps are means "
        "per run."
    )
    return "\n\n".join(
        [
            head,
            intro,
            scope,
            "The same sign tests on reuse recall, which reads only the lines the agent added "
            "(no pass rule):",
            lines,
            summary,
            e18,
        ]
    )


def _value(row: dict[str, str], column: str) -> float:
    cell = row[column]
    if column == "resolved":
        if cell not in ("True", "False"):
            raise ValueError(f"{row['run_id']}: resolved is {cell!r}, not True or False")
        return float(cell == "True")
    return float(cell) if cell != "" else 0.0


def _strict(r: Round, variant: str) -> str:
    # Strict recall's mean of the per-task means over the tasks with a strict golden set, an
    # empty cell counting 0 as for the other recalls; n/a with no such task.
    tasks = [t for t in r.covered if int(r.runs[t, variant][0]["golden_strict_size"] or 0)]
    means = [
        statistics.fmean(_value(row, "reuse_recall_strict") for row in r.runs[t, variant])
        for t in tasks
    ]
    return format(statistics.fmean(means), ".2f") if means else "n/a"


def _mean(r: Round, variant: str, column: str, spec: str) -> str:
    # The mean over the variant's runs with a value; n/a with none.
    cells = [
        float(row[column]) for t in r.covered for row in r.runs[t, variant] if row[column] != ""
    ]
    return format(statistics.fmean(cells), spec) if cells else "n/a"


def _changes(t: dict[str, float]) -> str:
    return f"{t['up']} / {t['down']} / {t['same']}"


def _task_rows(path: Path, iid: str) -> list[dict[str, Any]]:
    return [r for r in _read_jsonl(path) if r["task_id"] == iid] if path.exists() else []


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    main()
