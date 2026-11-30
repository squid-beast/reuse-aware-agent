"""The results analysis `make report` writes to docs/analysis.md.

The pre-registered checks E01 to E04, the abstract's headline sentence, the cost and reuse of
every run, and one row per task with the real problem behind it. Every number comes from
results/runs.csv and results/reuse.csv (written by `make eval`), results/lists.csv (written by
`make lists`), data/tasks.json and data/blocks/*.json; data/task_notes.json holds the
plain-language problem lines.
"""

import csv
import json
import math
import statistics
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

# The run each variant's numbers come from. E01 to E04 judge the embedding list against the
# baseline, as pre-registered in docs/test-cases.md; the TF-IDF list is reported beside them.
RUNS = {"baseline": "baseline-v1", "tfidf": "tfidf-v1", "embeddings": "embeddings-v1"}
JUDGED = "embeddings"
LISTS = ("tfidf", "embeddings")
LIST_NAMES = {"tfidf": "TF-IDF", "embeddings": "embeddings"}
# The lists results/lists.csv may hold, in the order the analysis shows them.
_LIST_ORDER = ("tfidf", "embeddings")
ANALYSIS = Path("docs/analysis.md")
TASKS = Path("data/tasks.json")
NOTES = Path("data/task_notes.json")
BLOCKS = Path("data/blocks")
RUNS_CSV = Path("results/runs.csv")
REUSE_CSV = Path("results/reuse.csv")
LISTS_CSV = Path("results/lists.csv")
HEADLINE_BLANK = (
    "Reuse recall went from [x] to [y] and near-duplicates from [a] to [b], while the resolved "
    "rate went from [c] to [d], at [e] extra tokens and [f] USD per task."
)
NOT_TESTABLE = "not testable"
NA = "n/a"
# A run with a task the harness did not grade has no resolved count yet.
UNGRADED = {"not_graded", "patch_error"}


@dataclass(frozen=True)
class Inputs:
    """What the analysis reads: the tasks in order, their notes, the lists and the runs."""

    tasks: list[dict]
    notes: dict[str, str]
    # List variant -> the tasks whose list of five held a function of the golden set.
    shown: dict[str, set[str]]
    # Variant -> task id -> its runs.csv row joined with its reuse.csv row.
    runs: dict[str, dict[str, dict[str, str]]]
    # The rows of results/lists.csv, when it exists: one per run, list and task.
    lists: tuple[dict[str, str], ...] = ()


def load(root: Path) -> Inputs:
    """Read the analysis inputs under `root`.

    Raises ValueError when data/task_notes.json does not hold one line for each task of
    data/tasks.json and no other, or when a compared run lists a task twice, a task outside
    data/tasks.json, another variant than its own, or a task with no reuse.csv row.
    """
    tasks = json.loads((root / TASKS).read_text(encoding="utf-8"))["tasks"]
    ids = [t["instance_id"] for t in tasks]
    notes = json.loads((root / NOTES).read_text(encoding="utf-8"))["tasks"]
    if set(notes) != set(ids):
        raise ValueError(
            f"{NOTES} needs one line per task of {TASKS}: missing {sorted(set(ids) - set(notes))}, "
            f"extra {sorted(set(notes) - set(ids))}"
        )
    shown = {
        v: {
            b["instance_id"]
            for b in json.loads((root / BLOCKS / f"{v}.json").read_text(encoding="utf-8"))["tasks"]
            if b["golden_hits"]
        }
        for v in LISTS
    }
    reuse = {(r["run_id"], r["task_id"]): r for r in _rows(root / REUSE_CSV)}
    by_run = {run_id: variant for variant, run_id in RUNS.items()}
    runs: dict[str, dict[str, dict[str, str]]] = {}
    for row in _rows(root / RUNS_CSV):
        variant = by_run.get(row["run_id"])
        if variant is None:
            continue
        task, key = row["task_id"], (row["run_id"], row["task_id"])
        if row["variant"] != variant or task not in ids or key not in reuse:
            raise ValueError(f"{RUNS_CSV}: {key} is not a task of {TASKS} on {variant} with reuse")
        if task in runs.setdefault(variant, {}):
            raise ValueError(f"{RUNS_CSV}: {key} appears more than once")
        runs[variant][task] = {**row, **reuse[key]}
    lists = tuple(_rows(root / LISTS_CSV)) if (root / LISTS_CSV).exists() else ()
    return Inputs(tasks, notes, shown, runs, lists)


def checks(inputs: Inputs) -> dict[str, str]:
    """Return the statuses of E01 to E04: pass, fail or not testable.

    Empty until the baseline run and the judged run each have every task, all graded, so their
    rows in docs/test-cases.md read "not run" until then. E03 is not testable when both runs
    write no near-duplicate, since its rule asks for fewer than the baseline.
    """
    if not _ready(inputs):
        return {}
    b, j = _summary(inputs, "baseline"), _summary(inputs, JUDGED)
    if j["near"] < b["near"]:
        near = "pass"
    elif j["near"] == b["near"] == 0:
        near = NOT_TESTABLE
    else:
        near = "fail"
    reported = all(s[k] is not None for s in (b, j) for k in ("tokens_in", "cost_mean", "steps"))
    return {
        "E01": "pass" if j["resolved"] >= b["resolved"] - 1 else "fail",
        "E02": "pass" if _gt(j["recall"], b["recall"]) else "fail",
        "E03": near,
        "E04": "pass" if reported else "fail",
    }


def headline(inputs: Inputs) -> str:
    """Return the abstract's sentence, filled from the baseline and the judged run.

    Keeps the blanks until both runs have every task, all graded.
    """
    if not _ready(inputs):
        return HEADLINE_BLANK
    b, j = _summary(inputs, "baseline"), _summary(inputs, JUDGED)
    if any(x[k] is None for x in (b, j) for k in ("tokens_in", "cost_mean")):
        raise ValueError(f"{RUNS['baseline']} or {RUNS[JUDGED]} has no tokens_in or cost_usd")
    tokens = j["tokens_in"] - b["tokens_in"]
    usd = j["cost_mean"] - b["cost_mean"]
    return (
        f"Reuse recall went from {_f(b['recall'], '.2f')} to {_f(j['recall'], '.2f')} and "
        f"near-duplicates from {b['near']:.0f} to {j['near']:.0f}, while the resolved rate went "
        f"from {_rate(b)} to {_rate(j)}, at {abs(tokens):,.0f} "
        f"{'extra' if tokens >= 0 else 'fewer'} input tokens and {abs(usd):.4f} "
        f"{'extra' if usd >= 0 else 'less'} USD per task."
    )


def render(inputs: Inputs) -> str:
    """Return the generated block of docs/analysis.md."""
    present = [v for v in RUNS if v in inputs.runs]
    s = {v: _summary(inputs, v) for v in present}
    names = ", ".join(f"`{RUNS[v]}`" for v in RUNS)
    parts = [
        f"Runs: {names}. `{RUNS['baseline']}` gets the issue as written; the other two add the "
        "top 5 existing functions by TF-IDF and by code embeddings. E01 to E04 judge "
        f"`{RUNS[JUDGED]}` against `{RUNS['baseline']}`. A run not evaluated yet reads {NA}.",
        "## Headline",
        headline(inputs),
        "## Pre-registered checks",
        _checks_table(inputs, s),
        "## Paired tests",
        _paired_table(inputs),
        "## Cost",
        _cost_table(s),
        _extra(inputs, s),
        "## Reuse",
        "Reuse recall is the share of the golden set (existing functions the human patch calls) "
        "that the agent's patch calls, averaged over the tasks with a value.",
        _reuse_table(s),
        _split_table(inputs),
        "## List uptake",
        _uptake(inputs),
        f"## The {len(inputs.tasks)} tasks",
        "Each task is a real GitHub issue in an open-source Python project, fixed by the merged "
        "pull request linked here; the project's own hidden tests decide whether a patch "
        "resolves it. B, T and E are the baseline, TF-IDF and embedding runs.",
        _task_table(inputs),
    ]
    return "\n\n".join(p for p in parts if p)


def exact_p(a: int, b: int) -> float:
    """Return the exact two-sided p of `a` against `b` under a fair coin: 1.0 when both are 0.

    The sign test on the tasks whose reuse recall went up (a) or down (b), and the exact McNemar
    test on the tasks only one of two runs resolved: both are this binomial test.
    """
    tail = sum(math.comb(a + b, k) for k in range(min(a, b) + 1))
    return min(1.0, 2 * tail / 2 ** (a + b))


def paired(inputs: Inputs, variant: str) -> dict[str, float] | None:
    """Return `variant` against the baseline, task by task; None until both have every task, graded.

    up, down and same count the tasks whose reuse recall went up, down or stayed (a task with no
    recall in either run is left out), recall_p is their sign test; both, only_base, only_run and
    neither count the tasks each resolved, resolved_p is the exact McNemar test.
    """
    if not _ready(inputs, ("baseline", variant)):
        return None
    b, v = inputs.runs["baseline"], inputs.runs[variant]
    pairs = [
        (float(b[t]["reuse_recall"]), float(v[t]["reuse_recall"]))
        for t in b
        if b[t]["reuse_recall"] != "" and v[t]["reuse_recall"] != ""
    ]
    up, down = sum(y > x for x, y in pairs), sum(y < x for x, y in pairs)
    won = Counter((b[t]["outcome"] == "resolved", v[t]["outcome"] == "resolved") for t in b)
    return {
        "up": up,
        "down": down,
        "same": len(pairs) - up - down,
        "recall_p": exact_p(up, down),
        "both": won[True, True],
        "only_base": won[True, False],
        "only_run": won[False, True],
        "neither": won[False, False],
        "resolved_p": exact_p(won[True, False], won[False, True]),
    }


def _ready(inputs: Inputs, variants: tuple[str, ...] = ("baseline", JUDGED)) -> bool:
    n = len(inputs.tasks)
    return all(
        len(rows := inputs.runs.get(v, {})) == n
        and not any(r["outcome"] in UNGRADED for r in rows.values())
        for v in variants
    )


def _summary(inputs: Inputs, variant: str) -> dict:
    rows = list(inputs.runs.get(variant, {}).values())
    costs = [(float(r["cost_usd"]), r["task_id"]) for r in rows if r["cost_usd"] != ""]
    recalls = [float(r["reuse_recall"]) for r in rows if r["reuse_recall"] != ""]
    resolved = sum(r["outcome"] == "resolved" for r in rows)
    return {
        "tasks": len(rows),
        "graded": not any(r["outcome"] in UNGRADED for r in rows),
        "resolved": resolved,
        "recall": statistics.fmean(recalls) if recalls else None,
        "strict": _mean(rows, "reuse_recall_strict"),
        "near": _sum(rows, "near_duplicates"),
        "new": _sum(rows, "new_functions"),
        "hits": _sum(rows, "reuse_hits"),
        "golden": _sum(rows, "golden_size"),
        "full": sum(r == 1.0 for r in recalls),
        "zero": sum(r == 0.0 for r in recalls),
        "cost": math.fsum(c for c, _ in costs) if costs else None,
        "cost_mean": statistics.fmean(c for c, _ in costs) if costs else None,
        "cost_median": statistics.median(c for c, _ in costs) if costs else None,
        "cost_max": max(costs) if costs else None,
        "per_resolved": math.fsum(c for c, _ in costs) / resolved if costs and resolved else None,
        "tokens_in": _mean(rows, "tokens_in"),
        "tokens_out": _mean(rows, "tokens_out"),
        "steps": _mean(rows, "steps"),
        "calls": _mean(rows, "llm_calls"),
    }


def _checks_table(inputs: Inputs, s: dict[str, dict]) -> str:
    status = checks(inputs)
    order = ("baseline", JUDGED, "tfidf")

    def cells(fn: Callable[[dict], str]) -> list[str]:
        return [fn(s[v]) if v in s else NA for v in order]

    def resolved(x: dict) -> str:
        return f"{x['resolved']} of {x['tasks']}" if x["graded"] else "not graded"

    def per_task(x: dict) -> str:
        return " / ".join(
            (_f(x["tokens_in"], ",.0f"), _f(x["cost_mean"], ".4f"), _f(x["steps"], ".1f"))
        )

    tie = "Fewer than the baseline's; a tie at 0 is not testable"
    p = paired(inputs, JUDGED)
    rows = [
        ("E01", "Resolved tasks", "At least the baseline's count minus 1", *cells(resolved)),
        ("E02", "Mean reuse recall", "Higher than the baseline's", *cells(_recall)),
        ("E03", "Near-duplicate new functions", tie, *cells(lambda x: f"{x['near']:.0f}")),
        ("E04", "Input tokens / USD / steps per task", "Reported", *cells(per_task)),
    ]
    tests = {
        "E01": f"McNemar exact p {p['resolved_p']:.3f}" if p else NA,
        "E02": f"sign test p {p['recall_p']:.3f}" if p else NA,
    }
    header = (
        "ID",
        "Measure",
        "Pass rule",
        *(f"`{RUNS[v]}`" for v in order),
        "Paired test",
        "Status",
    )
    return _table(header, [(*r, tests.get(r[0], NA), status.get(r[0], "not run")) for r in rows])


def _paired_table(inputs: Inputs) -> str:
    rows = []
    for v in LISTS:
        if (p := paired(inputs, v)) is None:
            continue
        rows.append(
            (
                f"`{RUNS[v]}`",
                " / ".join(f"{p[k]:.0f}" for k in ("up", "down", "same")),
                f"{p['recall_p']:.3f}",
                " / ".join(f"{p[k]:.0f}" for k in ("both", "only_base", "only_run", "neither")),
                f"{p['resolved_p']:.3f}",
            )
        )
    note = (
        f"Each list run against `{RUNS['baseline']}`, task by task. Reuse recall went up, down or "
        "stayed the same on each task (a task with no recall in either run is left out); the "
        "exact two-sided sign test asks whether the tasks that changed lean one way. Resolved "
        "counts the tasks both runs, only the baseline, only the list run and neither resolved; "
        "the exact two-sided McNemar test asks the same of the tasks only one resolved. E01 to "
        "E04 keep their pre-registered pass rules; these p values stand beside them, at n = "
        f"{len(inputs.tasks)} tasks."
    )
    header = (
        "Run",
        "Recall up / down / same",
        "Sign test p",
        "Resolved both / only baseline / only run / neither",
        "McNemar exact p",
    )
    return f"{note}\n\n{_table(header, rows)}" if rows else NA


def _cost_table(s: dict[str, dict]) -> str:
    header = (
        "Run",
        "Tasks",
        "Total (USD)",
        "Mean per task",
        "Median per task",
        "Most expensive task",
        "Per resolved task",
        "Input tokens per task",
        "Output tokens per task",
        "Steps per task",
        "Model calls per task",
    )
    rows = []
    for v, x in s.items():
        top = f"{x['cost_max'][0]:.4f} ({x['cost_max'][1]})" if x["cost_max"] else NA
        rows.append(
            (
                f"`{RUNS[v]}`",
                str(x["tasks"]),
                _f(x["cost"], ".4f"),
                _f(x["cost_mean"], ".4f"),
                _f(x["cost_median"], ".4f"),
                top,
                _f(x["per_resolved"], ".4f"),
                _f(x["tokens_in"], ",.0f"),
                _f(x["tokens_out"], ",.0f"),
                _f(x["steps"], ".1f"),
                _f(x["calls"], ".1f"),
            )
        )
    return _table(header, rows) if rows else NA


def _extra(inputs: Inputs, s: dict[str, dict]) -> str:
    def priced(x: dict | None) -> bool:
        return bool(x) and x["cost_mean"] is not None and x["tokens_in"] is not None

    base = s.get("baseline")
    lists = [v for v in LISTS if priced(s.get(v))]
    if not priced(base) or not lists:
        return ""
    parts = [
        f"`{RUNS[v]}` {s[v]['tokens_in'] - base['tokens_in']:+,.0f} input tokens and "
        f"{s[v]['cost_mean'] - base['cost_mean']:+.4f} USD"
        for v in lists
    ]
    total = math.fsum(x["cost"] for x in s.values() if x["cost"] is not None)
    return (
        f"Against `{RUNS['baseline']}`, per task: {'; '.join(parts)}. "
        f"The {len(s)} runs cost {total:.4f} USD in all."
    )


def _reuse_table(s: dict[str, dict]) -> str:
    header = (
        "Run",
        "Mean recall",
        "Strict recall",
        "Golden functions called",
        "Tasks with recall 1",
        "Tasks with recall 0",
        "New functions",
        "Near-duplicates",
    )
    rows = [
        (
            f"`{RUNS[v]}`",
            _f(x["recall"], ".2f"),
            _f(x["strict"], ".2f"),
            f"{x['hits']:.0f} of {x['golden']:.0f}",
            str(x["full"]),
            str(x["zero"]),
            f"{x['new']:.0f}",
            f"{x['near']:.0f}",
        )
        for v, x in s.items()
    ]
    return _table(header, rows) if rows else NA


def _split_table(inputs: Inputs) -> str:
    shown = inputs.shown[JUDGED]
    ids = [t["instance_id"] for t in inputs.tasks]
    groups = (
        ("The embedding list showed a golden function", [t for t in ids if t in shown]),
        ("It showed none", [t for t in ids if t not in shown]),
    )
    order = ("baseline", "tfidf", JUDGED)
    rows = []
    for name, group in groups:
        means = []
        for v in order:
            vals = [
                float(r["reuse_recall"])
                for t in group
                if (r := inputs.runs.get(v, {}).get(t)) and r["reuse_recall"] != ""
            ]
            means.append(_f(statistics.fmean(vals), ".2f") if vals else NA)
        rows.append((name, str(len(group)), *means))
    note = "Mean reuse recall by whether the embedding list held a function of the golden set:"
    return f"{note}\n\n{_table(('Tasks', 'Count', *(f'`{RUNS[v]}`' for v in order)), rows)}"


def _uptake(inputs: Inputs) -> str:
    groups: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in inputs.lists:
        groups.setdefault((row["list"], row["run_id"]), []).append(row)
    if not groups:
        return NA
    # Each list, its own run first, then the baseline's control rows; by name, as reuse is read.
    order = sorted(groups, key=lambda k: (_LIST_ORDER.index(k[0]), k[1].startswith("baseline")))
    rows, notes = [], []
    for name, run_id in order:
        tasks = [r for r in groups[name, run_id] if not r["error"]]
        n = {
            col: sum(len(_names(r[col])) for r in tasks)
            for col in ("golden", "called", "planted", "planted_called")
        }
        n["listed"] = sum(len(r["listed"].split(";")) for r in tasks)
        golden_called = sum(len(_names(r["golden"]) & _names(r["called"])) for r in tasks)
        planted = f"{n['planted_called']} of {n['planted']}" if n["planted"] else NA
        rows.append(
            (
                f"`{run_id}`",
                LIST_NAMES.get(name, name),
                str(len(tasks)),
                str(n["listed"]),
                str(n["golden"]),
                str(n["called"]),
                str(golden_called),
                planted,
            )
        )
        if skipped := len(groups[name, run_id]) - len(tasks):
            notes.append(
                f"`{run_id}` against the {LIST_NAMES.get(name, name)} list leaves out "
                f"{skipped} tasks whose patch our check rejects."
            )
    for name in _LIST_ORDER:
        own = [k for k in order if k[0] == name and not k[1].startswith("baseline")]
        base = (name, RUNS["baseline"])
        if len(own) != 1 or base not in groups:
            continue
        run = {r["task_id"]: r for r in groups[own[0]]}
        held = missed = taken = run_took = 0
        for r in groups[base]:
            if r["task_id"] not in run or r["error"] or run[r["task_id"]]["error"]:
                continue
            golden = _names(r["golden"])
            mine = golden & _names(run[r["task_id"]]["called"])
            held += len(golden)
            missed += len(golden - _names(r["called"]))
            taken += len(mine - _names(r["called"]))
            run_took += len(mine)
        notes.append(
            f"The {LIST_NAMES.get(name, name)} list held {held} golden functions on the tasks both "
            f"runs cover: `{own[0][1]}` called {run_took}; `{RUNS['baseline']}`, never shown the "
            f"list, missed {missed} of them, and `{own[0][1]}` called {taken} of those."
        )
    note = (
        "Which listed functions each run's patch calls (`make lists`, `results/lists.csv`). Listed "
        "counts the functions shown; the other columns count names per task, as reuse recall "
        "matches calls by name. A baseline row reads the same list against the baseline's "
        "patches, which never saw it: the calls it would have made anyway."
    )
    header = (
        "Run",
        "List",
        "Tasks",
        "Listed",
        "Golden listed",
        "Listed called",
        "Golden listed called",
        "Planted called",
    )
    return "\n\n".join([note, _table(header, rows), *notes])


def _names(cell: str) -> set[str]:
    # A qualname's last part is the name calls are matched by.
    return {q.rsplit(".", 1)[-1] for q in cell.split(";") if q}


def _task_table(inputs: Inputs) -> str:
    header = (
        "Task",
        "Project",
        "Real-world problem",
        "Golden functions",
        "Golden in a list",
        "Resolved (B / T / E)",
        "Recall (B / T / E)",
        "Cost USD (B / T / E)",
    )
    order = ("baseline", "tfidf", "embeddings")
    rows = []
    for task in inputs.tasks:
        iid, repo = task["instance_id"], task["repo"]
        number = iid.rsplit("-", 1)[1]
        listed = [LIST_NAMES[v] for v in LISTS if iid in inputs.shown[v]]
        runs = [inputs.runs.get(v, {}).get(iid) for v in order]
        rows.append(
            (
                f"[{iid}](https://github.com/{repo}/pull/{number})",
                repo,
                inputs.notes[iid],
                str(len(task["golden"])),
                ", ".join(listed) or "none",
                _per_run(runs, lambda r: "✓" if r["outcome"] == "resolved" else "✗"),
                _per_run(runs, lambda r: _num(r["reuse_recall"], ".2f")),
                _per_run(runs, lambda r: _num(r["cost_usd"], ".4f")),
            )
        )
    return _table(header, rows)


def _per_run(runs: list[dict[str, str] | None], fn: Callable[[dict[str, str]], str]) -> str:
    return " / ".join(NA if r is None else fn(r) for r in runs)


def _num(value: str, spec: str) -> str:
    return NA if value == "" else format(float(value), spec)


def _recall(x: dict) -> str:
    return _f(x["recall"], ".2f")


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _mean(rows: list[dict[str, str]], column: str) -> float | None:
    vals = [float(r[column]) for r in rows if r[column] != ""]
    return statistics.fmean(vals) if vals else None


def _sum(rows: list[dict[str, str]], column: str) -> float:
    return math.fsum(float(r[column]) for r in rows if r[column] != "")


def _gt(a: float | None, b: float | None) -> bool:
    return a is not None and b is not None and a > b


def _f(value: float | None, spec: str) -> str:
    return NA if value is None else format(value, spec)


def _rate(x: dict) -> str:
    return f"{100 * x['resolved'] / x['tasks']:.1f}%"


def _table(header: tuple[str, ...], rows: list[tuple[str, ...]]) -> str:
    lines = [header, ("---",) * len(header), *rows]
    # An unescaped | inside a cell would start a new column.
    return "\n".join(
        "| " + " | ".join(cell.replace("|", "\\|") for cell in cells) + " |" for cells in lines
    )
