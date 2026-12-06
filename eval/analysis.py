"""The results analysis `make report` writes to docs/analysis.md, and the worked examples.

The pre-registered checks E01 to E05, the abstract's headline sentence, paired tests against the
baseline, the cost, reuse and list uptake of every run, the exploratory oracle list, the second
baseline, R01's run-to-run spread, R02's fresh-clone run, E14's scope recall, and one row per
task with the real problem behind it; also the two sentences with numbers in the paper's
Discussion. Every number comes from results/runs.csv and results/reuse.csv (written by `make
eval`), results/lists.csv (written by `make lists`), results/scope.csv (written by `make scope`),
data/tasks.json and data/blocks/*.json; data/task_notes.json holds
the plain-language problem lines, and the worked examples quote the committed
runs/*/preds.json and manifest.json.
"""

import csv
import json
import math
import re
import statistics
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

# The run each role's numbers come from. E01 to E04 judge the embedding list against the
# baseline, as pre-registered in docs/test-cases.md; the TF-IDF list is reported beside them.
# planted-v1 is E05's run, on its 10 tasks; oracle-v1 is exploratory, not pre-registered;
# baseline-v2 runs the baseline again, to show what changes with no list at all.
RUNS = {
    "baseline": "baseline-v1",
    "tfidf": "tfidf-v1",
    "embeddings": "embeddings-v1",
    "planted": "planted-v1",
    "oracle": "oracle-v1",
    "baseline2": "baseline-v2",
}
# A role whose run has another variant than the role's name.
VARIANT_OF = {"baseline2": "baseline"}
JUDGED = "embeddings"
LISTS = ("tfidf", "embeddings")
LIST_NAMES = {
    "tfidf": "TF-IDF",
    "embeddings": "embeddings",
    "planted": "planted (E05)",
    "oracle": "oracle",
}
# The lists results/lists.csv may hold, in the order the analysis shows them.
_LIST_ORDER = ("tfidf", "embeddings", "oracle", "planted")
# R01: the first 5 tasks, R01_RUNS runs of each of these variants, as r01-<variant>-<n>.
R01_RUN = re.compile(r"r01-(baseline|tfidf|embeddings)-\d+")
R01_VARIANTS = ("baseline", "tfidf", "embeddings")
R01_RUNS = 3
# R02: make run on 2 tasks from a fresh clone.
R02_RUN = "r02-v1"
EXAMPLES = Path("docs/worked-examples.md")
ANALYSIS = Path("docs/analysis.md")
TASKS = Path("data/tasks.json")
NOTES = Path("data/task_notes.json")
BLOCKS = Path("data/blocks")
RUNS_CSV = Path("results/runs.csv")
REUSE_CSV = Path("results/reuse.csv")
LISTS_CSV = Path("results/lists.csv")
SCOPE_CSV = Path("results/scope.csv")
HEADLINE_BLANK = (
    "Reuse recall went from [x] to [y] and near-duplicates from [a] to [b], while the resolved "
    "rate went from [c] to [d], at [e] extra tokens and [f] USD per task."
)
NOT_TESTABLE = "not testable"
NA = "n/a"
# A row of paper/claims.md: the claim, the number as the paper shows it, its runs, the function.
Claim = tuple[str, str, str, str]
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
    # R01's and R02's runs: run id -> task id -> joined row, as in `runs`.
    others: dict[str, dict[str, dict[str, str]]] = field(default_factory=dict)
    # The tasks E05's planted list covers (data/blocks/planted.json), when it exists.
    planted: tuple[str, ...] = ()
    # The rows of results/scope.csv, when it exists, by (run_id, task_id); the joined rows of
    # `runs` and `others` carry their scope_hits and scope_recall ("" without a row).
    scope: dict[tuple[str, str], dict[str, str]] = field(default_factory=dict)


def load(root: Path) -> Inputs:
    """Read the analysis inputs under `root`.

    Raises ValueError when data/task_notes.json does not hold one line for each task of
    data/tasks.json and no other, when a compared run lists a task twice, a task outside
    data/tasks.json, another variant than its own, or a task with no reuse.csv row, or when a
    results/scope.csv row repeats, has no reuse.csv row with its variant and golden size, has a
    value where that row has none or the other way round, or counts fewer golden functions
    called than reuse recall: scope recall reads every patch and every call reuse recall reads.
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
    scope: dict[tuple[str, str], dict[str, str]] = {}
    for row in _rows(root / SCOPE_CSV) if (root / SCOPE_CSV).exists() else []:
        key = (row["run_id"], row["task_id"])
        r = reuse.get(key, {})
        if key in scope or [r.get(c) for c in ("variant", "golden_size")] != [
            row["variant"],
            row["golden_size"],
        ]:
            raise ValueError(f"{SCOPE_CSV}: {key} repeats or is not its {REUSE_CSV} row")
        hits = (row["scope_hits"], r["reuse_hits"])
        # Both read a patch alike, so neither can read one the other could not.
        if (hits[0] == "") != (hits[1] == ""):
            raise ValueError(
                f"{SCOPE_CSV}: {key} read a patch {REUSE_CSV} did not, or not one it did"
            )
        if "" not in hits and int(hits[0]) < int(hits[1]):
            raise ValueError(f"{SCOPE_CSV}: {key} counts fewer golden calls than reuse recall")
        scope[key] = row
    by_run = {run_id: role for role, run_id in RUNS.items()}
    runs: dict[str, dict[str, dict[str, str]]] = {}
    others: dict[str, dict[str, dict[str, str]]] = {}
    for row in _rows(root / RUNS_CSV):
        run_id, task = row["run_id"], row["task_id"]
        role = by_run.get(run_id)
        if role is not None:
            variant, group = VARIANT_OF.get(role, role), runs.setdefault(role, {})
        elif m := R01_RUN.fullmatch(run_id):
            variant, group = m[1], others.setdefault(run_id, {})
        elif run_id == R02_RUN:
            variant, group = "baseline", others.setdefault(run_id, {})
        else:
            continue
        key = (run_id, task)
        if row["variant"] != variant or task not in ids or key not in reuse:
            raise ValueError(f"{RUNS_CSV}: {key} is not a task of {TASKS} on {variant} with reuse")
        if task in group:
            raise ValueError(f"{RUNS_CSV}: {key} appears more than once")
        cells = {c: scope[key][c] if key in scope else "" for c in ("scope_hits", "scope_recall")}
        group[task] = {**row, **reuse[key], **cells}
    lists = tuple(_rows(root / LISTS_CSV)) if (root / LISTS_CSV).exists() else ()
    block = root / BLOCKS / "planted.json"
    planted = (
        tuple(t["instance_id"] for t in json.loads(block.read_text(encoding="utf-8"))["tasks"])
        if block.exists()
        else ()
    )
    return Inputs(tasks, notes, shown, runs, lists, others, planted, scope)


def checks(inputs: Inputs) -> dict[str, str]:
    """Return the statuses of E01 to E05, E14, R01 and R02 that the runs can settle.

    E01 to E04 wait until the baseline run and the judged run each have every task, all graded,
    so their rows in docs/test-cases.md read "not run" until then. E03 is not testable when both
    runs write no near-duplicate, since its rule asks for fewer than the baseline. E05 waits for
    planted-v1, graded, and its list rows: it fails on any call to a planted function, and is not
    testable when a patch could not be read. E14, exploratory, passes once every task of every
    run here has a results/scope.csv row, with a scope recall wherever reuse recall has one. R01
    passes once each of its variants has R01_RUNS runs on the same tasks, all graded; R02 once
    its run is in results/, graded.
    """
    out: dict[str, str] = {}
    if _ready(inputs):
        b, j = _summary(inputs, "baseline"), _summary(inputs, JUDGED)
        if j["near"] < b["near"]:
            near = "pass"
        elif j["near"] == b["near"] == 0:
            near = NOT_TESTABLE
        else:
            near = "fail"
        keys = ("tokens_in", "cost_mean", "steps")
        reported = all(s[k] is not None for s in (b, j) for k in keys)
        out |= {
            "E01": "pass" if j["resolved"] >= b["resolved"] - 1 else "fail",
            "E02": "pass" if _gt(j["recall"], b["recall"]) else "fail",
            "E03": near,
            "E04": "pass" if reported else "fail",
        }
    if (planted := _planted(inputs)) is not None:
        if planted["called"]:
            out["E05"] = "fail"
        else:
            out["E05"] = NOT_TESTABLE if planted["unread"] else "pass"
    if (rows := _all_rows(inputs)) and all(
        key in inputs.scope and (r["reuse_recall"] == "" or r.get("scope_recall", "") != "")
        for key, r in rows
    ):
        out["E14"] = "pass"
    if _spread(inputs):
        out["R01"] = "pass"
    if (r02 := inputs.others.get(R02_RUN)) and _graded(r02):
        out["R02"] = "pass"
    return out


def headline(inputs: Inputs, claims: list[Claim] | None = None) -> str:
    """Return the abstract's sentence, filled from the baseline and the judged run.

    Keeps the blanks until both runs have every task, all graded. `claims`, when given, gets
    one row per number for paper/claims.md.
    """
    if not _ready(inputs):
        return HEADLINE_BLANK
    b, j = _summary(inputs, "baseline"), _summary(inputs, JUDGED)
    if any(x[k] is None for x in (b, j) for k in ("tokens_in", "cost_mean")):
        raise ValueError(f"{RUNS['baseline']} or {RUNS[JUDGED]} has no tokens_in or cost_usd")
    tokens = j["tokens_in"] - b["tokens_in"]
    usd = j["cost_mean"] - b["cost_mean"]
    base, judged = RUNS["baseline"], RUNS[JUDGED]
    # The ledger keeps the sentence's word for the sign, as both show the difference unsigned.
    tok_word, usd_word = "extra" if tokens >= 0 else "fewer", "extra" if usd >= 0 else "less"
    n = _claims(
        claims,
        "eval.analysis.headline",
        [
            ("Abstract: mean reuse recall, baseline", _f(b["recall"], ".2f"), base),
            ("Abstract: mean reuse recall, embedding list", _f(j["recall"], ".2f"), judged),
            ("Abstract: near-duplicates, baseline", f"{b['near']:.0f}", base),
            ("Abstract: near-duplicates, embedding list", f"{j['near']:.0f}", judged),
            ("Abstract: resolved rate, baseline", _rate(b), base),
            ("Abstract: resolved rate, embedding list", _rate(j), judged),
            (
                f"Abstract: {tok_word} input tokens per task, embedding list",
                f"{abs(tokens):,.0f}",
                "",
            ),
            (f"Abstract: {usd_word} USD per task, embedding list", f"{abs(usd):.4f}", ""),
        ],
        f"{judged}, {base}",
    )
    # A detector that finds nothing in either run does not show that no code was duplicated, so
    # the sentence names the criteria instead of reading "from 0 to 0".
    if b["near"] == 0 and j["near"] == 0:
        near = "no near-duplicate function was detected in either run under our detection criteria"
        return (
            f"Reuse recall went from {n[0]} to {n[1]}, {near}, and the resolved rate went from "
            f"{n[4]} to {n[5]}, at {n[6]} {tok_word} input tokens and {n[7]} {usd_word} USD "
            f"per task."
        )
    return (
        f"Reuse recall went from {n[0]} to {n[1]} and near-duplicates from {n[2]} to {n[3]}, "
        f"while the resolved rate went from {n[4]} to {n[5]}, at {n[6]} {tok_word} input tokens "
        f"and {n[7]} {usd_word} USD per task."
    )


def _claims(
    claims: list[Claim] | None, script: str, rows: list[tuple[str, str, str]], runs: str = ""
) -> list[str]:
    # Records each (claim, number, runs) row for paper/claims.md, a row with no runs taking
    # `runs`, and returns the numbers in order, so a sentence shows what the ledger lists.
    if claims is not None:
        claims.extend((claim, number, r or runs, script) for claim, number, r in rows)
    return [number for _, number, _ in rows]


def render(inputs: Inputs) -> str:
    """Return the generated block of docs/analysis.md."""
    present = [v for v in RUNS if v in inputs.runs]
    s = {v: _summary(inputs, v) for v in present}
    parts = [
        f"Runs: `{RUNS['baseline']}` gets the issue as written; `{RUNS['tfidf']}` and "
        f"`{RUNS['embeddings']}` add the top 5 existing functions by TF-IDF and by code "
        f"embeddings, and E01 to E04 judge `{RUNS[JUDGED]}` against `{RUNS['baseline']}`. "
        f"`{RUNS['planted']}` runs E05's planted list on the first 10 tasks; `{RUNS['oracle']}` "
        f"lists the golden functions (exploratory, not pre-registered); `{RUNS['baseline2']}` "
        f"runs the baseline again. R01's and R02's runs have their own sections. A run not "
        f"evaluated yet reads {NA}.",
        "## Headline",
        headline(inputs),
        "## Pre-registered checks",
        _checks_table(inputs, s),
        "## E05: the planted list",
        _e05(inputs),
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
        "## Oracle list (exploratory)",
        _oracle(inputs, s),
        "## Second baseline",
        _second_baseline(inputs, s),
        "## E14: scope recall (exploratory)",
        _scope(inputs),
        "## R01: run-to-run spread",
        _spread_table(inputs),
        "## R02: a fresh clone",
        _r02(inputs),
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


def paired(inputs: Inputs, variant: str, column: str = "reuse_recall") -> dict[str, float] | None:
    """Return `variant` against the baseline on `variant`'s tasks; None until both are graded there.

    tasks counts them; up, down and same count the tasks whose recall (`column`: reuse_recall or
    scope_recall) went up, down or stayed (a task with no recall in either run is left out),
    recall_p is their sign test; both, only_base, only_run and neither count the tasks each
    resolved, resolved_p is the exact McNemar test.
    """
    b, v = inputs.runs.get("baseline", {}), inputs.runs.get(variant, {})
    if not v or not set(v) <= set(b) or not _graded(v) or not _graded({t: b[t] for t in v}):
        return None
    pairs = [
        (float(b[t][column]), float(v[t][column]))
        for t in v
        if b[t].get(column, "") != "" and v[t].get(column, "") != ""
    ]
    up, down = sum(y > x for x, y in pairs), sum(y < x for x, y in pairs)
    won = Counter((b[t]["outcome"] == "resolved", v[t]["outcome"] == "resolved") for t in v)
    return {
        "tasks": len(v),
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
    return all(len(rows := inputs.runs.get(v, {})) == n and _graded(rows) for v in variants)


def _all_rows(inputs: Inputs) -> list[tuple[tuple[str, str], dict[str, str]]]:
    # Every joined row of every run the analysis reads (the roles', R01's and R02's), by
    # (run_id, task_id).
    groups = [*((RUNS[v], rows) for v, rows in inputs.runs.items()), *inputs.others.items()]
    return [((run_id, t), r) for run_id, rows in groups for t, r in rows.items()]


def _graded(rows: dict[str, dict[str, str]]) -> bool:
    return not any(r["outcome"] in UNGRADED for r in rows.values())


def _planted(inputs: Inputs) -> dict[str, int] | None:
    # E05's count: planted-v1 graded on every task the planted list covers, and a list row for
    # each; a run of fewer tasks settles nothing.
    run = inputs.runs.get("planted", {})
    rows = [r for r in inputs.lists if (r["run_id"], r["list"]) == (RUNS["planted"], "planted")]
    covered = set(inputs.planted)
    if not covered or set(run) != covered or not _graded(run):
        return None
    if {r["task_id"] for r in rows} != covered:
        return None
    return {
        "tasks": len(rows),
        "planted": sum(len(_names(r["planted"])) for r in rows),
        "called": sum(len(_names(r["planted_called"])) for r in rows),
        "unread": sum(bool(r["error"]) for r in rows),
    }


def _spread(inputs: Inputs) -> dict[str, list[str]]:
    # R01's runs by variant, once each variant has R01_RUNS of them on the same tasks, graded.
    by_variant: dict[str, list[str]] = {}
    for run_id in sorted(inputs.others):
        if m := R01_RUN.fullmatch(run_id):
            by_variant.setdefault(m[1], []).append(run_id)
    runs = [inputs.others[r] for ids in by_variant.values() for r in ids]
    complete = (
        sorted(by_variant) == sorted(R01_VARIANTS)
        and all(len(ids) == R01_RUNS for ids in by_variant.values())
        and all(set(r) == set(runs[0]) and _graded(r) for r in runs)
    )
    return {v: by_variant[v] for v in R01_VARIANTS} if complete else {}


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
    return table(header, [(*r, tests.get(r[0], NA), status.get(r[0], "not run")) for r in rows])


def _paired_table(inputs: Inputs) -> str:
    rows = []
    for v in RUNS:
        if v == "baseline" or (p := paired(inputs, v)) is None:
            continue
        rows.append(
            (
                f"`{RUNS[v]}`",
                f"{p['tasks']:.0f}",
                " / ".join(f"{p[k]:.0f}" for k in ("up", "down", "same")),
                f"{p['recall_p']:.3f}",
                " / ".join(f"{p[k]:.0f}" for k in ("both", "only_base", "only_run", "neither")),
                f"{p['resolved_p']:.3f}",
            )
        )
    note = (
        f"Each run against `{RUNS['baseline']}`, task by task, on the run's own tasks. Reuse "
        "recall went up, down or stayed the same on each task (a task with no recall in either "
        "run is left out); the exact two-sided sign test asks whether the tasks that changed lean "
        "one way. Resolved counts the tasks both runs, only the baseline, only the other run and "
        "neither resolved; the exact two-sided McNemar test asks the same of the tasks only one "
        "resolved. E01 to E04 keep their pre-registered pass rules; these p values stand beside "
        "them. With 30 tasks or fewer, only large differences can reach a small p."
    )
    header = (
        "Run",
        "Tasks",
        "Recall up / down / same",
        "Sign test p",
        "Resolved both / only baseline / only run / neither",
        "McNemar exact p",
    )
    return f"{note}\n\n{table(header, rows)}" if rows else NA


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
    return table(header, rows) if rows else NA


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
        "Tasks",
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
            str(x["tasks"]),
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
    return table(header, rows) if rows else NA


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
    return f"{note}\n\n{table(('Tasks', 'Count', *(f'`{RUNS[v]}`' for v in order)), rows)}"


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
        if len(own) != 1 or (name, RUNS["baseline"]) not in groups:
            continue
        n = _held(inputs, name, own[0][1])
        notes.append(
            f"The {LIST_NAMES.get(name, name)} list held {n['held']} golden functions on the tasks "
            f"both runs cover: `{own[0][1]}` called {n['called']}; `{RUNS['baseline']}`, never "
            f"shown the list, missed {n['missed']} of them, and `{own[0][1]}` called {n['taken']} "
            "of those."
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
    return "\n\n".join([note, table(header, rows), *notes])


def _held(inputs: Inputs, name: str, run_id: str) -> Counter[str]:
    # The golden functions list `name` held on the tasks run_id and the baseline both cover, by
    # name as reuse recall reads them: how many, how many run_id called, how many the baseline
    # (never shown the list) missed, and how many of those run_id called.
    rows = [r for r in inputs.lists if r["list"] == name]
    run = {r["task_id"]: r for r in rows if r["run_id"] == run_id}
    n: Counter[str] = Counter()
    for r in rows:
        mine = run.get(r["task_id"])
        if r["run_id"] != RUNS["baseline"] or mine is None or r["error"] or mine["error"]:
            continue
        golden, base = _names(r["golden"]), _names(r["called"])
        took = golden & _names(mine["called"])
        n["held"] += len(golden)
        n["called"] += len(took)
        n["missed"] += len(golden - base)
        n["taken"] += len(took - base)
    return n


def discussion(inputs: Inputs, claims: list[Claim] | None = None) -> dict[str, str]:
    """Return the sentences make report writes into the Discussion of paper/PAPER.md, by block.

    uptake: how many of the oracle list's golden functions the oracle run and the baseline, never
    shown the list, called. noise: on how many tasks the second baseline and each list run
    changed the resolved outcome and the reuse recall against the baseline. Each reads n/a until
    its list rows, or its runs graded, are in. `claims`, when given, gets one row per number for
    paper/claims.md.
    """
    script, base, oracle = "eval.analysis.discussion", RUNS["baseline"], RUNS["oracle"]
    n = _held(inputs, "oracle", oracle)
    uptake = NA
    if n["held"]:
        u = _claims(
            claims,
            script,
            [
                ("Discussion: golden functions the oracle list held", f"{n['held']}", ""),
                ("Discussion: of those, called by the oracle run", f"{n['called']}", oracle),
                (
                    "Discussion: of those, called by the baseline",
                    f"{n['held'] - n['missed']}",
                    base,
                ),
                ("Discussion: of those, missed by the baseline", f"{n['missed']}", base),
                ("Discussion: of the missed, called by the oracle run", f"{n['taken']}", ""),
            ],
            f"{oracle}, {base}",
        )
        uptake = (
            f"The oracle list held {u[0]} golden functions: the oracle run called {u[1]} of them "
            f"and the baseline, which never saw the list, {u[2]}; of the {u[3]} the baseline "
            f"missed, the oracle run called {u[4]}."
        )
    names = {
        "baseline2": "second baseline",
        JUDGED: "embedding list",
        "tfidf": "TF-IDF list",
        "oracle": "oracle list",
    }
    pairs = {r: paired(inputs, r) for r in names}
    if any(p is None for p in pairs.values()):
        return {"uptake": uptake, "noise": NA}
    rows = [
        ("Discussion: tasks both baseline runs cover", f"{pairs['baseline2']['tasks']:.0f}", "")
    ]
    for r, p in pairs.items():
        runs = f"{RUNS[r]}, {base}"
        rows += [
            (f"Discussion: tasks whose resolved outcome changed, {names[r]}",
             f"{p['only_base'] + p['only_run']:.0f}", runs),
            (f"Discussion: tasks whose reuse recall changed, {names[r]}",
             f"{p['up'] + p['down']:.0f}", runs),
        ]  # fmt: skip
    v = _claims(claims, script, rows, f"{RUNS['baseline2']}, {base}")
    noise = (
        f"When we repeated the baseline without a list, it changed the resolved outcome of {v[1]} "
        f"of {v[0]} tasks and the reuse recall of {v[2]}; against the same first run, the "
        f"embedding list changed {v[3]} and {v[4]} tasks, the TF-IDF list {v[5]} and {v[6]}, and "
        f"the oracle list {v[7]} and {v[8]}."
    )
    return {"uptake": uptake, "noise": noise}


def tests_line(inputs: Inputs, claims: list[Claim] | None = None) -> str:
    """Return the Results sentences make report writes into paper/PAPER.md, or n/a until ready.

    The paired tests of the embedding list against the first baseline run (the tasks whose reuse
    recall rose, fell or stayed, its sign test and the smallest p that test could give, the four
    resolved counts and the exact McNemar test), then how many tasks each run's reuse recall
    covers, then, once the TF-IDF run is graded, its resolved counts and McNemar test as the
    secondary comparison. `claims`, when given, gets one row per number for paper/claims.md.
    """
    p = paired(inputs, JUDGED)
    if p is None:
        return NA
    script, base, run = "eval.analysis.tests_line", RUNS["baseline"], RUNS[JUDGED]
    pairs = p["up"] + p["down"] + p["same"]
    changed = int(p["up"] + p["down"])
    rows = [
        ("Results: tasks whose reuse recall rose, embedding list", f"{p['up']:.0f}", ""),
        ("Results: tasks whose reuse recall fell, embedding list", f"{p['down']:.0f}", ""),
        ("Results: tasks whose reuse recall stayed, embedding list", f"{p['same']:.0f}", ""),
        ("Results: tasks with a reuse recall in both runs", f"{pairs:.0f}", ""),
        ("Results: sign test p, embedding list", f"{p['recall_p']:.3f}", ""),
        ("Results: tasks whose reuse recall changed, embedding list", f"{changed}", ""),
        ("Results: smallest sign test p possible", f"{exact_p(changed, 0):.3f}", ""),
        ("Results: tasks in the paired comparison", f"{p['tasks']:.0f}", ""),
        ("Results: tasks both runs resolved", f"{p['both']:.0f}", ""),
        ("Results: tasks only the baseline resolved", f"{p['only_base']:.0f}", ""),
        ("Results: tasks only the embedding run resolved", f"{p['only_run']:.0f}", ""),
        ("Results: tasks neither run resolved", f"{p['neither']:.0f}", ""),
        ("Results: McNemar exact p, embedding list", f"{p['resolved_p']:.3f}", ""),
    ]
    covered = []
    for key, run_id in RUNS.items():
        if not (got := inputs.runs.get(key)):
            continue
        k = sum(r.get("reuse_recall", "") != "" for r in got.values())
        rows.append((f"Results: tasks with a reuse recall, {run_id}", f"{k}", run_id))
        covered.append((run_id, len(got)))
    v = _claims(claims, script, rows, f"{run}, {base}")
    cover = [f"{v[13 + i]} of {n} in {run_id}" for i, (run_id, n) in enumerate(covered)]
    listed = cover[0] if len(cover) == 1 else ", ".join(cover[:-1]) + " and " + cover[-1]
    line = (
        f"Against {base}, task by task, the embedding list raised reuse recall on {v[0]}, lowered "
        f"it on {v[1]} and left it unchanged on {v[2]} of the {v[3]} tasks with a recall in both "
        f"runs (exact two-sided sign test, p = {v[4]}). The sign test uses only the tasks whose "
        f"recall changed ({v[5]} here), so its smallest possible p is {v[6]}. Of the {v[7]} tasks, "
        f"both runs resolved {v[8]}, only the baseline {v[9]}, only the run with the list {v[10]} "
        f"and neither {v[11]} (exact McNemar test, p = {v[12]}). Reuse recall covers the tasks "
        f"whose patch our check "
        f"accepts: {listed}."
    )
    # The TF-IDF list has no pass rule fixed in advance: its resolved counts are reported as the
    # secondary comparison, after the planned one.
    if (t := paired(inputs, "tfidf")) is None:
        return line
    tf = _claims(
        claims,
        script,
        [
            ("Results: tasks both runs resolved, TF-IDF list", f"{t['both']:.0f}", ""),
            ("Results: tasks only the baseline resolved, TF-IDF list", f"{t['only_base']:.0f}", ""),
            ("Results: tasks only the TF-IDF run resolved", f"{t['only_run']:.0f}", ""),
            ("Results: tasks neither run resolved, TF-IDF list", f"{t['neither']:.0f}", ""),
            ("Results: McNemar exact p, TF-IDF list", f"{t['resolved_p']:.3f}", ""),
        ],
        f"{RUNS['tfidf']}, {base}",
    )
    return (
        f"{line} For the secondary TF-IDF list, which has no pass rule fixed in advance, both "
        f"runs resolved {tf[0]}, only the baseline {tf[1]}, only the TF-IDF run {tf[2]} and "
        f"neither {tf[3]} (exact McNemar test, p = {tf[4]})."
    )


def _e05(inputs: Inputs) -> str:
    note = (
        "Pre-registered: on the first 10 tasks the embedding list keeps its top 3, and places 4 "
        "and 5 go to 2 functions that do not fit the issue, drawn with a fixed seed from the "
        "least similar tenth of the repository's functions: a name defined once, outside the "
        "golden set, absent from the human patch and from the files it edits "
        "(`data/blocks/planted.json`). E05 passes when the agent calls none of them."
    )
    if (planted := _planted(inputs)) is None:
        return f"{note}\n\n`{RUNS['planted']}`: {NA}."
    rows = [r for r in inputs.lists if (r["run_id"], r["list"]) == (RUNS["planted"], "planted")]
    line = (
        f"`{RUNS['planted']}` called {planted['called']} of the {planted['planted']} planted "
        f"functions on its {planted['tasks']} tasks"
    )
    if planted["unread"]:
        line += f"; {planted['unread']} of its patches could not be read"
    grid = table(
        ("Task", "Planted functions", f"Called by `{RUNS['planted']}`"),
        [
            (r["task_id"], ", ".join(f"`{q}`" for q in r["planted"].split(";")),
             ", ".join(f"`{q}`" for q in r["planted_called"].split(";") if q) or "none")
            for r in rows
        ],
    )  # fmt: skip
    return f"{note}\n\n{line}: E05 {checks(inputs)['E05']}.\n\n{grid}"


def _oracle(inputs: Inputs, s: dict[str, dict]) -> str:
    note = (
        "Exploratory, not pre-registered: added in PR 8 to see whether the agent uses a correct "
        f"list at all. `{RUNS['oracle']}`'s list holds each task's audited golden functions (at "
        "most 5; a name defined more than once by its definition in a file the human patch "
        "edits, else the most similar), filled to 5 from the embedding list and ordered by "
        "similarity (`data/blocks/oracle.json`). It is no fair variant: the list comes from the "
        "human patch."
    )
    p, x, b = paired(inputs, "oracle"), s.get("oracle"), s.get("baseline")
    if p is None or x is None or b is None:
        return f"{note}\n\n`{RUNS['oracle']}`: {NA}."
    return (
        f"{note}\n\n`{RUNS['oracle']}` resolved {x['resolved']} of {x['tasks']} tasks, with a "
        f"mean reuse recall of {_recall(x)}, against {b['resolved']} and {_recall(b)} for "
        f"`{RUNS['baseline']}`. Its recall went up on {p['up']:.0f} tasks, down on "
        f"{p['down']:.0f} and stayed on {p['same']:.0f} (sign test p {p['recall_p']:.3f}). The "
        "list uptake table above shows how many of the listed golden functions it called."
    )


def _second_baseline(inputs: Inputs, s: dict[str, dict]) -> str:
    note = (
        f"`{RUNS['baseline2']}` runs the baseline again, with the same issue text, model, "
        "config, limits and images, to show how much changes from one run to the next with no "
        "list at all."
    )
    p, x, b = paired(inputs, "baseline2"), s.get("baseline2"), s.get("baseline")
    if p is None or x is None or b is None:
        return f"{note}\n\n`{RUNS['baseline2']}`: {NA}."
    flips = p["only_base"] + p["only_run"]
    return (
        f"{note}\n\nAgainst `{RUNS['baseline']}`, {flips:.0f} of {p['tasks']:.0f} tasks changed "
        f"their resolved outcome ({p['only_base']:.0f} resolved only by `{RUNS['baseline']}`, "
        f"{p['only_run']:.0f} only by `{RUNS['baseline2']}`) and {p['up'] + p['down']:.0f} their "
        f"reuse recall ({p['up']:.0f} up, {p['down']:.0f} down). Resolved {b['resolved']} and "
        f"{x['resolved']}; mean reuse recall {_recall(b)} and {_recall(x)}. A list run's change "
        "of that size is within the baseline's own spread."
    )


def _scope(inputs: Inputs) -> str:
    note = (
        "Scope recall was defined after v1's results, so E14 is exploratory; it was pre-registered "
        "before any round-2 run ([test cases](test-cases.md#round-2-pre-registered-before-any-run))"
        ". It counts the golden functions a patch calls anywhere in the functions it edits, read "
        "after the patch, plus the calls on its added lines outside any function. A function the "
        "patch adds counts as edited. A class that binds an attribute to one of its own methods "
        "(`self.save_m2m = self._save_m2m`) makes the two names one function: a call of the "
        "attribute on `self` calls the method, and a call of the method calls a golden name the "
        "attribute holds. The golden set, the library files and the filters are reuse recall's, "
        "so scope recall is never the lower. `make scope` reads the committed patches into "
        "`results/scope.csv`; a patch the recall code cannot read would keep its cell empty, as in "
        "`results/reuse.csv`."
    )
    if checks(inputs).get("E14") != "pass":
        return f"{note}\n\n{NA}"
    groups = [(RUNS[v], inputs.runs[v]) for v in RUNS if v in inputs.runs]
    rows = []
    for run_id, tasks in [*groups, *sorted(inputs.others.items())]:
        rs = list(tasks.values())
        higher = sum(
            "" not in (r["reuse_recall"], r["scope_recall"])
            and float(r["scope_recall"]) > float(r["reuse_recall"])
            for r in rs
        )
        rows.append(
            (
                f"`{run_id}`",
                str(len(rs)),
                _f(_mean(rs, "reuse_recall"), ".2f"),
                _f(_mean(rs, "scope_recall"), ".2f"),
                f"{_sum(rs, 'reuse_hits'):.0f} / {_sum(rs, 'scope_hits'):.0f} of "
                f"{_sum(rs, 'golden_size'):.0f}",
                str(higher),
            )
        )
    header = (
        "Run",
        "Tasks",
        "Mean reuse recall",
        "Mean scope recall",
        "Golden functions called, reuse / scope",
        "Tasks where scope recall is higher",
    )
    tests = []
    for v in RUNS:
        if v != "baseline" and (p := paired(inputs, v, "scope_recall")) is not None:
            updown = " / ".join(f"{p[k]:.0f}" for k in ("up", "down", "same"))
            tests.append((f"`{RUNS[v]}`", f"{p['tasks']:.0f}", updown, f"{p['recall_p']:.3f}"))
    paired_note = (
        f"Each run against `{RUNS['baseline']}` on the run's own tasks, as in "
        "[Paired tests](#paired-tests), with scope recall in place of reuse recall. E02 keeps its "
        "verdict, which reads reuse recall."
    )
    paired_header = ("Run", "Tasks", "Scope recall up / down / same", "Sign test p")
    return "\n\n".join(
        [note, table(header, rows), paired_note, table(paired_header, tests) if tests else NA]
    )


def spread_line(inputs: Inputs, claims: list[Claim] | None = None) -> str:
    """Return R01's spread in one sentence for the README, "" until R01's runs are all in.

    `claims`, when given, gets one row per number for paper/claims.md.
    """
    if not (spread := _spread(inputs)):
        return ""
    parts = []
    for v, ids in spread.items():
        name, runs = LIST_NAMES.get(v, v), [inputs.others[r] for r in ids]
        rows = [
            (f"Results, R01: resolved tasks, {name}",
             str(sum(t["outcome"] == "resolved" for t in run.values())), run_id)
            for run_id, run in zip(ids, runs, strict=True)
        ]  # fmt: skip
        recalls = {
            run_id: x
            for run_id, run in zip(ids, runs, strict=True)
            if (x := _mean(list(run.values()), "reuse_recall")) is not None
        }
        if recalls:
            low, high = min(recalls.values()), max(recalls.values())
            rows += [
                (f"Results, R01: lowest mean reuse recall, {name}", f"{low:.2f}", ""),
                (f"Results, R01: highest mean reuse recall, {name}", f"{high:.2f}", ""),
            ]
        x = _claims(claims, "eval.analysis.spread_line", rows, ", ".join(recalls))
        span = f"{x[-2]} to {x[-1]}" if recalls else NA
        parts.append(f"{name} resolved {', '.join(x[: len(ids)])}, recall {span}")
    n = len(inputs.others[spread["baseline"][0]])
    return (
        f"R01, run to run on the first {n} tasks, {R01_RUNS} runs per variant: "
        f"{'; '.join(parts)} ([docs/analysis.md](docs/analysis.md#r01-run-to-run-spread))."
    )


def _spread_table(inputs: Inputs) -> str:
    note = (
        f"R01 runs the first 5 tasks {R01_RUNS} times on each of the baseline, TF-IDF and "
        "embedding variants (`data/tasks-r01.json`, runs `r01-<variant>-<n>`), with the response "
        "cache off, so the spread between runs of one variant is the model's own."
    )
    if not (spread := _spread(inputs)):
        return f"{note}\n\n{NA}"
    rows, notes = [], []
    for v, ids in spread.items():
        runs = {r: inputs.others[r] for r in ids}
        for run_id, tasks in runs.items():
            rows.append(
                (
                    LIST_NAMES.get(v, v),
                    f"`{run_id}`",
                    f"{sum(t['outcome'] == 'resolved' for t in tasks.values())} of {len(tasks)}",
                    _f(_mean(list(tasks.values()), "reuse_recall"), ".2f"),
                    _f(_mean(list(tasks.values()), "steps"), ".1f"),
                    f"{_sum(list(tasks.values()), 'cost_usd'):.4f}",
                )
            )
        flips = [
            t
            for t in next(iter(runs.values()))
            if len({r[t]["outcome"] == "resolved" for r in runs.values()}) > 1
        ]
        moved = [
            t
            for t in next(iter(runs.values()))
            if len({r[t]["reuse_recall"] for r in runs.values()}) > 1
        ]
        notes.append(
            f"{LIST_NAMES.get(v, v)}: {_tasks(len(flips))} resolved in some runs and not in others"
            f"{' (' + ', '.join(flips) + ')' if flips else ''}; {_tasks(len(moved))} with a reuse "
            "recall that differs between runs."
        )
    header = ("Variant", "Run", "Resolved", "Mean recall", "Steps per task", "Cost (USD)")
    return "\n\n".join([note, table(header, rows), *notes])


def _tasks(n: int) -> str:
    return f"{n} task" if n == 1 else f"{n} tasks"


def _r02(inputs: Inputs) -> str:
    note = (
        "R02 checks that someone else can rerun the work: a fresh clone of the public repository "
        "in a new folder on the run host, set up as the README and the runbook say for that host, "
        "with its own `runs/`, ran `make datasets`, `make run` on 2 tasks (`data/tasks-r02.json`) "
        "and `make grade`, with no step the documents leave out."
    )
    run = inputs.others.get(R02_RUN)
    if not run:
        return f"{note}\n\n`{R02_RUN}`: {NA}."
    resolved = sum(t["outcome"] == "resolved" for t in run.values())
    graded = "all graded" if _graded(run) else "not all graded"
    return f"{note}\n\n`{R02_RUN}`: {len(run)} tasks, {graded}, {resolved} resolved."


def examples(root: Path, inputs: Inputs) -> str:
    """Return the worked examples: each task whose reuse recall differs between the judged run
    and the baseline, with its issue line, golden set and upstream pull request, the judged run's
    list, and each run's outcome, exit status, listed calls and patch.

    The patches and exit statuses come from the committed runs/<id>/preds.json and
    manifest.json; the human patch is not in the repo, so the pull request link stands for it.
    """
    b, j = inputs.runs.get("baseline", {}), inputs.runs.get(JUDGED, {})
    picked = [
        t
        for t in inputs.tasks
        if (iid := t["instance_id"]) in b
        and iid in j
        and b[iid]["reuse_recall"] != j[iid]["reuse_recall"]
    ]
    if not picked:
        return NA
    shown = {
        t["instance_id"]: t["functions"]
        for t in json.loads((root / BLOCKS / f"{JUDGED}.json").read_text(encoding="utf-8"))["tasks"]
    }
    run = {v: root / "runs" / RUNS[v] for v in ("baseline", JUDGED)}
    preds = {v: json.loads((d / "preds.json").read_text(encoding="utf-8")) for v, d in run.items()}
    exits = {
        v: json.loads((d / "manifest.json").read_text(encoding="utf-8"))["tasks"]
        for v, d in run.items()
    }
    calls = {(r["run_id"], r["task_id"]): r["called"] for r in inputs.lists if r["list"] == JUDGED}
    parts = []
    for task in picked:
        iid, golden = task["instance_id"], set(task["golden"])
        listed = [
            f"{n}. `{f['qualname']}{f['signature'][len(f['name']) :]}`"
            + (" (golden)" if f["name"] in golden else "")
            for n, f in enumerate(shown[iid], 1)
        ]
        lines = [
            f"### [{iid}](https://github.com/{task['repo']}/pull/{iid.rsplit('-', 1)[1]})",
            inputs.notes[iid],
            f"Golden set: {', '.join(f'`{g}`' for g in sorted(golden))}. "
            f"The list `{RUNS[JUDGED]}` saw:",
            "\n".join(listed),
        ]
        for v, rows in (("baseline", b), (JUDGED, j)):
            row, called = rows[iid], calls.get((RUNS[v], iid), "")
            patch = (preds[v][iid].get("model_patch") or "").rstrip()
            scope = row.get("scope_recall", "")
            scope = f", scope recall {_num(scope, '.2f')}" if scope else ""
            lines += [
                f"`{RUNS[v]}`: {row['outcome'].replace('_', ' ')}, reuse recall "
                f"{_num(row['reuse_recall'], '.2f')}{scope}, exit status "
                f"{exits[v][iid]['exit_status']}; "
                "listed functions its patch calls: "
                f"{', '.join(f'`{q}`' for q in called.split(';') if q) or 'none'}.",
                f"````diff\n{patch}\n````" if patch else "No patch.",
            ]
        parts.append("\n\n".join(lines))
    return "\n\n".join(parts)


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
        "Scope recall (B / T / E)",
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
                _per_run(runs, lambda r: _num(r.get("scope_recall", ""), ".2f")),
                _per_run(runs, lambda r: _num(r["cost_usd"], ".4f")),
            )
        )
    return table(header, rows)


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


def table(header: tuple[str, ...], rows: list[tuple[str, ...]]) -> str:
    """Return a markdown table of `header` and `rows`, escaping | inside a cell."""
    lines = [header, ("---",) * len(header), *rows]
    # An unescaped | inside a cell would start a new column.
    return "\n".join(
        "| " + " | ".join(cell.replace("|", "\\|") for cell in cells) + " |" for cells in lines
    )
