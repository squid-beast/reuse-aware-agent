"""E19's section of docs/analysis.md (docs/test-cases.md, "E19"), from results/round2/models.csv.

Offline, as all of make report: the rows `make round2-models-eval` wrote where the trajectories
are, round 2's 12 runs of its first task and E19's 8. E19 is exploratory: it has no pass rule
and is reported once every one of its runs has a row.
"""

import csv
from pathlib import Path

from eval import analysis

RESULTS = Path("results/round2/models.csv")
PREFIX = "e19-"
E19_RUNS = 8


def load(root: Path) -> list[dict[str, str]] | None:
    """Return the rows of `root`/results/round2/models.csv, or None before there are any."""
    path = root / RESULTS
    if not path.exists():
        return None
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def checks(rows: list[dict[str, str]] | None) -> dict[str, str]:
    """Return E19's status: pass once each of its 8 runs has a row; none before."""
    if rows is None:
        return {}
    e19 = [r for r in rows if r["run_id"].startswith(PREFIX)]
    return {"E19": "pass"} if len(e19) == E19_RUNS else {}


def render(rows: list[dict[str, str]] | None) -> str:
    """Return E19's section: one line per run of round 2's first task, by model and variant."""
    head = "## E19: other models on round 2's first task (exploratory)"
    if rows is None:
        return (
            f"{head}\n\nNo E19 run is evaluated yet: `make round2-models-eval` writes "
            "`results/round2/models.csv` ([test cases](test-cases.md"
            "#e19-pre-registered-before-any-e19-run))."
        )
    task = rows[0]["task_id"]
    intro = (
        f"Round 2's first task, `{task}`, run once per variant with each E19 model, next to "
        "round 2's runs of it with the round's model. One run per variant and model shows how "
        "each model works on this task; it measures no effect. `find_existing` counts the "
        "commands that name it and the ones its environment answered: only search-r2's "
        "environment answers, and only a command on its own. An empty recall is a patch the "
        "recall code cannot read."
    )
    header = (
        "Model",
        "Variant",
        "Run",
        "Outcome",
        "Steps",
        "Cost (USD)",
        "Reuse recall",
        "Scope recall",
        "find_existing tried / answered",
    )
    body = [
        (
            _model(r["model"]),
            f"`{r['variant']}`",
            r["rep"],
            r["outcome"],
            r["steps"],
            f"{float(r['cost_usd']):.4f}",
            _recall(r["reuse_recall"]),
            _recall(r["scope_recall"]),
            f"{r['find_existing_tries']} / {r['find_existing_answers']}",
        )
        for r in rows
    ]
    return f"{head}\n\n{intro}\n\n{analysis.table(header, body)}"


def _model(name: str) -> str:
    # "anthropic/claude-opus-5-5" reads as Opus 5.5.
    family, major, minor = name.removeprefix("anthropic/claude-").split("-")
    return f"{family.title()} {major}.{minor}"


def _recall(cell: str) -> str:
    return "n/a" if cell == "" else f"{float(cell):.2f}"
