import csv
import json
from pathlib import Path

import pytest

from eval import round2

TASKS = [f"o__r-{n}" for n in range(1, 9)]
VARIANTS = ("baseline-r2", "embeddings-r2", "examples-r2", "search-r2")
# Each task's scope and reuse recall per variant, the same in its 3 runs. Against baseline-r2's
# 0.5, embeddings-r2 goes up on all 8 tasks; examples-r2 goes up on 4 against embeddings-r2's
# 0.75 and down on 4; search-r2 goes up on 6 and down on 2.
RECALL = {
    "baseline-r2": [0.5] * 8,
    "embeddings-r2": [0.75] * 8,
    "examples-r2": [1.0] * 4 + [0.5] * 4,
    "search-r2": [1.0] * 6 + [0.0] * 2,
}
# Resolved runs per variant: the first 4 tasks' 3 runs, 12 of 24, but 11 for examples-r2.
RESOLVED = {v: 12 for v in VARIANTS} | {"examples-r2": 11}


def _rows() -> list[dict[str, str]]:
    rows = []
    for v in VARIANTS:
        left = RESOLVED[v]
        for n, task in enumerate(TASKS):
            for rep in (1, 2, 3):
                recall = str(RECALL[v][n])
                resolved = left > 0 and n < 4
                left -= resolved
                rows.append(
                    {
                        "run_id": f"r2-{n + 1:03d}-{v.removesuffix('-r2')}-{rep}",
                        "task_index": str(n + 1),
                        "variant": v,
                        "rep": str(rep),
                        "attempt": "1",
                        "task_id": task,
                        "outcome": "resolved" if resolved else "unresolved",
                        "resolved": str(resolved),
                        "steps": "5",
                        "tokens_in": "1000",
                        "tokens_out": "100",
                        "cost_usd": "0.001",
                        "reuse_recall": recall,
                        # The last task has no strict golden set.
                        "golden_strict_size": "0" if n == 7 else "1",
                        "reuse_recall_strict": "" if n == 7 else recall,
                        "scope_recall": recall,
                    }
                )
    return rows


def _write(root: Path, rows: list[dict[str, str]], **meta: object) -> None:
    folder = root / round2.RESULTS
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "runs.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    covered = len({r["task_id"] for r in rows})
    counts = {"tasks": len(TASKS), "covered": covered, "runs": len(rows)}
    record = counts | {"ended": True, "stopped": None, "inputs_sha256": {}} | meta
    (folder / "round.json").write_text(json.dumps(record), encoding="utf-8")
    tasks = root / round2.TASKS
    tasks.parent.mkdir(parents=True, exist_ok=True)
    tasks.write_text(json.dumps({"tasks": [{"instance_id": t} for t in TASKS]}), "utf-8")


def test_T38_sign_tests_with_holm_and_the_e18_margin(tmp_path: Path) -> None:
    rows = _rows()
    # A run whose patch the recall code could not read: its empty cells count as 0.
    last = next(r for r in rows if r["run_id"] == "r2-008-baseline-3")
    last |= {"reuse_recall": "", "scope_recall": "", "reuse_recall_strict": ""}
    _write(tmp_path, rows)
    r = round2.load(tmp_path)
    assert r is not None and r.covered == TASKS and r.ended
    assert round2.per_task(r, "baseline-r2", "scope_recall")[TASKS[7]] == pytest.approx(1 / 3)
    e15 = round2.compare(r, "embeddings-r2", "baseline-r2", "scope_recall")
    assert (e15["up"], e15["down"], e15["same"]) == (8, 0, 0)
    assert e15["p"] == pytest.approx(2 / 2**8)
    e16 = round2.compare(r, "examples-r2", "embeddings-r2", "scope_recall")
    assert (e16["up"], e16["down"], e16["same"], e16["p"]) == (4, 4, 0, 1.0)
    e17 = round2.compare(r, "search-r2", "baseline-r2", "scope_recall")
    assert (e17["up"], e17["down"]) == (6, 2)
    assert e17["p"] == pytest.approx(2 * (1 + 8 + 28) / 2**8)
    adjusted = round2.holm({"E15": e15["p"], "E16": e16["p"], "E17": e17["p"]})
    assert adjusted == pytest.approx({"E15": 3 * e15["p"], "E16": 1.0, "E17": 2 * e17["p"]})
    # E15 passes Holm's correction; E16 has as many tasks down as up; E17's mean is higher but
    # its sign test is not. examples-r2 resolves 11 of 24 runs, below 50 % minus 3 points.
    assert round2.checks(r) == {"E15": "pass", "E16": "fail", "E17": "fail", "E18": "fail"}
    section = round2.render(r)
    for row in (
        "| E15 | `embeddings-r2` | `baseline-r2` | 0.75 / 0.48 | 8 / 0 / 0 | 0.008 | 0.023 "
        "| pass |",
        "| E16 | `examples-r2` | `embeddings-r2` | 0.75 / 0.75 | 4 / 4 / 0 | 1.000 | 1.000 "
        "| fail |",
        "| E17 | `search-r2` | `baseline-r2` | 0.75 / 0.48 | 6 / 2 / 0 | 0.289 | 0.578 | fail |",
        "| `examples-r2` | 45.8% | 0.75 | 0.79 | 0.75 | 0.0010 | 1,000 | 100 | 5.0 |",
    ):
        assert row in section
    assert "8 of 8 tasks covered; the round covered every task." in section
    assert "baseline's minus 3 points (47.0%): fail." in section
    # One more resolved run puts examples-r2 at 12 of 24, within the margin.
    fixed = next(r for r in rows if r["run_id"] == "r2-004-examples-3")
    fixed |= {"outcome": "resolved", "resolved": "True"}
    _write(tmp_path, rows)
    assert round2.checks(round2.load(tmp_path))["E18"] == "pass"


def test_T38_no_status_before_the_round_ends(tmp_path: Path) -> None:
    rows = [r for r in _rows() if r["task_id"] in TASKS[:5]]
    _write(tmp_path, rows, ended=False)
    r = round2.load(tmp_path)
    assert r is not None and round2.checks(r) == {}
    section = round2.render(r)
    assert "5 of 8 tasks covered; the round goes on" in section
    assert "| E15 | `embeddings-r2` | `baseline-r2` | 0.75 / 0.50 | 5 / 0 / 0 |" in section
    assert section.count("| not run |") == 3
    _write(tmp_path, rows, stopped="spend_cap")
    assert "partial: the round stopped at its budget (spend_cap)" in round2.render(
        round2.load(tmp_path)
    )
    assert round2.load(tmp_path / "none") is None
    assert "No round-2 run is evaluated yet" in round2.render(None)


def test_T38_rows_that_do_not_fit_raise(tmp_path: Path) -> None:
    rows = _rows()
    _write(tmp_path, [r for r in rows if r["run_id"] != "r2-003-search-2"])
    with pytest.raises(ValueError, match=r"not one row per run for \['o__r-3 search-r2'\]"):
        round2.load(tmp_path)
    _write(tmp_path, rows, covered=7)
    with pytest.raises(ValueError, match="does not count the rows"):
        round2.load(tmp_path)
    resolved = [r | {"resolved": ""} if r["run_id"] == "r2-001-baseline-1" else r for r in rows]
    _write(tmp_path, resolved)
    with pytest.raises(ValueError, match="r2-001-baseline-1: resolved is ''"):
        round2.checks(round2.load(tmp_path))


def _round(scope: dict[str, list[float]]) -> round2.Round:
    # A round that has ended, its tasks covered, each variant's 3 runs of a task alike: scope and
    # reuse recall as given (0.5 where not), every run resolved.
    n = len(next(iter(scope.values())))
    ids = [f"t{i}" for i in range(n)]
    runs = {
        (t, v): [
            {"run_id": f"{t}-{v}-{rep}", "rep": str(rep), "resolved": "True"}
            | {"scope_recall": str(x), "reuse_recall": str(x)}
            for rep in (1, 2, 3)
        ]
        for v in VARIANTS
        for t, x in zip(ids, scope.get(v, [0.5] * n), strict=True)
    }
    return round2.Round(ids, ids, True, None, runs)


def test_T38_each_part_of_the_pass_rule() -> None:
    # embeddings-r2 below the baseline on all 11 tasks: significant, but down.
    r = _round({"embeddings-r2": [0.25] * 11})
    e15 = round2.compare(r, "embeddings-r2", "baseline-r2", "scope_recall")
    assert (e15["up"], e15["down"], e15["same"]) == (0, 11, 0)
    assert round2.checks(r)["E15"] == "fail"
    # Up on 10 tasks by 0.01, down on 1 by 0.5: up beats down and passes Holm (both p 0.0117,
    # adjusted 0.035: the running maximum carries E15's to E16), yet the mean is lower.
    r = _round({"embeddings-r2": [0.51] * 10 + [0.0]})
    e15 = round2.compare(r, "embeddings-r2", "baseline-r2", "scope_recall")
    assert (e15["up"], e15["down"]) == (10, 1) and e15["mean"] < e15["against"]
    adjusted = round2.holm(
        {e: round2.compare(r, v, a, "scope_recall")["p"] for e, (v, a) in round2.CHECKS.items()}
    )
    assert adjusted == pytest.approx({"E15": 0.03515625, "E16": 0.03515625, "E17": 1.0})
    assert round2.checks(r) == {"E15": "fail", "E16": "fail", "E17": "fail", "E18": "pass"}
    # search-r2 equals the baseline everywhere: every task the same, p 1.
    e17 = round2.compare(r, "search-r2", "baseline-r2", "scope_recall")
    assert (e17["up"], e17["down"], e17["same"], e17["p"]) == (0, 0, 11, 1.0)
    # Holm with ties, by name, and a running maximum that binds twice.
    assert round2.holm({"E15": 0.01, "E16": 0.012, "E17": 0.012}) == pytest.approx(
        {"E15": 0.03, "E16": 0.03, "E17": 0.03}
    )


def test_T38_an_end_that_does_not_fit_the_rows_raises(tmp_path: Path) -> None:
    partial = [r for r in _rows() if r["task_id"] in TASKS[:5]]
    for rows, meta in (
        (partial, {"ended": True}),
        (partial, {"ended": True, "stopped": "max_tasks"}),
        (_rows(), {"stopped": "spend_cap"}),
        (_rows(), {"ended": False}),
    ):
        _write(tmp_path, rows, **meta)
        with pytest.raises(ValueError, match="tasks covered"):
            round2.load(tmp_path)
