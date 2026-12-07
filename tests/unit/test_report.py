import dataclasses
import json
import re
import shutil
from pathlib import Path

import pytest

# Import the module, not its names, so a test can swap TEST_CASES.
from eval import analysis, report, scope

FIXTURES = Path(__file__).parent / "fixtures"
# Times and a timestamp the report must never copy into its output.
JUNIT_TIMES = ("0.987", "12.345", "2026-01-02")
RESULTS_HEADER = (
    "| Run | Variant | Tasks | Resolved % | Reuse recall | Strict recall | Near-duplicates | Steps "
    "| Tokens in | Tokens out | Cost (USD) | Latency p50 (ms) |\n"
    "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
)
# fixtures/runs.csv and fixtures/reuse.csv: one run, two tasks. Recall 1.0 and 0.4; only the
# second task has a strict set (recall 0.5); one resolved; steps 12 and 20; tokens in 150,000
# and 250,002, out 3,000 and 5,002; cost 0.25 and 0.5; latency p50 800 and 1000 ms.
SAMPLE_TABLE = (
    f"{report.RESULTS_NOTE}\n\n{RESULTS_HEADER}\n"
    "| run-01 | tfidf | 2 | 50.0 | 0.70 | 0.50 | 1 | 16.0 | 200,001 | 4,001 | 0.75 | 900 |"
)


def _case(name: str, child: str = "") -> str:
    return f'<testcase classname="tests.unit.test_x" name="{name}" time="0.987">{child}</testcase>'


def _junit(path: Path, cases: str) -> Path:
    # Same shape as pytest's junit file.
    path.write_text(
        '<?xml version="1.0" encoding="utf-8"?><testsuites name="pytest tests">'
        '<testsuite name="pytest" time="12.345" timestamp="2026-01-02T03:04:05.678901+00:00">'
        f"{cases}</testsuite></testsuites>\n",
        encoding="utf-8",
    )
    return path


def _outside(text: str) -> str:
    # Everything outside the generated blocks, with each block cut down to its name.
    return re.sub(r"<!-- (\w+):start -->.*?<!-- \1:end -->", r"<\1>", text, flags=re.S)


def _block(path: Path, name: str) -> str:
    text = path.read_text(encoding="utf-8")
    return text.split(f"<!-- {name}:start -->")[1].split(f"<!-- {name}:end -->")[0].strip()


def _paper_and_results(
    root: Path, paper: str = "<!-- results:start -->\n<!-- results:end -->\n"
) -> None:
    # The other files build reads: paper/PAPER.md, and results/ with header-only CSV files.
    (root / "paper").mkdir()
    (root / "paper" / "PAPER.md").write_text(paper, encoding="utf-8")
    (root / "results").mkdir()
    for name in ("runs.csv", "reuse.csv"):
        header = (FIXTURES / name).read_text(encoding="utf-8").splitlines()[0]
        (root / "results" / name).write_text(header + "\n", encoding="utf-8")


def _csv(path: Path, rows: list[dict[str, str]]) -> None:
    # Rows under the header already in `path`; a column a row leaves out stays empty.
    header = path.read_text(encoding="utf-8").splitlines()[0]
    lines = [",".join(row.get(c, "") for c in header.split(",")) for row in rows]
    path.write_text("\n".join([header, *lines]) + "\n", encoding="utf-8")


def test_status_per_suite(tmp_path: Path) -> None:
    unit = _junit(
        tmp_path / "junit.xml",
        _case("test_T03_a")
        + _case("test_T04_a", "<skipped/>")
        + _case("test_T07_a")
        + _case("test_T07_b", "<error/>")
        + _case("test_without_id"),
    )
    integration = _junit(
        tmp_path / "junit-integration.xml",
        _case("test_T03_b", "<failure/>") + _case("test_T04_b"),
    )
    host = _junit(
        tmp_path / "junit-host.xml",
        _case("test_T03_c", "<skipped/>") + _case("test_T26_a"),
    )
    # Rows from before the host suite: a suite a row lacks is not run.
    previous = {
        "T01": {"integration": "pass", "unit": "not run"},
        "T02": {"integration": "not run", "unit": "pass"},
    }

    after_unit = report.update_status(previous, "unit", report.suite_status(unit))
    # T01 keeps its integration result; T02's unit test is gone, so T02 is dropped.
    assert after_unit == {
        "T01": {"host": "not run", "integration": "pass", "unit": "not run"},
        "T03": {"host": "not run", "integration": "not run", "unit": "pass"},
        "T04": {"host": "not run", "integration": "not run", "unit": "skip"},
        "T07": {"host": "not run", "integration": "not run", "unit": "fail"},
    }

    after_both = report.update_status(after_unit, "integration", report.suite_status(integration))
    assert after_both == {
        "T03": {"host": "not run", "integration": "fail", "unit": "pass"},
        "T04": {"host": "not run", "integration": "pass", "unit": "skip"},
        "T07": {"host": "not run", "integration": "not run", "unit": "fail"},
    }
    # The x86_64 host's suite fills its own column and keeps the other machine's results.
    after_host = report.update_status(after_both, "host", report.suite_status(host))
    assert after_host == {
        "T03": {"host": "skip", "integration": "fail", "unit": "pass"},
        "T04": {"host": "not run", "integration": "pass", "unit": "skip"},
        "T07": {"host": "not run", "integration": "not run", "unit": "fail"},
        "T26": {"host": "pass", "integration": "not run", "unit": "not run"},
    }
    assert list(after_host) == sorted(after_host)
    shown = {tid: report.combined_status(row.values()) for tid, row in after_host.items()}
    assert shown == {"T03": "fail", "T04": "pass", "T07": "fail", "T26": "pass"}
    assert report.combined_status(["not run", "not run"]) == "not run"


def test_replace_block_missing_marker() -> None:
    with pytest.raises(ValueError, match="results:end"):
        report.replace_block("<!-- results:start -->\nbody\n", "results", "x")
    with pytest.raises(ValueError, match="tests:start"):
        report.replace_block("<!-- tests:end -->\n", "tests", "x")


def test_T17_report_offline_idempotent(tmp_path: Path) -> None:
    (tmp_path / "docs").mkdir()
    (tmp_path / "reports").mkdir()
    _junit(
        tmp_path / "reports" / "junit.xml",
        _case("test_T10_a") + _case("test_T01_a", "<failure/>") + _case("test_T05_a", "<skipped/>"),
    )
    _junit(tmp_path / "reports" / "junit-integration.xml", _case("test_T05_b"))
    _junit(
        tmp_path / "reports" / "junit-host.xml",
        _case("test_T26_a") + _case("test_T27_a", "<skipped/>"),
    )
    readme = tmp_path / "README.md"
    cases = tmp_path / "docs" / "test-cases.md"
    status = tmp_path / "reports" / "test-status.json"
    paper = tmp_path / "paper" / "PAPER.md"
    _paper_and_results(tmp_path, "# Paper\n\n<!-- results:start -->\nSTALE\n<!-- results:end -->\n")
    paper_before = paper.read_text(encoding="utf-8")
    readme.write_text(
        "# Title\n\nIntro, with a | pipe.\n\n<!-- results:start -->\nSTALE\n<!-- results:end -->\n"
        "\nMiddle.\n\n<!-- tests:start -->\nSTALE\n<!-- tests:end -->\n\nEnd.\n",
        encoding="utf-8",
    )
    cases.write_text(
        "# Test cases\n\nIntro.\n\n<!-- status:start -->\nSTALE\n<!-- status:end -->\n\nEnd.\n",
        encoding="utf-8",
    )
    before = {path: path.read_text(encoding="utf-8") for path in (readme, cases)}

    def run() -> list[bytes]:
        for suite in ("unit", "integration", "host"):
            report.main(["status", "--suite", suite], root=tmp_path)
        report.main([], root=tmp_path)
        return [path.read_bytes() for path in (readme, cases, status, paper)]

    first = run()
    assert run() == first

    assert json.loads(status.read_text(encoding="utf-8")) == {
        "T01": {"host": "not run", "integration": "not run", "unit": "fail"},
        "T05": {"host": "not run", "integration": "pass", "unit": "skip"},
        "T10": {"host": "not run", "integration": "not run", "unit": "pass"},
        "T26": {"host": "pass", "integration": "not run", "unit": "not run"},
        "T27": {"host": "skip", "integration": "not run", "unit": "not run"},
    }
    shown = (("T10", "pass"), ("T01", "fail"), ("T05", "pass"), ("T26", "pass"), ("T27", "skip"))
    for path, old in before.items():
        text = path.read_text(encoding="utf-8")
        assert _outside(text) == _outside(old)
        assert "STALE" not in text
        for tid, want in (*shown, ("E01", "not run")):
            assert re.search(rf"^\| {tid} \|.*\| {want} \|$", text, re.M), (path.name, tid, want)
    readme_text = readme.read_text(encoding="utf-8")
    # The CSV files have no data row.
    assert _block(readme, "results") == _block(paper, "results") == "No runs yet."
    assert _outside(paper.read_text(encoding="utf-8")) == _outside(paper_before)
    assert f"3 pass, 1 fail, 1 skip, {len(report.TEST_CASES) - 5} not run." in readme_text
    for output in first:
        text = output.decode("utf-8")
        assert "time=" not in text and "timestamp" not in text
        assert not any(value in text for value in JUNIT_TIMES)


def test_unknown_status_id_raises(tmp_path: Path) -> None:
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "test-status.json").write_text(
        json.dumps(
            {
                "T10": {"integration": "not run", "unit": "pass"},
                "T99": {"integration": "not run", "unit": "pass"},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"no row in TEST_CASES: T99$"):
        report.build(tmp_path)


def test_missing_inputs_raise(tmp_path: Path) -> None:
    # An empty root: no junit file to record, no runs to read. Both fail instead of writing.
    with pytest.raises(FileNotFoundError, match="junit.xml"):
        report.main(["status", "--suite", "unit"], root=tmp_path)
    with pytest.raises(FileNotFoundError, match="runs.csv"):
        report.build(tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_table_escapes_pipe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(report, "TEST_CASES", [("T01", "a | b", "set up", "expected", "passes")])
    (tmp_path / "docs").mkdir()
    (tmp_path / "README.md").write_text(
        "<!-- results:start -->\n<!-- results:end -->\n<!-- tests:start -->\n<!-- tests:end -->\n",
        encoding="utf-8",
    )
    (tmp_path / "docs" / "test-cases.md").write_text(
        "<!-- status:start -->\n<!-- status:end -->\n", encoding="utf-8"
    )
    _paper_and_results(tmp_path)
    report.build(tmp_path)
    assert "| T01 | a \\| b | expected | not run |" in (tmp_path / "README.md").read_text()


def test_T18_report_from_sample_runs(tmp_path: Path) -> None:
    (tmp_path / "docs").mkdir()
    (tmp_path / "README.md").write_text(
        "<!-- results:start -->\n<!-- results:end -->\n<!-- tests:start -->\n<!-- tests:end -->\n",
        encoding="utf-8",
    )
    (tmp_path / "docs" / "test-cases.md").write_text(
        "<!-- status:start -->\n<!-- status:end -->\n", encoding="utf-8"
    )
    _paper_and_results(tmp_path)
    for name in ("runs.csv", "reuse.csv"):
        shutil.copy(FIXTURES / name, tmp_path / "results" / name)
    report.main([], root=tmp_path)
    assert _block(tmp_path / "README.md", "results") == SAMPLE_TABLE
    assert _block(tmp_path / "paper" / "PAPER.md", "results") == SAMPLE_TABLE


def test_results_table_per_run_and_variant(tmp_path: Path) -> None:
    _paper_and_results(tmp_path)
    runs, reuse = tmp_path / "results" / "runs.csv", tmp_path / "results" / "reuse.csv"

    def row(run_id: str, variant: str, task_id: str, **cells: str) -> dict[str, str]:
        return {"run_id": run_id, "variant": variant, "task_id": task_id, **cells}

    paid = {"tokens_in": "100", "tokens_out": "10", "cost_usd": "0.5"}
    _csv(
        runs,
        [
            # r2's t1 patch did not apply and has no harness grade, so it has no reuse values
            # and r2's resolved share is unknown, although its t2 is resolved.
            row("r2", "tfidf", "t1", outcome="patch_error", **paid),
            # r1 was not graded; its t2 row has no steps and no latency, which the means skip.
            row(
                "r1",
                "baseline",
                "t1",
                outcome="not_graded",
                steps="4",
                latency_p50_ms="500",
                **paid,
            ),
            row("r1", "baseline", "t2", outcome="no_patch", **paid),
            row("r2", "tfidf", "t2", outcome="resolved", **paid),
        ],
    )
    reuse_rows = [
        row("r2", "tfidf", "t1"),
        row("r1", "baseline", "t1", reuse_recall="0.5", near_duplicates="2"),
        row("r1", "baseline", "t2", reuse_recall="0", reuse_recall_strict="0", near_duplicates="0"),
        row("r2", "tfidf", "t2"),
    ]
    _csv(reuse, reuse_rows)
    assert report.results_table(tmp_path).split("\n")[2:] == [
        *RESULTS_HEADER.split("\n"),
        "| r1 | baseline | 2 | not graded | 0.25 | 0.00 | 2 | 4.0 | 100 | 10 | 1.00 | 500 |",
        "| r2 | tfidf | 2 | not graded | n/a | n/a | n/a | n/a | 100 | 10 | 1.00 | n/a |",
    ]

    # The two files must list the same (run_id, task_id) rows, with the same variant.
    for broken in (
        reuse_rows[1:],
        [{**reuse_rows[0], "variant": "baseline"}, *reuse_rows[1:]],
        [*reuse_rows, reuse_rows[0]],
    ):
        _csv(reuse, broken)
        with pytest.raises(ValueError, match="reuse.csv"):
            report.results_table(tmp_path)

    # A misspelt outcome is an error, not a silent "not resolved".
    _csv(reuse, reuse_rows[:1])
    _csv(runs, [row("r2", "tfidf", "t1", outcome="resolvd", **paid)])
    with pytest.raises(ValueError, match="resolvd"):
        report.results_table(tmp_path)


# The analysis: two tasks; per variant, one row per task of (outcome, recall, near-duplicates,
# tokens in, cost in USD).
ANALYSIS_TASKS = ("django__django-1", "psf__requests-2")


def _analysis_root(root: Path, runs: dict[str, list[tuple[str, str, str, str, str]]]) -> None:
    (root / "docs").mkdir()
    (root / "README.md").write_text(
        "# T\n\n<!-- headline:start -->\nOLD\n<!-- headline:end -->\n\n<!-- results:start -->\n"
        "<!-- results:end -->\n\n<!-- tests:start -->\n<!-- tests:end -->\n",
        encoding="utf-8",
    )
    (root / "docs" / "test-cases.md").write_text(
        "<!-- status:start -->\n<!-- status:end -->\n", encoding="utf-8"
    )
    (root / "docs" / "analysis.md").write_text(
        "# A\n\n<!-- analysis:start -->\n<!-- analysis:end -->\n", encoding="utf-8"
    )
    _paper_and_results(
        root,
        "Abstract. <!-- headline:start -->OLD<!-- headline:end --> End.\n\n"
        "<!-- results:start -->\n<!-- results:end -->\n\n"
        "T. <!-- tests:start -->OLD<!-- tests:end -->\n\n"
        "A. <!-- uptake:start -->OLD<!-- uptake:end --> "
        "B. <!-- noise:start -->OLD<!-- noise:end -->\n",
    )
    (root / "paper" / "claims.md").write_text(
        "# C\n\n<!-- claims:start -->\n<!-- claims:end -->\n", encoding="utf-8"
    )
    run_rows, reuse_rows = [], []
    for variant, rows in runs.items():
        run_id = analysis.RUNS[variant]
        for task, (outcome, recall, near, tokens, cost) in zip(ANALYSIS_TASKS, rows, strict=True):
            base = {"run_id": run_id, "task_id": task, "variant": variant}
            run_rows.append(
                {**base, "outcome": outcome, "steps": "10", "llm_calls": "10", "tokens_in": tokens}
                | {"tokens_out": "100", "cost_usd": cost, "latency_p50_ms": "900"}
            )
            reuse_rows.append(
                {**base, "golden_size": "2", "reuse_hits": "1", "reuse_recall": recall}
                | {"near_duplicates": near, "new_functions": near}
            )
    _csv(root / "results" / "runs.csv", run_rows)
    _csv(root / "results" / "reuse.csv", reuse_rows)
    (root / "data" / "blocks").mkdir(parents=True)
    tasks = [
        {"instance_id": ANALYSIS_TASKS[0], "repo": "django/django", "golden": ["a", "b"]},
        {"instance_id": ANALYSIS_TASKS[1], "repo": "psf/requests", "golden": ["c"]},
    ]
    (root / "data" / "tasks.json").write_text(json.dumps({"tasks": tasks}), encoding="utf-8")
    shown = {"tfidf": ANALYSIS_TASKS[1], "embeddings": ANALYSIS_TASKS[0]}
    for variant, hit in shown.items():
        blocks = [
            {"instance_id": t, "golden_hits": ["x"] if t == hit else []} for t in ANALYSIS_TASKS
        ]
        (root / "data" / "blocks" / f"{variant}.json").write_text(
            json.dumps({"tasks": blocks}), encoding="utf-8"
        )
    notes = {ANALYSIS_TASKS[0]: "Django: a bug.", ANALYSIS_TASKS[1]: "Requests: another bug."}
    (root / "data" / "task_notes.json").write_text(json.dumps({"tasks": notes}), encoding="utf-8")


def _status(text: str, tid: str) -> str:
    return re.search(rf"^\| {tid} \|.*\| ([^|]+) \|$", text, re.M).group(1)


def test_T17_analysis_checks_headline_and_tasks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # No R01 runs here: a stand-in line shows where the shared results block links docs/.
    line = "R01 ([docs/analysis.md](docs/analysis.md#r01-run-to-run-spread))."
    monkeypatch.setattr(analysis, "spread_line", lambda inputs, claims=None: line)
    _analysis_root(
        tmp_path,
        {
            "baseline": [
                ("resolved", "1.0", "0", "1000", "0.01"),
                ("unresolved", "0.5", "0", "2000", "0.03"),
            ],
            "tfidf": [
                ("unresolved", "0.0", "0", "1200", "0.02"),
                ("resolved", "0.5", "0", "2200", "0.03"),
            ],
            "embeddings": [
                ("resolved", "1.0", "0", "1500", "0.02"),
                ("unresolved", "1.0", "0", "2500", "0.04"),
            ],
        },
    )
    files = [
        tmp_path / p
        for p in (
            "README.md",
            "docs/test-cases.md",
            "docs/analysis.md",
            "paper/PAPER.md",
            "paper/claims.md",
        )
    ]
    report.build(tmp_path)
    first = [p.read_bytes() for p in files]
    report.build(tmp_path)
    assert [p.read_bytes() for p in files] == first

    sentence = (
        "Reuse recall went from 0.75 to 1.00, no near-duplicate function was detected in either "
        "run under our detection criteria, and the resolved rate went from 50.0% to 50.0%, at 500 "
        "extra input tokens and 0.0100 extra USD per task."
    )
    assert _block(tmp_path / "README.md", "headline") == sentence
    paper = (tmp_path / "paper" / "PAPER.md").read_text(encoding="utf-8")
    assert f"Abstract. <!-- headline:start -->{sentence}<!-- headline:end --> End." in paper
    # Both runs are graded, so the paired tests are written into the Results.
    assert "T. <!-- tests:start -->Against baseline-v1, task by task," in paper
    # No oracle list rows and no second baseline here, so the Discussion's sentences wait.
    assert "A. <!-- uptake:start -->n/a<!-- uptake:end --> B. <!-- noise:start -->n/a" in paper
    # The README links docs/ from the repo root, the paper from paper/.
    assert line in _block(tmp_path / "README.md", "results")
    assert "R01 ([docs/analysis.md](../docs/analysis.md#r01-run-to-run-spread))." in paper
    claims = _block(tmp_path / "paper" / "claims.md", "claims")
    assert claims.startswith("| claim | number | run_id | script |")
    for row in (
        "| Abstract: mean reuse recall, baseline | 0.75 | baseline-v1 | eval.analysis.headline |",
        "| Abstract: extra input tokens per task, embedding list | 500 | embeddings-v1, "
        "baseline-v1 | eval.analysis.headline |",
        "| Results table: Resolved % | 50.0 | embeddings-v1 | eval.report.results_table |",
    ):
        assert row in claims
    assert claims.index("Abstract:") < claims.index("Results table:")
    cases = (tmp_path / "docs" / "test-cases.md").read_text(encoding="utf-8")
    want = {"E01": "pass", "E02": "pass", "E03": "not testable", "E04": "pass", "E05": "not run"}
    assert {tid: _status(cases, tid) for tid in want} == want
    assert "1 not testable." in (tmp_path / "README.md").read_text(encoding="utf-8")
    block = _block(tmp_path / "docs" / "analysis.md", "analysis")
    assert (
        "| [django__django-1](https://github.com/django/django/pull/1) | django/django | "
        "Django: a bug. | 2 | embeddings | ✓ / ✗ / ✓ | 1.00 / 0.00 / 1.00 | n/a / n/a / n/a | "
        "0.0100 / 0.0200 / 0.0200 |"
    ) in block
    assert "| psf/requests | Requests: another bug. | 1 | TF-IDF | ✗ / ✓ / ✗ |" in block
    # Paired, against the baseline: embeddings' recall rose on one task and held on the other,
    # tfidf's fell on one; tfidf and the baseline each resolved a task the other did not.
    assert "| `tfidf-v1` | 2 | 0 / 1 / 1 | 1.000 | 0 / 1 / 1 / 0 | 1.000 |" in block
    assert "| `embeddings-v1` | 2 | 1 / 0 / 1 | 1.000 | 1 / 0 / 0 / 1 | 1.000 |" in block
    assert "| 1 of 2 | 1 of 2 | 1 of 2 | McNemar exact p 1.000 | pass |" in block
    assert "| 0.75 | 1.00 | 0.25 | sign test p 1.000 | pass |" in block
    assert "`embeddings-v1` +500 input tokens and +0.0100 USD" in block


def _row(task: str, outcome: str = "resolved", recall: str = "0.5", near: str = "0") -> dict:
    return {
        "task_id": task,
        "outcome": outcome,
        "reuse_recall": recall,
        "near_duplicates": near,
        "reuse_recall_strict": "",
        "new_functions": near,
        "reuse_hits": "1",
        "golden_size": "2",
        "tokens_in": "1000",
        "tokens_out": "100",
        "cost_usd": "0.01",
        "steps": "5",
        "llm_calls": "5",
    }


def _inputs(baseline: list[dict], judged: list[dict] | None) -> analysis.Inputs:
    tasks = [{"instance_id": t, "repo": "o/r", "golden": ["a"]} for t in ANALYSIS_TASKS]
    runs = {"baseline": {r["task_id"]: r for r in baseline}}
    if judged is not None:
        runs[analysis.JUDGED] = {r["task_id"]: r for r in judged}
    notes = dict.fromkeys(ANALYSIS_TASKS, "note")
    return analysis.Inputs(tasks, notes, {"tfidf": set(), "embeddings": set()}, runs)


@pytest.mark.parametrize(
    ("judged", "baseline_near", "want"),
    [
        # Two resolved fewer than the baseline: E01 fails.
        ([("unresolved", "0.5", "0"), ("unresolved", "0.5", "0")], "0", {"E01": "fail"}),
        # Lower recall: E02 fails; equal recall fails too, as the rule asks for higher.
        ([("resolved", "0.4", "0"), ("resolved", "0.5", "0")], "0", {"E02": "fail"}),
        ([("resolved", "0.5", "0"), ("resolved", "0.5", "0")], "0", {"E02": "fail"}),
        # More near-duplicates fails E03; fewer passes it; a tie above 0 fails it.
        ([("resolved", "0.5", "1"), ("resolved", "0.5", "0")], "0", {"E03": "fail"}),
        ([("resolved", "0.5", "0"), ("resolved", "0.5", "0")], "1", {"E03": "pass"}),
        ([("resolved", "0.5", "1"), ("resolved", "0.5", "0")], "1", {"E03": "fail"}),
    ],
)
def test_T17_analysis_rules(
    judged: list[tuple[str, str, str]], baseline_near: str, want: dict[str, str]
) -> None:
    baseline = [_row(ANALYSIS_TASKS[0], near=baseline_near), _row(ANALYSIS_TASKS[1])]
    rows = [_row(t, *cells) for t, cells in zip(ANALYSIS_TASKS, judged, strict=True)]
    got = analysis.checks(_inputs(baseline, rows))
    assert {k: got[k] for k in want} == want


def test_T17_analysis_waits_for_both_graded_runs() -> None:
    baseline = [_row(t) for t in ANALYSIS_TASKS]
    alone = _inputs(baseline, None)
    assert analysis.checks(alone) == {}
    assert analysis.headline(alone) == analysis.HEADLINE_BLANK
    assert (
        "| E01 | Resolved tasks | At least the baseline's count minus 1 | 2 of 2 | n/a | n/a "
        "| n/a | not run |" in analysis.render(alone)
    )
    ungraded = _inputs(baseline, [_row(ANALYSIS_TASKS[0], "patch_error"), _row(ANALYSIS_TASKS[1])])
    assert analysis.checks(ungraded) == {}
    assert analysis.headline(ungraded) == analysis.HEADLINE_BLANK


@pytest.mark.parametrize(
    ("a", "b", "p"),
    [
        # embeddings-v1 against baseline-v1: recall up on 1 task, down on 3.
        (1, 3, 0.625),
        (3, 1, 0.625),
        (0, 5, 0.0625),
        (1, 9, 0.021484375),
        (2, 2, 1.0),
        # No task changed, or one did: nothing to test.
        (0, 0, 1.0),
        (1, 0, 1.0),
    ],
)
def test_T17_exact_paired_p(a: int, b: int, p: float) -> None:
    assert analysis.exact_p(a, b) == pytest.approx(p, abs=1e-12)


def test_T17_paired_counts_skip_tasks_without_recall() -> None:
    baseline = [_row(ANALYSIS_TASKS[0], recall=""), _row(ANALYSIS_TASKS[1], "unresolved", "0.5")]
    judged = [_row(ANALYSIS_TASKS[0], "unresolved", "1.0"), _row(ANALYSIS_TASKS[1], recall="0.0")]
    got = analysis.paired(_inputs(baseline, judged), analysis.JUDGED)
    assert got == {
        "tasks": 2,
        "up": 0,
        "down": 1,
        "same": 0,
        "recall_p": 1.0,
        "both": 0,
        "only_base": 1,
        "only_run": 1,
        "neither": 0,
        "resolved_p": 1.0,
    }
    assert analysis.paired(_inputs(baseline, None), analysis.JUDGED) is None


def test_T17_headline_claims_keep_the_sign() -> None:
    base = [_row(t) for t in ANALYSIS_TASKS]
    cheaper = [_row(t) | {"tokens_in": "400", "cost_usd": "0.004"} for t in ANALYSIS_TASKS]
    claims: list[analysis.Claim] = []
    sentence = analysis.headline(_inputs(base, cheaper), claims)
    assert sentence.endswith("at 600 fewer input tokens and 0.0060 less USD per task.")
    assert [c[:2] for c in claims[-2:]] == [
        ("Abstract: fewer input tokens per task, embedding list", "600"),
        ("Abstract: less USD per task, embedding list", "0.0060"),
    ]


def test_T17_headline_names_near_duplicates_when_found() -> None:
    # Zero in both runs names the detection criteria; a count above zero keeps the numbers.
    base = [_row(t) for t in ANALYSIS_TASKS]
    found = [_row(t, near="1") for t in ANALYSIS_TASKS]
    assert "near-duplicates from 0 to 2," in analysis.headline(_inputs(base, found))
    assert "no near-duplicate function was detected" in analysis.headline(_inputs(base, base))


def test_T17_tests_line_reports_tfidf_as_secondary() -> None:
    t0, t1 = ANALYSIS_TASKS
    base = [_row(t0), _row(t1, "unresolved", "1.0")]
    inputs = _inputs(base, [_row(t0), _row(t1, "unresolved", "1.0")])
    # TF-IDF resolves t1 as well: both 1, only the baseline 0, only TF-IDF 1, neither 0.
    tfidf = {r["task_id"]: r for r in (_row(t0), _row(t1, "resolved", "1.0"))}
    inputs = dataclasses.replace(inputs, runs={**inputs.runs, "tfidf": tfidf})
    claims: list[analysis.Claim] = []
    got = analysis.tests_line(inputs, claims)
    assert got.endswith(
        "For the secondary TF-IDF list, which has no pass rule fixed in advance, both runs "
        "resolved 1, only the baseline 0, only the TF-IDF run 1 and neither 0 (exact McNemar "
        "test, p = 1.000)."
    )
    assert [c[1] for c in claims[-5:]] == ["1", "0", "1", "0", "1.000"]
    assert claims[-1][2:] == ("tfidf-v1, baseline-v1", "eval.analysis.tests_line")


def test_T17_discussion_sentences() -> None:
    t0, t1 = ANALYSIS_TASKS
    base = [_row(t0), _row(t1, "unresolved", "1.0")]
    inputs = _inputs(base, None)
    assert analysis.discussion(inputs) == {"uptake": "n/a", "noise": "n/a"}
    # Against the baseline: baseline2 flips t0 and lowers its recall; embeddings changes
    # nothing; tfidf flips t1 and moves both recalls; oracle flips both and moves no recall.
    others = {
        "baseline2": [_row(t0, "unresolved", "0.0"), _row(t1, "unresolved", "1.0")],
        analysis.JUDGED: base,
        "tfidf": [_row(t0, recall="1.0"), _row(t1, recall="0.0")],
        "oracle": [_row(t0, "unresolved"), _row(t1, recall="1.0")],
    }
    runs = {**inputs.runs, **{v: {r["task_id"]: r for r in rows} for v, rows in others.items()}}

    def row(run_id: str, task: str, golden: str, called: str, error: str = "") -> dict[str, str]:
        cells = {"golden": golden, "called": called, "error": error}
        return {"run_id": run_id, "list": "oracle", "task_id": task, **cells}

    # t0: the oracle run calls both golden functions, the baseline one; t1's oracle patch was
    # rejected, so t1 is left out.
    lists = (
        row("baseline-v1", t0, "C.a;C.b", "C.a"),
        row("oracle-v1", t0, "C.a;C.b", "C.a;C.b"),
        row("baseline-v1", t1, "c", ""),
        row("oracle-v1", t1, "c", "", "rejected"),
    )
    claims: list[analysis.Claim] = []
    got = analysis.discussion(dataclasses.replace(inputs, runs=runs, lists=lists), claims)
    # One claims row per number, each with its runs.
    uptake, noise = ["2", "2", "1", "1", "1"], ["2", "1", "1", "0", "0", "1", "2", "2", "0"]
    assert [c[1] for c in claims] == uptake + noise
    assert claims[0] == (
        "Discussion: golden functions the oracle list held",
        "2",
        "oracle-v1, baseline-v1",
        "eval.analysis.discussion",
    )
    assert claims[-1][:3] == (
        "Discussion: tasks whose reuse recall changed, oracle list",
        "0",
        "oracle-v1, baseline-v1",
    )
    assert got == {
        "uptake": "The oracle list held 2 golden functions: the oracle run called 2 of them and "
        "the baseline, which never saw the list, 1; of the 1 the baseline missed, the oracle run "
        "called 1.",
        "noise": "When we repeated the baseline without a list, it changed the resolved outcome "
        "of 1 of 2 tasks and the reuse recall of 1; against the same first run, the embedding list "
        "changed 0 and 0 tasks, the TF-IDF list 1 and 2, and the oracle list 2 and 0.",
    }


def test_T17_tests_line() -> None:
    t0, t1 = ANALYSIS_TASKS
    base = [_row(t0), _row(t1, "unresolved", "1.0")]
    assert analysis.tests_line(_inputs(base, None)) == "n/a"
    # The list run raises t0's recall and resolves t1; t1's patch has no recall in that run.
    judged = [_row(t0, recall="1.0"), _row(t1, recall="")]
    claims: list[analysis.Claim] = []
    got = analysis.tests_line(_inputs(base, judged), claims)
    assert got == (
        "Against baseline-v1, task by task, the embedding list raised reuse recall on 1, lowered "
        "it on 0 and left it unchanged on 0 of the 1 tasks with a recall in both runs (exact "
        "two-sided sign test, p = 1.000). The sign test uses only the tasks whose recall changed "
        "(1 here), so its smallest possible p is 1.000. Of the 2 tasks, both runs resolved 1, only "
        "the baseline 0, only the run with the list 1 and neither 0 (exact McNemar test, p = "
        "1.000). Reuse recall covers the tasks whose patch our check accepts: 2 of 2 in "
        "baseline-v1 and 1 of 2 in embeddings-v1."
    )
    # One claims row per number, each with its runs.
    numbers = ["1", "0", "0", "1", "1.000", "1", "1.000", "2", "1", "0", "1", "0", "1.000"]
    numbers += ["2", "1"]
    assert [c[1] for c in claims] == numbers
    assert claims[0][2:] == ("embeddings-v1, baseline-v1", "eval.analysis.tests_line")
    last = ("Results: tasks with a reuse recall, embeddings-v1", "1", "embeddings-v1")
    assert claims[-1][:3] == last


def test_T17_analysis_notes_must_match_tasks(tmp_path: Path) -> None:
    _analysis_root(tmp_path, {})
    notes = tmp_path / "data" / "task_notes.json"
    notes.write_text(json.dumps({"tasks": {ANALYSIS_TASKS[0]: "only one"}}), encoding="utf-8")
    with pytest.raises(ValueError, match=r"missing \['psf__requests-2'\]"):
        analysis.load(tmp_path)


def test_T31_scope_rows_checked_against_reuse(tmp_path: Path) -> None:
    _analysis_root(tmp_path, {"baseline": [("resolved", "0.5", "0", "1", "0.01")] * 2})
    rows = [
        {"run_id": "baseline-v1", "task_id": t, "variant": "baseline", "golden_size": "2"}
        | {"scope_hits": "2", "scope_recall": "1.0", "called": "a;b", "error": ""}
        for t in ANALYSIS_TASKS
    ]
    path = tmp_path / analysis.SCOPE_CSV
    path.write_text(",".join(scope.COLUMNS) + "\n", encoding="utf-8")
    _csv(path, rows)
    inputs = analysis.load(tmp_path)
    assert inputs.runs["baseline"][ANALYSIS_TASKS[0]]["scope_recall"] == "1.0"
    assert analysis.checks(inputs)["E14"] == "pass"
    assert "| `baseline-v1` | 2 | 0.50 | 1.00 | 2 / 4 of 4 | 2 |" in analysis.render(inputs)
    # Scope recall reads every patch and call reuse recall reads, so it never counts fewer.
    cases = [
        ([rows[0] | {"scope_hits": "0", "scope_recall": "0.0"}], "fewer golden calls"),
        ([rows[0] | {"scope_hits": "", "scope_recall": ""}], "read a patch"),
        ([rows[0], rows[0]], "repeats"),
        ([rows[0] | {"golden_size": "3"}], "is not its"),
        ([rows[0] | {"run_id": "tfidf-v1"}], "is not its"),
    ]
    for bad, message in cases:
        _csv(path, bad)
        with pytest.raises(ValueError, match=message):
            analysis.load(tmp_path)


def test_T17_repo_task_notes_cover_every_task() -> None:
    root = Path(report.ROOT)
    tasks = json.loads((root / analysis.TASKS).read_text(encoding="utf-8"))["tasks"]
    notes = json.loads((root / analysis.NOTES).read_text(encoding="utf-8"))["tasks"]
    assert set(notes) == {t["instance_id"] for t in tasks}
    assert all(note.strip() and "\n" not in note for note in notes.values())


def test_replace_block_inline() -> None:
    text = "Abstract. <!-- headline:start -->old<!-- headline:end --> End."
    assert report.replace_block(text, "headline", " new ", inline=True) == (
        "Abstract. <!-- headline:start -->new<!-- headline:end --> End."
    )
    with pytest.raises(ValueError, match="headline:end"):
        report.replace_block("<!-- headline:start -->x", "headline", "y", inline=True)


def test_T17_e05_r01_r02_statuses() -> None:
    base = [_row(t) for t in ANALYSIS_TASKS]
    inputs = _inputs(base, None)
    planted = {ANALYSIS_TASKS[0]: {**_row(ANALYSIS_TASKS[0]), "run_id": "planted-v1"}}

    def lists(called: str = "", error: str = "") -> tuple[dict[str, str], ...]:
        row = {"run_id": "planted-v1", "list": "planted", "task_id": ANALYSIS_TASKS[0]}
        cells = {"listed": "a;b;c;C.far;near", "golden": "a", "called": called}
        return (
            {**row, **cells, "planted": "C.far;near", "planted_called": called, "error": error},
        )

    def r01(resolved: dict[str, str]) -> dict[str, dict[str, dict[str, str]]]:
        # Three runs per variant on both tasks; the baseline's second run misses task 1.
        return {
            f"r01-{v}-{n}": {
                t: _row(t, "unresolved" if (v, n, t) == ("baseline", 2, ANALYSIS_TASKS[0]) else
                        resolved.get(t, "resolved"), recall="1.0" if n == 1 else "0.5")
                for t in ANALYSIS_TASKS
            }
            for v in analysis.R01_VARIANTS
            for n in (1, 2, 3)
        }  # fmt: skip

    def status(
        runs: dict, lists_rows: tuple = (), others: dict | None = None, covered: int = 1
    ) -> dict:
        new = analysis.Inputs(
            inputs.tasks,
            inputs.notes,
            inputs.shown,
            runs,
            lists_rows,
            others or {},
            tuple(ANALYSIS_TASKS[:covered]),
        )
        return {k: v for k, v in analysis.checks(new).items() if k in ("E05", "R01", "R02")}

    runs = {**inputs.runs, "planted": planted}
    assert status(runs) == {}
    assert status(runs, lists()) == {"E05": "pass"}
    assert status(runs, lists(called="C.far")) == {"E05": "fail"}
    assert status(runs, lists(error="PatchError: x")) == {"E05": "not testable"}
    # A planted run of fewer tasks than the planted list covers settles nothing.
    assert status(runs, lists(), covered=2) == {}
    spread = r01({})
    assert status(inputs.runs, others=spread) == {"R01": "pass"}
    # Two runs of one variant are not R01's three.
    assert status(inputs.runs, others={k: v for k, v in spread.items() if k != "r01-tfidf-3"}) == {}
    graded = {t: _row(t) for t in ANALYSIS_TASKS[:1]}
    assert status(inputs.runs, others={"r02-v1": graded}) == {"R02": "pass"}
    pending = {t: _row(t, "not_graded") for t in ANALYSIS_TASKS[:1]}
    assert status(inputs.runs, others={"r02-v1": pending}) == {}

    full = analysis.Inputs(
        inputs.tasks, inputs.notes, inputs.shown, runs, lists(), spread, (ANALYSIS_TASKS[0],)
    )
    # A variant whose patches all failed our check has no recall to span.
    unread = {
        k: {t: r | {"reuse_recall": ""} for t, r in v.items()} if "tfidf" in k else v
        for k, v in spread.items()
    }
    blank = analysis.Inputs(inputs.tasks, inputs.notes, inputs.shown, runs, (), unread)
    assert "TF-IDF resolved 2, 2, 2, recall n/a;" in analysis.spread_line(blank)
    claims: list[analysis.Claim] = []
    assert analysis.spread_line(full, claims) == (
        "R01, run to run on the first 2 tasks, 3 runs per variant: baseline resolved 2, 1, 2, "
        "recall 0.50 to 1.00; TF-IDF resolved 2, 2, 2, recall 0.50 to 1.00; embeddings resolved "
        "2, 2, 2, recall 0.50 to 1.00 ([docs/analysis.md](docs/analysis.md#r01-run-to-run-spread))."
    )
    # Per variant: each run's resolved count, then the lowest and highest mean recall.
    assert len(claims) == 15
    script = "eval.analysis.spread_line"
    assert ("Results, R01: resolved tasks, baseline", "1", "r01-baseline-2", script) in claims
    assert claims[3] == (
        "Results, R01: lowest mean reuse recall, baseline",
        "0.50",
        "r01-baseline-1, r01-baseline-2, r01-baseline-3",
        script,
    )
    text = analysis.render(full)
    assert "`planted-v1` called 0 of the 2 planted functions on its 1 tasks: E05 pass." in text
    assert "| baseline | `r01-baseline-2` | 1 of 2 | 0.50 | 5.0 | 0.0200 |" in text
    assert "baseline: 1 task resolved in some runs and not in others (django__django-1)" in text


def test_T17_results_table_leaves_out_r01_and_r02(tmp_path: Path) -> None:
    _paper_and_results(tmp_path)
    rows = [
        {"run_id": run_id, "task_id": "t1", "variant": "baseline", "outcome": "resolved"}
        for run_id in ("baseline-v1", "r01-baseline-1", "r02-v1")
    ]
    _csv(tmp_path / "results" / "runs.csv", rows)
    _csv(tmp_path / "results" / "reuse.csv", rows)
    table = report.results_table(tmp_path)
    assert "| baseline-v1 | baseline | 1 | 100.0 |" in table
    assert "r01-" not in table.split("\n\n")[1] and "r02-" not in table.split("\n\n")[1]


def test_T17_worked_examples(tmp_path: Path) -> None:
    base = [_row(ANALYSIS_TASKS[0], recall="1.0"), _row(ANALYSIS_TASKS[1])]
    judged = [_row(ANALYSIS_TASKS[0], "no_patch", "0.0"), _row(ANALYSIS_TASKS[1])]
    inputs = _inputs(base, judged)
    lists_rows = ({"run_id": "baseline-v1", "list": "embeddings", "task_id": ANALYSIS_TASKS[0]}
                  | {"called": "C.helper"},)  # fmt: skip
    inputs = analysis.Inputs(inputs.tasks, inputs.notes, inputs.shown, inputs.runs, lists_rows)
    func = {"path": "p.py", "qualname": "C.helper", "name": "helper", "line": 1}
    blocks = [{"instance_id": t, "functions": [func | {"signature": "helper(self, x)"}]}
              for t in ANALYSIS_TASKS]  # fmt: skip
    (tmp_path / "data" / "blocks").mkdir(parents=True)
    (tmp_path / "data" / "blocks" / "embeddings.json").write_text(json.dumps({"tasks": blocks}))
    for run_id, patch, exit_status in (
        ("baseline-v1", "diff --git a/p.py b/p.py\n+x = helper(1)\n", "Submitted"),
        ("embeddings-v1", "", "RepeatedFormatError"),
    ):
        (tmp_path / "runs" / run_id).mkdir(parents=True)
        preds = {t: {"model_patch": patch} for t in ANALYSIS_TASKS}
        tasks = {t: {"exit_status": exit_status} for t in ANALYSIS_TASKS}
        (tmp_path / "runs" / run_id / "preds.json").write_text(json.dumps(preds))
        (tmp_path / "runs" / run_id / "manifest.json").write_text(json.dumps({"tasks": tasks}))
    text = analysis.examples(tmp_path, inputs)
    # Only the task whose recall differs, with its list, outcomes, exit statuses and patches.
    assert ANALYSIS_TASKS[1] not in text
    assert "### [django__django-1](https://github.com/o/r/pull/1)" in text
    assert "1. `C.helper(self, x)`" in text
    assert (
        "`baseline-v1`: resolved, reuse recall 1.00, exit status Submitted; listed functions its "
        "patch calls: `C.helper`." in text
    )
    assert "````diff\ndiff --git a/p.py b/p.py\n+x = helper(1)\n````" in text
    assert "`embeddings-v1`: no patch, reuse recall 0.00, exit status RepeatedFormatError" in text
    assert text.endswith("No patch.")
