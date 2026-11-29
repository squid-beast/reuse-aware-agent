import json
import re
import shutil
from pathlib import Path

import pytest

# Import the module, not its names, so a test can swap TEST_CASES.
from eval import report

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
