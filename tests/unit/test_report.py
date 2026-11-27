import json
import re
from pathlib import Path

import pytest

# Import the module, not its names, so a test can swap TEST_CASES.
from eval import report

# Times and a timestamp the report must never copy into its output.
JUNIT_TIMES = ("0.987", "12.345", "2026-01-02")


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
    previous = {
        "T01": {"integration": "pass", "unit": "not run"},
        "T02": {"integration": "not run", "unit": "pass"},
    }

    after_unit = report.update_status(previous, "unit", report.suite_status(unit))
    # T01 keeps its integration result; T02's unit test is gone, so T02 is dropped.
    assert after_unit == {
        "T01": {"integration": "pass", "unit": "not run"},
        "T03": {"integration": "not run", "unit": "pass"},
        "T04": {"integration": "not run", "unit": "skip"},
        "T07": {"integration": "not run", "unit": "fail"},
    }

    after_both = report.update_status(after_unit, "integration", report.suite_status(integration))
    assert after_both == {
        "T03": {"integration": "fail", "unit": "pass"},
        "T04": {"integration": "pass", "unit": "skip"},
        "T07": {"integration": "not run", "unit": "fail"},
    }
    assert list(after_both) == sorted(after_both)
    shown = {tid: report.combined_status(row.values()) for tid, row in after_both.items()}
    assert shown == {"T03": "fail", "T04": "pass", "T07": "fail"}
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
    readme = tmp_path / "README.md"
    cases = tmp_path / "docs" / "test-cases.md"
    status = tmp_path / "reports" / "test-status.json"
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
        report.main(["status", "--suite", "unit"], root=tmp_path)
        report.main(["status", "--suite", "integration"], root=tmp_path)
        report.main([], root=tmp_path)
        return [path.read_bytes() for path in (readme, cases, status)]

    first = run()
    assert run() == first

    assert json.loads(status.read_text(encoding="utf-8")) == {
        "T01": {"integration": "not run", "unit": "fail"},
        "T05": {"integration": "pass", "unit": "skip"},
        "T10": {"integration": "not run", "unit": "pass"},
    }
    for path, old in before.items():
        text = path.read_text(encoding="utf-8")
        assert _outside(text) == _outside(old)
        assert "STALE" not in text
        for tid, want in (("T10", "pass"), ("T01", "fail"), ("T05", "pass"), ("E01", "not run")):
            assert re.search(rf"^\| {tid} \|.*\| {want} \|$", text, re.M), (path.name, tid, want)
    readme_text = readme.read_text(encoding="utf-8")
    assert "No runs yet." in readme_text
    assert f"2 pass, 1 fail, 0 skip, {len(report.TEST_CASES) - 3} not run." in readme_text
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
    # An empty root: no junit file to record, no README to fill. Both fail instead of writing.
    with pytest.raises(FileNotFoundError, match="junit.xml"):
        report.main(["status", "--suite", "unit"], root=tmp_path)
    with pytest.raises(FileNotFoundError, match="README.md"):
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
    report.build(tmp_path)
    assert "| T01 | a \\| b | expected | not run |" in (tmp_path / "README.md").read_text()
