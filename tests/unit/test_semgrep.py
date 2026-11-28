import pytest

from eval.semgrep import finding_counts


def _hit(sev: str) -> dict:
    return {"check_id": "r", "extra": {"severity": sev}}


def test_T09_counts_one_and_zero() -> None:
    assert finding_counts({"results": [_hit("ERROR")], "errors": []}) == {"ERROR": 1, "total": 1}
    assert finding_counts({"results": [], "errors": []}) == {"total": 0}
    many = {"results": [_hit("WARNING"), _hit("ERROR"), _hit("WARNING")], "errors": []}
    assert finding_counts(many) == {"WARNING": 2, "ERROR": 1, "total": 3}
    with pytest.raises(KeyError):
        finding_counts({"errors": []})
    with pytest.raises(KeyError):
        finding_counts({"results": []})


def test_T09_scan_errors_not_at_info_level_raise() -> None:
    bad = {"results": [], "errors": [{"level": "error", "type": "Syntax error"}]}
    with pytest.raises(ValueError, match="Syntax error"):
        finding_counts(bad)
    # A target file that failed to parse is recorded at warn: its findings, if any, are unseen.
    parse = {"code": 3, "level": "warn", "type": "Syntax error", "path": "a.py"}
    with pytest.raises(ValueError, match="Syntax error"):
        finding_counts({"results": [], "errors": [parse]})
    # No level, or one Semgrep does not write, could hide findings just as well.
    for level in ({}, {"level": None}, {"level": "warning"}, {"level": "INFO"}):
        timeout = {"code": 2, "type": "Timeout", "path": "a.py", **level}
        with pytest.raises(ValueError, match="Timeout"):
            finding_counts({"results": [], "errors": [timeout]})
    # As Semgrep writes an IncompatibleRule: an error_type with an argument is a list of the
    # constructor and its record; its exit code is 0 and its level info.
    incompatible = {"rule_id": "r", "this_version": "1.187.0", "min_version": "1.190.0"}
    info = {"code": 0, "level": "info", "type": ["IncompatibleRule", incompatible], "rule_id": "r"}
    assert finding_counts({"results": [], "errors": [info]}) == {"total": 0}
