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


def test_T09_scan_errors_at_error_or_warn_level_raise() -> None:
    bad = {"results": [], "errors": [{"level": "error", "type": "Syntax error"}]}
    with pytest.raises(ValueError, match="Syntax error"):
        finding_counts(bad)
    # A target file that failed to parse is recorded at warn: its findings, if any, are unseen.
    parse = {"code": 3, "level": "warn", "type": "Syntax error", "path": "a.py"}
    with pytest.raises(ValueError, match="Syntax error"):
        finding_counts({"results": [], "errors": [parse]})
    info = {"code": 2, "level": "info", "type": {"IncompatibleRule": []}}
    assert finding_counts({"results": [], "errors": [info]}) == {"total": 0}
