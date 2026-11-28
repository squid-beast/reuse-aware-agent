import pytest

from eval.semgrep import finding_counts


def _hit(sev: str) -> dict:
    return {"check_id": "r", "extra": {"severity": sev}}


def test_T09_counts_one_and_zero() -> None:
    assert finding_counts({"results": [_hit("ERROR")], "errors": []}) == {"ERROR": 1, "total": 1}
    assert finding_counts({"results": [], "errors": []}) == {"total": 0}
    many = {"results": [_hit("WARNING"), _hit("ERROR"), _hit("WARNING")]}
    assert finding_counts(many) == {"WARNING": 2, "ERROR": 1, "total": 3}
    with pytest.raises(KeyError):
        finding_counts({"errors": []})
