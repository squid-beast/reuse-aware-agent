"""Count Semgrep findings by severity.

Schema: semgrep-interfaces `semgrep_output_v1.atd` (github.com/semgrep/semgrep-interfaces):
`cli_output.results` is a list of `cli_match`, each with `extra.severity` (a `match_severity`,
serialized as ERROR, WARNING, INFO, ...).
"""

from collections import Counter


def finding_counts(report: dict) -> dict[str, int]:
    """Findings per severity in the report, plus `total`; no `results` key raises KeyError.

    A scan that recorded an error-level entry in `errors` (for example a syntax error) may have
    skipped files, so a zero count would be false: raises ValueError. warn/info entries pass.
    """
    failed = [e for e in report.get("errors", []) if e.get("level") == "error"]
    if failed:
        raise ValueError(f"semgrep reported {len(failed)} error-level errors: {failed}")
    counts = Counter(r["extra"]["severity"] for r in report["results"])
    return {**counts, "total": sum(counts.values())}
