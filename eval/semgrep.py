"""Count Semgrep findings by severity.

Schema: semgrep-interfaces `semgrep_output_v1.atd` (github.com/semgrep/semgrep-interfaces):
`cli_output.results` is a list of `cli_match`, each with `extra.severity` (a `match_severity`,
serialized as ERROR, WARNING, INFO, ...).
"""

from collections import Counter


def finding_counts(report: dict) -> dict[str, int]:
    """Findings per severity in the report, plus `total`; no `results` key raises KeyError."""
    counts = Counter(r["extra"]["severity"] for r in report["results"])
    return {**counts, "total": sum(counts.values())}
