"""Count Semgrep findings by severity.

Read at semgrep v1.187.0 (github.com/semgrep/semgrep, tag):
- cli/src/semgrep/semgrep_interfaces/semgrep_output_v1.atd: `cli_output` has `results`
  (`cli_match` list, each with `extra.severity`, serialized as ERROR, WARNING, INFO, ...) and
  `errors` (`cli_error` list); `error_severity` serializes as "error", "warn" and "info".
- src/core/Core_error.ml, `severity_of_error`: a target file that failed to parse or scan
  (ParseError "Syntax error", LexicalError, OtherParseError, PartialParsing, Timeout, OutOfMemory)
  is recorded at level "warn"; IncompatibleRule is "info".
"""

from collections import Counter


def finding_counts(report: dict) -> dict[str, int]:
    """Findings per severity in the report, plus `total`; no `results` or `errors` is a KeyError.

    Raises ValueError when any `errors` entry has level "error" or "warn": Semgrep records a file
    it could not parse or finish scanning as "warn", and that file could hide a finding, so a
    zero count would be false. "info" entries (for example IncompatibleRule) pass.
    """
    failed = [e for e in report["errors"] if e.get("level") in ("error", "warn")]
    if failed:
        raise ValueError(
            f"semgrep reported {len(failed)} scan errors that may hide findings: {failed}"
        )
    counts = Counter(r["extra"]["severity"] for r in report["results"])
    return {**counts, "total": sum(counts.values())}
