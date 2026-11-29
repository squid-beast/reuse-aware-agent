"""Count Semgrep findings by severity.

Read at semgrep v1.187.0 (github.com/semgrep/semgrep, tag):
- cli/src/semgrep/semgrep_interfaces/semgrep_output_v1.atd: `cli_output` has `results`
  (`cli_match` list, each with `extra.severity`, serialized as ERROR, WARNING, INFO, ...) and
  `errors` (`cli_error` list, each with a `level`); `error_severity` serializes as "error",
  "warn" and "info". An `error_type` with an argument is a list of the constructor and its
  value, as in ["IncompatibleRule", {"rule_id": ..., "this_version": ...}]
  (`IncompatibleRule_.to_json` in the generated semgrep_output_v1.py).
- src/core/Core_error.ml, `severity_of_error`: a target file that failed to parse or scan
  (ParseError "Syntax error", LexicalError, OtherParseError, PartialParsing, Timeout, OutOfMemory)
  is recorded at level "warn"; IncompatibleRule is "info", with code 0 (Exit_code.ok in
  `exit_code_of_error_type`, src/osemgrep/reporting/Cli_json_output.ml).
"""

from collections import Counter


def finding_counts(report: dict) -> dict[str, int]:
    """Findings per severity in the report, plus `total`; no `results` or `errors` is a KeyError.

    Raises ValueError when any `errors` entry has a level other than "info": Semgrep records a
    file it could not parse or finish scanning as "warn", and that file could hide a finding, so
    a zero count would be false; an entry with no level or another one could hide one as well.
    "info" entries (for example IncompatibleRule) pass.
    """
    failed = [e for e in report["errors"] if e.get("level") != "info"]
    if failed:
        raise ValueError(
            f"semgrep reported {len(failed)} scan errors that may hide findings: {failed}"
        )
    counts = Counter(r["extra"]["severity"] for r in report["results"])
    return {**counts, "total": sum(counts.values())}
