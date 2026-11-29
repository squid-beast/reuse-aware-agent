import hashlib
import json
from pathlib import Path

from eval.golden_reuse import EXTRACTOR_VERSION

ROOT = Path(__file__).resolve().parents[2]


def test_tasks_file_matches_the_extractor_and_the_audit() -> None:
    # data/tasks.json must come from this extractor and from the audit file it names, as it is.
    tasks = json.loads((ROOT / "data" / "tasks.json").read_text(encoding="utf-8"))
    assert tasks["extractor_version"] == EXTRACTOR_VERSION
    assert tasks["audit_file"] == "data/golden_audit.json"
    audit = (ROOT / tasks["audit_file"]).read_bytes()
    assert tasks["audit_sha256"] == hashlib.sha256(audit).hexdigest()
