import json
from pathlib import Path

import pytest
from datasets import config as datasets_config
from datasets import load_dataset

from data.make_dataset import (
    BLOCK_HEADER,
    module_path,
    reuse_block,
    with_reuse_block,
    write_subset,
)
from eval.golden_reuse import Func

FUNCS = [
    Func("norm", "norm", "lib/pkg/text.py", 3, "norm(s) -> str", "\n  Strip s.\n\n  More."),
    Func("run", "Job.run", "src/pkg/job.py", 9, "run(self, n=1)", ""),
]
# The 13 fields of the pinned SWE-bench Verified rows; created_at is the ISO string that the
# JSON reader of pyarrow would turn into a timestamp.
RECORD = {
    "repo": "a/b",
    "instance_id": "a__b-1",
    "base_commit": "0" * 40,
    "patch": "diff --git a/x b/x\n",
    "test_patch": "diff --git a/t b/t\n",
    "problem_statement": "Fix it.\r\nÜber",
    "hints_text": "",
    "created_at": "2022-03-03T15:14:54Z",
    "version": "1.0",
    "FAIL_TO_PASS": '["t1"]',
    "PASS_TO_PASS": "[]",
    "environment_setup_commit": "1" * 40,
    "difficulty": "<15 min fix",
}


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("lib/matplotlib/axes/_base.py", "matplotlib.axes._base"),
        ("src/_pytest/python.py", "_pytest.python"),
        ("django/db/__init__.py", "django.db"),
        ("utils.py", "utils"),
    ],
)
def test_module_path(path: str, expected: str) -> None:
    assert module_path(path) == expected


def test_reuse_block_lines_and_errors() -> None:
    assert reuse_block(FUNCS) == (
        f"{BLOCK_HEADER}\n- `pkg.text.norm(s) -> str`: Strip s.\n- `pkg.job.Job.run(self, n=1)`"
    )
    with pytest.raises(ValueError):
        reuse_block([])


def test_T06_only_problem_statement_changes() -> None:
    new = with_reuse_block(RECORD, FUNCS)
    assert new is not RECORD
    assert new["problem_statement"] == RECORD["problem_statement"] + "\n\n" + reuse_block(FUNCS)
    for key in RECORD.keys() - {"problem_statement"}:
        assert json.dumps(new[key]) == json.dumps(RECORD[key])
    assert list(new) == list(RECORD)
    assert RECORD["problem_statement"] == "Fix it.\r\nÜber"
    with pytest.raises(KeyError):
        with_reuse_block({"instance_id": "x"}, FUNCS)


def test_write_subset_round_trips_real_schema_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # datasets reads these once at import, so set the module values as well as the env.
    for name in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE"):
        monkeypatch.setenv(name, "1")
        monkeypatch.setattr(datasets_config, name, True)
    records = [RECORD, {**RECORD, "instance_id": "a__b-2", "problem_statement": "Two ✓"}]
    out = tmp_path / "sub" / "dir"
    write_subset(records, out)
    assert (out / "test.parquet").is_file()
    loaded = list(load_dataset(str(out), split="test", cache_dir=str(tmp_path / "cache")))
    assert loaded == records
    json.dumps(loaded)  # what mini-swe-agent receives stays serialisable
    with pytest.raises(ValueError):
        write_subset([], tmp_path / "empty")
