import copy
import fcntl
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NoReturn

import pytest
from minisweagent.run.benchmarks.swebench import get_swebench_docker_image_name

from data.make_dataset import write_subset
from integrations import grader, llm, runner

MODEL = "anthropic/claude-haiku-5-5"
IDS = [f"org__proj-{n}" for n in (1, 2, 3)]
PATCH = "diff --git a/x.py b/x.py\n"
NOW = datetime(2026, 11, 29, 9, 40, tzinfo=UTC)
GRADE_ID = "r1-20261129T094000Z"
GOLD_ID = "gold-20261129T094000Z"
REPORT = f"anthropic__claude-haiku-5-5.{GRADE_ID}.json"
# The 13 columns of the pinned SWE-bench Verified rows (tests/unit/test_make_dataset.py), named
# here and not read from grader.SHARED, so a column dropped there fails its case.
PINNED_COLUMNS = (
    "repo",
    "instance_id",
    "base_commit",
    "patch",
    "test_patch",
    "problem_statement",
    "hints_text",
    "created_at",
    "version",
    "FAIL_TO_PASS",
    "PASS_TO_PASS",
    "environment_setup_commit",
    "difficulty",
)
# swebench 5.0.2's run_instance.log line when no patch command applies the patch
# (harness/run_evaluation.py line 332, in the format of swebench/logger.py line 41).
APPLY_FAILED = "2026-11-29 09:41:02,000 - INFO - >>>>> Patch Apply Failed:\nerror: patch failed\n"
# What it appends to test_output.txt when the eval script runs past its timeout (line 376).
TIMEOUT_TAIL = "\n\nTimeout error: 1800 seconds exceeded."
# A report's lists per outcome, and the reason the infrastructure classifier gives.
PLACES = {
    "resolved": ["resolved_ids"],
    "unresolved": ["unresolved_ids"],
    "apply": ["error_ids"],
    "timeout": ["error_ids", "ambiguous_failure_ids"],
    "error": ["error_ids"],
    "infra": ["unresolved_ids", "infra_failure_ids"],
    "empty": ["empty_patch_ids"],
    "missing": [],
    "twice": ["resolved_ids", "error_ids"],
}
REASONS = {"timeout": "tests_timed_out", "infra": "out_of_memory"}
# The real ones, before a fixture replaces them.
REAL_REQUIRE_HOST = runner.require_host
REAL_HARNESS = grader._harness
REAL_VERSION = metadata.version


class FakeDocker:
    # The docker CLI as the runner's _docker calls it, over a table of local images by short
    # name; a pull moves an image from `registry` into it. A command in `failing` exits non-zero.
    # As the real one does (Docker 27.5), `image ls` matches only the short name, so a docker.io/
    # name lists nothing, and `image inspect` takes either spelling.
    def __init__(self, local: dict[str, dict]) -> None:
        self.local = local
        self.registry: dict[str, dict] = {}
        self.failing: set[str] = set()
        self.calls: list[tuple[str, ...]] = []
        self.pull_timeouts: list[float] = []

    def __call__(self, *args: str, timeout: float = 300) -> str:
        self.calls.append(args)
        command, ref = (args[1] if args[0] == "image" else args[0]), args[-1]
        if command in self.failing:
            raise subprocess.CalledProcessError(1, ["docker", *args])
        if command == "ls":
            return self.local[ref]["Id"] + "\n" if ref in self.local else ""
        if command == "inspect":
            if (short := ref.removeprefix("docker.io/")) not in self.local:
                raise subprocess.CalledProcessError(1, ["docker", *args])
            return json.dumps([self.local[short]])
        if command == "pull":
            self.pull_timeouts.append(timeout)
            self.local[ref] = self.registry.pop(ref)
            return ""
        raise AssertionError(f"unexpected docker call {args}")


class FakeHarness:
    # Stands in for grader._harness: records each call and leaves what swebench 5.0.2 leaves, each
    # task's logs under the cwd and the run report in the report dir, by the task's outcome
    # (resolved unless `outcomes` names one; empty for an empty patch).
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.outcomes: dict[str, str] = {}
        self.code = 0
        self.writes_report = True

    def __call__(self, argv: list[str], cwd: Path, env: dict[str, str], log: Path) -> int:
        run_id = argv[argv.index("--run-id") + 1]
        report_dir = Path(argv[argv.index("--report-dir") + 1])
        ids = [argv[i + 1] for i, arg in enumerate(argv) if arg == "-i"]
        if "--gold" in argv:
            preds = {iid: {"model_name_or_path": "gold", "model_patch": "gold"} for iid in ids}
        else:
            preds = json.loads(Path(argv[argv.index("-p") + 1]).read_text(encoding="utf-8"))
        listed = sorted(p.name for p in report_dir.glob("*"))
        self.calls.append({"argv": argv, "cwd": cwd, "env": env, "log": log, "reports": listed})
        report: dict[str, Any] = {k: [] for place in PLACES.values() for k in place}
        report["failure_reasons"] = {}
        for iid in ids:
            pred = preds[iid]
            empty = pred["model_patch"] in ("", None)
            outcome = self.outcomes.get(iid, "empty" if empty else "resolved")
            for key in PLACES[outcome]:
                report[key].append(iid)
            if outcome in REASONS:
                report["failure_reasons"][iid] = REASONS[outcome]
            model = pred["model_name_or_path"].replace("/", "__")
            folder = cwd / "logs" / "run_evaluation" / run_id / model / iid
            folder.mkdir(parents=True)
            instance_log = "2026-11-29 09:41:00,000 - INFO - Creating container\n"
            test_output = ">>>>> Start Test Output\ncollected 3 items\n"
            if outcome == "apply":
                instance_log += APPLY_FAILED
            elif outcome == "timeout":
                test_output += TIMEOUT_TAIL
            elif outcome == "error":
                # Neither marker as the harness writes it: in the applied diff, which the log
                # holds (a diff line that quotes the logger's whole line too), and in the output
                # before its end.
                instance_log += "Git diff before:\n+print('>>>>> Patch Apply Failed')\n"
                instance_log += "+2026-11-29 09:41:02,000 - INFO - >>>>> Patch Apply Failed\n"
                test_output += "Timeout error: 5 seconds exceeded.\nError creating container\n"
            (folder / "run_instance.log").write_text(instance_log, encoding="utf-8")
            (folder / "test_output.txt").write_text(test_output, encoding="utf-8")
        if self.writes_report:
            # Named after the first prediction's model (swebench/harness/reporting.py line 173).
            first = next(iter(preds.values()))["model_name_or_path"].replace("/", "__")
            report_dir.mkdir(parents=True, exist_ok=True)
            text = json.dumps({**report, "schema_version": 2}, indent=4)
            (report_dir / f"{first}.{run_id}.json").write_text(text, encoding="utf-8")
        return self.code


def _image(iid: str) -> str:
    # The harness's name, which is mini-swe-agent's without docker.io/.
    return f"swebench/sweb.eval.x86_64.{iid.replace('__', '_1776_')}:latest".lower()


def _pinned(iid: str) -> dict[str, str]:
    # A pinned row: FAIL_TO_PASS and PASS_TO_PASS are JSON strings.
    return {
        "repo": "org/proj",
        "instance_id": iid,
        "base_commit": "0" * 40,
        "patch": f"diff --git a/{iid}.py b/{iid}.py\n",
        "test_patch": f"diff --git a/tests/{iid}.py b/tests/{iid}.py\n+def test_t1(): pass\n",
        "problem_statement": f"Fix {iid}.",
        "hints_text": "",
        "created_at": "2022-03-03T15:14:54Z",
        "version": "1.0",
        "FAIL_TO_PASS": '["t1", "t2"]',
        "PASS_TO_PASS": '["t3"]',
        "environment_setup_commit": "1" * 40,
        "difficulty": "<15 min fix",
    }


def _harness_row(row: dict[str, str]) -> dict[str, Any]:
    # Its harness row: the test lists as lists, and the four columns a test spec is built from.
    script = (
        f"#!/bin/bash\nset -uxo pipefail\ngit apply -v - <<'EOF_1'\n{row['test_patch']}\nEOF_1\n"
    )
    return {
        **row,
        "FAIL_TO_PASS": json.loads(row["FAIL_TO_PASS"]),
        "PASS_TO_PASS": json.loads(row["PASS_TO_PASS"]),
        "image": _image(row["instance_id"]),
        "eval_script": script + ": '>>>>> Start Test Output'\npytest -rA\n",
        "log_parser": "parse_log_pytest",
        "eval_type": "pass_and_fail",
    }


def _record(n: int, iid: str) -> dict[str, Any]:
    name = _image(iid).split(":")[0]
    return {
        "gold": "resolved",
        "id": f"sha256:{n:064x}",
        "image": _image(iid),
        "repo_digests": [f"{name}@sha256:{n + 100:064x}", f"{name}@sha256:{n + 200:064x}"],
        "size_bytes": 1000 + n,
    }


def _manifest(records: dict[str, dict]) -> dict[str, Any]:
    # A final run's manifest, with the fields the grader reads as the runner writes them.
    images = {
        iid: {
            "image": f"docker.io/{rec['image']}",
            "id": rec["id"],
            "repo_digests": rec["repo_digests"],
        }
        for iid, rec in records.items()
    }
    return {
        "run_id": "r1",
        "status": "final",
        "stopped_reason": None,
        "model": MODEL,
        "instances": list(IDS),
        "images": images,
        "grade": None,
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _edit(path: Path, change: Callable[[Any], Any]) -> None:
    data = _read_json(path)
    change(data)
    _write_json(path, data)


def _files(folder: Path) -> list[str]:
    return sorted(str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file())


def _no_process(*args: Any, **kwargs: Any) -> NoReturn:
    raise AssertionError("a process was started")


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[SimpleNamespace]:
    # A checkout with the harness and pinned rows of three tasks, their data/images.json and a
    # final run folder; the grader's and the runner's paths point into it. The host check, the free
    # space, Docker, the clock and the harness are fakes; the lock is real.
    root = tmp_path / "repo"
    runs = root / "runs"
    run_dir = runs / "r1"
    run_dir.mkdir(parents=True)
    pinned = [_pinned(iid) for iid in IDS]
    harness = [_harness_row(row) for row in pinned]
    datasets = root / "data" / "datasets"
    write_subset(pinned, datasets / "baseline")
    write_subset(harness, datasets / "harness")
    records = {iid: _record(n, iid) for n, iid in enumerate(IDS, 1)}
    images = root / "data" / "images.json"
    _write_json(
        images,
        {
            "pinned_rows_sha256": _sha256(datasets / "baseline" / "test.parquet"),
            "rows_sha256": _sha256(datasets / "harness" / "test.parquet"),
            "images": records,
        },
    )
    _write_json(root / "data" / "tasks.json", {"tasks": [{"instance_id": iid} for iid in IDS]})
    _write_json(run_dir / "manifest.json", _manifest(records))
    preds = {
        iid: {"model_name_or_path": MODEL, "instance_id": iid, "model_patch": PATCH} for iid in IDS
    }
    _write_json(run_dir / "preds.json", preds)

    monkeypatch.setattr(grader, "HARNESS_ROWS", datasets / "harness" / "test.parquet")
    monkeypatch.setattr(grader, "PINNED_ROWS", datasets / "baseline" / "test.parquet")
    monkeypatch.setattr(grader, "IMAGES", images)
    monkeypatch.setattr(grader, "GOLD_DIR", root / ".cache" / "gold")
    monkeypatch.setattr(runner, "TASKS", root / "data" / "tasks.json")
    monkeypatch.setattr(runner, "LOCK_FILE", runs / "runner.lock")
    monkeypatch.setattr(llm, "RUNS_ROOT", runs)
    monkeypatch.setattr(runner, "require_host", lambda: None)
    monkeypatch.setattr(runner, "free_gb", lambda: 100.0)
    # Docker lists an image's digests in any order.
    local = {
        rec["image"]: {
            "Id": rec["id"],
            "RepoDigests": rec["repo_digests"][::-1],
            "Size": rec["size_bytes"],
        }
        for rec in records.values()
    }
    docker = FakeDocker(local)
    monkeypatch.setattr(runner, "_docker", docker)
    fake = FakeHarness()
    monkeypatch.setattr(grader, "_harness", fake)
    monkeypatch.setattr(grader, "_now", lambda: NOW)
    monkeypatch.delenv("DOCKER_HOST", raising=False)
    ns = SimpleNamespace(
        root=root,
        run_dir=run_dir,
        images=images,
        docker=docker,
        harness=fake,
        harness_rows=harness,
        pinned_rows=pinned,
        records=records,
        fds=[],
    )
    yield ns
    for fd in ns.fds:
        os.close(fd)


def _record_of(ambiguous: list[str]) -> dict[str, Any]:
    # The grade record of §7.4 for a clean grade at NOW.
    return {
        "grade_id": GRADE_ID,
        "swebench": "5.0.2",
        "dataset": "SWE-bench/SWE-bench_Verified",
        "revision": "78f471bf655a3137b2e8a75af1501690ec009ec3",
        "rows_sha256": _sha256(grader.HARNESS_ROWS),
        "report": f"grades/{REPORT}",
        "graded_at_utc": "2026-11-29T09:40:00+00:00",
        "ambiguous_failure_ids": ambiguous,
    }


def test_T23_harness_call(
    repo: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # The key is in this process's environment, as require_env leaves it on the host.
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-a-real-key")
    assert grader.main(["grade", "--run-id", "r1"]) == 0
    (call,) = repo.harness.calls
    raw = repo.run_dir / "raw" / "harness"
    assert call["argv"] == [
        str(Path(sys.executable).parent / "swebench"),
        "eval",
        str(grader.HARNESS_ROWS),
        "-p",
        str(repo.run_dir / "preds.json"),
        "--run-id",
        GRADE_ID,
        "-j",
        "2",
        "--report-dir",
        str(repo.run_dir / "grades"),
        "-i",
        IDS[0],
        "-i",
        IDS[1],
        "-i",
        IDS[2],
    ]
    assert all(Path(call["argv"][i]).is_absolute() for i in (0, 2, 4, 10))
    assert call["cwd"] == raw and call["log"] == raw / f"{GRADE_ID}.log"
    base = {"PATH": os.environ["PATH"], "HOME": os.environ["HOME"], "PYTHON_DOTENV_DISABLED": "1"}
    assert call["env"] == base
    monkeypatch.setenv("DOCKER_HOST", "unix:///run/docker.sock")
    assert grader.harness_env() == {**base, "DOCKER_HOST": "unix:///run/docker.sock"}
    # Graded in a subprocess only: an import would run swebench's load_dotenv() on the repo .env.
    assert "swebench" not in sys.modules
    record = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert record == _record_of([]) == _read_json(repo.run_dir / "manifest.json")["grade"]
    with pytest.raises(ValueError, match="must match"):
        grader.main(["grade", "--run-id", "../r1"])

    # The real seam runs the script beside the interpreter in its cwd with exactly its env, logs
    # its output and errors, and returns its exit code.
    script = tmp_path / "bin" / "swebench"
    script.parent.mkdir()
    script.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "print(json.dumps({'argv': sys.argv[1:], 'cwd': os.getcwd(), 'env': dict(os.environ)}))\n"
        "print('to stderr', file=sys.stderr)\n"
        "sys.exit(3)\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    monkeypatch.setattr(metadata, "version", lambda name: "5.0.2")
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    env = grader.harness_env()
    assert REAL_HARNESS([str(script), "eval", "x"], cwd, env, cwd / "h.log") == 3
    lines = (cwd / "h.log").read_text(encoding="utf-8").splitlines()
    seen = json.loads(next(line for line in lines if line.startswith("{")))
    assert seen["argv"] == ["eval", "x"] and seen["cwd"] == str(cwd) and "to stderr" in lines
    assert seen["env"]["PYTHON_DOTENV_DISABLED"] == "1" and "ANTHROPIC_API_KEY" not in seen["env"]
    assert seen["env"]["DOCKER_HOST"] == "unix:///run/docker.sock"


Case = Callable[[SimpleNamespace, pytest.MonkeyPatch, Path], None]


def _not_linux(repo: SimpleNamespace, mp: pytest.MonkeyPatch, tmp: Path) -> None:
    mp.setattr(runner, "require_host", REAL_REQUIRE_HOST)
    mp.setattr(platform, "system", lambda: "Darwin")
    mp.setattr(platform, "machine", lambda: "arm64")


def _lock_held(repo: SimpleNamespace, mp: pytest.MonkeyPatch, tmp: Path) -> None:
    # A second open file description holds it, as a runner in another process would.
    fd = os.open(runner.LOCK_FILE, os.O_RDWR | os.O_CREAT)
    repo.fds.append(fd)
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _stopped(repo: SimpleNamespace, mp: pytest.MonkeyPatch, tmp: Path) -> None:
    _edit(repo.run_dir / "manifest.json", lambda m: m.update(status="stopped", stopped_reason="x"))


def _running(repo: SimpleNamespace, mp: pytest.MonkeyPatch, tmp: Path) -> None:
    # A run still going, or one whose process died before its final manifest.
    _edit(repo.run_dir / "manifest.json", lambda m: m.update(status="running", tasks={}))


def _graded(repo: SimpleNamespace, mp: pytest.MonkeyPatch, tmp: Path) -> None:
    name = "anthropic__claude-haiku-5-5.r1-20261128T080000Z.json"
    _write_json(repo.run_dir / "grades" / name, {})
    _edit(repo.run_dir / "manifest.json", lambda m: m.update(grade={"report": f"grades/{name}"}))


def _low_disk(repo: SimpleNamespace, mp: pytest.MonkeyPatch, tmp: Path) -> None:
    mp.setattr(runner, "free_gb", lambda: runner.MIN_FREE_GB - 0.5)


def _no_preds_entry(repo: SimpleNamespace, mp: pytest.MonkeyPatch, tmp: Path) -> None:
    _edit(repo.run_dir / "preds.json", lambda preds: preds.pop(IDS[1]))


def _no_harness_rows(repo: SimpleNamespace, mp: pytest.MonkeyPatch, tmp: Path) -> None:
    mp.setattr(grader, "HARNESS_ROWS", tmp / "missing" / "test.parquet")


def _image_changed(repo: SimpleNamespace, mp: pytest.MonkeyPatch, tmp: Path) -> None:
    # A re-pulled :latest: another id under the name.
    repo.docker.local[_image(IDS[1])]["Id"] = "sha256:" + "f" * 64


def _digest_gone(repo: SimpleNamespace, mp: pytest.MonkeyPatch, tmp: Path) -> None:
    repo.docker.local[_image(IDS[2])]["RepoDigests"] = []


def _grade_id_used(repo: SimpleNamespace, mp: pytest.MonkeyPatch, tmp: Path) -> None:
    (repo.run_dir / "raw" / "harness" / "logs" / "run_evaluation" / GRADE_ID).mkdir(parents=True)


def _no_script(repo: SimpleNamespace, mp: pytest.MonkeyPatch, tmp: Path) -> None:
    # The real seam with no swebench beside the interpreter, as on CI: no process starts.
    mp.setattr(grader, "_harness", REAL_HARNESS)
    mp.setattr(grader, "SWEBENCH", tmp / "bin" / "swebench")
    mp.setattr(subprocess, "run", _no_process)


def _other_swebench(repo: SimpleNamespace, mp: pytest.MonkeyPatch, tmp: Path) -> None:
    script = tmp / "bin" / "swebench"
    script.parent.mkdir()
    script.write_text("", encoding="utf-8")
    mp.setattr(grader, "_harness", REAL_HARNESS)
    mp.setattr(grader, "SWEBENCH", script)
    mp.setattr(
        metadata, "version", lambda name: "5.0.1" if name == "swebench" else REAL_VERSION(name)
    )
    mp.setattr(subprocess, "run", _no_process)


REFUSALS: dict[str, tuple[Case, type[Exception], str]] = {
    "not the x86_64 host": (_not_linux, RuntimeError, "x86_64 Linux host"),
    "lock held": (_lock_held, RuntimeError, "holds"),
    "stopped run": (_stopped, ValueError, "grade a final run"),
    "running run": (_running, ValueError, "r1 is running (None): grade a final run"),
    "graded already": (_graded, ValueError, "graded already"),
    "low disk": (_low_disk, RuntimeError, "low disk"),
    "no preds entry": (_no_preds_entry, ValueError, f"no entry for ['{IDS[1]}']"),
    "no harness rows": (_no_harness_rows, FileNotFoundError, "make datasets"),
    "image changed": (_image_changed, RuntimeError, IDS[1]),
    "digest gone": (_digest_gone, RuntimeError, IDS[2]),
    "grade id used": (_grade_id_used, ValueError, GRADE_ID),
    "no swebench script": (_no_script, FileNotFoundError, "--group harness"),
    "another swebench": (_other_swebench, RuntimeError, "swebench 5.0.1 is installed"),
}


@pytest.mark.parametrize("case", sorted(REFUSALS))
def test_T23_refuses_before_the_harness(
    case: str, repo: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    setup, error, pattern = REFUSALS[case]
    setup(repo, monkeypatch, tmp_path)
    before = _files(repo.run_dir), (repo.run_dir / "manifest.json").read_bytes()
    with pytest.raises(error, match=re.escape(pattern)):
        grader.grade(repo.run_dir)
    assert repo.harness.calls == []
    assert (_files(repo.run_dir), (repo.run_dir / "manifest.json").read_bytes()) == before


def _changed(value: Any) -> Any:
    return [*value, "x"] if isinstance(value, list) else value + "x"


@pytest.mark.parametrize("column", PINNED_COLUMNS)
def test_T23_rows_check(column: str, repo: SimpleNamespace) -> None:
    harness, pinned = copy.deepcopy(repo.harness_rows), repo.pinned_rows
    # Equal rows pass: the pinned rows hold FAIL_TO_PASS and PASS_TO_PASS as JSON strings, the
    # harness rows as lists.
    grader.check_rows(IDS, harness, pinned)
    harness[1][column] = _changed(harness[1][column])
    # The id is how rows are paired: a changed one leaves the task without its harness row.
    named = "no harness row" if column == "instance_id" else f"{column} differs"
    with pytest.raises(ValueError, match=re.escape(f"{IDS[1]}: {named}")):
        grader.check_rows(IDS, harness, pinned)


def _reordered(harness: list[dict], pinned: list[dict]) -> None:
    harness[1]["FAIL_TO_PASS"].reverse()


def _no_pinned_row(harness: list[dict], pinned: list[dict]) -> None:
    del pinned[1]


def _other_script(harness: list[dict], pinned: list[dict]) -> None:
    harness[1]["eval_script"] = harness[1]["eval_script"].replace("def test_t1", "def test_t9")


ROW_CHANGES = {
    "reordered FAIL_TO_PASS": (_reordered, "FAIL_TO_PASS differs"),
    "no pinned row": (_no_pinned_row, "no pinned row"),
    "eval_script without the test_patch": (_other_script, "eval_script does not carry"),
}


@pytest.mark.parametrize("case", sorted(ROW_CHANGES))
def test_T23_rows_check_lists_and_scripts(case: str, repo: SimpleNamespace) -> None:
    change, named = ROW_CHANGES[case]
    harness, pinned = copy.deepcopy(repo.harness_rows), copy.deepcopy(repo.pinned_rows)
    change(harness, pinned)
    with pytest.raises(ValueError, match=re.escape(f"{IDS[1]}: {named}")):
        grader.check_rows(IDS, harness, pinned)


def _other_agent_image(repo: SimpleNamespace) -> None:
    def change(manifest: dict) -> None:
        manifest["images"][IDS[1]]["image"] = "docker.io/swebench/other:latest"

    _edit(repo.run_dir / "manifest.json", change)


def _rows_file_changed(key: str) -> Callable[[SimpleNamespace], None]:
    # The rows file is not the one the gold check graded.
    return lambda repo: _edit(repo.images, lambda data: data.update({key: "0" * 64}))


def _changed_row_file(repo: SimpleNamespace) -> None:
    rows = copy.deepcopy(repo.harness_rows)
    rows[0]["problem_statement"] += " Later."
    write_subset(rows, grader.HARNESS_ROWS.parent)


GRADE_ROW_CHANGES = {
    "another image": (_other_agent_image, f"{IDS[1]}: image"),
    "harness rows of another sha256": (_rows_file_changed("rows_sha256"), "harness/test.parquet"),
    "pinned rows of another sha256": (
        _rows_file_changed("pinned_rows_sha256"),
        "baseline/test.parquet",
    ),
    "a changed harness row": (_changed_row_file, f"{IDS[0]}: problem_statement differs"),
}


@pytest.mark.parametrize("case", sorted(GRADE_ROW_CHANGES))
def test_T23_rows_check_before_a_grade(case: str, repo: SimpleNamespace) -> None:
    change, pattern = GRADE_ROW_CHANGES[case]
    change(repo)
    with pytest.raises(ValueError, match=re.escape(pattern)):
        grader.grade(repo.run_dir)
    assert repo.harness.calls == []


# (outcomes, exit code, whether a report is written, the tasks whose patch is empty, what the
# error names)
FAILED_REPORTS: dict[str, tuple[dict[str, str], int, bool, tuple[str, ...], str]] = {
    "infra failure": ({IDS[0]: "infra"}, 0, True, (), f"{IDS[0]}: infra failure (out_of_memory)"),
    "a task in no list": ({IDS[1]: "missing"}, 0, True, (), f"{IDS[1]}: in no result list"),
    "a task in two lists": (
        {IDS[1]: "twice"},
        0,
        True,
        (),
        f"{IDS[1]}: in resolved_ids and error_ids",
    ),
    "an unexplained harness error": ({IDS[2]: "error"}, 0, True, (), f"{IDS[2]}: harness error"),
    "a patch in empty_patch_ids": (
        {IDS[0]: "empty"},
        0,
        True,
        (),
        f"{IDS[0]}: in empty_patch_ids with a patch",
    ),
    "an empty patch in resolved_ids": (
        {IDS[1]: "resolved"},
        0,
        True,
        (IDS[1],),
        f"{IDS[1]}: in resolved_ids with an empty patch",
    ),
    "exit 1": ({}, 1, True, (), "exited 1"),
    "no report": ({}, 0, False, (), "no report"),
}


@pytest.mark.parametrize("case", sorted(FAILED_REPORTS))
def test_T23_report_checks(case: str, repo: SimpleNamespace) -> None:
    outcomes, code, writes, empty, pattern = FAILED_REPORTS[case]
    repo.harness.outcomes, repo.harness.code, repo.harness.writes_report = outcomes, code, writes
    preds = _read_json(repo.run_dir / "preds.json")
    for iid in empty:
        preds[iid]["model_patch"] = ""
    _write_json(repo.run_dir / "preds.json", preds)
    with pytest.raises(RuntimeError, match=re.escape(pattern)):
        grader.grade(repo.run_dir)
    # grades/ stays empty, so a regrade can keep its one report; the rejected one is kept.
    assert list((repo.run_dir / "grades").glob("*")) == []
    rejected = repo.run_dir / "raw" / "harness" / "rejected"
    assert sorted(p.name for p in rejected.glob("*")) == ([REPORT] if writes else [])
    assert _read_json(repo.run_dir / "manifest.json")["grade"] is None


def test_T23_report_checks_name_a_repeat(
    repo: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo.harness.outcomes = {IDS[0]: "infra"}
    with pytest.raises(RuntimeError, match="run it again") as first:
        grader.grade(repo.run_dir)
    assert "same tasks" not in str(first.value)
    # A regrade, under a new grade id, flags the same task for the same reason.
    monkeypatch.setattr(grader, "_now", lambda: datetime(2026, 11, 29, 10, 0, tzinfo=UTC))
    named = f"{REPORT} flagged the same tasks for the same reasons"
    with pytest.raises(RuntimeError, match=re.escape(named)):
        grader.grade(repo.run_dir)
    # Another task is no repeat.
    repo.harness.outcomes = {IDS[1]: "infra"}
    monkeypatch.setattr(grader, "_now", lambda: datetime(2026, 11, 29, 11, 0, tzinfo=UTC))
    with pytest.raises(RuntimeError, match="run it again"):
        grader.grade(repo.run_dir)
    assert len(list((repo.run_dir / "raw" / "harness" / "rejected").glob("*.json"))) == 3


def test_T23_a_truncated_earlier_report_only_costs_the_repeat_note(
    repo: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo.harness.outcomes = {IDS[0]: "infra"}
    with pytest.raises(RuntimeError, match="run it again"):
        grader.grade(repo.run_dir)
    (earlier,) = (repo.run_dir / "raw" / "harness" / "rejected").glob("*.json")
    earlier.write_text('{"resolved_ids": [', encoding="utf-8")
    monkeypatch.setattr(grader, "_now", lambda: datetime(2026, 11, 29, 10, 0, tzinfo=UTC))
    with pytest.raises(RuntimeError, match="run it again"):
        grader.grade(repo.run_dir)


def test_T23_report_checks_keep_one_clean_report(repo: SimpleNamespace) -> None:
    # A report no grade record names, left by a grade that ended before its checks.
    stray = repo.run_dir / "grades" / "anthropic__claude-haiku-5-5.r1-20261128T080000Z.json"
    _write_json(stray, {})
    # The agent's own failures: a patch that does not apply, tests past the eval timeout, and an
    # empty patch, which the harness does not run.
    _edit(repo.run_dir / "preds.json", lambda preds: preds[IDS[2]].update(model_patch=""))
    repo.harness.outcomes = {IDS[0]: "apply", IDS[1]: "timeout"}
    before = _read_json(repo.run_dir / "manifest.json")
    record = grader.grade(repo.run_dir)
    (call,) = repo.harness.calls
    assert call["reports"] == []
    rejected = repo.run_dir / "raw" / "harness" / "rejected"
    assert sorted(p.name for p in rejected.iterdir()) == [stray.name]
    assert sorted(p.name for p in (repo.run_dir / "grades").iterdir()) == [REPORT]
    assert record == _record_of([IDS[1]])
    assert _read_json(repo.run_dir / "manifest.json") == {**before, "grade": record}
    # Graded once: the record's report is there.
    with pytest.raises(ValueError, match="graded already"):
        grader.grade(repo.run_dir)


def test_T23_regrade_when_the_report_is_gone(repo: SimpleNamespace) -> None:
    # The record names a report grades/ no longer holds, as after a deletion: graded again under
    # a new grade id, and the old record replaced.
    old_id = "r1-20261128T080000Z"
    old = {
        **_record_of([]),
        "grade_id": old_id,
        "report": f"grades/{MODEL.replace('/', '__')}.{old_id}.json",
    }
    _edit(repo.run_dir / "manifest.json", lambda m: m.update(grade=old))
    record = grader.grade(repo.run_dir)
    assert record == _record_of([]) and record["grade_id"] != old_id
    assert _read_json(repo.run_dir / "manifest.json")["grade"] == record
    assert sorted(p.name for p in (repo.run_dir / "grades").iterdir()) == [REPORT]


def test_T23_failed_regrade_keeps_the_old_record(repo: SimpleNamespace) -> None:
    # The record names a report grades/ no longer holds, and the regrade meets an infra failure:
    # the old record stays, grades/ stays empty, the new report is kept as rejected.
    old_id = "r1-20261128T080000Z"
    report = f"grades/{MODEL.replace('/', '__')}.{old_id}.json"
    old = {**_record_of([]), "grade_id": old_id, "report": report}
    _edit(repo.run_dir / "manifest.json", lambda m: m.update(grade=old))
    repo.harness.outcomes = {IDS[0]: "infra"}
    with pytest.raises(RuntimeError, match="does not settle every task"):
        grader.grade(repo.run_dir)
    assert _read_json(repo.run_dir / "manifest.json")["grade"] == old
    assert list((repo.run_dir / "grades").glob("*")) == []
    rejected = repo.run_dir / "raw" / "harness" / "rejected"
    assert [p.name for p in rejected.glob("*.json")] == [REPORT]


def test_T24_image_names() -> None:
    # mini-swe-agent's name for an instance, without docker.io/, is the harness's convention
    # (swebench/task/checks.py lines 66-69): lowercase, and __ as _1776_.
    names = {
        "django__django-11099": "swebench/sweb.eval.x86_64.django_1776_django-11099:latest",
        "Org__Repo-1": "swebench/sweb.eval.x86_64.org_1776_repo-1:latest",
    }
    for iid, expected in names.items():
        assert get_swebench_docker_image_name({"instance_id": iid}) == f"docker.io/{expected}"


def test_T24_local_image(monkeypatch: pytest.MonkeyPatch) -> None:
    ref = _image(IDS[0])
    found = {"Id": "sha256:" + "a" * 64, "RepoDigests": ["b@sha256:2", "b@sha256:1"], "Size": 7}
    docker = FakeDocker({ref: found})
    monkeypatch.setattr(runner, "_docker", docker)
    assert runner.local_image(ref) == {
        "id": "sha256:" + "a" * 64,
        "repo_digests": ["b@sha256:1", "b@sha256:2"],
        "size_bytes": 7,
    }
    assert docker.calls == [
        ("image", "ls", "--quiet", "--no-trunc", ref),
        ("image", "inspect", ref),
    ]
    assert runner.local_image(_image(IDS[1])) is None
    # mini-swe-agent's docker.io/ name: image ls lists it by its short name, which is all the
    # real one matches, and inspect reads it under the name as given.
    docker.calls.clear()
    assert runner.local_image(f"docker.io/{ref}") == runner.local_image(ref)
    assert docker.calls[:2] == [
        ("image", "ls", "--quiet", "--no-trunc", ref),
        ("image", "inspect", f"docker.io/{ref}"),
    ]
    # A Docker failure is never taken for an absent image, which the gold check would pull.
    for failing in ("ls", "inspect"):
        docker.failing = {failing}
        with pytest.raises(RuntimeError, match=re.escape(ref)):
            runner.local_image(ref)


def test_T24_gold_check(
    repo: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    absent = _image(IDS[2])
    repo.docker.registry[absent] = repo.docker.local.pop(absent)
    repo.images.unlink()
    assert grader.main(["gold"]) == 0
    assert json.loads(capsys.readouterr().out.splitlines()[-1]) == {
        "gold_run_id": GOLD_ID,
        "gold": {"resolved": 3},
    }
    # Only the absent image is pulled, with more time than the runner's quick calls get.
    assert [c for c in repo.docker.calls if c[0] == "pull"] == [("pull", absent)]
    assert repo.docker.pull_timeouts == [grader.PULL_TIMEOUT_S] and grader.PULL_TIMEOUT_S > 300
    (call,) = repo.harness.calls
    gold = grader.GOLD_DIR
    assert call["argv"] == [
        str(grader.SWEBENCH),
        "eval",
        str(grader.HARNESS_ROWS),
        "--gold",
        "--run-id",
        GOLD_ID,
        "-j",
        "2",
        "--report-dir",
        str(gold / "reports"),
        *(arg for iid in IDS for arg in ("-i", iid)),
    ]
    assert (call["cwd"], call["log"], call["env"]) == (
        gold,
        gold / f"{GOLD_ID}.log",
        grader.harness_env(),
    )
    expected = {
        "checked_at_utc": "2026-11-29T09:40:00+00:00",
        "dataset": "SWE-bench/SWE-bench_Verified",
        "gold_run_id": GOLD_ID,
        "images": repo.records,
        "pinned_rows_sha256": _sha256(grader.PINNED_ROWS),
        "revision": "78f471bf655a3137b2e8a75af1501690ec009ec3",
        "rows_sha256": _sha256(grader.HARNESS_ROWS),
        "swebench": "5.0.2",
    }
    assert (
        repo.images.read_text(encoding="utf-8")
        == json.dumps(expected, indent=1, sort_keys=True) + "\n"
    )

    # A second check pulls nothing; a gold patch that does not resolve is recorded, then named.
    monkeypatch.setattr(grader, "_now", lambda: datetime(2026, 11, 29, 10, 0, tzinfo=UTC))
    repo.harness.outcomes = {IDS[1]: "unresolved"}
    with pytest.raises(RuntimeError, match=re.escape(f"gold patch does not resolve: ['{IDS[1]}']")):
        grader.gold_check()
    assert [c for c in repo.docker.calls if c[0] == "pull"] == [("pull", absent)]
    written = _read_json(repo.images)
    assert written["gold_run_id"] == "gold-20261129T100000Z"
    assert {iid: rec["gold"] for iid, rec in written["images"].items()} == {
        IDS[0]: "resolved",
        IDS[1]: "unresolved",
        IDS[2]: "resolved",
    }


def test_T24_gold_check_records_every_verdict(repo: SimpleNamespace) -> None:
    # A gold patch that does not apply is a harness error the patch explains, and an empty one
    # is not run: both settle their task, are recorded in data/images.json and then named.
    pinned, harness = copy.deepcopy(repo.pinned_rows), copy.deepcopy(repo.harness_rows)
    for rows in (pinned, harness):
        rows[2]["patch"] = ""
    write_subset(pinned, grader.PINNED_ROWS.parent)
    write_subset(harness, grader.HARNESS_ROWS.parent)
    repo.harness.outcomes = {IDS[0]: "apply", IDS[2]: "empty"}
    repo.images.unlink()
    named = f"gold patch does not resolve: {[IDS[0], IDS[2]]}"
    with pytest.raises(RuntimeError, match=re.escape(named)):
        grader.gold_check()
    written = _read_json(repo.images)
    assert {iid: record["gold"] for iid, record in written["images"].items()} == {
        IDS[0]: "error",
        IDS[1]: "resolved",
        IDS[2]: "empty_patch",
    }


def test_T24_gold_check_records_a_timed_out_gold_patch(repo: SimpleNamespace) -> None:
    # A gold patch past the eval timeout is a harness error the patch explains: recorded, named.
    repo.harness.outcomes = {IDS[0]: "timeout"}
    repo.images.unlink()
    named = f"gold patch does not resolve: {[IDS[0]]}"
    with pytest.raises(RuntimeError, match=re.escape(named)):
        grader.gold_check()
    assert _read_json(repo.images)["images"][IDS[0]]["gold"] == "error"


def test_T24_gold_check_refuses_another_image_than_the_agents(repo: SimpleNamespace) -> None:
    # The harness's image is checked against the name mini-swe-agent starts the container from
    # (its dataset rows carry no image field), before any pull: a gold check on another image
    # would vouch for nothing the agent runs on.
    repo.images.unlink()
    rows = copy.deepcopy(repo.harness_rows)
    other = {IDS[0]: "swebench/other-a:latest", IDS[2]: "swebench/other-b:latest"}
    for row in rows:
        row["image"] = other.get(row["instance_id"], row["image"])
    write_subset(rows, grader.HARNESS_ROWS.parent)
    # Absent locally, so a pull would be the next step.
    repo.docker.registry.update({name: repo.docker.local[_image(i)] for i, name in other.items()})
    with pytest.raises(RuntimeError) as raised:
        grader.gold_check()
    message = str(raised.value)
    for iid, name in other.items():
        assert f"{iid}: harness image {name} is not the agent's {_image(iid)}" in message
    assert IDS[1] not in message
    assert [c for c in repo.docker.calls if c[0] == "pull"] == []
    assert repo.harness.calls == [] and not repo.images.exists()


def _pull_fails(repo: SimpleNamespace, mp: pytest.MonkeyPatch, tmp: Path) -> None:
    absent = _image(IDS[2])
    repo.docker.registry[absent] = repo.docker.local.pop(absent)
    repo.docker.failing = {"pull"}


def _gold_outcome(outcome: str) -> Case:
    def setup(repo: SimpleNamespace, mp: pytest.MonkeyPatch, tmp: Path) -> None:
        repo.harness.outcomes = {IDS[0]: outcome}

    return setup


def _gold_exit(repo: SimpleNamespace, mp: pytest.MonkeyPatch, tmp: Path) -> None:
    repo.harness.code = 2


def _gold_changed_row(repo: SimpleNamespace, mp: pytest.MonkeyPatch, tmp: Path) -> None:
    _changed_row_file(repo)


GOLD_REFUSALS: dict[str, tuple[Case, type[Exception], str]] = {
    "not the x86_64 host": (_not_linux, RuntimeError, "x86_64 Linux host"),
    "a changed harness row": (_gold_changed_row, ValueError, f"{IDS[0]}: problem_statement"),
    "low disk": (_low_disk, RuntimeError, "low disk"),
    "a pull fails": (_pull_fails, RuntimeError, f"docker pull {_image(IDS[2])}"),
    "an infra failure": (
        _gold_outcome("infra"),
        RuntimeError,
        f"{IDS[0]}: infra failure (out_of_memory)",
    ),
    "a task with no verdict": (
        _gold_outcome("missing"),
        RuntimeError,
        f"{IDS[0]}: in no result list",
    ),
    "exit 2": (_gold_exit, RuntimeError, "exited 2"),
}


@pytest.mark.parametrize("case", sorted(GOLD_REFUSALS))
def test_T24_gold_check_refusals(
    case: str, repo: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    setup, error, pattern = GOLD_REFUSALS[case]
    repo.images.unlink()
    setup(repo, monkeypatch, tmp_path)
    with pytest.raises(error, match=re.escape(pattern)):
        grader.gold_check()
    assert not repo.images.exists()
    if case in ("not the x86_64 host", "a changed harness row"):
        assert repo.docker.calls == [] and repo.harness.calls == []
    if case in ("low disk", "a pull fails"):
        assert repo.harness.calls == []


# --- The untested cells of the completed state matrix (review pass 3, state-machines) ---


# A regrade that fails keeps the old record, its report path and grades/ as they were; only the
# rejected report moves aside.
@pytest.mark.parametrize("case", sorted(FAILED_REPORTS))
def test_T23_failed_regrade_keeps_the_old_record_for_each_failure(
    case: str, repo: SimpleNamespace
) -> None:
    old = {**_record_of([]), "grade_id": "r1-20261128T080000Z", "report": "grades/gone.json"}
    _edit(repo.run_dir / "manifest.json", lambda m: m.update(grade=old))
    outcomes, code, writes, empty, pattern = FAILED_REPORTS[case]
    repo.harness.outcomes, repo.harness.code, repo.harness.writes_report = outcomes, code, writes
    for iid in empty:
        _edit(repo.run_dir / "preds.json", lambda p, i=iid: p[i].update(model_patch=""))
    with pytest.raises(RuntimeError, match=re.escape(pattern)):
        grader.grade(repo.run_dir)
    assert _read_json(repo.run_dir / "manifest.json")["grade"] == old
    assert list((repo.run_dir / "grades").glob("*")) == []
    rejected = repo.run_dir / "raw" / "harness" / "rejected"
    assert sorted(p.name for p in rejected.glob("*.json")) == ([REPORT] if writes else [])


def test_T23_repeat_note_compares_the_newest_rejected_report(
    repo: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    for hour, failing in ((9, IDS[0]), (10, IDS[1])):
        repo.harness.outcomes = {failing: "infra"}
        monkeypatch.setattr(grader, "_now", lambda h=hour: datetime(2026, 11, 29, h, 0, tzinfo=UTC))
        with pytest.raises(RuntimeError, match="run it again"):
            grader.grade(repo.run_dir)
    repo.harness.outcomes = {IDS[0]: "infra"}
    monkeypatch.setattr(grader, "_now", lambda: datetime(2026, 11, 29, 11, 0, tzinfo=UTC))
    with pytest.raises(RuntimeError, match="run it again") as raised:
        grader.grade(repo.run_dir)
    assert "same tasks" not in str(raised.value)


def test_T23_regrade_moves_a_stray_beside_a_gone_record(repo: SimpleNamespace) -> None:
    old_id = "r1-20261128T080000Z"
    report = f"grades/{MODEL.replace('/', '__')}.{old_id}.json"
    _edit(
        repo.run_dir / "manifest.json",
        lambda m: m.update(grade={**_record_of([]), "grade_id": old_id, "report": report}),
    )
    stray = repo.run_dir / "grades" / "anthropic__claude-haiku-5-5.r1-20261128T090000Z.json"
    _write_json(stray, {})
    record = grader.grade(repo.run_dir)
    assert sorted(p.name for p in (repo.run_dir / "grades").iterdir()) == [REPORT]
    rejected = repo.run_dir / "raw" / "harness" / "rejected"
    assert sorted(p.name for p in rejected.iterdir()) == [stray.name]
    assert _read_json(repo.run_dir / "manifest.json")["grade"] == record


# Pinned absent on purpose: grade never reads data/images.json's gold verdict. make run refuses a
# task without a resolved gold verdict (runner._images), so one here would be a second, staler gate.
GOLD_VERDICTS = {
    "unresolved": lambda data: data["images"][IDS[1]].update(gold="unresolved"),
    "error": lambda data: data["images"][IDS[1]].update(gold="error"),
    "empty_patch": lambda data: data["images"][IDS[1]].update(gold="empty_patch"),
    "no_record": lambda data: data["images"].pop(IDS[1]),
}


@pytest.mark.parametrize("case", sorted(GOLD_VERDICTS))
def test_T23_grade_reads_no_gold_verdict(case: str, repo: SimpleNamespace) -> None:
    _edit(repo.images, GOLD_VERDICTS[case])
    assert grader.grade(repo.run_dir) == _record_of([])
    assert len(repo.harness.calls) == 1


def test_T23_grade_without_data_images_json_refuses(repo: SimpleNamespace) -> None:
    repo.images.unlink()
    before = _files(repo.run_dir), (repo.run_dir / "manifest.json").read_bytes()
    with pytest.raises(FileNotFoundError, match="images.json"):
        grader.grade(repo.run_dir)
    assert repo.harness.calls == []
    assert (_files(repo.run_dir), (repo.run_dir / "manifest.json").read_bytes()) == before


# A gold check that fails after it began leaves the earlier data/images.json byte for byte.
@pytest.mark.parametrize("case", ["an infra failure", "a task with no verdict", "exit 2"])
def test_T24_failed_gold_check_keeps_the_earlier_record(
    case: str, repo: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    before = repo.images.read_bytes()
    setup, error, pattern = GOLD_REFUSALS[case]
    setup(repo, monkeypatch, tmp_path)
    with pytest.raises(error, match=re.escape(pattern)):
        grader.gold_check()
    assert repo.images.read_bytes() == before


def test_T23_grade_refuses_an_absent_local_image(repo: SimpleNamespace) -> None:
    del repo.docker.local[_image(IDS[0])]
    before = _files(repo.run_dir), (repo.run_dir / "manifest.json").read_bytes()
    with pytest.raises(RuntimeError, match=re.escape(IDS[0])):
        grader.grade(repo.run_dir)
    assert repo.harness.calls == []
    assert (_files(repo.run_dir), (repo.run_dir / "manifest.json").read_bytes()) == before


def test_T24_gold_check_records_a_changed_image_id(repo: SimpleNamespace) -> None:
    repo.docker.local[_image(IDS[0])]["Id"] = "sha256:" + "e" * 64
    grader.gold_check()
    assert _read_json(repo.images)["images"][IDS[0]]["id"] == "sha256:" + "e" * 64


def test_T24_gold_check_records_the_digests_found(repo: SimpleNamespace) -> None:
    repo.docker.local[_image(IDS[0])]["RepoDigests"] = []
    grader.gold_check()
    assert _read_json(repo.images)["images"][IDS[0]]["repo_digests"] == []


def test_T24_gold_check_records_rewritten_rows(repo: SimpleNamespace) -> None:
    for rows, path in (
        (repo.pinned_rows, grader.PINNED_ROWS),
        (repo.harness_rows, grader.HARNESS_ROWS),
    ):
        rows = copy.deepcopy(rows)
        rows[0]["hints_text"] = "Later."
        write_subset(rows, path.parent)
    grader.gold_check()
    written = _read_json(repo.images)
    assert written["rows_sha256"] == _sha256(grader.HARNESS_ROWS)
    assert written["pinned_rows_sha256"] == _sha256(grader.PINNED_ROWS)
