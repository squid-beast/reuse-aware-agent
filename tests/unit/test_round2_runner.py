import copy
import csv
import hashlib
import json
import os
import shutil
import subprocess
import threading
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NoReturn

import pyarrow.parquet as pq
import pytest
from minisweagent.agents.default import AgentConfig
from minisweagent.config import get_config_from_spec
from minisweagent.exceptions import Submitted
from minisweagent.run.benchmarks import swebench

from data import round2 as r2data
from data.make_dataset import write_subset
from eval import models as e19_report
from eval import round2 as evals
from integrations import agent_model, find_existing, grader, llm, round2, runner
from integrations import env as env_module
from integrations import round2_models as models

litellm = llm.litellm

ROOT = Path(__file__).resolve().parents[2]
MODEL = "anthropic/claude-haiku-5-5"
IDS = [f"org__proj-{n}" for n in (1, 2, 3)]
SUBMIT = "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && cat patch.txt"
PATCH = "diff --git a/x.py b/x.py\n"
KEY = "not-a-real-key"
FUNCS = [
    {"name": f"f{i}", "qualname": f"f{i}", "path": "pkg/a.py", "line": i}
    | {"signature": f"f{i}(x)", "doc": "Do."}
    for i in range(1, 6)
]
R2_PATHS = {
    "CANDIDATES": "data/round2/candidates.json",
    "TASKS": "data/round2/tasks.json",
    "IMAGES": "data/round2/images.json",
    "OUTCOMES": "data/round2/outcomes.json",
    "BLOCKS": "data/round2/blocks",
    "DATASETS": "data/datasets/round2",
    "HARNESS_ROWS": "data/datasets/round2/harness/test.parquet",
    "PINNED_ROWS": "data/datasets/round2/baseline-r2/test.parquet",
    "REPOS": ".cache/repos",
    "EMB": ".cache/emb",
    "HARNESS_DIR": ".cache/round2",
}
RUNNER_PATHS = {
    "ROOT": ".",
    "CONFIG": "config/mini.yaml",
    "UV_LOCK": "uv.lock",
    "LOCK_FILE": "runs/runner.lock",
}
# Every run of a task, in the order the round starts them.
RUNS = [(v, rep) for rep in (1, 2, 3) for v in r2data.VARIANTS]
BOOT_ID = "boot-now"


def _image(iid: str) -> str:
    # The harness's name, which is mini-swe-agent's without docker.io/.
    return f"swebench/sweb.eval.x86_64.{iid.replace('__', '_1776_')}:latest".lower()


def _digest(n: int, iid: str) -> str:
    return f"{_image(iid).split(':')[0]}@sha256:{n + 100:064x}"


def _pinned(iid: str) -> dict[str, str]:
    # A pinned row, as tests/unit/test_grader.py writes one.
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
        "FAIL_TO_PASS": '["t1"]',
        "PASS_TO_PASS": '["t3"]',
        "environment_setup_commit": "1" * 40,
        "difficulty": "<15 min fix",
    }


def _harness_row(row: dict[str, str]) -> dict[str, Any]:
    script = f"#!/bin/bash\ngit apply -v - <<'EOF_1'\n{row['test_patch']}\nEOF_1\npytest -rA\n"
    return {
        **row,
        "FAIL_TO_PASS": json.loads(row["FAIL_TO_PASS"]),
        "PASS_TO_PASS": json.loads(row["PASS_TO_PASS"]),
        "image": _image(row["instance_id"]),
        "eval_script": script,
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _git(root: Path, *args: str) -> str:
    done = subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True)
    return done.stdout


def _commit(root: Path, message: str = "base") -> None:
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "--allow-empty", "-m", message)


class FakeCompletion:
    # Returns or raises the given outcomes in order.
    def __init__(self, *outcomes: Any) -> None:
        self.outcomes = list(outcomes)

    def __call__(self, **kwargs: Any) -> Any:
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def _reply(command: str, cost: float = 0.001) -> Any:
    # A ModelResponse with one bash tool call, as LiteLLM returns one.
    tool_call = {"id": "toolu_1", "type": "function", "function": {"name": "bash"}}
    tool_call["function"]["arguments"] = json.dumps({"command": command})
    message = {"role": "assistant", "content": "THOUGHT: next", "tool_calls": [tool_call]}
    response = litellm.ModelResponse(
        model=MODEL,
        choices=[{"message": message, "finish_reason": "tool_calls"}],
        usage={"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
    )
    response._hidden_params = {"response_cost": cost}
    return response


class FakeEnvironment:
    # Stands in for the task container: the submit line ends the task with `patch`.
    def __init__(self, patch: str) -> None:
        self.patch = patch

    def execute(self, action: dict, cwd: str = "") -> dict[str, Any]:
        if action["command"] == SUBMIT:
            extra = {"exit_status": "Submitted", "submission": self.patch}
            raise Submitted({"role": "exit", "content": self.patch, "extra": extra})
        return {"output": "", "returncode": 0, "exception_info": ""}

    def get_template_vars(self, **kwargs: Any) -> dict[str, Any]:
        return {}

    def serialize(self) -> dict:
        return {}


class FakeDocker:
    # The docker CLI as round 2 calls it, over a registry by name and digest and a list of local
    # images. An image pulled by digest has no name until tagged, and rmi removes an image with
    # its names, as Docker's containerd image store does; with `keeps_digest`, rmi of a name only
    # untags it, as a store that keeps the image under its digest does. A pull whose ref `refuse`
    # names fails with its text; `busy` counts the `ps` calls during which a container still uses
    # an image.
    def __init__(self, registry: dict[str, dict], root: Path) -> None:
        self.registry = registry
        self.local: list[dict] = []
        self.info = {"DockerRootDir": str(root), "DriverStatus": []}
        self.calls: list[tuple[str, ...]] = []
        self.refuse: list[tuple[str, str]] = []
        self.busy: dict[str, int] = {}
        self.keeps_digest = False

    def find(self, ref: str, names_only: bool = False) -> dict | None:
        ref = ref.removeprefix("docker.io/")
        for image in self.local:
            if ref in image["names"] or (
                not names_only and ref in (image["Id"], *image["RepoDigests"])
            ):
                return image
        return None

    def __call__(self, *args: str, timeout: float = 300) -> str:
        self.calls.append(args)
        if args[:2] == ("image", "ls"):
            image = self.find(args[-1], names_only=True)
            return image["Id"] + "\n" if image is not None else ""
        if args[:2] == ("image", "inspect"):
            if (image := self.find(args[-1])) is None:
                raise subprocess.CalledProcessError(1, ["docker", *args])
            return json.dumps([{k: image[k] for k in ("Id", "RepoDigests", "Size")}])
        if args[0] == "info":
            return json.dumps(self.info)
        if args[0] == "ps":
            name = args[-1].removeprefix("ancestor=")
            if self.busy.get(name, 0) > 0:
                self.busy[name] -= 1
                return "c0ffee\n"
            return ""
        if args[0] == "pull":
            if self.refuse and self.refuse[0][0] == args[1]:
                said = self.refuse.pop(0)[1]
                raise subprocess.CalledProcessError(1, ["docker", *args], "", said)
            names = set() if "@" in args[1] else {args[1]}
            self.local.append({**copy.deepcopy(self.registry[args[1]]), "names": names})
            return ""
        if args[0] == "tag":
            self.find(args[1])["names"].add(args[2])  # type: ignore[index]
            return ""
        if args[0] == "rmi":
            if (image := self.find(args[1])) is None:
                raise subprocess.CalledProcessError(1, ["docker", *args])
            if self.keeps_digest and args[1] in image["names"]:
                image["names"].discard(args[1])
            else:
                self.local.remove(image)
            return ""
        raise AssertionError(f"unexpected docker call {args}")

    def pulls(self) -> list[tuple[str, ...]]:
        return [c for c in self.calls if c[0] in ("pull", "tag", "rmi")]


class FakeHarness:
    # Stands in for grader._harness: settles each task by `outcomes` (resolved unless named;
    # empty for an empty patch) in the report swebench 5.0.2 writes. A call whose number is in
    # `fail` exits 1 with no report.
    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.outcomes: dict[str, str] = {}
        self.fail: set[int] = set()

    def __call__(self, argv: list[str], cwd: Path, env: dict[str, str], log: Path) -> int:
        self.calls.append(argv)
        if len(self.calls) in self.fail:
            return 1
        run_id = argv[argv.index("--run-id") + 1]
        report_dir = Path(argv[argv.index("--report-dir") + 1])
        ids = [argv[i + 1] for i, arg in enumerate(argv) if arg == "-i"]
        if "--gold" in argv:
            preds = {iid: {"model_name_or_path": "gold", "model_patch": "gold"} for iid in ids}
        else:
            preds = _read(Path(argv[argv.index("-p") + 1]))
        lists = ("resolved", "unresolved", "error", "empty_patch", "infra_failure")
        report: dict[str, Any] = {f"{name}_ids": [] for name in (*lists, "ambiguous_failure")}
        report["failure_reasons"] = {}
        for iid in ids:
            empty = preds[iid]["model_patch"] in ("", None)
            place = "empty_patch" if empty else self.outcomes.get(iid, "resolved")
            report[f"{place}_ids"].append(iid)
        model = next(iter(preds.values()))["model_name_or_path"].replace("/", "__")
        _write_json(report_dir / f"{model}.{run_id}.json", report)
        return 0

    def grades(self) -> list[list[str]]:
        return [argv for argv in self.calls if "--gold" not in argv]


# The tasks' library at their base commit: `helper` is the golden function, and `caller` calls it.
UTIL = (
    "def helper(x):\n    return x + 1\n\n\n"
    "def other(y):\n    return y * 2\n\n\n"
    "def caller(a):\n    b = helper(a)\n    return b\n"
)
# The library as each patch leaves it: one that calls helper on an added line, one that calls
# nothing, one that edits caller, which calls helper on a line the patch leaves alone.
AFTER = {
    "call": UTIL + "\n\ndef use(z):\n    return helper(z)\n",
    "none": UTIL.replace("y * 2", "y * 3"),
    "scope": UTIL.replace("return b\n", "return b + 0\n"),
}
# A patch no git can apply to the library.
BAD = (
    "diff --git a/pkg/util.py b/pkg/util.py\n--- a/pkg/util.py\n+++ b/pkg/util.py\n"
    "@@ -1,2 +1,2 @@\n-not a line of it\n+anything\n"
)


def _task_repo(path: Path) -> tuple[Path, str]:
    (path / "pkg").mkdir(parents=True)
    (path / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (path / "pkg" / "util.py").write_text(UTIL, encoding="utf-8")
    _git(path, "init", "-q", "-b", "main")
    _commit(path, "library")
    return path, _git(path, "rev-parse", "HEAD").strip()


def _patch(source: Path, kind: str) -> str:
    # The git diff of the library as AFTER[kind] leaves it; the file is put back after.
    util = source / "pkg" / "util.py"
    util.write_text(AFTER[kind], encoding="utf-8")
    try:
        return _git(source, "diff")
    finally:
        util.write_text(UTIL, encoding="utf-8")


def _clear() -> None:
    agent_model.STOP_REASONS.clear()
    agent_model.STOP.clear()


@pytest.fixture(autouse=True)
def _stop_cleared() -> Iterator[None]:
    _clear()
    yield
    _clear()


def _run(**kwargs: Any) -> dict:
    # As a new process would: the .env read again, no stop left from the last command.
    try:
        return round2.run(**kwargs)
    finally:
        for name in runner.DOTENV_ONLY:
            os.environ.pop(name, None)
        _clear()


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[SimpleNamespace]:
    # A checkout with three candidates, round 2's blocks and datasets, v1's baseline manifest and
    # a .env, committed; round 2's and the runner's paths point into it. Docker, the harness, the
    # host check, the free space, the boot, the waits, the index and each run's model calls are
    # fakes; mini-swe-agent's process_instance, the model class, the lock and the grader are real.
    root = tmp_path / "repo"
    (root / "config").mkdir(parents=True)
    (root / "runs").mkdir()
    (root / "runs" / ".gitkeep").touch()
    for name in ("config/mini.yaml", ".gitignore", "uv.lock"):
        shutil.copy(ROOT / name, root / name)
    # The tasks' repository, which round 2's eval reads; the runner never does.
    source, base = _task_repo(tmp_path / "taskrepo")
    tasks = [
        {"instance_id": iid, "repo": str(source), "base_commit": base}
        | {"golden": ["helper"], "golden_strict": ["helper"]}
        for iid in IDS
    ]
    _write_json(root / R2_PATHS["CANDIDATES"], {"seed": 0, "tasks": tasks})
    blocks = root / R2_PATHS["BLOCKS"]
    emb = {"tasks": [{"instance_id": i, "functions": FUNCS, "golden_hits": ["f1"]} for i in IDS]}
    calls = [{"qualname": f["qualname"], "path": f["path"], "example": None} for f in FUNCS]
    examples = {"tasks": [{"instance_id": i, "functions": calls} for i in IDS]}
    _write_json(blocks / "embeddings.json", emb)
    _write_json(blocks / "examples.json", examples)
    pinned = [_pinned(iid) for iid in IDS]
    harness_rows = [_harness_row(r) for r in pinned]
    r2data.write_datasets(pinned, harness_rows, blocks, root / R2_PATHS["DATASETS"])
    (root / ".env").write_text(f"ANTHROPIC_API_KEY={KEY}\nSPEND_CAP_USD=10\n", encoding="utf-8")

    for name, rel in R2_PATHS.items():
        monkeypatch.setattr(round2, name, root / rel)
    for name, rel in RUNNER_PATHS.items():
        monkeypatch.setattr(runner, name, root / rel)
    monkeypatch.setattr(env_module, "ROOT", root)
    monkeypatch.setattr(llm, "RUNS_ROOT", root / "runs")
    monkeypatch.setattr(runner, "MSWEA_DIR", Path(os.environ["MSWEA_GLOBAL_CONFIG_DIR"]))
    monkeypatch.setattr(runner, "require_host", lambda: None)
    monkeypatch.setattr(runner, "free_gb", lambda: 100.0)
    registry = {}
    for n, iid in enumerate(IDS, 1):
        image = {"Id": f"sha256:{n:064x}", "RepoDigests": [_digest(n, iid)], "Size": 1000 + n}
        registry[_image(iid)] = registry[_digest(n, iid)] = image
    docker = FakeDocker(registry, root)
    monkeypatch.setattr(runner, "_docker", docker)
    harness = FakeHarness()
    monkeypatch.setattr(grader, "_harness", harness)
    boot = datetime.now(UTC) - timedelta(minutes=10)
    monkeypatch.setattr(round2, "_boot", lambda: (BOOT_ID, boot))
    waits: list[float] = []
    pauses: list[float] = []
    monkeypatch.setattr(round2, "_wait", waits.append)
    monkeypatch.setattr(round2, "_pause", pauses.append)
    others = ("ANTHROPIC_BASE_URL", "ANTHROPIC_API_BASE", "LLM_CACHE_DIR", "MSWEA_COST_TRACKING")
    for name in (*runner.DOTENV_ONLY, *others):
        monkeypatch.setenv(name, "unset")
        monkeypatch.delenv(name)

    # v1's baseline run, with the settings round 2 starts from.
    config = get_config_from_spec(root / RUNNER_PATHS["CONFIG"])
    agent = AgentConfig(**config["agent"])
    v1 = {
        "config_sha256": _sha256(root / RUNNER_PATHS["CONFIG"]),
        "limits": {
            "step_limit": agent.step_limit,
            "cost_limit": agent.cost_limit,
            "wall_time_limit_seconds": agent.wall_time_limit_seconds,
            "max_tokens": config["model"]["max_tokens"],
            "spend_cap_usd": 48.0,
        },
        "versions": runner._versions(),
        "workers": runner.WORKERS,
        "model": MODEL,
        "code_sha256": {name: _sha256(Path(m.__file__)) for name, m in runner.CODE.items()},
    }
    _write_json(root / "runs" / round2.V1_RUN / "manifest.json", v1)
    _git(root, "init", "-q", "-b", "main")
    _commit(root)

    ns = SimpleNamespace(
        root=root,
        runs=root / "runs",
        docker=docker,
        harness=harness,
        waits=waits,
        pauses=pauses,
        completions={},
        started=[],
        environments=[],
        statements={},
        indexed=[],
        on_environment=None,
        patches={},
        default_patch=PATCH,
        source=source,
    )
    real_get_model = swebench.get_model
    here = threading.local()

    def get_model(input_model_name: str | None = None, config: dict | None = None) -> Any:
        assert config is not None
        here.run = Path(config["run_dir"]).name
        ns.started.append(here.run)
        model = real_get_model(input_model_name, config=config)
        model._completion = ns.completions.pop(here.run, None) or FakeCompletion(_reply(SUBMIT))
        return model

    def get_sb_environment(config: dict, instance: dict) -> FakeEnvironment:
        iid, env = instance["instance_id"], config["environment"]
        indexed = iid in find_existing.SEARCHES
        ns.environments.append((here.run, env.get("environment_class"), indexed))
        ns.statements[here.run] = instance["problem_statement"]
        if ns.on_environment is not None:
            ns.on_environment(here.run)
        return FakeEnvironment(ns.patches.get(here.run, ns.default_patch))

    def index_task(task: dict, issue: str, shown: list, encoder: Any) -> object:
        ns.indexed.append(task["instance_id"])
        return object()

    def no_network(**kwargs: Any) -> NoReturn:
        raise AssertionError("a test reached the real litellm.completion")

    monkeypatch.setattr(swebench, "get_model", get_model)
    monkeypatch.setattr(swebench, "get_sb_environment", get_sb_environment)
    monkeypatch.setattr(round2, "index_task", index_task)
    monkeypatch.setattr(litellm, "completion", no_network)
    yield ns


def _gold(repo: SimpleNamespace, local: tuple[str, ...] = ()) -> None:
    # The gold check, with the images of `local` on the host before it: the last candidate's gold
    # patch does not resolve, so the tasks file holds the first two. Committed, as the runbook
    # commits it before the round.
    for iid in local:
        repo.docker("pull", _image(iid))
    repo.harness.outcomes[IDS[2]] = "unresolved"
    round2.gold()
    _commit(repo.root, "gold check")
    repo.docker.calls.clear()
    repo.harness.calls.clear()


@pytest.fixture
def checked(repo: SimpleNamespace) -> SimpleNamespace:
    _gold(repo)
    return repo


def _manifest(repo: SimpleNamespace, rid: str) -> dict:
    return _read(repo.runs / rid / "manifest.json")


def _r2(repo: SimpleNamespace) -> list[str]:
    return sorted(p.name for p in repo.runs.glob("r2-*"))


def _ledger(repo: SimpleNamespace) -> list[dict]:
    return [_read(p) for p in sorted((repo.runs / "round2" / "hours").glob("*.json"))]


def test_T35_runs_task_by_task_and_grades_every_run(repo: SimpleNamespace) -> None:
    # The second task's image is on the host before round 2: neither pulled nor removed.
    _gold(repo, local=(IDS[1],))
    assert _read(round2.IMAGES)["kept"] == [IDS[1]]
    summary = _run(encoder=object())
    assert summary["stopped_reason"] is None
    assert (summary["tasks"], summary["covered"], summary["runs"]) == (2, 2, 24)
    ids = [round2.run_id(n, v, rep) for n in (1, 2) for v, rep in RUNS]
    assert _r2(repo) == sorted(ids)
    # Task by task: every run of the first task starts before any of the second.
    assert [r[:7] for r in repo.started] == ["r2-001-"] * 12 + ["r2-002-"] * 12
    assert sorted(repo.started) == sorted(ids)
    tasks_sha = _sha256(round2.TASKS)
    for n, iid in ((1, IDS[0]), (2, IDS[1])):
        for variant, rep in RUNS:
            m = _manifest(repo, round2.run_id(n, variant, rep))
            assert (m["status"], m["variant"], m["instances"]) == ("final", variant, [iid])
            assert m["tasks"][iid]["exit_status"] == "Submitted"
            place = (m["round2"]["task_index"], m["round2"]["rep"], m["round2"]["attempt"])
            assert place == (n, rep, 1) and m["round2"]["tasks_sha256"] == tasks_sha
            assert m["grade"]["rows_sha256"] == _sha256(round2.HARNESS_ROWS)
            assert (repo.runs / m["run_id"] / m["grade"]["report"]).is_file()
            assert m["images"][iid]["id"] == _read(round2.IMAGES)["images"][iid]["id"]
            assert m["dataset_sha256"] == _sha256(round2.DATASETS / variant / "test.parquet")
    # Each run got its variant's issue; only search-r2's environment answers find_existing, and
    # the task's index is in place while the task's runs go on, then gone.
    for rid, statement in repo.statements.items():
        search = _manifest(repo, rid)["variant"] == "search-r2"
        assert statement.endswith(r2data.SEARCH_SENTENCE) == search
    for rid, env_class, indexed in repo.environments:
        search = _manifest(repo, rid)["variant"] == "search-r2"
        assert (env_class == find_existing.CLASS, indexed) == (search, True)
    assert repo.indexed == IDS[:2] and find_existing.SEARCHES == {}
    # The first task's image pulled by its digest and removed after its grades; the second's kept.
    digest = _read(round2.IMAGES)["images"][IDS[0]]["repo_digests"][0]
    assert repo.docker.pulls() == [
        ("pull", digest),
        ("tag", digest, _image(IDS[0])),
        ("rmi", _image(IDS[0])),
    ]
    assert [image["names"] for image in repo.docker.local] == [{_image(IDS[1])}]
    # One grade per run, on round 2's rows, its logs out of runs/.
    assert len(repo.harness.grades()) == 24
    assert {argv[2] for argv in repo.harness.grades()} == {str(round2.HARNESS_ROWS)}
    assert not list(repo.runs.glob("r2-*/raw"))
    # The ledger: the gold check's and this command's, of this boot, with the longest task.
    ledger = _ledger(repo)
    assert [e["command"] for e in ledger] == ["gold", "run"]
    assert {e["boot_id"] for e in ledger} == {BOOT_ID} and ledger[1]["longest_s"] >= 0
    assert 0 < summary["ec2_hours"] < 1
    assert summary["spent_usd"] == pytest.approx(0.024)
    # Run again, it finds the round done.
    assert _run(encoder=object())["stopped_reason"] is None
    assert len(repo.started) == 24


def test_T35_max_tasks_ends_at_a_task_boundary(checked: SimpleNamespace) -> None:
    summary = _run(encoder=object(), max_tasks=1)
    assert (summary["stopped_reason"], summary["covered"], summary["next"]) == (None, 1, IDS[1])
    assert {rid[:7] for rid in _r2(checked)} == {"r2-001-"}
    # A folder a killed run left half made stays out of runs/ and blocks nothing.
    (round2.HARNESS_DIR / "tmp" / "r2-002-baseline-1.x1y2").mkdir(parents=True)
    assert _run(encoder=object())["covered"] == 2
    assert _manifest(checked, "r2-002-baseline-1")["status"] == "final"
    assert sorted(p.name for p in checked.runs.iterdir() if not p.name.startswith("r2-")) == [
        ".gitkeep",
        "baseline-v1",
        "round2",
        "runner.lock",
    ]


def test_T35_a_run_without_an_outcome_stops_the_round_and_only_it_reruns(
    checked: SimpleNamespace,
) -> None:
    repo = checked
    bad = litellm.BadRequestError(message="bad", model=MODEL, llm_provider="anthropic")
    repo.completions["r2-001-examples-2"] = FakeCompletion(bad)
    summary = _run(encoder=object())
    assert (summary["stopped_reason"], summary["covered"], summary["next"]) == (
        "not_covered",
        0,
        IDS[0],
    )
    failed = _manifest(repo, "r2-001-examples-2")
    assert (failed["status"], failed["tasks"][IDS[0]]["exit_status"]) == (
        "final",
        "BadRequestError",
    )
    assert failed["grade"] is None
    # The other eleven are graded; nothing of the second task ran.
    assert len(repo.harness.grades()) == 11
    assert {rid[:7] for rid in _r2(repo)} == {"r2-001-"}
    summary = _run(encoder=object())
    assert (summary["stopped_reason"], summary["covered"]) == (None, 2)
    rerun = _manifest(repo, "r2-001-examples-2-a2")
    assert (rerun["rerun_of"], rerun["round2"]["attempt"], rerun["status"]) == (
        "r2-001-examples-2",
        2,
        "final",
    )
    # Only the rerun and the second task's 12 runs ran, and were graded, the second time.
    assert repo.started[12:] == ["r2-001-examples-2-a2"] + repo.started[13:]
    assert len(repo.started) == 25 and len(repo.harness.grades()) == 11 + 1 + 12


def test_T35_the_owners_ruling_counts_a_run_without_an_agent_outcome(
    checked: SimpleNamespace,
) -> None:
    repo = checked
    bad = litellm.BadRequestError(message="too long", model=MODEL, llm_provider="anthropic")
    repo.completions["r2-001-examples-2"] = FakeCompletion(bad)
    assert _run(encoder=object())["stopped_reason"] == "not_covered"
    _write_json(round2.OUTCOMES, {"r2-001-examples-2": "a 400 its own history caused"})
    _commit(repo.root, "rule r2-001-examples-2")
    summary = _run(encoder=object())
    assert (summary["stopped_reason"], summary["covered"]) == (None, 2)
    # Graded as it is, with its empty patch, and never rerun.
    assert _manifest(repo, "r2-001-examples-2")["grade"] is not None
    assert not (repo.runs / "r2-001-examples-2-a2").exists()
    assert len(repo.started) == 24


def test_T35_spend_cap_stops_mid_task_and_the_round_stays_stopped(
    checked: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = checked
    # Each call's worst case and cost 0.01: five calls fit under the cap, and a second worker's
    # call in flight may pass it by one (integrations/llm.py, _check_spend).
    monkeypatch.setattr(llm, "_worst_case_usd", lambda *args, **kwargs: 0.01)
    (repo.root / ".env").write_text(
        f"ANTHROPIC_API_KEY={KEY}\nSPEND_CAP_USD=0.055\n", encoding="utf-8"
    )
    for variant, rep in RUNS:
        repo.completions[round2.run_id(1, variant, rep)] = FakeCompletion(_reply(SUBMIT, 0.01))
    summary = _run(encoder=object())
    assert (summary["stopped_reason"], summary["covered"]) == ("spend_cap", 0)
    manifests = [_manifest(repo, rid) for rid in _r2(repo)]
    finals = [m for m in manifests if m["status"] == "final"]
    assert len(finals) in (5, 6) and summary["spent_usd"] == pytest.approx(0.01 * len(finals))
    assert {m["tasks"][IDS[0]]["exit_status"] for m in finals} == {"Submitted"}
    # The refused call's run, and any a stop cut, are stopped, not final.
    assert {m["stopped_reason"] for m in manifests if m not in finals} == {"spend_cap"}
    refused = [m for m in manifests if m["tasks"][IDS[0]]["exit_status"] == "SpendCapExceeded"]
    assert refused and all(m["status"] == "stopped" for m in refused)
    # Stopped before its grades and before the second task; its image removed all the same.
    assert repo.harness.grades() == [] and repo.docker.local == []
    assert {rid[:7] for rid in _r2(repo)} == {"r2-001-"}
    before = _r2(repo)
    assert _run(encoder=object())["stopped_reason"] == "spend_cap"
    assert _r2(repo) == before


def test_T35_a_failed_grade_stops_and_a_new_start_only_grades(
    checked: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = checked
    repo.harness.fail = {3}
    summary = _run(encoder=object())
    assert (summary["stopped_reason"], summary["covered"]) == ("grade", 0)
    ungraded = [rid for rid in _r2(repo) if _manifest(repo, rid)["grade"] is None]
    assert len(ungraded) == 1 and len(_r2(repo)) == 12
    # Grading spends nothing on the model: a cap with no room left for a call still lets the
    # task be graded, then stops the next one.
    repo.harness.fail = set()
    monkeypatch.setattr(llm, "_worst_case_usd", lambda *args, **kwargs: 100.0)
    summary = _run(encoder=object())
    assert (summary["stopped_reason"], summary["covered"]) == ("spend_cap", 1)
    assert len(repo.started) == 12 and _manifest(repo, ungraded[0])["grade"] is not None


def test_T35_a_crashed_run_reruns_and_a_failed_index_stops(
    checked: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = checked
    assert _run(encoder=object(), max_tasks=1)["covered"] == 1
    # A run whose process died: its manifest still reads running.
    path = repo.runs / "r2-001-search-3" / "manifest.json"
    m = _read(path)
    _write_json(path, m | {"status": "running", "tasks": {}, "grade": None})
    # The rerun covers the first task again, which is the one task this command may cover.
    summary = _run(encoder=object(), max_tasks=1)
    assert (summary["stopped_reason"], summary["covered"]) == (None, 1)
    rerun = _manifest(repo, "r2-001-search-3-a2")
    assert (rerun["rerun_of"], rerun["status"]) == ("r2-001-search-3", "final")
    assert repo.started[12:] == ["r2-001-search-3-a2"]

    def broken(task: dict, issue: str, shown: list, encoder: Any) -> NoReturn:
        raise RuntimeError("the index does not give back the committed list")

    monkeypatch.setattr(round2, "index_task", broken)
    summary = _run(encoder=object())
    assert (summary["stopped_reason"], summary["covered"]) == ("index", 1)
    assert not [rid for rid in _r2(repo) if rid.startswith("r2-002-")]
    assert repo.docker.local == []


def test_T35_a_stop_mid_task_leaves_it_not_covered(checked: SimpleNamespace) -> None:
    repo = checked

    def signal(run: str) -> None:
        # What the runner's handler does on SIGTERM.
        if run == "r2-001-baseline-1":
            agent_model.STOP_REASONS.append("SIGTERM")

    repo.on_environment = signal
    summary = _run(encoder=object())
    assert (summary["stopped_reason"], summary["covered"]) == ("SIGTERM", 0)
    # The run that met it ends at its next call; the other worker's ends there too unless it had
    # already ended; the queued ones never start. No grade, and the image goes.
    cut = _manifest(repo, "r2-001-baseline-1")
    assert (cut["status"], cut["stopped_reason"]) == ("stopped", "SIGTERM")
    others = [_manifest(repo, rid) for rid in _r2(repo) if rid != "r2-001-baseline-1"]
    assert len(others) <= 1
    assert all(
        (m["status"], m["stopped_reason"]) in {("stopped", "SIGTERM"), ("final", None)}
        for m in others
    )
    assert repo.harness.grades() == [] and repo.docker.local == []
    repo.on_environment = None
    assert _run(encoder=object())["covered"] == 2


def test_T35_an_image_goes_once_its_containers_have(checked: SimpleNamespace) -> None:
    repo = checked
    name = _image(IDS[0])
    repo.docker.busy[name] = 2
    repo.docker.keeps_digest = True
    assert _run(encoder=object(), max_tasks=1)["covered"] == 1
    assert repo.pauses == [2, 2]
    image_id = _read(round2.IMAGES)["images"][IDS[0]]["id"]
    assert [c for c in repo.docker.pulls() if c[0] == "rmi"] == [("rmi", name), ("rmi", image_id)]
    assert repo.docker.local == []
    # A container that never goes stops the round.
    repo.docker.busy[_image(IDS[1])] = 1000
    summary = _run(encoder=object())
    assert (summary["stopped_reason"], summary["covered"]) == ("image", 2)


def test_T35_ec2_hours_stop_the_round_before_a_task(checked: SimpleNamespace) -> None:
    # An earlier boot of the host recorded 79.5 hours, and a task of 1 hour: the next would pass
    # 80, also on a new start.
    then = datetime.now(UTC) - timedelta(days=10)
    entry = {"command": "run", "boot_id": "earlier", "boot_utc": round2._iso(then)}
    _write_json(
        checked.runs / "round2" / "hours" / "old-run.json",
        entry
        | {
            "start_utc": round2._iso(then),
            "last_utc": round2._iso(then + timedelta(hours=79.5)),
            "longest_s": 3600.0,
        },
    )
    summary = _run(encoder=object())
    assert (summary["stopped_reason"], summary["covered"]) == ("ec2_hours", 0)
    assert _r2(checked) == [] and checked.docker.pulls() == []
    assert 79.5 < summary["ec2_hours"] < 80
    assert _ledger(checked)[-1]["longest_s"] == 3600.0


def test_T35_used_hours_counts_each_boot_once(tmp_path: Path) -> None:
    boot = datetime(2026, 12, 1, 8, 0, tzinfo=UTC)
    for name, boot_id, b, last in (
        ("a", "x", boot, boot + timedelta(hours=2)),
        ("b", "x", boot, boot + timedelta(hours=5)),
        # A clock step moved btime: the same boot all the same.
        ("c", "x", boot + timedelta(minutes=1), boot + timedelta(hours=4)),
        ("d", "y", boot + timedelta(days=1), boot + timedelta(days=1, hours=3)),
    ):
        entry = {"boot_id": boot_id, "boot_utc": round2._iso(b), "start_utc": round2._iso(b)}
        _write_json(tmp_path / f"{name}.json", entry | {"last_utc": round2._iso(last)})
    assert round2.used_hours(tmp_path) == 8
    assert round2.used_hours(tmp_path / "none") == 0


def test_T35_pull_waits_out_the_rate_limit_and_a_failed_pull_stops(
    checked: SimpleNamespace,
) -> None:
    repo = checked
    digest = _read(round2.IMAGES)["images"][IDS[0]]["repo_digests"][0]
    repo.docker.refuse = [(digest, "toomanyrequests: You have reached your pull rate limit.")]
    summary = _run(encoder=object(), max_tasks=1)
    assert (summary["stopped_reason"], summary["covered"]) == (None, 1)
    assert repo.waits == [round2.PULL_WAIT_S]
    assert [c for c in repo.docker.pulls() if c[0] == "pull"] == [("pull", digest)] * 2
    digest = _read(round2.IMAGES)["images"][IDS[1]]["repo_digests"][0]
    repo.docker.refuse = [(digest, "manifest unknown")]
    summary = _run(encoder=object())
    assert (summary["stopped_reason"], summary["covered"]) == ("image", 1)
    assert not [rid for rid in _r2(repo) if rid.startswith("r2-002-")]


def _refusal(repo: SimpleNamespace, change: str) -> None:
    root = repo.root
    if change == "budget":
        (root / ".env").write_text(
            f"ANTHROPIC_API_KEY={KEY}\nSPEND_CAP_USD=25.5\n", encoding="utf-8"
        )
    elif change == "v1":
        path = repo.runs / round2.V1_RUN / "manifest.json"
        v1 = _read(path)
        v1["limits"]["step_limit"] += 1
        _write_json(path, v1)
    elif change == "dataset":
        path = round2.DATASETS / "search-r2" / "test.parquet"
        rows = pq.read_table(path).to_pylist()
        rows[0]["problem_statement"] += " Also, search."
        write_subset(rows, path.parent)
    elif change == "tasks":
        tasks = _read(round2.TASKS)
        tasks["tasks"] = tasks["tasks"][::-1]
        _write_json(round2.TASKS, tasks)
    elif change == "ruling":
        _write_json(round2.OUTCOMES, {"r2-001-baseline-9": "no such run"})
    elif change == "round":
        # A run of the round made with other round-2 code.
        assert _run(encoder=object(), max_tasks=1)["covered"] == 1
        path = repo.runs / "r2-001-baseline-1" / "manifest.json"
        m = _read(path)
        m["round2"]["code_sha256"]["integrations/round2.py"] = "0" * 64
        _write_json(path, m)
    _commit(root, f"change {change}")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("budget", "SPEND_CAP_USD leaves round 2 more than 25 USD"),
        ("v1", "round 2 differs from baseline-v1 in limits"),
        ("dataset", r"rows of \['search-r2'\] are not the pinned row with their block"),
        ("tasks", "is not the candidates .* records as resolved"),
        ("ruling", r"rules \['r2-001-baseline-9'\]: a ruling names a final run"),
        ("round", "r2-001-baseline-1 differs from this run in round2.code_sha256"),
    ],
)
def test_T35_unsafe_starts_are_refused_before_any_run(
    checked: SimpleNamespace, change: str, message: str
) -> None:
    _refusal(checked, change)
    before = _r2(checked)
    with pytest.raises(ValueError, match=message):
        _run(encoder=object())
    assert _r2(checked) == before


def test_T35_status_reads_the_round_without_the_lock(checked: SimpleNamespace) -> None:
    status = round2.status()
    assert {k: status[k] for k in ("tasks", "covered", "next", "runs", "spent_usd")} == {
        "tasks": 2,
        "covered": 0,
        "next": IDS[0],
        "runs": 0,
        "spent_usd": 0.0,
    }
    assert (status["budget_usd"], status["ec2_hours_cap"]) == (25.0, 80.0)
    # A row still being appended is left out.
    folder = checked.runs / "r2-001-baseline-1"
    folder.mkdir()
    (folder / "calls.jsonl").write_text('{"cost_usd": 0.5}\n{"cost_us', encoding="utf-8")
    assert round2.status()["spent_usd"] == 0.5


def test_T36_gold_checks_in_batches_and_writes_the_tasks_file(repo: SimpleNamespace) -> None:
    repo.harness.outcomes[IDS[1]] = "unresolved"
    # The first candidate's image is local already: kept, checked, never pulled or removed.
    repo.docker("pull", _image(IDS[0]))
    repo.docker.calls.clear()
    written = round2.gold(batch=2)
    candidates = _read(round2.CANDIDATES)
    assert written == _read(round2.TASKS)
    assert written["tasks"] == [candidates["tasks"][0], candidates["tasks"][2]]
    assert written["candidates_sha256"] == _sha256(round2.CANDIDATES)
    assert written["images_sha256"] == _sha256(round2.IMAGES)
    # Two batches, each graded on round 2's rows with the gold patches.
    batches = [[a for a in argv if a.startswith("org__")] for argv in repo.harness.calls]
    assert batches == [IDS[:2], IDS[2:]]
    assert all(argv[2] == str(round2.HARNESS_ROWS) for argv in repo.harness.calls)
    assert all("--gold" in argv for argv in repo.harness.calls)
    assert repo.docker.pulls() == [
        ("pull", _image(IDS[1])),
        ("rmi", _image(IDS[1])),
        ("pull", _image(IDS[2])),
        ("rmi", _image(IDS[2])),
    ]
    assert [image["names"] for image in repo.docker.local] == [{_image(IDS[0])}]
    record = _read(round2.IMAGES)
    assert record["kept"] == [IDS[0]]
    assert record["rows_sha256"] == _sha256(round2.HARNESS_ROWS)
    assert record["pinned_rows_sha256"] == _sha256(round2.PINNED_ROWS)
    verdicts = {iid: image["gold"] for iid, image in record["images"].items()}
    assert verdicts == {IDS[0]: "resolved", IDS[1]: "unresolved", IDS[2]: "resolved"}
    n = 3
    assert record["images"][IDS[2]] | {"gold_run_id": "-"} == {
        "gold": "resolved",
        "gold_run_id": "-",
        "image": _image(IDS[2]),
        "id": f"sha256:{n:064x}",
        "repo_digests": [_digest(n, IDS[2])],
        "size_bytes": 1000 + n,
    }


def test_T36_gold_keeps_its_batches_and_resumes(repo: SimpleNamespace) -> None:
    repo.harness.fail = {2}
    with pytest.raises(RuntimeError, match="the harness exited 1"):
        round2.gold(batch=2)
    # The first batch's verdicts stay; no tasks file until every candidate has one; the failed
    # batch's images are removed.
    assert sorted(_read(round2.IMAGES)["images"]) == IDS[:2]
    assert not round2.TASKS.exists() and repo.docker.local == []
    # A killed check's image, left local: checked without a pull, then removed.
    repo.docker("pull", _image(IDS[2]))
    repo.docker.calls.clear()
    repo.harness.calls.clear()
    round2.gold(batch=2)
    batches = [[a for a in argv if a.startswith("org__")] for argv in repo.harness.calls]
    assert batches == [IDS[2:]]
    assert repo.docker.pulls() == [("rmi", _image(IDS[2]))] and repo.docker.local == []
    assert [t["instance_id"] for t in _read(round2.TASKS)["tasks"]] == IDS


def test_T36_gold_refuses_another_record_and_waits_out_the_rate_limit(
    repo: SimpleNamespace,
) -> None:
    _write_json(round2.IMAGES, {"rows_sha256": "0" * 64, "images": {}})
    with pytest.raises(ValueError, match="was written for other candidates or rows"):
        round2.gold()
    assert repo.docker.pulls() == []
    round2.IMAGES.unlink()
    repo.docker.refuse = [(_image(IDS[0]), "Error: toomanyrequests: rate limit")]
    waits: list[float] = []
    round2.gold(wait=waits.append)
    assert waits == [round2.PULL_WAIT_S]
    pulls = [c for c in repo.docker.pulls() if c[0] == "pull"]
    assert pulls[:2] == [("pull", _image(IDS[0]))] * 2


def _evaluated(repo: SimpleNamespace) -> tuple[dict, list[dict]]:
    results = repo.root / "results" / "round2"
    meta = evals.evaluate(results, repo.root / ".cache" / "repos")
    with (results / "runs.csv").open(newline="", encoding="utf-8") as f:
        return meta, list(csv.DictReader(f))


def test_T37_eval_writes_the_runs_that_count(checked: SimpleNamespace) -> None:
    repo = checked
    patch = {kind: _patch(repo.source, kind) for kind in AFTER}
    repo.default_patch = patch["none"]
    for variant, rep, text in (
        ("embeddings", 1, patch["call"]),
        ("embeddings", 2, patch["call"]),
        ("embeddings", 3, patch["call"]),
        ("examples", 1, patch["scope"]),
        ("examples", 3, ""),
        ("search", 1, BAD),
        ("examples", 2, patch["call"]),
    ):
        repo.patches[f"r2-001-{variant}-{rep}"] = text
    # r2-001-examples-2 first fails with a provider error, then reruns as -a2 with its patch.
    bad = litellm.BadRequestError(message="bad", model=MODEL, llm_provider="anthropic")
    repo.completions["r2-001-examples-2"] = FakeCompletion(bad)
    repo.patches["r2-001-examples-2-a2"] = repo.patches.pop("r2-001-examples-2")
    assert _run(encoder=object())["stopped_reason"] == "not_covered"
    assert _run(encoder=object())["covered"] == 2
    meta, rows = _evaluated(repo)
    assert {k: meta[k] for k in ("tasks", "covered", "runs", "ended", "stopped")} == {
        "tasks": 2,
        "covered": 2,
        "runs": 24,
        "ended": True,
        "stopped": None,
    }
    ids = [round2.run_id(n, v, rep) for n in (1, 2) for v, rep in RUNS]
    ids[ids.index("r2-001-examples-2")] = "r2-001-examples-2-a2"
    assert [r["run_id"] for r in rows] == ids
    by = {r["run_id"]: r for r in rows}
    want = {
        # (outcome, reuse recall, scope recall)
        "r2-001-baseline-1": ("resolved", "0.0", "0.0"),
        "r2-001-embeddings-1": ("resolved", "1.0", "1.0"),
        # caller calls helper on a line the patch leaves alone: scope recall sees it.
        "r2-001-examples-1": ("resolved", "0.0", "1.0"),
        "r2-001-examples-2-a2": ("resolved", "1.0", "1.0"),
        "r2-001-examples-3": ("no_patch", "0.0", "0.0"),
        # No git can read it: the recall cells stay empty, the harness grades it.
        "r2-001-search-1": ("resolved", "", ""),
    }
    assert {
        rid: (by[rid]["outcome"], by[rid]["reuse_recall"], by[rid]["scope_recall"]) for rid in want
    } == want
    assert by["r2-001-search-1"]["error"].startswith("PatchError")
    assert by["r2-001-examples-3"]["resolved"] == "False"
    row = by["r2-002-search-3"]
    assert (row["task_index"], row["variant"], row["rep"], row["attempt"]) == (
        "2",
        "search-r2",
        "3",
        "1",
    )
    assert (row["steps"], row["llm_calls"], row["cost_usd"]) == ("1", "1", "0.001")


def test_T37_eval_keeps_its_rows_until_the_code_changes(
    checked: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = checked
    repo.default_patch = _patch(repo.source, "call")
    assert _run(encoder=object())["covered"] == 2
    _, first = _evaluated(repo)

    def again(*args: Any, **kwargs: Any) -> NoReturn:
        raise AssertionError("a kept row was measured again")

    with monkeypatch.context() as m:
        m.setattr(evals, "task_metrics", again)
        assert _evaluated(repo)[1] == first
    # Other code made the rows: each is measured again, and a run that fails writes nothing.
    meta_path = repo.root / "results" / "round2" / "round.json"
    meta = _read(meta_path)
    meta["inputs_sha256"]["eval/round2.py"] = "0" * 64
    _write_json(meta_path, meta)
    (repo.runs / "r2-002-search-2" / IDS[1] / f"{IDS[1]}.traj.json").unlink()
    shutil.rmtree(repo.runs / "r2-002-search-3" / "grades")
    before = (meta_path.read_bytes(), (meta_path.parent / "runs.csv").read_bytes())
    failed = (
        r"2 runs failed, so nothing is written: r2-002-search-2: .*r2-002-search-3 has no grade"
    )
    with pytest.raises(ValueError, match=failed):
        _evaluated(repo)
    assert (meta_path.read_bytes(), (meta_path.parent / "runs.csv").read_bytes()) == before


def test_T37_eval_of_a_partial_round_and_a_ruled_run(
    checked: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = checked
    repo.default_patch = _patch(repo.source, "none")
    bad = litellm.BadRequestError(message="too long", model=MODEL, llm_provider="anthropic")
    repo.completions["r2-001-examples-2"] = FakeCompletion(bad)
    assert _run(encoder=object())["stopped_reason"] == "not_covered"
    meta, rows = _evaluated(repo)
    assert (meta["covered"], meta["runs"], meta["ended"], meta["stopped"]) == (0, 0, False, None)
    _write_json(round2.OUTCOMES, {"r2-001-examples-2": "its history outgrew the model"})
    _commit(repo.root, "rule r2-001-examples-2")
    # A worst case per call that leaves the first task's grade free and its first calls room,
    # but no room for the second task's: the runner stops at spend_cap and records it.
    monkeypatch.setattr(llm, "_worst_case_usd", lambda *args, **kwargs: 4.995)
    assert _run(encoder=object())["stopped_reason"] == "spend_cap"
    meta, rows = _evaluated(repo)
    assert {k: meta[k] for k in ("tasks", "covered", "runs", "ended", "stopped")} == {
        "tasks": 2,
        "covered": 1,
        "runs": 12,
        "ended": True,
        "stopped": "spend_cap",
    }
    ruled = next(r for r in rows if r["run_id"] == "r2-001-examples-2")
    # Its one query failed: a step with no completed call.
    assert (ruled["steps"], ruled["llm_calls"], ruled["cost_usd"], ruled["latency_p50_ms"]) == (
        "1",
        "0",
        "0.0",
        "",
    )
    assert (ruled["outcome"], ruled["resolved"], ruled["reuse_recall"], ruled["scope_recall"]) == (
        "no_patch",
        "False",
        "0.0",
        "0.0",
    )
    assert ruled["error"] == "BadRequestError; ruled the agent's own: its history outgrew the model"
    r = evals.load(repo.root)
    assert r is not None and r.covered == [IDS[0]] and r.stopped == "spend_cap"


def test_T37_a_ruled_runs_calls_are_checked_as_task_metrics_checks_them(tmp_path: Path) -> None:
    run, task = tmp_path / "r2-001-examples-2", {"instance_id": "t1"}
    task |= {"golden": ["helper"], "golden_strict": []}
    rows = [
        {"task_id": "t1", "step": n, "latency_ms": ms, "tokens_in": 100 * n}
        | {"tokens_out": 10, "cost_usd": 0.002, "cached": False}
        for n, ms in ((1, 300.0), (2, 500.0))
    ]
    (run / "t1").mkdir(parents=True)
    (run / "grades").mkdir()

    def files(cached: bool = False, cost: float = 0.004, resolved: list[str] | None = None) -> None:
        calls = [rows[0], rows[1] | {"cached": cached}]
        (run / "calls.jsonl").write_text("".join(json.dumps(r) + "\n" for r in calls), "utf-8")
        unpriced = json.dumps({"task_id": "t1", "estimate_usd": 0.02}) + "\n"
        (run / "unpriced.jsonl").write_text(unpriced, encoding="utf-8")
        stats = {"instance_cost": cost, "api_calls": 3}
        info = {"model_stats": stats, "exit_status": "APIError", "submission": ""}
        _write_json(run / "t1" / "t1.traj.json", {"info": info})
        report = {"empty_patch_ids": ["t1"], "resolved_ids": resolved or []}
        _write_json(run / "grades" / "m.r2-001-examples-2.json", report)

    files()
    got = evals._ruled_metrics(run, task, "", "a 400 its own prompt caused")
    assert {k: got[k] for k in ("outcome", "resolved", "steps", "llm_calls", "tokens_in")} == {
        "outcome": "no_patch",
        "resolved": False,
        "steps": 3,
        "llm_calls": 2,
        "tokens_in": 300,
    }
    assert (got["cost_usd"], got["reuse_recall"], got["reuse_recall_strict"]) == (0.004, 0.0, None)
    assert (
        got["error"]
        == "APIError; ruled the agent's own: a 400 its own prompt caused; 1 unpriced attempts"
    )
    for change, message in (
        ({"cached": True}, "came from the cache"),
        ({"cost": 0.005}, "instance_cost differs"),
        ({"resolved": ["t1"]}, "resolves a run with no patch"),
    ):
        files(**change)
        with pytest.raises(ValueError, match=message):
            evals._ruled_metrics(run, task, "", "why")
    with pytest.raises(ValueError, match="a ruling covers a run that ended with no patch"):
        evals._ruled_metrics(run, task, "diff --git a/x b/x\n", "why")


def _e19(tag: str, **kwargs: Any) -> dict:
    # As _run: each command a new process.
    try:
        return models.run(tag, **kwargs)
    finally:
        for name in runner.DOTENV_ONLY:
            os.environ.pop(name, None)
        _clear()


def _e19_ids(tag: str) -> list[str]:
    return [models.run_id(tag, 1, variant, 1) for variant in r2data.VARIANTS]


def _calls(repo: SimpleNamespace, rid: str) -> list[dict]:
    lines = (repo.runs / rid / "calls.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def test_T39_runs_the_first_task_once_per_variant_with_the_model(
    checked: SimpleNamespace,
) -> None:
    repo = checked
    summary = _e19("sonnet-5-5", encoder=object())
    ids = _e19_ids("sonnet-5-5")
    assert ids[0] == "e19-sonnet-5-5-001-baseline-1"
    assert summary["stopped_reason"] is None
    assert summary["runs"] == sorted(ids) == sorted(p.name for p in repo.runs.glob("e19-*"))
    assert summary["e19_spent_usd"] == pytest.approx(0.004)
    model = models.MODELS["sonnet-5-5"]
    for rid in ids:
        m = _manifest(repo, rid)
        assert (m["status"], m["model"], m["instances"]) == ("final", model, [IDS[0]])
        assert (m["round2"]["task_index"], m["round2"]["rep"], m["round2"]["attempt"]) == (1, 1, 1)
        assert m["grade"]["rows_sha256"] == _sha256(round2.HARNESS_ROWS)
        assert {c["model"] for c in _calls(repo, rid)} == {model}
    # Round 2 reads none of it: no run of its own, nothing in its EC2 ledger.
    assert _r2(repo) == [] and round2.status()["runs"] == 0
    assert [e["command"] for e in _ledger(repo)] == ["gold"]
    # Only the model differs from round 2's run of the task, which goes on as before and counts
    # E19's spend as another run's.
    assert _run(encoder=object(), max_tasks=1)["covered"] == 1
    r2, e19 = _manifest(repo, round2.run_id(1, "baseline-r2", 1)), _manifest(repo, ids[0])
    same = ("config_sha256", "limits", "versions", "workers", "code_sha256", "dataset_sha256")
    assert {k: r2[k] for k in same} == {k: e19[k] for k in same}
    assert (r2["model"], r2["task_sha256"], r2["images"]) == (
        MODEL,
        e19["task_sha256"],
        e19["images"],
    )
    assert {k: r2["round2"][k] for k in ("tasks_sha256", "images_sha256", "code_sha256")} == {
        k: e19["round2"][k] for k in ("tasks_sha256", "images_sha256", "code_sha256")
    }
    assert round2.status()["spent_usd"] == pytest.approx(0.012)
    assert llm.spent_usd(repo.runs) == pytest.approx(0.016)
    # search-r2's environment answers find_existing from the task's index, in E19 as in round 2;
    # the image is pulled by its digest for each and removed after.
    for rid, env_class, indexed in repo.environments:
        search = _manifest(repo, rid)["variant"] == "search-r2"
        assert (env_class == find_existing.CLASS, indexed) == (search, True)
    assert repo.indexed == [IDS[0], IDS[0]] and find_existing.SEARCHES == {}
    digest = _read(round2.IMAGES)["images"][IDS[0]]["repo_digests"][0]
    turn = [("pull", digest), ("tag", digest, _image(IDS[0])), ("rmi", _image(IDS[0]))]
    assert repo.docker.pulls() == turn * 2


def test_T39_refuses_another_model_one_without_a_price_and_past_its_budget(
    checked: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(ValueError, match="E19 runs"):
        _e19("fable-5-2", encoder=object())
    # LiteLLM 1.109.1 prices claude-fable-5-2, which its map lacks, at $0: refused before any run.
    monkeypatch.setitem(models.MODELS, "fable-5-2", "anthropic/claude-fable-5-2")
    with pytest.raises(llm.CostUnknown):
        _e19("fable-5-2", encoder=object())
    # 4 runs at the config's $0.50 cost limit would pass a $1 budget.
    monkeypatch.setattr(models, "BUDGET_USD", 1.0)
    with pytest.raises(llm.SpendCapExceeded, match="E19 spent"):
        _e19("opus-5-5", encoder=object())
    assert not list(checked.runs.glob("e19-*")) and checked.started == []
    assert checked.docker.pulls() == []


def test_T39_reruns_a_run_without_an_outcome_and_keeps_its_settings(
    checked: SimpleNamespace,
) -> None:
    repo = checked
    ids = _e19_ids("opus-5-5")
    bad = litellm.BadRequestError(message="bad", model=MODEL, llm_provider="anthropic")
    repo.completions[ids[0]] = FakeCompletion(bad)
    assert _e19("opus-5-5", encoder=object())["stopped_reason"] == "not_covered"
    summary = _e19("opus-5-5", encoder=object())
    assert summary["stopped_reason"] is None
    assert summary["runs"] == sorted([*ids, f"{ids[0]}-a2"])
    assert _manifest(repo, f"{ids[0]}-a2")["round2"]["attempt"] == 2
    started = len(repo.started)
    assert _e19("opus-5-5", encoder=object())["stopped_reason"] is None
    assert len(repo.started) == started
    # A run of the model made with other settings refuses the next start.
    m = _manifest(repo, ids[1])
    m["e19"]["budget_usd"] = 9.0
    _write_json(repo.runs / ids[1] / "manifest.json", m)
    with pytest.raises(ValueError, match=f"{ids[1]} differs from this run in e19"):
        _e19("opus-5-5", encoder=object())


def test_T39_eval_writes_the_tasks_runs_with_the_model_and_find_existing_use(
    checked: SimpleNamespace,
) -> None:
    repo = checked
    patch = {kind: _patch(repo.source, kind) for kind in AFTER}
    repo.default_patch = patch["none"]
    search = models.run_id("sonnet-5-5", 1, "search-r2", 1)
    baseline = models.run_id("sonnet-5-5", 1, "baseline-r2", 1)
    repo.patches[search] = patch["call"]
    # Chained with cd, the shell gets it; on its own it is answered; with a pipe it is refused.
    # Outside search-r2 no environment answers it.
    repo.completions[search] = FakeCompletion(
        _reply("cd /testbed && find_existing parse"),
        _reply("find_existing parse dates"),
        _reply("find_existing parse | head"),
        _reply(SUBMIT),
    )
    repo.completions[baseline] = FakeCompletion(_reply("find_existing parse"), _reply(SUBMIT))
    results = repo.root / "results" / "round2" / "models.csv"
    clones = repo.root / ".cache" / "repos"
    assert _run(encoder=object(), max_tasks=1)["covered"] == 1
    _e19("sonnet-5-5", encoder=object())
    with pytest.raises(ValueError, match="e19-opus-5-5-001-baseline-1: no final run"):
        models.evaluate(results, clones)
    assert not results.exists()
    _e19("opus-5-5", encoder=object())
    rows = models.evaluate(results, clones)
    with results.open(newline="", encoding="utf-8") as f:
        written = list(csv.DictReader(f))
    assert len(rows) == len(written) == 20 and list(written[0]) == list(models.COLUMNS)
    ids = [round2.run_id(1, v, rep) for v, rep in RUNS]
    assert [r["run_id"] for r in written] == ids + _e19_ids("sonnet-5-5") + _e19_ids("opus-5-5")
    assert [r["model"] for r in written] == [MODEL] * 12 + list(
        map(models.MODELS.get, ["sonnet-5-5"] * 4 + ["opus-5-5"] * 4)
    )
    by = {r["run_id"]: r for r in written}
    assert (by[search]["outcome"], by[search]["reuse_recall"], by[search]["scope_recall"]) == (
        "resolved",
        "1.0",
        "1.0",
    )
    assert (by[search]["find_existing_tries"], by[search]["find_existing_answers"]) == ("3", "1")
    assert (by[baseline]["find_existing_tries"], by[baseline]["find_existing_answers"]) == (
        "1",
        "0",
    )
    assert by[search]["steps"] == "4" and by[ids[0]]["steps"] == "1"


def test_T39_report_renders_e19_once_every_run_has_a_row(tmp_path: Path) -> None:
    assert e19_report.load(tmp_path) is None and e19_report.checks(None) == {}
    assert "No E19 run is evaluated yet" in e19_report.render(None)
    row = {c: "" for c in models.COLUMNS} | {
        "task_id": IDS[0],
        "outcome": "resolved",
        "steps": "9",
        "cost_usd": "0.0123",
        "rep": "1",
        "find_existing_tries": "2",
        "find_existing_answers": "1",
    }
    rows = [
        row | {"model": MODEL, "run_id": round2.run_id(1, v, rep), "variant": v, "rep": str(rep)}
        for v, rep in RUNS
    ]
    rows += [
        row | {"model": name, "run_id": models.run_id(tag, 1, v, 1), "variant": v}
        for tag, name in models.MODELS.items()
        for v in r2data.VARIANTS
    ]
    rows[-1]["reuse_recall"] = "1.0"
    path = tmp_path / e19_report.RESULTS
    path.parent.mkdir(parents=True)

    def write(some: list[dict]) -> None:
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=models.COLUMNS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(some)

    # Reported only once each of E19's 8 runs has a row.
    write(rows[:-1])
    assert e19_report.checks(e19_report.load(tmp_path)) == {}
    write(rows)
    loaded = e19_report.load(tmp_path)
    assert e19_report.checks(loaded) == {"E19": "pass"}
    lines = [line for line in e19_report.render(loaded).splitlines() if line.startswith("|")]
    assert len(lines) == 2 + 20
    assert [line.split(" | ")[0] for line in lines[2:]] == ["| Haiku 5.5"] * 12 + [
        "| Sonnet 5.5"
    ] * 4 + ["| Opus 5.5"] * 4
    last = [cell.strip() for cell in lines[-1].strip("|").split("|")]
    assert last == [
        "Opus 5.5",
        "`search-r2`",
        "1",
        "resolved",
        "9",
        "0.0123",
        "1.00",
        "n/a",
        "2 / 1",
    ]
