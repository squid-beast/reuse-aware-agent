import fcntl
import hashlib
import json
import logging
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import threading
from collections import Counter
from collections.abc import Callable, Iterator
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NoReturn

import pyarrow.parquet as pq
import pytest
from minisweagent.config import get_config_from_spec
from minisweagent.exceptions import Submitted
from minisweagent.models.utils.actions_toolcall import BASH_TOOL
from minisweagent.run.benchmarks import swebench

from data import make_dataset
from data.make_dataset import write_datasets, write_subset
from eval import metrics
from eval.metrics import RUN_FIELDS, RUNS_COLUMNS
from integrations import agent_model, llm, runner
from integrations import env as env_module
from integrations.env import MissingEnv

# Through the adapter, which loads LiteLLM offline first.
litellm = llm.litellm

ROOT = Path(__file__).resolve().parents[2]
MODEL = "anthropic/claude-haiku-5-5"
IDS = [f"org__proj-{n}" for n in range(1, 7)]
SUBMIT = "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && cat patch.txt"
PATCH = "diff --git a/x.py b/x.py\n"
SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
FUNC = {
    "name": "helper",
    "qualname": "helper",
    "path": "proj/util.py",
    "line": 1,
    "signature": "helper(x)",
    "doc": "Help.",
}
# The harness rows' sha256 and revision a listed run's grade carries, as the fixture's
# data/images.json records them.
GRADED_ROWS = "0" * 64
REVISION = "78f471bf655a3137b2e8a75af1501690ec009ec3"
# What the temporary checkout's .env holds; no error message may carry it.
KEY = "not-a-real-key"
DOTENV = f"ANTHROPIC_API_KEY={KEY}\nSPEND_CAP_USD=10\n"
# The runner's path constants, relative to the checkout.
PATHS = {
    "ROOT": ".",
    "CONFIG": "config/mini.yaml",
    "TASKS": "data/tasks.json",
    "DATASETS": "data/datasets",
    "BLOCKS": "data/blocks",
    "IMAGES": "data/images.json",
    "UV_LOCK": "uv.lock",
    "LOCK_FILE": "runs/runner.lock",
}
# The real ones, before a fixture replaces them.
REAL_REQUIRE_HOST = runner.require_host
REAL_FREE_GB = runner.free_gb
REAL_VERSION = metadata.version


class FakeCompletion:
    # As in test_llm.py: returns or raises the given outcomes in order and records each call's
    # arguments; with no outcomes left a call raises IndexError.
    def __init__(self, *outcomes: Any) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


class FakeEnvironment:
    # Stands in for DockerEnvironment, as in test_agent_model.py; `hook` sees each command first.
    def __init__(self, iid: str, hook: Callable[[str, str], None] | None) -> None:
        self.iid, self.hook = iid, hook

    def execute(self, action: dict, cwd: str = "") -> dict[str, Any]:
        if self.hook is not None:
            self.hook(self.iid, action["command"])
        if action["command"] == SUBMIT:
            # DockerEnvironment._check_finished: the submit line ends the task.
            extra = {"exit_status": "Submitted", "submission": PATCH}
            raise Submitted({"role": "exit", "content": PATCH, "extra": extra})
        return {"output": "", "returncode": 0, "exception_info": ""}

    def get_template_vars(self, **kwargs: Any) -> dict[str, Any]:
        return {}

    def serialize(self) -> dict:
        return {}


class FakeDocker:
    # The docker CLI as the runner calls it, over a table of local images by reference. `hook`
    # sees each call first with its count among calls of the same command and reference. As the
    # real one does (Docker 27.5), `image ls` matches only the short name, so a docker.io/ name
    # lists nothing, and `image inspect` takes either spelling.
    def __init__(self, local: dict[str, dict], root: Path) -> None:
        self.local = local
        self.info = {"DockerRootDir": str(root), "DriverStatus": [["Backing Filesystem", "extfs"]]}
        self.hook: Callable[[tuple[str, ...], int], None] | None = None
        self.counts: Counter[tuple[str, ...]] = Counter()

    def _image(self, ref: str) -> dict | None:
        found = [i for name, i in self.local.items() if name.removeprefix("docker.io/") == ref]
        return found[0] if found else None

    def __call__(self, *args: str) -> str:
        key = (*args[:2], args[-1])
        self.counts[key] += 1
        if self.hook is not None:
            self.hook(args, self.counts[key])
        if args[:2] == ("image", "ls"):
            image = self._image(args[-1])
            return image["Id"] + "\n" if image is not None else ""
        if args[:2] == ("image", "inspect"):
            if (image := self._image(args[-1].removeprefix("docker.io/"))) is None:
                raise subprocess.CalledProcessError(1, ["docker", *args])
            return json.dumps([image])
        if args[0] == "info":
            return json.dumps(self.info)
        raise AssertionError(f"unexpected docker call {args}")


def _reply(command: str, cost: float | None = 0.001) -> Any:
    # A real ModelResponse with one bash tool call, as LiteLLM returns one.
    call = {"command": command}
    tool_call = {"id": "toolu_1", "type": "function", "function": {"name": "bash"}}
    tool_call["function"]["arguments"] = json.dumps(call)
    message = {"role": "assistant", "content": "THOUGHT: next", "tool_calls": [tool_call]}
    response = litellm.ModelResponse(
        model=MODEL,
        choices=[{"message": message, "finish_reason": "tool_calls"}],
        usage={"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
    )
    # Set after construction: ModelResponse drops a hidden_params argument.
    response._hidden_params = {"response_cost": cost}
    return response


def _image(iid: str) -> str:
    # The harness's name, which is mini-swe-agent's without docker.io/.
    return f"swebench/sweb.eval.x86_64.{iid.replace('__', '_1776_')}:latest".lower()


def _record(n: int, iid: str) -> dict:
    name = _image(iid).split(":")[0]
    return {
        "gold": "resolved",
        "id": f"sha256:{n:064x}",
        "image": _image(iid),
        "repo_digests": [f"{name}@sha256:{n + 100:064x}"],
        "size_bytes": 1000 + n,
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")


def _git(root: Path, *args: str) -> str:
    done = subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True)
    return done.stdout


def _commit(root: Path, message: str = "base") -> None:
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "--allow-empty", "-m", message)


def _fresh_env() -> None:
    # A run loads .env into the process, as on the host; after it, the next run of a test starts
    # without those values, as a new process would.
    for name in runner.DOTENV_ONLY:
        os.environ.pop(name, None)


def _run(
    variant: str = "baseline",
    run_id: str = "r1",
    instances: list[str] | None = None,
    rerun_of: str | None = None,
    **kwargs: Any,
) -> dict:
    try:
        return runner.run(variant, run_id, instances, rerun_of, **kwargs)
    finally:
        _fresh_env()


def _main(argv: list[str]) -> int:
    try:
        return runner.main(argv)
    finally:
        _fresh_env()


def _rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _listing(root: Path) -> list[str]:
    # Everything under runs/ but the lock file, which a refused start may create.
    runs = root / "runs"
    return sorted(str(p.relative_to(runs)) for p in runs.rglob("*") if p.name != "runner.lock")


def _clear_stop() -> None:
    agent_model.STOP_REASONS.clear()
    agent_model.STOP.clear()


@pytest.fixture(autouse=True)
def _stop_cleared() -> Iterator[None]:
    _clear_stop()
    yield
    _clear_stop()


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[SimpleNamespace]:
    # A temporary checkout with the repo's config, .gitignore and uv.lock, six tasks, their
    # datasets and blocks, gold-checked images and a .env, committed; the runner's paths point
    # into it. Docker, the host check and the free space are fakes; mini-swe-agent's
    # process_instance and the repo model class are real, with a fake environment and a fake
    # completion per task.
    root = tmp_path / "repo"
    (root / "config").mkdir(parents=True)
    (root / "data" / "blocks").mkdir(parents=True)
    (root / "results").mkdir()
    (root / "runs").mkdir()
    (root / "runs" / ".gitkeep").touch()
    # Never the live results/runs.csv: once baseline-v1's rows are committed, run()'s pre-run
    # check would read them. The header only, as the committed file is written: no run in
    # results/ yet.
    for name in ("config/mini.yaml", ".gitignore", "uv.lock"):
        shutil.copy(ROOT / name, root / name)
    (root / "results" / "runs.csv").write_text(",".join(RUNS_COLUMNS) + "\n", encoding="utf-8")
    tasks = [{"instance_id": iid, "repo": "org/proj", "base_commit": "0" * 40} for iid in IDS]
    _write_json(root / "data" / "tasks.json", {"tasks": tasks})
    for name in ("tfidf", "embeddings"):
        block = [{"instance_id": iid, "functions": [FUNC], "golden_hits": []} for iid in IDS]
        _write_json(root / "data" / "blocks" / f"{name}.json", {"tasks": block})
    rows = [{**t, "problem_statement": f"Fix the bug of {t['instance_id']}."} for t in tasks]
    write_datasets(rows, root / "data" / "blocks", root / "data" / "datasets")
    images = {iid: _record(n, iid) for n, iid in enumerate(IDS, 1)}
    pinned = _sha256(root / "data" / "datasets" / "baseline" / "test.parquet")
    # The gold check's record, as grader.gold_check writes it: the rows and revision a run's
    # grade will be recorded under.
    recorded = {
        "pinned_rows_sha256": pinned,
        "rows_sha256": GRADED_ROWS,
        "revision": REVISION,
        "swebench": "5.0.2",
        "images": images,
    }
    _write_json(root / "data" / "images.json", recorded)
    (root / ".env").write_text(DOTENV, encoding="utf-8")
    _git(root, "init", "-q", "-b", "main")
    _commit(root)

    for name, rel in PATHS.items():
        monkeypatch.setattr(runner, name, root / rel)
    monkeypatch.setattr(env_module, "ROOT", root)
    monkeypatch.setattr(llm, "RUNS_ROOT", root / "runs")
    # tests/conftest.py's folder, which mini-swe-agent loaded from.
    monkeypatch.setattr(runner, "MSWEA_DIR", Path(os.environ["MSWEA_GLOBAL_CONFIG_DIR"]))
    monkeypatch.setattr(runner, "require_host", lambda: None)
    monkeypatch.setattr(runner, "free_gb", lambda: 100.0)
    local = {
        f"docker.io/{rec['image']}": {
            "Id": rec["id"],
            "RepoDigests": list(rec["repo_digests"]),
            "Size": rec["size_bytes"],
        }
        for rec in images.values()
    }
    docker = FakeDocker(local, root)
    monkeypatch.setattr(runner, "_docker", docker)
    others = ("ANTHROPIC_BASE_URL", "ANTHROPIC_API_BASE", "LITELLM_LOG", "HTTPS_PROXY")
    for name in (*runner.DOTENV_ONLY, "LLM_CACHE_DIR", "MSWEA_COST_TRACKING", *others):
        # setenv first, so pytest also removes what a run loads from a test's .env.
        monkeypatch.setenv(name, "unset")
        monkeypatch.delenv(name)

    ns = SimpleNamespace(
        root=root,
        docker=docker,
        images=images,
        completions={},
        seen=[],
        on_environment=None,
        on_execute=None,
        fds=[],
    )
    real_get_model = swebench.get_model

    def get_model(input_model_name: str | None = None, config: dict | None = None) -> Any:
        # The real loader, then the task's fake completion in place of LiteLLM's.
        ns.seen.append(config)
        model = real_get_model(input_model_name, config=config)
        # The completion a test set for this task, once; else one that submits.
        fake = ns.completions.pop(model.config.task_id, None) or FakeCompletion(_reply(SUBMIT))
        model._completion = fake
        return model

    def get_sb_environment(config: dict, instance: dict) -> FakeEnvironment:
        if ns.on_environment is not None:
            ns.on_environment(instance["instance_id"])
        return FakeEnvironment(instance["instance_id"], ns.on_execute)

    def no_network(**kwargs: Any) -> NoReturn:
        raise AssertionError("a test reached the real litellm.completion")

    monkeypatch.setattr(swebench, "get_model", get_model)
    monkeypatch.setattr(swebench, "get_sb_environment", get_sb_environment)
    monkeypatch.setattr(litellm, "completion", no_network)
    yield ns
    for fd in ns.fds:
        os.close(fd)


def test_T22_fixture_never_copies_the_live_results_csv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    # A live results/runs.csv with a run in it, as after runbook step 11, must not reach the
    # fixture's checkout: run()'s pre-run check would read it.
    live = tmp_path / "live"
    for name in ("config/mini.yaml", ".gitignore", "uv.lock"):
        (live / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / name, live / name)
    (live / "results").mkdir()
    (live / "results" / "runs.csv").write_text(
        ",".join(RUNS_COLUMNS) + "\n" + "x," * (len(RUNS_COLUMNS) - 1) + "x\n", encoding="utf-8"
    )
    monkeypatch.setattr(sys.modules[__name__], "ROOT", live)
    repo = request.getfixturevalue("repo")
    header = ",".join(RUNS_COLUMNS) + "\n"
    assert (repo.root / "results" / "runs.csv").read_text(encoding="utf-8") == header


def _batch_images(repo: SimpleNamespace) -> dict[str, dict]:
    # The manifest's images, as run() builds them for run_batch.
    return {
        iid: {
            "image": f"docker.io/{rec['image']}",
            "id": rec["id"],
            "repo_digests": rec["repo_digests"],
        }
        for iid, rec in repo.images.items()
    }


def _set_images_file(repo: SimpleNamespace, change: Callable[[dict], None]) -> None:
    path = repo.root / "data" / "images.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    change(data)
    _write_json(path, data)
    _commit(repo.root, "change images")


def _old_run(repo: SimpleNamespace) -> dict:
    # A final run of two tasks: the first submitted, the second ended by a provider error, which
    # needs a rerun.
    bad = litellm.BadRequestError(message="bad", model=MODEL, llm_provider="anthropic")
    repo.completions[IDS[1]] = FakeCompletion(bad)
    old = _run(run_id="old", instances=IDS[:2])
    assert old["status"] == "final"
    assert old["tasks"][IDS[1]]["exit_status"] == "BadRequestError"
    return old


def _edit_old(repo: SimpleNamespace, change: Callable[[dict], None]) -> None:
    path = repo.root / "runs" / "old" / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    change(manifest)
    _write_json(path, manifest)


Setup = Callable[[SimpleNamespace, pytest.MonkeyPatch, Path], Callable[[], Any]]


def _attempt(**kwargs: Any) -> Callable[[], Any]:
    return lambda: _run(**kwargs)


def _host(system: str, machine: str) -> Setup:
    def setup(repo: SimpleNamespace, mp: pytest.MonkeyPatch, tmp: Path) -> Callable[[], Any]:
        mp.setattr(runner, "require_host", REAL_REQUIRE_HOST)
        mp.setattr(platform, "system", lambda: system)
        mp.setattr(platform, "machine", lambda: machine)
        return _attempt()

    return setup


def _lock_held(repo: SimpleNamespace, mp: pytest.MonkeyPatch, tmp: Path) -> Callable[[], Any]:
    # A second open file description holds the lock, as another runner process would; the run
    # folder exists too, so the lock must be checked first.
    (repo.root / "runs" / "r1").mkdir()
    fd = os.open(repo.root / "runs" / "runner.lock", os.O_RDWR | os.O_CREAT)
    repo.fds.append(fd)
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return _attempt()


def _exported(name: str) -> Setup:
    def setup(repo: SimpleNamespace, mp: pytest.MonkeyPatch, tmp: Path) -> Callable[[], Any]:
        mp.setenv(name, "exported-value")
        return _attempt()

    return setup


def _dotenv(text: str) -> Setup:
    def setup(repo: SimpleNamespace, mp: pytest.MonkeyPatch, tmp: Path) -> Callable[[], Any]:
        (repo.root / ".env").write_text(text, encoding="utf-8")
        return _attempt()

    return setup


def _env_set(name: str, value: str = "1") -> Setup:
    def setup(repo: SimpleNamespace, mp: pytest.MonkeyPatch, tmp: Path) -> Callable[[], Any]:
        mp.setenv(name, value)
        return _attempt()

    return setup


def _mswea_dotenv(repo: SimpleNamespace, mp: pytest.MonkeyPatch, tmp: Path) -> Callable[[], Any]:
    folder = tmp / "mswea"
    folder.mkdir()
    (folder / ".env").write_text("MSWEA_MODEL_NAME=x\n", encoding="utf-8")
    mp.setattr(runner, "MSWEA_DIR", folder)
    mp.setenv("MSWEA_GLOBAL_CONFIG_DIR", str(folder))
    return _attempt()


def _run_id(run_id: str) -> Setup:
    return lambda repo, mp, tmp: _attempt(run_id=run_id)


def _run_id_taken(repo: SimpleNamespace, mp: pytest.MonkeyPatch, tmp: Path) -> Callable[[], Any]:
    (repo.root / "runs" / "r1").mkdir()
    return _attempt()


def _untracked(repo: SimpleNamespace, mp: pytest.MonkeyPatch, tmp: Path) -> Callable[[], Any]:
    (repo.root / "notes.txt").write_text("draft\n", encoding="utf-8")
    return _attempt()


def _modified(repo: SimpleNamespace, mp: pytest.MonkeyPatch, tmp: Path) -> Callable[[], Any]:
    with (repo.root / "uv.lock").open("a", encoding="utf-8") as f:
        f.write("# edited\n")
    return _attempt()


def _spend_file(edit: bool) -> Setup:
    # A committed spend file of an older run, then deleted or edited: either would take its
    # spend out of the cap.
    def setup(repo: SimpleNamespace, mp: pytest.MonkeyPatch, tmp: Path) -> Callable[[], Any]:
        calls = repo.root / "runs" / "old" / "calls.jsonl"
        calls.parent.mkdir()
        calls.write_text(json.dumps({"cost_usd": 1.0}) + "\n", encoding="utf-8")
        _commit(repo.root, "old run")
        if edit:
            calls.write_text(json.dumps({"cost_usd": 0.0}) + "\n", encoding="utf-8")
        else:
            calls.unlink()
        return _attempt()

    return setup


def _config_broken(repo: SimpleNamespace, mp: pytest.MonkeyPatch, tmp: Path) -> Callable[[], Any]:
    with (repo.root / "config" / "mini.yaml").open("a", encoding="utf-8") as f:
        f.write("  model_kwargs:\n    drop_params: true\n")
    _commit(repo.root, "change config")
    return _attempt()


def _no_dataset(repo: SimpleNamespace, mp: pytest.MonkeyPatch, tmp: Path) -> Callable[[], Any]:
    (repo.root / "data" / "datasets" / "baseline" / "test.parquet").unlink()
    return _attempt()


def _rewrite_dataset(variant: str, change: Callable[[list[dict]], list[dict]]) -> Setup:
    # data/datasets/ is ignored, so the clean-tree check cannot see this.
    def setup(repo: SimpleNamespace, mp: pytest.MonkeyPatch, tmp: Path) -> Callable[[], Any]:
        folder = repo.root / "data" / "datasets" / variant
        write_subset(change(pq.read_table(folder / "test.parquet").to_pylist()), folder)
        return _attempt(variant=variant)

    return setup


def _edited_statement(rows: list[dict]) -> list[dict]:
    rows[0]["problem_statement"] += " Also this."
    return rows


def _tfidf_block_changed(
    repo: SimpleNamespace, mp: pytest.MonkeyPatch, tmp: Path
) -> Callable[[], Any]:
    # New committed blocks, while the tfidf dataset still holds the old ones.
    path = repo.root / "data" / "blocks" / "tfidf.json"
    block = json.loads(path.read_text(encoding="utf-8"))
    block["tasks"][0]["functions"][0]["doc"] = "Help more."
    _write_json(path, block)
    _commit(repo.root, "new blocks")
    return _attempt(variant="tfidf")


def _litellm_version(repo: SimpleNamespace, mp: pytest.MonkeyPatch, tmp: Path) -> Callable[[], Any]:
    mp.setattr(
        metadata, "version", lambda name: "1.82.7" if name == "litellm" else REAL_VERSION(name)
    )
    return _attempt()


def _instances(instances: list[str]) -> Setup:
    return lambda repo, mp, tmp: _attempt(instances=instances)


def _smoke_and_instances(
    repo: SimpleNamespace, mp: pytest.MonkeyPatch, tmp: Path
) -> Callable[[], Any]:
    argv = ["run", "--variant", "baseline", "--run-id", "r1", "--smoke", "--instances", IDS[0]]
    return lambda: _main(argv)


def _rerun_of_nothing(
    repo: SimpleNamespace, mp: pytest.MonkeyPatch, tmp: Path
) -> Callable[[], Any]:
    return _attempt(instances=[IDS[1]], rerun_of="old")


def _rerun(instances: list[str], variant: str = "baseline") -> Setup:
    def setup(repo: SimpleNamespace, mp: pytest.MonkeyPatch, tmp: Path) -> Callable[[], Any]:
        _old_run(repo)
        return _attempt(variant=variant, instances=instances, rerun_of="old")

    return setup


def _rerun_without_trajectory(
    repo: SimpleNamespace, mp: pytest.MonkeyPatch, tmp: Path
) -> Callable[[], Any]:
    # Trajectories are not committed, so a clone of a final run has none; its manifest still
    # says the task ran to an agent outcome.
    _old_run(repo)
    (repo.root / "runs" / "old" / IDS[0] / f"{IDS[0]}.traj.json").unlink()
    return _attempt(instances=[IDS[0]], rerun_of="old")


def _never_settled(repo: SimpleNamespace) -> None:
    # The old run as a process that died before its final manifest (SIGKILL, OOM, a reboot)
    # left it: the start manifest, still running with no task entries, beside the task files.
    # Its first task submitted, its second ended with a provider error, its third never started.
    _old_run(repo)
    images = _batch_images(repo)

    def unsettled(manifest: dict) -> None:
        manifest.update(status="running", ended_at_utc=None, tasks={}, instances=IDS[:3])
        manifest["images"] = {iid: images[iid] for iid in IDS[:3]}

    _edit_old(repo, unsettled)


def _rerun_never_settled(
    repo: SimpleNamespace, mp: pytest.MonkeyPatch, tmp: Path
) -> Callable[[], Any]:
    _never_settled(repo)
    return _attempt(instances=[IDS[0]], rerun_of="old")


def _without_preds_entry(traj: dict | None = None) -> Callable[[SimpleNamespace], None]:
    # The never-settled run killed between process_instance's last two writes, the trajectory's
    # and the preds entry's (run/benchmarks/swebench.py lines 164 and 176): its first task has a
    # trajectory, the given one or else its own, but no preds entry.
    def setup(repo: SimpleNamespace) -> None:
        _never_settled(repo)
        run_dir = repo.root / "runs" / "old"
        if traj is not None:
            _write_json(run_dir / IDS[0] / f"{IDS[0]}.traj.json", traj)
        swebench.remove_from_preds_file(run_dir / "preds.json", IDS[0])

    return setup


def _rerun_submitted_before_the_crash(
    repo: SimpleNamespace, mp: pytest.MonkeyPatch, tmp: Path
) -> Callable[[], Any]:
    _without_preds_entry()(repo)
    return _attempt(instances=[IDS[0]], rerun_of="old")


def _rerun_ended_before_the_crash(outcome: str) -> Setup:
    # Any agent outcome reached before the crash, not only a submission, is never paid for twice.
    def setup(repo: SimpleNamespace, mp: pytest.MonkeyPatch, tmp: Path) -> Callable[[], Any]:
        _without_preds_entry(_trajectory(outcome))(repo)
        return _attempt(instances=[IDS[0]], rerun_of="old")

    return setup


def _rerun_crashed_ended(outcome: str) -> Setup:
    # The crashed run's task keeps its preds entry: a trajectory that ended in an agent outcome
    # other than Submitted still settles it, so it is never paid for twice.
    def setup(repo: SimpleNamespace, mp: pytest.MonkeyPatch, tmp: Path) -> Callable[[], Any]:
        _never_settled(repo)
        traj = repo.root / "runs" / "old" / IDS[0] / f"{IDS[0]}.traj.json"
        _write_json(traj, _trajectory(outcome))
        return _attempt(instances=[IDS[0]], rerun_of="old")

    return setup


def _rerun_of_a_rerun_task(
    repo: SimpleNamespace, mp: pytest.MonkeyPatch, tmp: Path
) -> Callable[[], Any]:
    # r2 already reruns IDS[1] of old; the owner reruns the newest folder, so no task is paid
    # for twice.
    _old_run(repo)
    assert _run(run_id="r2", instances=[IDS[1]], rerun_of="old")["status"] == "final"
    return _attempt(run_id="r3", instances=[IDS[1]], rerun_of="old")


def _rerun_settled_ended(outcome: str) -> Setup:
    # A final run's task that ran to an agent outcome other than a submission: never paid twice.
    def setup(repo: SimpleNamespace, mp: pytest.MonkeyPatch, tmp: Path) -> Callable[[], Any]:
        _old_run(repo)
        _write_json(
            repo.root / "runs" / "old" / IDS[0] / f"{IDS[0]}.traj.json", _trajectory(outcome)
        )

        def ended(manifest: dict) -> None:
            manifest["tasks"][IDS[0]]["exit_status"] = outcome

        _edit_old(repo, ended)
        return _attempt(instances=[IDS[0]], rerun_of="old")

    return setup


def _rerun_torn(name: str) -> Setup:
    # The crash tore a file mid-write: no task of that run is taken, and loudly.
    def setup(repo: SimpleNamespace, mp: pytest.MonkeyPatch, tmp: Path) -> Callable[[], Any]:
        _never_settled(repo)
        path = repo.root / "runs" / "old" / (name.format(iid=IDS[0]))
        path.write_text('{"info": {"exit_st', encoding="utf-8")
        return _attempt(instances=[IDS[2]], rerun_of="old")

    return setup


def _in_results_without_manifest(
    repo: SimpleNamespace, mp: pytest.MonkeyPatch, tmp: Path
) -> Callable[[], Any]:
    _listed_in_results(repo, lambda manifest: None)
    (repo.root / "runs" / "old" / "manifest.json").unlink()
    _commit(repo.root, "no manifest")
    return _attempt()


def _rerun_changed(change: Callable[[dict], None]) -> Setup:
    def setup(repo: SimpleNamespace, mp: pytest.MonkeyPatch, tmp: Path) -> Callable[[], Any]:
        _old_run(repo)
        _edit_old(repo, change)
        return _attempt(instances=[IDS[1]], rerun_of="old")

    return setup


def _listed_in_results(repo: SimpleNamespace, change: Callable[[dict], None]) -> None:
    # results/runs.csv lists the old run, graded as every run there is; `change` edits its
    # manifest under runs/.
    old = _old_run(repo)
    grade = {
        "grade_id": "old-20261129T094000Z",
        "swebench": "5.0.2",
        "dataset": "SWE-bench/SWE-bench_Verified",
        "revision": REVISION,
        "rows_sha256": GRADED_ROWS,
        "report": "grades/anthropic__claude-haiku-5-5.old-20261129T094000Z.json",
        "graded_at_utc": "2026-11-29T09:40:00+00:00",
        "ambiguous_failure_ids": [],
    }

    def graded(manifest: dict) -> None:
        manifest["grade"] = grade
        change(manifest)

    _edit_old(repo, graded)
    row = [*(str(old[k]) for k in RUN_FIELDS), IDS[0], *[""] * 10]
    with (repo.root / "results" / "runs.csv").open("a", encoding="utf-8") as f:
        f.write(",".join(row) + "\n")
    _commit(repo.root, "results of old")


def _in_results(change: Callable[[dict], None]) -> Setup:
    # The old run in results/ with other settings: this run's rows would sit beside its rows as
    # one experiment.
    def setup(repo: SimpleNamespace, mp: pytest.MonkeyPatch, tmp: Path) -> Callable[[], Any]:
        _listed_in_results(repo, change)
        return _attempt()

    return setup


def _in_results_then_lock_changed(
    repo: SimpleNamespace, mp: pytest.MonkeyPatch, tmp: Path
) -> Callable[[], Any]:
    # The old run in results/ ran on the lock as it was; the committed lock has changed since (a
    # comment keeps it valid TOML), as a dependency bump would.
    _listed_in_results(repo, lambda manifest: None)
    with (repo.root / "uv.lock").open("a", encoding="utf-8") as f:
        f.write("# newer lock\n")
    _commit(repo.root, "change the lock")
    return _attempt()


def _no_runs_csv(repo: SimpleNamespace, mp: pytest.MonkeyPatch, tmp: Path) -> Callable[[], Any]:
    # The repo commits it, so a missing one is never taken for no run in results/.
    (repo.root / "results" / "runs.csv").unlink()
    _commit(repo.root, "no results")
    return _attempt()


def _set(key: str, value: Any) -> Callable[[dict], None]:
    def change(data: dict) -> None:
        data[key] = value

    return change


def _set_grade(key: str, value: str) -> Callable[[dict], None]:
    def change(manifest: dict) -> None:
        manifest["grade"][key] = value

    return change


def _set_image_id(manifest: dict) -> None:
    manifest["images"][IDS[1]]["id"] = "sha256:" + "d" * 64


def _set_task_entry(manifest: dict) -> None:
    manifest["task_sha256"][IDS[1]] = "0" * 64


def _images_file(change: Callable[[dict], None]) -> Setup:
    def setup(repo: SimpleNamespace, mp: pytest.MonkeyPatch, tmp: Path) -> Callable[[], Any]:
        _set_images_file(repo, change)
        return _attempt()

    return setup


def _no_images_file(repo: SimpleNamespace, mp: pytest.MonkeyPatch, tmp: Path) -> Callable[[], Any]:
    (repo.root / "data" / "images.json").unlink()
    _commit(repo.root, "no images")
    return _attempt()


def _first_record(key: str, value: Any) -> Callable[[dict], None]:
    def change(data: dict) -> None:
        data["images"][IDS[0]][key] = value

    return change


def _drop_first_record(data: dict) -> None:
    del data["images"][IDS[0]]


def _local(change: Callable[[dict], None]) -> Setup:
    def setup(repo: SimpleNamespace, mp: pytest.MonkeyPatch, tmp: Path) -> Callable[[], Any]:
        change(repo.docker.local)
        return _attempt()

    return setup


def _local_first(key: str, value: Any) -> Callable[[dict], None]:
    def change(local: dict) -> None:
        local[f"docker.io/{_image(IDS[0])}"][key] = value

    return change


def _local_absent(local: dict) -> None:
    del local[f"docker.io/{_image(IDS[0])}"]


def _low_disk(repo: SimpleNamespace, mp: pytest.MonkeyPatch, tmp: Path) -> Callable[[], Any]:
    mp.setattr(runner, "free_gb", lambda: runner.MIN_FREE_GB - 0.5)
    return _attempt()


def _low_disk_at(where: str) -> Setup:
    # The real free_gb: Docker's root, containerd's root when it holds the images, and runs/;
    # only `where` is short of space.
    def setup(repo: SimpleNamespace, mp: pytest.MonkeyPatch, tmp: Path) -> Callable[[], Any]:
        docker_root, containerd = tmp / "docker", tmp / "containerd"
        docker_root.mkdir()
        containerd.mkdir()
        repo.docker.info = {
            "DockerRootDir": str(docker_root),
            "DriverStatus": [["driver-type", "io.containerd.snapshotter.v1"]],
        }
        mp.setattr(runner, "free_gb", REAL_FREE_GB)
        mp.setattr(runner, "CONTAINERD_ROOT", containerd)
        short = {"docker": docker_root, "containerd": containerd, "runs": repo.root / "runs"}[where]

        def disk_usage(path: Any) -> SimpleNamespace:
            return SimpleNamespace(free=1e9 if Path(path) == short else 100e9)

        mp.setattr(shutil, "disk_usage", disk_usage)
        return _attempt()

    return setup


def _torn_spend_row(repo: SimpleNamespace, mp: pytest.MonkeyPatch, tmp: Path) -> Callable[[], Any]:
    calls = repo.root / "runs" / "old" / "calls.jsonl"
    calls.parent.mkdir()
    calls.write_text('{"cost_usd": 0.5}\n{"cost_usd": 0.', encoding="utf-8")
    return _attempt()


def _no_price(repo: SimpleNamespace, mp: pytest.MonkeyPatch, tmp: Path) -> Callable[[], Any]:
    def get_model_info(model: str) -> NoReturn:
        raise Exception(f"no price for {model}")

    mp.setattr(litellm, "get_model_info", get_model_info)
    return _attempt()


def _room_for_fewer_calls_than_workers(
    repo: SimpleNamespace, mp: pytest.MonkeyPatch, tmp: Path
) -> Callable[[], Any]:
    # Room under the cap for more than one first call, but not for one per worker.
    first = pq.read_table(runner.DATASETS / "baseline" / "test.parquet").to_pylist()[0]
    max_tokens = get_config_from_spec(runner.CONFIG)["model"]["max_tokens"]
    message = [{"role": "user", "content": first["problem_statement"]}]
    cap = (runner.WORKERS - 0.5) * llm._worst_case_usd(MODEL, message, max_tokens, [BASH_TOOL])
    return _dotenv(f"ANTHROPIC_API_KEY={KEY}\nSPEND_CAP_USD={cap}\n")(repo, mp, tmp)


# One case per startup check: what to set up, the error, and a pattern its message matches.
REFUSALS: dict[str, tuple[Setup, type[BaseException], str]] = {
    "host darwin arm64": (_host("Darwin", "arm64"), RuntimeError, "x86_64"),
    "host linux aarch64": (_host("Linux", "aarch64"), RuntimeError, "x86_64"),
    "lock held": (_lock_held, RuntimeError, "runner.lock"),
    "key exported": (_exported("ANTHROPIC_API_KEY"), RuntimeError, "ANTHROPIC_API_KEY"),
    "cap exported": (_exported("SPEND_CAP_USD"), RuntimeError, "SPEND_CAP_USD"),
    "key missing": (_dotenv("SPEND_CAP_USD=10\n"), MissingEnv, "ANTHROPIC_API_KEY"),
    "cap missing": (_dotenv(f"ANTHROPIC_API_KEY={KEY}\n"), MissingEnv, "SPEND_CAP_USD"),
    **{
        f"mswea {name}": (_env_set(name), RuntimeError, name)
        for name in (
            "MSWEA_GLOBAL_COST_LIMIT",
            "MSWEA_GLOBAL_CALL_LIMIT",
            "MSWEA_COST_TRACKING",
            "MSWEA_DOCKER_EXECUTABLE",
        )
    },
    "mswea in .env": (
        _dotenv(DOTENV + "MSWEA_COST_TRACKING=ignore_errors\n"),
        RuntimeError,
        "MSWEA_COST_TRACKING",
    ),
    "mswea folder elsewhere": (
        _env_set("MSWEA_GLOBAL_CONFIG_DIR", "/elsewhere"),
        RuntimeError,
        "MSWEA_GLOBAL_CONFIG_DIR",
    ),
    "mswea folder with .env": (_mswea_dotenv, RuntimeError, r"\.env"),
    # The host's .env holds the key and the cap and nothing else (runbook step 5); a base URL, a
    # proxy or a LiteLLM setting there would route or log the calls this run pays for. Only the
    # names are reported, never a value.
    "base url in .env": (
        _dotenv(DOTENV + "ANTHROPIC_BASE_URL=https://proxy.example/v1\n"),
        RuntimeError,
        r"\.env .*ANTHROPIC_BASE_URL",
    ),
    "litellm setting in .env": (
        _dotenv(DOTENV + "LITELLM_LOG=DEBUG\nHTTPS_PROXY=https://proxy.example\n"),
        RuntimeError,
        r"\.env sets HTTPS_PROXY, LITELLM_LOG besides",
    ),
    "base url exported": (
        _env_set("ANTHROPIC_BASE_URL", "https://proxy.example/v1"),
        RuntimeError,
        "ANTHROPIC_BASE_URL",
    ),
    "api base exported": (
        _env_set("ANTHROPIC_API_BASE", "https://proxy.example/v1"),
        RuntimeError,
        "ANTHROPIC_API_BASE",
    ),
    "cache on": (_env_set("LLM_CACHE_DIR", "/tmp/cache"), RuntimeError, "LLM_CACHE_DIR"),
    "cache in .env": (
        _dotenv(DOTENV + "LLM_CACHE_DIR=/tmp/cache\n"),
        RuntimeError,
        "LLM_CACHE_DIR",
    ),
    **{
        f"run id {run_id!r}": (_run_id(run_id), ValueError, "run id")
        for run_id in ("a.b", "../x", "", "-x", "a/b", "x" * 65)
    },
    "run id taken": (_run_id_taken, ValueError, "exists"),
    "untracked file": (_untracked, RuntimeError, "notes.txt"),
    "modified file": (_modified, RuntimeError, "uv.lock"),
    "committed spend file deleted": (_spend_file(edit=False), RuntimeError, "calls.jsonl"),
    "committed spend file edited": (_spend_file(edit=True), RuntimeError, "calls.jsonl"),
    "config check": (_config_broken, ValueError, "model_kwargs"),
    "no dataset": (_no_dataset, FileNotFoundError, "make datasets"),
    # Each tfidf row still is its baseline row with its block; only the order changed.
    "dataset order": (_rewrite_dataset("tfidf", lambda rows: rows[::-1]), ValueError, "in order"),
    "baseline rows changed": (
        _rewrite_dataset("baseline", _edited_statement),
        ValueError,
        "pinned",
    ),
    "tfidf rows of older blocks": (_tfidf_block_changed, ValueError, "tfidf"),
    "litellm version": (_litellm_version, RuntimeError, "litellm"),
    "instances empty": (_instances([]), ValueError, "instances"),
    "instances repeated": (_instances([IDS[0], IDS[0]]), ValueError, IDS[0]),
    "instances unknown": (_instances(["nope"]), ValueError, "nope"),
    "smoke and instances": (_smoke_and_instances, ValueError, "smoke"),
    "rerun of nothing": (_rerun_of_nothing, ValueError, "old"),
    "rerun of an unlisted task": (_rerun([IDS[2]]), ValueError, IDS[2]),
    "rerun of a submitted task": (_rerun([IDS[0]]), ValueError, IDS[0]),
    "rerun of a submitted task without its trajectory": (
        _rerun_without_trajectory,
        ValueError,
        IDS[0],
    ),
    "rerun of a never-settled run's submitted task": (_rerun_never_settled, ValueError, IDS[0]),
    "rerun of a task that submitted before the crash": (
        _rerun_submitted_before_the_crash,
        ValueError,
        rf"does not mark \['{IDS[0]}'\]",
    ),
    **{
        f"rerun of a task that ended {outcome} before the crash": (
            _rerun_ended_before_the_crash(outcome),
            ValueError,
            rf"does not mark \['{IDS[0]}'\]",
        )
        for outcome in ("LimitsExceeded", "TimeExceeded", "RepeatedFormatError")
    },
    **{
        f"rerun of a crashed run's task with its preds entry that ended {outcome}": (
            _rerun_crashed_ended(outcome),
            ValueError,
            rf"does not mark \['{IDS[0]}'\]",
        )
        for outcome in ("TimeExceeded", "RepeatedFormatError")
    },
    **{
        f"rerun of a settled run's task that ended {outcome}": (
            _rerun_settled_ended(outcome),
            ValueError,
            rf"does not mark \['{IDS[0]}'\]",
        )
        for outcome in ("LimitsExceeded", "TimeExceeded", "RepeatedFormatError")
    },
    **{
        f"rerun of a never-settled run with a torn {name}": (
            _rerun_torn(path),
            json.JSONDecodeError,
            "Unterminated|Expecting",
        )
        for name, path in (
            ("trajectory", "{iid}/{iid}.traj.json"),
            ("preds.json", "preds.json"),
        )
    },
    "rerun of another variant": (_rerun([IDS[1]], "tfidf"), ValueError, "variant"),
    "rerun of another config": (
        _rerun_changed(_set("config_sha256", "0" * 64)),
        ValueError,
        "config_sha256",
    ),
    "rerun of another dataset": (
        _rerun_changed(_set("dataset_sha256", "0" * 64)),
        ValueError,
        "dataset_sha256",
    ),
    "rerun with other versions": (
        _rerun_changed(_set("versions", {"python": "3.11.0"})),
        ValueError,
        "versions",
    ),
    "rerun on another image": (_rerun_changed(_set_image_id), ValueError, "image"),
    "rerun with other code": (
        _rerun_changed(_set("code_sha256", {"integrations/llm.py": "0" * 64})),
        ValueError,
        "code_sha256",
    ),
    "rerun of a task another run reruns": (
        _rerun_of_a_rerun_task,
        ValueError,
        rf"run r2 already reruns \['{IDS[1]}'\] of old: rerun r2 instead",
    ),
    "rerun of another task entry": (
        _rerun_changed(_set_task_entry),
        ValueError,
        rf"the task entry of \['{IDS[1]}'\]",
    ),
    "another config than a run in results": (
        _in_results(_set("config_sha256", "0" * 64)),
        ValueError,
        "r1 is not the experiment of old .*config_sha256",
    ),
    "other code than a run in results": (
        _in_results(_set("code_sha256", {"integrations/llm.py": "0" * 64})),
        ValueError,
        "r1 is not the experiment of old .*code_sha256",
    ),
    **{
        f"other {key} than a run in results": (
            _in_results(change),
            ValueError,
            f"r1 is not the experiment of old .*differ in {key}",
        )
        for key, change in (
            ("limits", lambda m: m["limits"].update(step_limit=m["limits"]["step_limit"] + 1)),
            ("versions", lambda m: m["versions"].update(python="3.11.0")),
            ("workers", _set("workers", 1)),
            ("model", _set("model", "anthropic/claude-sonnet-5-5")),
        )
    },
    "another image than a run in results": (
        _in_results(_set_image_id),
        ValueError,
        f"r1 is not the experiment of old .*the image of {IDS[1]}",
    ),
    "another task entry than a run in results": (
        _in_results(_set_task_entry),
        ValueError,
        f"r1 is not the experiment of old .*the task entry of {IDS[1]}",
    ),
    "a run in results without its manifest": (
        _in_results_without_manifest,
        ValueError,
        r"old is in .*runs.csv, but there is no",
    ),
    "another uv.lock than a run in results": (
        _in_results_then_lock_changed,
        ValueError,
        "r1 is not the experiment of old .*differ in versions",
    ),
    # The grade the run will get is known before any spend: the lock's swebench, the harness
    # revision and data/images.json's rows sha256.
    "another rows sha256 graded than a run in results": (
        _in_results(_set_grade("rows_sha256", "1" * 64)),
        ValueError,
        "r1 is not the experiment of old .*the grade's rows_sha256",
    ),
    "another swebench graded than a run in results": (
        _in_results(_set_grade("swebench", "5.0.1")),
        ValueError,
        "r1 is not the experiment of old .*the grade's swebench",
    ),
    "another revision graded than a run in results": (
        _in_results(_set_grade("revision", "f" * 40)),
        ValueError,
        "r1 is not the experiment of old .*the grade's revision",
    ),
    "no results/runs.csv": (_no_runs_csv, FileNotFoundError, "runs.csv"),
    "no images file": (_no_images_file, RuntimeError, "check-images"),
    "task not gold-checked": (_images_file(_drop_first_record), RuntimeError, IDS[0]),
    "gold patch unresolved": (
        _images_file(_first_record("gold", "unresolved")),
        RuntimeError,
        IDS[0],
    ),
    "gold patch not applied": (_images_file(_first_record("gold", "error")), RuntimeError, IDS[0]),
    "gold patch empty": (
        _images_file(_first_record("gold", "empty_patch")),
        RuntimeError,
        IDS[0],
    ),
    "another image name": (
        _images_file(_first_record("image", "swebench/other:latest")),
        RuntimeError,
        IDS[0],
    ),
    "image absent": (_local(_local_absent), RuntimeError, IDS[0]),
    "image id changed": (_local(_local_first("Id", "sha256:" + "f" * 64)), RuntimeError, IDS[0]),
    "image digest gone": (_local(_local_first("RepoDigests", [])), RuntimeError, IDS[0]),
    "low disk": (_low_disk, RuntimeError, "disk"),
    "low disk on Docker's root": (_low_disk_at("docker"), RuntimeError, "disk"),
    "low disk on containerd's root": (_low_disk_at("containerd"), RuntimeError, "disk"),
    "low disk on runs/": (_low_disk_at("runs"), RuntimeError, "disk"),
    "torn spend row": (_torn_spend_row, ValueError, "calls.jsonl"),
    "no price": (_no_price, llm.CostUnknown, MODEL),
    "no room under the cap": (
        _dotenv(f"ANTHROPIC_API_KEY={KEY}\nSPEND_CAP_USD=0.0001\n"),
        llm.SpendCapExceeded,
        "SPEND_CAP_USD",
    ),
    "room for fewer first calls than workers": (
        _room_for_fewer_calls_than_workers,
        llm.SpendCapExceeded,
        f"{runner.WORKERS} first calls",
    ),
}


@pytest.mark.parametrize("case", sorted(REFUSALS))
def test_T22_refuses_before_writing(
    case: str, repo: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    setup, error, pattern = REFUSALS[case]
    attempt = setup(repo, monkeypatch, tmp_path)
    before = _listing(repo.root)
    with pytest.raises(error, match=pattern) as raised:
        attempt()
    # No run folder and nothing else under runs/; no value of a key or an exported cap.
    assert _listing(repo.root) == before
    assert not (repo.root / "runs" / "r1").exists() or case in ("lock held", "run id taken")
    assert not [v for v in (KEY, "exported-value", "proxy.example") if v in str(raised.value)]


def test_T22_runs_beside_its_experiment_in_results(repo: SimpleNamespace) -> None:
    # PR 8's case: another variant, on another dataset and commit, beside a graded baseline run
    # of the same experiment in results/; this run has no grade record yet.
    _listed_in_results(repo, lambda manifest: None)
    beside = _run(variant="tfidf", run_id="r2", instances=[IDS[0]])
    assert (beside["status"], beside["grade"]) == ("final", None)


def test_T22_runs_beside_a_run_of_another_spend_cap(repo: SimpleNamespace) -> None:
    # The budget the owner may raise between variants is left out of the comparison at the start.
    _listed_in_results(repo, lambda manifest: manifest["limits"].update(spend_cap_usd=5.0))
    assert _run(variant="tfidf", run_id="r2", instances=[IDS[0]])["status"] == "final"


def test_T22_require_host_takes_the_x86_64_linux_host(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    REAL_REQUIRE_HOST()


def test_T22_import_sets_the_config_dir_first(tmp_path: Path) -> None:
    # Both exported empty, which mini-swe-agent reads as unset. The runner imports mini-swe-agent
    # before the model module, so its own lines must set both; else that import creates the
    # user's config folder, loads the .env in it and prints a banner before run() can refuse.
    home = tmp_path / "home"
    home.mkdir()
    code = (
        "import sys, integrations.runner, minisweagent\n"
        "print(minisweagent.global_config_dir, file=sys.stderr)\n"
    )
    env = {"PATH": os.environ["PATH"], "HOME": str(home)}
    env |= {"MSWEA_GLOBAL_CONFIG_DIR": "", "MSWEA_SILENT_STARTUP": ""}
    proc = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == ""
    assert proc.stderr.strip().splitlines()[-1] == str(env_module.MSWEA_DIR)
    assert list(home.rglob("mini-swe-agent")) == []


@pytest.mark.parametrize("signum", SIGNALS, ids=[s.name for s in SIGNALS])
def test_T22_ordered_stop(signum: signal.Signals, repo: SimpleNamespace) -> None:
    run_dir = repo.root / "runs" / "r1"
    run_dir.mkdir()
    config = get_config_from_spec(runner.CONFIG)
    rows = pq.read_table(runner.DATASETS / "baseline" / "test.parquet").to_pylist()
    # Tasks 1 and 2 are both inside the task before the signal, so neither can be refused.
    barrier = threading.Barrier(2, timeout=5)
    handlers: list[dict] = []

    def on_execute(iid: str, command: str) -> None:
        # After each task's first, booked query.
        barrier.wait()
        handlers.append({s: signal.getsignal(s) for s in SIGNALS})
        if iid == IDS[0]:
            os.kill(os.getpid(), signum)
        # The main loop sets STOP within 1 s of the signal; the next query raises Stopped.
        assert agent_model.STOP.wait(5)

    repo.on_execute = on_execute
    fakes = {iid: FakeCompletion(_reply("ls")) for iid in IDS}
    repo.completions.update(fakes)
    started: list[str] = []

    def process(instance: dict, folder: Path, cfg: dict, progress: Any) -> None:
        started.append(instance["instance_id"])
        swebench.process_instance(instance, folder, cfg, progress)

    before = {s: signal.getsignal(s) for s in SIGNALS}
    # run() loads .env once at start; complete() reads the cap from the process.
    env_module.require_env(["SPEND_CAP_USD"])
    tasks = runner.run_batch(rows, run_dir, config, _batch_images(repo), process=process)

    assert {s: signal.getsignal(s) for s in SIGNALS} == before
    assert handlers == [dict.fromkeys(SIGNALS, runner._on_signal)] * 2
    assert sorted(started) == IDS[:2]
    assert list(tasks) == IDS
    for iid in IDS[:2]:
        assert tasks[iid]["status"] == "ran"
        assert tasks[iid]["exit_status"] == "Stopped"
        assert len(fakes[iid].calls) == 1
    queued = [tasks[iid]["status"] for iid in IDS[2:]]
    assert set(queued) <= {"refused", "cancelled"} and "cancelled" in queued
    # Every call has its row; no request started after the signal.
    calls = _rows(run_dir / "calls.jsonl")
    assert sorted((r["task_id"], r["step"]) for r in calls) == [(IDS[0], 1), (IDS[1], 1)]
    assert agent_model.STOP_REASONS[0] == signum.name
    # process_instance kept each stopped task's trajectory and an empty patch.
    preds = json.loads((run_dir / "preds.json").read_text(encoding="utf-8"))
    assert {iid: p["model_patch"] for iid, p in preds.items()} == dict.fromkeys(IDS[:2], "")
    for iid in IDS[:2]:
        traj = json.loads((run_dir / iid / f"{iid}.traj.json").read_text(encoding="utf-8"))
        assert traj["info"]["exit_status"] == "Stopped"
    reasons = tuple(agent_model.STOP_REASONS)
    assert runner._final_status(tasks, reasons) == "stopped"
    # Both cut tasks ran and only a signal was requested: Stopped alone keeps the run stopped.
    assert runner._final_status({iid: tasks[iid] for iid in IDS[:2]}, reasons) == "stopped"


def test_T22_smoke_runs_the_first_task(repo: SimpleNamespace) -> None:
    assert _main(["run", "--variant", "baseline", "--run-id", "smoke-v1", "--smoke"]) == 0
    path = repo.root / "runs" / "smoke-v1" / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    assert (manifest["status"], manifest["instances"], list(manifest["tasks"])) == (
        "final",
        [IDS[0]],
        [IDS[0]],
    )


def test_T22_failed_final_write_keeps_the_start_manifest(
    repo: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The last write of a run fails, on a full disk: the start manifest stays, running with no
    # task entries, which a rerun reads as a run that ended without settling.
    real_write_json = runner.write_json

    def write_json(path: Path, data: dict) -> None:
        if data["status"] != "running":
            raise OSError(28, "No space left on device")
        real_write_json(path, data)

    monkeypatch.setattr(runner, "write_json", write_json)
    with pytest.raises(OSError, match="No space left"):
        _run(instances=[IDS[0]])
    path = repo.root / "runs" / "r1" / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    assert (manifest["status"], manifest["tasks"]) == ("running", {})
    # The lock is free for the next run.
    os.close(runner.hold_lock())


def test_T22_clean_head_reports_every_entry(monkeypatch: pytest.MonkeyPatch) -> None:
    out = " R new.py\0README.md\0 M other.py\0?? runs/r1/manifest.json\0"
    args: list[tuple[str, ...]] = []

    def fake_git(*a: str, cwd: Path | None = None) -> str:
        args.append(a)
        return out if a[0] == "status" else "abc\n"

    monkeypatch.setattr(runner, "git", fake_git)
    with pytest.raises(RuntimeError, match="other.py") as err:
        runner._clean_head()
    # Without renames every entry is one field; a finished run's untracked files wait.
    assert "--no-renames" in args[0]
    assert "runs/r1" not in str(err.value) and "README.md" in str(err.value)


def test_T22_write_json_keeps_the_old_file_when_a_write_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "manifest.json"
    runner.write_json(path, {"status": "running"})

    def full(fd: int) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(runner.os, "fsync", full)
    with pytest.raises(OSError, match="No space"):
        runner.write_json(path, {"status": "final"})
    assert json.loads(path.read_text(encoding="utf-8")) == {"status": "running"}
    assert [p.name for p in tmp_path.iterdir()] == ["manifest.json"]


def test_T22_late_signal_keeps_a_finished_run_final(repo: SimpleNamespace) -> None:
    # A SIGTERM while the only task runs its submit command, after its last model call: the
    # stop interrupts nothing, so the run stays final.
    def on_execute(iid: str, command: str) -> None:
        if command == SUBMIT:
            os.kill(os.getpid(), signal.SIGTERM)
            # The main loop has seen the signal before the task ends.
            assert agent_model.STOP.wait(5)

    repo.on_execute = on_execute
    manifest = _run(instances=[IDS[0]])
    assert agent_model.STOP_REASONS == ["SIGTERM"]
    assert (manifest["status"], manifest["stopped_reason"]) == ("final", None)
    assert manifest["tasks"][IDS[0]]["exit_status"] == "Submitted"
    saved = json.loads((repo.root / "runs" / "r1" / "manifest.json").read_text(encoding="utf-8"))
    assert (saved["status"], saved["stopped_reason"]) == ("final", None)
    # A task a signal ended, the cap, an outage or an error keeps the run stopped, and so does a
    # task that did not run, whatever its exit status: a dead container's agent ran to its limit,
    # and a task that raised after its process may keep Submitted. A task that ended with an error
    # that requests no stop (BadRequestError) beside a late signal does not.
    ran = {"status": "ran", "wall_s": 1.0, "error": None}
    signal_stop, cap, outage = ("SIGTERM",), ("spend_cap",), ("provider",)
    for task_status, exit_status, reasons, stopped in (
        ("ran", "Submitted", signal_stop, False),
        ("ran", "LimitsExceeded", signal_stop, False),
        ("ran", "BadRequestError", signal_stop, False),
        ("ran", "Stopped", signal_stop, True),
        ("ran", "SpendCapExceeded", cap, True),
        ("ran", "RateLimitError", outage, True),
        ("ran", "Submitted", ("SIGTERM", "error"), True),
        ("environment", "LimitsExceeded", signal_stop, True),
        ("error", "Submitted", signal_stop, True),
    ):
        tasks = {
            IDS[0]: {**ran, "exit_status": "Submitted"},
            IDS[1]: {**ran, "status": task_status, "exit_status": exit_status},
        }
        expected = "stopped" if stopped else "final"
        assert runner._final_status(tasks, reasons) == expected, (task_status, exit_status)
        plain = "final" if task_status == "ran" and exit_status != "Stopped" else "stopped"
        assert runner._final_status(tasks, ()) == plain, (task_status, exit_status)


def test_T22_late_signal_beside_a_task_error_keeps_the_run_final(
    repo: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    # IDS[1] ends with a BadRequestError, which requests no stop; the SIGTERM comes while IDS[0]
    # runs its submit command, after both tasks' last model calls: it interrupts nothing.
    bad = litellm.BadRequestError(message="bad", model=MODEL, llm_provider="anthropic")
    repo.completions[IDS[1]] = FakeCompletion(bad)
    ended = threading.Event()
    real_end = runner._Progress.on_instance_end

    def on_instance_end(self: Any, iid: str, exit_status: str | None) -> None:
        real_end(self, iid, exit_status)
        if iid == IDS[1]:
            ended.set()

    monkeypatch.setattr(runner._Progress, "on_instance_end", on_instance_end)

    def on_execute(iid: str, command: str) -> None:
        if command == SUBMIT:
            assert ended.wait(5)
            os.kill(os.getpid(), signal.SIGTERM)
            assert agent_model.STOP.wait(5)

    repo.on_execute = on_execute
    manifest = _run(instances=IDS[:2])
    assert manifest["tasks"][IDS[1]]["exit_status"] == "BadRequestError"
    # As the same tasks settle without the signal (_old_run), and as ARCHITECTURE.md promises.
    assert (manifest["status"], manifest["stopped_reason"]) == ("final", None)


def test_T22_signal_handler_takes_no_lock() -> None:
    # A signal handler that set STOP would wait on the Event's lock, which a second signal's
    # handler, nested inside the first, never gets back.
    held, release = threading.Event(), threading.Event()

    def hold() -> None:
        with agent_model.STOP._cond:
            held.set()
            release.wait(5)

    holder = threading.Thread(target=hold)
    holder.start()
    caller = threading.Thread(target=runner._on_signal, args=(signal.SIGTERM, None))
    try:
        assert held.wait(5)
        caller.start()
        caller.join(1)
        assert not caller.is_alive()
        assert agent_model.STOP_REASONS == ["SIGTERM"]
        assert not agent_model.STOP.is_set()
    finally:
        release.set()
        holder.join(5)
        if caller.ident is not None:
            caller.join(5)


def test_T22_spend_cap_stops_the_batch(repo: SimpleNamespace) -> None:
    # An adapter fault at the first task's query (an answer LiteLLM could not price) stops the
    # batch; the second task waits for the stop, so its query is refused. Both tasks are past
    # their start checks before the first one queries, so the second is never refused there.
    repo.completions[IDS[0]] = FakeCompletion(_reply("ls", cost=None))
    both_started = threading.Barrier(2, timeout=5)

    def wait_for_the_fault(iid: str) -> None:
        both_started.wait()
        if iid != IDS[0]:
            agent_model.STOP.wait(5)

    repo.on_environment = wait_for_the_fault
    faulted = _run(run_id="r0")
    assert (faulted["status"], faulted["stopped_reason"]) == ("stopped", "error")
    assert faulted["tasks"][IDS[0]]["exit_status"] == "CostUnknown"
    assert faulted["tasks"][IDS[1]]["exit_status"] == "Stopped"
    assert all(faulted["tasks"][i]["status"] in ("refused", "cancelled") for i in IDS[2:])

    # Spend booked elsewhere since the start check: the first query meets the cap, and no
    # request starts after it.
    _clear_stop()
    ready = threading.Event()
    both_in = threading.Barrier(2, timeout=5)

    def on_environment(iid: str) -> None:
        both_in.wait()
        if iid == IDS[0]:
            other = repo.root / "runs" / "other"
            other.mkdir()
            (other / "calls.jsonl").write_text(json.dumps({"cost_usd": 10.0}) + "\n")
            ready.set()
        else:
            ready.wait(5)

    repo.on_environment = on_environment
    never = {iid: FakeCompletion() for iid in IDS}
    repo.completions.update(never)
    capped = _run(run_id="r1")
    assert (capped["status"], capped["stopped_reason"]) == ("stopped", "spend_cap")
    assert capped["tasks"][IDS[0]]["exit_status"] == "SpendCapExceeded"
    assert capped["tasks"][IDS[1]]["exit_status"] in ("SpendCapExceeded", "Stopped")
    assert all(capped["tasks"][i]["status"] in ("refused", "cancelled") for i in IDS[2:])
    assert all(fake.calls == [] for fake in never.values())

    # The only task hits the cap: every task ran, and the run still ends stopped.
    _clear_stop()
    (repo.root / ".env").write_text(DOTENV.replace("=10", "=20"), encoding="utf-8")
    other = repo.root / "runs" / "other" / "calls.jsonl"

    def spend_again(iid: str) -> None:
        with other.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"cost_usd": 10.0}) + "\n")

    repo.on_environment = spend_again
    alone = _run(run_id="r3", instances=[IDS[0]])
    assert alone["tasks"][IDS[0]] == {
        "status": "ran",
        "exit_status": "SpendCapExceeded",
        "wall_s": alone["tasks"][IDS[0]]["wall_s"],
        "error": None,
    }
    assert (alone["status"], alone["stopped_reason"]) == ("stopped", "spend_cap")

    # A torn spend row refuses the next start before any folder exists.
    _clear_stop()
    with (repo.root / "runs" / "other" / "calls.jsonl").open("a", encoding="utf-8") as f:
        f.write('{"cost_usd": 0.')
    with pytest.raises(ValueError, match="calls.jsonl"):
        _run(run_id="r2")
    assert not (repo.root / "runs" / "r2").exists()


def test_T22_provider_outage_stops_the_batch(
    repo: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The first task's query meets an outage: complete()'s 3 attempts, here without their waits,
    # end with a RateLimitError, and the batch stops instead of draining the queue task by task.
    monkeypatch.setattr(llm, "_REJECTED_BACKOFF_S", 0.0)
    limited = litellm.RateLimitError(message="overloaded", model=MODEL, llm_provider="anthropic")
    repo.completions[IDS[0]] = FakeCompletion(limited, limited, limited)
    # Both tasks are past their start checks before the first one queries; the second queries
    # only after the stop.
    both_started = threading.Barrier(2, timeout=5)

    def wait_for_the_outage(iid: str) -> None:
        both_started.wait()
        if iid != IDS[0]:
            agent_model.STOP.wait(5)

    repo.on_environment = wait_for_the_outage
    manifest = _run()
    assert (manifest["status"], manifest["stopped_reason"]) == ("stopped", "provider")
    assert manifest["tasks"][IDS[0]]["exit_status"] == "RateLimitError"
    assert manifest["tasks"][IDS[1]]["exit_status"] == "Stopped"
    # The later tasks never start.
    assert all(manifest["tasks"][i]["status"] in ("refused", "cancelled") for i in IDS[2:])
    assert sorted(cfg["task_id"] for cfg in repo.seen) == IDS[:2]


def test_T22_manifest(
    repo: SimpleNamespace, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    head = _git(repo.root, "rev-parse", "HEAD").strip()
    run_dir = repo.root / "runs" / "r1"
    during: list[tuple[bool, str, dict]] = []

    def while_running(iid: str) -> None:
        # Inside each task: the lock is held, and the start manifest is on disk.
        try:
            os.close(runner.hold_lock())
            held = False
        except RuntimeError:
            held = True
        start = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        during.append((held, start["status"], start["tasks"]))

    writes: list[tuple[str, dict]] = []
    real_write_json = runner.write_json

    def write_json(path: Path, data: dict) -> None:
        # Up to the final manifest, a signal only requests a stop.
        writes.append((data["status"], {s: signal.getsignal(s) for s in SIGNALS}))
        real_write_json(path, data)

    repo.on_environment = while_running
    monkeypatch.setattr(runner, "write_json", write_json)
    before = {s: signal.getsignal(s) for s in SIGNALS}
    # --instances in any order runs them in task order.
    argv = ["run", "--variant", "baseline", "--run-id", "r1", "--instances", f"{IDS[1]},{IDS[0]}"]
    assert _main(argv) == 0
    assert json.loads(capsys.readouterr().out.splitlines()[-1]) == {
        "run_id": "r1",
        "status": "final",
        "stopped_reason": None,
    }
    assert during == [(True, "running", {})] * 2
    on_signal = dict.fromkeys(SIGNALS, runner._on_signal)
    assert writes == [("running", on_signal), ("final", on_signal)]
    assert {s: signal.getsignal(s) for s in SIGNALS} == before
    repo.on_environment = None
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    # The run fields of results/runs.csv, formed as in tests/unit/fixtures/runs.csv.
    fields = {k: manifest[k] for k in RUN_FIELDS}
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\+00:00", fields.pop("started_at_utc"))
    assert fields == {
        "run_id": "r1",
        "git_commit": head,
        "poc": "A",
        "variant": "baseline",
        "model": MODEL,
    }
    assert re.fullmatch(r"[0-9a-f]{40}", head)
    assert manifest["instances"] == IDS[:2]
    assert (manifest["status"], manifest["stopped_reason"]) == ("final", None)
    assert manifest["ended_at_utc"] >= manifest["started_at_utc"]
    assert (manifest["rerun_of"], manifest["rerun_of_git_commit"], manifest["grade"]) == (None,) * 3
    assert manifest["config_sha256"] == _sha256(repo.root / "config" / "mini.yaml")
    baseline = repo.root / "data" / "datasets" / "baseline" / "test.parquet"
    assert manifest["dataset_sha256"] == _sha256(baseline)
    assert manifest["versions"] == {
        "python": platform.python_version(),
        "mini-swe-agent": metadata.version("mini-swe-agent"),
        "litellm": metadata.version("litellm"),
        "uv.lock": _sha256(repo.root / "uv.lock"),
    }
    assert manifest["images"] == {iid: _batch_images(repo)[iid] for iid in IDS[:2]}
    # Each task's entry in data/tasks.json, and the code of the model path, which no config
    # sha256 covers.
    entries = json.loads((repo.root / "data" / "tasks.json").read_text(encoding="utf-8"))["tasks"]
    by_id = {task["instance_id"]: task for task in entries}
    assert manifest["task_sha256"] == {
        iid: hashlib.sha256(json.dumps(by_id[iid], sort_keys=True).encode()).hexdigest()
        for iid in IDS[:2]
    }
    assert manifest["code_sha256"] == {
        name: _sha256(ROOT / name)
        for name in ("integrations/llm.py", "integrations/agent_model.py")
    }
    # The values of config/mini.yaml, which Gate A sets from the smoke run.
    config = get_config_from_spec(runner.CONFIG)
    limits = ("step_limit", "cost_limit", "wall_time_limit_seconds")
    assert manifest["limits"] == {
        **{name: config["agent"][name] for name in limits},
        "max_tokens": config["model"]["max_tokens"],
        "spend_cap_usd": 10.0,
    }
    assert manifest["workers"] == 2
    assert manifest["spent_usd_at_start"] == 0.0
    assert list(manifest["tasks"]) == IDS[:2]
    for entry in manifest["tasks"].values():
        assert (entry["status"], entry["exit_status"], entry["error"]) == ("ran", "Submitted", None)
        assert entry["wall_s"] >= 0
    # Each task got its own config copy, with its task id and the run folder; nothing else of
    # the file's config changed.
    assert len(repo.seen) == 2 and repo.seen[0] is not repo.seen[1]
    assert sorted(c["task_id"] for c in repo.seen) == IDS[:2]
    model_block = get_config_from_spec(runner.CONFIG)["model"]
    for cfg in repo.seen:
        assert cfg["run_dir"] == str(run_dir)
        assert {k: v for k, v in cfg.items() if k not in ("task_id", "run_dir")} == model_block
    rows = _rows(run_dir / "calls.jsonl")
    assert sorted((r["task_id"], r["step"]) for r in rows) == [(IDS[0], 1), (IDS[1], 1)]
    # mini-swe-agent's console handler is gone and the run's file handler closed.
    handlers = logging.getLogger("minisweagent").handlers
    assert not [h for h in handlers if type(h).__name__ == "RichHandler"]
    assert not [h for h in handlers if isinstance(h, logging.FileHandler)]
    assert (run_dir / "minisweagent.log").exists()

    # A rerun of the tasks a run marks for one, recorded beside the run it reruns.
    old = _old_run(repo)
    rerun = _run(run_id="r2", instances=[IDS[1]], rerun_of="old")
    assert (rerun["status"], rerun["rerun_of"]) == ("final", "old")
    assert rerun["rerun_of_git_commit"] == old["git_commit"]
    # A variant whose rows hold the committed blocks.
    assert _run(variant="tfidf", run_id="r3", instances=[IDS[0]])["status"] == "final"

    # A stopped run exits 3.
    repo.completions[IDS[2]] = FakeCompletion(_reply("ls", cost=None))
    argv = ["run", "--variant", "baseline", "--run-id", "r4", "--instances", IDS[2]]
    assert _main(argv) == 3
    assert json.loads(capsys.readouterr().out.splitlines()[-1]) == {
        "run_id": "r4",
        "status": "stopped",
        "stopped_reason": "error",
    }


def _trajectory(exit_status: str, raw_output: str = "", returncode: int = 0) -> dict:
    tool = {"role": "tool", "content": "...", "tool_call_id": "toolu_1"}
    tool["extra"] = {"raw_output": raw_output, "returncode": returncode}
    exit_message = {"role": "exit", "content": exit_status}
    exit_message["extra"] = {"exit_status": exit_status, "submission": ""}
    messages = [{"role": "assistant", "content": "THOUGHT"}, tool, exit_message]
    return {"info": {"exit_status": exit_status, "submission": ""}, "messages": messages}


def _tool(raw_output: str, returncode: int | None) -> dict:
    return {"role": "tool", "extra": {"raw_output": raw_output, "returncode": returncode}}


def test_T22_daemon_error_is_the_last_commands_failure() -> None:
    # A container that died stays dead, so the task's last command fails too, with a nonzero
    # return code (docker exec's, or -1 for an exception). Nothing else marks a task `environment`.
    daemon = "Error response from daemon: No such container: x"
    ok = _tool("fine\n", 0)
    assistant = {"role": "assistant", "content": "THOUGHT"}
    # A command whose output merely starts with the daemon text and exits 0, last.
    assert not runner._daemon_error([assistant, _tool(daemon, 0)])
    # An earlier line with the text and a failing code, then a normal command: the container lives.
    assert not runner._daemon_error([assistant, _tool(daemon, 1), assistant, ok])
    # The last command failed with the text, whatever came before.
    assert runner._daemon_error([assistant, ok, assistant, _tool(daemon, 1)])
    assert runner._daemon_error([assistant, _tool(daemon, -1)])
    assert runner._daemon_error([assistant, _tool("Cannot connect to the Docker daemon at x", 1)])
    # No tool message, or a missing code, is no evidence.
    assert not runner._daemon_error([assistant])
    assert not runner._daemon_error([assistant, _tool(daemon, None)])


def _write_task(run_dir: Path, iid: str, traj: dict | None) -> None:
    if traj is not None:
        (run_dir / iid).mkdir(parents=True)
        _write_json(run_dir / iid / f"{iid}.traj.json", traj)
    swebench.update_preds_file(run_dir / "preds.json", iid, MODEL, "")


def test_T22_status(repo: SimpleNamespace, capsys: pytest.CaptureFixture[str]) -> None:
    run_dir = repo.root / "runs" / "s1"
    run_dir.mkdir()
    manifest = {
        "run_id": "s1",
        "status": "running",
        "stopped_reason": None,
        "started_at_utc": "2026-01-01T08:00:00+00:00",
        "ended_at_utc": None,
        "instances": IDS[:3],
        "tasks": {},
    }
    _write_json(run_dir / "manifest.json", manifest)
    _write_task(run_dir, IDS[0], _trajectory("Submitted"))
    _write_task(run_dir, IDS[1], _trajectory("LimitsExceeded"))
    rows = [{"task_id": IDS[0], "cost_usd": 0.25}, {"task_id": IDS[1], "cost_usd": 0.5}]
    # The last row is still being appended.
    text = "".join(json.dumps(r) + "\n" for r in rows) + '{"task_id": "x", "cost_usd": 0.'
    (run_dir / "calls.jsonl").write_text(text, encoding="utf-8")
    (run_dir / "unpriced.jsonl").write_text(json.dumps({"estimate_usd": 0.25}) + "\n")

    got = runner.status("s1")
    assert (got["run_id"], got["status"], got["stopped_reason"]) == ("s1", "running", None)
    assert got["tasks"] == {
        IDS[0]: {"preds": True, "trajectory": True, "exit_status": "Submitted", "rerun": False},
        IDS[1]: {
            "preds": True,
            "trajectory": True,
            "exit_status": "LimitsExceeded",
            "rerun": False,
        },
        IDS[2]: {"preds": False, "trajectory": False, "exit_status": None, "rerun": False},
    }
    assert got["exit_statuses"] == {"Submitted": 1, "LimitsExceeded": 1}
    assert got["spent_usd"] == pytest.approx(1.0)
    assert (got["finished"], got["instances"]) == (2, 3)
    assert got["mean_usd_per_task"] == pytest.approx(0.5)
    # Projected over every instance, not the finished ones.
    assert got["projected_usd"] == pytest.approx(1.5)
    assert got["elapsed_s"] > 0
    assert runner.main(["status", "--run-id", "s1"]) == 0
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["tasks"] == got["tasks"]

    # Once the run ended: a provider error, a dead container and a cancelled task need a rerun.
    _write_task(run_dir, IDS[2], _trajectory("LimitsExceeded", "Error response from daemon: x", 1))
    _write_json(run_dir / IDS[1] / f"{IDS[1]}.traj.json", _trajectory("RateLimitError"))
    entry = {"status": "ran", "exit_status": "Submitted", "wall_s": 1.0, "error": None}
    manifest |= {
        "status": "stopped",
        "stopped_reason": "environment",
        "ended_at_utc": "2026-01-01T09:00:00+00:00",
        "instances": IDS[:4],
        "tasks": {
            IDS[0]: entry,
            IDS[1]: {**entry, "exit_status": "RateLimitError"},
            IDS[2]: {**entry, "status": "environment", "exit_status": "LimitsExceeded"},
            IDS[3]: {**entry, "status": "cancelled", "exit_status": None, "wall_s": None},
        },
    }
    _write_json(run_dir / "manifest.json", manifest)
    got = runner.status("s1")
    assert {iid: t["rerun"] for iid, t in got["tasks"].items()} == {
        IDS[0]: False,
        IDS[1]: True,
        IDS[2]: True,
        IDS[3]: True,
    }
    assert got["elapsed_s"] == 3600.0
    assert (got["status"], got["stopped_reason"]) == ("stopped", "environment")
    # Without the ignored trajectory, as on a clone, the manifest's task status holds: a task
    # that ran to an agent outcome needs no rerun.
    (run_dir / IDS[0] / f"{IDS[0]}.traj.json").unlink()
    assert runner.status("s1")["tasks"][IDS[0]] == {
        "preds": True,
        "trajectory": False,
        "exit_status": "Submitted",
        "rerun": False,
    }
    # While a run goes on its manifest has no task status yet, so the files decide: a finished
    # task without a trajectory, or with a daemon error, needs a rerun.
    _write_json(run_dir / "manifest.json", {**manifest, "status": "running", "tasks": {}})
    assert {iid: t["rerun"] for iid, t in runner.status("s1")["tasks"].items()} == {
        IDS[0]: True,
        IDS[1]: True,
        IDS[2]: True,
        IDS[3]: False,
    }


def _without_trajectory(repo: SimpleNamespace) -> None:
    # The never-settled run's submitted task, its trajectory gone: the files cannot show how it
    # ended.
    _never_settled(repo)
    (repo.root / "runs" / "old" / IDS[0] / f"{IDS[0]}.traj.json").unlink()


def _settled_as(task_status: str) -> Callable[[SimpleNamespace], None]:
    # A stopped old run whose first task, submitted, has another task status: the status alone
    # marks it, whatever its files show.
    def setup(repo: SimpleNamespace) -> None:
        _old_run(repo)

        def stopped(manifest: dict) -> None:
            manifest.update(status="stopped", stopped_reason="SIGTERM")
            manifest["tasks"][IDS[0]]["status"] = task_status

        _edit_old(repo, stopped)

    return setup


# Per case: the old run, and the tasks a rerun of it takes.
RERUNS: dict[str, tuple[Callable[[SimpleNamespace], None], list[str]]] = {
    "a never-settled run's provider error": (_never_settled, [IDS[1]]),
    "a never-settled run's unfinished task": (_never_settled, [IDS[2]]),
    "a never-settled run's task without a trajectory": (_without_trajectory, [IDS[0]]),
    "a never-settled run's dead container without a preds entry": (
        _without_preds_entry(_trajectory("LimitsExceeded", "Error response from daemon: x", 1)),
        [IDS[0]],
    ),
    "a never-settled run's stopped task without a preds entry": (
        _without_preds_entry(_trajectory("Stopped")),
        [IDS[0]],
    ),
    **{
        f"a settled run's {task_status} task": (_settled_as(task_status), [IDS[0]])
        for task_status in ("environment", "refused", "cancelled", "error")
    },
}


@pytest.mark.parametrize(("key", "other"), [("workers", 1), ("model", "anthropic/other")])
def test_T22_rerun_refuses_other_workers_and_model(
    repo: SimpleNamespace, key: str, other: object
) -> None:
    # check_experiment compares both when results/ admits the run, so a rerun that differs would
    # be paid for and then refused.
    _old_run(repo)
    _edit_old(repo, lambda m: m.update({key: other}))
    with pytest.raises(ValueError, match=f"{key} differs"):
        _run(run_id="again", instances=[IDS[1]], rerun_of="old")
    assert not (repo.root / "runs" / "again").exists()


@pytest.mark.parametrize("case", sorted(RERUNS))
def test_T22_rerun_takes_the_marked_tasks(case: str, repo: SimpleNamespace) -> None:
    setup, ids = RERUNS[case]
    setup(repo)
    rerun = _run(run_id="r2", instances=ids, rerun_of="old")
    assert (rerun["status"], rerun["rerun_of"], rerun["instances"]) == ("final", "old", ids)


def _submitting(instance: dict, run_dir: Path, config: dict, progress: Any) -> None:
    # The other rows of the cases below: once a stop is requested, as process_instance with
    # the real model class, whose next query then raises Stopped.
    agent_model.STOP.wait(5)
    swebench.process_instance(instance, run_dir, config, progress)


def _first_row(bad: Callable[[dict, Path, Any], None]) -> Callable[..., None]:
    def process(instance: dict, run_dir: Path, config: dict, progress: Any) -> None:
        if instance["instance_id"] == IDS[0]:
            bad(instance, run_dir, progress)
        else:
            _submitting(instance, run_dir, config, progress)

    return process


def _raises(instance: dict, run_dir: Path, progress: Any) -> NoReturn:
    raise RuntimeError("could not start /home/someone/container")


def _exits(instance: dict, run_dir: Path, progress: Any) -> NoReturn:
    # No Exception: it leaves the task, and the pool keeps it on the task's future.
    raise SystemExit(1)


def _no_trajectory(instance: dict, run_dir: Path, progress: Any) -> None:
    # What process_instance leaves when the environment never started.
    swebench.update_preds_file(run_dir / "preds.json", instance["instance_id"], MODEL, "")
    progress.on_instance_end(instance["instance_id"], "CalledProcessError")


def _dead_container(instance: dict, run_dir: Path, progress: Any) -> None:
    # A container that died mid-task: every later command came back as a daemon error, and the
    # agent ran into its limit.
    iid = instance["instance_id"]
    daemon = "Error response from daemon: No such container: x\n"
    _write_task(run_dir, iid, _trajectory("LimitsExceeded", daemon, 1))
    progress.on_instance_end(iid, "LimitsExceeded")


Process = Callable[[dict, Path, dict, Any], None]


def _image_changed_at_row_3(repo: SimpleNamespace, mp: pytest.MonkeyPatch) -> Process | None:
    ref = f"docker.io/{_image(IDS[2])}"

    def hook(args: tuple[str, ...], n: int) -> None:
        # The second lookup of row 3's image is its task start's.
        if args[:2] == ("image", "inspect") and args[-1] == ref and n == 2:
            repo.docker.local[ref] = {**repo.docker.local[ref], "Id": "sha256:" + "e" * 64}

    repo.docker.hook = hook
    return None


def _low_disk_at_row_3(repo: SimpleNamespace, mp: pytest.MonkeyPatch) -> Process | None:
    # Ample at the start check and for rows 1 and 2, then short.
    free = iter([100.0, 100.0, 100.0, 1.0])
    mp.setattr(runner, "free_gb", lambda: next(free))
    return None


def _docker_fails_at_row_2(repo: SimpleNamespace, mp: pytest.MonkeyPatch) -> Process | None:
    # image ls gets the short name.
    ref = _image(IDS[1])

    def hook(args: tuple[str, ...], n: int) -> None:
        if args[:2] == ("image", "ls") and args[-1] == ref and n == 2:
            raise subprocess.CalledProcessError(1, ["docker", *args])

    repo.docker.hook = hook
    # Row 1 waits for the stop, so row 3 can only start after row 2 failed.
    return _submitting


# Per case: the setup, which returns the process to run (None: process_instance), the stop
# reason, and the entries it pins.
TASK_START = {
    "image changed": (
        _image_changed_at_row_3,
        "image",
        {IDS[2]: ("refused", None, None)},
    ),
    "low disk": (_low_disk_at_row_3, "low_disk", {IDS[2]: ("refused", None, None)}),
    "task raises": (
        lambda repo, mp: _first_row(_raises),
        "error",
        {IDS[0]: ("error", None, "RuntimeError")},
    ),
    "a worker exits": (
        lambda repo, mp: _first_row(_exits),
        "error",
        {IDS[0]: ("error", None, "SystemExit")},
    ),
    "environment never started": (
        lambda repo, mp: _first_row(_no_trajectory),
        "environment",
        {IDS[0]: ("environment", "CalledProcessError", None)},
    ),
    "container died": (
        lambda repo, mp: _first_row(_dead_container),
        "environment",
        {IDS[0]: ("environment", "LimitsExceeded", None)},
    ),
    "docker fails at a task start": (
        _docker_fails_at_row_2,
        "error",
        {IDS[1]: ("error", None, "RuntimeError")},
    ),
}


def test_T22_worker_exit_stops_the_next_task(repo: SimpleNamespace) -> None:
    # The worker takes its next task as soon as the exit leaves the first one, maybe before the
    # main loop reads that task's future: the stop is on record by then.
    run_dir = repo.root / "runs" / "r1"
    run_dir.mkdir()
    config = get_config_from_spec(runner.CONFIG)
    rows = pq.read_table(runner.DATASETS / "baseline" / "test.parquet").to_pylist()
    images = _batch_images(repo)
    with pytest.raises(SystemExit):
        runner._task(
            rows[0], run_dir, config, images[IDS[0]], _first_row(_exits), runner._Progress()
        )
    assert agent_model.STOP_REASONS == ["error"]
    started: list[str] = []

    def process(instance: dict, *args: Any) -> None:
        started.append(instance["instance_id"])

    entry = runner._task(rows[1], run_dir, config, images[IDS[1]], process, runner._Progress())
    assert (entry["status"], started) == ("refused", [])


@pytest.mark.parametrize("case", sorted(TASK_START))
def test_T22_task_start_checks(
    case: str, repo: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup, reason, pinned = TASK_START[case]
    manifest = _run(instances=IDS[:3], process=setup(repo, monkeypatch))
    assert (manifest["status"], manifest["stopped_reason"]) == ("stopped", reason)
    tasks = manifest["tasks"]
    assert list(tasks) == IDS[:3]
    for iid, (status, exit_status, error) in pinned.items():
        assert (tasks[iid]["status"], tasks[iid]["exit_status"], tasks[iid]["error"]) == (
            status,
            exit_status,
            error,
        )
    # Row 3 waits in the queue while rows 1 and 2 run: after a failure it never starts.
    assert tasks[IDS[2]]["status"] in ("refused", "cancelled")
    # Only a class name: no message and no host path reaches the committed manifest.
    text = (repo.root / "runs" / "r1" / "manifest.json").read_text(encoding="utf-8")
    assert "/home/someone" not in text and "could not start" not in text


# --- The untested cells of the completed state matrix (review pass 3, state-machines) ---


# The queued task's refused-or-cancelled row is pinned by the next test, where the order is fixed.
@pytest.mark.parametrize("signum", SIGNALS, ids=[s.name for s in SIGNALS])
def test_T22_signal_mid_run_settles_stopped_with_its_name(
    signum: signal.Signals, repo: SimpleNamespace
) -> None:
    def on_execute(iid: str, command: str) -> None:
        if iid == IDS[0] and command == "ls":
            os.kill(os.getpid(), signum)
            assert agent_model.STOP.wait(5)

    repo.on_execute = on_execute
    repo.completions[IDS[0]] = FakeCompletion(_reply("ls"))
    manifest = _run(instances=IDS[:3])
    assert manifest["tasks"][IDS[0]]["exit_status"] == "Stopped"
    assert (manifest["status"], manifest["stopped_reason"]) == ("stopped", signum.name)
    saved = json.loads((repo.root / "runs" / "r1" / "manifest.json").read_text(encoding="utf-8"))
    assert (saved["status"], saved["stopped_reason"]) == ("stopped", signum.name)


def test_T22_signal_before_a_queued_task_keeps_the_run_stopped(repo: SimpleNamespace) -> None:
    both = threading.Barrier(2, timeout=5)

    def on_execute(iid: str, command: str) -> None:
        if command == SUBMIT:
            both.wait()
            if iid == IDS[0]:
                os.kill(os.getpid(), signal.SIGTERM)
            assert agent_model.STOP.wait(5)

    repo.on_execute = on_execute
    manifest = _run(instances=IDS[:3])
    assert [manifest["tasks"][i]["exit_status"] for i in IDS[:2]] == ["Submitted"] * 2
    assert manifest["tasks"][IDS[2]]["status"] in ("refused", "cancelled")
    assert (manifest["status"], manifest["stopped_reason"]) == ("stopped", "SIGTERM")


@pytest.mark.parametrize(
    ("exit_status", "reason"), [("Stopped", "SIGTERM"), ("SpendCapExceeded", "spend_cap")]
)
def test_T22_rerun_takes_a_task_its_stop_ended(
    exit_status: str, reason: str, repo: SimpleNamespace
) -> None:
    _old_run(repo)
    traj = repo.root / "runs" / "old" / IDS[0] / f"{IDS[0]}.traj.json"
    _write_json(traj, _trajectory(exit_status))

    def stopped(manifest: dict) -> None:
        manifest.update(status="stopped", stopped_reason=reason)
        manifest["tasks"][IDS[0]]["exit_status"] = exit_status

    _edit_old(repo, stopped)
    assert runner.status("old")["tasks"][IDS[0]]["rerun"] is True
    rerun = _run(run_id="r2", instances=[IDS[0]], rerun_of="old")
    assert (rerun["status"], rerun["rerun_of"], rerun["instances"]) == ("final", "old", [IDS[0]])


def test_T22_rerun_takes_a_settled_provider_error(
    repo: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(llm, "_REJECTED_BACKOFF_S", 0.0)
    limited = litellm.RateLimitError(message="overloaded", model=MODEL, llm_provider="anthropic")
    repo.completions[IDS[0]] = FakeCompletion(limited, limited, limited)
    old = _run(run_id="old", instances=[IDS[0]])
    assert (old["status"], old["tasks"][IDS[0]]["exit_status"]) == ("stopped", "RateLimitError")
    _clear_stop()
    rerun = _run(run_id="r2", instances=[IDS[0]], rerun_of="old")
    assert (rerun["status"], rerun["rerun_of"], rerun["instances"]) == ("final", "old", [IDS[0]])


def test_T22_rerun_refuses_a_crashed_task_that_ran_out_of_steps(
    repo: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    attempt = _rerun_crashed_ended("LimitsExceeded")(repo, monkeypatch, tmp_path)
    with pytest.raises(ValueError, match=rf"does not mark \['{IDS[0]}'\]"):
        attempt()
    assert not (repo.root / "runs" / "r1").exists()


def test_T22_make_status_of_a_crashed_run_with_preds_timeexceeded(
    repo: SimpleNamespace,
) -> None:
    _never_settled(repo)
    traj = repo.root / "runs" / "old" / IDS[0] / f"{IDS[0]}.traj.json"
    _write_json(traj, _trajectory("TimeExceeded"))
    assert runner.status("old")["tasks"][IDS[0]]["rerun"] is False


def test_T22_make_status_of_a_crashed_run_with_preds_repeatedformaterror(
    repo: SimpleNamespace,
) -> None:
    _never_settled(repo)
    traj = repo.root / "runs" / "old" / IDS[0] / f"{IDS[0]}.traj.json"
    _write_json(traj, _trajectory("RepeatedFormatError"))
    assert runner.status("old")["tasks"][IDS[0]]["rerun"] is False


def test_T22_make_status_of_a_crashed_run_with_preds_badrequesterror(
    repo: SimpleNamespace,
) -> None:
    _never_settled(repo)
    traj = repo.root / "runs" / "old" / IDS[0] / f"{IDS[0]}.traj.json"
    _write_json(traj, _trajectory("BadRequestError"))
    assert runner.status("old")["tasks"][IDS[0]]["rerun"] is True


# A run killed between the trajectory and the preds entry. Without ended, a task with no preds
# entry reads as in flight, so make status marks none of these; status(ended=True), as
# --rerun-of and the runbook's crash command call it, judges them by the finished-task rule.
WITHOUT_PREDS = {
    "submitted": None,
    "limitsexceeded": _trajectory("LimitsExceeded"),
    "timeexceeded": _trajectory("TimeExceeded"),
    "repeatedformaterror": _trajectory("RepeatedFormatError"),
    "stopped": _trajectory("Stopped"),
    "daemon_error": _trajectory("LimitsExceeded", "Error response from daemon: x", 1),
}


@pytest.mark.parametrize("case", sorted(WITHOUT_PREDS))
def test_T22_make_status_of_a_crashed_run_without_preds(case: str, repo: SimpleNamespace) -> None:
    _without_preds_entry(WITHOUT_PREDS[case])(repo)
    assert runner.status("old")["tasks"][IDS[0]]["rerun"] is False


@pytest.mark.parametrize("name", ["{iid}/{iid}.traj.json", "preds.json"])
def test_T22_make_status_raises_on_a_torn_file(name: str, repo: SimpleNamespace) -> None:
    _never_settled(repo)
    path = repo.root / "runs" / "old" / name.format(iid=IDS[0])
    path.write_text('{"info": {"exit_st', encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        runner.status("old")


def _hold_the_lock(repo: SimpleNamespace) -> None:
    fd = os.open(repo.root / "runs" / "runner.lock", os.O_RDWR | os.O_CREAT)
    repo.fds.append(fd)
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _live_daemon_error(repo: SimpleNamespace) -> None:
    _never_settled(repo)
    daemon = _trajectory("LimitsExceeded", "Error response from daemon: x", 1)
    _write_json(repo.root / "runs" / "old" / IDS[0] / f"{IDS[0]}.traj.json", daemon)


# A run another process still holds stops a rerun of it at runner.lock, whatever its files say.
LIVE_RUNS: dict[str, tuple[Callable[[SimpleNamespace], None], str]] = {
    "no_trajectory": (_without_trajectory, IDS[0]),
    "daemon_error": (_live_daemon_error, IDS[0]),
    "in_flight": (_never_settled, IDS[2]),
    "agent_outcome": (_never_settled, IDS[0]),
}


@pytest.mark.parametrize("case", sorted(LIVE_RUNS))
def test_T22_rerun_of_a_live_run_is_refused_at_the_lock(case: str, repo: SimpleNamespace) -> None:
    setup, iid = LIVE_RUNS[case]
    setup(repo)
    _hold_the_lock(repo)
    before = _listing(repo.root)
    with pytest.raises(RuntimeError, match="runner.lock"):
        _run(run_id="r2", instances=[iid], rerun_of="old")
    assert _listing(repo.root) == before


def test_T22_make_status_of_no_such_run_raises(repo: SimpleNamespace) -> None:
    with pytest.raises(FileNotFoundError):
        runner.status("nope")
    with pytest.raises(ValueError, match="must match"):
        runner.status("../nope")


@pytest.mark.parametrize("state", ["final", "stopped", "running"])
def test_T22_make_status_keeps_a_mark_another_rerun_took(state: str, repo: SimpleNamespace) -> None:
    _old_run(repo)
    assert _run(run_id="r2", instances=[IDS[1]], rerun_of="old")["status"] == "final"
    path = repo.root / "runs" / "r2" / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if state == "stopped":
        manifest.update(status="stopped", stopped_reason="SIGTERM")
    elif state == "running":
        manifest.update(status="running", stopped_reason=None, ended_at_utc=None, tasks={})
    _write_json(path, manifest)
    assert runner.status("old")["tasks"][IDS[1]]["rerun"] is True


@pytest.mark.parametrize("state", ["stopped", "running"])
def test_T22_rerun_refuses_a_task_an_unfinished_rerun_has(
    state: str, repo: SimpleNamespace
) -> None:
    _old_run(repo)
    assert _run(run_id="r2", instances=[IDS[1]], rerun_of="old")["status"] == "final"
    path = repo.root / "runs" / "r2" / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if state == "stopped":
        manifest.update(status="stopped", stopped_reason="SIGTERM")
    else:
        manifest.update(status="running", stopped_reason=None, ended_at_utc=None, tasks={})
    _write_json(path, manifest)
    named = rf"run r2 already reruns \['{IDS[1]}'\] of old: rerun r2 instead"
    with pytest.raises(ValueError, match=named):
        _run(run_id="r3", instances=[IDS[1]], rerun_of="old")
    assert not (repo.root / "runs" / "r3").exists()


# A refused rerun writes nothing: the old run's marks read the same after it.
@pytest.mark.parametrize(
    "case",
    [
        "rerun of another variant",
        "rerun of another config",
        "rerun of another dataset",
        "rerun with other versions",
        "rerun on another image",
        "rerun with other code",
        "rerun of another task entry",
    ],
)
def test_T22_refused_rerun_leaves_the_old_marks(
    case: str, repo: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    attempt = REFUSALS[case][0](repo, monkeypatch, tmp_path)
    before = runner.status("old")["tasks"]
    with pytest.raises(ValueError):
        attempt()
    assert runner.status("old")["tasks"] == before


# Pinned absent on purpose: the run never opens the harness rows. The gold check's images.json
# carries their hash and the grade compares it, so a change there stops the grade, not the run.


def test_T22_run_reads_no_harness_rows(repo: SimpleNamespace) -> None:
    assert not (repo.root / "data" / "datasets" / "harness").exists()
    assert _run(instances=[IDS[0]])["status"] == "final"


# Pinned absent on purpose, the pre-run check below: it reads only the manifests and the committed
# results rows. Grades, calls and metrics belong to make grade and make eval, which check them
# when they have the whole run in front of them.


def test_T22_pre_run_check_skips_a_stopped_run_beside_results(repo: SimpleNamespace) -> None:
    _listed_in_results(repo, lambda manifest: None)
    old = json.loads((repo.root / "runs" / "old" / "manifest.json").read_text(encoding="utf-8"))
    (repo.root / "runs" / "x").mkdir()
    beside = {**old, "run_id": "x", "status": "stopped", "workers": 1}
    _write_json(repo.root / "runs" / "x" / "manifest.json", beside)
    assert _run(variant="tfidf", run_id="r2", instances=[IDS[0]])["status"] == "final"


def test_T22_pre_run_check_skips_a_running_run_beside_results(repo: SimpleNamespace) -> None:
    _listed_in_results(repo, lambda manifest: None)
    old = json.loads((repo.root / "runs" / "old" / "manifest.json").read_text(encoding="utf-8"))
    (repo.root / "runs" / "x").mkdir()
    beside = {**old, "run_id": "x", "status": "running", "workers": 1}
    _write_json(repo.root / "runs" / "x" / "manifest.json", beside)
    assert _run(variant="tfidf", run_id="r2", instances=[IDS[0]])["status"] == "final"


def test_T22_pre_run_check_reads_no_report_name(repo: SimpleNamespace) -> None:
    _listed_in_results(repo, lambda manifest: manifest["grade"].update(report="grades/x.json"))
    grades = repo.root / "runs" / "old" / "grades"
    grades.mkdir()
    (grades / "anthropic__claude-haiku-5-5.old-20261129T094000Z.json").write_text("{}")
    assert _run(variant="tfidf", run_id="r2", instances=[IDS[0]])["status"] == "final"


def test_T22_pre_run_check_reads_no_second_report(repo: SimpleNamespace) -> None:
    _listed_in_results(repo, lambda manifest: None)
    grades = repo.root / "runs" / "old" / "grades"
    grades.mkdir()
    for name in ("anthropic__claude-haiku-5-5.old-20261129T094000Z.json", "x.json"):
        (grades / name).write_text("{}", encoding="utf-8")
    assert _run(variant="tfidf", run_id="r2", instances=[IDS[0]])["status"] == "final"


def test_T22_pre_run_check_holds_a_rerun_to_the_experiment(repo: SimpleNamespace) -> None:
    bad = litellm.BadRequestError(message="bad", model=MODEL, llm_provider="anthropic")
    repo.completions[IDS[1]] = FakeCompletion(bad)
    assert _run(run_id="base", instances=IDS[:2])["status"] == "final"
    _listed_in_results(repo, _set("workers", 1))
    with pytest.raises(ValueError, match="r2 is not the experiment of old .*workers"):
        _run(run_id="r2", instances=[IDS[1]], rerun_of="base")
    assert not (repo.root / "runs" / "r2").exists()


def test_T22_pre_run_check_reads_no_calls(repo: SimpleNamespace) -> None:
    def other_model(manifest: dict) -> None:
        calls = repo.root / "runs" / "old" / "calls.jsonl"
        rows = [json.loads(line) for line in calls.read_text(encoding="utf-8").splitlines()]
        rows[0]["model"] = "anthropic/claude-sonnet-5-5"
        calls.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    _listed_in_results(repo, other_model)
    assert _run(variant="tfidf", run_id="r2", instances=[IDS[0]])["status"] == "final"


def test_T22_pre_run_check_computes_no_task_metric(
    repo: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*args: Any, **kwargs: Any) -> NoReturn:
        raise AssertionError("a task metric ran before the run")

    monkeypatch.setattr(metrics, "task_metrics", boom)
    _listed_in_results(repo, lambda manifest: None)
    assert _run(variant="tfidf", run_id="r2", instances=[IDS[0]])["status"] == "final"


def test_T22_pre_run_check_needs_the_run_id_column(repo: SimpleNamespace) -> None:
    (repo.root / "results" / "runs.csv").write_text("id,task_id\nold,t1\n", encoding="utf-8")
    _commit(repo.root, "bad header")
    with pytest.raises(KeyError, match="run_id"):
        _run()
    assert not (repo.root / "runs" / "r1").exists()


def test_T22_pre_run_check_writes_no_results(repo: SimpleNamespace) -> None:
    _listed_in_results(repo, lambda manifest: None)
    before = (repo.root / "results" / "runs.csv").read_bytes()
    assert _run(variant="tfidf", run_id="r2", instances=[IDS[0]])["status"] == "final"
    assert (repo.root / "results" / "runs.csv").read_bytes() == before
    assert not (repo.root / "results" / "reuse.csv").exists()


def test_T22_planned_subset_runs_from_its_tasks_file(
    repo: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    # E05's planted list covers its own tasks only, so its dataset holds just their rows; a run of
    # a planned subset names the subset's tasks file, as make eval does.
    root = repo.root
    tasks = json.loads((root / "data" / "tasks.json").read_text(encoding="utf-8"))["tasks"]
    monkeypatch.setattr(make_dataset, "PLANTED_TASKS", 3)
    block = [
        {"instance_id": t["instance_id"], "functions": [FUNC], "golden_hits": []}
        | {"planted": [FUNC["name"]]}
        for t in tasks[:3]
    ]
    _write_json(root / "data" / "blocks" / "planted.json", {"tasks": block})
    subset = root / "data" / "tasks-sub.json"
    _write_json(subset, {"tasks": tasks[:2]})
    _commit(root, "planted list")
    rows = pq.read_table(root / "data" / "datasets" / "baseline" / "test.parquet").to_pylist()
    write_datasets(rows, root / "data" / "blocks", root / "data" / "datasets")

    manifest = _run(variant="planted", run_id="p1", tasks=subset)
    assert manifest["status"] == "final"
    assert manifest["instances"] == list(manifest["task_sha256"]) == IDS[:2]
    # The full task file asks for rows the planted dataset does not hold.
    with pytest.raises(ValueError, match="does not hold the tasks of .*tasks.json in order"):
        _run(variant="planted", run_id="p2")
    # So does a subset file out of order.
    _write_json(subset, {"tasks": tasks[1::-1]})
    _commit(root, "reordered")
    with pytest.raises(ValueError, match="tasks-sub.json in order"):
        _run(variant="planted", run_id="p3", tasks=subset)
