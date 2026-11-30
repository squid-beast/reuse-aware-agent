import argparse
import concurrent.futures
import copy
import fcntl
import hashlib
import json
import logging
import math
import os
import platform
import re
import shutil
import signal
import subprocess
import tempfile
import time
import tomllib
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import fields
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from integrations import llm
from integrations.env import MSWEA_DIR, ROOT, require_env

# Before the first mini-swe-agent import, as in integrations/agent_model.py: it creates its global
# config folder (else the user's own), loads the .env in it and prints a banner unless silent
# (minisweagent/__init__.py lines 26-36); run() refuses any other folder. An empty or blank value
# is replaced too, as mini-swe-agent reads an empty one as unset. These two statements end an
# import block, so isort cannot move a mini-swe-agent import above them.
os.environ["MSWEA_GLOBAL_CONFIG_DIR"] = os.environ.get(
    "MSWEA_GLOBAL_CONFIG_DIR", ""
).strip() or str(MSWEA_DIR)
os.environ["MSWEA_SILENT_STARTUP"] = os.environ.get("MSWEA_SILENT_STARTUP", "").strip() or "1"

import pyarrow.parquet as pq
from dotenv import dotenv_values
from minisweagent.agents.default import AgentConfig
from minisweagent.config import get_config_from_spec
from minisweagent.environments.docker import DockerEnvironmentConfig
from minisweagent.models.utils.actions_toolcall import BASH_TOOL
from minisweagent.run.benchmarks.swebench import get_swebench_docker_image_name, process_instance
from minisweagent.utils.log import add_file_handler

from data.make_dataset import with_reuse_block
from eval.golden_reuse import Func, git
from eval.metrics import AGENT_OUTCOMES, check_experiment, task_sha256
from eval.select_tasks import HARNESS_REVISION
from integrations import agent_model

MODEL = "anthropic/claude-haiku-5-5"
POC = "A"
VARIANTS = ("baseline", "tfidf", "embeddings", "planted", "oracle")
# A constant, so every variant runs with as many workers.
WORKERS = 2
# Below this many GB free on Docker's root, containerd's or runs/, no task starts.
MIN_FREE_GB = 15
# No dot or slash: a run id names a folder under runs/, and the grade ids made from it.
RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
# On the host these come from .env only.
DOTENV_ONLY = ("ANTHROPIC_API_KEY", "SPEND_CAP_USD")
# The model path's code, which config_sha256 does not cover (complete()'s retries and cap, the
# model class's stop rules), by repo path: the files of the modules this process runs.
CODE = {"integrations/llm.py": llm, "integrations/agent_model.py": agent_model}
CONFIG = ROOT / "config" / "mini.yaml"
TASKS = ROOT / "data" / "tasks.json"
DATASETS = ROOT / "data" / "datasets"
BLOCKS = ROOT / "data" / "blocks"
IMAGES = ROOT / "data" / "images.json"
UV_LOCK = ROOT / "uv.lock"
LOCK_FILE = llm.RUNS_ROOT / "runner.lock"
# containerd's default root, which holds the image content under Docker's containerd image store.
CONTAINERD_ROOT = Path("/var/lib/containerd")
# Only the local, gold-checked images run: no mount, variable or network flag, and no pull.
RUN_ARGS = ["--rm", "--pull=never"]
# The signals run_batch handles: each only requests a stop, under its own name.
_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
_SIGNAL_NAMES = frozenset(s.name for s in _SIGNALS)
SECRET_NAME = re.compile("KEY|TOKEN|SECRET|PASSWORD", re.IGNORECASE)
# A docker CLI call the daemon failed: SWE-bench 5.0.2's container_unavailable signature
# (swebench/harness/infra_failure.py lines 44-48).
DAEMON_ERRORS = ("Error response from daemon", "Cannot connect to the Docker daemon")
_SLEEP_UNITS = {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400}

log = logging.getLogger(__name__)
_handler = logging.StreamHandler()
_handler.setFormatter(llm.JsonFormatter())
log.addHandler(_handler)
log.setLevel(logging.INFO)


def main(argv: list[str] | None = None) -> int:
    """Run a variant, or print a run's status; 0 when the run ends final, 3 when it stops.

    `run` prints the JSON {run_id, status, stopped_reason} as its last stdout line; a refused
    start raises before any run folder exists (exit code 1, as for any crash).
    """
    parser = argparse.ArgumentParser(prog="python -m integrations.runner")
    commands = parser.add_subparsers(dest="command", required=True)
    start = commands.add_parser("run", help="run one variant (the x86_64 Linux host only)")
    start.add_argument("--variant", required=True, choices=VARIANTS)
    start.add_argument("--run-id", required=True)
    start.add_argument("--instances", help="task ids, comma-separated; default every task")
    start.add_argument(
        "--tasks", type=Path, help="a planned subset's tasks file; default data/tasks.json"
    )
    start.add_argument("--smoke", action="store_true", help="only the first task")
    start.add_argument("--rerun-of", help="the run whose tasks this one reruns")
    show = commands.add_parser("status", help="print a run's progress as JSON")
    show.add_argument("--run-id", required=True)
    args = parser.parse_args(argv)
    if args.command == "status":
        print(json.dumps(status(args.run_id)))
        return 0
    if args.smoke and args.instances is not None:
        raise ValueError("--smoke runs the first task of data/tasks.json; leave out --instances")
    instances = None if args.instances is None else args.instances.split(",")
    if args.smoke:
        instances = [json.loads(TASKS.read_text(encoding="utf-8"))["tasks"][0]["instance_id"]]
    manifest = run(args.variant, args.run_id, instances, args.rerun_of, tasks=args.tasks)
    print(json.dumps({k: manifest[k] for k in ("run_id", "status", "stopped_reason")}))
    return 0 if manifest["status"] == "final" else 3


def run(
    variant: str,
    run_id: str,
    instances: list[str] | None = None,
    rerun_of: str | None = None,
    *,
    tasks: Path | None = None,
    process: Callable[..., None] | None = None,
) -> dict:
    """Run `variant` on the tasks of data/tasks.json, or `instances` of them, in runs/<run_id>.

    `tasks` names another tasks file, a planned subset (E05's first 10 tasks, R01's first 5):
    the variant's dataset must hold its tasks in its order, among others or alone, and make eval
    takes the same file.

    Before the folder exists, in order: the host, the lock, the environment (the key and the cap
    from .env only, nothing else in .env, no base URL in the shell, no mini-swe-agent setting, the
    cache off), the run id, a clean tree, the config and the package versions, the dataset and
    the selection (the committed treatment, against data/images.json), the gold-checked images, a
    rerun's match with the run it reruns, the free space, the room under the spend cap, and the
    experiment of every run in results/runs.csv (eval.metrics.check_experiment), including the
    grade the run will get: the lock's swebench, the harness revision and the rows sha256 of
    data/images.json. Each raises. The manifest records each task's entry (task_sha256) and the
    model path's code (code_sha256) beside the sha256 of the config and the dataset. Then
    run_batch and the final manifest, which this returns: `final` when every task ran, every stop
    reason is a signal's name and no task exited Stopped (a signal after the last model calls
    interrupted nothing), else `stopped`; stopped_reason is the first stop reason of a stopped
    run and None for a final one. `process` stands in for mini-swe-agent's process_instance in
    tests.
    """
    require_host()
    lock = hold_lock()
    try:
        _check_env()
        run_dir = _run_folder(run_id)
        git_commit = _clean_head()
        config = get_config_from_spec(CONFIG)
        check_config(config)
        versions = _versions()
        tasks = tasks or TASKS
        tasks_file = json.loads(tasks.read_text(encoding="utf-8"))["tasks"]
        ids = [task["instance_id"] for task in tasks_file]
        rows, dataset_sha256 = _selected_rows(variant, instances, ids, tasks)
        entries = {task["instance_id"]: task for task in tasks_file}
        recorded = _recorded_images()
        _check_treatment(variant, rows, recorded)
        manifest: dict[str, Any] = {
            "run_id": run_id,
            "git_commit": git_commit,
            "poc": POC,
            "variant": variant,
            "model": config["model"]["model_name"],
            "status": "running",
            "stopped_reason": None,
            "ended_at_utc": None,
            "rerun_of": rerun_of,
            "rerun_of_git_commit": None,
            "instances": [row["instance_id"] for row in rows],
            "tasks": {},
            "task_sha256": {
                row["instance_id"]: task_sha256(entries[row["instance_id"]]) for row in rows
            },
            "code_sha256": {name: _sha256(Path(module.__file__)) for name, module in CODE.items()},
            "config_sha256": _sha256(CONFIG),
            "dataset_sha256": dataset_sha256,
            "versions": versions,
            "images": _images(rows, recorded),
            "workers": WORKERS,
            "grade": None,
        }
        if rerun_of is not None:
            manifest["rerun_of_git_commit"] = _check_rerun(rerun_of, manifest)
        if (free := free_gb()) < MIN_FREE_GB:
            raise RuntimeError(f"low disk: {free:.1f} GB free, below {MIN_FREE_GB} GB")
        max_tokens = config["model"].get("max_tokens", agent_model.AdapterModelConfig.max_tokens)
        spent, cap = _check_spend(rows[0], max_tokens)
        agent = AgentConfig(**config["agent"])
        manifest["limits"] = {
            "step_limit": agent.step_limit,
            "cost_limit": agent.cost_limit,
            "wall_time_limit_seconds": agent.wall_time_limit_seconds,
            "max_tokens": max_tokens,
            "spend_cap_usd": cap,
        }
        # Before the folder and any spend: make eval would refuse such a run only after it was
        # paid for.
        check_experiment(
            manifest, llm.RUNS_ROOT, ROOT / "results" / "runs.csv", _grade_to_come(recorded)
        )
        manifest["spent_usd_at_start"] = spent
        manifest["started_at_utc"] = _now()
        # From the folder's first write to its last, a signal only requests a stop: one after the
        # batch would otherwise end the process and leave the manifest running.
        with _stop_on_signals():
            run_dir.mkdir()
            write_json(run_dir / "manifest.json", manifest)
            log.info("run start", extra={"run_id": run_id, "variant": variant, "tasks": len(rows)})
            with _file_log(run_dir):
                tasks = run_batch(
                    rows, run_dir, config, manifest["images"], process=process or process_instance
                )
            # Read once: a signal after this read only adds a reason the manifest leaves out, so
            # its status and stopped_reason always agree.
            reasons = tuple(agent_model.STOP_REASONS)
            final_status = _final_status(tasks, reasons)
            manifest |= {
                "tasks": tasks,
                "status": final_status,
                # A final run records no stop: any came after its tasks' last model calls.
                "stopped_reason": next(iter(reasons), None) if final_status == "stopped" else None,
                "ended_at_utc": _now(),
            }
            write_json(run_dir / "manifest.json", manifest)
        end = {k: manifest[k] for k in ("run_id", "status", "stopped_reason")}
        log.info("run end", extra=end)
        return manifest
    finally:
        os.close(lock)


def run_batch(
    rows: list[dict],
    run_dir: Path,
    config: dict,
    images: dict[str, dict],
    *,
    process: Callable[..., None],
) -> dict[str, dict]:
    """Run `rows` through `process` on WORKERS threads; return each task's entry, in row order.

    Call it from the main thread. Until every worker is done, SIGINT, SIGTERM and SIGHUP only
    append their name to the stop reasons; within 1 s the main loop then wakes the backoff
    sleeps and cancels the queued tasks. Each task is refused once a stop is requested, or when
    its image changed or the disk is short (both request a stop), and runs with its own copy of
    `config`; an exception (a SystemExit past the task too), or an environment that never
    started or failed, requests a stop.
    An entry is {status, exit_status, wall_s, error}, status ran, environment, refused, cancelled
    or error, and error only an exception's class name.
    """
    progress = _Progress()
    # The old handlers come back only after the pool's shutdown: a signal never meets a worker
    # mid-call without the handler.
    with _stop_on_signals(), concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {
            pool.submit(
                _task, row, run_dir, config, images[row["instance_id"]], process, progress
            ): row["instance_id"]
            for row in rows
        }
        pending = set(futures)
        while pending:
            done, pending = concurrent.futures.wait(
                pending, timeout=1, return_when=concurrent.futures.FIRST_COMPLETED
            )
            # A wrapper that itself failed; the loop goes on, as an exception leaving it would
            # make the pool's shutdown run every queued task.
            if any(not f.cancelled() and f.exception() is not None for f in done):
                agent_model.request_stop("error")
            if agent_model.stop_reason() is not None:
                agent_model.STOP.set()
                for future in pending:
                    future.cancel()
    entries = {}
    for future, iid in futures.items():
        if future.cancelled():
            entries[iid] = _entry("cancelled")
        elif (err := future.exception()) is not None:
            entries[iid] = _entry("error", error=type(err).__name__)
        else:
            entries[iid] = future.result()
    return entries


def status(run_id: str, *, ended: bool = False) -> dict:
    """Return the progress of runs/<run_id>, read-only and lock-free, also while it runs.

    Per task: a preds entry, a trajectory, the exit status (the trajectory's, else the
    manifest's) and whether it needs a rerun (a task status other than ran, or an exit status
    that is no agent outcome; while the manifest has no status for it, also a finished task
    without a trajectory or with a Docker daemon error). `ended` says the run's process is gone
    though its manifest still reads running: then that rule judges a task with no preds entry
    too, so one without a trajectory (never started, or in flight) needs a rerun. Then the count
    per exit status; the folder's spend, from complete rows only, as the runner may be
    appending; the finished tasks, the mean per finished task, that mean over every instance,
    and the seconds since the start (to the end, once there is one).
    """
    if not RUN_ID.fullmatch(run_id):
        raise ValueError(f"run id {run_id!r} must match {RUN_ID.pattern}")
    run_dir = llm.RUNS_ROOT / run_id
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    # ponytail: mini-swe-agent rewrites preds.json and saves a trajectory in place, so a read in
    # that instant raises; run status again.
    preds_file = run_dir / "preds.json"
    preds = json.loads(preds_file.read_text(encoding="utf-8")) if preds_file.exists() else {}
    tasks = {}
    for iid in manifest["instances"]:
        entry = manifest["tasks"].get(iid)
        traj_file = run_dir / iid / f"{iid}.traj.json"
        traj = json.loads(traj_file.read_text(encoding="utf-8")) if traj_file.exists() else None
        exit_status = traj["info"]["exit_status"] if traj else (entry or {}).get("exit_status")
        finished = entry is not None or iid in preds
        # The manifest's task status is the runner's verdict on the files at the task's end; it
        # still holds where the ignored trajectory is missing, as on a clone. Until the run ends,
        # the files decide.
        broken = entry is None and (traj is None or _daemon_error(traj["messages"]))
        # After a crash, a task without a preds entry still has a trajectory when the kill came
        # between process_instance's last two writes: one that shows an agent outcome is no rerun.
        rerun = (entry is not None and entry["status"] != "ran") or (
            (finished or ended) and (broken or exit_status not in AGENT_OUTCOMES)
        )
        tasks[iid] = {
            "preds": iid in preds,
            "trajectory": traj is not None,
            "exit_status": exit_status,
            "rerun": rerun,
        }
    spent = 0.0
    for name, field in llm._SPEND_FILES:
        if (path := run_dir / name).exists():
            # The last piece is "" after a complete row, or a row still being appended.
            lines = path.read_text(encoding="utf-8").split("\n")[:-1]
            spent += math.fsum(float(json.loads(line)[field]) for line in lines)
    finished = sum(t["preds"] for t in tasks.values())
    mean = spent / finished if finished else None
    start = datetime.fromisoformat(manifest["started_at_utc"])
    end = datetime.fromisoformat(manifest["ended_at_utc"]) if manifest["ended_at_utc"] else None
    return {
        "run_id": run_id,
        "status": manifest["status"],
        "stopped_reason": manifest["stopped_reason"],
        "elapsed_s": round(((end or datetime.now(UTC)) - start).total_seconds(), 1),
        "tasks": tasks,
        "exit_statuses": dict(
            Counter(t["exit_status"] for t in tasks.values() if t["exit_status"])
        ),
        "spent_usd": spent,
        "finished": finished,
        "instances": len(tasks),
        "mean_usd_per_task": mean,
        "projected_usd": None if mean is None else mean * len(tasks),
    }


def check_config(config: dict) -> None:
    """Raise ValueError unless `config` has only keys mini-swe-agent reads, with safe values.

    mini-swe-agent drops an unknown key without a word, so each block's keys must be fields of
    what reads it. Also: step and cost limits set, the wall-time limit below the container's
    lifetime, the docker environment in /testbed with no forwarded variable, exactly RUN_ARGS
    and no env name of a secret, the repo model class with MODEL and a stated cache mode.
    """
    blocks = ("agent", "environment", "model")
    if not isinstance(config, dict) or sorted(config) != sorted(blocks):
        got = sorted(config) if isinstance(config, dict) else type(config).__name__
        raise ValueError(f"the config must have exactly the blocks {list(blocks)}, got {got}")
    for name in blocks:
        if not isinstance(config[name], dict):
            raise ValueError(f"config block {name} is not a mapping")
    agent, env, model = (config[name] for name in blocks)
    # output_path would be one file for every task; image and executable mini-swe-agent sets per
    # task or from MSWEA_DOCKER_EXECUTABLE; task_id and run_dir the runner sets.
    model_fields = {f.name for f in fields(agent_model.AdapterModelConfig)}
    _only("agent", agent, set(AgentConfig.model_fields) - {"output_path"})
    env_fields = set(DockerEnvironmentConfig.model_fields) - {"image", "executable"}
    _only("environment", env, env_fields | {"environment_class"})
    _only("model", model, model_fields - {"task_id", "run_dir"} | {"model_class"})

    limits = AgentConfig(**agent)
    if not limits.step_limit > 0:
        raise ValueError(
            f"agent.step_limit must be above 0 (0 is no limit), got {limits.step_limit}"
        )
    # mini-swe-agent stops a task when 0 < cost_limit <= its cost, so .inf is no limit either.
    if not 0 < limits.cost_limit < math.inf:
        raise ValueError(
            f"agent.cost_limit must be above 0 and finite (0 and .inf are no limit), got "
            f"{limits.cost_limit}"
        )
    env_config = DockerEnvironmentConfig(
        image="-", **{k: v for k, v in env.items() if k != "environment_class"}
    )
    lifetime = _seconds(env_config.container_timeout)
    if not 0 < limits.wall_time_limit_seconds < lifetime:
        raise ValueError(
            "agent.wall_time_limit_seconds must be above 0 and below the container's lifetime "
            f"({lifetime:g} s), so a task ends before its container; got "
            f"{limits.wall_time_limit_seconds}"
        )

    if env.get("environment_class") != "docker":
        raise ValueError(
            f"environment.environment_class must be docker, got {env.get('environment_class')!r}"
        )
    if env.get("cwd") != "/testbed":
        raise ValueError(f"environment.cwd must be /testbed, got {env.get('cwd')!r}")
    if env.get("forward_env", []) != []:
        raise ValueError(
            "environment.forward_env must be empty: no host variable enters a container"
        )
    if env.get("run_args") != RUN_ARGS:
        raise ValueError(
            f"environment.run_args must be exactly {RUN_ARGS} (no mount, variable or network "
            f"flag, no pull), got {env.get('run_args')!r}"
        )
    if secrets := sorted(k for k in env.get("env", {}) if SECRET_NAME.search(k)):
        raise ValueError(f"environment.env names look like secrets: {secrets}")

    model_class = f"{agent_model.AdapterModel.__module__}.{agent_model.AdapterModel.__qualname__}"
    if model.get("model_class") != model_class:
        raise ValueError(
            f"model.model_class must be {model_class}: else mini-swe-agent calls LiteLLM itself, "
            f"outside the spend cap and calls.jsonl; got {model.get('model_class')!r}"
        )
    if model.get("model_name") != MODEL:
        raise ValueError(f"model.model_name must be {MODEL}, got {model.get('model_name')!r}")
    if "set_cache_control" not in model:
        raise ValueError("model.set_cache_control must be stated, the same for every variant")


def require_host() -> None:
    """Raise RuntimeError unless this is the x86_64 Linux host, where Docker work runs."""
    here = (platform.system(), platform.machine())
    if here != ("Linux", "x86_64"):
        raise RuntimeError(f"agent runs need the x86_64 Linux host, not {' '.join(here)}")


def hold_lock() -> int:
    """Return an open fd that holds LOCK_FILE's exclusive lock; RuntimeError when it is taken.

    One runner or grader per checkout. The kernel drops the lock with the fd, also after a
    SIGKILL, so no stale lock is left.
    """
    fd = os.open(LOCK_FILE, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as err:
        os.close(fd)
        raise RuntimeError(f"another runner or grader holds {LOCK_FILE}") from err
    return fd


def local_image(ref: str) -> dict | None:
    """Return the local image `ref` as {id, repo_digests, size_bytes}, or None when it is absent.

    RuntimeError when docker fails, so a failure is never taken for an absent image.
    """
    # docker image ls matches its argument against the short name only, so the docker.io/ name
    # mini-swe-agent starts lists nothing (checked on Docker 27.5); inspect takes either spelling.
    short = ref.removeprefix("docker.io/").removeprefix("library/")
    try:
        if not _docker("image", "ls", "--quiet", "--no-trunc", short).strip():
            return None
        found = json.loads(_docker("image", "inspect", ref))[0]
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as err:
        raise RuntimeError(f"docker could not read the image {ref}") from err
    return {
        "id": found["Id"],
        "repo_digests": sorted(found["RepoDigests"]),
        "size_bytes": found["Size"],
    }


def free_gb() -> float:
    """Return the least free space, in GB, of Docker's root, containerd's when it holds the
    images, and runs/, where a full disk fails an answered call's row and its fallback."""
    info = json.loads(_docker("info", "--format", "{{json .}}"))
    roots = [Path(info["DockerRootDir"]), llm.RUNS_ROOT]
    # ponytail: containerd's default root; read its configured root if a host moves it.
    if "io.containerd.snapshotter" in json.dumps(info.get("DriverStatus")):
        roots.append(CONTAINERD_ROOT)
    return min(shutil.disk_usage(root).free for root in roots) / 1e9


def write_json(path: Path, data: dict) -> None:
    """Write `data` to `path` through a temporary file and a rename: no reader sees half of it."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f"{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(data, indent=1, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


class _Progress:
    # What process_instance and ProgressTrackingAgent call on their progress manager
    # (minisweagent/run/benchmarks/swebench.py lines 137-138 and 177, utils/common.py line 16),
    # without upstream's Rich display or exit-status yaml.
    def __init__(self) -> None:
        self.exit_statuses: dict[str, str | None] = {}

    def on_instance_start(self, instance_id: str) -> None:
        log.info("task start", extra={"task_id": instance_id})

    def update_instance_status(self, instance_id: str, message: str) -> None:
        pass

    def on_instance_end(self, instance_id: str, exit_status: str | None) -> None:
        self.exit_statuses[instance_id] = exit_status
        log.info("task end", extra={"task_id": instance_id, "exit_status": exit_status})


@contextmanager
def _stop_on_signals() -> Iterator[None]:
    # Inside, SIGINT, SIGTERM and SIGHUP only request a stop; the old handlers come back after.
    old = {s: signal.signal(s, _on_signal) for s in _SIGNALS}
    try:
        yield
    finally:
        for s, handler in old.items():
            signal.signal(s, signal.SIG_DFL if handler is None else handler)


def _on_signal(signum: int, frame: Any) -> None:
    # Only an append, which takes no lock: STOP.set() takes the Event's lock, and a second signal
    # runs its handler nested inside this one, so a handler that set STOP could wait on itself
    # forever. Every stop check reads the list; the main loop sets STOP within 1 s.
    agent_model.STOP_REASONS.append(signal.Signals(signum).name)


def _task(
    row: dict,
    run_dir: Path,
    config: dict,
    image: dict,
    process: Callable[..., None],
    progress: _Progress,
) -> dict:
    iid = row["instance_id"]
    # Before process_instance writes anything or starts a container.
    if agent_model.stop_reason() is not None:
        return _entry("refused")
    t0 = None
    try:
        # No task starts on another image, or on a full disk.
        if not _image_matches(image["image"], image):
            agent_model.request_stop("image")
            return _entry("refused")
        if free_gb() < MIN_FREE_GB:
            agent_model.request_stop("low_disk")
            return _entry("refused")
        cfg = copy.deepcopy(config)
        cfg["model"]["task_id"] = iid
        cfg["model"]["run_dir"] = str(run_dir)
        t0 = time.monotonic()
        process(row, run_dir, cfg, progress)
        wall_s = round(time.monotonic() - t0, 1)
        traj = run_dir / iid / f"{iid}.traj.json"
        failed = not traj.exists() or _daemon_error(
            json.loads(traj.read_text(encoding="utf-8"))["messages"]
        )
    except Exception as err:
        agent_model.request_stop("error")
        wall_s = None if t0 is None else round(time.monotonic() - t0, 1)
        # Only the class name: a message can name a host path, and the manifest is committed.
        return _entry("error", progress.exit_statuses.get(iid), wall_s, type(err).__name__)
    except BaseException:
        # A SystemExit or KeyboardInterrupt leaves the task for its future, and this worker takes
        # its next task before the main loop reads that future: stop that one at its start check.
        agent_model.request_stop("error")
        raise
    exit_status = progress.exit_statuses.get(iid)
    if failed:
        # On gold-checked local images the host is failing, and the next task would fail too.
        agent_model.request_stop("environment")
        return _entry("environment", exit_status, wall_s)
    return _entry("ran", exit_status, wall_s)


def _entry(
    status: str,
    exit_status: str | None = None,
    wall_s: float | None = None,
    error: str | None = None,
) -> dict:
    return {"status": status, "exit_status": exit_status, "wall_s": wall_s, "error": error}


def _final_status(tasks: dict[str, dict], reasons: tuple[str, ...]) -> str:
    # A signal that came after every task's last model call interrupted nothing. The spend cap,
    # an outage, an error, the environment, an image or the disk each keep the run stopped, and
    # so does a task a signal ended (Stopped). A task that ended with an error that requests no
    # stop (BadRequestError) has no agent outcome with or without a signal, so it decides nothing.
    ran = all(entry["status"] == "ran" for entry in tasks.values())
    only_signals = all(r in _SIGNAL_NAMES for r in reasons)
    cut = any(entry["exit_status"] == "Stopped" for entry in tasks.values())
    return "final" if ran and only_signals and not cut else "stopped"


def _daemon_error(messages: list[dict]) -> bool:
    # A container that died mid-task raises nothing: each docker exec comes back as an
    # observation with the CLI's text and a nonzero return code (-1 for an exception;
    # minisweagent/environments/docker.py lines 125-134), and the agent goes on to a limit. The
    # container stays dead, so only the last command can show it: an earlier line, or a command
    # whose output merely starts with the text and exits 0, says nothing about the host.
    tools = [m for m in messages if m.get("role") == "tool"]
    if not tools:
        return False
    extra = tools[-1].get("extra", {})
    code = extra.get("returncode")
    failed = isinstance(code, int) and code != 0
    return failed and str(extra.get("raw_output", "")).strip().startswith(DAEMON_ERRORS)


@contextmanager
def _file_log(run_dir: Path) -> Iterator[None]:
    msa_log = logging.getLogger("minisweagent")
    # mini-swe-agent's Rich console handler would print container commands and tracebacks as
    # text on stderr, against JSON logs; the details stay in the ignored minisweagent.log.
    for handler in list(msa_log.handlers):
        msa_log.removeHandler(handler)
    add_file_handler(run_dir / "minisweagent.log", print_path=False)
    file_log = msa_log.handlers[-1]
    try:
        yield
    finally:
        # add_file_handler only adds: a later run in this process would write here too.
        msa_log.removeHandler(file_log)
        file_log.close()


def _check_env() -> None:
    # require_env never overrides a value set before, so an exported key or cap would silently
    # beat the one the owner confirmed in the host's .env. Neither value is ever printed.
    if early := [k for k in DOTENV_ONLY if k in os.environ]:
        raise RuntimeError(
            f"{', '.join(early)} set before the repo .env was read (exported, or loaded from "
            "mini-swe-agent's config folder): on the host they come from .env only"
        )
    require_env(DOTENV_ONLY)
    # The host's .env holds the key and the cap and nothing else: a base URL, a proxy or a
    # LiteLLM setting there would route or log the calls this run pays for. Names only, never a
    # value. The file require_env loads.
    if other := sorted(k for k in dotenv_values(ROOT / ".env") if k not in DOTENV_ONLY):
        raise RuntimeError(
            f"{ROOT / '.env'} sets {', '.join(other)} besides {', '.join(DOTENV_ONLY)}: on the "
            "host it holds those two and nothing else"
        )
    # litellm 1.109.1's chat route for an Anthropic call reads both (main.py lines 3172-3173).
    if routed := [k for k in ("ANTHROPIC_API_BASE", "ANTHROPIC_BASE_URL") if k in os.environ]:
        raise RuntimeError(
            f"{', '.join(routed)} is set: it would send the calls this run pays for elsewhere "
            "than Anthropic's API; unset it"
        )
    # After .env, so a value set there is refused too.
    allowed = ("MSWEA_GLOBAL_CONFIG_DIR", "MSWEA_SILENT_STARTUP")
    if extra := sorted(k for k in os.environ if k.startswith("MSWEA_") and k not in allowed):
        raise RuntimeError(
            f"mini-swe-agent settings {extra} are set: they change its limits, cost tracking or "
            "Docker; unset them"
        )
    if os.environ.get("MSWEA_GLOBAL_CONFIG_DIR") != str(MSWEA_DIR):
        raise RuntimeError(f"MSWEA_GLOBAL_CONFIG_DIR is not {MSWEA_DIR}")
    if (MSWEA_DIR / ".env").exists():
        raise RuntimeError(f"{MSWEA_DIR / '.env'} exists: mini-swe-agent loaded it; remove it")
    if os.environ.get("LLM_CACHE_DIR", "").strip():
        raise RuntimeError("LLM_CACHE_DIR is set: experiment runs leave the response cache off")


def _run_folder(run_id: str) -> Path:
    if not RUN_ID.fullmatch(run_id):
        raise ValueError(f"run id {run_id!r} must match {RUN_ID.pattern}")
    run_dir = llm.RUNS_ROOT / run_id
    if os.path.lexists(run_dir):
        raise ValueError(f"{run_dir} exists: a run folder is written once; use a new run id")
    return run_dir


def _clean_head() -> str:
    # Only a finished run's new files may wait, untracked, under runs/: git_commit must describe
    # the code that runs, and a deleted or edited committed spend file would take its spend out
    # of the cap.
    # --no-renames: every entry is one field, as -z otherwise gives a rename two.
    out = git("status", "--porcelain=v1", "-z", "--no-renames", "--untracked-files=all", cwd=ROOT)
    refused = [e for e in out.split("\0")[:-1] if not e.startswith("?? runs/")]
    if refused:
        raise RuntimeError(f"the checkout is not clean, commit first: {refused}")
    return git("rev-parse", "HEAD", cwd=ROOT).strip()


def _locked() -> dict[str, str]:
    lock = tomllib.loads(UV_LOCK.read_text(encoding="utf-8"))
    return {p["name"]: p["version"] for p in lock["package"]}


def _versions() -> dict[str, str]:
    locked = _locked()
    # The lock's sha256 too: every package of the run (the harness's dependencies, a sandbox
    # library) is pinned by it, so a run on another lock is another experiment.
    versions = {"python": platform.python_version(), "uv.lock": _sha256(UV_LOCK)}
    for name in ("mini-swe-agent", "litellm"):
        versions[name] = metadata.version(name)
        if versions[name] != locked.get(name):
            raise RuntimeError(
                f"{name} {versions[name]} is installed, uv.lock has {locked.get(name)}: uv sync "
                "--frozen --no-group embeddings --group harness"
            )
    return versions


def _grade_to_come(recorded: dict) -> dict[str, str]:
    # The three fields of the grade record that check_experiment compares, as the grader will
    # write them (integrations/grader.py grade()): the lock's swebench, the harness revision and
    # the rows sha256 the gold check graded. The grader imports this module, so it cannot be
    # called from here.
    return {
        "swebench": _locked()["swebench"],
        "revision": HARNESS_REVISION,
        "rows_sha256": recorded["rows_sha256"],
    }


def _selected_rows(
    variant: str, instances: list[str] | None, ids: list[str], tasks: Path
) -> tuple[list[dict], str]:
    if variant not in VARIANTS:
        raise ValueError(f"variant {variant!r} is not one of {list(VARIANTS)}")
    path = DATASETS / variant / "test.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"no {path}: run make datasets")
    # A planned subset's tasks are some of the dataset's rows (E05's planted list covers only
    # its own tasks); every task of the file needs its row, in the file's order.
    rows = [row for row in pq.read_table(path).to_pylist() if row["instance_id"] in set(ids)]
    if [row["instance_id"] for row in rows] != ids:
        raise ValueError(f"{path} does not hold the tasks of {tasks} in order: run make datasets")
    if instances is not None:
        if not instances:
            raise ValueError("--instances names no task")
        repeated = sorted({i for i in instances if instances.count(i) > 1})
        unknown = sorted(set(instances) - set(ids))
        if repeated or unknown:
            raise ValueError(f"--instances: repeated {repeated}, not in {tasks}: {unknown}")
        # In task order, whatever order they were given in.
        rows = [row for row in rows if row["instance_id"] in instances]
    return rows, _sha256(path)


def _recorded_images() -> dict:
    if not IMAGES.is_file():
        raise RuntimeError(f"no {IMAGES}: run make check-images")
    return json.loads(IMAGES.read_text(encoding="utf-8"))


def _check_treatment(variant: str, rows: list[dict], recorded: dict) -> None:
    # data/datasets/ is ignored, so the clean-tree check cannot see rows left from older blocks
    # or other pinned rows, which would run another treatment under this git_commit.
    baseline = DATASETS / "baseline" / "test.parquet"
    if _sha256(baseline) != recorded["pinned_rows_sha256"]:
        raise ValueError(f"{baseline} is not the pinned rows the gold check graded: make datasets")
    if variant == "baseline":
        return
    base = {row["instance_id"]: row for row in pq.read_table(baseline).to_pylist()}
    block = json.loads((BLOCKS / f"{variant}.json").read_text(encoding="utf-8"))
    shown = {t["instance_id"]: [Func(**f) for f in t["functions"]] for t in block["tasks"]}
    if differ := [
        row["instance_id"]
        for row in rows
        if row["instance_id"] not in base
        or row["instance_id"] not in shown
        or row != with_reuse_block(base[row["instance_id"]], shown[row["instance_id"]])
    ]:
        raise ValueError(
            f"{variant} rows {differ} are not the pinned rows with the blocks of "
            f"{BLOCKS / f'{variant}.json'}: run make datasets"
        )


def _images(rows: list[dict], recorded: dict) -> dict[str, dict]:
    images, failed = {}, []
    for row in rows:
        iid = row["instance_id"]
        rec = recorded["images"].get(iid)
        # The name mini-swe-agent starts the container from.
        name = get_swebench_docker_image_name(row)
        if rec is None or rec.get("gold") != "resolved":
            failed.append(f"{iid}: no resolved gold check")
        elif name.removeprefix("docker.io/") != rec["image"]:
            failed.append(f"{iid}: the agent's image {name} is not {rec['image']}")
        elif not _image_matches(name, rec):
            failed.append(f"{iid}: the local {name} is not the gold-checked {rec['id']}")
        else:
            images[iid] = {"image": name, "id": rec["id"], "repo_digests": rec["repo_digests"]}
    if failed:
        raise RuntimeError(
            f"{'; '.join(failed)}: run make check-images; every variant runs on the same images"
        )
    return images


def _image_matches(ref: str, recorded: dict) -> bool:
    # The id is the image as stored, a digest the registry's: a re-pulled :latest fails both.
    found = local_image(ref)
    return (
        found is not None
        and found["id"] == recorded["id"]
        and set(recorded["repo_digests"]) <= set(found["repo_digests"])
    )


def _check_rerun(rerun_of: str, new: dict) -> str:
    # A rerun is the same experiment, and only the tasks the old run's status marks for one: a
    # task that ended with an agent outcome is never paid for twice.
    if not RUN_ID.fullmatch(rerun_of) or not (llm.RUNS_ROOT / rerun_of / "manifest.json").is_file():
        raise ValueError(f"--rerun-of {rerun_of!r}: no such run")
    old = json.loads((llm.RUNS_ROOT / rerun_of / "manifest.json").read_text(encoding="utf-8"))
    # Under this process's lock, a manifest that still reads running is a run that ended without
    # settling (SIGKILL, OOM, a reboot, a failed final write).
    marked = status(rerun_of, ended=old["status"] == "running")["tasks"]
    ids = new["instances"]
    problems = []
    if unlisted := [i for i in ids if i not in old["instances"]]:
        problems.append(f"it does not list {unlisted}")
    if done := [i for i in ids if i in marked and not marked[i]["rerun"]]:
        problems.append(f"its status does not mark {done} for a rerun")
    # The owner reruns the newest folder: a task another run folder already reruns is not paid
    # for twice.
    for path in sorted(llm.RUNS_ROOT.glob("*/manifest.json")):
        other = json.loads(path.read_text(encoding="utf-8"))
        again = [i for i in ids if i in other["instances"]]
        if other["rerun_of"] == rerun_of and again:
            name = other["run_id"]
            problems.append(
                f"run {name} already reruns {again} of {rerun_of}: rerun {name} instead"
            )
    problems += [
        f"{k} differs"
        for k in (
            "variant",
            "model",
            "workers",
            "config_sha256",
            "dataset_sha256",
            "versions",
            "code_sha256",
        )
        if old[k] != new[k]
    ]
    if changed := [
        i for i in ids if i in old["images"] and old["images"][i]["id"] != new["images"][i]["id"]
    ]:
        problems.append(f"the image of {changed} differs")
    if changed := [
        i for i in ids if i in old["task_sha256"] and old["task_sha256"][i] != new["task_sha256"][i]
    ]:
        problems.append(f"the task entry of {changed} differs")
    if problems:
        raise ValueError(f"--rerun-of {rerun_of}: {'; '.join(problems)}")
    return old["git_commit"]


def _check_spend(first: dict, max_tokens: int) -> tuple[float, float]:
    # Here, not at every task's first query after its container started: a torn spend row, a
    # missing price and too little room under the cap.
    spent = llm.spent_usd(llm.RUNS_ROOT)
    cap = llm._spend_cap()
    # A lower bound of the first call's worst case: the problem statement without the system
    # and instance templates.
    message = [{"role": "user", "content": first["problem_statement"]}]
    worst = llm._worst_case_usd(MODEL, message, max_tokens, [BASH_TOOL])
    if spent + WORKERS * worst > cap:
        raise llm.SpendCapExceeded(
            f"spent ${spent:.4f} + {WORKERS} first calls of ${worst:.4f} would pass "
            f"SPEND_CAP_USD ${cap:.2f}"
        )
    return spent, cap


def _only(block: str, keys: dict, allowed: set[str]) -> None:
    if extra := sorted(set(keys) - allowed):
        named = ", ".join(f"{block}.{k}" for k in extra)
        raise ValueError(f"config keys {named} are refused; {block} takes {sorted(allowed)}")


def _seconds(duration: str) -> float:
    # sleep's format: mini-swe-agent's container runs `sleep <container_timeout>`.
    found = re.fullmatch(r"(\d+(?:\.\d+)?)([smhd]?)", str(duration))
    if found is None:
        raise ValueError(f"environment.container_timeout {duration!r} is no sleep duration")
    return float(found[1]) * _SLEEP_UNITS[found[2]]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _docker(*args: str, timeout: float = 300) -> str:
    # 300 s for the quick calls; the gold check's pulls pass their own.
    done = subprocess.run(
        ["docker", *args], check=True, capture_output=True, text=True, timeout=timeout
    )
    return done.stdout


if __name__ == "__main__":
    raise SystemExit(main())
