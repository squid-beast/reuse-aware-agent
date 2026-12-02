"""Round 2's runner (docs/test-cases.md, "Round 2, pre-registered before any run").

`make round2-gold` gold-checks the candidates of data/round2/candidates.json in batches that fit
the disk: each batch's missing images are pulled, its gold patches graded and those images
removed. Once every candidate has a verdict it writes the tasks file, data/round2/tasks.json: the
candidates whose gold patch resolves, in candidate order.

`make round2-run` then runs the round task by task, in that order. Per task: its image pulled by
the digest the gold check recorded; its 12 runs (4 variants x 3), 2 at a time, each a one-task
v1 run in its own folder, runs/r2-<task>-<variant>-<run>[-a<attempt>]; a grade per run on round
2's rows; the image removed. search-r2's `find_existing <words>` is answered from the task's
index (integrations/find_existing.py). The round stops at 25 USD of model spend (SPEND_CAP_USD,
which must leave round 2 no more), at 80 h of EC2 (runs/round2/hours/) and at any stop a run
requests. Run again, it goes on where it stopped and reruns only runs without an agent outcome.
x86_64 host only.
"""

import argparse
import concurrent.futures
import json
import logging
import os
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from integrations import llm
from integrations.env import MSWEA_DIR, ROOT

# Before the first mini-swe-agent import, as in integrations/runner.py.
os.environ["MSWEA_GLOBAL_CONFIG_DIR"] = os.environ.get(
    "MSWEA_GLOBAL_CONFIG_DIR", ""
).strip() or str(MSWEA_DIR)
os.environ["MSWEA_SILENT_STARTUP"] = os.environ.get("MSWEA_SILENT_STARTUP", "").strip() or "1"

import numpy as np
import pyarrow.parquet as pq
from minisweagent.agents.default import AgentConfig
from minisweagent.config import get_config_from_spec
from minisweagent.run.benchmarks.swebench import get_swebench_docker_image_name

from data.make_dataset import K
from data.round2 import VARIANTS, committed_lists, variant_row
from eval.golden_reuse import Func, ensure_clone, worktree
from eval.metrics import AGENT_OUTCOMES, task_sha256
from eval.select_tasks import HARNESS_DATASET, HARNESS_REVISION
from index.build_index import build_index
from index.retrieve import MODEL, REVISION, EmbeddingRetriever, Encoder, SentenceTransformerEncoder
from integrations import agent_model, find_existing, grader, runner

REPS = 3
# docs/test-cases.md, "Budget and stop".
BUDGET_USD = 25.0
EC2_HOURS = 80.0
# Candidates gold-checked at a time, their images on disk together (about 3 GB each unpacked).
GOLD_BATCH = 20
R2 = ROOT / "data" / "round2"
CANDIDATES = R2 / "candidates.json"
TASKS = R2 / "tasks.json"
IMAGES = R2 / "images.json"
# The owner's rulings, {run id: why}: a final run whose exit is no agent outcome (a provider's
# BadRequestError, say) that is the agent's failure all the same, so it counts and is not rerun
# ("Tasks": only an infrastructure failure is run again). Committed; read at each start.
OUTCOMES = R2 / "outcomes.json"
BLOCKS = R2 / "blocks"
DATASETS = ROOT / "data" / "datasets" / "round2"
HARNESS_ROWS = DATASETS / "harness" / "test.parquet"
PINNED_ROWS = DATASETS / "baseline-r2" / "test.parquet"
REPOS = ROOT / ".cache" / "repos"
EMB = ROOT / ".cache" / "emb"
# The harness's folder for the gold check and the grades: its logs stay out of runs/, which the
# spend cap walks before every model call.
HARNESS_DIR = ROOT / ".cache" / "round2"
# The v1 run whose settings round 2 keeps ("Variants").
V1_RUN = "baseline-v1"
# The code a round-2 run and its grade depend on beside runner.CODE, by repo path.
CODE = (
    "data/make_dataset.py",
    "data/round2.py",
    "eval/golden_reuse.py",
    "index/build_index.py",
    "index/retrieve.py",
    "integrations/find_existing.py",
    "integrations/grader.py",
    "integrations/round2.py",
    "integrations/runner.py",
)
CODE_ROOT = Path(__file__).resolve().parents[1]
# How far below the issue's fifth best score a function of the committed list may score on the
# host (cosine): only a tie between two machines' numerics may reorder the list.
LIST_TOLERANCE = 1e-4
# A pull Docker Hub refuses for its rate limit waits and tries again, up to 6 hours in all.
RATE_LIMITED = ("toomanyrequests", "rate limit")
PULL_WAIT_S = 600
PULL_TRIES = 36
# mini-swe-agent stops a run's container in the background once its environment is freed, and
# `docker stop` waits 10 s on a `sleep` that ignores SIGTERM: an image is removed only once no
# container uses it, waiting up to this long.
CONTAINER_WAIT_S = 120

log = logging.getLogger(__name__)
_handler = logging.StreamHandler()
_handler.setFormatter(llm.JsonFormatter())
log.addHandler(_handler)
log.setLevel(logging.INFO)


@dataclass(frozen=True)
class _Job:
    # A run to start: its variant, run number and attempt, and the manifest of the attempt it
    # reruns.
    variant: str
    rep: int
    attempt: int
    rerun_of: dict | None


def main(argv: list[str] | None = None) -> int:
    """Gold-check the candidates, run the round or print its status; print the result as JSON.

    `run` exits 0 when it ends without a stop (every task covered, or --max-tasks of them) and 3
    when it stops; a refused start raises before any run folder exists (exit code 1).
    """
    parser = argparse.ArgumentParser(prog="python -m integrations.round2")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser(
        "gold", help="gold-check the candidates, write data/round2/tasks.json (x86_64 host)"
    )
    check.add_argument("--batch", type=int, default=GOLD_BATCH, help="images on disk at a time")
    start = commands.add_parser("run", help="run round 2 from where it stands (x86_64 host; paid)")
    start.add_argument("--max-tasks", type=int, help="end once this many tasks are covered")
    commands.add_parser("status", help="print the round's progress as JSON")
    args = parser.parse_args(argv)
    if args.command == "gold":
        written = gold(batch=args.batch)
        print(json.dumps({"tasks": len(written["tasks"])}))
        return 0
    if args.command == "status":
        print(json.dumps(status()))
        return 0
    summary = run(max_tasks=args.max_tasks)
    print(json.dumps(summary))
    return 0 if summary["stopped_reason"] is None else 3


def run(
    *,
    max_tasks: int | None = None,
    process: Callable[..., None] | None = None,
    encoder: Encoder | None = None,
) -> dict:
    """Run round 2 from where it stands; return status() with this command's stop reason.

    Before anything runs, in order: the host, the lock, the environment, a clean tree, the config
    and the package versions (the runner's checks); the tasks file (the candidates the gold check
    resolved, in order); the datasets (each variant's row the pinned row the gold check graded,
    with the variant's block, nothing else); v1's settings (those of runs/baseline-v1: config,
    limits but the cap, versions, workers, model and the model path's code); the round's earlier
    runs (the same settings, round-2 code, files and datasets); the owner's rulings in OUTCOMES
    (final runs only); and the budget (SPEND_CAP_USD leaves round 2 at most BUDGET_USD). Each
    raises.

    Then task by task, in the tasks file's order, each task not covered yet (every run with an
    outcome, an agent outcome or one OUTCOMES rules, and a grade), unless a stop is requested,
    `max_tasks` tasks are covered, the hours used plus the longest task the ledger knows reach
    EC2_HOURS (stop ec2_hours) or, for a task with runs to start, the spend leaves no room for its
    first calls (spend_cap): its image made local by its recorded digest; for search-r2 its index;
    its runs to start (a run with no folder, and a rerun of each whose last attempt has no
    outcome), 2 at a time; unless a stop is requested by then, a grade of each run with an
    outcome; the image removed unless it was local before round 2 (images.json's kept). A failure
    of the image, the index or a grade requests that stop (image, index, grade); a task left not
    covered without a stop requests not_covered. The ledger records after every run and grade,
    and at the end the command's stop.
    `process` and `encoder` stand in for mini-swe-agent's process_instance and the embedding
    model in tests.
    """
    if max_tasks is not None and max_tasks < 1:
        raise ValueError(f"max_tasks must be at least 1, got {max_tasks}")
    runner.require_host()
    lock = runner.hold_lock()
    try:
        runner._check_env()
        git_commit = runner._clean_head()
        config = get_config_from_spec(runner.CONFIG)
        runner.check_config(config)
        versions = runner._versions()
        tasks, recorded = _tasks()
        rows, datasets, shown = _rows(tasks, recorded)
        agent = AgentConfig(**config["agent"])
        max_tokens = config["model"].get("max_tokens", agent_model.AdapterModelConfig.max_tokens)
        base = {
            "git_commit": git_commit,
            "poc": runner.POC,
            "model": config["model"]["model_name"],
            "code_sha256": {
                name: runner._sha256(Path(m.__file__)) for name, m in runner.CODE.items()
            },
            "config_sha256": runner._sha256(runner.CONFIG),
            "versions": versions,
            "workers": runner.WORKERS,
            "limits": {
                "step_limit": agent.step_limit,
                "cost_limit": agent.cost_limit,
                "wall_time_limit_seconds": agent.wall_time_limit_seconds,
                "max_tokens": max_tokens,
                "spend_cap_usd": llm._spend_cap(),
            },
            "round2": {
                "tasks_sha256": runner._sha256(TASKS),
                "images_sha256": runner._sha256(IMAGES),
                "code_sha256": {name: runner._sha256(CODE_ROOT / name) for name in CODE},
            },
        }
        found = _found()
        _check_same(base, datasets, recorded, found)
        ruled = _ruled(found)
        _check_budget()
        loaded: list[Encoder] = [encoder] if encoder is not None else []

        def model() -> Encoder:
            # Loaded once, at the first index: a round with no search-r2 run left needs none.
            if not loaded:
                loaded.append(SentenceTransformerEncoder(MODEL, REVISION))
            return loaded[0]

        hours = _Hours("run")
        hours.beat()
        covered = 0
        _round_dir().mkdir(parents=True, exist_ok=True)
        with runner._stop_on_signals(), runner._file_log(_round_dir()):
            for n, task in enumerate(tasks, 1):
                iid = task["instance_id"]
                jobs, ungraded = _plan(iid, found, ruled)
                if not jobs and not ungraded:
                    continue
                if agent_model.stop_reason() is not None or covered == max_tasks:
                    break
                if hours.used() + hours.longest_s / 3600 >= EC2_HOURS:
                    agent_model.request_stop("ec2_hours")
                    break
                try:
                    # The longest issue's first calls must fit under the cap; a task left only
                    # to grade spends nothing on the model.
                    if jobs:
                        runner._check_spend(rows["examples-r2"][iid], max_tokens)
                except llm.SpendCapExceeded:
                    agent_model.request_stop("spend_cap")
                    break
                start = time.monotonic()
                cycle = _Cycle(n, task, rows, datasets, recorded, base, config, shown, model, hours)
                try:
                    cycle.go(jobs, ungraded, process or runner.process_instance)
                except Exception as err:
                    # Its step requested its stop; only the class and message are logged.
                    log.error("task failed", extra={"task_id": iid, "error": repr(err)})
                    if agent_model.stop_reason() is None:
                        agent_model.request_stop("error")
                hours.longest_s = max(hours.longest_s, time.monotonic() - start)
                hours.beat()
                found.update(_found(f"r2-{n:03d}-"))
                if any(_plan(iid, found, ruled)):
                    if agent_model.stop_reason() is None:
                        agent_model.request_stop("not_covered")
                    break
                covered += 1
            # The ledger keeps how this command ended: make round2-eval reads from it whether
            # the round stopped at its budget.
            hours.entry["stopped"] = agent_model.stop_reason()
            hours.beat()
    finally:
        os.close(lock)
    summary = status() | {"stopped_reason": agent_model.stop_reason()}
    log.info("round end", extra={k: summary[k] for k in ("covered", "tasks", "stopped_reason")})
    return summary


def gold(*, batch: int = GOLD_BATCH, wait: Callable[[float], None] = time.sleep) -> dict:
    """Gold-check every candidate, `batch` at a time, and write the tasks file; return it.

    First the host, the lock, check_rows for every candidate on round 2's rows and each harness
    image against the name the agent starts its container from (RuntimeError, before any pull).
    The first gold check records as `kept` the candidates whose image is local already (v1's
    images, say), which round 2 never removes; a record an earlier gold check left must be of the
    same candidates and rows, and its tasks are not checked again. Per batch: the free space
    before each pull, each missing image pulled (a pull Docker Hub refuses for its rate limit
    waits `wait` and tries again), the gold patches graded as grader.gold_check grades them, the
    verdicts added to data/round2/images.json, and every image of the batch but the kept ones
    removed, also one a killed gold check left. A report that does not settle every task raises,
    keeping the batches before it. Once every candidate has a verdict, data/round2/tasks.json: the
    candidates whose gold patch resolves, in candidate order, as they are.
    """
    if batch < 1:
        raise ValueError(f"batch must be at least 1, got {batch}")
    runner.require_host()
    lock = runner.hold_lock()
    try:
        hours = _Hours("gold")
        hours.beat()
        candidates = _read(CANDIDATES)
        ids = [task["instance_id"] for task in candidates["tasks"]]
        harness = grader._rows(HARNESS_ROWS)
        grader.check_rows(ids, harness, grader._rows(PINNED_ROWS))
        rows = {row["instance_id"]: row for row in harness}
        agent = {iid: _agent_image(iid).removeprefix("docker.io/") for iid in ids}
        if other := [
            f"{iid}: harness image {rows[iid]['image']} is not the agent's {agent[iid]}"
            for iid in ids
            if rows[iid]["image"] != agent[iid]
        ]:
            raise RuntimeError(f"{'; '.join(other)}: nothing is pulled or graded")
        meta = {
            "candidates_sha256": runner._sha256(CANDIDATES),
            "dataset": HARNESS_DATASET,
            "pinned_rows_sha256": runner._sha256(PINNED_ROWS),
            "revision": HARNESS_REVISION,
            "rows_sha256": runner._sha256(HARNESS_ROWS),
            "swebench": runner._locked()["swebench"],
        }
        if IMAGES.is_file():
            record = _read(IMAGES)
        else:
            kept = [iid for iid in ids if runner.local_image(rows[iid]["image"]) is not None]
            record = {**meta, "images": {}, "kept": kept}
        if differ := sorted(k for k in meta if record.get(k) != meta[k]):
            raise ValueError(
                f"{IMAGES} was written for other candidates or rows ({', '.join(differ)}): move it "
                "aside to check them all again"
            )
        folder = HARNESS_DIR / "gold"
        reports = folder / "reports"
        todo = [iid for iid in ids if iid not in record["images"]]
        for first in range(0, len(todo), batch):
            part = todo[first : first + batch]
            hours.beat()
            local: dict[str, dict] = {}
            try:
                for iid in part:
                    image = rows[iid]["image"]
                    if runner.local_image(image) is None:
                        if (free := runner.free_gb()) < runner.MIN_FREE_GB:
                            raise RuntimeError(
                                f"low disk: {free:.1f} GB free, below {runner.MIN_FREE_GB} GB: "
                                "a smaller --batch"
                            )
                        log.info("pull", extra={"image": image})
                        _docker_pull(image, wait)
                    if (found := runner.local_image(image)) is None:
                        raise RuntimeError(f"{image} is not local after docker pull")
                    local[iid] = found
                gold_id = f"gold-r2-{_now():%Y%m%dT%H%M%SZ}"
                earlier = max(reports.glob("*.json"), default=None)
                folder.mkdir(parents=True, exist_ok=True)
                log.info("gold check start", extra={"gold_run_id": gold_id, "tasks": len(part)})
                argv = grader.harness_argv(part, gold_id, reports, None, HARNESS_ROWS)
                code = grader._harness(
                    argv, folder, grader.harness_env(), folder / f"{gold_id}.log"
                )
                # The harness's gold predictions (swebench/harness/utils.py lines 57-64).
                preds = {
                    iid: {
                        "instance_id": iid,
                        "model_patch": rows[iid]["patch"],
                        "model_name_or_path": "gold",
                    }
                    for iid in part
                }
                report = grader._settle(
                    code,
                    reports / f"gold.{gold_id}.json",
                    preds,
                    folder / "logs" / "run_evaluation",
                    earlier,
                )
                for iid in part:
                    verdict = {"gold": grader._verdict(report, iid), "gold_run_id": gold_id}
                    record["images"][iid] = verdict | {"image": rows[iid]["image"], **local[iid]}
                record["checked_at_utc"] = _iso(_now())
                runner.write_json(IMAGES, record)
            finally:
                for iid in part:
                    if iid not in record["kept"] and (
                        found := runner.local_image(rows[iid]["image"])
                    ):
                        _remove(rows[iid]["image"], found["id"], wait)
        hours.beat()
        resolved = [
            t
            for t in candidates["tasks"]
            if record["images"][t["instance_id"]]["gold"] == "resolved"
        ]
        written = {k: v for k, v in candidates.items() if k != "tasks"} | {
            "candidates_file": "data/round2/candidates.json",
            "candidates_sha256": meta["candidates_sha256"],
            "images_file": "data/round2/images.json",
            "images_sha256": runner._sha256(IMAGES),
            "tasks": resolved,
        }
        runner.write_json(TASKS, written)
        log.info("gold check end", extra={"candidates": len(ids), "tasks": len(resolved)})
        return written
    finally:
        os.close(lock)


def status() -> dict:
    """Return the round's progress, read-only and lock-free, also while it runs.

    The tasks and how many are covered (every run with an outcome and a grade), the first one not
    covered, the run folders, round 2's spend from complete rows (a run may be appending), the
    EC2 hours its commands recorded, and the two caps.
    """
    tasks = _read(TASKS)["tasks"] if TASKS.is_file() else []
    found = _found()
    ruled = _read(OUTCOMES) if OUTCOMES.is_file() else {}
    open_ = [t["instance_id"] for t in tasks if any(_plan(t["instance_id"], found, ruled))]
    spent = 0.0
    for folder in llm.RUNS_ROOT.glob("r2-*"):
        for name, field in llm._SPEND_FILES:
            if (path := folder / name).is_file():
                # The last piece is "" after a complete row, or a row still being appended.
                lines = path.read_text(encoding="utf-8").split("\n")[:-1]
                spent += sum(float(json.loads(line)[field]) for line in lines)
    return {
        "tasks": len(tasks),
        "covered": len(tasks) - len(open_),
        "next": open_[0] if open_ else None,
        "runs": sum(len(attempts) for attempts in found.values()),
        "spent_usd": spent,
        "budget_usd": BUDGET_USD,
        "ec2_hours": used_hours(_round_dir() / "hours"),
        "ec2_hours_cap": EC2_HOURS,
    }


def run_id(n: int, variant: str, rep: int, attempt: int = 1) -> str:
    """Return the id of a task's run: the task's place in the tasks file, the variant without
    -r2, the run number and, from the second attempt on, the attempt."""
    rid = f"r2-{n:03d}-{variant.removesuffix('-r2')}-{rep}"
    return rid if attempt == 1 else f"{rid}-a{attempt}"


def index_task(task: dict, issue: str, shown: list[Func], encoder: Encoder) -> EmbeddingRetriever:
    """Return the find_existing index of `task`: the v1 embedding retriever over its functions at
    its base commit (a worktree of its clone in REPOS), with the vectors make round2-blocks
    cached in EMB.

    Raises RuntimeError when a function's vector is not cached, and when the index does not give
    back the committed list `shown` for the task's `issue`: each of its functions must score within
    LIST_TOLERANCE of the issue's fifth best, so only a tie between two machines may reorder it.
    """
    queries = _QueriesOnly(encoder)
    with worktree(ensure_clone(task["repo"], REPOS), task["base_commit"]) as tree:
        funcs = build_index(tree)
    ranked = EmbeddingRetriever(funcs, queries, cache_dir=EMB)
    queries.ready = True
    scores = ranked.scores(issue)
    where = {(f.path, f.line, f.qualname): i for i, f in enumerate(ranked.funcs)}
    fifth = np.sort(scores)[-min(K, len(scores))]
    keys = [(f.path, f.line, f.qualname) for f in shown]
    if any(k not in where or scores[where[k]] < fifth - LIST_TOLERANCE for k in keys):
        raise RuntimeError(
            f"{task['instance_id']}: the index does not give back the committed list; the clone, "
            f"{EMB} or the model differ from make round2-blocks's"
        )
    return ranked


def used_hours(folder: Path, boot: tuple[str, datetime] | None = None) -> float:
    """Return round 2's EC2 hours that the ledger in `folder` records.

    Per boot of the host, by its boot id: from its earliest recorded boot time to the last time a
    command of that boot recorded. With `boot` (id, time), the current boot counts to now.
    """
    first: dict[str, datetime] = {}
    last: dict[str, datetime] = {}
    entries = [_read(path) for path in sorted(folder.glob("*.json"))]
    if boot is not None:
        entries.append({"boot_id": boot[0], "boot_utc": _iso(boot[1]), "last_utc": _iso(_now())})
    for entry in entries:
        b, at = entry["boot_id"], datetime.fromisoformat(entry["last_utc"])
        started = datetime.fromisoformat(entry["boot_utc"])
        first[b], last[b] = min(first.get(b, started), started), max(last.get(b, at), at)
    return sum((last[b] - first[b]).total_seconds() for b in first) / 3600


class _Cycle:
    # One task's turn: its image, its index, its runs and its grades.
    def __init__(
        self,
        n: int,
        task: dict,
        rows: dict[str, dict[str, dict]],
        datasets: dict[str, str],
        recorded: dict,
        base: dict,
        config: dict,
        shown: dict[str, list[Func]],
        model: Callable[[], Encoder],
        hours: "_Hours",
    ) -> None:
        self.n, self.task, self.iid = n, task, task["instance_id"]
        self.rows, self.datasets, self.base, self.config = rows, datasets, base, config
        self.shown, self.model, self.hours = shown, model, hours
        self.record = recorded["images"][self.iid]
        self.kept = self.iid in recorded["kept"]
        # As the agent's container names it; the gold check recorded the same image (gold()).
        self.image = {
            "image": _agent_image(self.iid),
            "id": self.record["id"],
            "repo_digests": self.record["repo_digests"],
        }

    def go(self, jobs: list[_Job], ungraded: list[dict], process: Callable[..., None]) -> None:
        _step("image", _pull, self.record, _wait)
        try:
            if any(job.variant == "search-r2" for job in jobs):
                find_existing.SEARCHES[self.iid] = _step("index", self._index)
            try:
                started = self._batch(jobs, process)
            finally:
                find_existing.SEARCHES.pop(self.iid, None)
            # A stop ends the round before its next step; a later start grades what is left. A
            # run started now has no ruling yet, so only an agent outcome counts.
            if agent_model.stop_reason() is None:
                _step("grade", _grade, ungraded + [m for m in started if _outcome(m, {})])
                self.hours.beat()
        finally:
            # Also an image a killed run left: only one local before round 2 stays.
            if not self.kept:
                _step("image", _remove, self.record["image"], self.record["id"], _pause)

    def _index(self) -> EmbeddingRetriever:
        issue = self.rows["baseline-r2"][self.iid]["problem_statement"]
        return index_task(self.task, issue, self.shown[self.iid], self.model())

    def _batch(self, jobs: list[_Job], process: Callable[..., None]) -> list[dict]:
        # Each job in its own run folder, 2 at a time, as runner.run_batch runs a batch: a stop
        # cancels the queued ones, and a job that raised requests the error stop.
        started: list[dict] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=runner.WORKERS) as pool:
            pending = {pool.submit(self._one, job, process, started) for job in jobs}
            while pending:
                done, pending = concurrent.futures.wait(
                    pending, timeout=1, return_when=concurrent.futures.FIRST_COMPLETED
                )
                if any(not f.cancelled() and f.exception() is not None for f in done):
                    agent_model.request_stop("error")
                if agent_model.stop_reason() is not None:
                    agent_model.STOP.set()
                    for future in pending:
                        future.cancel()
        return started

    def _one(self, job: _Job, process: Callable[..., None], started: list[dict]) -> None:
        if agent_model.stop_reason() is not None:
            return
        rid = run_id(self.n, job.variant, job.rep, job.attempt)
        run_dir = runner._run_folder(rid)
        old = job.rerun_of
        manifest = self.base | {
            "run_id": rid,
            "variant": job.variant,
            "status": "running",
            "stopped_reason": None,
            "ended_at_utc": None,
            "rerun_of": None if old is None else old["run_id"],
            "rerun_of_git_commit": None if old is None else old["git_commit"],
            "instances": [self.iid],
            "tasks": {},
            "task_sha256": {self.iid: task_sha256(self.task)},
            "dataset_sha256": self.datasets[job.variant],
            "images": {self.iid: self.image},
            "grade": None,
            "round2": self.base["round2"]
            | {"task_index": self.n, "rep": job.rep, "attempt": job.attempt},
            "spent_usd_at_start": llm.spent_usd(llm.RUNS_ROOT),
            "started_at_utc": runner._now(),
        }
        # The folder appears with its manifest: a kill between the two would leave a folder that
        # a later start could neither read nor make again. Made outside runs/, whose spend walk
        # refuses a folder that goes away under it, and moved in whole (one file system).
        (HARNESS_DIR / "tmp").mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(dir=HARNESS_DIR / "tmp", prefix=f"{rid}."))
        tmp.chmod(0o755)
        runner.write_json(tmp / "manifest.json", manifest)
        tmp.rename(run_dir)
        log.info("run start", extra={"run_id": rid, "variant": job.variant})
        cfg = find_existing.task_config(self.config, job.variant, self.iid)
        row = self.rows[job.variant][self.iid]
        entry = runner._task(row, run_dir, cfg, self.image, process, runner._Progress())
        # Final: its task ran to an agent outcome, or to an end that requested no stop
        # (BadRequestError, as in v1). A run a stop cut, or whose own error requested one
        # (SpendCapExceeded), is stopped.
        outcome = entry["exit_status"] in AGENT_OUTCOMES
        final = entry["status"] == "ran" and (outcome or agent_model.stop_reason() is None)
        manifest |= {
            "tasks": {self.iid: entry},
            "status": "final" if final else "stopped",
            "stopped_reason": None if final else agent_model.stop_reason(),
            "ended_at_utc": runner._now(),
        }
        runner.write_json(run_dir / "manifest.json", manifest)
        started.append(manifest)
        self.hours.beat()
        log.info("run end", extra={"run_id": rid, "status": manifest["status"]})


class _QueriesOnly:
    # An encoder for queries only: the functions' vectors come from EMB, as make round2-blocks
    # left them, so an encode before `ready` would be a function's, which the host must not
    # compute. Both workers' find_existing calls share the model.
    def __init__(self, encoder: Encoder) -> None:
        self.encoder, self.ready, self.lock = encoder, False, threading.Lock()

    def encode(self, texts: list[str]) -> np.ndarray:
        if not self.ready:
            raise RuntimeError(
                f"{len(texts)} function vectors are not in {EMB}: copy the Mac's .cache/emb "
                "(docs/runbook.md, round 2)"
            )
        with self.lock:
            return self.encoder.encode(texts)


class _Hours:
    # This command's entry in the round's EC2 ledger, runs/round2/hours/<start>-<command>.json,
    # with the longest task any command of the round recorded. Workers write it too, each write
    # whole (runner.write_json).
    def __init__(self, command: str) -> None:
        self.folder = _round_dir() / "hours"
        self.boot, self.start = _boot(), _now()
        self.path = self.folder / f"{self.start:%Y%m%dT%H%M%SZ}-{command}.json"
        self.entry = {
            "command": command,
            "boot_id": self.boot[0],
            "boot_utc": _iso(self.boot[1]),
            "start_utc": _iso(self.start),
        }
        recorded = [_read(path).get("longest_s", 0.0) for path in self.folder.glob("*.json")]
        self.longest_s = max(recorded, default=0.0)

    def beat(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        record = {"last_utc": _iso(_now()), "longest_s": round(self.longest_s, 1)}
        runner.write_json(self.path, self.entry | record)

    def used(self) -> float:
        return used_hours(self.folder, self.boot)


def _tasks() -> tuple[list[dict], dict]:
    # The tasks file and the gold check's record, as make round2-gold wrote them.
    if not TASKS.is_file():
        raise FileNotFoundError(f"no {TASKS}: run make round2-gold")
    tasks, recorded = _read(TASKS), _read(IMAGES)
    resolved = [
        t
        for t in _read(CANDIDATES)["tasks"]
        if recorded["images"].get(t["instance_id"], {}).get("gold") == "resolved"
    ]
    if (
        tasks["tasks"] != resolved
        or tasks["candidates_sha256"] != runner._sha256(CANDIDATES)
        or tasks["images_sha256"] != runner._sha256(IMAGES)
    ):
        raise ValueError(
            f"{TASKS} is not the candidates {IMAGES} records as resolved, in candidate order: run "
            "make round2-gold"
        )
    return tasks["tasks"], recorded


def _rows(
    tasks: list[dict], recorded: dict
) -> tuple[dict[str, dict[str, dict]], dict[str, str], dict[str, list[Func]]]:
    # Each variant's row of each task, each dataset's sha256 and each task's committed list, once
    # the datasets are the rows the gold check graded, each with its variant's block.
    for path, key in ((PINNED_ROWS, "pinned_rows_sha256"), (HARNESS_ROWS, "rows_sha256")):
        if not path.is_file() or runner._sha256(path) != recorded[key]:
            raise ValueError(f"{path} is not the file the gold check graded: make round2-datasets")
    ids = [t["instance_id"] for t in _read(CANDIDATES)["tasks"]]
    lists, calls = committed_lists(BLOCKS, ids)
    rows, shas = {}, {}
    for variant in VARIANTS:
        path = DATASETS / variant / "test.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"no {path}: run make round2-datasets")
        rows[variant] = {row["instance_id"]: row for row in pq.read_table(path).to_pylist()}
        shas[variant] = runner._sha256(path)
    at = {iid: i for i, iid in enumerate(ids)}
    for task in tasks:
        iid, i = task["instance_id"], at[task["instance_id"]]
        pinned = rows["baseline-r2"][iid]
        if differ := [
            variant
            for variant in VARIANTS
            if rows[variant].get(iid) != variant_row(variant, pinned, lists[i], calls[i])
        ]:
            raise ValueError(
                f"{iid}: the rows of {differ} are not the pinned row with their block: "
                "make round2-datasets"
            )
    return rows, shas, {iid: lists[i] for iid, i in at.items()}


def _settings(m: dict) -> dict:
    # What eval.metrics.check_experiment compares across variants; the spend cap is a budget,
    # not a setting of the agent.
    limits = {k: v for k, v in m["limits"].items() if k != "spend_cap_usd"}
    return {"config_sha256": m["config_sha256"], "limits": limits} | {
        k: m[k] for k in ("versions", "workers", "model", "code_sha256")
    }


def _check_same(base: dict, datasets: dict[str, str], recorded: dict, found: dict) -> None:
    # Round 2 keeps v1's settings, and every run of the round keeps the round's.
    mine = _settings(base)
    v1 = _settings(_read(llm.RUNS_ROOT / V1_RUN / "manifest.json"))
    if differ := [k for k in mine if mine[k] != v1[k]]:
        raise ValueError(
            f"round 2 differs from {V1_RUN} in {', '.join(differ)}: it runs with v1's model, "
            "config, limits and versions"
        )
    for attempts in found.values():
        for m in attempts:
            theirs = _settings(m)
            differ = [k for k in mine if mine[k] != theirs[k]]
            differ += [f"round2.{k}" for k in base["round2"] if m["round2"][k] != base["round2"][k]]
            if m["dataset_sha256"] != datasets[m["variant"]]:
                differ.append("dataset_sha256")
            if m["grade"] is not None and m["grade"]["rows_sha256"] != recorded["rows_sha256"]:
                differ.append("the grade's rows")
            if differ:
                raise ValueError(
                    f"{m['run_id']} differs from this run in {', '.join(differ)}: every run of "
                    "round 2 has the same settings, code, files and datasets"
                )


def _check_budget() -> None:
    # SPEND_CAP_USD stops the round: over what the other runs spent, it leaves round 2 at most
    # BUDGET_USD. Neither the cap nor the key is printed.
    mine = sum(llm.spent_usd(path) for path in llm.RUNS_ROOT.glob("r2-*") if path.is_dir())
    other = llm.spent_usd(llm.RUNS_ROOT) - mine
    if llm._spend_cap() > other + BUDGET_USD + 1e-9:
        raise ValueError(
            f"SPEND_CAP_USD leaves round 2 more than {BUDGET_USD:g} USD: the other runs spent "
            f"{other:.4f} USD, so set it to at most {other + BUDGET_USD:.4f} in .env"
        )


def _found(prefix: str = "r2-") -> dict[tuple[str, str, int], list[dict]]:
    # Round 2's run folders by task, variant and run number, their attempts in order.
    found: dict[tuple[str, str, int], list[dict]] = {}
    for path in sorted(llm.RUNS_ROOT.glob(f"{prefix}*/manifest.json")):
        m = _read(path)
        found.setdefault((m["instances"][0], m["variant"], m["round2"]["rep"]), []).append(m)
    for attempts in found.values():
        attempts.sort(key=lambda m: m["round2"]["attempt"])
    return found


def _ruled(found: dict) -> dict[str, str]:
    # The owner's rulings in OUTCOMES; each names a final run of the round, with why.
    ruled = _read(OUTCOMES) if OUTCOMES.is_file() else {}
    final = {m["run_id"] for attempts in found.values() for m in attempts if m["status"] == "final"}
    if wrong := sorted(
        rid for rid, why in ruled.items() if rid not in final or not str(why).strip()
    ):
        raise ValueError(
            f"{OUTCOMES} rules {wrong}: a ruling names a final run of round 2 and says why"
        )
    return ruled


def _outcome(m: dict, ruled: dict[str, str]) -> bool:
    # A run that counts: final, with an agent outcome or the owner's ruling that its end is one.
    entry = m["tasks"].get(m["instances"][0], {})
    agent = entry.get("exit_status") in AGENT_OUTCOMES or m["run_id"] in ruled
    return m["status"] == "final" and agent


def _plan(iid: str, found: dict, ruled: dict[str, str]) -> tuple[list[_Job], list[dict]]:
    # A task's runs to start and its runs to grade, in run order: a run with no folder, a rerun of
    # one whose last attempt has no outcome, and a grade of one whose last attempt has one.
    jobs, ungraded = [], []
    for rep in range(1, REPS + 1):
        for variant in VARIANTS:
            attempts = found.get((iid, variant, rep), [])
            last = attempts[-1] if attempts else None
            if last is None:
                jobs.append(_Job(variant, rep, 1, None))
            elif not _outcome(last, ruled):
                jobs.append(_Job(variant, rep, last["round2"]["attempt"] + 1, last))
            elif last["grade"] is None:
                ungraded.append(last)
    return jobs, ungraded


def _grade(manifests: list[dict]) -> None:
    # Each run on round 2's rows, 2 at a time; the first failure raises once all have ended.
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(
                grader.grade_run,
                llm.RUNS_ROOT / m["run_id"],
                harness_rows=HARNESS_ROWS,
                pinned_rows=PINNED_ROWS,
                images_file=IMAGES,
                raw=HARNESS_DIR / "grades" / m["run_id"],
            )
            for m in manifests
        ]
    for future in futures:
        future.result()


def _pull(record: dict, wait: Callable[[float], None]) -> None:
    # Makes the gold-checked image of `record` local under its name. A missing one is pulled by
    # its recorded digest and tagged with the name, which the agent's container and the harness
    # start from.
    name = record["image"]
    if runner._image_matches(name, record):
        return
    if runner.local_image(name) is not None:
        raise RuntimeError(f"the local {name} is not the gold-checked {record['id']}")
    need = runner.MIN_FREE_GB + record["size_bytes"] / 1e9
    if (free := runner.free_gb()) < need:
        raise RuntimeError(f"low disk: {free:.1f} GB free, below {need:.1f} GB for {name}")
    digest = record["repo_digests"][0]
    log.info("pull", extra={"image": digest})
    _docker_pull(digest, wait)
    runner._docker("tag", digest, name)
    if not runner._image_matches(name, record):
        raise RuntimeError(f"{digest} is not the gold-checked {record['id']} once pulled")


def _docker_pull(ref: str, wait: Callable[[float], None]) -> None:
    for attempt in range(1, PULL_TRIES + 1):
        try:
            runner._docker("pull", ref, timeout=grader.PULL_TIMEOUT_S)
            return
        except subprocess.CalledProcessError as err:
            said = f"{err.stdout or ''}{err.stderr or ''}".lower()
            if attempt == PULL_TRIES or not any(s in said for s in RATE_LIMITED):
                raise RuntimeError(f"docker pull {ref} failed") from err
        except subprocess.TimeoutExpired as err:
            raise RuntimeError(f"docker pull {ref} took over {grader.PULL_TIMEOUT_S} s") from err
        log.info("pull rate-limited", extra={"image": ref, "wait_s": PULL_WAIT_S})
        wait(PULL_WAIT_S)


def _remove(name: str, image_id: str, sleep: Callable[[float], None]) -> None:
    # Removes a task's image once no container uses it (CONTAINER_WAIT_S); a layer another image
    # shares stays. A store that still keeps it under its digest once the name is gone gets it
    # removed by id.
    for _ in range(CONTAINER_WAIT_S // 2):
        if not runner._docker("ps", "-a", "-q", "--filter", f"ancestor={name}").strip():
            break
        sleep(2)
    else:
        raise RuntimeError(f"containers of {name} still exist after {CONTAINER_WAIT_S} s")
    runner._docker("rmi", name)
    if _exists(image_id):
        runner._docker("rmi", image_id)
    if runner.local_image(name) is not None or _exists(image_id):
        raise RuntimeError(f"{name} is still local after docker rmi")


def _exists(ref: str) -> bool:
    try:
        runner._docker("image", "inspect", ref)
    except subprocess.CalledProcessError:
        return False
    return True


def _pause(seconds: float) -> None:
    # A wait that no stop shortens: a task's containers going away before its image does.
    time.sleep(seconds)


def _wait(seconds: float) -> None:
    # A rate-limit wait in the run loop: a stop requested meanwhile ends it.
    end = time.monotonic() + seconds
    while (left := end - time.monotonic()) > 0:
        if (reason := agent_model.stop_reason()) is not None:
            raise RuntimeError(f"stopped ({reason}) while waiting for Docker Hub")
        agent_model.STOP.wait(min(1.0, left))


def _step(reason: str, fn: Callable[..., Any], *args: Any) -> Any:
    # A step of a task's turn whose failure stops the round with `reason`.
    try:
        return fn(*args)
    except Exception:
        agent_model.request_stop(reason)
        raise


def _agent_image(iid: str) -> str:
    # The name mini-swe-agent starts a task's container from.
    return get_swebench_docker_image_name({"instance_id": iid})


def _round_dir() -> Path:
    # The round's own files: the hours ledger (committed) and mini-swe-agent's log (ignored).
    return llm.RUNS_ROOT / "round2"


def _boot() -> tuple[str, datetime]:
    # The host's boot: the kernel's id for it, the same all boot long (random(4)), and its time,
    # /proc/stat's btime in seconds since the epoch (proc(5)), which a clock step may move.
    boot_id = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="utf-8").strip()
    for line in Path("/proc/stat").read_text(encoding="utf-8").splitlines():
        if line.startswith("btime "):
            return boot_id, datetime.fromtimestamp(int(line.split()[1]), UTC)
    raise RuntimeError("/proc/stat has no btime")


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _now() -> datetime:
    return datetime.now(UTC)


def _iso(at: datetime) -> str:
    return at.isoformat(timespec="seconds")


if __name__ == "__main__":
    raise SystemExit(main())
