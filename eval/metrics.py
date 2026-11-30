"""Per-task metrics from a run folder, and the rows they add to results/runs.csv and reuse.csv.

Run folder layout (PR 7 writes it: integrations/runner.py, then make grade):

- `run_dir/manifest.json`: the runner's record of the run: the RUN_FIELDS of its rows, its status
  (final when every task ran and no stop interrupted one), its instances in task order, the
  sha256 of each task's entry, of the model path's code, of its config and of its dataset, the
  package versions, images, limits and workers it ran with, rerun_of, and the grader's grade
  record, whose `report` names the one report in grades/ (main).
- `run_dir/calls.jsonl`: one row per completed model call, as `integrations.llm.complete`
  writes it (PR 2): task_id, step, started_at, latency_ms, tokens_in, tokens_out, cost_usd,
  cached, model. A row served from the response cache (`cached: true`) makes task_metrics
  raise: experiment runs leave the cache off.
- `run_dir/preds.json`: `{instance_id: {"model_name_or_path", "instance_id", "model_patch"}}`, as
  mini-swe-agent 2.4.6 writes it (`update_preds_file`, src/minisweagent/run/benchmarks/swebench.py
  lines 97-108, called for every instance at line 176, with "" when the agent fails). The patch
  is whatever the agent prints after the submit line (environments/docker.py lines 140-151):
  its SWE-bench config asks for `git diff -- <source files> > patch.txt` with no test,
  reproduction script, helper or binary file (config/benchmarks/swebench.yaml lines 77-101),
  but nothing checks that.
- `run_dir/<iid>/<iid>.traj.json`: the trajectory (same file, lines 130 and 163-174; saved only
  when the agent was created). `DefaultAgent.serialize` (src/minisweagent/agents/default.py lines
  159-180) writes info.model_stats.instance_cost and api_calls, info.exit_status ("Submitted"
  when the agent submitted) and info.submission. A step is one model query: the step limit is
  checked against api_calls (lines 132 and 148).
- `run_dir/grades/`: the harness's run report, which make grade has it write there
  (`--report-dir`). `make_run_report` (swebench 5.0.2, swebench/harness/reporting.py lines
  140-176) names it `<model_name_or_path with / as __>.<grade id>.json`, with the lists
  resolved_ids, unresolved_ids, error_ids, empty_patch_ids, completed_ids, incomplete_ids,
  submitted_ids, infra_failure_ids and ambiguous_failure_ids; the grader keeps no report with an
  infrastructure failure.
"""

import argparse
import ast
import csv
import fcntl
import hashlib
import json
import math
import os
import posixpath
import re
import statistics
import sys
import tempfile
from collections import Counter
from datetime import datetime, timedelta
from importlib.util import decode_source
from pathlib import Path
from typing import Any

from eval.cost import api_calls, instance_cost
from eval.duplicates import near_duplicates
from eval.golden_reuse import (
    COMMIT_ID,
    PARSE_ERRORS,
    GitError,
    PatchError,
    added_lines,
    ensure_clone,
    fetch_missing,
    functions,
    git,
    golden_reuse,
    removed_lines,
    worktree,
)
from index.build_index import indexed

RUN_FIELDS = ("run_id", "started_at_utc", "git_commit", "poc", "variant", "model")
RUNS_COLUMNS = (
    *RUN_FIELDS,
    "task_id",
    "outcome",
    "resolve_time_s",
    "steps",
    "llm_calls",
    "tokens_in",
    "tokens_out",
    "cost_usd",
    "latency_p50_ms",
    "latency_p95_ms",
    "error",
)
REUSE_COLUMNS = (
    "run_id",
    "task_id",
    "variant",
    "golden_size",
    "reuse_hits",
    "reuse_recall",
    "golden_strict_size",
    "reuse_recall_strict",
    "new_functions",
    "near_duplicates",
)
# The report's id list per outcome. A grade decides the outcome of a patch even when our check
# rejected it (task_metrics).
_GRADES = (
    ("resolved", "resolved_ids"),
    ("unresolved", "unresolved_ids"),
    ("harness_error", "error_ids"),
)
# Every outcome task_metrics returns; eval.report rejects any other.
OUTCOMES = frozenset({"no_patch", "patch_error", "not_graded", *(name for name, _ in _GRADES)})
# The exit statuses with which mini-swe-agent 2.4.6 ends a run itself
# (src/minisweagent/agents/default.py): Submitted, which the environment raises on the submit
# line (environments/docker.py lines 140-151); LimitsExceeded and its subclass TimeExceeded,
# the step, cost and wall-clock limits (lines 130-147); RepeatedFormatError, after too many
# malformed replies in a row (lines 100-112). Any other exception ends the run with its class
# name as the status (lines 117-119 and 74-86; process_instance, run/benchmarks/swebench.py
# lines 157-160): one the adapter raises, or a failure to start the environment. A command that
# fails inside a running container is not one: it comes back to the model as an observation
# (environments/docker.py lines 126-136), so such a run still ends with an agent outcome.
AGENT_OUTCOMES = frozenset({"Submitted", "LimitsExceeded", "TimeExceeded", "RepeatedFormatError"})
# Above this share of the calls.jsonl cost, mini-swe-agent's own count disagrees.
COST_TOLERANCE = 0.01
# Each file of a git diff starts on such a line. A hunk line starts with " ", "+", "-" or "\",
# so it is never one, however wrong the hunk's line counts are.
_FILE_DIFF = re.compile(r"^(?=diff --git )", re.MULTILINE)


def agent_patch(run_dir: Path, task_id: str) -> str:
    """Return the agent's patch for `task_id` from run_dir/preds.json, "" when there is none.

    A null `model_patch` is no patch. Raises KeyError for a task missing from the file:
    mini-swe-agent writes an entry for every task it processes, so that task never ran.
    Raises FileNotFoundError when preds.json is missing, and TypeError for a patch that is not
    text.
    """
    preds = json.loads((run_dir / "preds.json").read_text(encoding="utf-8"))
    if task_id not in preds:
        raise KeyError(f"{run_dir / 'preds.json'} has no entry for {task_id}: it never ran")
    patch = preds[task_id].get("model_patch")
    if patch is None:
        return ""
    if not isinstance(patch, str):
        raise TypeError(f"{run_dir / 'preds.json'}: model_patch of {task_id} is not text")
    return patch


def task_metrics(
    run_dir: Path,
    golden: set[str],
    patch: str,
    *,
    task_id: str,
    golden_strict: set[str],
    repo_dir: Path,
    base_commit: str,
) -> dict[str, Any]:
    """Return the metrics of task `task_id` in the run folder `run_dir`, None for an empty cell.

    The keys are the runs.csv columns from task_id to error, the reuse.csv columns from
    golden_size on, and `resolved`. `patch` is the agent's patch (agent_patch); `golden` and
    `golden_strict` are the task's audited sets, `repo_dir` a clone with `base_commit`.

    From the task's calls.jsonl rows: llm_calls, tokens_in, tokens_out, cost_usd, the p50 and p95
    of latency_ms, and resolve_time_s, from the start of the first call to the end of the last,
    left empty with no patch. steps is the trajectory's info.model_stats.api_calls, which must
    equal the number of the task's calls.jsonl rows, one per model call; its instance_cost must be
    within 1 % of cost_usd. The trajectory's exit status must be one of
    AGENT_OUTCOMES, the ways the agent ends a run itself: any other names an exception of the
    adapter or the environment (a spend cap hit, an unpriced call, retries used up), which
    says nothing of the agent, so the task must be rerun.

    Reuse and functions are measured on the patch's library part: the diffs of the .py files
    that `index.build_index.indexed` keeps and that existed at base_commit or are new in a
    package folder (one with an __init__.py at base_commit). A human patch has no tests, which
    SWE-bench ships apart (test_patch), and no reproduction script, file such a script wrote or
    tool made for the task, which are no part of a fix. The agent's reuse is
    golden_reuse(repo_dir, base_commit, library part), so it shares every filter with the
    golden sets: reuse_recall = |reuse & golden| / |golden| and reuse_recall_strict =
    |reuse_strict & golden_strict| / |golden_strict|, empty when golden_strict is empty; a patch
    with no library part reuses nothing. new_functions counts the (path, qualname) of indexed
    files that exist only after the library part; near_duplicates counts those that
    `near_duplicates` pairs with a base_commit function of those files that it leaves as it was.

    outcome is no_patch for an empty patch (reuse 0; resolved False under a report); else
    resolved, unresolved or harness_error
    (the report's error_ids) from the harness report in grades/ when it grades the task, even
    when the library part gave a PatchError (reuse and function counts stay empty, the error in
    `error`: the harness applies patches more laxly); else patch_error when golden_reuse raises
    PatchError on the library part, or when git does not read the patch file by file as its
    diff --git lines say, and there is no report; else not_graded, with `resolved` empty, never
    false. `error` holds the exit status when it is not Submitted; then, after "; ", the
    PatchError text; "skipped N files" when golden_reuse could not read N files the library part
    changes, at base_commit or after it; "near-duplicates skipped N functions" when
    near_duplicates could not normalize N of the functions compared (nested past the recursion
    limit, or an f-string Python 3.11 cannot unparse); and "N unpriced attempts" when unpriced.jsonl
    holds N attempts of the task that may have been billed without a price, as cost_usd counts
    priced calls only. So the CSV shows a partial measure. In `error`, repo_dir is written as its
    name, a temporary worktree as "<worktree>" and the home directory as "~".

    Raises ValueError for an empty golden set, a calls.jsonl row served from the response
    cache (experiment runs leave it off) or without a finite cost_usd >= 0, no trajectory (the
    agent never started, or the trajectories, which are not committed, were not copied here),
    an exit status that is not an agent outcome, a Submitted trajectory whose submission is not
    `patch`, a number of calls.jsonl rows other than the trajectory's model calls (the folder
    holds another attempt too), a cost gap above 1 %, a patch with no call, a report that
    resolves a task with no patch, more than one report in grades/, or a report that does not
    grade the patch; FileNotFoundError without calls.jsonl; MissingCost for a trajectory without
    its numbers; GitError when git fails. A refused run is rerun in a new run folder, but a
    report that leaves a task out calls for grading again, not a paid rerun, and a calls.jsonl
    row without a finite cost must be put right first, as spent_usd refuses every later call.
    """
    if not golden:
        raise ValueError(f"{task_id}: the golden set is empty")
    report = _harness_report(run_dir)
    calls = [r for r in _read_jsonl(run_dir / "calls.jsonl") if r["task_id"] == task_id]
    if cached := [r["step"] for r in calls if r["cached"]]:
        raise ValueError(
            f"{task_id}: calls.jsonl steps {cached} came from the response cache, which "
            "experiment runs leave off (LLM_CACHE_DIR unset)"
        )
    # A cost that is not a finite number >= 0 would slip past the 1 % check below, as every
    # comparison with NaN is false; spent_usd refuses the same rows.
    if bad := [r["step"] for r in calls if not _is_cost(r["cost_usd"])]:
        raise ValueError(f"{task_id}: calls.jsonl steps {bad} have no finite cost_usd >= 0")
    cost = math.fsum(r["cost_usd"] for r in calls)
    latency = [r["latency_ms"] for r in calls]
    p50, p95 = _p50_p95(latency) if latency else (None, None)
    has_patch = bool(patch.strip())

    traj = run_dir / task_id / f"{task_id}.traj.json"
    # process_instance saves a trajectory whenever it created the agent (swebench.py lines
    # 161-176), so a preds.json entry without one is a run that failed before the agent
    # existed: the environment did not start.
    if not traj.exists():
        raise ValueError(
            f"{task_id}: no trajectory {traj}: the agent never started, so rerun it in a new run "
            "folder; or the trajectories, which are not committed, were not copied here"
        )
    info = json.loads(traj.read_text(encoding="utf-8"))["info"]
    status = info["exit_status"]
    if status not in AGENT_OUTCOMES:
        raise ValueError(
            f"{task_id}: exit status {status!r} is no agent outcome but a failure of the run "
            f"({info.get('exception_str')}); rerun it in a new run folder"
        )
    # preds.json holds the submission (process_instance, line 176), so another patch there means
    # the two files come from different runs.
    if status == "Submitted" and (info.get("submission") or "").strip() != patch.strip():
        raise ValueError(f"{task_id}: the trajectory submitted another patch than preds.json holds")
    error = "" if status == "Submitted" else status
    steps = api_calls(traj)
    # One calls.jsonl row per model call of the run: more rows mean the folder also holds an
    # earlier attempt of the task (calls.jsonl is append-only), whose calls would mix in.
    if len(calls) != steps:
        raise ValueError(
            f"{task_id}: {len(calls)} calls.jsonl rows, but the trajectory made {steps} model "
            "calls: the run folder holds another attempt too; rerun the task in a new run folder"
        )
    traj_cost = instance_cost(traj)
    if abs(traj_cost - cost) > COST_TOLERANCE * cost:
        raise ValueError(
            f"{traj}: instance_cost {traj_cost} differs from the {cost} of the task's "
            f"calls.jsonl rows by more than {COST_TOLERANCE * 100:g} %"
        )

    resolve_time_s = None
    if has_patch:
        if not calls:
            raise ValueError(f"{task_id}: a patch, yet no calls.jsonl row")
        spans = [(datetime.fromisoformat(r["started_at"]), r["latency_ms"]) for r in calls]
        end = max(start + timedelta(milliseconds=ms) for start, ms in spans)
        resolve_time_s = (end - min(start for start, _ in spans)).total_seconds()

    strict_size = len(golden_strict)
    hits: int | None = 0
    recall: float | None = 0.0
    strict: float | None = 0.0 if strict_size else None
    new: int | None = 0
    near: int | None = 0
    patch_error = None
    result = None
    if has_patch:
        try:
            library = _library_patch(repo_dir, base_commit, patch, task_id)
            # Tests and scripts alone reuse nothing and add no function.
            result = golden_reuse(repo_dir, base_commit, library) if library else None
        except PatchError as err:
            patch_error = err
            hits = recall = strict = new = near = None
            # The exit status stays, first: a run the agent ended at a limit may leave a patch
            # it never finished.
            error = _one_line("; ".join(filter(None, [error, f"PatchError: {err}"])))
    if result is not None:
        if result.skipped:
            _log(task_id=task_id, skipped=result.skipped)
        # The CSV must show that the measure is partial: a file the library part changes that
        # golden_reuse could not read, at base_commit or after the patch, has its calls unread.
        # A file the patch leaves alone that never parsed is missing from the golden set too.
        touched = added_lines(library).keys() | removed_lines(library).keys()
        if broken := [s for s in result.skipped if any(s.startswith(f"{p} ") for p in touched)]:
            error = "; ".join(filter(None, [error, f"skipped {len(broken)} files"]))
        hits = len(result.reuse & golden)
        recall = hits / len(golden)
        if strict_size:
            strict = len(result.reuse_strict & golden_strict) / strict_size
        new, near, unwalked = _new_and_near(repo_dir, base_commit, library, task_id)
        if unwalked:
            skips = f"near-duplicates skipped {unwalked} functions"
            error = "; ".join(filter(None, [error, skips]))

    resolved = None if report is None else task_id in report["resolved_ids"]
    # SWE-bench lists an empty patch under empty_patch_ids and cannot resolve one.
    if resolved and not has_patch:
        raise ValueError(
            f"{task_id}: the harness report in {run_dir / 'grades'} resolves it, yet preds.json "
            "holds no patch: the report comes from other predictions"
        )
    # Attempts that may have been billed but have no price (integrations.llm): cost_usd counts
    # the priced calls only.
    unpriced_file = run_dir / "unpriced.jsonl"
    unpriced = (
        [r for r in _read_jsonl(unpriced_file) if r["task_id"] == task_id]
        if unpriced_file.exists()
        else []
    )
    if unpriced:
        error = "; ".join(filter(None, [error, f"{len(unpriced)} unpriced attempts"]))
    # The harness has its own, laxer patch application (--3way, --reject, patch --fuzz), so a
    # patch our strict check rejects can still be graded; its grade then wins, and the
    # PatchError stays in `error` with the reuse cells empty.
    grade = (
        None
        if report is None
        else next((name for name, ids in _GRADES if task_id in report[ids]), None)
    )
    if not has_patch:
        outcome = "no_patch"
    elif grade is not None:
        outcome = grade
    elif report is not None:
        # The harness grades every patch it is given, or lists it under error_ids: a report that
        # leaves one out comes from other predictions, or the harness never finished it.
        raise ValueError(f"the harness report in {run_dir / 'grades'} does not grade {task_id}")
    elif patch_error is not None:
        outcome = "patch_error"
    else:
        outcome = "not_graded"

    return {
        "task_id": task_id,
        "outcome": outcome,
        "resolved": resolved,
        "resolve_time_s": resolve_time_s,
        "steps": steps,
        "llm_calls": len(calls),
        "tokens_in": sum(r["tokens_in"] for r in calls),
        "tokens_out": sum(r["tokens_out"] for r in calls),
        "cost_usd": cost,
        "latency_p50_ms": p50,
        "latency_p95_ms": p95,
        "error": _scrub(error, repo_dir),
        "golden_size": len(golden),
        "reuse_hits": hits,
        "reuse_recall": recall,
        "golden_strict_size": strict_size,
        "reuse_recall_strict": strict,
        "new_functions": new,
        "near_duplicates": near,
    }


def task_sha256(task: dict[str, Any]) -> str:
    """Return the sha256 of a task's entry in a tasks file, as a run's manifest records it."""
    return hashlib.sha256(json.dumps(task, sort_keys=True).encode()).hexdigest()


def append_rows(results_dir: Path, run: dict[str, str], tasks: list[dict[str, Any]]) -> None:
    """Append one row per task to results_dir/runs.csv and results_dir/reuse.csv.

    `run` holds the run-level columns (RUN_FIELDS: run_id, started_at_utc, git_commit, poc,
    variant, model) and each of `tasks` a task_metrics dict. Each file keeps its header's
    columns in order; None is written as an empty cell. Raises KeyError for a missing column
    and ValueError, before writing anything, when a file's header is not RUNS_COLUMNS or
    REUSE_COLUMNS, or when a (run_id, task_id) is already in a file or twice in `tasks`. When a
    write fails (any exception, a Ctrl-C too), both files are cut back to their old size before
    the exception goes on. Holds an exclusive flock on runs.csv meanwhile.
    """
    files = {results_dir / "runs.csv": RUNS_COLUMNS, results_dir / "reuse.csv": REUSE_COLUMNS}
    merged = [{**run, **t} for t in tasks]
    rows = {path: [{c: m[c] for c in cols} for m in merged] for path, cols in files.items()}
    # An exclusive flock on runs.csv from the key read to the end of the append and any rollback:
    # two make eval of one run would both pass the check, or one's rollback would cut the
    # other's rows.
    with (results_dir / "runs.csv").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        seen: set[tuple[str, str]] = set()
        for path, cols in files.items():
            with path.open(newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                if tuple(reader.fieldnames or ()) != cols:
                    raise ValueError(f"{path}: the header is not {','.join(cols)}")
                seen.update((r["run_id"], r["task_id"]) for r in reader)
        keys = [(run["run_id"], t["task_id"]) for t in tasks]
        taken = sorted({k for k in keys if k in seen or keys.count(k) > 1})
        if taken:
            raise ValueError(f"(run_id, task_id) already in {results_dir} or repeated: {taken}")
        # A crash or a full disk between the two files would leave results/ half written, and every
        # later make eval of the run would refuse ("already in"): put each file back as it was.
        sizes = {path: path.stat().st_size for path in files}
        try:
            for path, cols in files.items():
                with path.open("a", newline="", encoding="utf-8") as f:
                    csv.DictWriter(f, fieldnames=cols, lineterminator="\n").writerows(rows[path])
        except BaseException:
            for path, size in sizes.items():
                os.truncate(path, size)
            raise


def main(argv: list[str] | None = None) -> None:
    """Append a final, graded run's rows to results/runs.csv and reuse.csv once, or nothing.

    `python -m eval.metrics --run-dir runs/<id>` (make eval), where the trajectories and the task
    clones are. First the run folder's manifest.json: it names the folder, is final, has the grade
    record of the one report in grades/ and reruns no other run; its instances are the tasks of
    the tasks file, in order, each entry the one it ran with (its task_sha256); it is the
    experiment of every run already in the results' runs.csv, whose manifest sits beside the
    folder (check_experiment); every calls.jsonl row is of its model. Then task_metrics for every
    task, on its clone under --repos, and one append_rows. Prints one JSON line: the run id, the
    rows appended and the count per outcome.

    Raises FileNotFoundError without a manifest (or a tasks file, runs.csv or calls.jsonl),
    KeyError for an instance the tasks file lacks, and ValueError for any other refusal, and when
    the metrics of any task raise, naming each such task; nothing is written then.
    """
    ap = argparse.ArgumentParser(
        prog="python -m eval.metrics", description="Append a final, graded run's rows, once."
    )
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--tasks", type=Path, default=Path("data/tasks.json"))
    ap.add_argument("--repos", type=Path, default=Path(".cache/repos"))
    ap.add_argument("--results", type=Path, default=Path("results"))
    args = ap.parse_args(argv)
    run_dir = args.run_dir
    path = run_dir / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"no {path}: not a run folder of integrations.runner")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    run_id = manifest["run_id"]
    if run_id != run_dir.name:
        raise ValueError(f"{path} names run {run_id!r}, not its folder {run_dir.name!r}")
    if manifest["status"] != "final":
        raise ValueError(
            f"{run_id} is {manifest['status']} ({manifest['stopped_reason']}): only a final run "
            "enters results/; rerun its unfinished tasks under a new run id"
        )
    grade, reports = manifest["grade"], sorted((run_dir / "grades").glob("*.json"))
    # task_metrics reads every report in grades/, so the one there must be the record's.
    if grade is None or reports != [run_dir / grade["report"]]:
        raise ValueError(
            f"{run_id} has no grade record of the one report in grades/ ({len(reports)} there): "
            f"make grade RUN={run_id} first"
        )
    if manifest["rerun_of"] is not None:
        raise ValueError(
            f"{run_id} reruns tasks of {manifest['rerun_of']}: merging a rerun into its run's rows "
            "is not built (owner question Q2 in docs/runbook.md)"
        )
    tasks = json.loads(args.tasks.read_text(encoding="utf-8"))["tasks"]
    by_id = {task["instance_id"]: task for task in tasks}
    instances = manifest["instances"]
    if missing := [iid for iid in instances if iid not in by_id]:
        raise KeyError(f"{args.tasks} has no task {missing}")
    # The results table sets each run's resolved share beside the others' as one experiment; a
    # planned smaller set of tasks has its own tasks file.
    if instances != [task["instance_id"] for task in tasks]:
        raise ValueError(f"{run_id} ran {instances}, not the tasks of {args.tasks} in order")
    # Scored against the entries it ran with: a changed golden set would change its reuse rows.
    recorded = manifest["task_sha256"]
    if changed := [iid for iid in instances if recorded.get(iid) != task_sha256(by_id[iid])]:
        raise ValueError(
            f"{run_id}: the entries of {changed} in {args.tasks} are not the ones it ran with"
        )
    check_experiment(manifest, run_dir.parent, args.results / "runs.csv")
    models = {row["model"] for row in _read_jsonl(run_dir / "calls.jsonl")}
    if other := sorted(models - {manifest["model"]}):
        raise ValueError(
            f"{run_id}: calls.jsonl holds calls of {other}, not only {manifest['model']}: the "
            "same model for every variant"
        )
    rows, failed = [], []
    for iid in instances:
        task = by_id[iid]
        # Every task before any write: one error names each failing task, and no part of a run
        # enters results/.
        try:
            repo_dir = ensure_clone(task["repo"], args.repos)
            patch = agent_patch(run_dir, iid)
            rows.append(
                task_metrics(
                    run_dir,
                    set(task["golden"]),
                    patch,
                    task_id=iid,
                    golden_strict=set(task["golden_strict"]),
                    repo_dir=repo_dir,
                    base_commit=task["base_commit"],
                )
            )
        except Exception as err:
            failed.append((iid, err))
    if failed:
        listed = "; ".join(f"{iid}: {type(err).__name__}: {err}" for iid, err in failed)
        raise ValueError(
            f"{run_id}: {len(failed)} of {len(instances)} tasks failed, so nothing is written: "
            f"{listed}"
        ) from failed[0][1]
    append_rows(args.results, {k: manifest[k] for k in RUN_FIELDS}, rows)
    outcomes = dict(sorted(Counter(row["outcome"] for row in rows).items()))
    print(json.dumps({"run_id": run_id, "rows_appended": len(rows), "outcomes": outcomes}))


def check_experiment(
    manifest: dict[str, Any],
    runs: Path,
    runs_csv: Path,
    grade: dict[str, Any] | None = None,
) -> None:
    """Raise ValueError, naming the run and what differs, unless `manifest` is the experiment of
    every run in `runs_csv`, read from that run's runs/<run_id>/manifest.json under `runs`.

    A results row carries only RUN_FIELDS, so the manifests show whether the runs in results/
    share one model, config, limits and versions (CLAUDE.md): the same config_sha256, limits but
    the spend cap (a budget, not a setting of the agent), versions, workers, model and
    code_sha256; for each task both list, the same image id and task_sha256, so a planned
    smaller set passes; and, when both have a grade record, its swebench, revision and
    rows_sha256. `grade` is the record a run without one will get (the same three keys): the
    runner passes it before any spend, and it stands in wherever the manifest's own `grade` is
    None. The runner calls this before a run's folder exists, and make eval before it writes a
    row. FileNotFoundError without `runs_csv`, which the repo commits; ValueError for a run
    listed there without its manifest.
    """

    def settings(m: dict[str, Any]) -> dict[str, Any]:
        limits = {k: v for k, v in m["limits"].items() if k != "spend_cap_usd"}
        return {"config_sha256": m["config_sha256"], "limits": limits} | {
            k: m[k] for k in ("versions", "workers", "model", "code_sha256")
        }

    def per_task(m: dict[str, Any]) -> dict[str, dict[str, str]]:
        images = {iid: image["id"] for iid, image in m["images"].items()}
        return {"the image": images, "the task entry": m["task_sha256"]}

    with runs_csv.open(newline="", encoding="utf-8") as f:
        listed = sorted({row["run_id"] for row in csv.DictReader(f)})
    for other_id in listed:
        path = runs / other_id / "manifest.json"
        if not path.is_file():
            raise ValueError(f"{other_id} is in {runs_csv}, but there is no {path} to compare")
        other = json.loads(path.read_text(encoding="utf-8"))
        mine, theirs = settings(manifest), settings(other)
        differ = [k for k in mine if mine[k] != theirs[k]]
        mine, theirs = per_task(manifest), per_task(other)
        differ += [
            f"{name} of {iid}"
            for name in mine
            for iid in sorted(mine[name].keys() & theirs[name].keys())
            if mine[name][iid] != theirs[name][iid]
        ]
        # A run before its grade has no record, only the one it will get; one in results/
        # always has.
        mine_grade = manifest["grade"] if manifest["grade"] is not None else grade
        if mine_grade is not None and other["grade"] is not None:
            differ += [
                f"the grade's {k}"
                for k in ("swebench", "revision", "rows_sha256")
                if mine_grade[k] != other["grade"][k]
            ]
        if differ:
            raise ValueError(
                f"{manifest['run_id']} is not the experiment of {other_id} ({path}), as they "
                f"differ in {', '.join(differ)}: every variant runs with the same model, code, "
                "config, limits, versions, images and task entries, and is graded alike"
            )


def _is_cost(value: Any) -> bool:
    # bool is an int subclass, and a flag is no cost.
    return isinstance(value, int | float) and not isinstance(value, bool) and 0 <= value < math.inf


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _p50_p95(values: list[float]) -> tuple[float, float]:
    # statistics.quantiles needs two values before Python 3.13; one value is its own p50 and p95.
    if len(values) == 1:
        return values[0], values[0]
    q = statistics.quantiles(values, n=100, method="inclusive")
    return q[49], q[94]


def _harness_report(run_dir: Path) -> dict[str, Any] | None:
    reports = sorted((run_dir / "grades").glob("*.json"))
    if len(reports) > 1:
        raise ValueError(f"more than one harness report in {run_dir / 'grades'}: {reports}")
    return json.loads(reports[0].read_text(encoding="utf-8")) if reports else None


def _library_patch(repo_dir: Path, base_commit: str, patch: str, task_id: str) -> str:
    # The library part of `patch` (see task_metrics), with each file's diff as it was.
    where = f"patch for {repo_dir} at {base_commit}"
    # golden_reuse's checks, before git sees base_commit (an option, a ref) or repo_dir.
    if not COMMIT_ID.fullmatch(base_commit):
        raise ValueError(f"base_commit is not 40 lowercase hex digits: {base_commit!r}")
    fetch_missing(repo_dir, base_commit)
    try:
        # --whitespace=nowarn: with apply.whitespace=error in the git config, git fails a patch
        # that adds trailing whitespace.
        out = git("apply", "--whitespace=nowarn", "--numstat", "-z", cwd=repo_dir, stdin=patch)
    except GitError as err:
        # A timeout (no exit status) or a signal (an OOM kill) is not the patch's fault.
        if err.returncode is None or err.returncode < 0:
            raise
        raise PatchError(f"{where} does not parse: {err}") from err
    # One record per file in patch order: added, deleted, path (before the patch if deleted).
    names = [record.split("\t", 2)[2] for record in out.split("\0") if record]
    _, *diffs = _FILE_DIFF.split(patch)
    heads = [diff.split("\n", 1)[0].removesuffix("\r") for diff in diffs]
    # Otherwise a file's diff could go out, or stay in, with its neighbour's: a diff without a
    # diff --git line, or a hunk that runs past its file.
    if len(heads) != len(names) or not all(
        head.endswith(f"/{name}") for head, name in zip(heads, names, strict=True)
    ):
        raise PatchError(f"{where}: its diff --git lines do not name the files git reads {names}")
    # Trees only, which a partial clone holds: a missing one fails rather than come one by one.
    listed = git(
        "ls-tree", "-r", "-z", "--name-only", base_commit, cwd=repo_dir, no_lazy_fetch=True
    )
    base = set(listed.split("\0"))
    keep = [_library(name, base) for name in names]
    if left_out := [name for name, k in zip(names, keep, strict=True) if not k]:
        _log(task_id=task_id, left_out=left_out)
    return "".join(diff for diff, k in zip(diffs, keep, strict=True) if k)


def _library(path: str, base: set[str]) -> bool:
    # A file the patch adds counts only in a package folder: a script at the root does not.
    init = posixpath.join(posixpath.dirname(path), "__init__.py")
    return path.endswith(".py") and indexed(path) and (path in base or init in base)


def _new_and_near(
    repo_dir: Path, base_commit: str, patch: str, task_id: str
) -> tuple[int, int, int]:
    # (new functions, those flagged as near-duplicates, both by (path, qualname); functions
    # near_duplicates could not normalize).
    with worktree(repo_dir, base_commit) as tree_dir:
        before = _sources(tree_dir, task_id, "at base_commit")
        # --index: git ls-files then lists the files the patch adds. golden_reuse has already
        # checked that the patch applies, so a failure here is the machine's: a GitError.
        git("apply", "--index", "--whitespace=nowarn", cwd=tree_dir, stdin=patch)
        after = _sources(tree_dir, task_id, "after the patch")
    added = after.keys() - before.keys()
    new = {f"{p}::{q}#{i}": src for p, q in added for i, src in enumerate(after[p, q])}
    pool = {
        f"{p}::{q}#{i}": src
        for (p, q), srcs in before.items()
        if after.get((p, q)) == srcs
        for i, src in enumerate(srcs)
    }
    # No new function, no pairs: skip normalizing every function of the pool.
    unwalked: list[str] = []
    pairs = near_duplicates(new, pool, skipped=unwalked) if new else []
    flagged = {new_id.rpartition("#")[0] for new_id, _, _ in pairs}
    return len(added), len(flagged), len(unwalked)


def _sources(tree_dir: Path, task_id: str, stage: str) -> dict[tuple[str, str], list[str]]:
    # Source of each function and method in the indexed .py files, per (path, qualname). A
    # qualname defined twice (a property's getter and setter) keeps both, in source order.
    # ponytail: parses every indexed file twice per task; re-parse only the files the patch
    # touched if metrics get slow.
    root = tree_dir.resolve()
    listed = git("ls-files", "-z", cwd=root).split("\0")
    found: dict[tuple[str, str], list[str]] = {}
    for path in sorted(p for p in listed if p.endswith(".py") and indexed(p)):
        file = root / path
        try:
            # A link, or a linked folder on the way, can lead anywhere on the machine.
            if file.is_symlink() or not file.is_file() or not file.resolve().is_relative_to(root):
                _log(task_id=task_id, path=path, stage=stage, error="not a regular file")
                continue
            # decode_source honours a PEP 263 coding line, as parsing the bytes would.
            text = decode_source(file.read_bytes())
            tree = ast.parse(text, filename=path)
            funcs = functions(tree, path)
        # The agent wrote some of these files. A coding line can name a codec that is not a
        # text encoding (LookupError), and functions() unparses each signature, which a deep
        # default argument takes past the recursion limit (RecursionError, in PARSE_ERRORS).
        except (*PARSE_ERRORS, LookupError) as err:
            _log(task_id=task_id, path=path, stage=stage, error=f"{type(err).__name__}: {err}")
            continue
        # A def is a compound statement, so no two start on the same line.
        nodes = {
            n.lineno: n
            for n in ast.walk(tree)
            if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)
        }
        # Split once per file: ast.get_source_segment splits the whole file again for each
        # function, which takes minutes on sympy's generated rule files.
        lines = text.split("\n")
        for func in funcs:
            node = nodes[func.line]
            # From the def on: only indentation comes before it, so the byte offset col_offset
            # counts characters, and a string line indented less than the def cannot stop
            # near_duplicates from dedenting a method.
            body = lines[node.lineno : node.end_lineno]
            source = "\n".join([lines[node.lineno - 1][node.col_offset :], *body])
            found.setdefault((path, func.qualname), []).append(source)
    return found


def _one_line(text: str) -> str:
    # A git error or an exception text spans lines; a CSV row should not.
    return " ".join(text.split())


def _scrub(text: str, repo_dir: Path) -> str:
    # runs.csv is committed: a repo path, a temporary worktree or the home directory would name
    # the machine and the user. The worktree goes first, as it may sit under the home; worktree()
    # makes its folder with mkdtemp, which returns the abspath of a name in gettempdir().
    tmp = re.escape(os.path.abspath(tempfile.gettempdir()))
    text = re.sub(rf"{tmp}/golden-reuse-\w+/tree", "<worktree>", text)
    # A repo_dir of "." or "/" has no name to write instead, and a bare name is already one.
    if repo_dir.name and str(repo_dir) != repo_dir.name:
        text = text.replace(str(repo_dir), repo_dir.name)
    home = str(Path.home())
    # With HOME=/ every "/" would become "~".
    return text.replace(home, "~") if len(home) > len("/") else text


def _log(**fields: Any) -> None:
    print(json.dumps(fields, sort_keys=True), file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
