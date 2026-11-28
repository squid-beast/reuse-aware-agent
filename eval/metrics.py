"""Per-task metrics from a run folder, and the rows they add to results/runs.csv and reuse.csv.

Run folder layout (PR 7 writes it):

- `run_dir/calls.jsonl`: one row per completed model call, cache hits included, as
  `integrations.llm.complete` writes it (PR 2): task_id, step, started_at, latency_ms, tokens_in,
  tokens_out, cost_usd, cached, model.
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
- `run_dir/grades/`: the harness's run report, copied there. `make_run_report` (SWE-bench v5.0.1,
  swebench/harness/reporting.py lines 140-176; the same id lists at v4.1.0) writes it as
  `<model_name_or_path with / as __>.<run_id>.json` with the lists resolved_ids, unresolved_ids,
  error_ids, empty_patch_ids, completed_ids, incomplete_ids and submitted_ids.
"""

import ast
import csv
import json
import math
import posixpath
import re
import statistics
import sys
from datetime import datetime, timedelta
from importlib.util import decode_source
from pathlib import Path
from typing import Any

from eval.cost import api_calls, instance_cost
from eval.duplicates import near_duplicates
from eval.golden_reuse import (
    _COMMIT,
    _PARSE_ERRORS,
    GitError,
    PatchError,
    _fetch_missing,
    _functions,
    _git,
    golden_reuse,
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
# The report's id list per outcome, for a patch golden_reuse accepted.
_GRADES = (
    ("resolved", "resolved_ids"),
    ("unresolved", "unresolved_ids"),
    ("harness_error", "error_ids"),
)
# Every outcome task_metrics returns; eval.report rejects any other.
OUTCOMES = frozenset({"no_patch", "patch_error", "not_graded", *(name for name, _ in _GRADES)})
# Above this share of the calls.jsonl cost, mini-swe-agent's own count disagrees.
COST_TOLERANCE = 0.01
# Each file of a git diff starts on such a line. A hunk line starts with " ", "+", "-" or "\",
# so it is never one, however wrong the hunk's line counts are.
_FILE_DIFF = re.compile(r"^(?=diff --git )", re.MULTILINE)


def agent_patch(run_dir: Path, task_id: str) -> str:
    """Return the agent's patch for `task_id` from run_dir/preds.json, "" when there is none.

    No patch covers a task missing from the file and a null `model_patch`. Raises
    FileNotFoundError when preds.json is missing, and TypeError for a patch that is not text.
    """
    preds = json.loads((run_dir / "preds.json").read_text(encoding="utf-8"))
    patch = preds.get(task_id, {}).get("model_patch")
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
    left empty with no patch. steps is the trajectory's info.model_stats.api_calls; its
    instance_cost must be within 1 % of cost_usd.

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

    outcome is no_patch for an empty patch (reuse 0); else resolved, unresolved or harness_error
    (the report's error_ids) from the harness report in grades/ when it grades the task, even
    when the library part gave a PatchError (reuse and function counts stay empty, the error in
    `error`: the harness applies patches more laxly); else patch_error when golden_reuse raises
    PatchError on the library part, or when git does not read the patch file by file as its
    diff --git lines say; else not_graded when there is no report, with `resolved` empty, never
    false. `error` holds
    the trajectory's exit status when it is not Submitted, or "no trajectory"; then, after "; ",
    the PatchError text and "skipped N files" when golden_reuse skipped files, so the CSV shows a
    partial measure. repo_dir is written as its name and the home directory as "~".

    Raises ValueError for an empty golden set, a cost gap above 1 %, a trajectory missing
    although the task has calls or a patch, a patch with no call, more than one report in
    grades/, or a report that does not grade the patch; FileNotFoundError without calls.jsonl;
    MissingCost for a trajectory without its numbers; GitError when git fails.
    """
    if not golden:
        raise ValueError(f"{task_id}: the golden set is empty")
    report = _harness_report(run_dir)
    calls = [r for r in _read_jsonl(run_dir / "calls.jsonl") if r["task_id"] == task_id]
    cost = math.fsum(r["cost_usd"] for r in calls)
    latency = [r["latency_ms"] for r in calls]
    p50, p95 = _p50_p95(latency) if latency else (None, None)
    has_patch = bool(patch.strip())

    traj = run_dir / task_id / f"{task_id}.traj.json"
    if traj.exists():
        steps = api_calls(traj)
        traj_cost = instance_cost(traj)
        if abs(traj_cost - cost) > COST_TOLERANCE * cost:
            raise ValueError(
                f"{traj}: instance_cost {traj_cost} differs from the {cost} of the task's "
                f"calls.jsonl rows by more than {COST_TOLERANCE * 100:g} %"
            )
        info = json.loads(traj.read_text(encoding="utf-8"))["info"]
        status, detail = info["exit_status"], info.get("exception_str")
        if status == "Submitted":
            error = ""
        else:
            # A crash adds the exception's text (process_instance, swebench.py lines 157-160).
            error = _one_line(f"{status}: {detail}" if detail else str(status))
    elif calls or has_patch:
        raise ValueError(f"{task_id}: no trajectory, yet {len(calls)} calls or a patch")
    else:
        steps, error = None, "no trajectory"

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
            # The exit status stays, first: a patch that fails here may come from a crashed run.
            error = _one_line("; ".join(filter(None, [error, f"PatchError: {err}"])))
    if result is not None:
        if result.skipped:
            _log(task_id=task_id, skipped=result.skipped)
            # The CSV must show that the measure is partial.
            error = "; ".join(filter(None, [error, f"skipped {len(result.skipped)} files"]))
        hits = len(result.reuse & golden)
        recall = hits / len(golden)
        if strict_size:
            strict = len(result.reuse_strict & golden_strict) / strict_size
        new, near = _new_and_near(repo_dir, base_commit, library, task_id)

    resolved = None if report is None else task_id in report["resolved_ids"]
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
    elif patch_error is not None:
        outcome = "patch_error"
    elif report is None:
        outcome = "not_graded"
    else:
        raise ValueError(f"the harness report in {run_dir / 'grades'} does not grade {task_id}")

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
        # runs.csv is committed: a repo path or home directory would name the machine and user.
        "error": error.replace(str(repo_dir), repo_dir.name).replace(str(Path.home()), "~"),
        "golden_size": len(golden),
        "reuse_hits": hits,
        "reuse_recall": recall,
        "golden_strict_size": strict_size,
        "reuse_recall_strict": strict,
        "new_functions": new,
        "near_duplicates": near,
    }


def append_rows(results_dir: Path, run: dict[str, str], tasks: list[dict[str, Any]]) -> None:
    """Append one row per task to results_dir/runs.csv and results_dir/reuse.csv.

    `run` holds the run-level columns (RUN_FIELDS: run_id, started_at_utc, git_commit, poc,
    variant, model) and each of `tasks` a task_metrics dict. Each file keeps its header's
    columns in order; None is written as an empty cell. Raises KeyError for a missing column
    and ValueError, before writing anything, when a file's header is not RUNS_COLUMNS or
    REUSE_COLUMNS, or when a (run_id, task_id) is already in a file or twice in `tasks`.
    """
    files = {results_dir / "runs.csv": RUNS_COLUMNS, results_dir / "reuse.csv": REUSE_COLUMNS}
    merged = [{**run, **t} for t in tasks]
    rows = {path: [{c: m[c] for c in cols} for m in merged] for path, cols in files.items()}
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
    for path, cols in files.items():
        with path.open("a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=cols, lineterminator="\n").writerows(rows[path])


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
    if not _COMMIT.fullmatch(base_commit):
        raise ValueError(f"base_commit is not 40 lowercase hex digits: {base_commit!r}")
    _fetch_missing(repo_dir, base_commit)
    try:
        # --whitespace=nowarn: with apply.whitespace=error in the git config, git fails a patch
        # that adds trailing whitespace.
        out = _git("apply", "--whitespace=nowarn", "--numstat", "-z", cwd=repo_dir, stdin=patch)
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
    listed = _git(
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


def _new_and_near(repo_dir: Path, base_commit: str, patch: str, task_id: str) -> tuple[int, int]:
    # (new functions, those flagged as near-duplicates), both by (path, qualname).
    with worktree(repo_dir, base_commit) as tree_dir:
        before = _sources(tree_dir, task_id, "at base_commit")
        # --index: git ls-files then lists the files the patch adds. golden_reuse has already
        # checked that the patch applies, so a failure here is the machine's: a GitError.
        _git("apply", "--index", "--whitespace=nowarn", cwd=tree_dir, stdin=patch)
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
    pairs = near_duplicates(new, pool) if new else []
    return len(added), len({new_id.rpartition("#")[0] for new_id, _, _ in pairs})


def _sources(tree_dir: Path, task_id: str, stage: str) -> dict[tuple[str, str], list[str]]:
    # Source of each function and method in the indexed .py files, per (path, qualname). A
    # qualname defined twice (a property's getter and setter) keeps both, in source order.
    # ponytail: parses every indexed file twice per task; re-parse only the files the patch
    # touched if metrics get slow.
    root = tree_dir.resolve()
    listed = _git("ls-files", "-z", cwd=root).split("\0")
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
        except _PARSE_ERRORS as err:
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
        for func in _functions(tree, path):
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


def _log(**fields: Any) -> None:
    print(json.dumps(fields, sort_keys=True), file=sys.stderr, flush=True)
