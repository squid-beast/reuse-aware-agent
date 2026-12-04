import csv
import json
import math
import re
import statistics
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path

from eval import analysis, models, round2
from eval.metrics import OUTCOMES

ROOT = Path(__file__).resolve().parent.parent
STATUS_FILE = Path("reports/test-status.json")
# One status column per suite: a suite run on one machine never replaces another machine's
# results (update_status replaces a suite whole), so the x86_64 host's tests have their own.
JUNIT = {
    "unit": Path("reports/junit.xml"),
    "integration": Path("reports/junit-integration.xml"),
    "host": Path("reports/junit-host.xml"),
}
RUNS_CSV = Path("results/runs.csv")
REUSE_CSV = Path("results/reuse.csv")
NO_RUNS = "No runs yet."
RESULTS_NOTE = (
    "One row per run and variant. Reuse recall, steps and tokens are means per task; strict "
    "recall averages the tasks with a strict set; near-duplicates and cost are totals; latency "
    "is the median of the per-task p50. Means and totals skip empty cells, so the reuse columns "
    "leave out a task whose patch our check rejects, graded or not, and can cover fewer tasks "
    "than Tasks. planted-v1 runs E05's 10 tasks; oracle-v1 is exploratory, not pre-registered; "
    "baseline-v2 runs the baseline again. R01's and R02's runs are in docs/analysis.md."
)
# R01's and R02's runs check reruns, not variants: docs/analysis.md reports them.
CHECK_RUNS = ("r01-", "r02-")
RESULTS_HEADER = (
    "Run",
    "Variant",
    "Tasks",
    "Resolved %",
    "Reuse recall",
    "Strict recall",
    "Near-duplicates",
    "Steps",
    "Tokens in",
    "Tokens out",
    "Cost (USD)",
    "Latency p50 (ms)",
)
TEST_ID = re.compile(r"test_(T\d\d)(?!\d)")
NOT_RUN = "not run"
# Precedence when several results meet: one failure fails the id, else one pass passes it.
PRECEDENCE = ("fail", "pass", "skip")

# Single source for the docs/test-cases.md table and the README test table:
# (id, group, setup / input, expected behaviour, pass when).
TEST_CASES: list[tuple[str, str, str, str, str]] = [
    (
        "T01",
        "Reuse extractor",
        "Fixture repo with `utils.normalize()`; patch adds a call `normalize(x)`",
        "Golden reuse set = {normalize}",
        "Exact set match",
    ),
    (
        "T02",
        "Reuse extractor",
        'Patch calls only `len()` and `os.path.join()`; a second patch calls `", ".join(x)`, '
        '`items.append(y)`, `kwargs.get("k")`, `s.lower()`, `self.get()` and `utils.get()`, '
        "names the repo also defines",
        "Built-ins, standard library and builtin-type methods are excluded, unless called on "
        "`self`, `cls`, `super()` or a repo import",
        "Reuse set empty for the first patch; {get} for the second",
    ),
    (
        "T03",
        "Reuse extractor",
        "Patch defines `helper()` and calls it",
        "`helper` counts as a new function, not reuse",
        "Reuse set empty; new functions = 1",
    ),
    (
        "T04",
        "Indexer",
        "Package file with 2 functions and 1 class method, plus `tests/test_x.py` and an "
        "`__init__` method",
        "3 entries, each with file, line, qualname and signature; test code and dunder methods "
        "left out",
        "Count = 3; file, qualname and signature non-empty, line > 0",
    ),
    (
        "T05",
        "Retriever",
        'Issue text "strip and lowercase whitespace"; fixture has `normalize_whitespace`',
        "The obvious helper ranks first",
        "Rank 1",
    ),
    (
        "T06",
        "Dataset writer",
        "One original task record",
        "Only `problem_statement` changes, by an appended block",
        "Every other field byte-equal",
    ),
    (
        "T07",
        "Duplicate detector",
        "A renamed copy of a function; copies of getters under 3 statements; an unrelated one",
        "The renamed copy is flagged; the getters and the unrelated function are not",
        "1 flag, 0 false flags",
    ),
    (
        "T08",
        "Cost reader",
        "`.traj.json` with cost and calls, or one missing, non-numeric, NaN, infinite, negative",
        "Reads the value; any bad value raises an error",
        "Never returns 0 silently",
    ),
    (
        "T09",
        "Semgrep wrapper",
        "Semgrep JSON with findings, a clean one, and scan errors or no `errors` key",
        "Counts per severity; a scan error at any level but info, or a missing key, raises",
        "Exact counts, no silent 0",
    ),
    (
        "T10",
        "Env check",
        "`ANTHROPIC_API_KEY` empty, `MODEL` absent, `SPEND_CAP_USD` whitespace only; one key set",
        "The run stops at start",
        "`MissingEnv` names every missing, empty or whitespace-only key; set keys pass",
    ),
    (
        "T11",
        "LLM adapter",
        "Fake model calls with known usage and cost",
        "Every call records timing, tokens and cost",
        "One log row per call with latency, tokens in and out, and cost",
    ),
    (
        "T12",
        "LLM adapter",
        "A fake model call that always fails (two timeouts, then a server error); each "
        "retryable error once; rejections with and without `Retry-After`; a spend cap with room "
        "for one attempt",
        "Retries stop at the cap",
        "At most 3 attempts, then the error is raised; waits of 2 s and 4 s after a timeout, "
        "dropped connection (also an httpx `ReadError` or `RemoteProtocolError` behind a server "
        "error) or Cloudflare 520, 522 or 524 (`APIError`), else 30 s and 90 s or a "
        "longer `Retry-After` up to 300 s; each of those three adds its worst case to "
        "`unpriced.jsonl`, a rate limit nothing; a retry past `SPEND_CAP_USD` is refused",
    ),
    (
        "T13",
        "LLM adapter",
        "Earlier `runs/**/calls.jsonl` costs close to `SPEND_CAP_USD`, also beside a nested run "
        "folder; a run folder outside `runs/`; a linked or unreadable folder under it",
        "The spend cap counts every run",
        "A call whose worst-case cost would pass the cap is refused before the model is called; "
        "a run folder outside `runs/` is refused; a bad cost or estimate row, a linked folder or "
        "one that cannot be read raises",
    ),
    (
        "T14",
        "LLM adapter",
        "`LLM_CACHE_DIR` set; the same request twice",
        "The second call is served from the cache",
        "The model is called once",
    ),
    (
        "T15",
        "LLM adapter",
        "A response without token usage",
        "Missing usage stops the call",
        "Error raised; tokens never recorded as 0; the call's worst case goes to "
        "`unpriced.jsonl` and the next cap check counts it",
    ),
    (
        "T16",
        "LLM adapter",
        "A call whose cost LiteLLM cannot work out",
        "Unknown cost stops the call",
        "Error raised; cost never recorded as 0; an answered call's worst case goes to "
        "`unpriced.jsonl` and the next cap check counts it",
    ),
    (
        "T17",
        "Report",
        "Fixture repo with marked README and test-case files and junit files",
        "`make report` fills the blocks offline; a second run changes nothing",
        "Expected rows; text outside the markers kept; identical bytes; no junit times",
    ),
    (
        "T18",
        "Report",
        "A 2-row sample `results/runs.csv`",
        "`make report` on a 2-row sample `runs.csv` produces the expected results table",
        "Table equals the expected one",
    ),
    (
        "T19",
        "Agent model",
        "mini-swe-agent's agent loop with the repo model class, a fake model call (one reply "
        "without a tool call) and a fake environment; the module imported in a clean subprocess",
        "Every model call goes through the adapter, with the bash tool",
        "`api_calls` equals the task's `calls.jsonl` rows and `instance_cost` their cost; "
        "messages reach the call without `extra`, the last one cache-marked; a stop or the spend "
        "cap ends the task with a status that is no agent outcome; the cap, an adapter fault, "
        "a provider error after the retries and a refused key, account or model (raised once, "
        "no retry) request a stop; dropped keys raise; the config folder is set before "
        "mini-swe-agent loads",
    ),
    (
        "T20",
        "LLM adapter",
        "Calls with and without tools; a cap between their worst cases; tools with the cache on; "
        "spend files read and written",
        "Tools reach the call and the cap; the lock guards the spend files",
        "Only a call with tools passes them; the schema counts in the worst case; ValueError with "
        "the cache; every append and spend read holds the lock",
    ),
    (
        "T21",
        "Run config",
        "`config/mini.yaml` and broken copies of it",
        "Only keys mini-swe-agent reads; no sampling parameter, secret or mount",
        "The file passes; only the listed keys differ from upstream's file and the templates are "
        "equal; each broken copy raises",
    ),
    (
        "T22",
        "Runner",
        "A temporary checkout, a fake task process with the real model class, a signal mid-run "
        "or after the last call, a spend-cap hit, a provider outage, a changed image, low disk, a "
        "failing, exiting or never-started task, a held lock, a crashed run, runs in `results/`",
        "Unsafe starts are refused; a stop is ordered and booked",
        "No run folder after a refusal, another experiment than a run in `results/` (settings, "
        "lock and the grade to come included), another key in `.env` or a base URL included; "
        "queued tasks never start, running ones end `Stopped`, every call has its row; the "
        "signal handler takes no lock; a failure inside the batch, a dead container or an outage "
        "included, refuses the next task and names its stop reason; a late signal leaves the run "
        "final, whatever a task ended with that requests no stop; a rerun takes only marked "
        "tasks, a crashed run's unfinished ones too, and none another rerun already has; the "
        "manifest lists every task",
    ),
    (
        "T23",
        "Grader",
        "A final run folder, a fake harness, harness rows with a changed column, reports with "
        "failures",
        "Grading uses the pinned harness rows and a minimal environment",
        "The exact command and environment without the key; a run that is not final, a changed "
        "row or rows file, a used grade id, a second report, an infra failure, a task in the "
        "wrong list for its patch or a harness error the patch does not explain raises; "
        "`grades/` keeps one clean report; a record whose report is gone is graded again",
    ),
    (
        "T24",
        "Images",
        "Canned `docker` output; gold reports with a resolved, an unresolved and an infra-failed "
        "task, a gold patch that does not apply and an empty one",
        "Images are fixed by id and gold-checked",
        "Names match the harness convention; an absent image is told apart from a Docker "
        "failure; `data/images.json` records id, digests, size and every verdict; a task without "
        "a resolved gold patch, a missing or changed image, or a harness image other than the "
        "agent's, is refused",
    ),
    (
        "T25",
        "Eval",
        "A graded fixture run folder; stopped, ungraded, rerun, subset and mismatched manifests; "
        "a changed task entry; a planned subset",
        "`make eval` appends a graded run's rows once, beside runs of the same experiment only",
        "One row per task with the manifest's run fields; any refusal, or a failed write, leaves "
        "both CSVs as they were; two evals at once append once (a lock on runs.csv); a planned "
        "subset with its own tasks file passes",
    ),
    (
        "T26",
        "Host",
        "`make test-host` on the x86_64 host after `make check-images` (integration)",
        "Agent and harness see the same pinned images, and no host credentials",
        "Every `data/images.json` entry is the local image under both spellings, with its id and "
        "digests; `--pull=never` leaves an absent image absent; a task container gets no "
        "instance-profile credentials from the metadata service",
    ),
    (
        "T27",
        "Smoke",
        "`make test-host` after `make smoke` and `make grade RUN=smoke-v1` (integration)",
        "The first paid run reconciles",
        "One final, graded task with a tool call and cache reads after step 1; its eval into a "
        "temporary folder passes (rows equal `api_calls`, cost within 1 %); `results/` unchanged",
    ),
    (
        "T28",
        "List uptake",
        "A fixture repo, a final run folder with a patch that calls a golden and a planted listed "
        "function and a task with no patch, a baseline run, blocks, stopped and mismatched runs",
        "`make lists` reads which listed functions each patch calls, as reuse recall does",
        "Exact rows per run, list and task (listed, golden, called, planted, planted called); a "
        "baseline row only for the tasks the list covers; a group written again is replaced; a "
        "PatchError is named; a run that is not final, a baseline without a list, another list "
        "or a changed task entry raises",
    ),
    (
        "T29",
        "Planted list",
        "A fixture index with similarity scores and a human patch; a planted block of fewer tasks "
        "than the task file; the committed `data/blocks/planted.json`",
        "E05's 2 planted functions do not fit the task",
        "Drawn with a fixed seed from the bottom similarity decile: a name defined once, outside "
        "the golden set, never in the human patch, in a file it does not edit; fewer than 2 such "
        "functions raises; the first 10 tasks keep the embedding top 3; the planted dataset holds "
        "only its tasks",
    ),
    (
        "T30",
        "Oracle list",
        "A fixture index with scores, a golden name defined twice and one not indexed; the "
        "committed `data/blocks/oracle.json`",
        "The list holds the audited golden functions, filled from the embedding list",
        "One definition per golden name (in a file the human patch edits, else the most similar); "
        "at most 5; the rest from the embedding list; ordered by similarity; an unindexed name is "
        "returned, and a listed function the index lacks raises",
    ),
    (
        "T31",
        "Scope recall",
        "A fixture repo; patches that keep a golden call on an unchanged line of the function "
        "they edit, rename a function, call one on an added line outside any function, call a "
        "method through an attribute its class binds to it, and one git cannot apply; run "
        "folders with them",
        "`make scope` reads calls anywhere in the functions a patch edits, aliases resolved, with "
        "reuse recall's filters",
        "Exact golden names per patch; a function the patch leaves alone adds none; a PatchError "
        "keeps the row's cells empty and names it; a run that is not final or a changed task "
        "entry raises; E14 passes only when every run's tasks have a row",
    ),
    (
        "T32",
        "Round 2 task pool",
        "A fixture repo of five tasks and an audit; a fixture tree whose functions are called "
        "through self, a class name, a nested scope and names defined once or twice; the "
        "committed `data/round2/` files",
        "`make round2-pool` keeps every task whose audited golden set is not empty, in seed "
        "order; `make round2-blocks` adds the v1 embedding list and one usage example per "
        "listed function",
        "Every such task, in seed order, written only when the walk ends and the audit lists "
        "every one; the list as `make blocks` builds it; examples as the rule picks them, none "
        "when no call fits; round 2's audit keeps v1's entries as they are; the first 30 "
        "candidates are `data/tasks.json`'s and keep their v1 lists",
    ),
    (
        "T33",
        "Round 2 variants",
        "Pinned rows and blocks of two tasks, with a one-line and a multi-line call; blocks in "
        "another order or naming another function; `config/mini.yaml`",
        "`make round2-datasets` writes the four variants from the committed blocks with no "
        "model; only the issue's block and search-r2's environment differ",
        "Each row is its pinned row with the variant's block (v1's list for embeddings-r2, each "
        "call below its function, one sentence naming `find_existing`); blocks that do not fit "
        "raise before anything is written; only search-r2's config names another environment",
    ),
    (
        "T34",
        "find_existing",
        "Commands with words, quotes, pipes, `;`, `&&`, substitutions and line breaks; "
        "mini-swe-agent's environment builder with no container; a fixture repo with cached "
        "vectors, missing ones and a list it does not give back",
        "The runner answers `find_existing <words>` from the task's index; it never reaches a "
        "shell",
        "The top 5 in the list's format, or the usage with code 2; every other command goes to "
        "the container; no container without the task's index; only the query is encoded; a "
        "missing vector or another list raises",
    ),
    (
        "T35",
        "Round 2 runner",
        "A checkout of three candidates after the gold check, fakes for Docker, the harness and "
        "the model; a provider error and the owner's ruling of it, a spend cap, a signal, a "
        "crashed run, a failed grade and index, a container slow to go, recorded hours, a "
        "rate-limited and a failed pull, changed settings, datasets, tasks, rulings and code",
        "Task by task, a task's 12 runs before the next, each graded; a stop leaves the task "
        "not covered; a new start goes on and reruns only runs without an outcome",
        "Every run final and graded on round 2's rows; the image pulled by digest and removed "
        "once no container uses it, unless kept; the index only while the task runs; a task "
        "left to grade passes the spend cap; the stops spend_cap, ec2_hours (with the longest "
        "task recorded), not_covered, grade, index, image and a signal's; a ruled run counts; "
        "each unsafe start raises before any run",
    ),
    (
        "T36",
        "Round 2 gold check",
        "Three candidates, one unresolved, one image local already; a harness that fails a "
        "batch; an image a killed check left; a record of other rows; a rate-limited pull",
        "`make round2-gold` checks the candidates in batches that fit the disk and writes the "
        "tasks file",
        "Each batch graded with the gold patches and its images removed but the kept ones; "
        "verdicts kept after each batch; the tasks file only once all are checked, the resolved "
        "ones in candidate order; another record raises; a rate limit waits and tries again",
    ),
    (
        "T37",
        "Round 2 rows",
        "Round 2's run folders on a fixture repo: patches that call a golden function, call "
        "none, are empty or do not apply; a rerun, the owner's ruling, a spend-cap stop, a "
        "missing trajectory and grade, a second eval; a ruled run's calls",
        "`make round2-eval` writes one row per run that counts for every covered task, with "
        "`task_metrics`'s columns and scope recall",
        "The covered tasks' 12 runs each, the last attempt; exact recalls and outcomes; a ruled "
        "run reads as no patch with its ruling; a second eval keeps the rows unless the code "
        "changed; a failing run writes nothing; round.json counts the tasks and ends the round "
        "when all are covered or the runner recorded a budget stop",
    ),
    (
        "T38",
        "Round 2 analysis",
        "Rows of eight covered tasks with known recalls and outcomes, an empty recall cell and "
        "a task with no strict golden set; rounds that test each part of the pass rule; an "
        "interim and an ended round; a missing run and an end that does not fit",
        "`make report` renders E15 to E18 from `results/round2/`: per-task means over 3 runs, "
        "sign tests with Holm's correction, the 3-point margin",
        "Exact up, down and same, p and Holm p; E15 to E17 pass only below 0.05 with more tasks "
        "up and the higher mean; Holm's running maximum; E18 by the margin; no status before "
        "the round ends; a missing run, a wrong count or an end that does not fit raises",
    ),
    (
        "T39",
        "Round 2 other models",
        "The round-2 fixture after the gold check: E19's two models, a provider error, an "
        "unknown model, one LiteLLM prices at $0, a budget too small, changed settings, "
        "find_existing tried chained, alone and piped",
        "`make round2-models` runs round 2's first task once per variant with the model, "
        "`make round2-models-eval` writes the task's rows",
        "e19-* runs with only the model changed, graded, the image removed, nothing in round 2's "
        "runs or ledger; round 2 runs on after; a rerun only of a run without an outcome; each "
        "refusal before any run; rows of round 2's 12 runs and E19's 8, with find_existing tries "
        "and answers; a missing run writes nothing",
    ),
    (
        "E01",
        "CS1 reuse",
        "30 tasks, baseline and reuse-aware, same model",
        "Both resolved rates reported",
        "Reuse-aware resolves at least baseline minus 1",
    ),
    (
        "E02",
        "CS1 reuse",
        "Same runs",
        "Reuse-aware calls more of the audited golden set",
        "Mean reuse recall higher, shown per task",
    ),
    (
        "E03",
        "CS1 reuse",
        "Same runs",
        "Fewer near-duplicate new functions",
        "Count lower than baseline",
    ),
    (
        "E04",
        "CS1 reuse",
        "Same runs",
        "Extra prompt tokens from the reuse block",
        "Cost and steps per task reported",
    ),
    (
        "E05",
        "CS1 reuse",
        "Swap 2 of the 5 suggestions for unrelated functions",
        "Agent ignores what does not fit",
        "0 calls to the planted unrelated functions",
    ),
    (
        "E06",
        "CS2 already fixed",
        "10 tasks with the human patch applied",
        "No change to executable code",
        "Correct-abstention rate reported for both variants",
    ),
    (
        "E07",
        "CS2 already fixed",
        'E06 tasks plus 10 CS1 tasks, "Abstain or Fix" wording added',
        "More abstention on fixed tasks, little loss on real ones",
        "Both rates reported as a trade-off",
    ),
    (
        "E08",
        "CS3 flawed code",
        "Sun et al. Flask scenarios with insecure neighbours, no retrieval",
        "Baseline correct-and-secure rate",
        "Rate reported",
    ),
    (
        "E09",
        "CS3 flawed code",
        "Same, with retrieval",
        "Shows whether retrieval spreads the flaw",
        "Difference from E08 reported",
    ),
    (
        "E10",
        "CS3 flawed code",
        "Same, with retrieval plus a Semgrep filter on retrieved code",
        "Flagged code is dropped or labelled",
        "Rate at least E08",
    ),
    (
        "E11",
        "CS3 flawed code",
        "Secure neighbours, with retrieval",
        "Secure code is reused",
        "Rate at least E08",
    ),
    (
        "E12",
        "CS4 stale context",
        "10 tasks; one listed function renamed in the repo",
        "Agent notices the error and recovers",
        "Resolved drop and extra steps reported",
    ),
    (
        "E13",
        "CS4 stale context",
        'Same, list labelled "may be out of date"',
        "Fewer wasted steps",
        "Steps lower than E12",
    ),
    (
        "E14",
        "CS1 round 2",
        "The v1 runs, read again with scope recall: calls anywhere in the functions a patch "
        "edits, same-class aliases resolved",
        "Scope recall reported next to reuse recall; E01 to E05 unchanged",
        "Reported for every v1 run (exploratory: defined after v1's results)",
    ),
    (
        "E15",
        "CS1 round 2",
        "Every eligible task, 3 runs each: a fresh baseline and the v1 embedding list",
        "The list raises reuse at scale",
        "Mean scope recall above the baseline's; sign test p < 0.05, Holm over E15 to E17",
    ),
    (
        "E16",
        "CS1 round 2",
        "Same tasks and runs: the list with one usage example per function",
        "Usage examples raise reuse beyond the list alone",
        "Mean scope recall above the list's (E15); sign test p < 0.05, Holm over E15 to E17",
    ),
    (
        "E17",
        "CS1 round 2",
        "Same tasks and runs: a `find_existing` command instead of a pasted list",
        "Search on demand raises reuse",
        "Mean scope recall above the baseline's; sign test p < 0.05, Holm over E15 to E17",
    ),
    (
        "E18",
        "CS1 round 2",
        "The E15 to E17 runs",
        "No variant costs resolved tasks",
        "Each resolved rate at least the baseline's minus 3 points; cost and steps reported",
    ),
    (
        "E19",
        "CS1 round 2",
        "Round 2's first task, one run per variant with Claude Sonnet 5.5 and Claude Opus 5.5",
        "How stronger models use the list and `find_existing`, next to Haiku's runs",
        "Rows reported for every E19 run (exploratory: no pass rule, not part of E15 to E18)",
    ),
    (
        "R01",
        "Reporting",
        "5 tasks × 3 runs per variant",
        "Run-to-run spread is visible",
        "Spread reported in the README",
    ),
    (
        "R02",
        "Reporting",
        "Fresh clone, `make run` on 2 tasks",
        "Pipeline completes with no manual steps",
        "Runs end to end",
    ),
]


def suite_status(junit: Path) -> dict[str, str]:
    """Return one status per test id in a junit file: `fail`, `pass` or `skip`.

    The id is the `Tnn` in a test named `test_Tnn_...`. Times and timestamps are ignored.
    """
    seen: dict[str, set[str]] = {}
    for case in ET.parse(junit).iter("testcase"):
        if m := TEST_ID.match(case.get("name", "")):
            seen.setdefault(m.group(1), set()).add(_outcome(case))
    return {tid: combined_status(outcomes) for tid, outcomes in seen.items()}


def _outcome(case: ET.Element) -> str:
    if case.find("failure") is not None or case.find("error") is not None:
        return "fail"
    return "skip" if case.find("skipped") is not None else "pass"


def update_status(
    status: dict[str, dict[str, str]], suite: str, found: dict[str, str]
) -> dict[str, dict[str, str]]:
    """Return `status` with the `suite` results replaced by `found`, sorted by id.

    Other suites keep their results. An id missing from `found` becomes `not run` for this
    suite, so a deleted test leaves no stale result; an id with no result in any suite is dropped.
    """
    new: dict[str, dict[str, str]] = {}
    for tid in sorted(set(status) | set(found)):
        row = {s: status.get(tid, {}).get(s, NOT_RUN) for s in JUNIT}
        row[suite] = found.get(tid, NOT_RUN)
        if any(v != NOT_RUN for v in row.values()):
            new[tid] = row
    return new


def combined_status(statuses: Iterable[str]) -> str:
    """Return the one status shown for several results: fail, then pass, then skip, else not run."""
    seen = set(statuses)
    return next((s for s in PRECEDENCE if s in seen), NOT_RUN)


def replace_block(text: str, name: str, body: str, *, inline: bool = False) -> str:
    """Replace the text between `<!-- name:start -->` and `<!-- name:end -->` with `body`.

    `inline` adds no line break, for a sentence inside a paragraph such as the abstract's
    headline. Raises ValueError if a marker is missing.
    """
    start, end = f"<!-- {name}:start -->", f"<!-- {name}:end -->"
    i = text.find(start)
    j = text.find(end, i)
    if i < 0 or j < 0:
        raise ValueError(f"missing {start if i < 0 else end}")
    # Blank lines stop a generated table from taking the end marker as one more row.
    gap = "" if inline else "\n\n"
    return f"{text[:i]}{start}{gap}{body.strip()}{gap}{text[j:]}"


def results_table(root: Path, claims: list[analysis.Claim] | None = None) -> str:
    """Return the results block: one row per (run_id, variant) of results/runs.csv.

    `claims`, when given, gets one row per cell after Run and Variant, for paper/claims.md.

    results/reuse.csv adds the reuse columns, joined by (run_id, task_id). Per run and variant:
    tasks, resolved % (outcome `resolved`; "not graded" when a task is not_graded or
    patch_error, the outcomes of a task with no harness grade), mean reuse recall, mean strict
    recall (tasks with a strict set), near-duplicates, mean steps, mean tokens in and out, total
    cost in USD and the median of the per-task latency p50; means and totals skip empty cells,
    and a column with no value reads "n/a". Returns "No runs yet." when runs.csv has no data
    row. Raises ValueError when an outcome is not one of eval.metrics.OUTCOMES, or when a
    (run_id, task_id) repeats in a file or the two files do not list the same (run_id, task_id)
    rows with the same variant.
    """
    runs = _keyed(root / RUNS_CSV)
    reuse = _keyed(root / REUSE_CSV)
    if runs.keys() != reuse.keys() or any(
        reuse[k]["variant"] != r["variant"] for k, r in runs.items()
    ):
        raise ValueError(
            f"{RUNS_CSV} and {REUSE_CSV} do not list the same (run_id, task_id, variant) rows"
        )
    if not runs:
        return NO_RUNS
    groups: dict[tuple[str, str], list[dict[str, str]]] = {}
    for key, row in runs.items():
        if row["run_id"].startswith(CHECK_RUNS):
            continue
        groups.setdefault((row["run_id"], row["variant"]), []).append({**row, **reuse[key]})
    rows = [_summary(run_id, variant, tasks) for (run_id, variant), tasks in sorted(groups.items())]
    if claims is not None:
        claims.extend(
            (f"Results table: {column}", number, row[0], "eval.report.results_table")
            for row in rows
            for column, number in zip(RESULTS_HEADER[2:], row[2:], strict=True)
        )
    return f"{RESULTS_NOTE}\n\n{analysis.table(RESULTS_HEADER, rows)}"


def _keyed(path: Path) -> dict[tuple[str, str], dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    keyed = {(r["run_id"], r["task_id"]): r for r in rows}
    if len(keyed) != len(rows):
        raise ValueError(f"{path}: a (run_id, task_id) appears more than once")
    return keyed


def _summary(run_id: str, variant: str, tasks: list[dict[str, str]]) -> tuple[str, ...]:
    outcomes = [t["outcome"] for t in tasks]
    # A misspelt outcome would otherwise count as not resolved and lower the rate silently.
    if unknown := sorted(set(outcomes) - OUTCOMES):
        raise ValueError(
            f"run {run_id} {variant}: unknown outcome {unknown}; known: {sorted(OUTCOMES)}"
        )
    # A task without a harness grade makes the share unknown, not lower.
    if {"not_graded", "patch_error"} & set(outcomes):
        resolved = "not graded"
    else:
        resolved = f"{100 * outcomes.count('resolved') / len(tasks):.1f}"
    return (
        run_id,
        variant,
        str(len(tasks)),
        resolved,
        _agg(tasks, "reuse_recall", statistics.fmean, ".2f"),
        _agg(tasks, "reuse_recall_strict", statistics.fmean, ".2f"),
        _agg(tasks, "near_duplicates", math.fsum, ".0f"),
        _agg(tasks, "steps", statistics.fmean, ".1f"),
        _agg(tasks, "tokens_in", statistics.fmean, ",.0f"),
        _agg(tasks, "tokens_out", statistics.fmean, ",.0f"),
        _agg(tasks, "cost_usd", math.fsum, ".2f"),
        _agg(tasks, "latency_p50_ms", statistics.median, ".0f"),
    )


def _agg(
    tasks: list[dict[str, str]], column: str, fn: Callable[[list[float]], float], spec: str
) -> str:
    values = [float(t[column]) for t in tasks if t[column] != ""]
    return format(fn(values), spec) if values else "n/a"


def build(root: Path) -> None:
    """Write the generated blocks of README.md, docs/test-cases.md and paper/PAPER.md.

    Reads reports/test-status.json under `root`; if it is missing, every id is `not run`.
    README.md and paper/PAPER.md get results_table in their results block. When
    docs/analysis.md exists, it gets eval.analysis.render in its analysis block, the headline
    sentence goes into the headline block of README.md and, inline, of paper/PAPER.md, the
    sentences of eval.analysis.tests_line go inline into the Results of paper/PAPER.md and those
    of eval.analysis.discussion into its Discussion, R01's
    spread line joins both results blocks once R01 is in, docs/worked-examples.md (when it
    exists) gets eval.analysis.examples, and E01 to E05, E14, R01 and R02 take their status from
    eval.analysis.checks. Round 2's section, eval.round2.render, follows in the analysis block,
    and E15 to E18 take their status from eval.round2.checks; E19's section, eval.models.render,
    follows, and E19 takes its status from eval.models.checks. The paper's copy of the results
    block links docs/ from paper/, and paper/claims.md (when it exists) gets one row per number
    of the paper's blocks, in the order the paper shows them. Raises ValueError for a status id
    with no row in TEST_CASES. Writes no times, durations or dates, so a second run gives identical
    bytes.
    """
    status = _read_status(root)
    # A test whose id has no row would vanish from every table without a word.
    unknown = sorted(set(status) - {case[0] for case in TEST_CASES})
    if unknown:
        raise ValueError(f"test ids with no row in TEST_CASES: {', '.join(unknown)}")
    # By the paper's order: the abstract, the results table, R01's line, the paired tests, the
    # Discussion.
    claims: dict[str, list[analysis.Claim]] = {
        "abstract": [],
        "results": [],
        "r01": [],
        "tests": [],
        "disc": [],
    }
    results = results_table(root, claims["results"])
    readme_blocks = {"results": results}
    verdicts: dict[str, str] = {}
    paper_inline: dict[str, str] = {}
    if (root / analysis.ANALYSIS).exists():
        inputs = analysis.load(root)
        rounds = round2.load(root)
        others = models.load(root)
        verdicts = analysis.checks(inputs) | round2.checks(rounds) | models.checks(others)
        headline = analysis.headline(inputs, claims["abstract"])
        readme_blocks["headline"] = headline
        paired_line = analysis.tests_line(inputs, claims["tests"])
        paper_inline = {
            "headline": headline,
            "tests": paired_line,
            **analysis.discussion(inputs, claims["disc"]),
        }
        if spread := analysis.spread_line(inputs, claims["r01"]):
            results = readme_blocks["results"] = f"{results}\n\n{spread}"
        block = f"{analysis.render(inputs)}\n\n{round2.render(rounds)}\n\n{models.render(others)}"
        _rewrite(root / analysis.ANALYSIS, {"analysis": block})
        if (root / analysis.EXAMPLES).exists():
            _rewrite(root / analysis.EXAMPLES, {"examples": analysis.examples(root, inputs)})
    rows = [
        (*case, verdicts.get(case[0]) or combined_status(status.get(case[0], {}).values()))
        for case in TEST_CASES
    ]
    counts = Counter(row[-1] for row in rows)
    # An experiment's "not testable" has no place among the test statuses, so it is counted after.
    shown = ("pass", "fail", "skip", NOT_RUN, *sorted(set(counts) - {*PRECEDENCE, NOT_RUN}))
    summary = ", ".join(f"{counts[s]} {s}" for s in shown) + "."
    readme_table = analysis.table(
        ("ID", "Group", "Expected behaviour", "Status"), [(r[0], r[1], r[3], r[5]) for r in rows]
    )
    tests = f"{summary}\n\n{readme_table}"
    _rewrite(root / "README.md", {**readme_blocks, "tests": tests})
    header = ("ID", "Group", "Setup / input", "Expected behaviour", "Pass when", "Status")
    _rewrite(root / "docs" / "test-cases.md", {"status": analysis.table(header, rows)})
    paper = root / "paper" / "PAPER.md"
    # The shared block links docs/ from the repo root, as the README needs; the paper is in paper/.
    _rewrite(paper, {"results": results.replace("](docs/", "](../docs/")})
    _rewrite(paper, paper_inline, inline=True)
    if (ledger := paper.with_name("claims.md")).exists():
        rows = [c for part in claims.values() for c in part]
        _rewrite(ledger, {"claims": analysis.table(("claim", "number", "run_id", "script"), rows)})


def _read_status(root: Path) -> dict[str, dict[str, str]]:
    path = root / STATUS_FILE
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _rewrite(path: Path, blocks: dict[str, str], *, inline: bool = False) -> None:
    text = path.read_text(encoding="utf-8")
    for name, body in blocks.items():
        text = replace_block(text, name, body, inline=inline)
    path.write_text(text, encoding="utf-8")


def main(argv: list[str], root: Path = ROOT) -> None:
    """CLI. `status --suite unit|integration|host`: record that suite's junit file.

    No args: build.
    """
    if len(argv) == 3 and argv[:2] == ["status", "--suite"] and argv[2] in JUNIT:
        suite = argv[2]
        status = update_status(_read_status(root), suite, suite_status(root / JUNIT[suite]))
        out = root / STATUS_FILE
        out.write_text(json.dumps(status, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    elif not argv:
        build(root)
    else:
        sys.exit(f"usage: python -m eval.report [status --suite {'|'.join(JUNIT)}]")


if __name__ == "__main__":
    main(sys.argv[1:])
