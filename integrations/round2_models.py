"""E19 (docs/test-cases.md, "E19"): round 2's first task with other Claude models.

Exploratory, with no pass rule. `make round2-models MODEL=<tag>` runs round 2's first task once
per variant with the model MODELS names for the tag; the rest is round 2's: the config file but
its model name, the limits, the rows, the image, the index and the grades. The runs are
runs/e19-<tag>-001-<variant>-1[-a<attempt>], which round 2 never reads (its own are r2-*). Their
spend counts against SPEND_CAP_USD as every run's does, and within E19's own budget, BUDGET_USD.
They add no entry to round 2's EC2 ledger. `make round2-models-eval` writes their rows and those
of round 2's runs of the task to results/round2/models.csv, as make round2-eval makes them, with
the find_existing commands each run tried and the ones its environment answered. x86_64 host.
"""

import argparse
import csv
import functools
import json
import logging
import os
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

# First: the adapter loads LiteLLM offline before mini-swe-agent can import it (ARCHITECTURE.md).
from integrations import llm
from integrations.env import MSWEA_DIR

# Before the first mini-swe-agent import, as in integrations/runner.py.
os.environ["MSWEA_GLOBAL_CONFIG_DIR"] = os.environ.get(
    "MSWEA_GLOBAL_CONFIG_DIR", ""
).strip() or str(MSWEA_DIR)
os.environ["MSWEA_SILENT_STARTUP"] = os.environ.get("MSWEA_SILENT_STARTUP", "").strip() or "1"

from minisweagent.agents.default import AgentConfig
from minisweagent.config import get_config_from_spec
from minisweagent.models.utils.actions_toolcall import BASH_TOOL

from data.round2 import VARIANTS
from eval import round2 as evals
from eval.golden_reuse import Func
from index.retrieve import MODEL as EMBEDDER
from index.retrieve import REVISION, Encoder, SentenceTransformerEncoder
from integrations import agent_model, find_existing, runner
from integrations import round2 as rounds

# The owner's choice (2026-12-02), both priced in the pinned LiteLLM map, by the make target's tag.
MODELS = {
    "sonnet-5-5": "anthropic/claude-sonnet-5-5",
    "opus-5-5": "anthropic/claude-opus-5-5",
}
TASK_INDEX = 1
REP = 1
PREFIX = "e19-"
# E19's own budget, apart from round 2's 25 USD: a model's runs start only with room for each at
# the config's cost limit.
BUDGET_USD = 4.5
RESULTS = Path("results/round2/models.csv")
COLUMNS = ("model", *evals.COLUMNS, "find_existing_tries", "find_existing_answers")
_WORD = re.compile(r"\bfind_existing\b")

log = logging.getLogger(__name__)
_handler = logging.StreamHandler()
_handler.setFormatter(llm.JsonFormatter())
log.addHandler(_handler)
log.setLevel(logging.INFO)


def main(argv: list[str] | None = None) -> int:
    """Run round 2's first task with another model, or write E19's rows; print JSON.

    `run` exits 0 when every run of the model has an agent outcome and no stop came, else 3; a
    refused start raises before any run folder exists (exit code 1).
    """
    parser = argparse.ArgumentParser(prog="python -m integrations.round2_models")
    commands = parser.add_subparsers(dest="command", required=True)
    start = commands.add_parser("run", help="round 2's first task with MODEL (x86_64 host; paid)")
    start.add_argument("--model", required=True, choices=sorted(MODELS))
    commands.add_parser("eval", help="write results/round2/models.csv (where the trajectories are)")
    args = parser.parse_args(argv)
    if args.command == "eval":
        print(json.dumps({"rows": len(evaluate(RESULTS, rounds.REPOS))}))
        return 0
    summary = run(args.model)
    print(json.dumps(summary))
    return 0 if summary["stopped_reason"] is None else 3


def run_id(tag: str, n: int, variant: str, rep: int, attempt: int = 1) -> str:
    """Return the id of an E19 run: round 2's run id with e19-<tag>- in place of r2-."""
    rid = f"{PREFIX}{tag}-{n:03d}-{variant.removesuffix('-r2')}-{rep}"
    return rid if attempt == 1 else f"{rid}-a{attempt}"


def run(
    tag: str,
    *,
    process: Callable[..., None] | None = None,
    encoder: Encoder | None = None,
) -> dict:
    """Run round 2's first task once per variant with the model `tag` names; return its runs.

    Before anything runs, as make round2-run checks them: the host, the lock, the environment, a
    clean tree, the config and the package versions, the tasks file and the datasets; then the
    model's earlier E19 runs (the same settings), E19's budget and SPEND_CAP_USD (room for the
    first calls). Each raises. Then round 2's turn of the task (integrations.round2._Cycle): the
    image, search-r2's index, the runs to start (one with no folder, a rerun of one whose last
    attempt has no agent outcome), 2 at a time, a grade of each, the image removed. A run left
    without an agent outcome requests the not_covered stop, as in round 2.
    `process` and `encoder` stand in for mini-swe-agent's process_instance and the embedding
    model in tests.
    """
    if tag not in MODELS:
        raise ValueError(f"E19 runs {sorted(MODELS)}, not {tag!r}")
    model = MODELS[tag]
    runner.require_host()
    lock = runner.hold_lock()
    try:
        runner._check_env()
        git_commit = runner._clean_head()
        config = get_config_from_spec(runner.CONFIG)
        runner.check_config(config)
        versions = runner._versions()
        tasks, recorded = rounds._tasks()
        rows, datasets, shown = rounds._rows(tasks, recorded)
        task = tasks[TASK_INDEX - 1]
        iid = task["instance_id"]
        # The one setting E19 changes, after the config file passed round 2's check.
        config["model"]["model_name"] = model
        agent = AgentConfig(**config["agent"])
        max_tokens = config["model"].get("max_tokens", agent_model.AdapterModelConfig.max_tokens)
        base = {
            "git_commit": git_commit,
            "poc": runner.POC,
            "model": model,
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
                "tasks_sha256": runner._sha256(rounds.TASKS),
                "images_sha256": runner._sha256(rounds.IMAGES),
                "code_sha256": {
                    name: runner._sha256(rounds.CODE_ROOT / name) for name in rounds.CODE
                },
            },
            "e19": {"budget_usd": BUDGET_USD, "code_sha256": runner._sha256(Path(__file__))},
        }
        found = rounds._found(f"{PREFIX}{tag}-")
        _check_same(base, datasets, recorded, found)
        jobs, ungraded = _plan(iid, found)
        if jobs:
            _check_budget(model, len(jobs) * agent.cost_limit, rows["examples-r2"][iid], max_tokens)
        loaded: list[Encoder] = [encoder] if encoder is not None else []

        def embedder() -> Encoder:
            # Loaded at the index, as in round 2: only search-r2 needs it.
            if not loaded:
                loaded.append(SentenceTransformerEncoder(EMBEDDER, REVISION))
            return loaded[0]

        if jobs or ungraded:
            folder = llm.RUNS_ROOT / "e19"
            folder.mkdir(parents=True, exist_ok=True)
            cycle = rounds._Cycle(
                TASK_INDEX,
                task,
                rows,
                datasets,
                recorded,
                base,
                config,
                shown,
                embedder,
                _NoLedger(),
            )
            # The cycle names its runs with round 2's run_id, which round 2's code hash keeps as
            # it is; E19's names stand in for it during this turn only.
            named = rounds.run_id
            rounds.run_id = functools.partial(run_id, tag)
            try:
                with runner._stop_on_signals(), runner._file_log(folder):
                    cycle.go(jobs, ungraded, process or runner.process_instance)
            except Exception as err:
                log.error("task failed", extra={"task_id": iid, "error": repr(err)})
                if agent_model.stop_reason() is None:
                    agent_model.request_stop("error")
            finally:
                rounds.run_id = named
        if any(_plan(iid, rounds._found(f"{PREFIX}{tag}-"))) and agent_model.stop_reason() is None:
            agent_model.request_stop("not_covered")
    finally:
        os.close(lock)
    runs = sorted(p.name for p in llm.RUNS_ROOT.glob(f"{PREFIX}{tag}-*") if p.is_dir())
    summary = {
        "model": model,
        "runs": runs,
        "e19_spent_usd": _spent(),
        "budget_usd": BUDGET_USD,
        "stopped_reason": agent_model.stop_reason(),
    }
    log.info("e19 end", extra=summary)
    return summary


def evaluate(results: Path, repos: Path) -> list[dict[str, Any]]:
    """Write the rows of round 2's first task's runs to `results`; return them.

    Round 2's 12 runs of the task (the last attempt of each, as make round2-eval takes them, with
    the owner's rulings) and, per model of MODELS, the last attempt of each variant's E19 run:
    eval/round2.py's row of each, on a clone under `repos`, with the run's model and the
    find_existing commands it tried and the ones its environment answered (search-r2's only).
    Raises ValueError, naming each run that is missing, has no agent outcome or whose row fails,
    before anything is written.
    """
    tasks, _ = rounds._tasks()
    task = tasks[TASK_INDEX - 1]
    iid = task["instance_id"]
    found = rounds._found()
    ruled = rounds._ruled(found)
    wanted = [
        (rounds.run_id(TASK_INDEX, variant, rep), found.get((iid, variant, rep)), ruled)
        for rep in range(1, rounds.REPS + 1)
        for variant in VARIANTS
    ]
    for tag in MODELS:
        mine = rounds._found(f"{PREFIX}{tag}-")
        wanted += [
            (run_id(tag, TASK_INDEX, variant, REP), mine.get((iid, variant, REP)), {})
            for variant in VARIANTS
        ]
    rows, failed = [], []
    for rid, attempts, rulings in wanted:
        m = attempts[-1] if attempts else None
        if m is None or not rounds._outcome(m, rulings):
            failed.append(f"{rid}: no final run with an agent outcome")
            continue
        run_dir = llm.RUNS_ROOT / m["run_id"]
        try:
            row = evals._row(run_dir, m, task, rulings, rounds.TASKS, repos)
            tries, answers = _find_existing(run_dir, iid, m["variant"])
        except Exception as err:
            failed.append(f"{m['run_id']}: {type(err).__name__}: {err}")
            continue
        uses = {"find_existing_tries": tries, "find_existing_answers": answers}
        rows.append({"model": m["model"]} | row | uses)
    if failed:
        raise ValueError(f"{len(failed)} runs failed, so nothing is written: {'; '.join(failed)}")
    results.parent.mkdir(parents=True, exist_ok=True)
    tmp = results.with_name(results.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, results)
    return rows


class _NoLedger:
    # Round 2's EC2 ledger counts round 2's commands only; the cycle's beats go nowhere.
    longest_s = 0.0

    def beat(self) -> None:
        pass


class _Probe:
    # Stands in for a task's index: find_existing.answer then tells a command it answers with
    # the list (return code 0) from one it refuses (2) or leaves to the container's shell (None).
    def top_k(self, words: str, k: int) -> list[Func]:
        return [Func("f", "f", "f.py", 1, "f()", "")]


def _find_existing(run_dir: Path, iid: str, variant: str) -> tuple[int, int]:
    # The run's commands that name find_existing, and those its environment answered: only
    # search-r2's environment answers any, and only the ones answer() takes (a command on its
    # own, no pipe, chain or redirect).
    traj = json.loads((run_dir / iid / f"{iid}.traj.json").read_text(encoding="utf-8"))
    commands = [
        action["command"]
        for message in traj["messages"]
        if message["role"] == "assistant"
        for action in message.get("extra", {}).get("actions", [])
    ]
    tries = [c for c in commands if _WORD.search(c)]
    if variant != "search-r2":
        return len(tries), 0
    answered = [
        c for c in tries if (find_existing.answer(c, _Probe()) or {}).get("returncode") == 0
    ]
    return len(tries), len(answered)


def _plan(iid: str, found: dict) -> tuple[list[rounds._Job], list[dict]]:
    # As round 2 plans a task, for E19's one run per variant; E19 has no rulings.
    jobs, ungraded = [], []
    for variant in VARIANTS:
        attempts = found.get((iid, variant, REP), [])
        last = attempts[-1] if attempts else None
        if last is None:
            jobs.append(rounds._Job(variant, REP, 1, None))
        elif not rounds._outcome(last, {}):
            jobs.append(rounds._Job(variant, REP, last["round2"]["attempt"] + 1, last))
        elif last["grade"] is None:
            ungraded.append(last)
    return jobs, ungraded


def _check_same(base: dict, datasets: dict[str, str], recorded: dict, found: dict) -> None:
    # Every E19 run of a model has the same settings, code, files and datasets.
    mine = rounds._settings(base)
    for attempts in found.values():
        for m in attempts:
            theirs = rounds._settings(m)
            differ = [k for k in mine if mine[k] != theirs[k]]
            differ += [f"round2.{k}" for k in base["round2"] if m["round2"][k] != base["round2"][k]]
            if m.get("e19") != base["e19"]:
                differ.append("e19")
            if m["dataset_sha256"] != datasets[m["variant"]]:
                differ.append("dataset_sha256")
            if m["grade"] is not None and m["grade"]["rows_sha256"] != recorded["rows_sha256"]:
                differ.append("the grade's rows")
            if differ:
                raise ValueError(
                    f"{m['run_id']} differs from this run in {', '.join(differ)}: every E19 run "
                    "of a model has the same settings, code, files and datasets"
                )


def _check_budget(model: str, limit_usd: float, first: dict, max_tokens: int) -> None:
    # The model's prices: LiteLLM makes up an entry at $0 for an Anthropic model its map lacks
    # (claude-fable-5-2 in 1.109.1), which the adapter's worst case would take as free.
    # E19's budget: its spend so far leaves room for the runs to start, each at the cost limit.
    # SPEND_CAP_USD: room for both workers' first calls, as runner._check_spend checks round 2's.
    try:
        prices = llm.litellm.get_model_info(model)
    except Exception as err:
        raise llm.CostUnknown(f"no price for {model} in litellm.model_cost") from err
    if not all(
        isinstance(prices.get(k), int | float) and prices[k] > 0
        for k in ("input_cost_per_token", "output_cost_per_token")
    ):
        raise llm.CostUnknown(f"litellm.model_cost has no price above 0 for {model}")
    spent = _spent()
    if spent + limit_usd > BUDGET_USD + 1e-9:
        raise llm.SpendCapExceeded(
            f"E19 spent ${spent:.4f}; runs at the cost limit (${limit_usd:.2f}) would pass its "
            f"${BUDGET_USD:.2f} budget"
        )
    message = [{"role": "user", "content": first["problem_statement"]}]
    worst = llm._worst_case_usd(model, message, max_tokens, [BASH_TOOL])
    if llm.spent_usd(llm.RUNS_ROOT) + runner.WORKERS * worst > llm._spend_cap():
        raise llm.SpendCapExceeded(
            f"{runner.WORKERS} first calls of ${worst:.4f} would pass SPEND_CAP_USD"
        )


def _spent() -> float:
    # E19's spend: its run folders' calls.jsonl and unpriced.jsonl, as the spend cap counts them.
    return sum(llm.spent_usd(p) for p in llm.RUNS_ROOT.glob(f"{PREFIX}*") if p.is_dir())


if __name__ == "__main__":
    raise SystemExit(main())
