import argparse
import json
import logging
import os
import re
import subprocess
import sys
from collections import Counter
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

import pyarrow.parquet as pq

from eval.select_tasks import HARNESS_DATASET, HARNESS_REVISION
from integrations import llm, runner
from integrations.env import ROOT

# Written by make datasets (ADR 0003); the harness loads a .parquet path as one file.
HARNESS_ROWS = ROOT / "data" / "datasets" / "harness" / "test.parquet"
# The pinned rows as they are: make datasets writes them unchanged as the baseline dataset.
PINNED_ROWS = ROOT / "data" / "datasets" / "baseline" / "test.parquet"
IMAGES = ROOT / "data" / "images.json"
# The gold check's cwd, logs and reports (ignored through .cache/), never a run's grades/.
GOLD_DIR = ROOT / ".cache" / "gold"
# The harness's console script; checked where it runs, in _harness, as CI has no harness group.
SWEBENCH = Path(sys.executable).parent / "swebench"
# The 13 columns of the pinned rows, which each harness row must repeat.
SHARED = (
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
# JSON strings in the pinned rows, lists in the harness rows; the harness reads either.
_TEST_LISTS = ("FAIL_TO_PASS", "PASS_TO_PASS")
# The lists of a run report that settle a task (swebench/harness/reporting.py lines 140-161).
_SETTLED = ("resolved_ids", "unresolved_ids", "error_ids", "empty_patch_ids")
# The only harness errors that are the patch's: swebench 5.0.2's run_instance.log line when no
# command applies the patch (harness/run_evaluation.py line 332, in the format of logger.py line
# 41), and what it appends to test_output.txt when the eval script runs past its timeout (line
# 376). Anchored, so a patch or a test output that quotes them is no match: the log line on the
# logger's timestamp (asctime's default format), which no line of the applied diff the same log
# holds can start with, as a diff line starts with +, - or a space.
_APPLY_FAILED = re.compile(
    r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3} - INFO - >>>>> Patch Apply Failed", re.MULTILINE
)
_TIMED_OUT = re.compile(r"\n\nTimeout error: \d+ seconds exceeded\.\Z")
# A task image is 1.1-1.5 GB compressed: 30 minutes is under 1 MB/s.
PULL_TIMEOUT_S = 1800

log = logging.getLogger(__name__)
_handler = logging.StreamHandler()
_handler.setFormatter(llm.JsonFormatter())
log.addHandler(_handler)
log.setLevel(logging.INFO)


def main(argv: list[str] | None = None) -> int:
    """Grade a final run, or gold-check the task images; print the result as one JSON line."""
    parser = argparse.ArgumentParser(prog="python -m integrations.grader")
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("grade", help="grade a final run (the x86_64 Linux host only)")
    one.add_argument("--run-id", required=True)
    commands.add_parser(
        "gold", help="pull missing task images, grade the gold patches, write data/images.json"
    )
    args = parser.parse_args(argv)
    if args.command == "gold":
        checked = gold_check()
        verdicts = Counter(image["gold"] for image in checked["images"].values())
        print(json.dumps({"gold_run_id": checked["gold_run_id"], "gold": dict(verdicts)}))
        return 0
    if not runner.RUN_ID.fullmatch(args.run_id):
        raise ValueError(f"run id {args.run_id!r} must match {runner.RUN_ID.pattern}")
    print(json.dumps(grade(llm.RUNS_ROOT / args.run_id)))
    return 0


def grade(run_dir: Path) -> dict:
    """Grade the final run in `run_dir` with swebench 5.0.2 on the harness rows; return the grade
    record this adds to its manifest.

    Before the harness, in order: the host, the lock, a final manifest, no report that its grade
    record names (a report no record names goes to raw/harness/rejected/), the free space, a
    preds entry per task, check_rows, each harness image the name the agent ran without
    docker.io/, both rows files the ones data/images.json records, the local images the ones the
    run recorded, and an unused grade id. Each raises. The harness runs in raw/harness/ with
    harness_env(); its report stays in grades/ only when it settles every task, else it moves to
    raw/harness/rejected/ and RuntimeError names each task that is not settled, with its reason.
    """
    runner.require_host()
    lock = runner.hold_lock()
    try:
        return grade_run(run_dir)
    finally:
        os.close(lock)


def grade_run(
    run_dir: Path,
    *,
    harness_rows: Path | None = None,
    pinned_rows: Path | None = None,
    images_file: Path | None = None,
    raw: Path | None = None,
) -> dict:
    """grade() after its host check, for a caller that holds the lock.

    On `harness_rows` and `pinned_rows`, checked against the gold check's record `images_file`
    (HARNESS_ROWS, PINNED_ROWS and IMAGES when None); the harness runs in `raw` (when None,
    raw/harness/ of the run folder). Round 2 grades each of its run folders so, on its own rows.
    """
    harness_rows = harness_rows or HARNESS_ROWS
    pinned_rows = pinned_rows or PINNED_ROWS
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "final":
        raise ValueError(
            f"{run_dir.name} is {manifest['status']} ({manifest['stopped_reason']}): grade a "
            "final run; rerun a stopped run's tasks under a new run id"
        )
    grades, raw = run_dir / "grades", raw or run_dir / "raw" / "harness"
    rejected = raw / "rejected"
    record = manifest["grade"]
    if record is not None and (run_dir / record["report"]).exists():
        raise ValueError(
            f"{run_dir.name} is graded already ({record['report']}): metrics reads one report"
        )
    # Left by a grade that ended between the harness's exit and its checks; eval never reads it.
    for stray in sorted(grades.glob("*.json")):
        _move(stray, rejected)
    if (free := runner.free_gb()) < runner.MIN_FREE_GB:
        raise RuntimeError(f"low disk: {free:.1f} GB free, below {runner.MIN_FREE_GB} GB")
    ids = manifest["instances"]
    preds = json.loads((run_dir / "preds.json").read_text(encoding="utf-8"))
    if missing := [iid for iid in ids if iid not in preds]:
        raise ValueError(f"preds.json has no entry for {missing}: they never ran")
    harness = _rows(harness_rows)
    check_rows(ids, harness, _rows(pinned_rows))
    image = {row["instance_id"]: row["image"] for row in harness}
    ran = manifest["images"]
    if other := [
        f"{iid}: image {image[iid]} is not the agent's {ran[iid]['image']}"
        for iid in ids
        if image[iid] != ran[iid]["image"].removeprefix("docker.io/")
    ]:
        raise ValueError(f"{'; '.join(other)}: grading must use the images the agent ran")
    _check_graded_rows(images_file, harness_rows, pinned_rows)
    # The harness grades on whatever is local under the name and pulls a missing one
    # (harness/run_evaluation.py lines 89-101).
    if changed := [iid for iid in ids if not runner._image_matches(image[iid], ran[iid])]:
        raise RuntimeError(
            f"the local images of {changed} are not the ones the run recorded: grading must "
            "use the images the agent ran"
        )
    grade_id = f"{run_dir.name}-{_now():%Y%m%dT%H%M%SZ}"
    evaluations = raw / "logs" / "run_evaluation"
    if (evaluations / grade_id).exists():
        # The harness would return the report.json files it finds there.
        raise ValueError(f"{evaluations / grade_id} exists: grade again for a new grade id")
    raw.mkdir(parents=True, exist_ok=True)
    log.info("grade start", extra={"run_id": run_dir.name, "grade_id": grade_id})
    argv = harness_argv(ids, grade_id, grades, run_dir / "preds.json", harness_rows)
    code = _harness(argv, raw, harness_env(), raw / f"{grade_id}.log")
    # Named after the first prediction's model (swebench/harness/reporting.py line 173).
    model = next(iter(preds.values()))["model_name_or_path"].replace("/", "__")
    path = grades / f"{model}.{grade_id}.json"
    earlier = max(rejected.glob("*.json"), default=None)
    try:
        report = _settle(code, path, {iid: preds[iid] for iid in ids}, evaluations, earlier)
    except Exception:
        # Out of grades/, where metrics would read it; a regrade takes a new grade id.
        if path.is_file():
            _move(path, rejected)
        raise
    manifest["grade"] = {
        "grade_id": grade_id,
        "swebench": runner._locked()["swebench"],
        "dataset": HARNESS_DATASET,
        "revision": HARNESS_REVISION,
        "rows_sha256": runner._sha256(harness_rows),
        "report": f"grades/{path.name}",
        "graded_at_utc": _now().isoformat(timespec="seconds"),
        "ambiguous_failure_ids": report["ambiguous_failure_ids"],
    }
    runner.write_json(run_dir / "manifest.json", manifest)
    log.info("graded", extra={"run_id": run_dir.name, "grade_id": grade_id})
    return manifest["grade"]


def gold_check() -> dict:
    """Pull each missing task image once, grade the gold patches, write data/images.json; return
    its content.

    First the host, the lock, check_rows for the tasks of data/tasks.json and each harness image
    against the name mini-swe-agent starts its container from (RuntimeError naming each
    mismatch, before any pull); then per task the free space, and a pull when its image is
    absent. The harness report must settle every task as a grade's must, else RuntimeError and
    data/images.json is not written. After writing it, RuntimeError names the tasks whose gold
    patch does not resolve, which the runner refuses.
    """
    runner.require_host()
    lock = runner.hold_lock()
    try:
        tasks = json.loads(runner.TASKS.read_text(encoding="utf-8"))["tasks"]
        ids = [task["instance_id"] for task in tasks]
        harness = _rows(HARNESS_ROWS)
        check_rows(ids, harness, _rows(PINNED_ROWS))
        graded = {
            "rows_sha256": runner._sha256(HARNESS_ROWS),
            "pinned_rows_sha256": runner._sha256(PINNED_ROWS),
        }
        rows = {row["instance_id"]: row for row in harness}
        # The name mini-swe-agent starts the container from (the agent's dataset rows carry no
        # image field), before any pull: a check of another image vouches for nothing the agent
        # runs on.
        agent = {
            iid: runner.get_swebench_docker_image_name({"instance_id": iid}).removeprefix(
                "docker.io/"
            )
            for iid in ids
        }
        if other := [
            f"{iid}: harness image {rows[iid]['image']} is not the agent's {agent[iid]}"
            for iid in ids
            if rows[iid]["image"] != agent[iid]
        ]:
            raise RuntimeError(f"{'; '.join(other)}: nothing is pulled or graded")
        local = {}
        for iid in ids:
            if (free := runner.free_gb()) < runner.MIN_FREE_GB:
                raise RuntimeError(f"low disk: {free:.1f} GB free, below {runner.MIN_FREE_GB} GB")
            image = rows[iid]["image"]
            # Never pulled again once present, so every variant runs on the images checked here.
            if runner.local_image(image) is None:
                log.info("pull", extra={"image": image})
                try:
                    runner._docker("pull", image, timeout=PULL_TIMEOUT_S)
                except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as err:
                    raise RuntimeError(
                        f"docker pull {image} failed: run make check-images again, which pulls "
                        "only the images still missing"
                    ) from err
            if (found := runner.local_image(image)) is None:
                raise RuntimeError(f"{image} is not local after docker pull")
            local[iid] = found
        gold_id = f"gold-{_now():%Y%m%dT%H%M%SZ}"
        reports = GOLD_DIR / "reports"
        earlier = max(reports.glob("*.json"), default=None)
        GOLD_DIR.mkdir(parents=True, exist_ok=True)
        log.info("gold check start", extra={"gold_run_id": gold_id, "tasks": len(ids)})
        argv = harness_argv(ids, gold_id, reports, None)
        code = _harness(argv, GOLD_DIR, harness_env(), GOLD_DIR / f"{gold_id}.log")
        # The harness's gold predictions (swebench/harness/utils.py lines 57-64).
        preds = {
            iid: {
                "instance_id": iid,
                "model_patch": rows[iid]["patch"],
                "model_name_or_path": "gold",
            }
            for iid in ids
        }
        report = _settle(
            code,
            reports / f"gold.{gold_id}.json",
            preds,
            GOLD_DIR / "logs" / "run_evaluation",
            earlier,
        )
        checked = {
            "checked_at_utc": _now().isoformat(timespec="seconds"),
            "dataset": HARNESS_DATASET,
            "gold_run_id": gold_id,
            "images": {
                iid: {"gold": _verdict(report, iid), "image": rows[iid]["image"], **local[iid]}
                for iid in ids
            },
            **graded,
            "revision": HARNESS_REVISION,
            "swebench": runner._locked()["swebench"],
        }
        runner.write_json(IMAGES, checked)
        if failed := [iid for iid in ids if checked["images"][iid]["gold"] != "resolved"]:
            raise RuntimeError(
                f"gold patch does not resolve: {failed}; {IMAGES} is written, and runs refuse "
                "these tasks"
            )
        return checked
    finally:
        os.close(lock)


def check_rows(ids: list[str], harness: list[dict], pinned: list[dict]) -> None:
    """Raise ValueError, naming each task and column, unless every id has a harness and a pinned
    row that agree: the 13 columns of the pinned rows equal, FAIL_TO_PASS and PASS_TO_PASS as
    lists, and the harness eval_script, the script that runs, carrying the pinned test_patch.
    """
    by_harness = {row["instance_id"]: row for row in harness}
    by_pinned = {row["instance_id"]: row for row in pinned}
    problems = []
    for iid in ids:
        h, p = by_harness.get(iid), by_pinned.get(iid)
        if h is None or p is None:
            problems.append(f"{iid}: no {'harness' if h is None else 'pinned'} row")
            continue
        problems += [f"{iid}: {col} differs" for col in SHARED if _cell(h, col) != _cell(p, col)]
        if not p["test_patch"].strip() or p["test_patch"] not in h["eval_script"]:
            problems.append(f"{iid}: eval_script does not carry the pinned test_patch")
    if problems:
        raise ValueError(f"the harness rows are not the pinned rows: {'; '.join(problems)}")


def harness_argv(
    ids: list[str], run_id: str, report_dir: Path, preds: Path | None, rows: Path | None = None
) -> list[str]:
    """Return the harness command: the harness rows `rows` (HARNESS_ROWS when None) by path, the
    predictions in `preds` or the gold patches, 2 workers (ADR 0001), the run report into
    `report_dir`, only `ids`."""
    source = ["--gold"] if preds is None else ["-p", str(preds)]
    return [
        str(SWEBENCH),
        "eval",
        str(rows or HARNESS_ROWS),
        *source,
        "--run-id",
        run_id,
        "-j",
        "2",
        "--report-dir",
        str(report_dir),
        *(arg for iid in ids for arg in ("-i", iid)),
    ]


def harness_env() -> dict[str, str]:
    """Return the harness's whole environment: PATH, HOME, DOCKER_HOST when set, and
    PYTHON_DOTENV_DISABLED, so its import-time load_dotenv() reads no .env. No key."""
    env = {"PATH": os.environ["PATH"], "HOME": os.environ["HOME"], "PYTHON_DOTENV_DISABLED": "1"}
    if "DOCKER_HOST" in os.environ:
        env["DOCKER_HOST"] = os.environ["DOCKER_HOST"]
    return env


def _harness(argv: list[str], cwd: Path, env: dict[str, str], log: Path) -> int:
    # The one place the harness runs, and the tests' seam. Its script and version are checked
    # here, not before: CI installs no harness group.
    if not Path(argv[0]).is_file():
        raise FileNotFoundError(
            f"no {argv[0]}: uv sync --frozen --no-group embeddings --group harness"
        )
    if (installed := metadata.version("swebench")) != (locked := runner._locked()["swebench"]):
        raise RuntimeError(
            f"swebench {installed} is installed, uv.lock has {locked}: uv sync --frozen "
            "--no-group embeddings --group harness"
        )
    with log.open("w", encoding="utf-8") as out:
        done = subprocess.run(argv, cwd=cwd, env=env, stdout=out, stderr=subprocess.STDOUT)
    return done.returncode


def _settle(
    code: int, path: Path, preds: dict[str, dict], evaluations: Path, earlier: Path | None
) -> dict:
    # The harness exits 0 when tasks fail (it logs and swallows each task's error), so the report
    # decides. `earlier` is the newest report an earlier run of the same folder left.
    if code != 0 or not path.is_file():
        wrote = "wrote" if path.is_file() else "wrote no report"
        raise RuntimeError(f"the harness exited {code} and {wrote} {path.name}")
    if failed := _failures(path, preds, evaluations):
        listed = "; ".join(f"{iid}: {why}" for iid, why in sorted(failed.items()))
        if earlier is not None and _earlier_failures(earlier, preds, evaluations) == failed:
            advice = (
                f"{earlier.name} flagged the same tasks for the same reasons, so another run "
                "will not help: ask the owner"
            )
        else:
            advice = "run it again: a new id grades every task again"
        raise RuntimeError(f"{path.name} does not settle every task: {listed}; {advice}")
    return json.loads(path.read_text(encoding="utf-8"))


def _failures(path: Path, preds: dict[str, dict], evaluations: Path) -> dict[str, str]:
    # Each task the report at `path` leaves unsettled, with why: an infrastructure failure, a place
    # other than the one list its patch puts it in (an empty patch in empty_patch_ids, any other in
    # one of the other three), or an error its patch does not explain. A report is named
    # <model>.<id>.json, and its logs are under evaluations/<id>/<model>/<task>/.
    report = json.loads(path.read_text(encoding="utf-8"))
    logs = evaluations / path.stem.rsplit(".", 1)[1]
    failed = {iid: "infra failure" for iid in report["infra_failure_ids"]}
    for iid, pred in preds.items():
        if iid in failed:
            continue
        where = [key for key in _SETTLED if iid in report[key]]
        empty = pred["model_patch"] in ("", None)
        if len(where) != 1:
            failed[iid] = f"in {' and '.join(where)}" if where else "in no result list"
        elif (where[0] == "empty_patch_ids") != empty:
            failed[iid] = f"in {where[0]} with {'an empty' if empty else 'a'} patch"
        elif where[0] == "error_ids" and not _patch_failed(
            logs / pred["model_name_or_path"].replace("/", "__") / iid
        ):
            failed[iid] = "harness error with neither a patch apply failure nor the eval timeout"
    reasons = report["failure_reasons"]
    return {
        iid: f"{why} ({reasons[iid]})" if iid in reasons else why for iid, why in failed.items()
    }


def _earlier_failures(path: Path, preds: dict[str, dict], evaluations: Path) -> dict | None:
    try:
        return _failures(path, preds, evaluations)
    except (OSError, ValueError, KeyError, IndexError):
        # An unreadable earlier report only costs the repeat note.
        return None


def _patch_failed(folder: Path) -> bool:
    log_file, output = folder / "run_instance.log", folder / "test_output.txt"
    return bool(
        (log_file.is_file() and _APPLY_FAILED.search(_text(log_file)))
        or (output.is_file() and _TIMED_OUT.search(_text(output)))
    )


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _verdict(report: dict, iid: str) -> str:
    # resolved, unresolved, error or empty_patch: the one list a settled task is in.
    return next(key.removesuffix("_ids") for key in _SETTLED if iid in report[key])


def _check_graded_rows(
    images_file: Path | None = None,
    harness_rows: Path | None = None,
    pinned_rows: Path | None = None,
) -> None:
    # Every grade uses the rows the gold check graded; make datasets writes the same bytes from
    # the same inputs.
    images_file = images_file or IMAGES
    check = "make check-images" if images_file == IMAGES else "the gold check"
    recorded = json.loads(images_file.read_text(encoding="utf-8"))
    for path, key in (
        (harness_rows or HARNESS_ROWS, "rows_sha256"),
        (pinned_rows or PINNED_ROWS, "pinned_rows_sha256"),
    ):
        if runner._sha256(path) != recorded[key]:
            raise ValueError(
                f"{path} is not the file the gold check graded ({key} in {images_file}): the "
                f"rows changed since {check}"
            )


def _rows(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"no {path}: run make datasets")
    return pq.read_table(path).to_pylist()


def _cell(row: dict, column: str) -> object:
    value = row[column]
    return json.loads(value) if column in _TEST_LISTS and isinstance(value, str) else value


def _move(path: Path, folder: Path) -> None:
    # A rename, never a delete: a rejected report stays for the repeat note and the owner.
    folder.mkdir(parents=True, exist_ok=True)
    path.rename(folder / path.name)


def _now() -> datetime:
    return datetime.now(UTC)


if __name__ == "__main__":
    raise SystemExit(main())
