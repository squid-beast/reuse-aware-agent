# 0003. Harness rows: SWE-bench_Verified at a pinned revision

Status: Accepted, 2026-11-29

## Context
ADR 0001 grades with the official SWE-bench harness, `swebench eval verified -p <preds> --run-id <id> -j 2`, and checks the harness's instance ids against the pinned rows. swebench 5.0.2 builds every test spec from four columns of the dataset row, `image`, `eval_script`, `log_parser` and `eval_type` (`swebench/harness/utils.py`, `make_test_spec`), and runs the row's `eval_script` as it is. The pinned rows, `princeton-nlp/SWE-bench_Verified` at `c104f840cc67f8b6eec6f759ebc8b2693d585d4a`, have none of the four, so the harness cannot grade on them. Its `verified` alias names `SWE-bench/SWE-bench_Verified`, which it loads with no revision (`load_swebench_dataset`), so a grade would depend on that dataset's head on the day it runs. A path that ends in `.parquet` it loads as one file, whatever the split.

## Decision
- Grading rows: `SWE-bench/SWE-bench_Verified`, split `test`, at revision `78f471bf655a3137b2e8a75af1501690ec009ec3`, its head on 2026-08-16 (`HARNESS_DATASET` and `HARNESS_REVISION` in `eval/select_tasks.py`). `make datasets` and `make blocks` save the task rows of `data/tasks.json`, in task order and with all their columns, to `data/datasets/harness/test.parquet`, which is never committed.
- swebench 5.0.2 sits in the dependency group `harness`, which `uv sync`, CI and `make test` leave out. `integrations/grader.py` never imports it: `make grade RUN=<id>` runs the `swebench` script beside the interpreter as a subprocess, from `runs/<id>/raw/harness/`, with only `PATH`, `HOME`, `DOCKER_HOST` when it is set and `PYTHON_DOTENV_DISABLED=1`, so the harness's import-time `load_dotenv()` reads no `.env` and the API key never reaches it:
  `swebench eval <repo>/data/datasets/harness/test.parquet -p <repo>/runs/<id>/preds.json --run-id <grade id> -j 2 --report-dir <repo>/runs/<id>/grades -i <task> ...`, every path absolute.
- Before every grade, for each task of the run: its harness row equals its pinned row in the 13 columns of the pinned rows (`FAIL_TO_PASS` and `PASS_TO_PASS` compared as lists), the harness `eval_script` carries the pinned `test_patch`, the harness `image` is the image the agent ran without `docker.io/`, both rows files have the sha256 that `data/images.json` records, and the local image under that name has the id and digests the run recorded.
- `make check-images` runs the same row checks for the tasks of `data/tasks.json`, pulls each task image that is not local, once, grades the gold patches the same way and writes `data/images.json` (committed): per task the image, its id, digests, size and gold verdict, and the sha256 of both rows files. The runner starts no task whose gold patch does not resolve.
- A harness report is kept only when the harness exited 0 and every task sits where its patch puts it, in exactly one list, with no infrastructure failure and no harness error other than a patch that does not apply or tests that ran past the eval timeout. Otherwise it is moved to `runs/<id>/raw/harness/rejected/`, `runs/<id>/grades/` stays empty, and a regrade takes a new grade id. A kept report's grade record, with the dataset, the revision and the rows' sha256, goes into the run's `manifest.json`.

## Consequences
- Amends ADR 0001: its grading command is the one above, and its check of the instance ids against the pinned rows is the column, script and image check above.
- Each run host downloads the harness rows once, from Hugging Face.
- Another revision needs a new ADR and a new gold check.
- The harness rows, like the pinned rows, are not redistributed.
