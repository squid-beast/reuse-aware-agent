# Architecture

## Overview
A research harness. For each selected SWE-bench Verified task, a coding agent gets the issue either as written (baseline) or with the top 5 existing repository functions for it appended (reuse-aware). The harness compares the agent's patch with the functions the human patch reused, counts new functions that nearly duplicate existing ones, and records whether the hidden tests pass, with cost, tokens and time per task. The variants differ only in `problem_statement`; model, config, limits and versions are held fixed.

## Stack
- Python 3.11 and uv (one lockfile, `uv.lock`, resolved with `exclude-newer`); ruff, pytest, pre-commit with gitleaks.
- Model calls: LiteLLM through the adapter in `integrations/` (PR 2); model `anthropic/claude-haiku-5-5`.
- Agent: mini-swe-agent 2.4.6 with the repo model class (`integrations/agent_model.py`, every call through the adapter) and `config/mini.yaml`, run by `integrations/runner.py` on the x86_64 Linux host (PR 7).
- Retrieval: TF-IDF (scikit-learn) and `nomic-ai/CodeRankEmbed` (sentence-transformers, in the `embeddings` dependency group) (PR 4).
- Grading: swebench 5.0.2 (dependency group `harness`) on the x86_64 host, on the rows of ADR 0003 (ADR 0001).
- Storage: files only (`data/`, `runs/`, `results/`, `reports/`). No database, nothing deployed.

## Directory map
```
integrations/  env check (PR 1); LLM adapter: timing, tokens, cost, retries, spend cap, cache (PR 2); mini-swe-agent model class, runner, grader and image gold check (PR 7)
index/         function index and top-5 retrieval (PR 4)
eval/          make report (PR 1); golden reuse sets (PR 3); metrics (PR 6); scope recall (E14)
data/          selected tasks and golden sets (PR 3), and the planned subsets' tasks files tasks-{e05,r01,r02}.json, the first 10, 5 and 2 tasks (PR 8); top-5 blocks per retriever in data/blocks/ (PR 5), and the planted (E05) and oracle lists built from the embedding list (PR 8); variant datasets (PR 5), written to data/datasets/, not committed; images.json, the gold-checked task images (committed); the harness rows in data/datasets/harness/ (PR 7); round 2's audit (data/round2/golden_audit.json) and candidates (data/round2/candidates.json), their v1 embedding lists and one usage example per listed function (data/round2/blocks/) (round 2)
config/        mini.yaml: mini-swe-agent's swebench.yaml with the PR 7 changes, the one config of every variant (PR 7)
runs/          one folder per run id, at any depth (calls.jsonl, unpriced.jsonl and the run files; manifest.json per run, which the runner writes and the grader adds its record to; grades/ with one harness report); the spend cap is cost_usd over every runs/**/calls.jsonl plus estimate_usd over every runs/**/unpriced.jsonl; runs/**/raw/, the trajectories runs/**/*.traj.json (they hold the full problem_statement) and logs runs/**/*.log (mini-swe-agent's minisweagent.log holds tracebacks with host paths) and runs/runner.lock are not committed
results/       runs.csv (17 columns, one row per task per run), reuse.csv (PR 6), lists.csv (which listed functions each run's patches call, PR 8), scope.csv (the golden functions each run's patches call in the functions they edit, E14), LOG.md
reports/       test-status.json (committed); junit*.xml (generated, not committed)
docs/          ADRs, test cases, the host runbook
paper/         PAPER.md, claims.md
tests/         unit/ (run by CI), integration/ (marked, never run by CI; test_host.py runs on the x86_64 host only, make test-host)
.claude/       settings.json, commands/
.github/       CI workflow, PR template
.cache/        repos/ (blobless partial clones of the task repos), golden/ (per-task golden sets, stamped), emb/ (function embedding vectors), mswea/ (mini-swe-agent's config folder), gold/ (gold-check logs and reports); not committed
```

## Flow
select → index → retrieve → datasets → [later, on the x86_64 host] run → grade → eval → report

1. **select** (PR 3): the golden reuse set of each task, from the human patch: functions called on added lines that were defined before the patch and are not newly defined by it. Left out: builtins called by bare name, calls through a name imported from the standard library or a third-party package, dunder names, and builtin-type method names (`str`, `list`, `dict`, ...) unless called on `self`, `cls`, `super()` or a name imported from the repo (such as a repo module). A stricter variant (per file, calls added minus calls removed) is kept alongside as `reuse_strict`, and the set without the builtin-type method rule as `reuse_unfiltered`, for audit. An audit, `data/golden_audit.json`, removes per task each name whose call in the patch does not resolve to a function or method defined in the repository, with the call site as the reason; `golden` and `golden_strict` are `reuse` and `reuse_strict` minus those names. The selection applies the audit after the `.cache/golden` cache, so a change to the audit needs no `EXTRACTOR_VERSION` bump. A seeded selection keeps the first 30 tasks whose `golden` set is not empty, marks a kept task the audit does not list `audited: false`, and writes `data/tasks.json`.
2. **index** (PR 4): every function and method of the task repository at `base_commit`, with file, line and signature, minus test code, docs, examples, benchmarks, vendored third-party copies (the path rule is `index.build_index.indexed`) and dunder methods; private helpers stay.
3. **retrieve** (PR 4): the top 5 functions for the issue text, by TF-IDF and by CodeRankEmbed ([ADR 0002](docs/adr/0002-embedding-model.md)).
4. **datasets** (PR 5): `make blocks` saves each task's top 5 per retriever, with the golden names among them, to `data/blocks/tfidf.json` and `data/blocks/embeddings.json` (committed). The task files, `data/datasets/{baseline,tfidf,embeddings}/test.parquet`, come only from those blocks and the pinned rows; `make datasets` rebuilds them with no clone and no model. Only `problem_statement` changes, by an appended block.
5. **run** (PR 7, x86_64 host): `make run` runs one variant with 2 workers through upstream `process_instance`; every model call goes through the adapter; `runs/<id>/manifest.json` records the run.
6. **grade** (PR 7, x86_64 host): `make grade` runs `swebench eval <harness rows> -p preds.json --run-id <grade id> -j 2 --report-dir grades -i ...` after the row and image checks ([ADR 0003](docs/adr/0003-harness-rows.md)).
7. **eval** (PR 6): `eval/metrics.py` turns run folders (layout in its docstring) into rows of `results/runs.csv` and `results/reuse.csv` (reuse recall, near-duplicates and new functions, keyed by `run_id` and `task_id`). `make eval RUN=<id>` (PR 7, x86_64 host) appends a final, graded run's rows once.
8. **report** (PR 1, extended in PR 6): `make report` rebuilds the generated blocks of README.md, `docs/test-cases.md` and `paper/PAPER.md` offline; the results table has one row per run and variant.

## External services
- Hugging Face Hub: the dataset, the harness rows of ADR 0003 and the embedding model, each at its pinned revision.
- GitHub: the task repositories at `base_commit`, for the golden sets (PR 3) and the function index (PR 4).
- Anthropic, through LiteLLM: every model call, metered by the adapter. Needs `ANTHROPIC_API_KEY` in `.env`.
- Docker Hub: the SWE-bench task images, pulled once, by `make check-images`, on the x86_64 host; runs use `--pull=never`.

## Makefile targets
| Target | What it does | PR |
| --- | --- | --- |
| `make setup` | `uv sync`, then `pre-commit install` (the gitleaks hook) | 1 |
| `make lint` | ruff check and ruff format check | 1 |
| `make fmt` | ruff format and ruff autofix | 1 |
| `make test` | unit tests; writes `reports/junit.xml` and the per-id test status | 1 |
| `make test-integration` | the `@pytest.mark.integration` tests except the host's (`tests/integration/test_host.py`); writes the integration status column | 1, extended in 7 |
| `make test-host` | T26 and T27 (`tests/integration/test_host.py`), on the x86_64 host only (refused elsewhere): the images, `--pull=never`, the metadata service, the smoke run; writes the host status column | 7 |
| `make smoke` | the first task of `data/tasks.json`, baseline variant, run id `smoke-v1` unless `RUN` is given; paid, x86_64 host only | 7 |
| `make run` | `RUN=<id>`, optional `VARIANT` (baseline, tfidf, embeddings, planted, oracle), `TASKS=<a planned subset's tasks file>`, `INSTANCES=a,b` and `RERUN_OF=<id>`: one variant, 2 workers, after the host, lock, env, run-id, clean-tree, config, dataset, image, disk and spend checks and the experiment check against the runs in `results/`; paid, x86_64 host only | 7 |
| `make status` | `RUN=<id>`: per-task progress, spend and the projected cost of a run, read-only and lock-free, also mid-run | 7 |
| `make grade` | `RUN=<id>`: grades a final run with swebench 5.0.2 on the harness rows after the host, lock, row, image and disk checks; keeps one clean report in `runs/<id>/grades/` and its record in the manifest ([ADR 0003](docs/adr/0003-harness-rows.md)); x86_64 host only | 7 |
| `make check-images` | pulls each missing task image once, grades the gold patches and writes `data/images.json` (committed); x86_64 host only | 7 |
| `make eval` | `RUN=<id>`, optional `TASKS=<the tasks file it ran>`: appends a final, graded run's rows to `results/runs.csv` and `results/reuse.csv` once, or nothing; refuses a stopped, ungraded or rerun folder, a run over other tasks than `data/tasks.json` or task entries other than the ones it ran with, and one whose config, code, limits, versions, workers, model, images, task entries or grading differ from a run already in `results/`; on the x86_64 host, where the trajectories are; clones the task repos into `.cache/repos` (GitHub) | 7 |
| `make lists` | `RUN=<id>`, optional `LIST=<list>` (a baseline run needs one): which functions of the list each of a final run's patches calls, read as reuse recall reads calls, into `results/lists.csv`, replacing that run and list's rows; from the committed `preds.json` and `data/blocks/`, on any machine with the task clones (GitHub) | 8 |
| `make scope` | optional `RUN=<id>`: scope recall of a final run's patches, or of every run in `results/reuse.csv`, into `results/scope.csv`, replacing those runs' rows: the golden functions each patch calls anywhere in the functions it edits, read as reuse recall reads calls, same-class aliases resolved; from the committed `preds.json`, on any machine with the task clones (GitHub) | E14 |
| `make report` | rebuilds the generated blocks offline | 1, extended in 6 and 8 |
| `make tasks` | seeded task selection into `data/tasks.json`, written only when all 30 are found (an early stop exits non-zero and leaves the file as it was); needs GitHub and Hugging Face; resumes from `.cache/golden` | 3 |
| `make blocks` | indexes each task at `base_commit`, saves the top 5 of both retrievers to `data/blocks/` (only once every task is done), then writes the datasets as `make datasets` does; needs GitHub, Hugging Face and the `embeddings` group; caches vectors in `.cache/emb` | 5 |
| `make derived-blocks` | from the committed embedding list, the planted list of E05 (the first 10 tasks: the top 3, then 2 functions drawn with a fixed seed from the bottom similarity decile, defined once, outside the golden set and the human patch) and the oracle list (each task's audited golden functions, at most 5, filled from the embedding list, by similarity) into `data/blocks/`, then the datasets; needs GitHub, Hugging Face and the `embeddings` group | 8 |
| `make datasets` | writes the variant datasets to `data/datasets/` from the committed blocks and the pinned rows (baseline, tfidf, embeddings, planted for its 10 tasks, oracle), and the harness rows of ADR 0003; no clone, no model, so the run host cannot change a top 5 | 5, extended in 7 and 8 |
| `make round2-pool` | every task whose audited golden set is not empty, in the seed order of `make tasks`, into `data/round2/candidates.json`, written only when the walk ends and round 2's audit, `data/round2/golden_audit.json` (v1's 32 entries as they are, plus every other task with a golden set), lists every kept task; needs GitHub and Hugging Face; resumes from `.cache/golden` | round 2 |
| `make round2-blocks` | for every candidate, the v1 embedding list of five as `make blocks` builds it and one call to each listed function from the repository at the base commit (the first in the indexed files, in path order, that `data/round2.py`'s `EXAMPLE_RULE` ties to it: any kept call of a name defined once, otherwise only a call in the function's own file), into `data/round2/blocks/`; checks each candidate's harness row; needs GitHub, Hugging Face and the `embeddings` group; caches vectors in `.cache/emb` | round 2 |

## Gotchas
- Never pull SWE-bench images on the Mac. They are x86_64 images and large; agent runs and grading happen on the x86_64 Linux host, which needs at least 120 GB free. The host steps are in [docs/runbook.md](docs/runbook.md).
- On the host run `make test-host`, never `make test-integration`: the host has no embeddings group (T05), and each suite keeps its own status column.
- The runner never calls upstream `main()`: it selects instances from `data/tasks.json` itself, so `--split` and `--filter` do not apply.
- Unknown mini-swe-agent config keys are ignored without an error; check config keys in code. `check_config` refuses them (T21).
- SIGINT, SIGTERM or SIGHUP (`pkill -TERM -f 'integrations.runner run'`) stops a run in order: queued tasks are refused, running ones finish their call and end `Stopped`. Never SIGKILL: an in-flight call is then booked nowhere.
- A run also stops itself in that order. The manifest's `stopped_reason` is the first stop reason: the signal's name, `spend_cap`, `provider` (a retryable provider error after the adapter's 3 attempts, or a key, account or model the provider refuses at the first attempt, with no retry: either would fail every later task, so the batch ends, not each queued task in turn), `error` (an adapter or host fault, such as an unreadable folder under `runs/` or a failed append, or a task that raised), `environment` (a container that never started or died), `image` or `low_disk`. A signal that comes after every task's last model call interrupts nothing: the run ends `final`, with `stopped_reason` null, though a task that ended with an error that requests no stop (`BadRequestError`) has no agent outcome.
- The runner reads `.env` once, at start; an edit during a run changes nothing. A lost answer (an `httpx.ReadError` or `RemoteProtocolError` in the error's chain) counts as maybe billed: a row in `unpriced.jsonl`, waits of 2 s and 4 s. `make eval` holds a lock on `results/runs.csv`; a `*.tmp` beside a manifest is a write a kill cut short, and git ignores it.
- Task and grading containers run on Docker's default bridge. The owner blocks their traffic to the tailnet and the VPC with DOCKER-USER rules on the host, keeping the internet (runbook step 1a); no code or test checks those rules.
- `make run` checks, before the run folder exists, that the run is the experiment of every run already in `results/` (`eval.metrics.check_experiment`, which `make eval` runs again), so a variant with other settings, or one that will be graded on other rows, a harness revision or a swebench version, is refused before it is paid for.
- Rerun a task the metrics refuse (no trajectory, an exit status that is no agent outcome, rows of two attempts) in a new run folder: `calls.jsonl` is append-only, so a rerun in the same folder mixes the attempts' calls, and `eval/metrics.py` refuses such a task: `make run VARIANT=<v> RUN=<new id> INSTANCES=<ids> RERUN_OF=<old id>`; merging a rerun into the old run's rows is not built (the owner decides how). A rerun must match the old run's model and workers too. A run that crashed (its manifest still reads `running` after its process is gone) can also rerun the tasks it left without a `preds.json` entry, by the rule for a finished task (no trajectory, a Docker daemon error on its last command or no agent outcome): a task whose trajectory shows it ended with an agent outcome before the crash is never paid for twice.
- Import `integrations.llm` before anything imports LiteLLM, or export `LITELLM_OFFLINE_MODE=true` and `LITELLM_MODE=PRODUCTION` first: otherwise the adapter raises RuntimeError at import. `integrations/agent_model.py` and `integrations/runner.py` import `integrations.llm` before any mini-swe-agent module and set `MSWEA_GLOBAL_CONFIG_DIR` to `.cache/mswea` (unless already set to a non-blank value) before their first mini-swe-agent import; the runner refuses any other folder. Set the two LiteLLM settings in the environment, never in `.env`: LiteLLM's import loads `.env` before it records its mode, so `require_env` refuses a `.env` that sets either (ValueError at the first call).
- Claude 5.5 models reject sampling parameters: a non-default `temperature`, `top_p` or `top_k` returns HTTP 400. Never set them.
- Bump `EXTRACTOR_VERSION` in `eval/golden_reuse.py` on any change to the golden rule: `make tasks` then recomputes every task cached in `.cache/golden`. Never delete `.cache/golden` to force that.
