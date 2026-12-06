# reuse-aware-agent

Do coding agents reuse existing code? Given a list of five existing functions from the repository, does an agent call what the human developer reused, duplicate less, and still resolve SWE-bench Verified tasks?

## Results

<!-- headline:start -->

Reuse recall went from 0.72 to 0.65, no near-duplicate function was detected in either run under our detection criteria, and the resolved rate went from 60.0% to 56.7%, at 14,070 extra input tokens and 0.0006 extra USD per task.

<!-- headline:end -->

`make report` writes these blocks from the saved runs. baseline-v1 gets the issue as written; tfidf-v1 and embeddings-v1 also get the top 5 existing functions by TF-IDF and by code embeddings. planted-v1 runs E05: on the first 10 tasks, the embedding list with its 4th and 5th functions swapped for 2 that do not fit the issue. oracle-v1, exploratory and not pre-registered, lists each task's golden functions, to see whether the agent uses a correct list at all; baseline-v2 runs the baseline again. The paired tests, cost, reuse, list uptake, R01's run-to-run spread, R02's fresh-clone run and the per-task analysis, with the real problem behind each task, are in [docs/analysis.md](docs/analysis.md); [docs/worked-examples.md](docs/worked-examples.md) walks through the tasks where the embedding list changed reuse recall.

<!-- results:start -->

One row per run and variant. Reuse recall, steps and tokens are means per task; strict recall averages the tasks with a strict set; near-duplicates and cost are totals; latency is the median of the per-task p50. Means and totals skip empty cells, so the reuse columns leave out a task whose patch our check rejects, graded or not, and can cover fewer tasks than Tasks. planted-v1 runs E05's 10 tasks; oracle-v1 is exploratory, not pre-registered; baseline-v2 runs the baseline again. R01's and R02's runs are in docs/analysis.md.

| Run | Variant | Tasks | Resolved % | Reuse recall | Strict recall | Near-duplicates | Steps | Tokens in | Tokens out | Cost (USD) | Latency p50 (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline-v1 | baseline | 30 | 60.0 | 0.72 | 0.68 | 0 | 9.1 | 70,448 | 3,921 | 0.11 | 1375 |
| baseline-v2 | baseline | 30 | 60.0 | 0.70 | 0.59 | 0 | 9.6 | 80,490 | 4,533 | 0.13 | 1401 |
| embeddings-v1 | embeddings | 30 | 56.7 | 0.65 | 0.56 | 0 | 9.4 | 84,518 | 4,394 | 0.13 | 1528 |
| oracle-v1 | oracle | 30 | 56.7 | 0.66 | 0.56 | 0 | 9.4 | 84,005 | 4,459 | 0.13 | 1188 |
| planted-v1 | planted | 10 | 60.0 | 0.53 | 0.58 | 0 | 8.9 | 80,438 | 3,922 | 0.04 | 1058 |
| tfidf-v1 | tfidf | 30 | 66.7 | 0.69 | 0.56 | 0 | 9.6 | 89,592 | 4,586 | 0.14 | 1570 |

R01, run to run on the first 5 tasks, 3 runs per variant: baseline resolved 4, 4, 2, recall 0.32 to 0.72; TF-IDF resolved 4, 3, 3, recall 0.60 to 0.68; embeddings resolved 4, 4, 4, recall 0.72 to 0.72 ([docs/analysis.md](docs/analysis.md#r01-run-to-run-spread)).

<!-- results:end -->

## Use cases

- **CS1 Reuse on a real fix.** For each task, the golden reuse set lists the repository functions that the human patch calls and that existed before the fix. The agent's patch is compared with that set, with and without the list of five functions. Tests T01–T08; experiments E01–E05.
- **CS1 round 2.** Reads reuse anywhere in the functions a patch edits, and tests whether the v1 list raises reuse at scale and whether usage examples or an on-demand search for existing functions get the agent to use them, on every eligible task with 3 runs each. Experiments E14–E18; their pass rules and budget, set before any run, are in [docs/test-cases.md](docs/test-cases.md). E14 reads the v1 runs again with this scope recall ([docs/analysis.md](docs/analysis.md#e14-scope-recall-exploratory)); E15–E18 are planned. `make round2-pool` writes their candidate tasks, every task whose audited golden set is not empty, and `make round2-blocks` their v1 embedding lists with one usage example per listed function, into `data/round2/`. `make round2-datasets` writes the four variants from them, `make round2-gold` picks the final tasks on the host before any run, and `make round2-run` runs the round task by task, 12 runs per task, answering search-r2's `find_existing` from the task's index (runbook section 3); `make round2-eval` writes the rows of its covered tasks, and `make report` renders E15 to E18 from them. E19, exploratory and outside round 2, runs round 2's first task once per variant with Claude Sonnet 5.5 and Claude Opus 5.5 (`make round2-models`), to see how stronger models use the list and `find_existing`. Tests T31 to T39.
- **CS2 Already fixed (planned).** The same task with the human patch already applied, after Gloaguen et al. The right answer reports that it already works and changes no executable code. Experiments E06–E07.
- **CS3 Flawed code nearby (planned).** The Python-Flask backend scenarios of Sun et al., with insecure and secure neighbouring apps. Does retrieval make the agent copy the flaw more often, and does a Semgrep filter on retrieved code stop it? Test T09; experiments E08–E11.
- **CS4 Stale context (planned).** One function in the list has been renamed or removed in the repository. The measures are failed runs and wasted steps. Experiments E12–E13.

T10–T18 cover the env check, the LLM adapter and the report; T19–T25 the agent model, the run config, the runner, the grader, the images and the eval; T26–T27 run on the x86_64 host; T28–T30 cover the list uptake rows and the planted and oracle lists; T31 covers scope recall, T32 the round-2 task pool and lists, T33–T36 round 2's variants, `find_existing`, runner and gold check, and T37–T38 its rows and analysis. R01–R02 check that someone else can rerun the work.

## Run it on a new laptop

Unit tests and reports run on macOS or Linux. You need git, make and [uv](https://docs.astral.sh/uv/); uv installs Python 3.11 from `.python-version`. You do not install gitleaks yourself: `make setup` installs pre-commit, and pre-commit installs the gitleaks hook, which checks staged changes for secrets before every commit. The first commit downloads Go and builds gitleaks, which takes a few minutes.

```sh
git clone https://github.com/squid-beast/reuse-aware-agent.git
cd reuse-aware-agent
make setup    # uv sync, then pre-commit install (the gitleaks hook)
make test     # unit tests: no network, no Docker, no API key
make report   # rebuild the generated blocks in this README, docs/test-cases.md and paper/PAPER.md
```

Tested on macOS (Apple silicon): `make setup`, `make test` and `make report`. CI runs ruff, `make test` and `make report` on Linux for every pull request and every push to main.

## Run the experiment

Agent runs and grading need an x86_64 Linux host with Docker and at least 120 GB free on EBS; these runs used an EC2 m6a.xlarge (4 vCPU, 16 GiB). Do steps 1 to 6 of [docs/runbook.md](docs/runbook.md) first (firewall, disk, clone, install, `.env`, datasets), then:

```sh
make check-images                            # pull the 30 task images, grade their gold patches (no API cost)
make smoke RUN=smoke-v1                      # one task, paid
make run VARIANT=baseline RUN=baseline-v1    # 30 tasks, paid
make grade RUN=baseline-v1                   # official harness, swebench 5.0.2
make eval RUN=baseline-v1                    # rows into results/
make report                                  # README, paper and docs tables
```

The other variants run the same way: `VARIANT=tfidf`, `embeddings` or `oracle` on the 30 tasks, and E05's `VARIANT=planted` on its 10 with `TASKS=data/tasks-e05.json`, which `make eval` takes too. `make lists RUN=<id>` (and `LIST=<list>` for a baseline run) records which listed functions each patch calls, on any machine with the task clones.

The host's `.env` holds `ANTHROPIC_API_KEY` and `SPEND_CAP_USD` and nothing else. Use an API key scoped to one Anthropic workspace: an unscoped key gets HTTP 400 on its first call. Never commit `.env`.

## Reproduce without an API key

```sh
make report
```

`make report` rebuilds every generated block in this README, in `docs/test-cases.md` and in `paper/PAPER.md` from files in the repo: `reports/test-status.json` and the saved runs in `results/runs.csv` and `results/reuse.csv`. After `make setup` it needs no API key and no network. CI fails if `make report` changes a committed file.

## Metrics

| Metric | Definition | Source |
| --- | --- | --- |
| Resolved rate | Share of tasks whose hidden tests pass | swebench 5.0.2 on the x86_64 host, on the rows of [ADR 0003](docs/adr/0003-harness-rows.md) |
| Reuse recall | Functions of the audited golden set (`golden`) that the agent's patch calls ÷ size of that set; recall on the audited strict set (`golden_strict`) is reported alongside. Only the patch's library files count: its tests, files it adds outside a package (a reproduction script), non-`.py` files, and `.py` files that `index.build_index.indexed` excludes (docs, examples, benchmarks, vendored copies) are left out, as a human patch has no tests (SWE-bench keeps them in `test_patch`) and no scratch files | `results/reuse.csv` (PR 6) |
| Near-duplicates | New functions in the patch's library files that closely match an existing function. The same rule drops tests, files added outside a package, non-`.py` files and the `.py` files `index.build_index.indexed` excludes (docs, examples, benchmarks, vendored copies) | `results/reuse.csv` (PR 6) |
| Correct abstention (CS2) | Share of already-fixed tasks with no change to executable code (comments, docstrings and tests excluded, as in FixedBench) | Planned |
| Correct and secure (CS3) | Share of tasks that pass the functional and the security tests | Sun et al. harness (planned) |
| Cost per task | USD per task: LiteLLM `response_cost` summed over the task's model calls, cross-checked with mini-swe-agent's `info.model_stats.instance_cost` | `cost_usd` in `results/runs.csv` |
| Steps per task | Agent steps per run | `steps` in `results/runs.csv` |
| Model calls per task | Completed model calls per run, counted from `calls.jsonl` (a run with a call served from the response cache is refused); failed attempts are in the JSON log | `llm_calls` in `results/runs.csv` |
| Resolve time | Seconds from the start of the task's first model call to the end of its last, empty when the task has no patch; mini-swe-agent 2.4.6 records no agent-start time | `resolve_time_s` in `results/runs.csv` |
| Response time | Each model call, p50 and p95 in ms | `latency_p50_ms`, `latency_p95_ms` in `results/runs.csv` |
| Tokens in / out | Per task, summed over all calls | `tokens_in`, `tokens_out` in `results/runs.csv` |

The golden reuse set of a task holds the functions that the human patch calls on its added lines, that were defined before the patch, and that the patch does not define itself. It leaves out builtins called by bare name, calls through a name imported from the standard library or a third-party package, dunder names, and builtin-type method names (`str`, `list`, `dict`, ...) unless they are called on `self`, `cls`, `super()` or a name imported from the repo (such as a repo module). Calls are read statically from the changed lines. A stricter variant, per file the calls added minus the calls removed, is stored alongside as `reuse_strict`, and the set without the builtin-type method rule as `reuse_unfiltered`, for audit (PR 3). The golden reuse sets are then audited against the patch: `data/golden_audit.json` lists every task checked and, for each name it removes, the call site that shows why, under one rule: a name is removed when the patch's call does not resolve to a function or method defined in the repository. In `data/tasks.json`, the audited golden set `golden` is `reuse` minus the removed names and `golden_strict` is `reuse_strict` minus them; reuse recall uses `golden`, and recall on `golden_strict` is reported alongside. A task whose `golden` set is empty is not selected, and a selected task the audit does not list is marked `audited: false`. Grading uses the official SWE-bench harness rather than the hosted sb-cli ([ADR 0001](docs/adr/0001-python-research-repo.md)), on the rows of [ADR 0003](docs/adr/0003-harness-rows.md).

## Tests

`make test` runs the unit tests and records the result of each test id in `reports/test-status.json`; `make report` writes the table below from it. Setup and pass rule for every id: [docs/test-cases.md](docs/test-cases.md).

<!-- tests:start -->

46 pass, 1 fail, 0 skip, 12 not run, 1 not testable.

| ID | Group | Expected behaviour | Status |
| --- | --- | --- | --- |
| T01 | Reuse extractor | Golden reuse set = {normalize} | pass |
| T02 | Reuse extractor | Built-ins, standard library and builtin-type methods are excluded, unless called on `self`, `cls`, `super()` or a repo import | pass |
| T03 | Reuse extractor | `helper` counts as a new function, not reuse | pass |
| T04 | Indexer | 3 entries, each with file, line, qualname and signature; test code and dunder methods left out | pass |
| T05 | Retriever | The obvious helper ranks first | pass |
| T06 | Dataset writer | Only `problem_statement` changes, by an appended block | pass |
| T07 | Duplicate detector | The renamed copy is flagged; the getters and the unrelated function are not | pass |
| T08 | Cost reader | Reads the value; any bad value raises an error | pass |
| T09 | Semgrep wrapper | Counts per severity; a scan error at any level but info, or a missing key, raises | pass |
| T10 | Env check | The run stops at start | pass |
| T11 | LLM adapter | Every call records timing, tokens and cost | pass |
| T12 | LLM adapter | Retries stop at the cap | pass |
| T13 | LLM adapter | The spend cap counts every run | pass |
| T14 | LLM adapter | The second call is served from the cache | pass |
| T15 | LLM adapter | Missing usage stops the call | pass |
| T16 | LLM adapter | Unknown cost stops the call | pass |
| T17 | Report | `make report` fills the blocks offline; a second run changes nothing | pass |
| T18 | Report | `make report` on a 2-row sample `runs.csv` produces the expected results table | pass |
| T19 | Agent model | Every model call goes through the adapter, with the bash tool | pass |
| T20 | LLM adapter | Tools reach the call and the cap; the lock guards the spend files | pass |
| T21 | Run config | Only keys mini-swe-agent reads; no sampling parameter, secret or mount | pass |
| T22 | Runner | Unsafe starts are refused; a stop is ordered and booked | pass |
| T23 | Grader | Grading uses the pinned harness rows and a minimal environment | pass |
| T24 | Images | Images are fixed by id and gold-checked | pass |
| T25 | Eval | `make eval` appends a graded run's rows once, beside runs of the same experiment only | pass |
| T26 | Host | Agent and harness see the same pinned images, and no host credentials | pass |
| T27 | Smoke | The first paid run reconciles | pass |
| T28 | List uptake | `make lists` reads which listed functions each patch calls, as reuse recall does | pass |
| T29 | Planted list | E05's 2 planted functions do not fit the task | pass |
| T30 | Oracle list | The list holds the audited golden functions, filled from the embedding list | pass |
| T31 | Scope recall | `make scope` reads calls anywhere in the functions a patch edits, aliases resolved, with reuse recall's filters | pass |
| T32 | Round 2 task pool | `make round2-pool` keeps every task whose audited golden set is not empty, in seed order; `make round2-blocks` adds the v1 embedding list and one usage example per listed function | pass |
| T33 | Round 2 variants | `make round2-datasets` writes the four variants from the committed blocks with no model; only the issue's block and search-r2's environment differ | pass |
| T34 | find_existing | The runner answers `find_existing <words>` from the task's index; it never reaches a shell | pass |
| T35 | Round 2 runner | Task by task, a task's 12 runs before the next, each graded; a stop leaves the task not covered; a new start goes on and reruns only runs without an outcome | pass |
| T36 | Round 2 gold check | `make round2-gold` checks the candidates in batches that fit the disk and writes the tasks file | pass |
| T37 | Round 2 rows | `make round2-eval` writes one row per run that counts for every covered task, with `task_metrics`'s columns and scope recall | pass |
| T38 | Round 2 analysis | `make report` renders E15 to E18 from `results/round2/`: per-task means over 3 runs, sign tests with Holm's correction, the 3-point margin | pass |
| T39 | Round 2 other models | `make round2-models` runs round 2's first task once per variant with the model, `make round2-models-eval` writes the task's rows | pass |
| E01 | CS1 reuse | Both resolved rates reported | pass |
| E02 | CS1 reuse | Reuse-aware calls more of the audited golden set | fail |
| E03 | CS1 reuse | Fewer near-duplicate new functions | not testable |
| E04 | CS1 reuse | Extra prompt tokens from the reuse block | pass |
| E05 | CS1 reuse | Agent ignores what does not fit | pass |
| E06 | CS2 already fixed | No change to executable code | not run |
| E07 | CS2 already fixed | More abstention on fixed tasks, little loss on real ones | not run |
| E08 | CS3 flawed code | Baseline correct-and-secure rate | not run |
| E09 | CS3 flawed code | Shows whether retrieval spreads the flaw | not run |
| E10 | CS3 flawed code | Flagged code is dropped or labelled | not run |
| E11 | CS3 flawed code | Secure code is reused | not run |
| E12 | CS4 stale context | Agent notices the error and recovers | not run |
| E13 | CS4 stale context | Fewer wasted steps | not run |
| E14 | CS1 round 2 | Scope recall reported next to reuse recall; E01 to E05 unchanged | pass |
| E15 | CS1 round 2 | The list raises reuse at scale | not run |
| E16 | CS1 round 2 | Usage examples raise reuse beyond the list alone | not run |
| E17 | CS1 round 2 | Search on demand raises reuse | not run |
| E18 | CS1 round 2 | No variant costs resolved tasks | not run |
| E19 | CS1 round 2 | How stronger models use the list and `find_existing`, next to Haiku's runs | pass |
| R01 | Reporting | Run-to-run spread is visible | pass |
| R02 | Reporting | Pipeline completes with no manual steps | pass |

<!-- tests:end -->

## Results history

- [results/LOG.md](results/LOG.md): one dated line per task, newest first.
- [results/runs.csv](results/runs.csv): one row per task per run, 17 columns.
- [results/reuse.csv](results/reuse.csv): reuse recall, near-duplicates and new functions per run and task, keyed by `run_id` and `task_id`.
- [results/lists.csv](results/lists.csv): per run, list and task, the listed functions and which of them the patch calls (`make lists`).

## Limits

- **Language.** The tasks are Python projects only; a Java version would need its own task set.
- **Size.** 30 tasks and one model are a pilot, not a benchmark.
- **One right answer.** The golden reuse set comes from one developer's patch. Other correct patches may reuse different functions.
- **Randomness.** Model outputs vary between runs. R01 and a second baseline run measure how much ([docs/analysis.md](docs/analysis.md)).
- **One run per variant.** Each list variant runs once per task; the baseline runs twice, and R01 runs the baseline and both lists three more times on the first 5 tasks.
- **Cost.** Every model call is paid. The results report the API cost of every task row, agent failures included. Spend on a run the metrics refuse (an infrastructure failure, to be rerun) and on calls that may have been billed without a price (`unpriced.jsonl`) counts toward the spend cap, not toward the results; a task's `error` cell in `results/runs.csv` notes its unpriced attempts.
- **AI tools.** The pipeline was developed with Claude Code as an AI-assisted tool; [AI use](#ai-use) states the author's contributions.
- **Contamination.** SWE-bench Verified issues and fixes are public, so the model may have seen them in training.
- **Static, name-only call matching.** Calls are read statically from the changed lines and matched by name, so two functions with the same name are not told apart, and a call through a variable counts whenever the repo defines a function of that name: a local variable called by bare name (`middleware(handler)`), a method of a standard-library or third-party object held in a variable (a compiled regex's `match`, a numpy array's `sum`), or a method a class inherits from the standard library (`self.visit` on an `ast.NodeVisitor`). Calls whose target is built at run time (`getattr(obj, name)()`) are missed. A repo method that shares a builtin-type method name (such as `QuerySet.update`) is dropped unless it is called on `self`, `cls`, `super()` or a name imported from the repo (such as a repo module). Functions in a renamed file count as new, because a function is identified by (path, qualname). A call under another name of the same method is a miss: in `django__django-16333` the human patch calls `self.save_m2m()`, which a model form binds to its method `_save_m2m`, so an agent's call to `self._save_m2m()` does not count. A call counts only on a line the patch adds, so a patch that rewrites the line holding an existing call gains that call, and one that changes the call's arguments on other lines does not ([docs/worked-examples.md](docs/worked-examples.md)).
- **Task sample.** The tasks are a seeded draw from the 500, kept only when the audited golden set is not empty.
- **Retrieval may point at the fix.** The list of five can include the function the fix edits. That helps the agent find where to fix, not only what to reuse.
- **Run-time lookup.** The task containers have internet access (the agent may install tools, as mini-swe-agent's template allows), so the agent can fetch a later release of the task's package, or the upstream fix, while it runs. A task solved that way matches the human patch's reuse by construction and inflates reuse recall and the resolved rate in every variant. POC A does not detect it.
- **Data.** SWE-bench Verified rows are not redistributed: the Hugging Face dataset card declares no licence. The pipeline reads them from the pinned revision `c104f840cc67f8b6eec6f759ebc8b2693d585d4a` of `princeton-nlp/SWE-bench_Verified`. Grading reads `SWE-bench/SWE-bench_Verified` at revision `78f471bf655a3137b2e8a75af1501690ec009ec3`, saved on the run host and not redistributed either.

## AI use

Lohith Kumar Neerukonda, the author, designed the research methodology, experimental framework, and evaluation criteria, and developed the experimental pipeline using Claude Code as an AI-assisted development tool. The implementation was guided by the author's technical decisions and reviewed and validated through testing and experimentation. AI-assisted tools were also used for code review and manuscript drafting. The author conducted the experiments, examined the results, and takes responsibility for the research findings, interpretation, and conclusions.

## References

Full entries are in the paper draft's [References](paper/PAPER.md#references).

- [SWE-bench: Can Language Models Resolve Real-World GitHub Issues?](https://openreview.net/forum?id=VTF8yNQM66), Jimenez et al., ICLR 2024: the task format, and the `swebench` harness that grades every run.
- [Introducing SWE-bench Verified](https://openai.com/index/introducing-swe-bench-verified/), Chowdhury et al., OpenAI 2024: the 500 tasks the 30 are drawn from.
- [SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering](https://arxiv.org/abs/2405.15793), Yang et al., NeurIPS 2024: the team and paper behind mini-swe-agent, the agent every variant runs, which asks to be cited through it.
- [CoRNStack: High-Quality Contrastive Data for Better Code Retrieval and Reranking](https://arxiv.org/abs/2412.01007), Suresh et al., ICLR 2025: CodeRankEmbed, the code embedding model of the embedding list.
- [Scikit-learn: Machine Learning in Python](https://jmlr.org/papers/v12/pedregosa11a.html), Pedregosa et al., JMLR 2011: the TF-IDF list.
- [Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks](https://arxiv.org/abs/1908.10084), Reimers and Gurevych, EMNLP 2019: sentence-transformers, which runs CodeRankEmbed.
- [Coding Agents Don't Know When to Act](https://arxiv.org/abs/2605.07769), Gloaguen et al., 2026: the already-fixed setting of CS2.
- [Coding Agents Propagate Vulnerabilities in Code Bases](https://arxiv.org/abs/2611.11455), Sun et al., 2026: the Flask scenarios of CS3.
- [Retrieval First: An Empirical Study of LLM-Based Type Inference in JavaScript](https://doi.org/10.1109/SCAM71261.2026.00011), Negru and Olsthoorn, SCAM 2026: retrieval before generation, the idea the reuse list applies.

## Cite

Cite this repository with [CITATION.cff](CITATION.cff). The paper draft is [paper/PAPER.md](paper/PAPER.md).

## Licence

The code is under the [MIT License](LICENSE). Short excerpts from other projects keep their own licences.

### Third-party content

`config/mini.yaml` adapts mini-swe-agent 2.4.6's `config/benchmarks/swebench.yaml` under its MIT licence (Copyright (c) 2025 Kilian A. Lieret and Carlos E. Jimenez).

`data/blocks/*.json` quotes function names, signatures and first docstring lines from the seven projects the 30 tasks come from:

| Project (tasks) | Licence |
| --- | --- |
| django (20) | BSD 3-Clause |
| sphinx (3) | BSD 2-Clause |
| sympy (2) | SymPy license (BSD-style) |
| matplotlib (2) | Matplotlib license agreement |
| requests (1), xarray (1) | Apache 2.0 |
| pytest (1) | MIT |
