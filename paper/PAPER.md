# Do Coding Agents Reuse Existing Code? Reuse and Duplication on SWE-bench Verified

Draft. No experiment has run yet; sections marked "planned" describe work still to come.

## Abstract

<!-- At most 250 words. make report will fill the number blanks from results/ once the runs exist (PR 8), so no result is typed by hand; the CS2 to CS4 sentence and the repo link are written by hand. -->

Coding agents fix issues fast but may rewrite code that already exists. We ran Claude Haiku 5.5 in mini-swe-agent on 30 SWE-bench Verified tasks with and without a list of five existing functions taken from the repository. <!-- headline:start -->Reuse recall went from 0.72 to 0.65 and near-duplicates from 0 to 0, while the resolved rate went from 60.0% to 56.7%, at 14,070 extra input tokens and 0.0006 extra USD per task.<!-- headline:end --> Already-fixed tasks, flawed code nearby and stale lists are planned as further case studies. Code, runs and scripts: https://github.com/squid-beast/reuse-aware-agent.

## Keywords

coding agents, code reuse, code duplication, retrieval, SWE-bench Verified, empirical software engineering

## Introduction

A developer asks a coding agent to fix an issue in a large codebase that already has helpers for it. A good agent finds and calls those helpers. A weak one writes a new copy, copies a flawed helper, or edits code that needed no change. Issue-fixing benchmarks score whether the hidden tests pass, not whether the patch uses what the repository already offers.

We ask three questions:

- **RQ1.** Does a list of existing functions raise reuse recall without lowering the resolved rate?
- **RQ2** (planned). Does retrieval spread flawed code, and does a Semgrep filter stop it?
- **RQ3** (planned). How do agents handle already-fixed tasks and a stale reuse list?

RQ1 is studied on real fixes from SWE-bench Verified (case study CS1). RQ2 uses flawed neighbouring code (CS3). RQ3 uses already-fixed tasks (CS2) and a stale reuse list (CS4).

## Related work

- **Issue-fixing benchmark.** Jimenez et al. [1] built SWE-bench from real GitHub issues in Python projects, each with the developer's merged patch and hidden tests. We use its Verified subset of 500 tasks screened by human annotators, so every task has a grader and a known human patch.
- **Already-fixed tasks.** Gloaguen et al. [2] introduce FixedBench, 200 human-verified tasks that need no code change. With the default prompt the best models abstain correctly on at most about 67 % of them (65.0 % for Sonnet-4.6); their Abstain or Fix prompt, which asks the agent to check that the issue is still present and to abstain if it is not, raises this to 88.5 % for GPT-5.4 mini. The same prompt also makes agents skip real fixes more often, so resolved rates fall on tasks that do need a change; E07 measures this trade-off. CS2 rebuilds this setup on our tasks (planned).
- **Flawed code nearby.** Sun et al. [3] show that coding agents propagate vulnerabilities from the code around them. In their backend setting, insecure neighbouring code lowers the share of correct and secure implementations by 3.4 % on average; over 20 task pairs in real C/C++ projects, the average gap between secure and insecure contexts reaches 35.4 %. CS3 uses their Python-Flask backend scenarios (planned).
- **Repository context for agents.** Gloaguen et al. [4] find that repository-level context files such as AGENTS.md generally do not raise task success while adding over 20 % to inference cost. A list of five functions is a narrow, task-specific form of such context.
- **Retrieval before generation.** Negru and Olsthoorn [5] study LLM-based type inference in JavaScript with retrieval placed before the model generates, the same order our reuse list follows: retrieve existing functions first, then let the agent write the patch.
- **Task collections.** Badertdinov et al. [6] collect real-world software engineering tasks with executable environments across languages at scale (SWE-rebench V2), a possible source of tasks beyond Python.
- **Students and AI-written tests.** Ardic, Le Dilavrec and Zaidman [7] observe how students use generative AI to write unit tests: their interaction strategies, how far they rely on the tools, and the benefits and drawbacks they see.

### References

1. Carlos E. Jimenez, John Yang, Alexander Wettig, Shunyu Yao, Kexin Pei, Ofir Press, Karthik R. Narasimhan. *SWE-bench: Can Language Models Resolve Real-World GitHub Issues?* ICLR 2024.
2. Thibaud Gloaguen, Niels Mündler, Mark Müller, Veselin Raychev, Martin Vechev. *Coding Agents Don't Know When to Act.* arXiv:2605.07769, 2026.
3. Chenhao Sun, Niels Mündler-Sasahara, Mark Vero, Martin Vechev. *Coding Agents Propagate Vulnerabilities in Code Bases.* arXiv:2611.11455, 2026.
4. Thibaud Gloaguen, Niels Mündler-Sasahara, Mark Niklas Müller, Veselin Raychev, Martin Vechev. *Evaluating AGENTS.md: Are Repository-Level Context Files Helpful for Coding Agents?* arXiv:2602.11988, 2026.
5. L. Negru, Mitchell Olsthoorn. *Retrieval First: An Empirical Study of LLM-Based Type Inference in JavaScript.* 26th IEEE International Conference on Source Code Analysis and Manipulation (SCAM 2026), 2026.
6. Ibragim Badertdinov, Maksim Nekrashevich, Anton Shevtsov, Alexander Golubev. *SWE-rebench V2: Language-Agnostic SWE Task Collection at Scale.* arXiv:2602.23866, 2026.
7. Baris Ardic, Quentin Le Dilavrec, Andy Zaidman. *How Students Use Generative AI for Software Testing: An Observational Study.* arXiv:2510.10551, 2025.

## Method

This section states the design. The code for each step lands in the pull request named in brackets; the task selection (PR 3), the retrieval blocks (PR 5) and the baseline, TF-IDF and embedding runs (PR 7) have run so far; the planted check (E05) has not.

- **Tasks.** `princeton-nlp/SWE-bench_Verified`, split `test`, revision `c104f840cc67f8b6eec6f759ebc8b2693d585d4a`. A seeded draw of 30 tasks whose audited golden set is not empty (PR 3).
- **Golden reuse set.** From the human patch: the functions called on added lines that were defined before the patch and are not defined by it. It leaves out builtins called by bare name, calls through a name imported from the standard library or a third-party package, dunder names, and builtin-type method names (`str`, `list`, `dict`, ...) unless they are called on `self`, `cls`, `super()` or a name imported from the repo. Calls are read statically from the changed lines and matched by name. A stricter set, per file the calls added minus the calls removed, is kept alongside, and the set without the builtin-type method rule for audit (PR 3).
- **Variants.** Every variant runs mini-swe-agent with `anthropic/claude-haiku-5-5`, the same configuration and the same limits; only the issue text differs. The baseline gets the issue as written. The reuse-aware variants append the top 5 existing functions for the issue, ranked by TF-IDF or by `nomic-ai/CodeRankEmbed` code embeddings (PRs 4 and 5). A planted check swaps 2 of the 5 for unrelated functions (E05).
- **Grading.** swebench 5.0.2 on an x86_64 Linux host, on the rows of `SWE-bench/SWE-bench_Verified` at a pinned revision, checked against the task rows before every grade (ADR 0003).
- **Measures.** Resolved rate; reuse recall against the audited golden set, with recall against the audited strict set alongside; new functions that closely match an existing function; cost, steps, tokens and time per task (PRs 2 and 6). The audit (`data/golden_audit.json`, PR 3) removes a name from both sets when the patch's call does not resolve to a function or method defined in the repository, and records the call site. The pass rules in `docs/test-cases.md` were fixed before any run.

## Results

<!-- results:start -->

One row per run and variant. Reuse recall, steps and tokens are means per task; strict recall averages the tasks with a strict set; near-duplicates and cost are totals; latency is the median of the per-task p50. Means and totals skip empty cells, so the reuse columns leave out a task whose patch our check rejects, graded or not, and can cover fewer tasks than Tasks.

| Run | Variant | Tasks | Resolved % | Reuse recall | Strict recall | Near-duplicates | Steps | Tokens in | Tokens out | Cost (USD) | Latency p50 (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline-v1 | baseline | 30 | 60.0 | 0.72 | 0.68 | 0 | 9.1 | 70,448 | 3,921 | 0.11 | 1375 |
| baseline-v2 | baseline | 30 | 60.0 | 0.70 | 0.59 | 0 | 9.6 | 80,490 | 4,533 | 0.13 | 1401 |
| embeddings-v1 | embeddings | 30 | 56.7 | 0.65 | 0.56 | 0 | 9.4 | 84,518 | 4,394 | 0.13 | 1528 |
| oracle-v1 | oracle | 30 | 56.7 | 0.66 | 0.56 | 0 | 9.4 | 84,005 | 4,459 | 0.13 | 1188 |
| planted-v1 | planted | 10 | 60.0 | 0.53 | 0.58 | 0 | 8.9 | 80,438 | 3,922 | 0.04 | 1058 |
| r01-baseline-1 | baseline | 5 | 80.0 | 0.52 | 0.75 | 0 | 9.4 | 62,912 | 2,792 | 0.02 | 1121 |
| r01-baseline-2 | baseline | 5 | 80.0 | 0.72 | 0.75 | 0 | 13.2 | 150,446 | 4,683 | 0.03 | 1437 |
| r01-baseline-3 | baseline | 5 | 40.0 | 0.32 | 0.25 | 0 | 13.8 | 125,161 | 4,420 | 0.02 | 1298 |
| r01-embeddings-1 | embeddings | 5 | 80.0 | 0.72 | 0.75 | 0 | 10.2 | 89,437 | 4,075 | 0.02 | 1246 |
| r01-embeddings-2 | embeddings | 5 | 80.0 | 0.72 | 0.75 | 0 | 9.2 | 65,583 | 2,858 | 0.02 | 1203 |
| r01-embeddings-3 | embeddings | 5 | 80.0 | 0.72 | 0.75 | 0 | 10.6 | 91,843 | 3,285 | 0.02 | 1144 |
| r01-tfidf-1 | tfidf | 5 | 80.0 | 0.64 | 0.50 | 0 | 10.6 | 111,687 | 5,405 | 0.03 | 1190 |
| r01-tfidf-2 | tfidf | 5 | 60.0 | 0.68 | 0.75 | 0 | 12.2 | 142,609 | 6,397 | 0.03 | 1483 |
| r01-tfidf-3 | tfidf | 5 | 60.0 | 0.60 | 0.50 | 0 | 11.0 | 99,334 | 4,615 | 0.02 | 1208 |
| r02-v1 | baseline | 2 | 100.0 | 1.00 | 1.00 | 0 | 8.0 | 46,834 | 2,398 | 0.01 | 1399 |
| tfidf-v1 | tfidf | 30 | 66.7 | 0.69 | 0.56 | 0 | 9.6 | 89,592 | 4,586 | 0.14 | 1570 |

<!-- results:end -->

## Discussion

Planned: written from the results.

## Threats to validity

- **Construct.** The golden reuse set comes from one developer's patch; other correct patches may reuse different functions. Calls are matched statically by name, so dynamic calls are missed and functions that share a name are not told apart.
- **Internal.** The list of five can include the function the fix edits, which helps the agent find where to fix as well as what to reuse. Each variant runs once per task until R01 measures the run-to-run spread (planned).
- **External.** 30 Python tasks and one model are a pilot, not a benchmark. The tasks are a seeded sample of those whose audited golden set is not empty. SWE-bench Verified issues and fixes are public, so the model may have seen them in training.
- **Run-time lookup.** The task containers have internet access (the agent may install tools, as mini-swe-agent's template allows), so the agent can fetch a later release of the task's package, or the upstream fix, while it runs. A task solved that way matches the human patch's reuse by construction and inflates reuse recall and the resolved rate in every variant. POC A does not detect it.

## Data and code availability

Code and scripts: https://github.com/squid-beast/reuse-aware-agent, under the MIT License; the function names, signatures and docstring lines quoted from the task projects keep their own licences (README, Licence). SWE-bench Verified rows are not redistributed, because the dataset card declares no licence; the pipeline reads them from the pinned revision (PR 5). Run folders and the rows of `results/runs.csv` are added with the results, and `make report` rebuilds every table from them without network access. Trajectories and the agent's run log stay out of the repository, as they hold the issue text and host paths; `results/runs.csv` keeps each task's steps and cost.

## AI use

Claude Code wrote the code from a written plan; a separate review agent checked every task; Lohith Kumar Neerukonda reviews it, runs the experiments and checks the results. This draft was also written with Claude Code.
