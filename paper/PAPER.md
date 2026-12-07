# Do Coding Agents Reuse Existing Code? Reuse and Duplication on SWE-bench Verified

Lohith Kumar Neerukonda · Independent researcher · ORCID 0009-0007-0217-7036

Working paper, not peer reviewed. This paper reports the completed pilot study for RQ1. RQ2 and RQ3, marked "planned", describe work still to come.

## Abstract

<!-- At most 250 words. make report fills the headline sentence from results/, so no result is typed by hand; the conclusion that follows it (no numbers), the CS2 to CS4 sentence and the repo link are written by hand. -->

Coding agents can resolve software issues but may reimplement functionality that already exists in the repository. We ran Claude Haiku 5.5 in mini-swe-agent on 30 SWE-bench Verified tasks with and without a list of five existing functions taken from the repository. <!-- headline:start -->Reuse recall went from 0.72 to 0.65, no near-duplicate function was detected in either run under our detection criteria, and the resolved rate went from 60.0% to 56.7%, at 14,070 extra input tokens and 0.0006 extra USD per task.<!-- headline:end --> In this pilot we found no statistically significant evidence that the lists improved reuse recall, and the observed differences were comparable to the variability seen in limited repeated runs. Even a list naming the functions the human patch reuses changed little of what the agent called. Already-fixed tasks, flawed code nearby and stale lists are planned as further case studies. Code, runs and scripts: https://github.com/squid-beast/reuse-aware-agent.

## Keywords

coding agents, code reuse, code duplication, retrieval, SWE-bench Verified, empirical software engineering

## Introduction

A developer asks a coding agent to fix an issue in a large codebase that already has helpers for it. The agent may reuse those helpers, or it may write a new copy, copy a flawed helper, or edit code that needed no change. Issue-fixing benchmarks score whether the hidden tests pass, not whether the patch uses what the repository already offers.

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
- **Repository-aware generation.** Liao et al. [13] propose A³-CodGen, which extracts local (same-file), global (other-file) and third-party-library knowledge from a repository and fuses it into one prompt for function-level code generation. On RepoEval, 383 functions sampled from 29 Python repositories, the full framework gives the best library reuse, and retrieving the top 5 global functions works better than retrieving more. Our setting differs in two ways: an autonomous agent resolves a real issue and can explore the repository itself, and the list of five existing functions is appended to the issue rather than built into a generation prompt. A direct comparison of the two results is therefore difficult; the open question is whether the same repository knowledge still helps once the model can search and edit the codebase on its own.
- **Retrieval before generation.** Negru and Olsthoorn [5] study LLM-based type inference in JavaScript with retrieval placed before the model generates, the same order our reuse list follows: retrieve existing functions first, then let the agent write the patch.
- **Task collections.** Badertdinov et al. [6] collect real-world software engineering tasks with executable environments across languages at scale (SWE-rebench V2), a possible source of tasks beyond Python.
- **Students and AI-written tests.** Ardic, Le Dilavrec and Zaidman [7] observe how students use generative AI to write unit tests: their interaction strategies, how far they rely on the tools, and the benefits and drawbacks they see.

## Method

This section states the design. The implementation and experimental artifacts for each stage are documented in the pull requests named in brackets; the task selection (PR 3), the retrieval blocks (PR 5) and the baseline, TF-IDF and embedding runs (PR 7) came first; PR 8 adds the planted check (E05), an exploratory oracle list, a second baseline run and the R01 and R02 checks.

- **Tasks.** SWE-bench Verified [9]: `princeton-nlp/SWE-bench_Verified`, split `test`, revision `c104f840cc67f8b6eec6f759ebc8b2693d585d4a`. A seeded draw of 30 tasks whose audited golden set is not empty (PR 3).
- **Golden reuse set.** From the human patch: the functions called on added lines that were defined before the patch and are not defined by it. It leaves out builtins called by bare name, calls through a name imported from the standard library or a third-party package, dunder names, and builtin-type method names (`str`, `list`, `dict`, ...) unless they are called on `self`, `cls`, `super()` or a name imported from the repo. Calls are read statically from the changed lines and matched by name. A stricter set, per file the calls added minus the calls removed, is kept alongside, and the set without the builtin-type method rule for audit (PR 3).
- **Variants.** Every variant runs mini-swe-agent 2.4.6, from the SWE-agent team [8], with `anthropic/claude-haiku-5-5`, the same configuration (`config/mini.yaml`) and the same limits: 100 steps, 0.50 USD and 30 minutes of wall time per task; only the issue text differs. The baseline gets the issue as written. The reuse-aware variants append the top 5 existing functions for the issue, ranked by TF-IDF (scikit-learn [11]) or by `nomic-ai/CodeRankEmbed` code embeddings [10], run with sentence-transformers [12] (PRs 4 and 5). A planted check swaps the 4th and 5th of the embedding list for 2 unrelated functions on the first 10 tasks (E05). An oracle list, exploratory and not pre-registered, holds each task's golden functions, filled to 5 from the embedding list (PR 8); a second baseline run and R01's three runs per variant on the first 5 tasks show the run-to-run spread.
- **Grading.** The swebench harness of SWE-bench [1], version 5.0.2, on an x86_64 Linux host, on the rows of `SWE-bench/SWE-bench_Verified` at a pinned revision, checked against the task rows before every grade (ADR 0003).
- **Measures.** Resolved rate; reuse recall against the audited golden set, with recall against the audited strict set alongside; new functions that closely match an existing function; cost, steps, tokens and time per task (PRs 2 and 6). The audit (`data/golden_audit.json`, PR 3) removes a name from both sets when the patch's call does not resolve to a function or method defined in the repository, and records the call site. The pass rules in `docs/test-cases.md` were fixed before any run.
- **Paired tests.** Each run is compared with the first baseline run task by task: an exact two-sided sign test on the tasks whose reuse recall changed, and an exact McNemar test on the tasks that only one of the two runs resolved. The pass rules of E01 to E05 were fixed before any run, and the p values stand beside them.

## Results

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

R01, run to run on the first 5 tasks, 3 runs per variant: baseline resolved 4, 4, 2, recall 0.32 to 0.72; TF-IDF resolved 4, 3, 3, recall 0.60 to 0.68; embeddings resolved 4, 4, 4, recall 0.72 to 0.72 ([docs/analysis.md](../docs/analysis.md#r01-run-to-run-spread)).

<!-- results:end -->

**Paired tests.** <!-- tests:start -->Against baseline-v1, task by task, the embedding list raised reuse recall on 1, lowered it on 3 and left it unchanged on 26 of the 30 tasks with a recall in both runs (exact two-sided sign test, p = 0.625). The sign test uses only the tasks whose recall changed (4 here), so its smallest possible p is 0.125. Of the 30 tasks, both runs resolved 17, only the baseline 1, only the run with the list 0 and neither 12 (exact McNemar test, p = 1.000). Reuse recall covers the tasks whose patch our check accepts: 30 of 30 in baseline-v1, 30 of 30 in tfidf-v1, 30 of 30 in embeddings-v1, 10 of 10 in planted-v1, 30 of 30 in oracle-v1 and 30 of 30 in baseline-v2. For the secondary TF-IDF list, which has no pass rule fixed in advance, both runs resolved 18, only the baseline 0, only the TF-IDF run 2 and neither 10 (exact McNemar test, p = 0.500).<!-- tests:end --> The paired tests of every run are in [docs/analysis.md](../docs/analysis.md#paired-tests).

## Discussion

<!-- make report fills the uptake and noise sentences from results/; the rest is written by hand and types no result. -->

We found no evidence that the list of five raised reuse recall. It did not meet the reuse criterion fixed before the runs (E02), and recall changed on too few tasks for the sign test to detect a directional difference (Results). The resolved rate stayed within its margin (E01), a descriptive pass rule rather than a test of non-inferiority. The planned comparison is the embedding list against the first baseline (E01 to E05). The TF-IDF list is a secondary comparison: it resolved more tasks than the baseline, but the McNemar test does not separate that difference from chance (Results), so it is no evidence that the list helps the agent resolve tasks. The agent did not call what it was shown blindly: in the planted check (E05) it called none of the unrelated functions placed in its list. Even a list that held the golden functions themselves changed little. <!-- uptake:start -->The oracle list held 53 golden functions: the oracle run called 33 of them and the baseline, which never saw the list, 35; of the 18 the baseline missed, the oracle run called 2.<!-- uptake:end --> Many of the functions on the list were ones the agent called without it, and the list rarely brought in one it missed, although the metric's limits and the run-to-run spread described below rule out a stronger claim.

Our reuse recall metric captures only part of the calls in a patch. It takes calls statically from the lines a patch adds and matches them by name ([Limits](../README.md#limits)). A patch that keeps an existing call on a line it leaves alone gets no credit for that call, and one that rewrites the line does; a call to the same method under another name is a miss, and a call to a different function with the same name is a hit. The [worked examples](../docs/worked-examples.md), the tasks where the embedding run's recall differs from the baseline's, show this at work. In django__django-16950 and pydata__xarray-7229 both runs use the golden function, but only one calls it on an added line. In django__django-16333 the run with the list called the listed `_save_m2m`, the method the human patch calls as `save_m2m`, and name matching counts a miss. In django__django-15569 the run with the list ended in a RepeatedFormatError before it wrote any patch. In none of them did the list lead the agent to reuse a different function.

The runs also vary on their own. <!-- noise:start -->When we repeated the baseline without a list, it changed the resolved outcome of 2 of 30 tasks and the reuse recall of 4; against the same first run, the embedding list changed 1 and 4 tasks, the TF-IDF list 2 and 6, and the oracle list 3 and 6.<!-- noise:end --> Repeated runs on the first 5 tasks (R01, Results) show how far one variant can move between runs. With one run per variant on 30 tasks, a list's effect has to stand out from this spread, and the paired tests find none that does. A larger study would need several runs per task, and a recall that resolves calls in the patched code so that kept calls and aliases count.

## Threats to validity

- **Construct.** The golden reuse set comes from one developer's patch; other correct patches may reuse different functions. Calls are matched statically by name, so dynamic calls are missed and functions that share a name are not told apart. Only calls on added lines count: a patch that rewrites the line holding an existing call gains that call, one that keeps the line does not, and a call to the same method under another name, such as an alias, is a miss. The near-duplicate measure flags only new functions that closely match an existing one under our detection criteria, so a count of zero would not establish that the agent wrote no semantically equivalent or duplicated code.
- **Internal.** The list of five can include the function the fix edits, which helps the agent find where to fix as well as what to reuse. Each list variant runs once per task; R01 and the second baseline run measure the run-to-run spread, against which a list's effect has to stand out. Both measure it on little data: R01 covers the first 5 tasks, and the second baseline is a single rerun.
- **External.** 30 Python tasks and one model are a pilot, not a benchmark. The tasks are a seeded sample of those whose audited golden set is not empty. SWE-bench Verified issues and fixes are public, so the model may have seen them in training.
- **Statistical power.** With 30 tasks and one run per list, the paired tests can detect only large differences, and the study reports no effect sizes or confidence intervals.
- **Run-time lookup.** The task containers have internet access (the agent may install tools, as mini-swe-agent's template allows), so the agent can fetch a later release of the task's package, or the upstream fix, while it runs. A task solved that way matches the human patch's reuse by construction and inflates reuse recall and the resolved rate in every variant. POC A does not detect it, so leakage cannot be ruled out; later runs need network isolation and a log of every external call.

## Conclusion and future work

In this pilot we found no statistically significant evidence that giving a coding agent a list of five existing repository functions made it reuse more of them, and a list naming the human patch's own functions changed little of what it called. The oracle comparison suggests that many of the listed functions were already within the agent's reach without a list, but the reuse metric's limits and the run-to-run spread rule out a stronger claim. The result rests on one model, 30 tasks, one run per list, a reuse metric restricted to calls on added lines, and runs with network access. The next steps are network-isolated runs with logged tool use, several runs per task, a recall that resolves calls in the patched code, and the planned case studies on flawed nearby code (RQ2) and on already-fixed tasks and stale lists (RQ3).

## Data and code availability

Code and scripts: https://github.com/squid-beast/reuse-aware-agent, under the MIT License; the function names, signatures and docstring lines quoted from the task projects keep their own licences (README, Licence). SWE-bench Verified rows are not redistributed, because the dataset card declares no licence; the pipeline reads them from the pinned revision (PR 5). Run folders and the rows of `results/runs.csv` are added with the results, and `make report` rebuilds every table from them without network access. Trajectories and the agent's run log stay out of the repository, as they hold the issue text and host paths; `results/runs.csv` keeps each task's steps and cost.

## AI-assisted development and author contributions

The author designed the research methodology, experimental framework, and evaluation criteria, and developed the experimental pipeline using Claude Code as an AI-assisted development tool. The implementation was guided by the author's technical decisions and reviewed and validated through testing and experimentation. AI-assisted tools were also used for code review and manuscript drafting. The author conducted the experiments, examined the results, and takes responsibility for the research findings, interpretation, and conclusions.

## References

1. Carlos E. Jimenez, John Yang, Alexander Wettig, Shunyu Yao, Kexin Pei, Ofir Press, Karthik R. Narasimhan. *SWE-bench: Can Language Models Resolve Real-World GitHub Issues?* ICLR 2024. https://openreview.net/forum?id=VTF8yNQM66
2. Thibaud Gloaguen, Niels Mündler, Mark Müller, Veselin Raychev, Martin Vechev. *Coding Agents Don't Know When to Act.* arXiv:2605.07769, 2026. https://arxiv.org/abs/2605.07769
3. Chenhao Sun, Niels Mündler-Sasahara, Mark Vero, Martin Vechev. *Coding Agents Propagate Vulnerabilities in Code Bases.* arXiv:2611.11455, 2026. https://arxiv.org/abs/2611.11455
4. Thibaud Gloaguen, Niels Mündler-Sasahara, Mark Niklas Müller, Veselin Raychev, Martin Vechev. *Evaluating AGENTS.md: Are Repository-Level Context Files Helpful for Coding Agents?* arXiv:2602.11988, 2026. https://arxiv.org/abs/2602.11988
5. Lucian Negru, Mitchell Olsthoorn. *Retrieval First: An Empirical Study of LLM-Based Type Inference in JavaScript.* 2026 IEEE International Conference on Source Code Analysis and Manipulation (SCAM), pp. 35–45, 2026. https://doi.org/10.1109/SCAM71261.2026.00011
6. Ibragim Badertdinov, Maksim Nekrashevich, Anton Shevtsov, Alexander Golubev. *SWE-rebench V2: Language-Agnostic SWE Task Collection at Scale.* ICML 2026. https://arxiv.org/abs/2602.23866
7. Baris Ardic, Quentin Le Dilavrec, Andy Zaidman. *How Students Use Generative AI for Software Testing: An Observational Study.* arXiv:2510.10551, 2025. https://arxiv.org/abs/2510.10551
8. John Yang, Carlos E. Jimenez, Alexander Wettig, Kilian Lieret, Shunyu Yao, Karthik R. Narasimhan, Ofir Press. *SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering.* NeurIPS 2024. https://arxiv.org/abs/2405.15793
9. Neil Chowdhury et al. *Introducing SWE-bench Verified.* OpenAI, 13 August 2024. https://openai.com/index/introducing-swe-bench-verified/
10. Tarun Suresh, Revanth Gangi Reddy, Yifei Xu, Zach Nussbaum, Andriy Mulyar, Brandon Duderstadt, Heng Ji. *CoRNStack: High-Quality Contrastive Data for Better Code Retrieval and Reranking.* ICLR 2025. https://arxiv.org/abs/2412.01007
11. Fabian Pedregosa, Gaël Varoquaux, Alexandre Gramfort, Vincent Michel, Bertrand Thirion, Olivier Grisel, Mathieu Blondel, Peter Prettenhofer, Ron Weiss, Vincent Dubourg, Jake Vanderplas, Alexandre Passos, David Cournapeau, Matthieu Brucher, Matthieu Perrot, Édouard Duchesnay. *Scikit-learn: Machine Learning in Python.* Journal of Machine Learning Research 12, pp. 2825–2830, 2011. https://jmlr.org/papers/v12/pedregosa11a.html
12. Nils Reimers, Iryna Gurevych. *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks.* EMNLP 2019. https://arxiv.org/abs/1908.10084
13. Dianshu Liao, Shidong Pan, Xiaoyu Sun, Xiaoxue Ren, Qing Huang, Zhenchang Xing, Huan Jin, Qinying Li. *A³-CodGen: A Repository-Level Code Generation Framework for Code Reuse With Local-Aware, Global-Aware, and Third-Party-Library-Aware.* IEEE Transactions on Software Engineering 50(12), pp. 3369–3384, 2024. https://doi.org/10.1109/TSE.2024.3486195
