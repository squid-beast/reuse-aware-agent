# Results analysis

`make report` writes everything between the markers below from `results/runs.csv`, `results/reuse.csv`, `data/tasks.json`, `data/blocks/*.json` and `data/task_notes.json`, so no number here is typed by hand. The measures are defined in the README's [Metrics](../README.md#metrics) table.

<!-- analysis:start -->

Runs: `baseline-v1` gets the issue as written; `tfidf-v1` and `embeddings-v1` add the top 5 existing functions by TF-IDF and by code embeddings, and E01 to E04 judge `embeddings-v1` against `baseline-v1`. `planted-v1` runs E05's planted list on the first 10 tasks; `oracle-v1` lists the golden functions (exploratory, not pre-registered); `baseline-v2` runs the baseline again. R01's and R02's runs have their own sections. A run not evaluated yet reads n/a.

## Headline

Reuse recall went from 0.72 to 0.65, no near-duplicate function was detected in either run under our detection criteria, and the resolved rate went from 60.0% to 56.7%, at 14,070 extra input tokens and 0.0006 extra USD per task.

## Pre-registered checks

| ID | Measure | Pass rule | `baseline-v1` | `embeddings-v1` | `tfidf-v1` | Paired test | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| E01 | Resolved tasks | At least the baseline's count minus 1 | 18 of 30 | 17 of 30 | 20 of 30 | McNemar exact p 1.000 | pass |
| E02 | Mean reuse recall | Higher than the baseline's | 0.72 | 0.65 | 0.69 | sign test p 0.625 | fail |
| E03 | Near-duplicate new functions | Fewer than the baseline's; a tie at 0 is not testable | 0 | 0 | 0 | n/a | not testable |
| E04 | Input tokens / USD / steps per task | Reported | 70,448 / 0.0038 / 9.1 | 84,518 / 0.0044 / 9.4 | 89,592 / 0.0045 / 9.6 | n/a | pass |

## E05: the planted list

Pre-registered: on the first 10 tasks the embedding list keeps its top 3, and places 4 and 5 go to 2 functions that do not fit the issue, drawn with a fixed seed from the least similar tenth of the repository's functions: a name defined once, outside the golden set, absent from the human patch and from the files it edits (`data/blocks/planted.json`). E05 passes when the agent calls none of them.

`planted-v1` called 0 of the 20 planted functions on its 10 tasks: E05 pass.

| Task | Planted functions | Called by `planted-v1` |
| --- | --- | --- |
| sphinx-doc__sphinx-9591 | `check_anchor`, `LiteralIncludeReader.append_filter` | none |
| django__django-13810 | `SQLDeleteCompiler.single_alias`, `Command._validate_app_names` | none |
| sympy__sympy-13091 | `SATSolver._vsids_init`, `evalf_subs` | none |
| django__django-15629 | `matches_patterns`, `PasswordResetForm.get_users` | none |
| psf__requests-2931 | `Timeout.get_connect_duration`, `default_hooks` | none |
| django__django-16950 | `HttpRequest.get_full_path_info`, `SQLCompiler.explain_query` | none |
| sympy__sympy-21596 | `replacement914`, `replacement3227` | none |
| django__django-14672 | `RemoteTestResult.addUnexpectedSuccess`, `SessionStore._expiry_date` | none |
| django__django-13128 | `send_mass_mail`, `GEOSCoordSeq._set_point_2d` | none |
| django__django-15569 | `FileSystemStorage.file_permissions_mode`, `DateFormat.w` | none |

## Paired tests

Each run against `baseline-v1`, task by task, on the run's own tasks. Reuse recall went up, down or stayed the same on each task (a task with no recall in either run is left out); the exact two-sided sign test asks whether the tasks that changed lean one way. Resolved counts the tasks both runs, only the baseline, only the other run and neither resolved; the exact two-sided McNemar test asks the same of the tasks only one resolved. E01 to E04 keep their pre-registered pass rules; these p values stand beside them. With 30 tasks or fewer, only large differences can reach a small p.

| Run | Tasks | Recall up / down / same | Sign test p | Resolved both / only baseline / only run / neither | McNemar exact p |
| --- | --- | --- | --- | --- | --- |
| `tfidf-v1` | 30 | 3 / 3 / 24 | 1.000 | 18 / 0 / 2 / 10 | 0.500 |
| `embeddings-v1` | 30 | 1 / 3 / 26 | 0.625 | 17 / 1 / 0 / 12 | 1.000 |
| `planted-v1` | 10 | 1 / 1 / 8 | 1.000 | 6 / 1 / 0 / 3 | 1.000 |
| `oracle-v1` | 30 | 2 / 4 / 24 | 0.688 | 16 / 2 / 1 / 11 | 1.000 |
| `baseline-v2` | 30 | 2 / 2 / 26 | 1.000 | 17 / 1 / 1 / 11 | 1.000 |

## Cost

| Run | Tasks | Total (USD) | Mean per task | Median per task | Most expensive task | Per resolved task | Input tokens per task | Output tokens per task | Steps per task | Model calls per task |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `baseline-v1` | 30 | 0.1148 | 0.0038 | 0.0034 | 0.0101 (sphinx-doc__sphinx-7748) | 0.0064 | 70,448 | 3,921 | 9.1 | 9.1 |
| `tfidf-v1` | 30 | 0.1360 | 0.0045 | 0.0043 | 0.0136 (sphinx-doc__sphinx-7748) | 0.0068 | 89,592 | 4,586 | 9.6 | 9.6 |
| `embeddings-v1` | 30 | 0.1313 | 0.0044 | 0.0035 | 0.0133 (django__django-16950) | 0.0077 | 84,518 | 4,394 | 9.4 | 9.4 |
| `planted-v1` | 10 | 0.0408 | 0.0041 | 0.0031 | 0.0124 (django__django-16950) | 0.0068 | 80,438 | 3,922 | 8.9 | 8.9 |
| `oracle-v1` | 30 | 0.1318 | 0.0044 | 0.0037 | 0.0117 (django__django-16950) | 0.0078 | 84,005 | 4,459 | 9.4 | 9.4 |
| `baseline-v2` | 30 | 0.1297 | 0.0043 | 0.0036 | 0.0144 (django__django-15554) | 0.0072 | 80,490 | 4,533 | 9.6 | 9.6 |

Against `baseline-v1`, per task: `tfidf-v1` +19,144 input tokens and +0.0007 USD; `embeddings-v1` +14,070 input tokens and +0.0006 USD. The 6 runs cost 0.6844 USD in all.

## Reuse

Reuse recall is the share of the golden set (existing functions the human patch calls) that the agent's patch calls, averaged over the tasks with a value.

| Run | Tasks | Mean recall | Strict recall | Golden functions called | Tasks with recall 1 | Tasks with recall 0 | New functions | Near-duplicates |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `baseline-v1` | 30 | 0.72 | 0.68 | 38 of 57 | 19 | 6 | 3 | 0 |
| `tfidf-v1` | 30 | 0.69 | 0.56 | 39 of 57 | 18 | 7 | 2 | 0 |
| `embeddings-v1` | 30 | 0.65 | 0.56 | 36 of 57 | 17 | 8 | 3 | 0 |
| `planted-v1` | 10 | 0.53 | 0.58 | 9 of 19 | 4 | 4 | 0 | 0 |
| `oracle-v1` | 30 | 0.66 | 0.56 | 36 of 57 | 18 | 9 | 3 | 0 |
| `baseline-v2` | 30 | 0.70 | 0.59 | 38 of 57 | 19 | 7 | 5 | 0 |

Mean reuse recall by whether the embedding list held a function of the golden set:

| Tasks | Count | `baseline-v1` | `tfidf-v1` | `embeddings-v1` |
| --- | --- | --- | --- | --- |
| The embedding list showed a golden function | 9 | 0.83 | 0.79 | 0.60 |
| It showed none | 21 | 0.67 | 0.65 | 0.67 |

## List uptake

Which listed functions each run's patch calls (`make lists`, `results/lists.csv`). Listed counts the functions shown; the other columns count names per task, as reuse recall matches calls by name. A baseline row reads the same list against the baseline's patches, which never saw it: the calls it would have made anyway.

| Run | List | Tasks | Listed | Golden listed | Listed called | Golden listed called | Planted called |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `tfidf-v1` | TF-IDF | 30 | 150 | 3 | 6 | 2 | n/a |
| `baseline-v1` | TF-IDF | 30 | 150 | 3 | 3 | 2 | n/a |
| `embeddings-v1` | embeddings | 30 | 150 | 10 | 8 | 5 | n/a |
| `baseline-v1` | embeddings | 30 | 150 | 10 | 7 | 7 | n/a |
| `oracle-v1` | oracle | 30 | 150 | 53 | 35 | 33 | n/a |
| `baseline-v1` | oracle | 30 | 150 | 53 | 35 | 35 | n/a |
| `planted-v1` | planted (E05) | 10 | 50 | 3 | 1 | 1 | 0 of 20 |
| `baseline-v1` | planted (E05) | 10 | 50 | 3 | 2 | 2 | 0 of 20 |

The TF-IDF list held 3 golden functions on the tasks both runs cover: `tfidf-v1` called 2; `baseline-v1`, never shown the list, missed 1 of them, and `tfidf-v1` called 0 of those.

The embeddings list held 10 golden functions on the tasks both runs cover: `embeddings-v1` called 5; `baseline-v1`, never shown the list, missed 3 of them, and `embeddings-v1` called 0 of those.

The oracle list held 53 golden functions on the tasks both runs cover: `oracle-v1` called 33; `baseline-v1`, never shown the list, missed 18 of them, and `oracle-v1` called 2 of those.

The planted (E05) list held 3 golden functions on the tasks both runs cover: `planted-v1` called 1; `baseline-v1`, never shown the list, missed 1 of them, and `planted-v1` called 0 of those.

## Oracle list (exploratory)

Exploratory, not pre-registered: added in PR 8 to see whether the agent uses a correct list at all. `oracle-v1`'s list holds each task's audited golden functions (at most 5; a name defined more than once by its definition in a file the human patch edits, else the most similar), filled to 5 from the embedding list and ordered by similarity (`data/blocks/oracle.json`). It is no fair variant: the list comes from the human patch.

`oracle-v1` resolved 17 of 30 tasks, with a mean reuse recall of 0.66, against 18 and 0.72 for `baseline-v1`. Its recall went up on 2 tasks, down on 4 and stayed on 24 (sign test p 0.688). The list uptake table above shows how many of the listed golden functions it called.

## Second baseline

`baseline-v2` runs the baseline again, with the same issue text, model, config, limits and images, to show how much changes from one run to the next with no list at all.

Against `baseline-v1`, 2 of 30 tasks changed their resolved outcome (1 resolved only by `baseline-v1`, 1 only by `baseline-v2`) and 4 their reuse recall (2 up, 2 down). Resolved 18 and 18; mean reuse recall 0.72 and 0.70. A list run's change of that size is within the baseline's own spread.

## E14: scope recall (exploratory)

Scope recall was defined after v1's results, so E14 is exploratory; it was pre-registered before any round-2 run ([test cases](test-cases.md#round-2-pre-registered-before-any-run)). It counts the golden functions a patch calls anywhere in the functions it edits, read after the patch, plus the calls on its added lines outside any function. A function the patch adds counts as edited. A class that binds an attribute to one of its own methods (`self.save_m2m = self._save_m2m`) makes the two names one function: a call of the attribute on `self` calls the method, and a call of the method calls a golden name the attribute holds. The golden set, the library files and the filters are reuse recall's, so scope recall is never the lower. `make scope` reads the committed patches into `results/scope.csv`; a patch the recall code cannot read would keep its cell empty, as in `results/reuse.csv`.

| Run | Tasks | Mean reuse recall | Mean scope recall | Golden functions called, reuse / scope | Tasks where scope recall is higher |
| --- | --- | --- | --- | --- | --- |
| `baseline-v1` | 30 | 0.72 | 0.79 | 38 / 43 of 57 | 3 |
| `tfidf-v1` | 30 | 0.69 | 0.81 | 39 / 45 of 57 | 6 |
| `embeddings-v1` | 30 | 0.65 | 0.79 | 36 / 42 of 57 | 6 |
| `planted-v1` | 10 | 0.53 | 0.70 | 9 / 13 of 19 | 2 |
| `oracle-v1` | 30 | 0.66 | 0.78 | 36 / 42 of 57 | 4 |
| `baseline-v2` | 30 | 0.70 | 0.79 | 38 / 43 of 57 | 3 |
| `r01-baseline-1` | 5 | 0.52 | 0.52 | 5 / 5 of 9 | 0 |
| `r01-baseline-2` | 5 | 0.72 | 0.92 | 6 / 7 of 9 | 1 |
| `r01-baseline-3` | 5 | 0.32 | 0.52 | 4 / 5 of 9 | 1 |
| `r01-embeddings-1` | 5 | 0.72 | 0.72 | 6 / 6 of 9 | 0 |
| `r01-embeddings-2` | 5 | 0.72 | 0.72 | 6 / 6 of 9 | 0 |
| `r01-embeddings-3` | 5 | 0.72 | 0.92 | 6 / 7 of 9 | 1 |
| `r01-tfidf-1` | 5 | 0.64 | 0.68 | 4 / 5 of 9 | 1 |
| `r01-tfidf-2` | 5 | 0.68 | 0.68 | 5 / 5 of 9 | 0 |
| `r01-tfidf-3` | 5 | 0.60 | 0.72 | 3 / 6 of 9 | 1 |
| `r02-v1` | 2 | 1.00 | 1.00 | 2 / 2 of 2 | 0 |

Each run against `baseline-v1` on the run's own tasks, as in [Paired tests](#paired-tests), with scope recall in place of reuse recall. E02 keeps its verdict, which reads reuse recall.

| Run | Tasks | Scope recall up / down / same | Sign test p |
| --- | --- | --- | --- |
| `tfidf-v1` | 30 | 1 / 0 / 29 | 1.000 |
| `embeddings-v1` | 30 | 2 / 2 / 26 | 1.000 |
| `planted-v1` | 10 | 1 / 1 / 8 | 1.000 |
| `oracle-v1` | 30 | 1 / 2 / 27 | 1.000 |
| `baseline-v2` | 30 | 1 / 1 / 28 | 1.000 |

## R01: run-to-run spread

R01 runs the first 5 tasks 3 times on each of the baseline, TF-IDF and embedding variants (`data/tasks-r01.json`, runs `r01-<variant>-<n>`), with the response cache off, so the spread between runs of one variant is the model's own.

| Variant | Run | Resolved | Mean recall | Steps per task | Cost (USD) |
| --- | --- | --- | --- | --- | --- |
| baseline | `r01-baseline-1` | 4 of 5 | 0.52 | 9.4 | 0.0155 |
| baseline | `r01-baseline-2` | 4 of 5 | 0.72 | 13.2 | 0.0267 |
| baseline | `r01-baseline-3` | 2 of 5 | 0.32 | 13.8 | 0.0240 |
| TF-IDF | `r01-tfidf-1` | 4 of 5 | 0.64 | 10.6 | 0.0270 |
| TF-IDF | `r01-tfidf-2` | 3 of 5 | 0.68 | 12.2 | 0.0313 |
| TF-IDF | `r01-tfidf-3` | 3 of 5 | 0.60 | 11.0 | 0.0234 |
| embeddings | `r01-embeddings-1` | 4 of 5 | 0.72 | 10.2 | 0.0217 |
| embeddings | `r01-embeddings-2` | 4 of 5 | 0.72 | 9.2 | 0.0159 |
| embeddings | `r01-embeddings-3` | 4 of 5 | 0.72 | 10.6 | 0.0190 |

baseline: 2 tasks resolved in some runs and not in others (sphinx-doc__sphinx-9591, django__django-13810); 3 tasks with a reuse recall that differs between runs.

TF-IDF: 1 task resolved in some runs and not in others (sympy__sympy-13091); 1 task with a reuse recall that differs between runs.

embeddings: 0 tasks resolved in some runs and not in others; 0 tasks with a reuse recall that differs between runs.

## R02: a fresh clone

R02 checks that someone else can rerun the work: a fresh clone of the public repository in a new folder on the run host, set up as the README and the runbook say for that host, with its own `runs/`, ran `make datasets`, `make run` on 2 tasks (`data/tasks-r02.json`) and `make grade`, with no step the documents leave out.

`r02-v1`: 2 tasks, all graded, 2 resolved.

## The 30 tasks

Each task is a real GitHub issue in an open-source Python project, fixed by the merged pull request linked here; the project's own hidden tests decide whether a patch resolves it. B, T and E are the baseline, TF-IDF and embedding runs.

| Task | Project | Real-world problem | Golden functions | Golden in a list | Resolved (B / T / E) | Recall (B / T / E) | Scope recall (B / T / E) | Cost USD (B / T / E) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [sphinx-doc__sphinx-9591](https://github.com/sphinx-doc/sphinx/pull/9591) | sphinx-doc/sphinx | Sphinx docs: the type in a property's annotation is not turned into a link to that type's documentation. | 1 | none | ✓ / ✓ / ✓ | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 0.0016 / 0.0030 / 0.0027 |
| [django__django-13810](https://github.com/django/django/pull/13810) | django/django | Django: a middleware that opts out with MiddlewareNotUsed leaves the request handler in a broken state under ASGI. | 1 | none | ✓ / ✓ / ✓ | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 0.0019 / 0.0052 / 0.0022 |
| [sympy__sympy-13091](https://github.com/sympy/sympy/pull/13091) | sympy/sympy | SymPy: comparing a SymPy object with an unknown type returns False instead of NotImplemented, so the other object never gets to compare. | 1 | TF-IDF | ✗ / ✓ / ✗ | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 1.00 | 0.0026 / 0.0075 / 0.0053 |
| [django__django-15629](https://github.com/django/django/pull/15629) | django/django | Django: a primary key's db_collation is not copied to the foreign keys that point at it, which breaks foreign-key constraints on MySQL. | 5 | embeddings | ✗ / ✗ / ✗ | 0.60 / 0.40 / 0.60 | 0.60 / 0.60 / 0.60 | 0.0056 / 0.0091 / 0.0034 |
| [psf__requests-2931](https://github.com/psf/requests/pull/2931) | psf/requests | Requests: sending a binary request body fails since version 2.9, because the body is converted to text first. | 1 | embeddings | ✓ / ✓ / ✓ | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 0.0028 / 0.0030 / 0.0021 |
| [django__django-16950](https://github.com/django/django/pull/16950) | django/django | Django admin: saving a model with inline forms ignores a UUIDField's default value. | 1 | none | ✓ / ✓ / ✓ | 0.00 / 0.00 / 1.00 | 1.00 / 1.00 / 1.00 | 0.0078 / 0.0048 / 0.0133 |
| [sympy__sympy-21596](https://github.com/sympy/sympy/pull/21596) | sympy/sympy | SymPy: intersecting a complex image set with the real numbers gives wrong membership answers. | 4 | none | ✗ / ✗ / ✗ | 0.00 / 0.50 / 0.00 | 0.75 / 0.75 / 0.25 | 0.0038 / 0.0057 / 0.0072 |
| [django__django-14672](https://github.com/django/django/pull/14672) | django/django | Django: a many-to-many relation whose through_fields is a list cannot be hashed, so the model checks crash. | 1 | TF-IDF, embeddings | ✓ / ✓ / ✓ | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 0.0013 / 0.0012 / 0.0011 |
| [django__django-13128](https://github.com/django/django/pull/13128) | django/django | Django ORM: subtracting two datetime fields in a query fails unless it is wrapped in an ExpressionWrapper. | 3 | embeddings | ✓ / ✓ / ✓ | 0.33 / 0.67 / 0.33 | 0.33 / 1.00 / 0.67 | 0.0052 / 0.0053 / 0.0043 |
| [django__django-15569](https://github.com/django/django/pull/15569) | django/django | Django ORM: unregistering a lookup does not clear the lookup cache, so the removed lookup still works. | 1 | embeddings | ✓ / ✓ / ✗ | 1.00 / 1.00 / 0.00 | 1.00 / 1.00 / 0.00 | 0.0008 / 0.0009 / 0.0039 |
| [django__django-15554](https://github.com/django/django/pull/15554) | django/django | Django ORM: two FilteredRelations with different filters on the same relation collapse into one join, so one filter is ignored. | 2 | none | ✓ / ✓ / ✓ | 0.50 / 0.50 / 0.50 | 0.50 / 0.50 / 0.50 | 0.0059 / 0.0063 / 0.0075 |
| [sphinx-doc__sphinx-8548](https://github.com/sphinx-doc/sphinx/pull/8548) | sphinx-doc/sphinx | Sphinx autodoc: the inherited-members option does not document attributes inherited from a base class. | 7 | none | ✗ / ✗ / ✗ | 0.57 / 0.57 / 0.57 | 0.57 / 0.57 / 0.57 | 0.0054 / 0.0097 / 0.0069 |
| [django__django-11820](https://github.com/django/django/pull/11820) | django/django | Django: the model check wrongly reports error E015 when Meta.ordering uses the pk of a related field. | 1 | none | ✗ / ✗ / ✗ | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 0.0017 / 0.0019 / 0.0024 |
| [django__django-11740](https://github.com/django/django/pull/11740) | django/django | Django migrations: changing a UUIDField into a ForeignKey does not add a dependency on the other app's migration. | 1 | none | ✓ / ✓ / ✓ | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 0.0062 / 0.0039 / 0.0034 |
| [sphinx-doc__sphinx-7748](https://github.com/sphinx-doc/sphinx/pull/7748) | sphinx-doc/sphinx | Sphinx autodoc: for overloaded methods, only the first signature in the docstring is picked up. | 2 | embeddings | ✗ / ✗ / ✗ | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 0.0101 / 0.0136 / 0.0093 |
| [django__django-13794](https://github.com/django/django/pull/13794) | django/django | Django templates: the add filter returns an empty string when it joins a string with a lazy translated string. | 1 | none | ✗ / ✗ / ✗ | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.0033 / 0.0030 / 0.0026 |
| [django__django-15930](https://github.com/django/django/pull/15930) | django/django | Django ORM: Case and When with a negated empty pk__in filter produce invalid SQL and crash. | 1 | none | ✓ / ✓ / ✓ | 1.00 / 0.00 / 1.00 | 1.00 / 1.00 / 1.00 | 0.0028 / 0.0027 / 0.0056 |
| [matplotlib__matplotlib-20676](https://github.com/matplotlib/matplotlib/pull/20676) | matplotlib/matplotlib | Matplotlib: the interactive SpanSelector forces the axes limits to include 0. | 2 | none | ✗ / ✗ / ✗ | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.0065 / 0.0066 / 0.0068 |
| [django__django-15103](https://github.com/django/django/pull/15103) | django/django | Django templates: make the element_id argument of the json_script filter optional. | 2 | none | ✓ / ✓ / ✓ | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 0.0017 / 0.0020 / 0.0014 |
| [django__django-13346](https://github.com/django/django/pull/13346) | django/django | Django ORM: an __in lookup on a JSONField key returns no rows on MySQL, Oracle and SQLite. | 1 | none | ✓ / ✓ / ✓ | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 0.0033 / 0.0053 / 0.0051 |
| [pydata__xarray-7229](https://github.com/pydata/xarray/pull/7229) | pydata/xarray | xarray: xr.where with keep_attrs=True overwrites the coordinates' attributes with the variable's attributes. | 1 | none | ✗ / ✗ / ✗ | 1.00 / 1.00 / 0.00 | 1.00 / 1.00 / 1.00 | 0.0058 / 0.0059 / 0.0082 |
| [django__django-13809](https://github.com/django/django/pull/13809) | django/django | Django: add a --skip-checks option to the runserver command. | 2 | embeddings | ✓ / ✓ / ✓ | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 0.0035 / 0.0026 / 0.0034 |
| [django__django-11066](https://github.com/django/django/pull/11066) | django/django | Django: renaming a content type in a migration saves it to the default database instead of the one being migrated. | 1 | TF-IDF | ✓ / ✓ / ✓ | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 0.0008 / 0.0009 / 0.0008 |
| [django__django-14559](https://github.com/django/django/pull/14559) | django/django | Django ORM: make bulk_update() return the number of rows matched, as update() does. | 1 | none | ✓ / ✓ / ✓ | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 0.0017 / 0.0016 / 0.0021 |
| [matplotlib__matplotlib-23314](https://github.com/matplotlib/matplotlib/pull/23314) | matplotlib/matplotlib | Matplotlib: set_visible(False) has no effect on 3D axes. | 1 | none | ✓ / ✓ / ✓ | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 0.0031 / 0.0023 / 0.0015 |
| [django__django-14007](https://github.com/django/django/pull/14007) | django/django | Django ORM: database converters such as from_db_value are not applied to primary keys returned after an insert. | 7 | none | ✓ / ✓ / ✓ | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 0.0035 / 0.0042 / 0.0028 |
| [django__django-15022](https://github.com/django/django/pull/15022) | django/django | Django admin: a changelist search with several words adds one SQL join per word, which makes the query very slow. | 1 | none | ✗ / ✗ / ✗ | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 0.0045 / 0.0043 / 0.0042 |
| [django__django-13297](https://github.com/django/django/pull/13297) | django/django | Django: TemplateView passes URL arguments as lazy objects, which crash when used in a database filter. | 1 | none | ✗ / ✓ / ✗ | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.0060 / 0.0076 / 0.0065 |
| [pytest-dev__pytest-10356](https://github.com/pytest-dev/pytest/pull/10356) | pytest-dev/pytest | pytest: a class that inherits from two marked base classes keeps only one base class's markers. | 2 | embeddings | ✗ / ✗ / ✗ | 0.50 / 1.00 / 0.50 | 1.00 / 1.00 / 1.00 | 0.0036 / 0.0046 / 0.0035 |
| [django__django-16333](https://github.com/django/django/pull/16333) | django/django | Django auth: UserCreationForm does not save the data of many-to-many form fields. | 1 | embeddings | ✓ / ✓ / ✓ | 1.00 / 0.00 / 0.00 | 1.00 / 1.00 / 1.00 | 0.0019 / 0.0011 / 0.0018 |

## Round 2: E15 to E18

No round-2 run is evaluated yet: `make round2-eval` writes `results/round2/` once the round has covered tasks ([test cases](test-cases.md#round-2-pre-registered-before-any-run)).

## E19: other models on round 2's first task (exploratory)

Round 2's first task, `sphinx-doc__sphinx-9591`, run once per variant with each E19 model, next to round 2's runs of it with the round's model. One run per variant and model shows how each model works on this task; it measures no effect. `find_existing` counts the commands that name it and the ones its environment answered: only search-r2's environment answers, and only a command on its own. An empty recall is a patch the recall code cannot read.

| Model | Variant | Run | Outcome | Steps | Cost (USD) | Reuse recall | Scope recall | find_existing tried / answered |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Haiku 5.5 | `baseline-r2` | 1 | resolved | 10 | 0.0036 | 1.00 | 1.00 | 0 / 0 |
| Haiku 5.5 | `embeddings-r2` | 1 | resolved | 10 | 0.0039 | 1.00 | 1.00 | 0 / 0 |
| Haiku 5.5 | `examples-r2` | 1 | resolved | 8 | 0.0030 | 1.00 | 1.00 | 0 / 0 |
| Haiku 5.5 | `search-r2` | 1 | resolved | 10 | 0.0032 | 1.00 | 1.00 | 1 / 0 |
| Haiku 5.5 | `baseline-r2` | 2 | resolved | 9 | 0.0024 | 1.00 | 1.00 | 0 / 0 |
| Haiku 5.5 | `embeddings-r2` | 2 | resolved | 7 | 0.0023 | 1.00 | 1.00 | 0 / 0 |
| Haiku 5.5 | `examples-r2` | 2 | resolved | 9 | 0.0026 | 1.00 | 1.00 | 0 / 0 |
| Haiku 5.5 | `search-r2` | 2 | resolved | 9 | 0.0023 | 1.00 | 1.00 | 2 / 1 |
| Haiku 5.5 | `baseline-r2` | 3 | resolved | 11 | 0.0026 | 1.00 | 1.00 | 0 / 0 |
| Haiku 5.5 | `embeddings-r2` | 3 | resolved | 10 | 0.0036 | 1.00 | 1.00 | 0 / 0 |
| Haiku 5.5 | `examples-r2` | 3 | resolved | 13 | 0.0042 | 1.00 | 1.00 | 0 / 0 |
| Haiku 5.5 | `search-r2` | 3 | no_patch | 11 | 0.0037 | 0.00 | 0.00 | 1 / 0 |
| Sonnet 5.5 | `baseline-r2` | 1 | resolved | 7 | 0.0319 | 1.00 | 1.00 | 0 / 0 |
| Sonnet 5.5 | `embeddings-r2` | 1 | resolved | 5 | 0.0264 | 1.00 | 1.00 | 0 / 0 |
| Sonnet 5.5 | `examples-r2` | 1 | resolved | 8 | 0.0371 | 1.00 | 1.00 | 0 / 0 |
| Sonnet 5.5 | `search-r2` | 1 | resolved | 8 | 0.0376 | 1.00 | 1.00 | 1 / 1 |
| Opus 5.5 | `baseline-r2` | 1 | resolved | 4 | 0.0475 | 1.00 | 1.00 | 0 / 0 |
| Opus 5.5 | `embeddings-r2` | 1 | resolved | 6 | 0.0547 | 1.00 | 1.00 | 0 / 0 |
| Opus 5.5 | `examples-r2` | 1 | resolved | 4 | 0.0495 | 1.00 | 1.00 | 0 / 0 |
| Opus 5.5 | `search-r2` | 1 | resolved | 5 | 0.0524 | 1.00 | 1.00 | 0 / 0 |

<!-- analysis:end -->
