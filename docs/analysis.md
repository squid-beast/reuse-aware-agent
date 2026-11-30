# Results analysis

`make report` writes everything between the markers below from `results/runs.csv`, `results/reuse.csv`, `data/tasks.json`, `data/blocks/*.json` and `data/task_notes.json`, so no number here is typed by hand. The measures are defined in the README's [Metrics](../README.md#metrics) table.

<!-- analysis:start -->

Runs: `baseline-v1`, `tfidf-v1`, `embeddings-v1`. `baseline-v1` gets the issue as written; the other two add the top 5 existing functions by TF-IDF and by code embeddings. E01 to E04 judge `embeddings-v1` against `baseline-v1`. A run not evaluated yet reads n/a.

## Headline

Reuse recall went from 0.72 to 0.65 and near-duplicates from 0 to 0, while the resolved rate went from 60.0% to 56.7%, at 14,070 extra input tokens and 0.0006 extra USD per task.

## Pre-registered checks

| ID | Measure | Pass rule | `baseline-v1` | `embeddings-v1` | `tfidf-v1` | Paired test | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| E01 | Resolved tasks | At least the baseline's count minus 1 | 18 of 30 | 17 of 30 | 20 of 30 | McNemar exact p 1.000 | pass |
| E02 | Mean reuse recall | Higher than the baseline's | 0.72 | 0.65 | 0.69 | sign test p 0.625 | fail |
| E03 | Near-duplicate new functions | Fewer than the baseline's; a tie at 0 is not testable | 0 | 0 | 0 | n/a | not testable |
| E04 | Input tokens / USD / steps per task | Reported | 70,448 / 0.0038 / 9.1 | 84,518 / 0.0044 / 9.4 | 89,592 / 0.0045 / 9.6 | n/a | pass |

## Paired tests

Each list run against `baseline-v1`, task by task. Reuse recall went up, down or stayed the same on each task (a task with no recall in either run is left out); the exact two-sided sign test asks whether the tasks that changed lean one way. Resolved counts the tasks both runs, only the baseline, only the list run and neither resolved; the exact two-sided McNemar test asks the same of the tasks only one resolved. E01 to E04 keep their pre-registered pass rules; these p values stand beside them, at n = 30 tasks.

| Run | Recall up / down / same | Sign test p | Resolved both / only baseline / only run / neither | McNemar exact p |
| --- | --- | --- | --- | --- |
| `tfidf-v1` | 3 / 3 / 24 | 1.000 | 18 / 0 / 2 / 10 | 0.500 |
| `embeddings-v1` | 1 / 3 / 26 | 0.625 | 17 / 1 / 0 / 12 | 1.000 |

## Cost

| Run | Tasks | Total (USD) | Mean per task | Median per task | Most expensive task | Per resolved task | Input tokens per task | Output tokens per task | Steps per task | Model calls per task |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `baseline-v1` | 30 | 0.1148 | 0.0038 | 0.0034 | 0.0101 (sphinx-doc__sphinx-7748) | 0.0064 | 70,448 | 3,921 | 9.1 | 9.1 |
| `tfidf-v1` | 30 | 0.1360 | 0.0045 | 0.0043 | 0.0136 (sphinx-doc__sphinx-7748) | 0.0068 | 89,592 | 4,586 | 9.6 | 9.6 |
| `embeddings-v1` | 30 | 0.1313 | 0.0044 | 0.0035 | 0.0133 (django__django-16950) | 0.0077 | 84,518 | 4,394 | 9.4 | 9.4 |

Against `baseline-v1`, per task: `tfidf-v1` +19,144 input tokens and +0.0007 USD; `embeddings-v1` +14,070 input tokens and +0.0006 USD. The 3 runs cost 0.3821 USD in all.

## Reuse

Reuse recall is the share of the golden set (existing functions the human patch calls) that the agent's patch calls, averaged over the tasks with a value.

| Run | Mean recall | Strict recall | Golden functions called | Tasks with recall 1 | Tasks with recall 0 | New functions | Near-duplicates |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `baseline-v1` | 0.72 | 0.68 | 38 of 57 | 19 | 6 | 3 | 0 |
| `tfidf-v1` | 0.69 | 0.56 | 39 of 57 | 18 | 7 | 2 | 0 |
| `embeddings-v1` | 0.65 | 0.56 | 36 of 57 | 17 | 8 | 3 | 0 |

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

The TF-IDF list held 3 golden functions on the tasks both runs cover: `tfidf-v1` called 2; `baseline-v1`, never shown the list, missed 1 of them, and `tfidf-v1` called 0 of those.

The embeddings list held 10 golden functions on the tasks both runs cover: `embeddings-v1` called 5; `baseline-v1`, never shown the list, missed 3 of them, and `embeddings-v1` called 0 of those.

## The 30 tasks

Each task is a real GitHub issue in an open-source Python project, fixed by the merged pull request linked here; the project's own hidden tests decide whether a patch resolves it. B, T and E are the baseline, TF-IDF and embedding runs.

| Task | Project | Real-world problem | Golden functions | Golden in a list | Resolved (B / T / E) | Recall (B / T / E) | Cost USD (B / T / E) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [sphinx-doc__sphinx-9591](https://github.com/sphinx-doc/sphinx/pull/9591) | sphinx-doc/sphinx | Sphinx docs: the type in a property's annotation is not turned into a link to that type's documentation. | 1 | none | ✓ / ✓ / ✓ | 1.00 / 1.00 / 1.00 | 0.0016 / 0.0030 / 0.0027 |
| [django__django-13810](https://github.com/django/django/pull/13810) | django/django | Django: a middleware that opts out with MiddlewareNotUsed leaves the request handler in a broken state under ASGI. | 1 | none | ✓ / ✓ / ✓ | 1.00 / 1.00 / 1.00 | 0.0019 / 0.0052 / 0.0022 |
| [sympy__sympy-13091](https://github.com/sympy/sympy/pull/13091) | sympy/sympy | SymPy: comparing a SymPy object with an unknown type returns False instead of NotImplemented, so the other object never gets to compare. | 1 | TF-IDF | ✗ / ✓ / ✗ | 0.00 / 0.00 / 0.00 | 0.0026 / 0.0075 / 0.0053 |
| [django__django-15629](https://github.com/django/django/pull/15629) | django/django | Django: a primary key's db_collation is not copied to the foreign keys that point at it, which breaks foreign-key constraints on MySQL. | 5 | embeddings | ✗ / ✗ / ✗ | 0.60 / 0.40 / 0.60 | 0.0056 / 0.0091 / 0.0034 |
| [psf__requests-2931](https://github.com/psf/requests/pull/2931) | psf/requests | Requests: sending a binary request body fails since version 2.9, because the body is converted to text first. | 1 | embeddings | ✓ / ✓ / ✓ | 1.00 / 1.00 / 1.00 | 0.0028 / 0.0030 / 0.0021 |
| [django__django-16950](https://github.com/django/django/pull/16950) | django/django | Django admin: saving a model with inline forms ignores a UUIDField's default value. | 1 | none | ✓ / ✓ / ✓ | 0.00 / 0.00 / 1.00 | 0.0078 / 0.0048 / 0.0133 |
| [sympy__sympy-21596](https://github.com/sympy/sympy/pull/21596) | sympy/sympy | SymPy: intersecting a complex image set with the real numbers gives wrong membership answers. | 4 | none | ✗ / ✗ / ✗ | 0.00 / 0.50 / 0.00 | 0.0038 / 0.0057 / 0.0072 |
| [django__django-14672](https://github.com/django/django/pull/14672) | django/django | Django: a many-to-many relation whose through_fields is a list cannot be hashed, so the model checks crash. | 1 | TF-IDF, embeddings | ✓ / ✓ / ✓ | 1.00 / 1.00 / 1.00 | 0.0013 / 0.0012 / 0.0011 |
| [django__django-13128](https://github.com/django/django/pull/13128) | django/django | Django ORM: subtracting two datetime fields in a query fails unless it is wrapped in an ExpressionWrapper. | 3 | embeddings | ✓ / ✓ / ✓ | 0.33 / 0.67 / 0.33 | 0.0052 / 0.0053 / 0.0043 |
| [django__django-15569](https://github.com/django/django/pull/15569) | django/django | Django ORM: unregistering a lookup does not clear the lookup cache, so the removed lookup still works. | 1 | embeddings | ✓ / ✓ / ✗ | 1.00 / 1.00 / 0.00 | 0.0008 / 0.0009 / 0.0039 |
| [django__django-15554](https://github.com/django/django/pull/15554) | django/django | Django ORM: two FilteredRelations with different filters on the same relation collapse into one join, so one filter is ignored. | 2 | none | ✓ / ✓ / ✓ | 0.50 / 0.50 / 0.50 | 0.0059 / 0.0063 / 0.0075 |
| [sphinx-doc__sphinx-8548](https://github.com/sphinx-doc/sphinx/pull/8548) | sphinx-doc/sphinx | Sphinx autodoc: the inherited-members option does not document attributes inherited from a base class. | 7 | none | ✗ / ✗ / ✗ | 0.57 / 0.57 / 0.57 | 0.0054 / 0.0097 / 0.0069 |
| [django__django-11820](https://github.com/django/django/pull/11820) | django/django | Django: the model check wrongly reports error E015 when Meta.ordering uses the pk of a related field. | 1 | none | ✗ / ✗ / ✗ | 1.00 / 1.00 / 1.00 | 0.0017 / 0.0019 / 0.0024 |
| [django__django-11740](https://github.com/django/django/pull/11740) | django/django | Django migrations: changing a UUIDField into a ForeignKey does not add a dependency on the other app's migration. | 1 | none | ✓ / ✓ / ✓ | 1.00 / 1.00 / 1.00 | 0.0062 / 0.0039 / 0.0034 |
| [sphinx-doc__sphinx-7748](https://github.com/sphinx-doc/sphinx/pull/7748) | sphinx-doc/sphinx | Sphinx autodoc: for overloaded methods, only the first signature in the docstring is picked up. | 2 | embeddings | ✗ / ✗ / ✗ | 1.00 / 1.00 / 1.00 | 0.0101 / 0.0136 / 0.0093 |
| [django__django-13794](https://github.com/django/django/pull/13794) | django/django | Django templates: the add filter returns an empty string when it joins a string with a lazy translated string. | 1 | none | ✗ / ✗ / ✗ | 0.00 / 0.00 / 0.00 | 0.0033 / 0.0030 / 0.0026 |
| [django__django-15930](https://github.com/django/django/pull/15930) | django/django | Django ORM: Case and When with a negated empty pk__in filter produce invalid SQL and crash. | 1 | none | ✓ / ✓ / ✓ | 1.00 / 0.00 / 1.00 | 0.0028 / 0.0027 / 0.0056 |
| [matplotlib__matplotlib-20676](https://github.com/matplotlib/matplotlib/pull/20676) | matplotlib/matplotlib | Matplotlib: the interactive SpanSelector forces the axes limits to include 0. | 2 | none | ✗ / ✗ / ✗ | 0.00 / 0.00 / 0.00 | 0.0065 / 0.0066 / 0.0068 |
| [django__django-15103](https://github.com/django/django/pull/15103) | django/django | Django templates: make the element_id argument of the json_script filter optional. | 2 | none | ✓ / ✓ / ✓ | 1.00 / 1.00 / 1.00 | 0.0017 / 0.0020 / 0.0014 |
| [django__django-13346](https://github.com/django/django/pull/13346) | django/django | Django ORM: an __in lookup on a JSONField key returns no rows on MySQL, Oracle and SQLite. | 1 | none | ✓ / ✓ / ✓ | 1.00 / 1.00 / 1.00 | 0.0033 / 0.0053 / 0.0051 |
| [pydata__xarray-7229](https://github.com/pydata/xarray/pull/7229) | pydata/xarray | xarray: xr.where with keep_attrs=True overwrites the coordinates' attributes with the variable's attributes. | 1 | none | ✗ / ✗ / ✗ | 1.00 / 1.00 / 0.00 | 0.0058 / 0.0059 / 0.0082 |
| [django__django-13809](https://github.com/django/django/pull/13809) | django/django | Django: add a --skip-checks option to the runserver command. | 2 | embeddings | ✓ / ✓ / ✓ | 1.00 / 1.00 / 1.00 | 0.0035 / 0.0026 / 0.0034 |
| [django__django-11066](https://github.com/django/django/pull/11066) | django/django | Django: renaming a content type in a migration saves it to the default database instead of the one being migrated. | 1 | TF-IDF | ✓ / ✓ / ✓ | 1.00 / 1.00 / 1.00 | 0.0008 / 0.0009 / 0.0008 |
| [django__django-14559](https://github.com/django/django/pull/14559) | django/django | Django ORM: make bulk_update() return the number of rows matched, as update() does. | 1 | none | ✓ / ✓ / ✓ | 1.00 / 1.00 / 1.00 | 0.0017 / 0.0016 / 0.0021 |
| [matplotlib__matplotlib-23314](https://github.com/matplotlib/matplotlib/pull/23314) | matplotlib/matplotlib | Matplotlib: set_visible(False) has no effect on 3D axes. | 1 | none | ✓ / ✓ / ✓ | 1.00 / 1.00 / 1.00 | 0.0031 / 0.0023 / 0.0015 |
| [django__django-14007](https://github.com/django/django/pull/14007) | django/django | Django ORM: database converters such as from_db_value are not applied to primary keys returned after an insert. | 7 | none | ✓ / ✓ / ✓ | 1.00 / 1.00 / 1.00 | 0.0035 / 0.0042 / 0.0028 |
| [django__django-15022](https://github.com/django/django/pull/15022) | django/django | Django admin: a changelist search with several words adds one SQL join per word, which makes the query very slow. | 1 | none | ✗ / ✗ / ✗ | 1.00 / 1.00 / 1.00 | 0.0045 / 0.0043 / 0.0042 |
| [django__django-13297](https://github.com/django/django/pull/13297) | django/django | Django: TemplateView passes URL arguments as lazy objects, which crash when used in a database filter. | 1 | none | ✗ / ✓ / ✗ | 0.00 / 0.00 / 0.00 | 0.0060 / 0.0076 / 0.0065 |
| [pytest-dev__pytest-10356](https://github.com/pytest-dev/pytest/pull/10356) | pytest-dev/pytest | pytest: a class that inherits from two marked base classes keeps only one base class's markers. | 2 | embeddings | ✗ / ✗ / ✗ | 0.50 / 1.00 / 0.50 | 0.0036 / 0.0046 / 0.0035 |
| [django__django-16333](https://github.com/django/django/pull/16333) | django/django | Django auth: UserCreationForm does not save the data of many-to-many form fields. | 1 | embeddings | ✓ / ✓ / ✓ | 1.00 / 0.00 / 0.00 | 0.0019 / 0.0011 / 0.0018 |

<!-- analysis:end -->
