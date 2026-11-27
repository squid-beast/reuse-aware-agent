# Log

Newest first. One line per task: date · what changed.

- 2026-11-27 · PR 3 re-review fix: a `git apply` that times out or is ended by a signal (an OOM kill) now stops task selection (`git failed: <instance_id>`) and caches nothing, instead of becoming a cached `patch error` skip; git errors carry git's exit status; no golden set changed (the selection rerun logged no patch error), so `EXTRACTOR_VERSION` stays 2 and `data/tasks.json` is unchanged
- 2026-11-27 · Task 3.2 review fixes: a patch that does not parse or apply is a cached `patch error` skip with its error logged; any other git failure stops the walk (`git failed: <instance_id>`) and caches nothing; cache entries are written atomically and stamped with the extractor version and dataset revision, so stale ones are recomputed; the rerun with builtin-type method names filtered examined 82 tasks (52 with an empty reuse set) to keep 30, 7 left and 7 joined; `data/tasks.json` gains `extractor_version` and `reuse_unfiltered`
- 2026-11-27 · Task 3.1 review fixes: a builtin-type method name (`join`, `get`, `append`, ...) counts as reuse only when called on `self`, `cls`, `super()` or a name imported from the repo, with the old set kept as `reuse_unfiltered` (`EXTRACTOR_VERSION` 2); CRLF patches parse, C-quoted or prefix-less paths raise `PatchError`; git calls abort on a stalled transfer and time out after 30 min; `ensure_clone` accepts only `owner/name`, an existing path or a `file://` URL; README, ARCHITECTURE and paper list every drop; T01–T03 pass
- 2026-11-27 · task selection (`eval/select_tasks.py`, `make tasks`): seeded walk over SWE-bench Verified, first 30 tasks with a non-empty golden set (67 examined, 37 with an empty reuse set) saved to `data/tasks.json`; `datasets` 5.2.0 added
- 2026-11-27 · golden reuse extractor (`eval/golden_reuse.py`): the repo functions a patch calls on its added lines that existed at `base_commit` and that it does not define anew (builtins, dunders and calls through standard-library or third-party imports left out), plus `reuse_strict`, new functions, skipped files and partial clones under `.cache/repos`; T01–T03 pass
- 2026-11-27 · tests ignore pydantic ReadOnly warnings from LiteLLM types
- 2026-11-27 · Task 2.1 review fixes: importing LiteLLM no longer loads `.env` (`LITELLM_MODE=PRODUCTION`), every failed model-call attempt logs a JSON line, README `llm_calls` counts completed calls; T11–T16 pass
- 2026-11-27 · LiteLLM adapter (litellm 1.109.1): one call path with timeout, at most 3 attempts with backoff, a spend cap over every `runs/**/calls.jsonl`, an opt-in JSON cache and a `calls.jsonl` row and JSON log line per call; T11–T16 pass
- 2026-11-27 · PR 1 review fixes: PR template heading, full Retrieval First citation, `uv lock --check` in CI, uv pinned to 0.12.3, unknown test ids fail `make report`, failure-path tests, wording; T10 and T17 pass
- 2026-11-27 · README in the results-first order, test cases, results files, paper skeleton and `make report`; T17 passes
- 2026-11-27 · CI with ruff, pytest and a report drift check; PR template; gitleaks pre-commit hook
- 2026-11-27 · Python 3.11 uv project with ruff, pytest and pre-commit; env check; T10 passes
- 2026-11-27 · CLAUDE.md, ARCHITECTURE.md, ADR 0001 and Claude settings (attribution off, `.env` reads denied)
