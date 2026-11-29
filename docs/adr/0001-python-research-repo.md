# 0001. Python research repo, uv lockfile, local grading

Status: Accepted, 2026-11-27. Amended by [0003](0003-harness-rows.md): the grading command and the row check.

## Context
The owner's default stack is a Next.js app with a database and a deploy pipeline. This project is a research harness instead: it runs an agent over SWE-bench Verified tasks, grades the patches and turns run files into tables. It has no UI, no users and nothing to deploy, and the tools it needs (the SWE-bench harness, mini-swe-agent, LiteLLM, scikit-learn, sentence-transformers, Hugging Face `datasets`) are Python libraries.

The hosted grader, sb-cli, cannot be relied on: its API returns HTTP 500 when a key is requested ("gen-api-key returns HTTP 500 after cooldown", https://github.com/SWE-bench/sb-cli/issues/38, open).

The Hugging Face card for SWE-bench Verified declares no licence.

## Decision
- A Python 3.11 research repo. Top-level packages `integrations/`, `index/`, `eval/` and `data/`; no `src/` layout, no database, no deployment. Results are files, and Makefile targets are the entry points.
- uv is the one package manager and `uv.lock` the one lockfile. Dependencies are pinned exactly, and `[tool.uv] exclude-newer = "2026-11-13T00:00:00Z"` limits resolution to packages uploaded before that date, so every resolved package is at least two weeks old.
- Grading uses the official SWE-bench harness, run later on an x86_64 Linux host with Docker: `swebench eval verified -p <preds> --run-id <id> -j 2`. sb-cli is not used.
- Dataset rows are not committed. The pipeline reads `princeton-nlp/SWE-bench_Verified`, split `test`, at revision `c104f840cc67f8b6eec6f759ebc8b2693d585d4a`, and writes what it derives under `data/datasets/`, which git ignores.

## Consequences
- Imports work from the repo root without packaging (`[tool.uv] package = false`, pytest `pythonpath = ["."]`).
- The Next.js house tooling does not apply; ruff, pytest and pre-commit with gitleaks replace it.
- A package released after the `exclude-newer` date cannot enter the lock until the date is moved on purpose, in its own PR.
- Grading costs compute time on the x86_64 host, not API money. Nothing is graded on the Mac.
- The harness's `verified` alias names `SWE-bench/SWE-bench_Verified` (SWE-bench CLI reference), not the pinned `princeton-nlp` copy; when grading lands, its instance ids are checked against the pinned rows.
- The repo carries no data of unclear licence, and anyone can rebuild the datasets from the pinned revision.
