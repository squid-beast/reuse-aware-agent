# reuse-aware-agent

POC A: do coding agents reuse existing repository functions? On SWE-bench Verified, the same agent runs with and without a list of the top 5 existing functions for the issue. Does it call what the human patch reused, duplicate less, and still resolve the task? Research repo, public.

## Stack and architecture
- Python 3.11 (`.python-version`). uv is the one package manager; `uv.lock` is the one lockfile, and `[tool.uv] exclude-newer = "2026-11-13T00:00:00Z"` keeps every resolved package at least two weeks old (ADR 0001).
- Top-level packages `integrations/`, `index/`, `eval/`, `data/`; no `src/`, no database, no deploy. Makefile targets are the entry points.
- Agent: mini-swe-agent with `anthropic/claude-haiku-5-5`. Every model call goes through the LLM adapter in `integrations/` (PR 2); mini-swe-agent reaches it through `integrations/agent_model.py` (PR 7). Baseline and reuse-aware variants differ only in `problem_statement`.
- Data: `princeton-nlp/SWE-bench_Verified`, split `test`, revision `c104f840cc67f8b6eec6f759ebc8b2693d585d4a` (500 rows; `FAIL_TO_PASS` and `PASS_TO_PASS` are JSON strings). Rows are never committed.
- Grading: swebench 5.0.2 (group `harness`) on an x86_64 Linux host, on `SWE-bench/SWE-bench_Verified` at revision `78f471bf655a3137b2e8a75af1501690ec009ec3`, saved by `make datasets` and checked against the pinned rows before every grade (ADR 0003); not sb-cli (ADR 0001).
- Directory map, flow, external services, Makefile targets and gotchas: [ARCHITECTURE.md](ARCHITECTURE.md).

## Pins
Checked at source on 2026-11-29. Add a dependency only when a task needs it; pin it exactly and justify it in the PR.
- litellm 1.109.1 (never 1.82.7 or 1.82.8) · datasets 5.2.0 · scikit-learn 1.9.1 · sentence-transformers 6.3.0 · einops 0.8.2 · python-dotenv 1.2.4 · mini-swe-agent 2.4.6 · swebench 5.0.2 (harness group)
- Imported directly, pinned at the versions uv.lock resolved: httpx 0.28.1 · numpy 2.4.6 · pyarrow 26.0.1 · torch 2.15.0, huggingface-hub 1.33.0, safetensors 0.8.0 (embeddings group)
- pytest 9.2.0 · ruff 0.17.5 · pre-commit 4.7.0 · actions/checkout v7.0.1 · astral-sh/setup-uv v10.3.3 · gitleaks v8.30.1 (pre-commit hook `gitleaks`)
- `nomic-ai/CodeRankEmbed` at revision `3c4b60807d71f79b43f3c4363786d9493691f8b1` (MIT). Query prefix: "Represent this query for searching relevant code: ". `trust_remote_code=True` only with that revision.

## Conventions
- ruff check and ruff format: line length 100, rules E, F, I, UP, B. `make fmt` fixes, `make lint` checks.
- Type hints on every function signature. Docstrings on public functions only. Comments say why, not what.
- Fail loudly: validate env at startup (`integrations.env.require_env`); raise on a missing field or an unknown cost; never return 0 or an empty result silently.
- JSON logs. Fixed seeds for every sample and shuffle.
- Every result number (this repo's own measurements) in README.md, `paper/` and `docs/` comes from files in the repo through `make report` (offline, no `.env`). Never type a result by hand.
- Same model, config, limits and versions for every variant.
- The LLM response cache is on only when `LLM_CACHE_DIR` is set. Experiment runs leave it unset, so run-to-run spread stays visible.

## Testing
- `make test` runs `tests/unit/`: no network, no Docker, no API key; fakes only.
- Slow or network tests carry `@pytest.mark.integration`. `make test-integration` runs them; CI never does. `make test-host` runs `tests/integration/test_host.py` on the x86_64 host only; `make test-integration` leaves it out.
- A test name carries its id from `docs/test-cases.md` (`test_T10_...`), so `make test` can record a status per id.
- Unit tests must not import embeddings-group packages or skip by platform (the CI drift check compares statuses).
- A task is done when its tests pass, `make report` has run, and one line is on top of `results/LOG.md` (`YYYY-MM-DD · what changed`). Then commit.

## Git workflow
- One commit per task. Subject at most 50 characters, imperative, plain: no prefix, no emoji. Body: 1 to 3 plain lines with the test ids.
- No `Co-Authored-By`, no "Generated with", no session link. `.claude/settings.json` turns attribution off; AI use is stated in the README.
- Stacked PRs: PR k branches from PR k−1 and targets it; PR 1 targets `main`. Every PR body follows `.github/pull_request_template.md`.
- The owner merges. Claude never merges, never pushes to `main`, never force-pushes.

## Security
- Never read, print or copy `.env`. `.claude/settings.json` denies `Read(./.env)` and `Read(./.env.*)`, which also hides `.env.example` from the Read tool. Secrets live only in `.env`; `.env.example` holds placeholders.
- No paid model or API call without the owner's go-ahead. Tests use fakes.
- Spend cap (PR 2): cumulative cost is the sum of `cost_usd` over every `runs/**/calls.jsonl` plus `estimate_usd` over every `runs/**/unpriced.jsonl` (the worst case of each call that may have been billed but has no priced row). A call is refused when cumulative cost plus its worst-case estimate would exceed `SPEND_CAP_USD`.
- Agent bash runs only inside the SWE-bench task containers on the x86_64 Linux host: `--pull=never`, nothing forwarded, no host mounts (`check_config`, T21). Never pull SWE-bench images on the Mac.
- No secrets, keys or credentials in the repo; the gitleaks pre-commit hook checks staged changes. No client code.
- Public data only. No personal material in the repo.
