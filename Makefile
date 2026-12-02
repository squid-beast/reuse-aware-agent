.PHONY: setup lint fmt test test-integration test-host smoke run status grade check-images eval lists scope report tasks blocks derived-blocks datasets round2-pool round2-blocks round2-datasets round2-gold round2-run round2-status round2-eval round2-models round2-models-eval

VARIANT ?= baseline
# First recipe line of a target that needs RUN: stops make, before any command, when RUN is empty.
need-run = $(if $(strip $(RUN)),,$(error RUN is not set: make $@ RUN=<run id>))

setup:
	uv sync
	uv run pre-commit install

lint:
	uv run --no-sync ruff check .
	uv run --no-sync ruff format --check .

fmt:
	uv run ruff check --fix .
	uv run ruff format .

# The status is written even when tests fail, and the target still exits with pytest's code.
# The old junit file goes first, so a run that writes none fails instead of reusing stale results.
test:
	rm -f reports/junit.xml
	uv run --no-sync pytest --junitxml=reports/junit.xml; code=$$?; \
	uv run --no-sync python -m eval.report status --suite unit && exit $$code

# This machine's integration tests; the x86_64 host's own are make test-host's.
test-integration:
	rm -f reports/junit-integration.xml
	uv run pytest -m integration --ignore=tests/integration/test_host.py --junitxml=reports/junit-integration.xml; code=$$?; \
	uv run python -m eval.report status --suite integration && exit $$code

# T26 after make check-images; T27 after make smoke and make grade RUN=smoke-v1. Refused off the
# host, so skips recorded elsewhere never replace the host's results.
test-host:
	@test "$$(uname -sm)" = "Linux x86_64" || { echo "make test-host runs on the x86_64 Linux host only" >&2; exit 1; }
	rm -f reports/junit-host.xml
	uv run --no-sync pytest -m integration tests/integration/test_host.py --junitxml=reports/junit-host.xml; code=$$?; \
	uv run --no-sync python -m eval.report status --suite host && exit $$code

# Paid: only after the owner's go-ahead. The first task of data/tasks.json; run id smoke-v1 unless RUN is set.
smoke:
	uv run --no-sync python -m integrations.runner run --variant baseline --run-id $(or $(RUN),smoke-v1) --smoke

# Paid: only after the owner's go-ahead. RUN required; VARIANT, TASKS=<a planned subset's tasks
# file>, INSTANCES=a,b and RERUN_OF=<run id> optional.
run:
	$(need-run)
	uv run --no-sync python -m integrations.runner run --variant $(VARIANT) --run-id $(RUN) $(if $(TASKS),--tasks $(TASKS)) $(if $(INSTANCES),--instances $(INSTANCES)) $(if $(RERUN_OF),--rerun-of $(RERUN_OF))

# Read-only and lock-free: any machine, also while the run goes on.
status:
	$(need-run)
	uv run --no-sync python -m integrations.runner status --run-id $(RUN)

grade:
	$(need-run)
	uv run --no-sync python -m integrations.grader grade --run-id $(RUN)

# Pulls each missing task image once, grades the gold patches, writes data/images.json.
check-images:
	uv run --no-sync python -m integrations.grader gold

# On the host, where the trajectories are: appends a final, graded run's rows to results/ once.
# TASKS: the tasks file the run ran (a planned subset's).
eval:
	$(need-run)
	uv run --no-sync python -m eval.metrics --run-dir runs/$(RUN) $(if $(TASKS),--tasks $(TASKS))

# Any machine with the task clones (GitHub): a final run's list uptake into results/lists.csv, from
# its committed preds.json and data/blocks/. LIST defaults to the run's variant; a baseline run
# needs one (the control).
lists:
	$(need-run)
	uv run --no-sync python -m eval.lists --run-dir runs/$(RUN) $(if $(LIST),--list $(LIST))

# Any machine with the task clones (GitHub): scope recall (E14) of a final run's patches into
# results/scope.csv, from its committed preds.json; without RUN, of every run in results/reuse.csv.
scope:
	uv run --no-sync python -m eval.scope $(if $(RUN),--run-dir runs/$(RUN))

report:
	uv run --no-sync python -m eval.report

# Needs network (GitHub, Hugging Face); resumable through .cache/golden.
tasks:
	uv run python -m eval.select_tasks --n 30 --seed 0 --out data/tasks.json

# Top 5 per task for both retrievers into data/blocks/, then the datasets. Needs network
# (GitHub, Hugging Face) and the embeddings group; vectors are cached in .cache/emb.
blocks:
	uv run python -m data.make_dataset --tasks data/tasks.json

# The planted (E05) and oracle lists from the committed embeddings list, then the datasets (PR 8).
# Needs network (GitHub, Hugging Face) and the embeddings group; reads the vectors in .cache/emb.
derived-blocks:
	uv run python -m data.make_dataset --tasks data/tasks.json --derived

# Round 2's candidates (docs/test-cases.md): every task whose audited golden set is not empty, in
# seed order; written only when the walk ends and round 2's audit (v1's, plus the rest) lists every
# one. Needs network.
round2-pool:
	uv run python -m eval.select_tasks --all --seed 0 --audit data/round2/golden_audit.json \
		--out data/round2/candidates.json

# Round 2's v1 embedding list and one usage example per listed function, for every candidate, into
# data/round2/blocks/. Needs network and the embeddings group; vectors are cached in .cache/emb.
round2-blocks:
	uv run python -m data.round2

# Round 2's datasets (baseline-r2, embeddings-r2, examples-r2, search-r2) from the committed
# blocks and the pinned rows, and its harness rows (Hugging Face), into data/datasets/round2/: no
# clone, no model, so the run host cannot change a list.
round2-datasets:
	uv run --no-sync python -m data.round2 --datasets-only

# x86_64 host only: gold-checks the candidates BATCH at a time (default 20), each batch's images
# pulled, graded and removed; data/round2/images.json after each batch, data/round2/tasks.json once
# every candidate has a verdict. Resumes from data/round2/images.json.
round2-gold:
	uv run --no-sync python -m integrations.round2 gold $(if $(BATCH),--batch $(BATCH))

# Paid: only after the owner's go-ahead. x86_64 host only. Round 2 from where it stands, task by
# task; MAX_TASKS=<n> ends once n more tasks are covered.
round2-run:
	uv run --no-sync python -m integrations.round2 run $(if $(MAX_TASKS),--max-tasks $(MAX_TASKS))

# Read-only and lock-free: any machine, also while the round runs.
round2-status:
	uv run --no-sync python -m integrations.round2 status

# Where the trajectories and the task clones are (the host, or a machine the run folders were
# copied to): one row per run of each covered task into results/round2/runs.csv, and
# results/round2/round.json. The round has ended when every task is covered or the last
# make round2-run stopped at spend_cap or ec2_hours; E15 to E18 settle in make report then.
round2-eval:
	uv run --no-sync python -m eval.round2

# Paid: only after the owner's go-ahead. x86_64 host only. E19 (docs/test-cases.md): round 2's
# first task once per variant with MODEL=sonnet-5-5 or MODEL=opus-5-5, within E19's own budget.
round2-models:
	uv run --no-sync python -m integrations.round2_models run --model $(MODEL)

# Where the trajectories and the task clones are: the rows of round 2's first task's runs and
# E19's, with each run's model and its find_existing use, into results/round2/models.csv.
round2-models-eval:
	uv run --no-sync python -m integrations.round2_models eval

# The datasets from the committed blocks and the pinned rows, and the harness rows of ADR 0003
# (Hugging Face): no clone, no model. The run host uses this, so its hardware cannot change a top 5.
datasets:
	uv run --no-sync python -m data.make_dataset --tasks data/tasks.json --datasets-only
