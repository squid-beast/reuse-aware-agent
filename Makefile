.PHONY: setup lint fmt test test-integration smoke report

setup:
	uv sync
	uv run pre-commit install

lint:
	uv run ruff check .
	uv run ruff format --check .

fmt:
	uv run ruff check --fix .
	uv run ruff format .

# The status is written even when tests fail, and the target still exits with pytest's code.
# The old junit file goes first, so a run that writes none fails instead of reusing stale results.
test:
	rm -f reports/junit.xml
	uv run pytest --junitxml=reports/junit.xml; code=$$?; \
	uv run python -m eval.report status --suite unit && exit $$code

test-integration:
	rm -f reports/junit-integration.xml
	uv run pytest -m integration --junitxml=reports/junit-integration.xml; code=$$?; \
	uv run python -m eval.report status --suite integration && exit $$code

smoke:
	@echo "make smoke runs on the x86_64 Linux host, from PR 7; nothing to run here." >&2
	@exit 1

report:
	uv run python -m eval.report
