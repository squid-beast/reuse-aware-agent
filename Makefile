.PHONY: setup lint fmt test test-integration smoke

setup:
	uv sync
	uv run pre-commit install

lint:
	uv run ruff check .
	uv run ruff format --check .

fmt:
	uv run ruff format .
	uv run ruff check --fix .

# Make exits with pytest's code.
test:
	uv run pytest --junitxml=reports/junit.xml

test-integration:
	uv run pytest -m integration --junitxml=reports/junit-integration.xml

smoke:
	@echo "make smoke runs on the x86_64 Linux host, from PR 7; nothing to run here." >&2
	@exit 1
