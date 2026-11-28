import os

import pytest


@pytest.fixture(autouse=True)
def _hermetic_git(monkeypatch: pytest.MonkeyPatch) -> None:
    # The user's git config (signing, hooks, line endings) must not reach the test repos; fixed
    # names and dates give the same commit ids on every run.
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    for who in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{who}_NAME", "Fixture")
        monkeypatch.setenv(f"GIT_{who}_EMAIL", "fixture@example.com")
        monkeypatch.setenv(f"GIT_{who}_DATE", "@1767225600 +0000")
