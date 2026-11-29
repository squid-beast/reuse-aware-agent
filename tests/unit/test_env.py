from pathlib import Path

import pytest

from integrations import env as env_module
from integrations.env import MissingEnv, require_env


def test_T10_missing_key_fails_at_start() -> None:
    env = {"ANTHROPIC_API_KEY": "", "SPEND_CAP_USD": " \t\n", "SET": "x"}
    with pytest.raises(MissingEnv) as err:
        require_env(["ANTHROPIC_API_KEY", "MODEL", "SPEND_CAP_USD", "SET"], env)
    # Empty, absent and whitespace-only keys are all named, in order; the set key is not.
    assert str(err.value) == "missing env: ANTHROPIC_API_KEY, MODEL, SPEND_CAP_USD"


def test_T10_present_key_passes() -> None:
    assert require_env(["ANTHROPIC_API_KEY"], {"ANTHROPIC_API_KEY": "k", "X": "y"}) == {
        "ANTHROPIC_API_KEY": "k"
    }


def test_T10_env_file_loads_without_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A temp .env stands in for the repo-root one, which the test never touches.
    (tmp_path / ".env").write_text("RAA_FROM_FILE=file\nRAA_ALREADY_SET=file\n", encoding="utf-8")
    monkeypatch.setattr(env_module, "ROOT", tmp_path)
    # setenv before delenv, so pytest also removes the value load_dotenv adds.
    monkeypatch.setenv("RAA_FROM_FILE", "placeholder")
    monkeypatch.delenv("RAA_FROM_FILE")
    monkeypatch.setenv("RAA_ALREADY_SET", "shell")

    assert require_env(["RAA_FROM_FILE", "RAA_ALREADY_SET"]) == {
        "RAA_FROM_FILE": "file",
        "RAA_ALREADY_SET": "shell",
    }


@pytest.mark.parametrize("key", ["LITELLM_MODE", "LITELLM_OFFLINE_MODE"])
def test_env_file_must_not_set_litellm_settings(
    key: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # LiteLLM loads .env in DEV mode before it records its mode, so a .env that set these would
    # hide that load from the adapter's import guard.
    (tmp_path / ".env").write_text(f"SPEND_CAP_USD=1\n{key}=PRODUCTION\n", encoding="utf-8")
    monkeypatch.setattr(env_module, "ROOT", tmp_path)
    with pytest.raises(ValueError, match=f"sets {key}: set them in the environment instead"):
        require_env(["SPEND_CAP_USD"])
