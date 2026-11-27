import pytest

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
