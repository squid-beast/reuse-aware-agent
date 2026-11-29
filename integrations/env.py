import os
from collections.abc import Mapping, Sequence
from pathlib import Path

from dotenv import dotenv_values, load_dotenv

ROOT = Path(__file__).resolve().parent.parent
# mini-swe-agent's global config folder for every process of this checkout (ignored through
# .cache/): its import creates the folder and loads the .env in it, which must never be the
# user's own config folder, where its setup stores API keys.
MSWEA_DIR = ROOT / ".cache" / "mswea"
# Settings that must come from the process, never from .env: LiteLLM's import loads .env in its
# default DEV mode before it records its mode, so a .env that set these would hide that load from
# integrations.llm's import guard.
NOT_IN_DOTENV = ("LITELLM_MODE", "LITELLM_OFFLINE_MODE")


class MissingEnv(RuntimeError):
    pass


def require_env(keys: Sequence[str], env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return the values of `keys`, or raise MissingEnv naming every missing one.

    A key is missing when it is absent, empty or only whitespace. With env=None, loads the
    repo-root .env (never overriding variables already set) and reads os.environ; raises
    ValueError when that .env sets a key of NOT_IN_DOTENV. An explicit mapping is used alone, so
    tests never touch a real .env.
    """
    if env is None:
        path = ROOT / ".env"
        if refused := [k for k in dotenv_values(path) if k in NOT_IN_DOTENV]:
            raise ValueError(
                f"{path} sets {', '.join(refused)}: set them in the environment instead"
            )
        load_dotenv(path, override=False)
        env = os.environ
    missing = [k for k in keys if not env.get(k, "").strip()]
    if missing:
        raise MissingEnv(f"missing env: {', '.join(missing)}")
    return {k: env[k] for k in keys}
