import os
from collections.abc import Mapping, Sequence
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent


class MissingEnv(RuntimeError):
    pass


def require_env(keys: Sequence[str], env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return the values of `keys`, or raise MissingEnv naming every missing one.

    A key is missing when it is absent, empty or only whitespace. With env=None, loads the
    repo-root .env (never overriding variables already set) and reads os.environ. An explicit
    mapping is used alone, so tests never touch a real .env.
    """
    if env is None:
        load_dotenv(ROOT / ".env", override=False)
        env = os.environ
    missing = [k for k in keys if not env.get(k, "").strip()]
    if missing:
        raise MissingEnv(f"missing env: {', '.join(missing)}")
    return {k: env[k] for k in keys}
