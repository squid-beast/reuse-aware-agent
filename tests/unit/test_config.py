import copy
import math
from collections.abc import Callable
from typing import Any

import pytest
from minisweagent.config import builtin_config_dir, get_config_from_spec

from integrations import runner

# The file config/mini.yaml adapts, in the installed mini-swe-agent.
UPSTREAM = builtin_config_dir / "benchmarks" / "swebench.yaml"
# The keys config/mini.yaml may change from upstream's file. Gate A sets the two limits from the
# smoke run, and may raise max_tokens, so their values are free; the others must differ.
MAY_CHANGE = {
    ("agent", "step_limit"),
    ("agent", "cost_limit"),
    ("agent", "wall_time_limit_seconds"),
    ("environment", "run_args"),
    ("model", "model_class"),
    ("model", "model_name"),
    ("model", "model_kwargs"),
    ("model", "set_cache_control"),
    ("model", "max_tokens"),
}
MUST_CHANGE = MAY_CHANGE - {("agent", "step_limit"), ("agent", "cost_limit")}
TEMPLATES = (
    ("agent", "system_template"),
    ("agent", "instance_template"),
    ("model", "observation_template"),
    ("model", "format_error_template"),
)
_ABSENT = object()


def _config() -> dict:
    return get_config_from_spec(runner.CONFIG)


def _leaves(tree: dict, path: tuple[str, ...] = ()) -> dict[tuple[str, ...], Any]:
    leaves: dict[tuple[str, ...], Any] = {}
    for key, value in tree.items():
        if isinstance(value, dict) and value:
            leaves |= _leaves(value, (*path, key))
        else:
            leaves[(*path, key)] = value
    return leaves


def test_T21_config_is_valid_and_safe() -> None:
    runner.check_config(_config())


def test_T21_only_the_listed_keys_change() -> None:
    ours, upstream = _config(), get_config_from_spec(UPSTREAM)
    a, b = _leaves(ours), _leaves(upstream)
    # A leaf that differs, or that one file has and the other lacks, under its two-level key.
    changed = {p[:2] for p in a.keys() | b.keys() if a.get(p, _ABSENT) != b.get(p, _ABSENT)}
    assert changed <= MAY_CHANGE
    assert MUST_CHANGE <= changed
    for block, key in TEMPLATES:
        assert ours[block][key] == upstream[block][key]


def _set(block: str, key: str, value: Any) -> Callable[[dict], None]:
    def change(config: dict) -> None:
        config[block][key] = value

    return change


def _drop(block: str, key: str) -> Callable[[dict], None]:
    def change(config: dict) -> None:
        del config[block][key]

    return change


def _run_args(*extra: str) -> Callable[[dict], None]:
    return _set("environment", "run_args", ["--rm", "--pull=never", *extra])


def _env_var(name: str) -> Callable[[dict], None]:
    def change(config: dict) -> None:
        config["environment"]["env"][name] = "x"

    return change


def _top_level_run(config: dict) -> None:
    config["run"] = {"env_startup_command": "echo hi"}


# One broken copy per check: each change and a word the error must name.
BROKEN = {
    "agent key mini-swe-agent drops": (_set("agent", "max_iterations", 50), "max_iterations"),
    "agent output_path": (_set("agent", "output_path", "/tmp/t.traj.json"), "output_path"),
    "no step limit": (_set("agent", "step_limit", 0), "step_limit"),
    "no cost limit": (_set("agent", "cost_limit", 0), "cost_limit"),
    # A YAML .inf, which no task's cost ever reaches.
    "infinite cost limit": (_set("agent", "cost_limit", math.inf), "cost_limit"),
    "no wall-time limit": (_set("agent", "wall_time_limit_seconds", 0), "wall_time"),
    "wall time not below the container": (
        _set("agent", "wall_time_limit_seconds", 7200),
        "wall_time",
    ),
    "model_kwargs": (_set("model", "model_kwargs", {"drop_params": True}), "model_kwargs"),
    "sampling parameter": (_set("model", "temperature", 0.0), "temperature"),
    "task_id set": (_set("model", "task_id", "t-1"), "task_id"),
    "run_dir set": (_set("model", "run_dir", "runs/x"), "run_dir"),
    "no model_class": (_drop("model", "model_class"), "model_class"),
    "litellm model_class": (_set("model", "model_class", "litellm"), "model_class"),
    "another model": (_set("model", "model_name", "anthropic/claude-sonnet-4-5"), "model_name"),
    "no set_cache_control": (_drop("model", "set_cache_control"), "set_cache_control"),
    "forwarded key": (_set("environment", "forward_env", ["ANTHROPIC_API_KEY"]), "forward_env"),
    "bind mount -v": (_run_args("-v", "/:/host"), "run_args"),
    "bind mount --mount": (_run_args("--mount", "type=bind,src=/,dst=/host"), "run_args"),
    "env -e": (_run_args("-e", "ANTHROPIC_API_KEY"), "run_args"),
    "env file": (_run_args("--env-file", ".env"), "run_args"),
    "pulls": (_set("environment", "run_args", ["--rm"]), "run_args"),
    "secret env name": (_env_var("API_TOKEN"), "API_TOKEN"),
    "secret env name, lower case": (_env_var("db_password"), "db_password"),
    "local environment": (_set("environment", "environment_class", "local"), "environment_class"),
    "another cwd": (_set("environment", "cwd", "/"), "cwd"),
    "image set": (_set("environment", "image", "x:latest"), "image"),
    "executable set": (_set("environment", "executable", "podman"), "executable"),
    "top-level run block": (_top_level_run, "run"),
}


@pytest.mark.parametrize("case", sorted(BROKEN))
def test_T21_refuses_broken_configs(case: str) -> None:
    change, named = BROKEN[case]
    config = copy.deepcopy(_config())
    change(config)
    with pytest.raises(ValueError, match=named):
        runner.check_config(config)
