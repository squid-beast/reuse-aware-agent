import json
import math
import os
import re
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, NoReturn

import minisweagent
import pytest
from minisweagent.agents.default import DefaultAgent
from minisweagent.config import get_config_from_spec
from minisweagent.exceptions import InterruptAgentFlow, LimitsExceeded, Submitted
from minisweagent.models import get_model
from minisweagent.models.utils.actions_toolcall import BASH_TOOL

from eval.metrics import AGENT_OUTCOMES
from integrations import agent_model, llm
from integrations import env as env_module

# Through the adapter, which loads LiteLLM offline first.
litellm = llm.litellm

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config" / "mini.yaml"
MODEL = "anthropic/claude-haiku-5-5"
TASK = "t-1"
MESSAGES = [{"role": "user", "content": "Say hi."}]
SUBMIT = "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && cat patch.txt"
PATCH = "diff --git a/x.py b/x.py\n"


class FakeCompletion:
    # As in test_llm.py: returns or raises the given outcomes in order and records each call's
    # arguments; with no outcomes left a call raises IndexError.
    def __init__(self, *outcomes: Any) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


class FakeEnvironment:
    # Stands in for mini-swe-agent's DockerEnvironment, never its LocalEnvironment, which runs
    # the commands on this machine with the whole environment, keys included.
    def __init__(self) -> None:
        self.commands: list[str] = []

    def execute(self, action: dict, cwd: str = "") -> dict[str, Any]:
        self.commands.append(action["command"])
        output = (
            f"COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n{PATCH}" if action["command"] == SUBMIT else ""
        )
        # DockerEnvironment._check_finished: the submit line ends the task.
        lines = output.lstrip().splitlines(keepends=True)
        if lines and lines[0].strip() == "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT":
            submission = "".join(lines[1:])
            raise Submitted(
                {
                    "role": "exit",
                    "content": submission,
                    "extra": {"exit_status": "Submitted", "submission": submission},
                }
            )
        return {"output": output, "returncode": 0, "exception_info": ""}

    def get_template_vars(self, **kwargs: Any) -> dict[str, Any]:
        return {}

    def serialize(self) -> dict:
        return {}


def _reply(
    command: str | None, call_id: str = "toolu_1", cost: float | None = 0.001, tokens_in: int = 100
) -> Any:
    # A real ModelResponse, as LiteLLM returns one; with no command, an answer without a tool call.
    message: dict[str, Any] = {"role": "assistant", "content": "THOUGHT: next step"}
    if command is not None:
        arguments = json.dumps({"command": command})
        message["tool_calls"] = [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": "bash", "arguments": arguments},
            }
        ]
    response = litellm.ModelResponse(
        model=MODEL,
        choices=[{"message": message, "finish_reason": "tool_calls" if command else "stop"}],
        usage={"prompt_tokens": tokens_in, "completion_tokens": 20, "total_tokens": tokens_in + 20},
    )
    # Set after construction: ModelResponse drops a hidden_params argument.
    response._hidden_params = {"response_cost": cost}
    return response


def _model(folder: Path, completion: Any = None, **overrides: Any) -> agent_model.AdapterModel:
    config = {
        "model_name": MODEL,
        "task_id": TASK,
        "run_dir": str(folder),
        "set_cache_control": "default_end",
        **overrides,
    }
    return agent_model.AdapterModel(completion=completion, **config)


def _from_config(config: dict, run_dir: Path, completion: Any) -> agent_model.AdapterModel:
    # The model block of config/mini.yaml as get_model passes it, plus what the runner sets.
    block = {k: v for k, v in config["model"].items() if k != "model_class"}
    return agent_model.AdapterModel(
        completion=completion, **block, task_id=TASK, run_dir=str(run_dir)
    )


def _rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _cache_marked(message: dict) -> bool:
    # set_cache_control marks a tool message itself and any other message's first content block.
    content = message["content"]
    return "cache_control" in message or (
        isinstance(content, list) and "cache_control" in content[0]
    )


def _clear_stop() -> None:
    agent_model.STOP_REASONS.clear()
    agent_model.STOP.clear()


@pytest.fixture(autouse=True)
def _isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    # require_env reads ROOT/.env and the cap counts every run under RUNS_ROOT: temporary ones
    # keep the real .env and runs/ out of every test.
    monkeypatch.setattr(env_module, "ROOT", tmp_path)
    monkeypatch.setattr(llm, "RUNS_ROOT", tmp_path / "runs")
    monkeypatch.setenv("SPEND_CAP_USD", "10")
    monkeypatch.delenv("LLM_CACHE_DIR", raising=False)
    _clear_stop()
    yield
    _clear_stop()


@pytest.fixture
def run_dir(tmp_path: Path) -> Path:
    return tmp_path / "runs" / "run-a"


def test_T19_agent_loop_matches_calls_jsonl(run_dir: Path) -> None:
    config = get_config_from_spec(CONFIG)
    # A tool call, an answer without one (a format error, billed all the same), the submit.
    fake = FakeCompletion(_reply("ls"), _reply(None), _reply(SUBMIT, "toolu_2"))
    env = FakeEnvironment()
    agent = DefaultAgent(_from_config(config, run_dir, fake), env, **config["agent"])

    assert agent.run("Fix the bug.") == {"exit_status": "Submitted", "submission": PATCH}
    assert env.commands == ["ls", SUBMIT]
    stats = agent.serialize()["info"]["model_stats"]
    rows = _rows(run_dir / "calls.jsonl")
    assert stats["api_calls"] == len(rows) == 3
    assert [(r["task_id"], r["step"]) for r in rows] == [(TASK, 1), (TASK, 2), (TASK, 3)]
    # The format error's cost reaches instance_cost too, or it would be 0.002.
    assert stats["instance_cost"] == pytest.approx(math.fsum(r["cost_usd"] for r in rows))
    assert stats["instance_cost"] == pytest.approx(0.003)
    for call in fake.calls:
        # Only the tools beside T11's arguments: no parallel_tool_calls, drop_params or other
        # model kwarg.
        assert {k: v for k, v in call.items() if k != "messages"} == {
            "model": MODEL,
            "timeout": 120,
            "max_tokens": config["model"]["max_tokens"],
            "num_retries": 0,
            "tools": [BASH_TOOL],
        }
        # The history's response dumps and timestamps stay out of the request; only the last
        # message carries the cache mark.
        assert all("extra" not in m for m in call["messages"])
        marks = [_cache_marked(m) for m in call["messages"]]
        assert marks[-1] and not any(marks[:-1])
    assert [len(call["messages"]) for call in fake.calls] == [2, 4, 5]


def test_T19_no_retry_above_the_adapter(run_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # mini-swe-agent's own retry() would call again after one 4 s wait: BadRequestError is not
    # among LitellmModel's abort exceptions. complete()'s cap of 3 attempts is T12's.
    monkeypatch.setenv("MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT", "2")
    bad = FakeCompletion(litellm.BadRequestError(message="boom", model=MODEL, llm_provider="x"))
    with pytest.raises(litellm.BadRequestError):
        _model(run_dir, bad).query(MESSAGES)
    assert len(bad.calls) == 1
    # A BadRequestError is not retried and requests no stop, unlike a refused key, account or
    # model (test_T19_a_refused_...).
    assert agent_model.stop_reason() is None


def test_T19_provider_outage_stops_the_batch(
    run_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # complete()'s waits cut to none, so backoff_sleep returns at once; T12 pins them.
    monkeypatch.setattr(llm, "_BACKOFF_S", 0.0)
    monkeypatch.setattr(llm, "_REJECTED_BACKOFF_S", 0.0)
    for cls in llm._RETRYABLE:
        _clear_stop()
        # APIError alone takes a status code.
        extra = {"status_code": 524} if cls is litellm.APIError else {}
        error = cls(message="boom", model=MODEL, llm_provider="anthropic", **extra)
        down = FakeCompletion(error, error, error)
        with pytest.raises(cls):
            _model(run_dir, down).query(MESSAGES)
        # Its 3 attempts are used up: every later task would meet the same outage.
        assert len(down.calls) == 3
        assert agent_model.STOP.is_set() and agent_model.STOP_REASONS == ["provider"], cls


def test_T19_a_cloudflare_524_stops_the_batch(
    run_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Anthropic's 520, 522 and 524 arrive as APIError, a provider outage like the mapped ones.
    monkeypatch.setattr(llm, "_BACKOFF_S", 0.0)
    error = litellm.APIError(
        status_code=524, message="timeout", model=MODEL, llm_provider="anthropic"
    )
    down = FakeCompletion(error, error, error)
    with pytest.raises(litellm.APIError):
        _model(run_dir, down).query(MESSAGES)
    assert len(down.calls) == 3
    assert agent_model.STOP.is_set() and agent_model.STOP_REASONS == ["provider"]


def test_T19_a_refused_key_account_or_model_stops_the_batch(
    run_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A key, account or model the provider refuses fails every later task the same way. Each is
    # raised once: not retried, and not booked as maybe billed.
    from litellm.llms.anthropic.common_utils import AnthropicError

    monkeypatch.setattr(llm, "_BACKOFF_S", 0.0)
    monkeypatch.setattr(llm, "_REJECTED_BACKOFF_S", 0.0)
    refused = {
        401: litellm.AuthenticationError,
        402: litellm.PaymentRequiredError,
        403: litellm.PermissionDeniedError,
        404: litellm.NotFoundError,
    }
    for status, cls in refused.items():
        _clear_stop()
        provider_error = AnthropicError(status_code=status, message="refused", headers={})
        try:
            litellm.exception_type(
                model=MODEL, custom_llm_provider="anthropic", original_exception=provider_error
            )
        except Exception as err:
            error = err
        assert type(error) is cls, status
        down = FakeCompletion(error, error, error)
        with pytest.raises(cls):
            _model(run_dir, down).query(MESSAGES)
        assert len(down.calls) == 1, cls
        assert agent_model.STOP.is_set() and agent_model.STOP_REASONS == ["provider"], cls
    assert not (run_dir / "unpriced.jsonl").exists()


def _torn_spend_row(run_dir: Path, mp: pytest.MonkeyPatch) -> FakeCompletion:
    other = run_dir.parent / "other" / "calls.jsonl"
    other.parent.mkdir(parents=True)
    other.write_text('{"cost_usd": 0.', encoding="utf-8")
    return FakeCompletion()


def _unreadable_runs(run_dir: Path, mp: pytest.MonkeyPatch) -> FakeCompletion:
    def walk_fails(root: Path) -> float:
        raise PermissionError(13, "Permission denied", str(root))

    mp.setattr(llm, "spent_usd", walk_fails)
    return FakeCompletion()


def _no_cap(run_dir: Path, mp: pytest.MonkeyPatch) -> FakeCompletion:
    # Neither exported nor in the (temporary) ROOT/.env.
    mp.delenv("SPEND_CAP_USD")
    return FakeCompletion()


# Faults of the adapter or the host, not of the task: each would fail every later task too.
ADAPTER_FAULTS: dict[str, tuple[Callable[[Path, pytest.MonkeyPatch], Any], type[Exception]]] = {
    "an answer LiteLLM could not price": (
        lambda run_dir, mp: FakeCompletion(_reply("ls", cost=None)),
        llm.CostUnknown,
    ),
    "an answer without token counts": (
        lambda run_dir, mp: FakeCompletion(_reply("ls", tokens_in=0)),
        llm.MissingUsage,
    ),
    "a torn spend row under runs/": (_torn_spend_row, ValueError),
    "SPEND_CAP_USD unset": (_no_cap, env_module.MissingEnv),
    "an unreadable folder under runs/": (_unreadable_runs, PermissionError),
}


@pytest.mark.parametrize("case", sorted(ADAPTER_FAULTS))
def test_T19_adapter_faults_stop_the_batch(
    case: str, run_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup, error = ADAPTER_FAULTS[case]
    with pytest.raises(error):
        _model(run_dir, setup(run_dir, monkeypatch)).query(MESSAGES)
    assert agent_model.STOP.is_set() and agent_model.STOP_REASONS == ["error"]


def test_T19_no_provider_error_is_an_oserror() -> None:
    # query() stops the batch on any OSError as a host fault, before it looks for a provider
    # error: no class it treats as one may be an OSError, or a provider outage would be one too.
    provider = (*llm._RETRYABLE, *agent_model._REFUSED)
    assert [c for c in provider if issubclass(c, OSError)] == []


def test_T19_stop_and_spend_cap(
    run_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Nothing in mini-swe-agent or this repo reads the class, only the exit message's extra.
    assert issubclass(agent_model.Stopped, InterruptAgentFlow)
    assert not issubclass(agent_model.Stopped, LimitsExceeded)
    assert "Stopped" not in AGENT_OUTCOMES
    exit_message = {
        "role": "exit",
        "content": "SIGTERM",
        "extra": {"exit_status": "Stopped", "submission": ""},
    }

    # A stop requested: no request starts, and the agent ends the task with that exit message;
    # its empty submission is what process_instance writes as the patch.
    agent_model.request_stop("SIGTERM")
    never_called = FakeCompletion()
    with pytest.raises(agent_model.Stopped) as stopped:
        _model(run_dir, never_called).query(MESSAGES)
    assert stopped.value.messages == (exit_message,)
    config = get_config_from_spec(CONFIG)
    traj = tmp_path / "t-1.traj.json"
    model = _from_config(config, run_dir, never_called)
    agent = DefaultAgent(model, FakeEnvironment(), **config["agent"], output_path=traj)
    assert agent.run("Fix the bug.") == {"exit_status": "Stopped", "submission": ""}
    saved = json.loads(traj.read_text(encoding="utf-8"))
    assert saved["messages"][-1] == exit_message
    assert (saved["info"]["exit_status"], saved["info"]["submission"]) == ("Stopped", "")
    assert never_called.calls == []
    assert not (run_dir / "calls.jsonl").exists()

    # The spend cap requests a stop for every other task, then reaches this one's agent.
    _clear_stop()
    monkeypatch.setenv("SPEND_CAP_USD", "0.000001")
    with pytest.raises(llm.SpendCapExceeded):
        _model(run_dir, never_called).query(MESSAGES)
    assert agent_model.STOP.is_set() and agent_model.STOP_REASONS == ["spend_cap"]
    assert never_called.calls == []

    # So does a fault of the adapter or the host, here an answer LiteLLM could not price, which
    # would fail every later task too.
    _clear_stop()
    monkeypatch.setenv("SPEND_CAP_USD", "10")
    with pytest.raises(llm.CostUnknown):
        _model(run_dir, FakeCompletion(_reply("ls", cost=None))).query(MESSAGES)
    assert agent_model.STOP_REASONS == ["error"]

    # A stop during complete()'s backoff: the timed-out attempt is booked and no retry starts.
    _clear_stop()
    calls: list[dict[str, Any]] = []

    def stop_then_time_out(**kwargs: Any) -> NoReturn:
        calls.append(kwargs)
        agent_model.request_stop("SIGTERM")
        raise litellm.Timeout(message="boom", model=MODEL, llm_provider="anthropic")

    started = time.monotonic()
    with pytest.raises(agent_model.Stopped):
        _model(run_dir, stop_then_time_out).query(MESSAGES)
    # At once: the backoff wakes on the stop instead of sleeping 2 s.
    # gstack-timing-ok: half the 2 s backoff it guards against; the path takes milliseconds here.
    assert time.monotonic() - started < 1.0
    assert len(calls) == 1
    # The unpriced answer above, then the timed-out attempt.
    assert [r["error"] for r in _rows(run_dir / "unpriced.jsonl")] == ["CostUnknown", "Timeout"]
    assert agent_model.STOP_REASONS == ["SIGTERM"]


def test_T19_refuses_what_it_would_drop(
    run_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Keys mini-swe-agent would drop without a word, and complete() forwards no model kwarg.
    for key, value in (
        ("model_kwargs", {"drop_params": True}),
        ("drop_params", True),
        ("temperature", 0.0),
        ("max_token", 100),
    ):
        with pytest.raises(ValueError, match=re.escape(f"['{key}']")):
            _model(run_dir, **{key: value})
    for field, value in (
        ("model_name", " "),
        ("task_id", ""),
        ("run_dir", ""),
        ("set_cache_control", "always"),
        ("max_tokens", 0),
    ):
        with pytest.raises(ValueError, match=field):
            _model(run_dir, **{field: value})
    # The response cache keeps no tool calls.
    monkeypatch.setenv("LLM_CACHE_DIR", str(tmp_path / "cache"))
    with pytest.raises(ValueError, match="LLM_CACHE_DIR"):
        _model(run_dir)
    monkeypatch.delenv("LLM_CACHE_DIR")
    # DefaultAgent passes no query argument; one from other code is refused, not dropped.
    never_called = FakeCompletion()
    with pytest.raises(TypeError, match="temperature"):
        _model(run_dir, never_called).query(MESSAGES, temperature=0)
    assert never_called.calls == []


def test_T19_loads_by_dotted_path(run_dir: Path) -> None:
    # As process_instance builds it: without model_class, get_model would fall back to
    # LitellmModel, which calls LiteLLM outside the spend cap and calls.jsonl.
    block = get_config_from_spec(CONFIG)["model"]
    model = get_model(config={**block, "task_id": TASK, "run_dir": str(run_dir)})
    assert type(model) is agent_model.AdapterModel
    assert model.config.model_name == "anthropic/claude-haiku-5-5"
    info = json.loads(json.dumps(model.serialize()))["info"]["config"]
    assert info["model_type"] == "integrations.agent_model.AdapterModel"
    assert info["model"]["task_id"] == TASK


# No MSWEA_* variable, or both exported empty, which mini-swe-agent reads as unset.
@pytest.mark.parametrize(
    "exported",
    [{}, {"MSWEA_GLOBAL_CONFIG_DIR": "", "MSWEA_SILENT_STARTUP": ""}],
    ids=["unset", "empty"],
)
def test_T19_import_sets_the_config_dir_first(exported: dict[str, str], tmp_path: Path) -> None:
    # A fresh process: the adapter alone loads no mini-swe-agent, and the model module points
    # mini-swe-agent at the checkout's ignored folder before it loads, so it neither prints its
    # banner nor creates or reads the user's config folder.
    code = (
        "import json, os, sys\n"
        "import integrations.llm\n"
        "before = 'minisweagent' in sys.modules\n"
        "import integrations.agent_model\n"
        "import minisweagent\n"
        "seen = {'before': before, 'msa_dir': str(minisweagent.global_config_dir)}\n"
        "seen |= {k: os.environ[k] for k in ('MSWEA_GLOBAL_CONFIG_DIR', 'MSWEA_SILENT_STARTUP')}\n"
        "sys.stderr.write(json.dumps(seen) + '\\n')\n"
    )
    home = tmp_path / "home"
    home.mkdir()
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env={"PATH": os.environ["PATH"], "HOME": str(home), **exported},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == ""
    assert json.loads(proc.stderr.strip().splitlines()[-1]) == {
        "before": False,
        "msa_dir": str(env_module.MSWEA_DIR),
        "MSWEA_GLOBAL_CONFIG_DIR": str(env_module.MSWEA_DIR),
        "MSWEA_SILENT_STARTUP": "1",
    }
    assert list(home.rglob("mini-swe-agent")) == []
    # In this process tests/conftest.py's temporary folder was set before any test module
    # imported mini-swe-agent, so the model module kept it.
    assert minisweagent.global_config_dir == Path(os.environ["MSWEA_GLOBAL_CONFIG_DIR"])
    assert minisweagent.global_config_dir != env_module.MSWEA_DIR
