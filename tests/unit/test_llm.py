import json
import math
import os
import subprocess
import sys
import threading
from dataclasses import asdict
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NoReturn

import httpx
import pytest

from integrations import env as env_module
from integrations import llm
from integrations.env import MissingEnv

# Through the adapter, which turns on LiteLLM's offline mode before LiteLLM loads.
litellm = llm.litellm

ROOT = Path(__file__).resolve().parents[2]
MODEL = "anthropic/claude-haiku-5-5"
MESSAGES = [{"role": "user", "content": "Say hi."}]
ROW_KEYS = {
    "task_id",
    "step",
    "started_at",
    "latency_ms",
    "tokens_in",
    "tokens_out",
    "cost_usd",
    "cached",
    "model",
}
UNPRICED_KEYS = {"task_id", "step", "started_at", "error", "estimate_usd"}
# A tool schema of the shape mini-swe-agent sends (its BASH_TOOL).
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Execute a bash command",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string", "description": "The command"}},
                "required": ["command"],
            },
        },
    }
]
# What T11 pins as the arguments of a call without tools.
T11_CALL = {
    "model": MODEL,
    "messages": MESSAGES,
    "timeout": 120,
    "max_tokens": 4096,
    "num_retries": 0,
}


class FakeCompletion:
    # Stands in for litellm.completion: returns or raises the given outcomes in order. With no
    # outcomes left, a call raises IndexError, so a fake built empty must never be called.
    def __init__(self, *outcomes: Any) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def _response(
    tokens_in: int = 11, tokens_out: int = 7, cost: float | None = 0.0042, content: str = "hi"
) -> Any:
    response = litellm.ModelResponse(
        model=MODEL,
        choices=[{"message": {"role": "assistant", "content": content}}],
        usage={
            "prompt_tokens": tokens_in,
            "completion_tokens": tokens_out,
            "total_tokens": tokens_in + tokens_out,
        },
    )
    # Set after construction: ModelResponse drops a hidden_params argument.
    response._hidden_params = {"response_cost": cost}
    return response


def _call(run_dir: Path, fake: FakeCompletion, step: int = 1, **kwargs: Any) -> Any:
    return llm.complete(
        MESSAGES,
        model=kwargs.pop("model", MODEL),
        run_dir=run_dir,
        task_id="t-1",
        step=step,
        completion=fake,
        **kwargs,
    )


def _rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _write_costs(path: Path, costs: list[float]) -> None:
    path.parent.mkdir(parents=True)
    path.write_text("".join(json.dumps({"cost_usd": c}) + "\n" for c in costs), encoding="utf-8")


def _worst() -> float:
    # What the cap check estimates for one _call at the default max_tokens.
    return llm._worst_case_usd(MODEL, MESSAGES, 4096)


def _counted_at_worst_case(
    run_dir: Path, error: str, n: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The provider answered each of the n calls, so each was billed: one unpriced row per call,
    # at the worst case its cap check estimated.
    rows = _rows(run_dir / "unpriced.jsonl")
    assert [(r["task_id"], r["step"], r["error"], r["estimate_usd"]) for r in rows] == [
        ("t-1", 1, error, _worst())
    ] * n
    for row in rows:
        assert set(row) == UNPRICED_KEYS
        assert datetime.fromisoformat(row["started_at"]).utcoffset() == timedelta(0)
    # The next call's cap check counts them: room for n + 0.5 worst cases leaves none for it.
    monkeypatch.setenv("SPEND_CAP_USD", str((n + 0.5) * _worst()))
    never_called = FakeCompletion()
    with pytest.raises(llm.SpendCapExceeded):
        _call(run_dir, never_called)
    assert never_called.calls == []


@pytest.fixture
def run_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    # require_env reads ROOT/.env; a temp root keeps the real .env out of every test.
    monkeypatch.setattr(env_module, "ROOT", tmp_path)
    # The cap counts every run under RUNS_ROOT; a temp one keeps the repo's runs/ out of it.
    monkeypatch.setattr(llm, "RUNS_ROOT", tmp_path / "runs")
    monkeypatch.setenv("SPEND_CAP_USD", "10")
    monkeypatch.delenv("LLM_CACHE_DIR", raising=False)
    return tmp_path / "runs" / "run-a"


def test_litellm_loads_offline() -> None:
    # Imported here, after the adapter: a top-level import would load LiteLLM first, online.
    from litellm.litellm_core_utils.get_model_cost_map import get_model_cost_map_source_info

    # Forced local means LiteLLM never tried GitHub for its price map; a failed fetch that
    # fell back to the bundled map would also say "local", but not forced.
    assert get_model_cost_map_source_info()["is_env_forced"] is True
    # The same import read LITELLM_MODE into litellm_mode. In "DEV", its default, the import
    # would also have loaded the first .env above site-packages: the repo's real one.
    assert litellm.litellm_mode == "PRODUCTION"


def _import_after_litellm(offline: str | None, mode: str) -> subprocess.CompletedProcess[str]:
    # A module that imports LiteLLM before the adapter has its settings fixed first, so
    # setdefault would change nothing. The price map stays bundled and the .env unread here
    # (LITELLM_MODE is never DEV).
    env = {k: v for k, v in os.environ.items() if k not in ("LITELLM_OFFLINE_MODE", "LITELLM_MODE")}
    env |= {"LITELLM_LOCAL_MODEL_COST_MAP": "True", "LITELLM_MODE": mode}
    if offline is not None:
        env["LITELLM_OFFLINE_MODE"] = offline
    return subprocess.run(
        [sys.executable, "-c", "import litellm; import integrations.llm"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


@pytest.mark.parametrize(("offline", "mode"), [(None, "PRODUCTION"), ("true", "TEST")])
def test_litellm_imported_first_is_refused(offline: str | None, mode: str) -> None:
    # Either setting missing is refused: offline mode unset, or a mode other than PRODUCTION.
    proc = _import_after_litellm(offline, mode)
    assert proc.returncode == 1, proc.stderr
    last = proc.stderr.strip().splitlines()[-1]
    assert last.startswith("RuntimeError: ")
    assert "LITELLM_OFFLINE_MODE=true" in last and "LITELLM_MODE=PRODUCTION" in last


@pytest.mark.parametrize("offline", ["true", "True", " TRUE "])
def test_litellm_imported_first_with_both_settings_loads(offline: str) -> None:
    # The way out for an entry point that imports LiteLLM first (mini-swe-agent, PR 7): export
    # both settings before anything loads. Offline mode is read as LiteLLM reads it.
    proc = _import_after_litellm(offline, "PRODUCTION")
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize(
    ("variable", "value"), [("LITELLM_MODE", "DEV"), ("LITELLM_OFFLINE_MODE", "false")]
)
def test_preset_online_or_dev_settings_are_refused(variable: str, value: str) -> None:
    # Exported before the adapter loads (a shell, CI), so setdefault would keep them and
    # LiteLLM's import would load the .env or fetch prices online. The .env stays unread: the
    # stand-in load_dotenv stops the process before it reads a file, and the price map is local.
    code = (
        "import dotenv\n"
        "def stop(*args, **kwargs):\n"
        "    raise SystemExit('litellm called load_dotenv')\n"
        "dotenv.load_dotenv = stop\n"
        "import integrations.llm\n"
    )
    env = {k: v for k, v in os.environ.items() if k not in ("LITELLM_OFFLINE_MODE", "LITELLM_MODE")}
    env |= {"LITELLM_LOCAL_MODEL_COST_MAP": "True", variable: value}
    proc = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120
    )
    assert proc.returncode == 1, proc.stderr
    assert proc.stderr.strip().splitlines()[-1].startswith("RuntimeError: ")
    assert "load_dotenv" not in proc.stderr


def test_real_litellm_loaded_online_is_refused() -> None:
    # The real LiteLLM, loaded in PRODUCTION mode but online: it tries the price map URL (a
    # closed local port, so no traffic leaves the machine) and falls back to the bundled map,
    # not forced. Setting offline mode afterwards cannot undo that.
    code = (
        "import os, litellm; os.environ['LITELLM_OFFLINE_MODE'] = 'true'; import integrations.llm"
    )
    # No proxy either, from the environment or (on macOS) the system settings: NO_PROXY=* keeps
    # the request to the local port.
    dropped = ("LITELLM_OFFLINE_MODE", "LITELLM_MODE", "LITELLM_LOCAL_MODEL_COST_MAP")
    env = {
        k: v for k, v in os.environ.items() if k not in dropped and not k.lower().endswith("_proxy")
    }
    env |= {"LITELLM_MODE": "PRODUCTION", "LITELLM_MODEL_COST_MAP_URL": "http://127.0.0.1:9/m.json"}
    env |= {"NO_PROXY": "*", "no_proxy": "*"}
    proc = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120
    )
    assert proc.returncode == 1, proc.stderr
    assert proc.stderr.strip().splitlines()[-1].startswith("RuntimeError: ")


@pytest.mark.parametrize("source", ["remote", "no-key", "unknown"])
def test_litellm_loaded_online_is_refused_whatever_is_set_after(source: str) -> None:
    # A stand-in LiteLLM loaded in PRODUCTION mode whose price map came from GitHub, or whose
    # record lacks the field, or that keeps no record: setting offline mode afterwards cannot
    # undo that fetch.
    info = {"remote": "{'is_env_forced': False}", "no-key": "{}"}.get(source, "")
    record = (
        "info = types.ModuleType('litellm.litellm_core_utils.get_model_cost_map'); "
        f"info.get_model_cost_map_source_info = lambda: {info}; "
        "sys.modules['litellm.litellm_core_utils'] = "
        "types.ModuleType('litellm.litellm_core_utils'); "
        "sys.modules['litellm.litellm_core_utils.get_model_cost_map'] = info; "
        if info
        else ""
    )
    code = (
        "import sys, types; fake = types.ModuleType('litellm'); "
        f"fake.litellm_mode = 'PRODUCTION'; sys.modules['litellm'] = fake; {record}"
        "import integrations.llm"
    )
    env = {**os.environ, "LITELLM_OFFLINE_MODE": "true", "LITELLM_MODE": "PRODUCTION"}
    proc = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120
    )
    assert proc.returncode == 1, proc.stderr
    assert proc.stderr.strip().splitlines()[-1].startswith("RuntimeError: ")


def test_litellm_loaded_in_dev_mode_is_refused_whatever_is_set_after() -> None:
    # LiteLLM keeps the mode it loaded in: a DEV-mode load has read the .env already, and
    # setting the variables afterwards cannot undo that. A stand-in module keeps the .env unread.
    code = (
        "import sys, types; fake = types.ModuleType('litellm'); fake.litellm_mode = 'DEV'; "
        "sys.modules['litellm'] = fake; import integrations.llm"
    )
    env = {**os.environ, "LITELLM_OFFLINE_MODE": "true", "LITELLM_MODE": "PRODUCTION"}
    proc = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120
    )
    assert proc.returncode == 1, proc.stderr
    assert proc.stderr.strip().splitlines()[-1].startswith("RuntimeError: ")


def test_T11_records_timing_tokens_cost(run_dir: Path, caplog: pytest.LogCaptureFixture) -> None:
    fake = FakeCompletion(_response(11, 7, 0.0042), _response(20, 3, 0.001))
    first = _call(run_dir, fake, step=1)
    _call(run_dir, fake, step=2)

    assert first.choices[0].message.content == "hi"
    # The timeout reaches LiteLLM; its own retries stay off, so every attempt is counted here.
    assert fake.calls[0] == {
        "model": MODEL,
        "messages": MESSAGES,
        "timeout": 120,
        "max_tokens": 4096,
        "num_retries": 0,
    }
    rows = _rows(run_dir / "calls.jsonl")
    assert [(r["step"], r["tokens_in"], r["tokens_out"], r["cost_usd"]) for r in rows] == [
        (1, 11, 7, 0.0042),
        (2, 20, 3, 0.001),
    ]
    for row in rows:
        assert set(row) == ROW_KEYS
        assert asdict(llm.CallRecord(**row)) == row
        assert (row["task_id"], row["model"], row["cached"]) == ("t-1", MODEL, False)
        assert isinstance(row["latency_ms"], float) and row["latency_ms"] >= 0
        assert datetime.fromisoformat(row["started_at"]).utcoffset() == timedelta(0)
    assert llm.spent_usd(run_dir.parent) == pytest.approx(0.0052)

    # One JSON log line per call: ts, level, msg and the row's fields.
    lines = [
        json.loads(llm.JsonFormatter().format(r))
        for r in caplog.records
        if r.getMessage() == "llm call"
    ]
    assert [{k: line[k] for k in ROW_KEYS} for line in lines] == rows
    assert all(line["level"] == "INFO" and "ts" in line for line in lines)
    assert [type(h.formatter) for h in llm.log.handlers] == [llm.JsonFormatter]


def test_T12_retry_cap_three(
    run_dir: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    def err(cls: type[Exception]) -> Exception:
        return cls(message="boom", model=MODEL, llm_provider="anthropic")

    def failed_attempts() -> list[tuple[str, str, int, str]]:
        lines = [
            json.loads(llm.JsonFormatter().format(r))
            for r in caplog.records
            if r.getMessage() == "llm attempt failed"
        ]
        return [(line["level"], line["task_id"], line["attempt"], line["error"]) for line in lines]

    always_fails = FakeCompletion(
        err(litellm.Timeout), err(litellm.Timeout), err(litellm.InternalServerError)
    )
    sleeps: list[float] = []
    with pytest.raises(litellm.InternalServerError):
        _call(run_dir, always_fails, sleep=sleeps.append)
    assert len(always_fails.calls) == 3
    # Exponential, and no wait after the last attempt.
    assert sleeps == [2.0, 4.0]
    assert not (run_dir / "calls.jsonl").exists()
    # calls.jsonl has rows only for completed calls, so the JSON log is the one record of a
    # failed attempt: every one of them, the last included.
    assert failed_attempts() == [
        ("WARNING", "t-1", 1, "Timeout"),
        ("WARNING", "t-1", 2, "Timeout"),
        ("WARNING", "t-1", 3, "InternalServerError"),
    ]
    # A timed-out request may still have been processed and billed, so each timed-out attempt
    # leaves its worst case for the cap; the server error rejected its request and leaves nothing.
    rows = _rows(run_dir / "unpriced.jsonl")
    assert [set(row) for row in rows] == [UNPRICED_KEYS, UNPRICED_KEYS]
    assert [(r["task_id"], r["step"], r["error"], r["estimate_usd"]) for r in rows] == [
        ("t-1", 1, "Timeout", _worst()),
        ("t-1", 1, "Timeout", _worst()),
    ]

    # Every retryable error gets another attempt; a bad request does not.
    for cls in (
        litellm.Timeout,
        litellm.RateLimitError,
        litellm.APIConnectionError,
        litellm.InternalServerError,
        litellm.ServiceUnavailableError,
        litellm.BadGatewayError,
    ):
        recovers = FakeCompletion(err(cls), _response())
        _call(run_dir, recovers, sleep=sleeps.append)
        assert len(recovers.calls) == 2, cls
    # Of those, only the timeout and the lost connection may have been billed; a rate limit
    # rejected its request and adds nothing.
    assert [r["error"] for r in _rows(run_dir / "unpriced.jsonl")] == [
        "Timeout",
        "Timeout",
        "Timeout",
        "APIConnectionError",
    ]
    caplog.clear()
    bad_request = FakeCompletion(err(litellm.BadRequestError))
    with pytest.raises(litellm.BadRequestError):
        _call(run_dir, bad_request, sleep=sleeps.append)
    assert len(bad_request.calls) == 1
    assert failed_attempts() == [("WARNING", "t-1", 1, "BadRequestError")]

    # Each retry checks the cap again: room for 1.5 worst cases, and the timed-out first
    # attempt's estimate leaves none for a second.
    monkeypatch.setenv("SPEND_CAP_USD", str(llm.spent_usd(run_dir.parent) + 1.5 * _worst()))
    refused = FakeCompletion(err(litellm.Timeout), _response())
    with pytest.raises(llm.SpendCapExceeded):
        _call(run_dir, refused, sleep=sleeps.append)
    assert len(refused.calls) == 1


def _anthropic_error(status: int, headers: dict[str, str] | None = None) -> Exception:
    # An HTTP error as LiteLLM's Anthropic handler raises it, with the response's headers
    # (llms/anthropic/chat/handler.py lines 661-672), mapped as completion() maps it.
    from litellm.llms.anthropic.common_utils import AnthropicError

    provider_error = AnthropicError(status_code=status, message="error", headers=headers or {})
    try:
        litellm.exception_type(
            model=MODEL, custom_llm_provider="anthropic", original_exception=provider_error
        )
    except Exception as err:
        return err
    raise AssertionError("exception_type raised nothing")


def test_T12_rejected_requests_wait_longer(run_dir: Path) -> None:
    # A rate limit, an overload (529) or a server error rejected the request, and an outage
    # repeats it for minutes: 30 s before the second attempt and 90 s before the third.
    mapped = {
        429: litellm.RateLimitError,
        529: litellm.InternalServerError,
        500: litellm.InternalServerError,
        502: litellm.BadGatewayError,
        503: litellm.ServiceUnavailableError,
    }
    for status, cls in mapped.items():
        errors = (_anthropic_error(status), _anthropic_error(status))
        assert all(type(e) is cls for e in errors), status
        sleeps: list[float] = []
        _call(run_dir, FakeCompletion(*errors, _response()), sleep=sleeps.append)
        assert sleeps == [30.0, 90.0], status

    def waits(*retry_after: str) -> list[float]:
        errors = [_anthropic_error(429, {"Retry-After": value}) for value in retry_after]
        sleeps: list[float] = []
        _call(run_dir, FakeCompletion(*errors, _response()), sleep=sleeps.append)
        return sleeps

    # The provider's Retry-After when it is longer, in whole or fractional seconds.
    assert waits("120", "45.5") == [120.0, 90.0]
    assert waits("31.5", "90.25") == [31.5, 90.25]
    # Never more than 300 s.
    assert waits("1000", "300.5") == [300.0, 300.0]
    # An HTTP-date, or a value that is no number of seconds, counts as 0.
    assert waits("Wed, 21 Oct 2026 07:28:00 GMT", "soon") == [30.0, 90.0]
    assert waits("inf", "1e3") == [30.0, 90.0]
    assert waits("", "-5") == [30.0, 90.0]

    # A timeout or a dropped connection may have been billed: still 2 s, then 4 s, whatever
    # header the error carries; after a rejected request, the wait is the attempt's.
    dropped = litellm.APIConnectionError(message="boom", model=MODEL, llm_provider="anthropic")
    dropped.litellm_response_headers = {"retry-after": "120"}
    timeout = litellm.Timeout(message="boom", model=MODEL, llm_provider="anthropic")
    for first, second, expected in (
        (timeout, dropped, [2.0, 4.0]),
        (timeout, _anthropic_error(429), [2.0, 90.0]),
    ):
        sleeps = []
        _call(run_dir, FakeCompletion(first, second, _response()), sleep=sleeps.append)
        assert sleeps == expected


@pytest.mark.parametrize(
    ("error", "billed"),
    [
        # The request went out and the answer was lost: maybe billed.
        (httpx.ReadError("connection reset"), True),
        (httpx.RemoteProtocolError("server disconnected"), True),
        # Never sent: nothing was billed.
        (httpx.ConnectError("refused"), False),
    ],
    ids=["ReadError", "RemoteProtocolError", "ConnectError"],
)
def test_T12_lost_answer_is_maybe_billed_through_litellms_real_error_path(
    run_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    billed: bool,
) -> None:
    # litellm 1.109.1's Anthropic handler turns any httpx error with no status_code into
    # AnthropicError(500), which maps to InternalServerError: only the exception chain tells a
    # lost answer from a connection that never opened. No network: the HTTP layer raises.
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy-key-for-a-patched-http-layer")
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    posts: list[str] = []

    def post(self: Any, url: str, **kwargs: Any) -> NoReturn:
        posts.append(url)
        raise error

    monkeypatch.setattr(litellm.llms.custom_httpx.http_handler.HTTPHandler, "post", post)
    sleeps: list[float] = []
    with pytest.raises(litellm.InternalServerError):
        llm.complete(
            MESSAGES, model=MODEL, run_dir=run_dir, task_id="t-1", step=1, sleep=sleeps.append
        )
    assert len(posts) == 3
    if billed:
        assert sleeps == [2.0, 4.0]
        _counted_at_worst_case(run_dir, "InternalServerError", 3, monkeypatch)
    else:
        assert sleeps == [30.0, 90.0]
        assert not (run_dir / "unpriced.jsonl").exists()


def test_T12_real_http_500_stays_a_rejected_request(
    run_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # An HTTPStatusError in the chain is an answer the provider gave: rejected, not lost.
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy-key-for-a-patched-http-layer")
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    monkeypatch.setattr(
        httpx.Client, "send", lambda self, req, **kw: httpx.Response(500, request=request, text="x")
    )
    sleeps: list[float] = []
    with pytest.raises(litellm.InternalServerError):
        llm.complete(
            MESSAGES, model=MODEL, run_dir=run_dir, task_id="t-1", step=1, sleep=sleeps.append
        )
    assert sleeps == [30.0, 90.0]
    assert not (run_dir / "unpriced.jsonl").exists()


def test_T12_cloudflare_524_is_retried_as_maybe_billed(run_dir: Path) -> None:
    # Anthropic's 520, 522 and 524 (Cloudflare) arrive as APIError, which no mapped class is. A
    # 524 is a timeout after the request reached the provider, so it may have been billed.
    errors = [_anthropic_error(524) for _ in range(3)]
    assert all(type(e) is litellm.APIError for e in errors)
    failing = FakeCompletion(*errors)
    sleeps: list[float] = []
    with pytest.raises(litellm.APIError):
        _call(run_dir, failing, sleep=sleeps.append)
    assert len(failing.calls) == 3
    assert sleeps == [2.0, 4.0]
    rows = _rows(run_dir / "unpriced.jsonl")
    assert [(r["error"], r["estimate_usd"]) for r in rows] == [("APIError", _worst())] * 3


def test_T12_retry_after_is_read_from_litellm_headers_only(run_dir: Path) -> None:
    # LiteLLM's exception_type sets litellm_response_headers on every error it maps: a header
    # only on the error's own response is not read.
    err = litellm.RateLimitError(message="boom", model=MODEL, llm_provider="anthropic")
    err.response = SimpleNamespace(headers={"retry-after": "120"})
    sleeps: list[float] = []
    _call(run_dir, FakeCompletion(err, _response()), sleep=sleeps.append)
    assert sleeps == [30.0]


def test_T12_last_attempt_timeout_is_counted(run_dir: Path) -> None:
    # The last attempt's timeout or lost connection is raised at once, and it may still have been
    # billed.
    for cls in (litellm.Timeout, litellm.APIConnectionError):
        failing = FakeCompletion(cls(message="boom", model=MODEL, llm_provider="anthropic"))
        with pytest.raises(cls):
            _call(run_dir, failing, max_retries=1)
    assert [(r["error"], r["estimate_usd"]) for r in _rows(run_dir / "unpriced.jsonl")] == [
        ("Timeout", _worst()),
        ("APIConnectionError", _worst()),
    ]


def test_T12_provider_error_prints_nothing(capsys: pytest.CaptureFixture[str]) -> None:
    # LiteLLM maps every provider error through exception_type, which would also print a help
    # banner to stdout, where a run's output is JSON; the mapped error is raised as before.
    with pytest.raises(litellm.APIConnectionError):
        litellm.exception_type(
            model=MODEL, custom_llm_provider="anthropic", original_exception=Exception("overloaded")
        )
    assert capsys.readouterr().out == ""


def test_T13_spend_cap_refuses_next_call(run_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runs = run_dir.parent
    # Earlier runs, one of them nested deeper, have spent $9.70 of the $10 cap.
    _write_costs(runs / "run-old" / "calls.jsonl", [5.0, 4.0])
    _write_costs(runs / "batch" / "run-older" / "calls.jsonl", [0.7])
    assert llm.spent_usd(runs) == pytest.approx(9.7)

    # 100k output tokens at the dearest listed output rate ($2.5 per million) cost up to $0.25:
    # 9.70 + 0.25 fits under the cap; after this call's $0.06, 9.76 + 0.25 does not.
    fake = FakeCompletion(_response(cost=0.06))
    _call(run_dir, fake, step=1, max_tokens=100_000)
    with pytest.raises(llm.SpendCapExceeded):
        _call(run_dir, fake, step=2, max_tokens=100_000)
    assert len(fake.calls) == 1
    assert [r["step"] for r in _rows(run_dir / "calls.jsonl")] == [1]

    never_called = FakeCompletion()
    for bad in ("0", "-1", "ten", "nan", "inf"):
        monkeypatch.setenv("SPEND_CAP_USD", bad)
        with pytest.raises(ValueError, match="SPEND_CAP_USD must be a positive number"):
            _call(run_dir, never_called)
    monkeypatch.delenv("SPEND_CAP_USD")
    with pytest.raises(MissingEnv, match="SPEND_CAP_USD"):
        _call(run_dir, never_called)

    # A row without a cost stops the count instead of being skipped, and so does a flag or a
    # numeric string: neither is a cost.
    (runs / "run-bad").mkdir()
    for bad in ('{"step": 1}', '{"cost_usd": true}', '{"cost_usd": "0.5"}'):
        (runs / "run-bad" / "calls.jsonl").write_text(bad + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match="run-bad"):
            llm.spent_usd(runs)

    # So does an unpriced call's estimate that is missing, negative or not finite.
    other = runs.parent / "other-runs" / "r"
    other.mkdir(parents=True)
    for bad in ("{}", '{"estimate_usd": -1}', '{"estimate_usd": NaN}', '{"estimate_usd": "x"}'):
        (other / "unpriced.jsonl").write_text('{"estimate_usd": 0.5}\n' + bad + "\n", "utf-8")
        with pytest.raises(ValueError, match=r"r/unpriced\.jsonl:2: estimate_usd"):
            llm.spent_usd(other.parent)


def test_T13_env_file_is_read_once_not_before_each_call(
    run_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The runner's start-time check loads .env; a key added to it during a run (litellm reads
    # ANTHROPIC_BASE_URL on every Anthropic call) must not reach the next call.
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "unset-after-test")
    monkeypatch.delenv("ANTHROPIC_BASE_URL")
    dotenv = tmp_path / ".env"
    dotenv.write_text("SPEND_CAP_USD=10\n", encoding="utf-8")
    env_module.require_env(["SPEND_CAP_USD"])
    with dotenv.open("a", encoding="utf-8") as f:
        f.write("ANTHROPIC_BASE_URL=http://example.invalid\n")
    _call(run_dir, FakeCompletion(_response()))
    assert "ANTHROPIC_BASE_URL" not in os.environ


def test_T13_spend_cap_refuses_spend_it_cannot_see(
    run_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs = run_dir.parent
    _write_costs(runs / "r1" / "calls.jsonl", [4.0])
    elsewhere = tmp_path / "elsewhere"
    _write_costs(elsewhere / "calls.jsonl", [5.0])
    # A linked run folder: os.walk would list it but not enter it, so its spend would be lost.
    (runs / "linked").symlink_to(elsewhere, target_is_directory=True)
    with pytest.raises(ValueError, match="linked is a link"):
        llm.spent_usd(runs)
    (runs / "linked").unlink()
    assert llm.spent_usd(runs) == 4.0
    # A folder that cannot be read is an error, never a folder with nothing in it.
    real = os.scandir

    def refuse(path: Any) -> Any:
        if Path(path).name == "r1":
            raise PermissionError(13, "Permission denied", str(path))
        return real(path)

    monkeypatch.setattr(os, "scandir", refuse)
    with pytest.raises(PermissionError):
        llm.spent_usd(runs)


def test_T13_nested_run_counts_the_runs_beside_it(
    run_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs = run_dir.parent
    _write_costs(runs / "r1" / "calls.jsonl", [0.999])
    monkeypatch.setenv("SPEND_CAP_USD", "1")
    never_called = FakeCompletion()
    # runs/r2/baseline is two levels down, yet runs/r1 counts.
    with pytest.raises(llm.SpendCapExceeded):
        _call(runs / "r2" / "baseline", never_called)

    # A run folder outside runs/ would keep its spend out of every later count: refused
    # before any call, and before the folder is made.
    for outside in (runs, runs / ".." / "elsewhere"):
        with pytest.raises(ValueError, match="not inside"):
            _call(outside, never_called)
    assert never_called.calls == []
    assert not (runs.parent / "elsewhere").exists()


def test_T14_cache_hit_skips_call(
    run_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = tmp_path / "cache"
    monkeypatch.setenv("LLM_CACHE_DIR", str(cache))
    fake = FakeCompletion(_response(11, 7, 0.0042, content="cached answer"), _response())
    _call(run_dir, fake, step=1)
    second = _call(run_dir, fake, step=2)

    assert len(fake.calls) == 1
    assert second.choices[0].message.content == "cached answer"
    assert (second.usage.prompt_tokens, second.usage.completion_tokens) == (11, 7)
    rows = _rows(run_dir / "calls.jsonl")
    assert [(r["step"], r["cached"], r["cost_usd"], r["tokens_in"]) for r in rows] == [
        (1, False, 0.0042, 11),
        (2, True, 0.0, 11),
    ]
    # The hit adds nothing to the spend.
    assert llm.spent_usd(run_dir.parent) == pytest.approx(0.0042)
    # The entry is JSON, not a pickle.
    [entry] = cache.iterdir()
    assert json.loads(entry.read_text(encoding="utf-8"))["content"] == "cached answer"

    # max_tokens changes the answer, so it is part of the key.
    _call(run_dir, fake, step=3, max_tokens=99)
    assert len(fake.calls) == 2

    # Without LLM_CACHE_DIR the same request calls the model; cache_dir still turns it on.
    monkeypatch.delenv("LLM_CACHE_DIR")
    uncached = FakeCompletion(_response())
    _call(run_dir, uncached, step=4)
    assert len(uncached.calls) == 1
    _call(run_dir, FakeCompletion(), step=5, cache_dir=cache)


def test_interrupted_call_counts_its_worst_case(
    run_dir: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # Ctrl-C or a stop signal can come after the request went out, so the call may be billed.
    interrupted = FakeCompletion(KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        _call(run_dir, interrupted)
    assert len(interrupted.calls) == 1
    assert not (run_dir / "calls.jsonl").exists()
    # The unpriced row has its JSON log line, as a calls.jsonl row has.
    assert [r.getMessage() for r in caplog.records].count("llm call unpriced") == 1
    _counted_at_worst_case(run_dir, "KeyboardInterrupt", 1, monkeypatch)


def test_answer_kept_out_of_calls_jsonl_counts_its_worst_case(
    run_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A stop between the provider's answer and its calls.jsonl row: the call is billed.
    def stop(*args: Any, **kwargs: Any) -> NoReturn:
        raise KeyboardInterrupt

    monkeypatch.setattr(llm, "_record", stop)
    with pytest.raises(KeyboardInterrupt):
        _call(run_dir, FakeCompletion(_response()))
    assert not (run_dir / "calls.jsonl").exists()
    _counted_at_worst_case(run_dir, "KeyboardInterrupt", 1, monkeypatch)


def test_stop_right_after_the_answer_counts_its_worst_case(
    run_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A signal can land on the first statement after completion() returns, the latency read:
    # the second clock reading of the call raises.
    readings: list[int] = []

    def clock() -> float:
        readings.append(1)
        if len(readings) == 2:
            raise KeyboardInterrupt
        return 0.0

    with monkeypatch.context() as m:
        m.setattr(llm, "time", SimpleNamespace(perf_counter=clock))
        with pytest.raises(KeyboardInterrupt):
            _call(run_dir, FakeCompletion(_response()))
    assert not (run_dir / "calls.jsonl").exists()
    _counted_at_worst_case(run_dir, "KeyboardInterrupt", 1, monkeypatch)


def test_cache_write_is_atomic(
    run_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = tmp_path / "cache"
    renamed: list[Path] = []

    def disk_full(src: Any, dst: Any) -> NoReturn:
        renamed.append(Path(src))
        raise OSError("disk full")

    # The entry is written to a file of its own, and the rename into place fails.
    with monkeypatch.context() as m:
        m.setattr(os, "replace", disk_full)
        with pytest.raises(OSError, match="disk full"):
            _call(run_dir, FakeCompletion(_response()), cache_dir=cache)
    # That file was a temporary one in the cache folder, and it is gone.
    [tmp] = renamed
    assert tmp.parent == cache and tmp.name.endswith(".tmp")
    assert list(cache.iterdir()) == []
    # Only a whole entry may take the name a hit reads, so the same request is a miss.
    again = FakeCompletion(_response(content="fresh"))
    assert _call(run_dir, again, cache_dir=cache).choices[0].message.content == "fresh"
    assert len(again.calls) == 1


def test_T15_missing_usage_raises(run_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    no_usage = litellm.ModelResponse(
        model=MODEL, choices=[{"message": {"role": "assistant", "content": "hi"}}]
    )
    no_usage._hidden_params = {"response_cost": 0.0042}
    no_count = SimpleNamespace(
        usage=SimpleNamespace(prompt_tokens=None, completion_tokens=7),
        _hidden_params={"response_cost": 0.0042},
    )
    # LiteLLM's Usage turns a missing count into 0, and no real prompt has 0 tokens.
    zeros = _response(tokens_in=0, tokens_out=0)
    for response in (no_usage, no_count, zeros):
        with pytest.raises(llm.MissingUsage):
            _call(run_dir, FakeCompletion(response))
    assert not (run_dir / "calls.jsonl").exists()
    _counted_at_worst_case(run_dir, "MissingUsage", 3, monkeypatch)


def test_T16_unknown_cost_raises(run_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # No price entry for the model: refused before the model is called, so nothing to count.
    with pytest.raises(llm.CostUnknown, match="claude-no-such-model"):
        _call(run_dir, FakeCompletion(), model="anthropic/claude-no-such-model")

    # A response LiteLLM could not price: no cost, None, NaN, or 0 for a paid call.
    no_cost = _response()
    no_cost._hidden_params = {}
    for response in (no_cost, _response(cost=None), _response(cost=math.nan), _response(cost=0.0)):
        with pytest.raises(llm.CostUnknown):
            _call(run_dir, FakeCompletion(response))
    assert not (run_dir / "calls.jsonl").exists()
    _counted_at_worst_case(run_dir, "CostUnknown", 4, monkeypatch)


def _timeout() -> Exception:
    return litellm.Timeout(message="boom", model=MODEL, llm_provider="anthropic")


def test_T20_tools_reach_the_call_only_when_set(run_dir: Path) -> None:
    # Every attempt carries the tools, the retry after a timeout too.
    with_tools = FakeCompletion(_timeout(), _response())
    _call(run_dir, with_tools, tools=TOOLS, sleep=lambda s: None)
    assert with_tools.calls == [{**T11_CALL, "tools": TOOLS}] * 2
    # Without them a call sends exactly what it sent before.
    without = FakeCompletion(_timeout(), _response())
    _call(run_dir, without, sleep=lambda s: None)
    assert without.calls == [T11_CALL] * 2


def test_T20_worst_case_counts_the_tools(run_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The schema goes out with every request and is billed as input.
    without, with_tools = _worst(), llm._worst_case_usd(MODEL, MESSAGES, 4096, TOOLS)
    assert without < with_tools
    monkeypatch.setenv("SPEND_CAP_USD", str((without + with_tools) / 2))
    never_called = FakeCompletion()
    with pytest.raises(llm.SpendCapExceeded):
        _call(run_dir, never_called, tools=TOOLS)
    assert never_called.calls == []
    _call(run_dir, FakeCompletion(_response()))
    assert len(_rows(run_dir / "calls.jsonl")) == 1


def test_T20_tools_refuse_the_cache(
    run_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A cache entry keeps only the content, so a hit would return no tool calls: refused before
    # anything else, so no call, no row and no run folder.
    cache = tmp_path / "cache"
    never_called = FakeCompletion()
    monkeypatch.setenv("LLM_CACHE_DIR", str(cache))
    with pytest.raises(ValueError, match="LLM_CACHE_DIR"):
        _call(run_dir, never_called, tools=TOOLS)
    monkeypatch.delenv("LLM_CACHE_DIR")
    with pytest.raises(ValueError, match="cache"):
        _call(run_dir, never_called, tools=TOOLS, cache_dir=cache)
    assert never_called.calls == []
    assert not run_dir.exists() and not cache.exists()


class CountingLock:
    # A real Lock that counts how often it was taken.
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.acquisitions = 0

    def __enter__(self) -> "CountingLock":
        self._lock.acquire()
        self.acquisitions += 1
        return self

    def __exit__(self, *exc: object) -> None:
        self._lock.release()

    def locked(self) -> bool:
        return self._lock.locked()


def test_T20_spend_files_under_the_lock(run_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Worker threads share runs/: two appends must never interleave and a spend read must never
    # see half a row, so every open of a spend file, to append or to read, holds llm._LOCK.
    lock = CountingLock()
    monkeypatch.setattr(llm, "_LOCK", lock)
    opened: list[tuple[str, str, bool]] = []
    real_open = Path.open

    def watched_open(self: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if self.name in ("calls.jsonl", "unpriced.jsonl"):
            opened.append((self.name, mode, lock.locked()))
        return real_open(self, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", watched_open)

    def answered_call() -> None:
        _call(run_dir, FakeCompletion(_response()))

    def timed_out_attempt() -> None:
        with pytest.raises(litellm.Timeout):
            _call(run_dir, FakeCompletion(_timeout()), max_retries=1)

    def spend_read() -> None:
        llm.spent_usd(run_dir.parent)

    for step in (answered_call, timed_out_attempt, spend_read):
        before = lock.acquisitions
        step()
        assert lock.acquisitions > before and not lock.locked(), step.__name__
    assert {(name, mode) for name, mode, _ in opened} == {
        ("calls.jsonl", "a"),
        ("calls.jsonl", "r"),
        ("unpriced.jsonl", "a"),
        ("unpriced.jsonl", "r"),
    }
    assert all(held for _, _, held in opened), opened
