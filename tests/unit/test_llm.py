import json
import math
from dataclasses import asdict
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from integrations import env as env_module
from integrations import llm
from integrations.env import MissingEnv

# Through the adapter, which turns on LiteLLM's offline mode before LiteLLM loads.
litellm = llm.litellm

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


class FakeCompletion:
    # Stands in for litellm.completion: returns or raises the given outcomes in order. With no
    # outcomes left, a call raises IndexError, so a fake built empty must never be called.
    def __init__(self, *outcomes: Any) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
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


@pytest.fixture
def run_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    # require_env reads ROOT/.env; a temp root keeps the real .env out of every test.
    monkeypatch.setattr(env_module, "ROOT", tmp_path)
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


def test_T12_retry_cap_three(run_dir: Path, caplog: pytest.LogCaptureFixture) -> None:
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
        err(litellm.Timeout), err(litellm.RateLimitError), err(litellm.InternalServerError)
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
        ("WARNING", "t-1", 2, "RateLimitError"),
        ("WARNING", "t-1", 3, "InternalServerError"),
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
    caplog.clear()
    bad_request = FakeCompletion(err(litellm.BadRequestError))
    with pytest.raises(litellm.BadRequestError):
        _call(run_dir, bad_request, sleep=sleeps.append)
    assert len(bad_request.calls) == 1
    assert failed_attempts() == [("WARNING", "t-1", 1, "BadRequestError")]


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

    # A row without a cost stops the count instead of being skipped.
    (runs / "run-bad").mkdir()
    (runs / "run-bad" / "calls.jsonl").write_text('{"step": 1}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="run-bad"):
        llm.spent_usd(runs)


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


def test_T15_missing_usage_raises(run_dir: Path) -> None:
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


def test_T16_unknown_cost_raises(run_dir: Path) -> None:
    # No price entry for the model: refused before the model is called.
    with pytest.raises(llm.CostUnknown, match="claude-no-such-model"):
        _call(run_dir, FakeCompletion(), model="anthropic/claude-no-such-model")

    # A response LiteLLM could not price: no cost, None, NaN, or 0 for a paid call.
    no_cost = _response()
    no_cost._hidden_params = {}
    for response in (no_cost, _response(cost=None), _response(cost=math.nan), _response(cost=0.0)):
        with pytest.raises(llm.CostUnknown):
            _call(run_dir, FakeCompletion(response))
    assert not (run_dir / "calls.jsonl").exists()
