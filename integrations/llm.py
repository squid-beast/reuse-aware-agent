import hashlib
import json
import logging
import math
import os
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# Before LiteLLM loads: by default its import fetches the price map from GitHub `main`, which is
# a network call in unit tests and prices that drift between runs. Offline, it uses the map
# bundled with the pinned version (also for token counting).
os.environ.setdefault("LITELLM_OFFLINE_MODE", "true")
# Also before it loads: in its default "DEV" mode the import loads the first .env found walking
# up from site-packages, this repo's real one, into every process, tests included. Outside the
# proxy nothing else reads LITELLM_MODE. Runs still get the .env: require_env loads it.
os.environ.setdefault("LITELLM_MODE", "PRODUCTION")

import litellm

from integrations.env import require_env

# Timeout does not subclass litellm.APIConnectionError, so each is listed. Anthropic's 529
# "overloaded" arrives as InternalServerError, a 502 as BadGatewayError.
_RETRYABLE = (
    litellm.Timeout,
    litellm.RateLimitError,
    litellm.APIConnectionError,
    litellm.InternalServerError,
    litellm.ServiceUnavailableError,
    litellm.BadGatewayError,
)
_BACKOFF_S = 2.0
# Attributes every LogRecord has; anything else on a record came from `extra=`.
_RECORD_FIELDS = set(vars(logging.makeLogRecord({}))) | {"message", "asctime"}


class SpendCapExceeded(RuntimeError):
    pass


class MissingUsage(RuntimeError):
    pass


class CostUnknown(RuntimeError):
    pass


@dataclass(frozen=True)
class CallRecord:
    task_id: str
    step: int
    started_at: str
    latency_ms: float
    tokens_in: int
    tokens_out: int
    cost_usd: float
    cached: bool
    model: str


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        """Return the record as one JSON line: ts, level, msg, then its `extra` fields."""
        extra = {k: v for k, v in vars(record).items() if k not in _RECORD_FIELDS}
        ts = datetime.fromtimestamp(record.created, UTC).isoformat()
        line = {"ts": ts, "level": record.levelname, "msg": record.getMessage(), **extra}
        return json.dumps(line, default=str)


log = logging.getLogger(__name__)
_handler = logging.StreamHandler()
_handler.setFormatter(JsonFormatter())
log.addHandler(_handler)
log.setLevel(logging.INFO)


def spent_usd(runs_root: Path) -> float:
    """Return the summed `cost_usd` of every `calls.jsonl` under `runs_root`, at any depth.

    Raises FileNotFoundError if `runs_root` is not a directory, and ValueError naming the file
    and line of a row without a finite, non-negative `cost_usd`: a skipped row would let spend
    past the cap.
    """
    if not runs_root.is_dir():
        raise FileNotFoundError(f"runs root not found: {runs_root}")
    total = 0.0
    # ponytail: rereads every calls.jsonl on each call; keep per-file totals by mtime if runs/
    # grows past ~1e5 rows.
    for path in sorted(runs_root.rglob("calls.jsonl")):
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            try:
                cost = float(json.loads(line)["cost_usd"])
            except (ValueError, KeyError, TypeError):
                cost = math.nan
            # NaN fails the comparison, so an unreadable cost is refused like a negative one.
            if not 0 <= cost < math.inf:
                raise ValueError(f"{path}:{n}: cost_usd is not a finite non-negative number")
            total += cost
    return total


def complete(
    messages: list[dict],
    *,
    model: str,
    run_dir: Path,
    task_id: str,
    step: int,
    timeout_s: float = 120,
    max_retries: int = 3,
    max_tokens: int = 4096,
    cache_dir: Path | None = None,
    completion: Callable[..., Any] = litellm.completion,
    sleep: Callable[[float], None] = time.sleep,
) -> Any:
    """Make one model call and append its row to `run_dir/calls.jsonl`; return the response.

    First the spend cap: SpendCapExceeded, before any call, when the spend under
    `run_dir.parent` plus this call's worst case would pass SPEND_CAP_USD; CostUnknown if
    `litellm.model_cost` has no price for `model`. Then the cache, only when `cache_dir` or
    LLM_CACHE_DIR is set: a hit makes no call and records cost 0. Otherwise `completion` gets at
    most `max_retries` attempts, with exponential backoff on timeouts, rate limits and server
    errors; each failed attempt logs a JSON warning line, not a row. A response without token
    counts raises MissingUsage, one LiteLLM could not price raises CostUnknown; neither writes a
    row.
    """
    if max_retries < 1:
        raise ValueError(f"max_retries must be at least 1, got {max_retries}")
    run_dir.mkdir(parents=True, exist_ok=True)
    cap = _spend_cap()
    spent = spent_usd(run_dir.parent)
    worst = _worst_case_usd(model, messages, max_tokens)
    # ponytail: check and record are not atomic; parallel workers can each pass the check and
    # overshoot by up to one worst case per extra worker. Reserve in-flight estimates under a
    # lock if runs go parallel.
    if spent + worst > cap:
        raise SpendCapExceeded(
            f"spent ${spent:.4f} + worst case ${worst:.4f} would pass SPEND_CAP_USD ${cap:.2f}"
        )

    if cache_dir is None and os.environ.get("LLM_CACHE_DIR", "").strip():
        cache_dir = Path(os.environ["LLM_CACHE_DIR"].strip())
    cache_file = None
    if cache_dir is not None:
        # Only what changes the answer: timeout and retries do not.
        request = {"model": model, "messages": messages, "max_tokens": max_tokens}
        key = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
        cache_file = cache_dir / f"{key}.json"
    if cache_file is not None and cache_file.exists():
        started_at = datetime.now(UTC).isoformat()
        t0 = time.perf_counter()
        hit = json.loads(cache_file.read_text(encoding="utf-8"))
        response = litellm.ModelResponse(
            model=model,
            choices=[{"message": {"role": "assistant", "content": hit["content"]}}],
            usage={
                "prompt_tokens": hit["tokens_in"],
                "completion_tokens": hit["tokens_out"],
                "total_tokens": hit["tokens_in"] + hit["tokens_out"],
            },
        )
        record = CallRecord(
            task_id=task_id,
            step=step,
            started_at=started_at,
            latency_ms=(time.perf_counter() - t0) * 1000,
            tokens_in=hit["tokens_in"],
            tokens_out=hit["tokens_out"],
            cost_usd=0.0,
            cached=True,
            model=model,
        )
        _record(run_dir, record)
        return response

    for attempt in range(1, max_retries + 1):
        started_at = datetime.now(UTC).isoformat()
        t0 = time.perf_counter()
        try:
            # num_retries=0 keeps LiteLLM and the provider SDK from retrying inside one attempt.
            response = completion(
                model=model,
                messages=messages,
                timeout=timeout_s,
                max_tokens=max_tokens,
                num_retries=0,
            )
            break
        except Exception as err:
            # calls.jsonl has rows only for completed calls, so this line is the one record of a
            # failed attempt: the last one and a non-retryable one too.
            failed = {"task_id": task_id, "step": step, "model": model, "attempt": attempt}
            log.warning("llm attempt failed", extra={**failed, "error": type(err).__name__})
            if attempt == max_retries or not isinstance(err, _RETRYABLE):
                raise
            sleep(_BACKOFF_S * 2 ** (attempt - 1))
    latency_ms = (time.perf_counter() - t0) * 1000

    where = f"{model}, task {task_id} step {step}"
    usage = getattr(response, "usage", None)
    tokens_in = getattr(usage, "prompt_tokens", None)
    tokens_out = getattr(usage, "completion_tokens", None)
    # LiteLLM's Usage turns a missing count into 0, and no real prompt has 0 tokens.
    if not (isinstance(tokens_in, int) and tokens_in > 0):
        raise MissingUsage(f"no prompt token count from {where}")
    if not (isinstance(tokens_out, int) and tokens_out >= 0):
        raise MissingUsage(f"no completion token count from {where}")
    # LiteLLM sets response_cost to None when it cannot price a call; 0 for a paid call is the
    # same failure.
    cost = (getattr(response, "_hidden_params", None) or {}).get("response_cost")
    if not (isinstance(cost, int | float) and 0 < cost < math.inf):
        raise CostUnknown(f"LiteLLM could not price {where}: response_cost={cost!r}")

    record = CallRecord(
        task_id=task_id,
        step=step,
        started_at=started_at,
        latency_ms=latency_ms,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        cost_usd=float(cost),
        cached=False,
        model=model,
    )
    _record(run_dir, record)
    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        content = response.choices[0].message.content
        entry = {"content": content, "tokens_in": tokens_in, "tokens_out": tokens_out}
        cache_file.write_text(json.dumps(entry), encoding="utf-8")
    return response


def _spend_cap() -> float:
    raw = require_env(["SPEND_CAP_USD"])["SPEND_CAP_USD"]
    try:
        cap = float(raw)
    except ValueError:
        cap = math.nan
    # NaN fails the comparison, so a non-number gets the same error as a negative cap.
    if not 0 < cap < math.inf:
        raise ValueError(f"SPEND_CAP_USD must be a positive number, got {raw!r}")
    return cap


def _worst_case_usd(model: str, messages: list[dict], max_tokens: int) -> float:
    # get_model_info reads litellm.model_cost and resolves "anthropic/claude-haiku-5-5" to its
    # key "claude-haiku-5-5", as LiteLLM's own cost calculator does.
    try:
        prices = litellm.get_model_info(model)
    except Exception as err:
        raise CostUnknown(f"no price for {model} in litellm.model_cost") from err
    # The dearest listed rate per side (tiers above 100k tokens, cache writes) keeps the
    # estimate an upper bound whatever the prompt length or caching.
    rate_in = _dearest(prices, model, ("input_cost_per_token", "cache_creation_input_token_cost"))
    rate_out = _dearest(prices, model, ("output_cost_per_token", "output_cost_per_reasoning_token"))
    return litellm.token_counter(model=model, messages=messages) * rate_in + max_tokens * rate_out


def _dearest(prices: Mapping[str, Any], model: str, prefixes: tuple[str, ...]) -> float:
    rates = [v for k, v in prices.items() if k.startswith(prefixes) and isinstance(v, int | float)]
    if not rates:
        raise CostUnknown(f"no {prefixes[0]} for {model} in litellm.model_cost")
    return max(rates)


def _record(run_dir: Path, record: CallRecord) -> None:
    row = asdict(record)
    with (run_dir / "calls.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    log.info("llm call", extra=row)
