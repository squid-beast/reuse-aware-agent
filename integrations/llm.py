import hashlib
import json
import logging
import math
import os
import re
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# The two settings below must be in place before LiteLLM loads: in 1.109.1 its import applies
# the process defaults (the .env load, __init__.py line 5) and builds model_cost (line 554). A
# module that imported it first has done both with whatever was set then, and setting them now
# cannot undo that. LiteLLM records its mode as litellm_mode (line 86) only after that .env load,
# so a .env that set LITELLM_MODE would hide the load: require_env refuses a .env that sets
# either setting. It also records where model_cost came from: is_env_forced is True only when
# get_model_cost_map was forced to the bundled map without a fetch (get_model_cost_map.py lines
# 746-750); a failed fetch also falls back to that map but leaves it False (lines 754 and
# 780-782), and is refused too. Offline mode is read as is_offline_mode() reads it
# (litellm_core_utils/offline_mode.py), in any case and around any whitespace. A LiteLLM without
# that record is refused.
if "litellm" in sys.modules:
    try:
        from litellm.litellm_core_utils.get_model_cost_map import get_model_cost_map_source_info

        _bundled_map = get_model_cost_map_source_info()["is_env_forced"] is True
    except (ImportError, KeyError):
        _bundled_map = False
    if (
        getattr(sys.modules["litellm"], "litellm_mode", None) != "PRODUCTION"
        or os.environ.get("LITELLM_OFFLINE_MODE", "").strip().lower() != "true"
        or not _bundled_map
    ):
        raise RuntimeError(
            "litellm was imported before integrations.llm without LITELLM_OFFLINE_MODE=true and "
            "LITELLM_MODE=PRODUCTION: import integrations.llm first, or set both before anything "
            "imports litellm"
        )
# Before LiteLLM loads: by default its import fetches the price map from GitHub `main`, which is
# a network call in unit tests and prices that drift between runs. Offline, it uses the map
# bundled with the pinned version (also for token counting).
os.environ.setdefault("LITELLM_OFFLINE_MODE", "true")
# Also before it loads: in its default "DEV" mode the import loads the first .env found walking
# up from site-packages, this repo's real one, into every process, tests included. Outside the
# proxy nothing else reads LITELLM_MODE. Runs still get the .env: require_env loads it.
os.environ.setdefault("LITELLM_MODE", "PRODUCTION")
# setdefault keeps a value exported before (a shell, CI). One that LiteLLM reads as online, or a
# mode other than PRODUCTION (DEV loads the .env: _process_defaults.py line 23), is refused
# before the import below acts on it.
if (
    os.environ["LITELLM_OFFLINE_MODE"].strip().lower() != "true"
    or os.environ["LITELLM_MODE"] != "PRODUCTION"
):
    raise RuntimeError(
        "LITELLM_OFFLINE_MODE and LITELLM_MODE are set to other values than true and PRODUCTION: "
        "unset them, or set those values"
    )

import httpx
import litellm

from integrations.env import ROOT, require_env

# LiteLLM maps every provider error through exception_type, which unless this is set prints a
# help banner to stdout (litellm_core_utils/exception_mapping_utils.py line 2549): logs are JSON.
litellm.suppress_debug_info = True
# Every run of this checkout lives under runs/, at any depth, so the cap counts all of it.
RUNS_ROOT = ROOT / "runs"
# Timeout does not subclass litellm.APIConnectionError, so each is listed. Anthropic's 529
# "overloaded" arrives as InternalServerError, a 502 as BadGatewayError; its 520, 522 and 524
# (Cloudflare) match none of the mapped classes and arrive as APIError, which subclasses none of
# these and none of them subclasses it (litellm 1.109.1).
_RETRYABLE = (
    litellm.Timeout,
    litellm.RateLimitError,
    litellm.APIConnectionError,
    litellm.InternalServerError,
    litellm.ServiceUnavailableError,
    litellm.BadGatewayError,
    litellm.APIError,
)
# A timed-out request may still have been processed, and a connection can drop after the request
# went out, so either may be billed; so may an APIError, as a 524 is a timeout after the request
# reached the provider. A rate limit or a server error rejected the request.
_MAYBE_BILLED = (litellm.Timeout, litellm.APIConnectionError, litellm.APIError)
# LiteLLM 1.109.1's sync Anthropic route maps any httpx error without a status code to
# AnthropicError(500), so a lost answer arrives as InternalServerError, like a rejected request;
# only the exception chain tells them apart. These two mean the request went out and the answer
# did not come back. A ConnectError never sent it, and a real HTTP 500 is an HTTPStatusError.
_LOST_ANSWER = (httpx.ReadError, httpx.RemoteProtocolError)
# The waits before a retry: 2 s, then 4 s, after an error that may have been billed; 30 s, then
# 90 s, after a rejected request, which an outage repeats for minutes, or the provider's
# Retry-After when that is longer; never more than _MAX_WAIT_S.
_BACKOFF_S = 2.0
_REJECTED_BACKOFF_S = 30.0
_MAX_WAIT_S = 300.0
# Retry-After in whole or fractional seconds; an HTTP-date is read as no value.
_SECONDS = re.compile(r"[0-9]+(?:\.[0-9]+)?")
# The files under runs/ that record spend, and the field that holds it.
_SPEND_FILES = (("calls.jsonl", "cost_usd"), ("unpriced.jsonl", "estimate_usd"))
# One appender or spend reader at a time in this process: worker threads share runs/, so two
# appends never interleave and a spend read never sees half a row.
_LOCK = threading.Lock()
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
    """Return the spend recorded under `runs_root`, at any depth, in USD.

    That is every `cost_usd` in a `calls.jsonl` (completed, priced calls) plus every
    `estimate_usd` in an `unpriced.jsonl` (calls that may have been billed but could not be
    priced, at their worst case). Raises FileNotFoundError if `runs_root` is not a directory;
    OSError for a folder under it that cannot be read and ValueError for a linked folder under
    it, as either could hide spend; and ValueError naming the file and line of a row without a
    finite, non-negative value: a skipped row would let spend past the cap.
    """
    if not runs_root.is_dir():
        raise FileNotFoundError(f"runs root not found: {runs_root}")
    found: dict[str, list[Path]] = {name: [] for name, _ in _SPEND_FILES}

    def fail(err: OSError) -> None:
        raise err

    # os.walk, not rglob: rglob passes over a folder it cannot read and never enters a linked
    # one, without a word, and either would keep spend out of the count.
    for folder, dirs, files in os.walk(runs_root, onerror=fail):
        for name in dirs:
            if (Path(folder) / name).is_symlink():
                link = Path(folder) / name
                raise ValueError(f"{link} is a link: the spend cap does not follow it")
        for name in found.keys() & set(files):
            found[name].append(Path(folder) / name)
    total = 0.0
    # ponytail: rereads every file on each call; keep per-file totals by mtime if runs/ grows
    # past ~1e5 rows.
    with _LOCK:
        for name, field in _SPEND_FILES:
            for path in sorted(found[name]):
                for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                    try:
                        usd = json.loads(line)[field]
                    except (ValueError, KeyError, TypeError):
                        usd = None
                    # Only a number counts: bool is an int subclass and a string is no cost, and
                    # NaN fails the comparison, so each is refused like a negative value.
                    if (
                        isinstance(usd, bool)
                        or not isinstance(usd, int | float)
                        or not 0 <= usd < math.inf
                    ):
                        raise ValueError(f"{path}:{n}: {field} is not a finite non-negative number")
                    total += usd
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
    tools: list[dict] | None = None,
    cache_dir: Path | None = None,
    completion: Callable[..., Any] = litellm.completion,
    sleep: Callable[[float], None] = time.sleep,
) -> Any:
    """Make one model call and append its row to `run_dir/calls.jsonl`; return the response.

    With `tools`, every attempt passes them and the worst case counts their schema; ValueError,
    before anything else, when the cache is on as well (`cache_dir` or LLM_CACHE_DIR): an entry
    keeps only the content, so a hit would return no tool calls.
    ValueError when `run_dir` is not inside RUNS_ROOT. Then the spend cap: SpendCapExceeded,
    before any call, when `spent_usd(RUNS_ROOT)` plus this call's worst case would pass
    SPEND_CAP_USD; CostUnknown if `litellm.model_cost` has no price for `model`. Then the cache,
    only when `cache_dir` or LLM_CACHE_DIR is set: a hit makes no call and records cost 0.
    Otherwise `completion` gets at most `max_retries` attempts. A retry follows a timeout, a lost
    connection (an APIConnectionError, or an httpx ReadError or RemoteProtocolError anywhere in the
    error's chain), an APIError (Anthropic's 520, 522 and 524), a rate limit or a server error:
    2 s, then 4 s, after the first three, which may have been billed; 30 s, then 90 s, after the
    others, or the provider's Retry-After header in seconds when longer, at most 300 s. Every
    wait goes through `sleep`, and the cap is checked again before each retry; each failed
    attempt logs a JSON warning line, not a row. A response without token counts raises
    MissingUsage, one LiteLLM could not price raises CostUnknown. Such a response, and an attempt
    that timed out, lost its connection, raised an APIError or was interrupted (KeyboardInterrupt,
    SystemExit), and an answer whose row a stop or a failure kept out of calls.jsonl, may have
    been billed: each appends its worst case to `run_dir/unpriced.jsonl`, which the cap counts,
    instead of a row, and logs a JSON warning line. On a full disk that
    append fails too, and the call is not counted.
    """
    if tools is not None and (cache_dir is not None or os.environ.get("LLM_CACHE_DIR", "").strip()):
        raise ValueError(
            "tools need the response cache off: a cache entry keeps only the content, so a hit "
            "would return no tool calls; unset LLM_CACHE_DIR and pass no cache_dir"
        )
    if max_retries < 1:
        raise ValueError(f"max_retries must be at least 1, got {max_retries}")
    # A run folder outside runs/ would keep its spend out of every later count.
    if RUNS_ROOT.resolve() not in run_dir.resolve().parents:
        raise ValueError(f"run_dir {run_dir} is not inside {RUNS_ROOT}, where the cap counts")
    run_dir.mkdir(parents=True, exist_ok=True)
    cap = _spend_cap()
    worst = _worst_case_usd(model, messages, max_tokens, tools)
    _check_spend(cap, worst)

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

    # Only a call with tools passes the argument, so one without sends what it always did.
    with_tools = {} if tools is None else {"tools": tools}
    # Set before the first request, so no statement stands between an answer and the try below.
    booked = False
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
                **with_tools,
            )
            break
        except Exception as err:
            # calls.jsonl has rows only for completed calls, so this line records every failed
            # attempt, the last one and a non-retryable one too; one that may have been billed
            # also leaves its worst case in unpriced.jsonl.
            failed = {"task_id": task_id, "step": step, "model": model, "attempt": attempt}
            log.warning("llm attempt failed", extra={**failed, "error": type(err).__name__})
            if _maybe_billed(err):
                _record_unpriced(run_dir, task_id, step, started_at, err, worst)
            if attempt == max_retries or not isinstance(err, _RETRYABLE):
                raise
            sleep(_wait_s(err, attempt))
            # The spend may have grown since the last check, by this attempt's estimate or by
            # other runs.
            _check_spend(cap, worst)
        except BaseException as err:
            # Ctrl-C (KeyboardInterrupt) or a SystemExit can come after the request went out, so
            # the attempt may have been billed. ponytail: a signal that ends the process without an
            # exception (an unhandled SIGTERM, SIGKILL, an OOM kill) leaves no row, at most one
            # worst case per call in flight; book the worst case before each request and settle it
            # after if runs get killed.
            _record_unpriced(run_dir, task_id, step, started_at, err, worst)
            raise
    try:
        latency_ms = (time.perf_counter() - t0) * 1000
        where = f"{model}, task {task_id} step {step}"
        try:
            tokens_in, tokens_out, cost = _usage_and_cost(response, where)
        except (MissingUsage, CostUnknown) as err:
            # The provider answered, so the call was billed: with no row, its worst case counts.
            _record_unpriced(run_dir, task_id, step, started_at, err, worst)
            booked = True
            raise
        record = CallRecord(
            task_id=task_id,
            step=step,
            started_at=started_at,
            latency_ms=latency_ms,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost_usd=cost,
            cached=False,
            model=model,
        )
        _record(run_dir, record)
        booked = True
    except BaseException as err:
        # The answer is billed: a stop or a failure before its row is in calls.jsonl (Ctrl-C, a
        # SystemExit, a failed write) books its worst case instead, if unpriced.jsonl can still
        # be written. After a row was written but before `booked` was set, that counts the call
        # twice, which only lowers the room left.
        if not booked:
            _record_unpriced(run_dir, task_id, step, started_at, err, worst)
        raise
    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        content = response.choices[0].message.content
        entry = {"content": content, "tokens_in": tokens_in, "tokens_out": tokens_out}
        # Written to a file of its own beside the entry, then renamed over it: a crash mid-write
        # never leaves a truncated entry that a later hit would read, and two writers never
        # share one temporary file.
        fd, tmp = tempfile.mkstemp(
            dir=cache_file.parent, prefix=f"{cache_file.name}.", suffix=".tmp"
        )
        os.close(fd)
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                f.write(json.dumps(entry))
                # On disk before the rename, so a power loss cannot leave an empty entry.
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, cache_file)
        except BaseException:
            # A failed write (a full disk) leaves no stray temporary file in the cache folder.
            Path(tmp).unlink(missing_ok=True)
            raise
    return response


def _check_spend(cap: float, worst: float) -> None:
    spent = spent_usd(RUNS_ROOT)
    # ponytail: _LOCK guards each file operation, but the check and the record are still not
    # atomic: each extra worker in flight can pass this check with one call's worst case
    # outstanding, so 2 workers end at most one worst case past the cap. Reserve in-flight
    # estimates under the lock if that bound is too loose.
    if spent + worst > cap:
        raise SpendCapExceeded(
            f"spent ${spent:.4f} + worst case ${worst:.4f} would pass SPEND_CAP_USD ${cap:.2f}"
        )


def _maybe_billed(err: BaseException) -> bool:
    if isinstance(err, _MAYBE_BILLED):
        return True
    # Walks __cause__ and __context__ to the end; `seen` stops a cycle.
    seen: set[int] = set()
    link: BaseException | None = err
    while link is not None and id(link) not in seen:
        if isinstance(link, _LOST_ANSWER):
            return True
        seen.add(id(link))
        link = link.__cause__ or link.__context__
    return False


def _wait_s(err: Exception, attempt: int) -> float:
    if _maybe_billed(err):
        return _BACKOFF_S * 2 ** (attempt - 1)
    # LiteLLM keeps the provider's response headers on every error it maps as
    # litellm_response_headers (litellm_core_utils/exception_mapping_utils.py lines 2559 and
    # 2909). A missing or bad value counts as 0.
    retry_after = 0.0
    headers = getattr(err, "litellm_response_headers", None)
    if isinstance(headers, Mapping):
        named = (str(v).strip() for k, v in headers.items() if str(k).lower() == "retry-after")
        value = next(named, "")
        if _SECONDS.fullmatch(value):
            retry_after = float(value)
    return min(max(_REJECTED_BACKOFF_S * 3 ** (attempt - 1), retry_after), _MAX_WAIT_S)


def _usage_and_cost(response: Any, where: str) -> tuple[int, int, float]:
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
    return tokens_in, tokens_out, float(cost)


def _spend_cap() -> float:
    # os.environ, not the .env: the runner loaded that once at start, and a key added to the file
    # since (litellm reads ANTHROPIC_BASE_URL on every call) must not reach the next call.
    raw = require_env(["SPEND_CAP_USD"], env=os.environ)["SPEND_CAP_USD"]
    try:
        cap = float(raw)
    except ValueError:
        cap = math.nan
    # NaN fails the comparison, so a non-number gets the same error as a negative cap.
    if not 0 < cap < math.inf:
        raise ValueError(f"SPEND_CAP_USD must be a positive number, got {raw!r}")
    return cap


def _worst_case_usd(
    model: str, messages: list[dict], max_tokens: int, tools: list[dict] | None = None
) -> float:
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
    # The tool schema goes out with every request and is billed as input.
    tokens_in = litellm.token_counter(model=model, messages=messages, tools=tools)
    return tokens_in * rate_in + max_tokens * rate_out


def _dearest(prices: Mapping[str, Any], model: str, prefixes: tuple[str, ...]) -> float:
    rates = [v for k, v in prices.items() if k.startswith(prefixes) and isinstance(v, int | float)]
    if not rates:
        raise CostUnknown(f"no {prefixes[0]} for {model} in litellm.model_cost")
    return max(rates)


def _record(run_dir: Path, record: CallRecord) -> None:
    row = asdict(record)
    with _LOCK, (run_dir / "calls.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    log.info("llm call", extra=row)


def _record_unpriced(
    run_dir: Path, task_id: str, step: int, started_at: str, err: BaseException, estimate_usd: float
) -> None:
    row = {
        "task_id": task_id,
        "step": step,
        "started_at": started_at,
        "error": type(err).__name__,
        "estimate_usd": estimate_usd,
    }
    with _LOCK, (run_dir / "unpriced.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    log.warning("llm call unpriced", extra=row)
