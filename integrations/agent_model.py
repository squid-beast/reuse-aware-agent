import os
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

from integrations import llm
from integrations.env import MSWEA_DIR, MissingEnv

# Before the first mini-swe-agent import, which creates its global config folder (else the user's
# own), loads the .env in it and prints a banner unless silent (minisweagent/__init__.py lines
# 26-36). A folder set before, the tests' one, is kept; an empty or blank value is replaced, as
# mini-swe-agent reads an empty one as unset. These two statements end an import block, so isort
# cannot move a mini-swe-agent import above them.
os.environ["MSWEA_GLOBAL_CONFIG_DIR"] = os.environ.get(
    "MSWEA_GLOBAL_CONFIG_DIR", ""
).strip() or str(MSWEA_DIR)
os.environ["MSWEA_SILENT_STARTUP"] = os.environ.get("MSWEA_SILENT_STARTUP", "").strip() or "1"

from minisweagent.exceptions import FormatError, InterruptAgentFlow
from minisweagent.models import GLOBAL_MODEL_STATS
from minisweagent.models.utils.actions_toolcall import (
    BASH_TOOL,
    format_toolcall_observation_messages,
    parse_toolcall_actions,
)
from minisweagent.models.utils.cache_control import set_cache_control

# Every stop reason, in order; a stop is requested once the list is not empty. A signal handler
# only appends here: STOP.set() takes the Event's lock, on which a second signal's handler, run
# nested inside the first, would wait forever.
STOP_REASONS: list[str] = []
# Wakes backoff_sleep. Set by request_stop, and after a signal by whoever watches STOP_REASONS.
STOP = threading.Event()
# A key, account or model the provider refuses (401, 402, 403, 404 on Anthropic, as LiteLLM
# 1.109.1 maps them): every later task fails the same way, so each requests the provider stop.
# None is retried or booked as maybe billed in complete().
_REFUSED = (
    llm.litellm.AuthenticationError,
    llm.litellm.PaymentRequiredError,
    llm.litellm.PermissionDeniedError,
    llm.litellm.NotFoundError,
)
# LitellmModelConfig's default (minisweagent/models/litellm_model.py lines 40-43).
_OBSERVATION_TEMPLATE = (
    "{% if output.exception_info %}<exception>{{output.exception_info}}</exception>\n{% endif %}"
    "<returncode>{{output.returncode}}</returncode>\n<output>\n{{output.output}}</output>"
)


class Stopped(InterruptAgentFlow):
    """A requested stop: the task ends with exit status Stopped and an empty submission."""

    def __init__(self, reason: str) -> None:
        # mini-swe-agent takes the exit status and the submission from this message, never from
        # the class; without "submission", preds.json would get model_patch null.
        extra = {"exit_status": "Stopped", "submission": ""}
        super().__init__({"role": "exit", "content": reason, "extra": extra})


def request_stop(reason: str) -> None:
    """Ask every task to stop: no request or retry starts after it. Never from a signal handler."""
    STOP_REASONS.append(reason)
    STOP.set()


def stop_reason() -> str | None:
    """Return the first stop reason, or None while no stop is requested; takes no lock."""
    return STOP_REASONS[0] if STOP_REASONS else None


def backoff_sleep(seconds: float) -> None:
    """Wait between complete()'s attempts; raise Stopped instead of retrying after a stop."""
    STOP.wait(seconds)
    if (reason := stop_reason()) is not None:
        raise Stopped(reason)


@dataclass(frozen=True)
class AdapterModelConfig:
    """The model block of config/mini.yaml, plus task_id and run_dir, set per task."""

    model_name: str
    task_id: str
    # A str, so the trajectory's JSON dump of the config works.
    run_dir: str
    set_cache_control: str | None
    max_tokens: int = 4096
    observation_template: str = _OBSERVATION_TEMPLATE
    format_error_template: str = "{{ error }}"


class AdapterModel:
    """mini-swe-agent's model for config/mini.yaml: each query is one complete() call.

    Duck-typed to mini-swe-agent's Model protocol, as its test models are. Every request goes
    through integrations.llm.complete with the bash tool, so it is capped, booked in calls.jsonl
    and retried only there (at most 3 attempts); there is no retry above it. The spend cap, an
    adapter or host fault, a retryable provider error after those attempts and a provider
    refusal of the key, account or model each request a stop (spend_cap, error, provider) before
    the error ends the task. `completion` is for tests; mini-swe-agent's get_model passes none.
    """

    def __init__(self, *, completion: Callable[..., Any] | None = None, **kwargs: Any) -> None:
        known = {f.name for f in fields(AdapterModelConfig)}
        # mini-swe-agent drops unknown keys without a word, and complete() forwards no model
        # kwargs, so a sampling parameter or a typo would vanish.
        if unknown := sorted(kwargs.keys() - known):
            raise ValueError(f"model config keys {unknown} are not used; known: {sorted(known)}")
        if os.environ.get("LLM_CACHE_DIR", "").strip():
            raise ValueError(
                "LLM_CACHE_DIR is set: the response cache keeps no tool calls; experiment runs "
                "leave it unset"
            )
        self.config = AdapterModelConfig(**kwargs)
        for name in ("model_name", "task_id", "run_dir"):
            value = getattr(self.config, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string, got {value!r}")
        if self.config.set_cache_control not in ("default_end", None):
            raise ValueError(
                "set_cache_control must be 'default_end' or None, got "
                f"{self.config.set_cache_control!r}"
            )
        if type(self.config.max_tokens) is not int or self.config.max_tokens < 1:
            raise ValueError(
                f"max_tokens must be a positive integer, got {self.config.max_tokens!r}"
            )
        self._completion = completion or llm.litellm.completion
        self.n_queries = 0

    def query(self, messages: list[dict], **kwargs: Any) -> dict:
        """Make one complete() call; return the assistant message with its parsed actions."""
        # DefaultAgent passes none; one from other code would be dropped without a word.
        if kwargs:
            raise TypeError(f"query takes no keyword arguments, got {sorted(kwargs)}")
        if (reason := stop_reason()) is not None:
            raise Stopped(reason)
        # mini-swe-agent builds one model per task and counts each query just before it, so the
        # steps of a task's rows run 1..api_calls.
        self.n_queries += 1
        # Without the history's extra (response dumps, timestamps), as LitellmModel sends it.
        prepared = [{k: v for k, v in m.items() if k != "extra"} for m in messages]
        prepared = set_cache_control(prepared, mode=self.config.set_cache_control)
        try:
            response = llm.complete(
                prepared,
                model=self.config.model_name,
                run_dir=Path(self.config.run_dir),
                task_id=self.config.task_id,
                step=self.n_queries,
                max_tokens=self.config.max_tokens,
                tools=[BASH_TOOL],
                completion=self._completion,
                sleep=backoff_sleep,
            )
        except llm.SpendCapExceeded:
            request_stop("spend_cap")
            raise
        except (ValueError, MissingEnv, OSError, llm.CostUnknown, llm.MissingUsage):
            # A fault of the adapter or the host, not of the task (OSError: an unreadable folder
            # under runs/, a failed calls.jsonl append): every later task would fail the same way
            # after its container started.
            request_stop("error")
            raise
        except (*llm._RETRYABLE, *_REFUSED):
            # A retryable error is raised only once complete()'s attempts are used up: the
            # provider is out, and every later task would meet the same outage, one task at a
            # time. A refusal is raised at once and would meet every later task too.
            request_stop("provider")
            raise
        # The value complete() checked and wrote as this call's cost_usd, so instance_cost and
        # calls.jsonl agree.
        cost = float(response._hidden_params["response_cost"])
        GLOBAL_MODEL_STATS.add(cost)
        choice = response.choices[0]
        try:
            actions = parse_toolcall_actions(
                choice.message.tool_calls or [],
                format_error_template=self.config.format_error_template,
                template_kwargs={"finish_reason": choice.finish_reason},
            )
        except FormatError as e:
            # The answer was billed: the agent adds this cost to instance_cost.
            e.messages[0]["extra"]["cost"] = cost
            try:
                e.messages[0]["extra"]["response"] = response.model_dump(mode="json")
            except Exception:
                e.messages[0]["extra"]["response"] = repr(response)
            raise
        message = choice.message.model_dump()
        message["extra"] = {
            "actions": actions,
            "response": response.model_dump(),
            "cost": cost,
            "timestamp": time.time(),
        }
        return message

    def format_message(self, **kwargs: Any) -> dict:
        """Return the message as given, an exit message too."""
        return dict(kwargs)

    def format_observation_messages(
        self, message: dict, outputs: list[dict], template_vars: dict | None = None
    ) -> list[dict]:
        """Return one tool message per action of `message`, as LitellmModel does."""
        return format_toolcall_observation_messages(
            actions=message.get("extra", {}).get("actions", []),
            outputs=outputs,
            observation_template=self.config.observation_template,
            template_vars=template_vars,
        )

    def get_template_vars(self, **kwargs: Any) -> dict[str, Any]:
        """Return the config fields, for the agent's templates."""
        return asdict(self.config)

    def serialize(self) -> dict:
        """Return the config for the trajectory, as LitellmModel does."""
        model_type = f"{type(self).__module__}.{type(self).__name__}"
        return {"info": {"config": {"model": asdict(self.config), "model_type": model_type}}}
