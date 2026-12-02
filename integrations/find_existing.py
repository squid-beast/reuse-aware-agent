"""find_existing, search-r2's command (docs/test-cases.md, "Round 2"): the runner answers it.

`find_existing <words>` prints the 5 functions the v1 embedding retriever ranks first for the
words in the task's index, in the list's format. FindExistingEnvironment, the Docker environment
of a search-r2 run, answers it before the command could reach the container's shell; every other
command runs there, as in every variant. integrations/round2.py builds each task's index and adds
it to SEARCHES while the task's runs go on.
"""

import copy
import os
import re
import shlex
from typing import Any

# First: the adapter loads LiteLLM offline before mini-swe-agent can import it (ARCHITECTURE.md).
from integrations import llm  # noqa: F401
from integrations.env import MSWEA_DIR

# Before the first mini-swe-agent import, as in integrations/runner.py.
os.environ["MSWEA_GLOBAL_CONFIG_DIR"] = os.environ.get(
    "MSWEA_GLOBAL_CONFIG_DIR", ""
).strip() or str(MSWEA_DIR)
os.environ["MSWEA_SILENT_STARTUP"] = os.environ.get("MSWEA_SILENT_STARTUP", "").strip() or "1"

from minisweagent.environments.docker import DockerEnvironment
from minisweagent.run.benchmarks.swebench import get_swebench_docker_image_name

from data.make_dataset import K, reuse_block
from index.retrieve import EmbeddingRetriever

COMMAND = "find_existing"
USAGE = (
    "usage: find_existing <words>\n"
    "Run it as a command on its own, with no other command, pipe or redirect."
)
# The class a search-r2 run's config names, as mini-swe-agent imports it.
CLASS = "integrations.find_existing.FindExistingEnvironment"
# What a shell would read, outside quotes, as a second command, a pipe, a redirect, a
# substitution or an escape.
_SHELL = re.compile(r"[;&|<>()`$\\\n]")
# A quoted part, which a shell would read as one word: `"get_queryset()"` is words to search.
_QUOTED = re.compile(r"'[^']*'|\"[^\"]*\"")
# The index of each task whose search-r2 runs go on, by instance id.
SEARCHES: dict[str, EmbeddingRetriever] = {}


def answer(command: str, search: EmbeddingRetriever) -> dict[str, Any] | None:
    """Return find_existing's output for `command`, or None when it is another command.

    `find_existing <words>` gives the K functions `search` ranks first for the words in the
    list's format (reuse_block), with return code 0; quotes are read as a shell reads them. The
    name with no words, an unbalanced quote, or anything a shell would read, outside quotes, as
    another command, a pipe, a redirect, a substitution or an escape gives USAGE with return
    code 2.
    """
    text = command.strip()
    if text.split(maxsplit=1)[:1] != [COMMAND]:
        return None
    words = text[len(COMMAND) :]
    if not _SHELL.search(_QUOTED.sub(" ", words)):
        try:
            words = " ".join(shlex.split(words))
        except ValueError:
            words = ""
        if words:
            return _output(reuse_block(search.top_k(words, K)) + "\n", 0)
    return _output(USAGE + "\n", 2)


def _output(text: str, code: int) -> dict[str, Any]:
    # What DockerEnvironment.execute returns for a command that ran.
    return {"output": text, "returncode": code, "exception_info": ""}


class FindExistingEnvironment(DockerEnvironment):
    """mini-swe-agent's Docker environment for a search-r2 run, which answers find_existing.

    `find_existing` names the task, whose index SEARCHES holds. mini-swe-agent sets the image only
    for the class names it knows (run/benchmarks/swebench.py, get_sb_environment), so this sets
    the task's, the one it would have set.
    """

    def __init__(self, *, find_existing: str, **kwargs: Any) -> None:
        # Before the container starts: a task without its index fails at once.
        self.search = SEARCHES[find_existing]
        image = get_swebench_docker_image_name({"instance_id": find_existing})
        super().__init__(image=image, **kwargs)

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict[str, Any]:
        """Answer find_existing here; run every other command in the container."""
        found = answer(action.get("command", ""), self.search)
        return found if found is not None else super().execute(action, cwd, timeout=timeout)


def task_config(config: dict, variant: str, instance_id: str) -> dict:
    """Return the config a run of `variant` on a task starts from: a copy of `config`, whose
    environment for search-r2 is FindExistingEnvironment with the task's index. Nothing else
    differs between the variants."""
    cfg = copy.deepcopy(config)
    if variant == "search-r2":
        cfg["environment"]["environment_class"] = CLASS
        cfg["environment"]["find_existing"] = instance_id
    return cfg
