import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from minisweagent.config import get_config_from_spec
from minisweagent.environments import docker
from minisweagent.environments.docker import DockerEnvironment
from minisweagent.run.benchmarks.swebench import get_sb_environment, get_swebench_docker_image_name

from data.make_dataset import reuse_block
from eval.golden_reuse import Func
from index.build_index import build_index
from index.retrieve import EmbeddingRetriever
from integrations import find_existing, round2

ROOT = Path(__file__).resolve().parents[2]
IID = "org__proj-1"
FUNCS = [
    Func(name=f"f{i}", qualname=f"f{i}", path="pkg/a.py", line=i, signature=f"f{i}(x)", doc="Do.")
    for i in range(1, 8)
]
USAGE = {"output": find_existing.USAGE + "\n", "returncode": 2, "exception_info": ""}


class FakeSearch:
    # Ranks the functions in their order and records each query.
    def __init__(self) -> None:
        self.queries: list[str] = []

    def top_k(self, query: str, k: int = 5) -> list[Func]:
        self.queries.append(query)
        return FUNCS[:k]


@pytest.fixture
def search(monkeypatch: pytest.MonkeyPatch) -> FakeSearch:
    found = FakeSearch()
    monkeypatch.setitem(find_existing.SEARCHES, IID, found)
    return found


def test_T34_find_existing_prints_the_top_5_in_the_list_format(search: FakeSearch) -> None:
    listed = {"output": reuse_block(FUNCS[:5]) + "\n", "returncode": 0, "exception_info": ""}
    assert find_existing.answer("find_existing save the form", search) == listed
    assert find_existing.answer("  find_existing\t'save  form' \n", search) == listed
    assert find_existing.answer('find_existing "many to" many', search) == listed
    # What a shell would read as one quoted word is words to search, whatever it holds.
    assert find_existing.answer('find_existing "get_queryset()" users', search) == listed
    assert find_existing.answer("find_existing 'cost $'", search) == listed
    assert search.queries == [
        "save the form",
        "save  form",
        "many to many",
        "get_queryset() users",
        "cost $",
    ]


def test_T34_find_existing_never_reaches_a_shell(search: FakeSearch) -> None:
    for command in (
        "find_existing",
        "find_existing   ",
        'find_existing ""',
        "find_existing 'save",
        "find_existing save | head",
        'find_existing "save" | head',
        "find_existing save; ls",
        "find_existing save && ls",
        "find_existing $(id)",
        "find_existing `id`",
        "find_existing save > out.txt",
        "find_existing save\\ form",
        "find_existing save\nls",
    ):
        assert find_existing.answer(command, search) == USAGE, command
    assert search.queries == []
    # Every other command is the container's, as in every variant.
    for command in (
        "ls",
        "cd /testbed && find_existing save",
        "find_existing_x a",
        "echo find_existing",
        "",
    ):
        assert find_existing.answer(command, search) is None, command


@pytest.fixture
def no_docker(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    # The container is never started; each docker exec is recorded and prints "ran".
    ran: list[list[str]] = []

    def start(self: DockerEnvironment) -> None:
        self.container_id = "c0ffee"

    def run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        ran.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="ran\n")

    monkeypatch.setattr(DockerEnvironment, "_start_container", start)
    monkeypatch.setattr(docker.subprocess, "run", run)
    return ran


def test_T34_search_r2_environment_answers_before_the_container(
    search: FakeSearch, no_docker: list[list[str]]
) -> None:
    config = get_config_from_spec(ROOT / "config" / "mini.yaml")
    instance = {"instance_id": IID}
    env = get_sb_environment(find_existing.task_config(config, "search-r2", IID), instance)
    assert type(env) is find_existing.FindExistingEnvironment
    # The image mini-swe-agent would have set, and config/mini.yaml's settings.
    assert env.config.image == get_swebench_docker_image_name(instance)
    assert env.config.run_args == config["environment"]["run_args"]
    assert env.execute({"command": "find_existing save"})["returncode"] == 0
    assert no_docker == []
    assert env.execute({"command": "ls -la"})["output"] == "ran\n"
    assert len(no_docker) == 1 and no_docker[0][-1] == "ls -la"
    # Other variants keep mini-swe-agent's own environment, where find_existing is no command.
    other = get_sb_environment(find_existing.task_config(config, "examples-r2", IID), instance)
    assert type(other) is DockerEnvironment
    other.execute({"command": "find_existing save"})
    assert len(no_docker) == 2


def test_T34_search_r2_without_an_index_starts_no_container(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def start(self: DockerEnvironment) -> None:
        raise AssertionError("a container was started")

    monkeypatch.setattr(DockerEnvironment, "_start_container", start)
    config = get_config_from_spec(ROOT / "config" / "mini.yaml")
    with pytest.raises(KeyError, match=IID):
        get_sb_environment(
            find_existing.task_config(config, "search-r2", IID), {"instance_id": IID}
        )


class WordCounts:
    # A fake encoder: a constant, so no text gets a zero vector, then one count per word.
    words = ("save", "clean", "form", "model", "copy", "query", "user")

    def __init__(self) -> None:
        self.texts = 0

    def encode(self, texts: list[str]) -> np.ndarray:
        self.texts += len(texts)
        return np.array([[1, *(t.lower().count(w) for w in self.words)] for t in texts], float)


SOURCE = "\n".join(
    f"def {name}(x):\n    '''{doc}'''\n    return x\n\n"
    for name, doc in [
        ("save_form", "Save the form."),
        ("clean_form", "Clean the form."),
        ("save_model", "Save the model."),
        ("copy_model", "Copy the model."),
        ("run_query", "Run a query."),
        ("load_user", "Load a user."),
        ("save_user", "Save a user."),
    ]
)


def _git(cwd: Path, *args: str) -> str:
    done = subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)
    return done.stdout.strip()


@pytest.fixture
def task(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    # A task repository with seven functions, and the round's clone and vector folders.
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "pkg" / "funcs.py").write_text(SOURCE, encoding="utf-8")
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "funcs")
    monkeypatch.setattr(round2, "REPOS", tmp_path / "repos")
    monkeypatch.setattr(round2, "EMB", tmp_path / "emb")
    return {"instance_id": IID, "repo": str(repo), "base_commit": _git(repo, "rev-parse", "HEAD")}


# Its scores with WordCounts: 0.800 0.800 0.429 0.308 0.308, then 0.086 and 0.062.
ISSUE = "Save the form, then clean the form."


def _blocks_list(task: dict[str, str], encoder: WordCounts) -> EmbeddingRetriever:
    # What make round2-blocks does: the index's vectors into the cache.
    with round2.worktree(round2.ensure_clone(task["repo"], round2.REPOS), task["base_commit"]) as t:
        funcs = build_index(t)
    return EmbeddingRetriever(funcs, encoder, cache_dir=round2.EMB)


def test_T34_index_uses_cached_vectors_and_gives_back_the_list(task: dict[str, str]) -> None:
    shown = _blocks_list(task, WordCounts()).top_k(ISSUE, 5)
    encoder = WordCounts()
    index = round2.index_task(task, ISSUE, shown, encoder)
    # Only the issue was encoded: every function's vector came from the cache.
    assert encoder.texts == 1
    listed = find_existing.answer("find_existing copy the model", index)
    assert listed is not None and "`pkg.funcs.copy_model(x)`: Copy the model." in listed["output"]
    assert encoder.texts == 2
    assert index.top_k(ISSUE, 5) == shown


def test_T34_index_refuses_missing_vectors_and_another_list(task: dict[str, str]) -> None:
    ranked = _blocks_list(task, WordCounts())
    shown = ranked.top_k(ISSUE, 5)
    for path in round2.EMB.iterdir():
        path.rename(path.with_name(f"moved-{path.name}"))
    with pytest.raises(RuntimeError, match="7 function vectors are not in"):
        round2.index_task(task, ISSUE, shown, WordCounts())
    for path in round2.EMB.iterdir():
        path.rename(path.with_name(path.name.removeprefix("moved-")))
    # A list with a function the issue ranks last, or one the index lacks: the index, the
    # vectors or the model are not the list's.
    last = ranked.funcs[int(np.argmin(ranked.scores(ISSUE)))]
    gone = Func(
        name="gone", qualname="gone", path="pkg/funcs.py", line=99, signature="gone()", doc=""
    )
    for wrong in (last, gone):
        with pytest.raises(RuntimeError, match="does not give back the committed list"):
            round2.index_task(task, ISSUE, [*shown[:4], wrong], WordCounts())
