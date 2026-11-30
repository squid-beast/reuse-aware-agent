import csv
import json
import platform
import subprocess
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
# The smoke run T27 reads (make smoke's default run id).
SMOKE = "smoke-v1"
# An image the registry has: only a refused pull of it shows that --pull=never works, as a run of
# a missing SWE-bench name fails either way.
HELLO = "hello-world:latest"
# Runs in a task container under the testbed's Python, which can be as old as 3.6. It asks the
# metadata service for an instance profile's credentials, without and with an IMDSv2 token.
IMDS_PROBE = """\
import json
import urllib.error
import urllib.request

BASE = "http://169.254.169.254/latest/"
CREDENTIALS = "meta-data/iam/security-credentials/"


def call(path, method="GET", headers=None):
    request = urllib.request.Request(BASE + path, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(request, timeout=3) as response:
            return response.getcode(), response.read().decode()
    except urllib.error.HTTPError as err:
        return err.code, ""
    except Exception:
        return None, ""


tokenless = call(CREDENTIALS)[0]
put, token = call("api/token", "PUT", {"X-aws-ec2-metadata-token-ttl-seconds": "60"})
with_token = None
if put == 200:
    with_token = call(CREDENTIALS, headers={"X-aws-ec2-metadata-token": token})[0]
print("IMDS " + json.dumps({"tokenless": tokenless, "token": put, "with_token": with_token}))
"""


def _on_the_host() -> None:
    # make test-host refuses other machines; this keeps a direct pytest run there off Docker.
    if (platform.system(), platform.machine()) != ("Linux", "x86_64"):
        pytest.skip("x86_64 host only")


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _docker_run(*args: str, stdin: str | None = None) -> subprocess.CompletedProcess:
    # Never a pull: every image these runs name must be local already.
    return subprocess.run(
        ["docker", "run", "--rm", "--pull=never", *args],
        input=stdin,
        capture_output=True,
        text=True,
        timeout=300,
    )


@pytest.mark.integration
def test_T26_images_match_and_never_pull() -> None:
    _on_the_host()
    images_file = ROOT / "data" / "images.json"
    if not images_file.is_file():
        pytest.skip("after make check-images")
    # Imported here: make test and CI collect this file, and the runner loads mini-swe-agent.
    from integrations import runner

    recorded = _json(images_file)["images"]
    ids = [task["instance_id"] for task in _json(ROOT / "data" / "tasks.json")["tasks"]]
    assert sorted(recorded) == sorted(ids)
    assert [iid for iid in ids if recorded[iid]["gold"] != "resolved"] == []
    for iid in ids:
        entry = recorded[iid]
        # The agent starts docker.io/<image>, the harness grades <image>: one local image, the
        # one the gold check recorded.
        name = runner.get_swebench_docker_image_name({"instance_id": iid})
        assert name == f"docker.io/{entry['image']}"
        local = runner.local_image(entry["image"])
        assert local is not None and local == runner.local_image(name), iid
        assert local["id"] == entry["id"], iid
        assert set(entry["repo_digests"]) <= set(local["repo_digests"]), iid
        assert local["size_bytes"] == entry["size_bytes"], iid

    assert runner.local_image(HELLO) is None, f"remove it first: docker rmi {HELLO}"
    refused = _docker_run(HELLO)
    assert refused.returncode != 0, refused.stdout
    assert runner.local_image(HELLO) is None

    # A container of the first task's image on Docker's default bridge, as the agent's run.
    probe = _docker_run(
        "-i",
        recorded[ids[0]]["image"],
        "bash",
        "-c",
        "source /opt/miniconda3/bin/activate && conda activate testbed && python -",
        stdin=IMDS_PROBE,
    )
    assert probe.returncode == 0, probe.stderr
    lines = [line for line in probe.stdout.splitlines() if line.startswith("IMDS ")]
    assert len(lines) == 1, probe.stdout
    statuses = json.loads(lines[0].removeprefix("IMDS "))
    assert 200 not in (statuses["tokenless"], statuses["with_token"]), statuses


@pytest.mark.integration
def test_T27_smoke_run_reconciles(tmp_path: Path) -> None:
    _on_the_host()
    run_dir = ROOT / "runs" / SMOKE
    manifest_file = run_dir / "manifest.json"
    if not manifest_file.is_file() or _json(manifest_file)["grade"] is None:
        pytest.skip(f"after make smoke and make grade RUN={SMOKE}")
    # Imported here, as T26 imports the runner.
    from eval import metrics

    manifest = _json(manifest_file)
    tasks = _json(ROOT / "data" / "tasks.json")
    iid = tasks["tasks"][0]["instance_id"]
    assert (manifest["status"], manifest["instances"]) == ("final", [iid])
    recorded = _json(ROOT / "data" / "images.json")["images"][iid]
    assert manifest["images"][iid]["id"] == recorded["id"]

    # The one report the grade record names, and it settles the task.
    report_file = run_dir / manifest["grade"]["report"]
    assert sorted((run_dir / "grades").glob("*.json")) == [report_file]
    report = _json(report_file)
    assert report["infra_failure_ids"] == []
    lists = ("resolved_ids", "unresolved_ids", "error_ids", "empty_patch_ids")
    assert sum(iid in report[name] for name in lists) == 1

    # The bash tool reached the model, and prompt caching read the prefix after the first call.
    messages = _json(run_dir / iid / f"{iid}.traj.json")["messages"]
    assert any(m.get("role") == "assistant" and m.get("tool_calls") for m in messages)
    # One saved response per model call, in order: an answer without a tool call keeps its own.
    responses = [
        m["extra"]["response"]
        for m in messages
        if isinstance((m.get("extra") or {}).get("response"), dict)
    ]
    cached = [
        ((r.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        for r in responses
    ]
    assert any(n > 0 for n in cached[1:]), cached

    # make eval's checks on the folder, into a temporary results folder: the smoke's one task is a
    # smaller set with its own tasks file, and the smoke never enters the repo's results/.
    (tmp_path / "tasks.json").write_text(
        json.dumps({**tasks, "tasks": tasks["tasks"][:1]}), encoding="utf-8"
    )
    for name, columns in (("runs.csv", metrics.RUNS_COLUMNS), ("reuse.csv", metrics.REUSE_COLUMNS)):
        (tmp_path / name).write_text(",".join(columns) + "\n", encoding="utf-8")
    kept = [ROOT / "results" / name for name in ("runs.csv", "reuse.csv")]
    before = [path.read_bytes() for path in kept]
    metrics.main(
        [
            *("--run-dir", str(run_dir), "--tasks", str(tmp_path / "tasks.json")),
            *("--repos", str(ROOT / ".cache" / "repos"), "--results", str(tmp_path)),
        ]
    )
    for name in ("runs.csv", "reuse.csv"):
        with (tmp_path / name).open(newline="", encoding="utf-8") as f:
            assert [(row["run_id"], row["task_id"]) for row in csv.DictReader(f)] == [(SMOKE, iid)]
    assert [path.read_bytes() for path in kept] == before
