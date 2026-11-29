# Host runbook

The commands that run the experiment on the x86_64 Linux host, an EC2 instance: setup, the gold check of the task images, the smoke run, Gate A, the baseline run, Gate B and its results (PR 7). PR 8 runs the other variants the same way. Nothing here runs while PR 7 is built, and nothing here is automated: each step is run by hand, in order.

## Rules for every step

- **Who.** "Owner" marks a step only the owner does. Claude runs the other steps only after the owner's go-ahead in chat and with host access (Q5); no paid model call happens without that go-ahead. Claude never reads, prints or copies `.env`.
- **Shell.** The host shell is bash. Every host shell starts with `cd ~/reuse-aware-agent && export UV_FROZEN=1 UV_NO_SYNC=1`, so `uv run` neither re-syncs the dependency groups nor rewrites `uv.lock`, as in CI.
- **Never on the host:** `make setup` (it syncs the default groups, whose `embeddings` group brings the CUDA build of torch), `make tasks`, `make blocks` and `make test-integration` (T05 needs the `embeddings` group; the host's own tests are `make test-host`'s, and each suite keeps its own status column). When a message says `uv sync --frozen`, the host's command is still `uv sync --frozen --no-group embeddings --group harness`.
- **tmux.** Every long or paid command runs inside the tmux session `pr7` (`tmux attach -t pr7`), so an SSH drop cannot end it.
- **Stopping a run.** `pkill -TERM -f 'integrations.runner run'`: queued tasks are refused, running ones end `Stopped` at their next model call, and every call is booked. Never `kill -9` a run or a grade, and never stop the instance during one: a call in flight is then booked nowhere.
- **Exit codes.** Through make every failure exits 2, so a run's outcome is read from `runs/<id>/manifest.json` (`status`, `stopped_reason`), never from make's code. The runner itself exits 0 when the run ends `final`, 3 when it ends `stopped`, and 1 when it refuses to start (before any run folder exists).
- **One checkout.** The host keeps one checkout of the repo: the runner lock (`runs/runner.lock`) and the spend cap (`SPEND_CAP_USD` over every `runs/**/calls.jsonl` and `runs/**/unpriced.jsonl`) count one `runs/` folder.
- **Stopped runs.** A run that ends `stopped` is committed before anything else, in its own commit, so its booked spend stays in git and a deletion shows: the LOG line "- <date> · Record stopped run <id>: its manifest, calls.jsonl, unpriced.jsonl and preds.json stay in git, so the spend cap keeps counting them", then
  ```sh
  make report
  git add runs/<id> results/LOG.md reports/test-status.json README.md docs/test-cases.md
  git commit -m "Record stopped run <id>" -m "Stopped run kept for the spend cap. T22 passes."
  ```
- **Commits.** Each commit gets one LOG line on top of `results/LOG.md`, then `make report`, then `git add` of the named files only. The subject has at most 50 characters and the body 1 to 3 lines with the test ids, with no attribution (CLAUDE.md).
- **AWS.** Only steps 1 and 13 call AWS, from the Mac, in the project's selected Region. Changing the project's AWS settings (the instance profile, the metadata options, a spend limit) is the owner's. An `AccessDenied` from an `aws` command that worked before can mean that the project's spend limit has paused it: the owner checks AWS Settings > Billing.
- **Upgrades.** Until PR 8's last grade, Docker and containerd keep their versions (a daemon restart fails every running task's container), and so does the Python the venv runs on (step 4). How to hold them depends on the host, for example `apt-mark hold` under unattended upgrades; the owner decides.

## Owner questions

Each blocks the step named, nothing before it.

| Q | Decision | Blocks step |
| --- | --- | --- |
| Q1 | A task whose gold patch does not resolve: drop it from every variant, or select a replacement, which writes a new `data/tasks.json` and changes its pin in `tests/unit/test_provenance.py`? `data/tasks.json` has no spare task. | 7 |
| Q2 | A task that needs a rerun: (a) a merged eval under the old run id, (b) two results rows for the variant, or (c) a rerun of the whole variant under a new run id? `make eval` refuses a rerun folder; the merge is not built. | 11 |
| Q3 | Do `ContextWindowExceededError` and the other provider errors that end a task stay refused (a rerun, where they may come back), or do they count as agent outcomes? | 11 |
| Q4 | Which `SPEND_CAP_USD` goes into the host's `.env` before the smoke run? The plan proposes $23, under an Anthropic Console workspace limit of about $25. | 5, 8 |
| Q5 | How is the host reached (an SSH alias, or SSM, where `scp` needs SSH over SSM), and may Claude start and stop the instance? | 1, 3, 13 |
| Q6 | Which finish time of the experiment triggers a stop and a re-scope at Gate B? | 10 |
| Q7 | Log in to Docker Hub on the host before the gold check? Anonymous pull limits may interrupt the 30 pulls; a rerun pulls only what is missing. | 7 |
| Q8 | A regrade under a new grade id flags the same tasks with the same reasons (the harness's failure classifier also reads the applied patch, so a patch or test log that carries a failure signature is flagged every time): which rule decides such a task? The grader keeps no report with an infrastructure failure. | 7, 8, 11 |
| Q9 | If the instance has an instance profile: require IMDSv2 with a hop limit of 1 before any run, or detach the profile while runs go on? | 1 |

## 1. Setup, the harness rows and the gold check

Variables on the Mac:

```sh
REPO=<this repo's checkout on the Mac>
S=<a scratch folder on the Mac>
HOST=<ssh alias of the x86_64 host>                # owner (Q5)
IID=<its EC2 instance id>
REGION=<the project's selected Region>             # AWS Settings > View all projects > Overview > Additional Info > Region; else ~/.aws/config
HEAD=$(git -C "$REPO" rev-parse run/baseline)      # PR 7's commits, pushed, the PR open
```

1. **Start the instance** (Mac; only if the owner allows it, Q5), then look at the host:
   ```sh
   aws ec2 start-instances --region "$REGION" --instance-ids "$IID"
   aws ec2 wait instance-running --region "$REGION" --instance-ids "$IID"
   ssh "$HOST" 'uname -sm; nproc; free -g; docker version --format "{{.Server.Version}}"'   # Linux x86_64, 4, about 15 GiB
   aws ec2 describe-instances --region "$REGION" --instance-ids "$IID" \
     --query 'Reservations[0].Instances[0].[IamInstanceProfile.Arn,MetadataOptions]'      # read-only
   ```
   Go on only when it shows no instance profile (`null`), or `MetadataOptions` with `HttpEndpoint` `disabled`, or with `HttpTokens` `required` and `HttpPutResponseHopLimit` 1; otherwise stop and ask the owner (Q9). The agent's containers run on Docker's default bridge network and the grading containers with `CAP_SYS_ADMIN`, so commands the model writes, or a patch under test, could read an instance profile's credentials from the metadata service and write them into a committed `preds.json`. T26 checks from a task container that no credentials come back.

2. **Disk** (host): Docker's root on EBS with at least 120 GB free; otherwise stop and tell the owner.
   ```sh
   R=$(docker info -f '{{.DockerRootDir}}'); D=$(findmnt -no SOURCE -T "$R"); echo "$R $D"
   df -BG --output=avail "$R" | tail -1              # at least 120G
   lsblk -s -no NAME,MODEL "$D"                      # its disk: "Amazon Elastic Block Store", not "... Instance Storage"
   docker info -f '{{.Driver}} {{.DriverStatus}}'    # the storage driver, for the LOG line of step 7
   ```
   Instance-store data is lost when the instance stops, and the images must last until PR 8 is graded. When the driver status names `io.containerd.snapshotter` (Docker's containerd image store), the image content lives under containerd's root, which the runner's free-space check reads as `/var/lib/containerd`, containerd's default: `df -BG --output=avail /var/lib/containerd | tail -1` must show the 120 GB too, and when containerd's `root` setting (`/etc/containerd/config.toml`) names another folder, stop and tell the owner. Below 15 GB free on Docker's root, containerd's or the disk of `runs/`, a run, a grade and the gold check refuse to start, and a running batch starts no further task.

3. **Code**, from the Mac to the host as a git bundle. The repo is public, but the host gets exactly the Mac's branch and sends its commits back the same way (step 12), so no GitHub credential goes to the host.
   ```sh
   git -C "$REPO" bundle create "$S/pr7.bundle" run/baseline && git -C "$REPO" bundle verify "$S/pr7.bundle"
   scp "$S/pr7.bundle" "$HOST:"
   ssh "$HOST"
   git clone --branch run/baseline ~/pr7.bundle ~/reuse-aware-agent && cd ~/reuse-aware-agent
   git rev-parse HEAD                                # equals $HEAD on the Mac
   git config --local user.name '<as on the Mac>'; git config --local user.email '<as on the Mac>'   # git config --local -l on the Mac
   ```

4. **Install** (host):
   ```sh
   cd ~/reuse-aware-agent && export UV_FROZEN=1 UV_NO_SYNC=1
   uv --version                                      # uv 0.12.3, which pyproject.toml requires; else the owner installs that version
   uv sync --frozen --no-group embeddings --group harness
   uv run python -c 'import importlib.metadata as m; print(m.version("mini-swe-agent"), m.version("swebench"))'   # 2.4.6 5.0.2
   uv run python -c 'import platform, sys; print(platform.python_version(), sys.base_prefix)'   # for the LOG line of step 7
   test -x .venv/bin/swebench && ! uv run python -c 'import torch' 2>/dev/null && echo groups-ok
   uv run pre-commit install                         # the gitleaks hook, for the commits made here
   make lint && make test && test -z "$(git status --porcelain)" && echo clean
   ```
   The first commit on the host builds gitleaks (a Go download, a few minutes). Every run records the Python version, patch included (`versions.python` in its manifest). A `sys.base_prefix` under `~/.local/share/uv/python` is a Python uv installed: never run `uv python install` or `uv python upgrade` until PR 8's last variant is evaluated. One under `/usr` is the system's: its package is held (see the rules).

5. **`.env`** (owner, by hand, on the host only): `(umask 077; ${EDITOR:-vi} .env)` with `ANTHROPIC_API_KEY=` and `SPEND_CAP_USD=` (Q4) and nothing else. `require_env` refuses a `.env` that sets `LITELLM_MODE` or `LITELLM_OFFLINE_MODE`, and the runner refuses any `MSWEA_*` setting but the two it sets itself, and a set `LLM_CACHE_DIR`, from `.env` or the shell. Neither value is exported in the host shell or a profile: the runner refuses to start when one is ("set before the repo .env was read"). Check: `git check-ignore -q .env && echo ignored`.

6. **Datasets and harness rows** (host; Hugging Face):
   ```sh
   make datasets                                     # data/datasets/{baseline,tfidf,embeddings,harness}/test.parquet
   test -z "$(git status --porcelain)" && echo clean
   ```

7. **Gold check** (host; no API cost). Owner: `docker login` first if Q7 says so.
   ```sh
   tmux new -s pr7
   make check-images 2>&1 | tee -a ~/check-images.log; echo "exit ${PIPESTATUS[0]}"   # 0, or make's 2
   ```
   It pulls each missing task image once (30 minutes allowed per pull), grades the 30 gold patches with swebench 5.0.2 and writes `data/images.json`; its last line is `{"gold_run_id": "gold-<UTC>", "gold": {"resolved": 30}}`.
   - `docker pull <image> failed: run make check-images again, which pulls only the images still missing`, `the harness exited <n> and ...`, or `gold.<id>.json does not settle every task: ...; run it again: a new id grades every task again`: run the same command again. Present images are never pulled again.
   - `...; <report> flagged the same tasks for the same reasons, so another run will not help: ask the owner`: stop and ask the owner (Q8).
   - `low disk: <n> GB free, below 15 GB`: stop and tell the owner.
   - `gold patch does not resolve: [<ids>]; .../data/images.json is written, and runs refuse these tasks`: stop and ask the owner (Q1).
   - Any other error, or the same one twice: stop and ask the owner.
   ```sh
   make test-host                                    # T26 passes; T27 skips: no smoke run yet
   docker system df                                  # the image space, for the LOG line
   ```
   T26 needs `hello-world:latest` absent (`docker rmi hello-world:latest` if not): only a refused pull of an image the registry has shows that `--pull=never` works. Then the LOG line "- <date> · Record the gold-checked task images: `data/images.json` holds the 30 task images by id and digest with their gold verdicts (`make check-images`, swebench 5.0.2 on the ADR 0003 rows; Docker storage driver <step 2's driver>, Python <step 4's version>); T26 passes", and:
   ```sh
   make report
   git add data/images.json results/LOG.md reports/test-status.json README.md docs/test-cases.md
   git commit -m "Record the gold-checked task images" -m "30 images pinned by id and digest; gold verdicts in data/images.json. T26 passes."
   test -z "$(git status --porcelain)" && echo clean
   ```

## 2. Smoke, Gate A, baseline, Gate B, results

8. **Smoke run** (host; paid: the owner's go-ahead in chat, with the cap confirmed, Q4). Inside tmux (`tmux attach -t pr7`):
   ```sh
   SMOKE=smoke-v1                                    # T27 reads runs/smoke-v1; a second smoke is smoke-v2
   make smoke RUN=$SMOKE 2>&1 | tee ~/$SMOKE.out     # the runner's last line: {"run_id": ..., "status": ..., "stopped_reason": ...}
   uv run python -c 'import json, sys; m = json.load(open(f"runs/{sys.argv[1]}/manifest.json")); print(m["status"], m["stopped_reason"])' $SMOKE   # final None
   make status RUN=$SMOKE
   time make grade RUN=$SMOKE                        # its time feeds Gate B
   make test-host                                    # T26 and T27 pass
   ```
   The smoke run is the first task of `data/tasks.json` on the baseline variant. A refused start names its check (the table below). A stopped smoke run (commit it first, see the rules), an exit status that is no agent outcome (`make status` marks the task `rerun`) or a failing T27: stop and ask the owner. T27 reads `runs/smoke-v1` only, so a smoke run under another id needs T27 pointed at it, which the owner decides.

9. **Gate A** (owner), from:
   ```sh
   make status RUN=$SMOKE                            # spent_usd and the exit status
   wc -l < runs/$SMOKE/calls.jsonl                   # answered calls, one per step
   uv run python -c 'import json, sys; m = json.load(open(f"runs/{sys.argv[1]}/manifest.json")); print({k: v["wall_s"] for k, v in m["tasks"].items()})' $SMOKE
   grep -Eo '"finish_reason": ?"length"' runs/$SMOKE/*/*.traj.json | wc -l   # truncated answers
   ```
   The owner sets `agent.step_limit` (the binding limit) and `agent.cost_limit` (3 × the smoke's cost) in `config/mini.yaml`, and `model.max_tokens` only if answers were truncated: one file for every variant. T19 and T22 read these values from the file and T21 leaves them free, so `make test` still passes.

   **From Gate A until PR 8's last variant is evaluated, keep the host's Python (its patch version included), `uv.lock`, `config/mini.yaml` and the agent limits unchanged.** `make eval` refuses a variant whose settings differ from those of a run already in `results/` (its config's sha256, its limits but the spend cap, the versions of Python, mini-swe-agent and LiteLLM, the workers, the model and the task images, read from the manifests), and it finds that only after the variant's paid run.

   The smoke run never gets a `make eval`: it ran with the limits from before Gate A, and T27 evaluates it into a temporary folder instead. `git add runs/$SMOKE` stages only what `.gitignore` keeps (the manifest, `calls.jsonl`, `unpriced.jsonl`, `preds.json` and the report in `grades/`). The LOG line "- <date> · Add smoke run and set limits: runs/smoke-v1 (the first task of data/tasks.json, graded; T27 passes); agent.step_limit and agent.cost_limit set from it in config/mini.yaml for every variant", and:
   ```sh
   make lint && make test
   make report
   git add config/mini.yaml runs/$SMOKE results/LOG.md reports/test-status.json README.md docs/test-cases.md
   git commit -m "Add smoke run and set limits" -m "Smoke graded; limits set from it for every variant (numbers in its manifest). T21, T27 pass."
   test -z "$(git status --porcelain)" && echo clean
   ```

10. **Baseline run** (host; paid). First the Python check, then the run in a new tmux window:
    ```sh
    uv run python -c 'import json, platform; print(platform.python_version(), json.load(open("runs/smoke-v1/manifest.json"))["versions"]["python"])'   # the same twice
    tmux new-window -t pr7
    make run VARIANT=baseline RUN=baseline-v1 2>&1 | tee ~/baseline-v1.out   # the runner's last line: the status JSON
    make status RUN=baseline-v1                      # in another window, as often as wanted; read-only, takes no lock
    ```
    **Gate B**, once `make status` shows `finished` at 5 or more. The experiment still to pay for is this run's unfinished tasks plus PR 8's 70 task-runs (30 tfidf, 30 embeddings, 10 planted):
    ```sh
    GRADE_S=<the smoke's grade time in seconds, from step 8>
    uv run python - baseline-v1 "$GRADE_S" <<'EOF'
    import json, sys
    from integrations import llm, runner
    run_id, grade_s = sys.argv[1], float(sys.argv[2])
    s = runner.status(run_id)
    cap = json.load(open(f"runs/{run_id}/manifest.json"))["limits"]["spend_cap_usd"]
    left = s["instances"] - s["finished"] + 70
    print(json.dumps({
        "projected_usd": s["mean_usd_per_task"] * left,
        "room_usd": cap - llm.spent_usd(llm.RUNS_ROOT) - 3,
        "hours_left": (2 * s["elapsed_s"] / s["finished"] + grade_s) * left / 2 / 3600,
    }))
    EOF
    ```
    `room_usd` is `SPEND_CAP_USD` minus the spend of every folder under `runs/` (the smoke runs included) minus $3. A torn last line of a spend file, while the run appends, raises: run it again. When `projected_usd` is above `room_usd`, or the finish (now plus `hours_left`) is after the owner's deadline (Q6): `pkill -TERM -f 'integrations.runner run'`, wait until `runs/baseline-v1/manifest.json` reads `stopped`, commit the folder (see the rules) and ask the owner.

11. **Grade, eval, report** (host; no API cost):
    ```sh
    uv run python -c 'import json; m = json.load(open("runs/baseline-v1/manifest.json")); print(m["status"], m["stopped_reason"])'   # final None
    uv run python -c 'import sys; from integrations import runner; print([i for i, t in runner.status(sys.argv[1])["tasks"].items() if t["rerun"]])' baseline-v1   # []
    time make grade RUN=baseline-v1 2>&1 | tee ~/grade-baseline-v1.out
    make eval RUN=baseline-v1                        # {"run_id": "baseline-v1", "rows_appended": 30, ...}; clones the 7 task repos into .cache/repos (GitHub)
    ```
    A manifest that ends `stopped`, or tasks marked `rerun`: stop before the grade and ask the owner (Q2, Q3). A rerun goes into a new folder, `make run VARIANT=baseline RUN=<new id> INSTANCES=<the marked ids> RERUN_OF=baseline-v1`, and the runner refuses one that names a task the old run's status does not mark. A grade that says `does not settle every task: ...; run it again` is run once more; one that says the same tasks came back for the same reasons is the owner's (Q8). Then the LOG line "- <date> · Add baseline run results: runs/baseline-v1 (30 tasks, final, graded with swebench 5.0.2 on the ADR 0003 rows) and its rows in results/; the numbers are in the README results table", and:
    ```sh
    make report
    git add runs/baseline-v1 results README.md paper/PAPER.md docs/test-cases.md reports/test-status.json
    git commit -m "Add baseline run results" -m "baseline-v1 final and graded; results in the README table. T25, T26, T27 pass."
    test -z "$(git status --porcelain)" && echo clean
    ```

12. **Back to the Mac**, where nobody commits to `run/baseline` meanwhile:
    ```sh
    git bundle create ~/back.bundle <HEAD>..run/baseline && git bundle verify ~/back.bundle   # host, with the Mac's $HEAD
    scp "$HOST:back.bundle" "$S/back.bundle" && git -C "$REPO" bundle verify "$S/back.bundle"   # Mac, from here on
    git -C "$REPO" pull --ff-only "$S/back.bundle" run/baseline
    cd "$REPO" && make lint && make test && make report && git status --porcelain -- README.md paper docs reports results   # prints nothing
    git push origin run/baseline                     # the PR branch, never main
    rsync -a "$HOST:reuse-aware-agent/runs/" "$REPO/runs/"   # optional: the trajectories and raw logs, which git ignores
    ```

13. **Stop the instance** (Mac; only if the owner allows it, Q5):
    ```sh
    aws ec2 stop-instances --region "$REGION" --instance-ids "$IID"
    aws ec2 wait instance-stopped --region "$REGION" --instance-ids "$IID"
    ```
    The EBS volume keeps the checkout, `.cache/` and the 30 images for PR 8, and bills its storage while the instance is stopped.

**PR 8** runs the other variants with steps 10 and 11, each under its own run id, each after this check against the baseline run's manifest (`True True`):

```sh
uv run python -c 'import hashlib, json, platform; m = json.load(open("runs/baseline-v1/manifest.json")); print(platform.python_version() == m["versions"]["python"], hashlib.sha256(open("config/mini.yaml", "rb").read()).hexdigest() == m["config_sha256"])'
```

14. **Images out**, after PR 8's last variant is graded, not in PR 7, with the owner's yes:
    ```sh
    R=$(docker info -f '{{.DockerRootDir}}'); before=$(df -B1 --output=avail "$R" | tail -1)   # R=/var/lib/containerd under the containerd image store (step 2)
    uv run python -c 'import json; print("\n".join(v["image"] for v in json.load(open("data/images.json"))["images"].values()))' | xargs docker rmi
    docker builder prune -af
    after=$(df -B1 --output=avail "$R" | tail -1); echo "freed $(( (after - before) / 1000000000 )) GB"
    ```
    Report the space freed, then ask the owner whether to keep the instance and its volume.

## When a run refuses to start

`make smoke` and `make run` check, in order, before the run folder exists; each refusal names its check.

| The runner says | Then |
| --- | --- |
| `agent runs need the x86_64 Linux host` | Run it on the host. |
| `another runner or grader holds .../runs/runner.lock` | Wait for the other run, grade or gold check: one at a time per checkout. |
| `ANTHROPIC_API_KEY` or `SPEND_CAP_USD` `set before the repo .env was read` | Unset it in the shell and its profile: on the host both come from `.env` only. |
| `missing env: ...` | Owner: fill in `.env` (step 5). |
| `mini-swe-agent settings [...] are set`, `MSWEA_GLOBAL_CONFIG_DIR is not ...`, `.../.cache/mswea/.env exists` | Unset the variables; owner: remove that `.env`. |
| `LLM_CACHE_DIR is set` | Unset it: experiment runs leave the response cache off. |
| `run id ... must match ...`, `runs/<id> exists` | Use a new run id: a run folder is written once. |
| `the checkout is not clean, commit first: [...]` | Commit first; only a finished run's untracked files under `runs/` may wait. |
| A key of `config/mini.yaml`: `config keys ... are refused`, `agent.step_limit must be ...` and the like | Put `config/mini.yaml` back to a version that T21 passes. |
| `<package> <version> is installed, uv.lock has <version>` | `uv sync --frozen --no-group embeddings --group harness`. |
| `no data/datasets/...`, `... does not hold the tasks of ... in order`, `... is not the pinned rows the gold check graded`, `... rows [...] are not the pinned rows with the blocks of ...` | `make datasets`. |
| `no .../data/images.json`, `...: run make check-images; every variant runs on the same images` | `make check-images` (step 7); a task without a resolved gold check is the owner's (Q1). |
| `--instances ...`, `--smoke runs the first task ...` | Name each task of `data/tasks.json` once, or give `--smoke` alone. |
| `--rerun-of ...` | A rerun names only tasks the old run's status marks `rerun`, with its variant, config, dataset, versions and images. |
| `low disk: <n> GB free, below 15 GB` | Free space on Docker's root, containerd's or the disk of `runs/`, or tell the owner. |
| `.../calls.jsonl:<n>: cost_usd is not a finite non-negative number` | Stop and ask the owner; never edit or delete a spend file. |
| `no price for ...`, `SPEND_CAP_USD must be a positive number`, `spent $... + 2 first calls of $... would pass SPEND_CAP_USD $...` | Stop and ask the owner (Q4). |

## Time and cost (estimates)

| Step | Wall time | API cost | Basis |
| --- | --- | --- | --- |
| 1-6 setup | about 0.5 h | 0 | estimate (uv sync, Python 3.11, the datasets) |
| 7 gold check | 2-3 h | 0 | 30 images of 1.1-1.5 GB compressed, about 3 GB each unpacked; 30 gold grades with 2 workers |
| 8 smoke and its grade | up to about 1 h: one task within its 1800 s wall-time limit, plus a container start, and one grade within the 1800 s eval timeout | about $1, plus one call (`agent.cost_limit` is checked before a call) | the plan's smoke budget |
| 10 baseline | at most 7.5 h (30 × 1800 s / 2 workers); Gate B gives the real mean | at most 30 × the Gate A `agent.cost_limit` plus one call per task, and never past `SPEND_CAP_USD` plus one call's worst case per worker | the plan expects about $0.15 per task-run |
| 11 grade | at most 7.5 h (30 × 1800 s / 2), usually far less | 0 | |
| 11 eval and report | about 0.25 h: 7 partial clones (django has 20 of the 30 tasks) | 0 | estimate |
| PR 7 in all | about 5-20 h of instance time | about $5.50 by the plan's numbers ($1 + 30 × $0.15); `SPEND_CAP_USD` is the hard bound | |

EC2 cost is the instance hours times the instance type's on-demand rate in the project's selected Region, plus the EBS volume's GB-months while it exists. The project's spend is in AWS Settings > Billing, and its costs in the AWS Billing and Cost Management console.
