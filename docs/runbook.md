# Host runbook

The commands that run the experiment on the x86_64 Linux host, an EC2 instance: setup, the gold check of the task images, the smoke run, Gate A, the baseline run, Gate B and its results (PR 7). PR 8 runs the other variants the same way. Nothing here runs while PR 7 is built, and nothing here is automated: each step is run by hand, in order.

## Rules for every step

- **Who.** "Owner" marks a step only the owner does. Claude runs the other steps only after the owner's go-ahead in chat and with host access (Q5); no paid model call happens without that go-ahead. Claude never reads, prints or copies `.env`.
- **Shell.** The host shell is bash. Every host shell starts with `cd ~/reuse-aware-agent && export UV_FROZEN=1 UV_NO_SYNC=1`, so an ad hoc `uv run` neither re-syncs the dependency groups nor rewrites `uv.lock`, as in CI (the make targets of the host steps pass `--no-sync` themselves).
- **Never on the host:** `make setup` (it syncs the default groups, whose `embeddings` group brings the CUDA build of torch), `make tasks`, `make blocks` and `make test-integration` (T05 needs the `embeddings` group; the host's own tests are `make test-host`'s, and each suite keeps its own status column). The host syncs only with `uv sync --frozen --no-group embeddings --group harness`, the command every refusal names. Round 2 is the one exception: it syncs the `embeddings` group too (R1).
- **tmux.** Every long or paid command runs inside the tmux session `pr7` (`tmux attach -t pr7`), so an SSH drop cannot end it.
- **Stopping a run.** `pkill -TERM -f 'integrations.runner run'`: queued tasks are refused, running ones end `Stopped` at their next model call, and every call is booked. Never `kill -9` a run or a grade, and never stop the instance during one: a call in flight is then booked nowhere. An interrupted grade or gold check can leave the harness's containers running: `docker ps --filter name=sweb.eval` lists them; ask the owner before removing any.
- **Exit codes.** Through make every failure exits 2, so a run's outcome is read from `runs/<id>/manifest.json` (`status`, `stopped_reason`), never from make's code. The runner itself exits 0 when the run ends `final`, 3 when it ends `stopped`, and 1 when it refuses to start (before any run folder exists).
- **One checkout.** The host keeps one checkout of the repo: the runner lock (`runs/runner.lock`) and the spend cap (`SPEND_CAP_USD` over every `runs/**/calls.jsonl` and `runs/**/unpriced.jsonl`) count one `runs/` folder.
- **Stopped runs.** A run that ends `stopped` is committed before anything else, in its own commit, so its booked spend stays in git and a deletion shows: the LOG line "- <date> · Record stopped run <id>: its manifest, calls.jsonl, unpriced.jsonl and preds.json stay in git, so the spend cap keeps counting them", then
  ```sh
  make report
  git add runs/<id> results/LOG.md reports/test-status.json README.md docs/test-cases.md
  git commit -m "Record stopped run <id>" -m "Stopped run kept for the spend cap. T22 passes."
  ```
- **Crashed runs.** A run whose process is gone (`pgrep -f 'integrations.runner run'` prints nothing: a SIGKILL, an OOM kill, a reboot, a failed last write) while its manifest still reads `running`: commit its folder as for a stopped run, then rerun the tasks this prints, exactly the ones the runner takes from such a run, under a new run id with `RERUN_OF=<id>` (step 11):
  ```sh
  uv run python -c 'import sys; from integrations import runner; print([i for i, t in runner.status(sys.argv[1], ended=True)["tasks"].items() if t["rerun"]])' <id>
  ```
  A task with `preds: false` in `make status` that this does not print ended with an agent outcome before the crash, but its patch never reached `preds.json`: ask the owner. A `*.tmp` file beside a manifest or `data/images.json` is a write a kill cut short (git ignores it; the real file is the last complete one). A JSON error from either command (a file the crash tore): stop and ask the owner. Before the rerun, look at the dead run's task containers: `docker ps --filter name=minisweagent-` lists them (mini-swe-agent names each `minisweagent-<8 hex>` and starts it with `sleep 2h`, removing it only in its own cleanup, which a SIGKILL or an OOM kill never runs; the container's `sleep 2h` (mini-swe-agent's `container_timeout`) ends 2 h after it started, and `--rm` in `config/mini.yaml`'s `run_args` then removes it, so the dead run's containers also remove themselves); none is in use once the runner is gone, and the owner decides before any is removed by hand, as for the harness's containers under "Stopping a run".
- **Commits.** Each commit gets one LOG line on top of `results/LOG.md`, then `make report`, then `git add` of the named files only. The subject has at most 50 characters and the body 1 to 3 lines with the test ids, with no attribution (CLAUDE.md). When the gitleaks hook refuses a commit (an agent's patch in `preds.json` can hold a secret-looking literal, such as a test settings key), stop and ask the owner; never skip the hook.
- **Container network.** Task and grading containers must not reach the tailnet or the VPC: the owner adds the DOCKER-USER rules of step 1a before any task container starts (before step 7's gold check) and re-checks them at every start (step 1). Internet access stays.
- **AWS.** Only steps 1 and 13 call AWS, from the Mac, in the project's selected Region. Changing the project's AWS settings (the instance profile, the metadata options, a spend limit) is the owner's. An `AccessDenied` from an `aws` command that worked before can mean that the project's spend limit has paused it: the owner checks AWS Settings > Billing.
- **Upgrades.** Until PR 8's last grade, Docker and containerd keep their versions (a daemon restart fails every running task's container), and so does the Python the venv runs on (step 4). How to hold them depends on the host, for example `apt-mark hold` under unattended upgrades; the owner decides.

## Owner questions

Each blocks the step named, nothing before it.

| Q | Decision | Blocks step |
| --- | --- | --- |
| Q1 | A task whose gold patch does not resolve: drop it from every variant, or select a replacement, which writes a new `data/tasks.json` and changes its pin in `tests/unit/test_provenance.py`? `data/tasks.json` has no spare task. | 7 |
| Q2 | A task that needs a rerun: (a) a merged eval under the old run id, (b) two results rows for the variant, or (c) a rerun of the whole variant under a new run id? `make eval` refuses a rerun folder; the merge is not built. | 11 |
| Q3 | Do `ContextWindowExceededError` and the other provider errors that end a task stay refused (a rerun, where they may come back), or do they count as agent outcomes? | 11 |
| Q4 | Which `SPEND_CAP_USD` goes into the host's `.env` before the smoke run? The plan proposes $23, under an Anthropic Console workspace limit of about $25. Answered 2026-11-29: the key has a $50 Anthropic Console spend limit; `SPEND_CAP_USD=48` in the host's `.env`, so the runner refuses calls $2 below the Console limit. | 5, 8 |
| Q5 | How is the host reached (an SSH alias, or SSM, where `scp` needs SSH over SSM), and may Claude start and stop the instance? Answered 2026-11-29: Tailscale. The owner starts the host instance with Tailscale on and gives its Tailscale name outside the repo; `HOST` is that name. The owner starts and stops the instance (steps 1 and 13 are the owner's). | 1, 3, 13 |
| Q6 | Which finish time of the experiment triggers a stop and a re-scope at Gate B? Answered 2026-11-29: no finish-time stop: every variant runs to its end with its grade, metrics and tests, with no planned stop but the spend cap (Gate B keeps its cost check; its `hours_left` is information only). | 10 |
| Q7 | Log in to Docker Hub on the host before the gold check? Anonymous pull limits may interrupt the 30 pulls; a rerun pulls only what is missing. Answered 2026-11-29: no Docker Hub login: anonymous pulls; a refused pull means `make check-images` again, which pulls only the missing images. Round 2, 2026-12-02: the owner logged in to Docker Hub on the host before `make round2-gold`. | 7 |
| Q8 | A regrade under a new grade id flags the same tasks with the same reasons (the harness's failure classifier also reads the applied patch, so a patch or test log that carries a failure signature is flagged every time): which rule decides such a task? The grader keeps no report with an infrastructure failure. | 7, 8, 11 |
| Q9 | The metadata service must be off, or IMDSv2 with a hop limit of 1, before any run (step 1): the owner sets it when step 1 shows otherwise. With an instance profile attached: keep it, or detach it while runs go on? Answered 2026-11-29: IMDSv2 required with a hop limit of 1, the endpoint on; the owner applies it before step 1's check: `aws ec2 modify-instance-metadata-options --region <Region> --instance-id <id> --http-tokens required --http-put-response-hop-limit 1 --http-endpoint enabled`. The instance profile part is still open. | 1 |
| Q10 | Results rows do not record which `eval/` code made them (no eval commit or hash): add a column before PR 8's evals, or keep `eval/` unchanged from baseline-v1's eval to PR 8's last? Answered 2026-11-30: keep the code that makes the rows (`eval/metrics.py` and the modules it imports) unchanged from baseline-v1's eval to PR 8's last; `eval/report.py` and `eval/analysis.py` only render the rows. | 11 |
| Q11 | Haiku 5.5 can refuse for safety: an HTTP 200 with `stop_reason` refusal and no tool call, which LiteLLM maps to finish reason `content_filter`. The agent loop answers it with the format-error text, and three in a row end the task `RepeatedFormatError`, which `make eval` counts as an agent outcome; nothing in `calls.jsonl` or `runs.csv` marks it. Count it as the agent's outcome, or rerun it? Answered 2026-11-30: it counts as the agent's outcome, and the LOG line of a run's eval names any refused task; baseline-v1, tfidf-v1 and embeddings-v1 had none. | 11 |
| Q12 | E03 asks for fewer near-duplicates than the baseline, which cannot happen when the baseline writes none. Answered 2026-11-30: a tie at 0 is reported as not testable, neither pass nor fail (`eval/analysis.py`). | 11 |

## 1. Setup, the harness rows and the gold check

Variables on the Mac:

```sh
REPO=<the Mac checkout that has run/baseline checked out>   # git -C "$REPO" branch --show-current prints run/baseline
S=<a scratch folder on the Mac>
HOST=<ssh alias of the x86_64 host>                # owner (Q5)
IID=<its EC2 instance id>
REGION=<the project's selected Region>             # AWS Settings > View all projects > Overview > Additional Info > Region; else ~/.aws/config
HEAD=$(git -C "$REPO" rev-parse run/baseline)      # PR 7's commits, pushed, the PR open
```

1. **Start the instance** (owner, Mac), then look at the host:
   ```sh
   aws ec2 start-instances --region "$REGION" --instance-ids "$IID"
   aws ec2 wait instance-running --region "$REGION" --instance-ids "$IID"
   ssh "$HOST" 'uname -sm; nproc; free -g; docker version --format "{{.Server.Version}}"'   # Linux x86_64, 4, about 15 GiB
   aws ec2 describe-instances --region "$REGION" --instance-ids "$IID" \
     --query 'Reservations[0].Instances[0].[IamInstanceProfile.Arn,MetadataOptions]'      # read-only
   ```
   Go on only when `MetadataOptions` shows `HttpEndpoint` `disabled`, or `HttpTokens` `required` with `HttpPutResponseHopLimit` 1, whatever the instance profile; otherwise stop and ask the owner (Q9). Then list the DOCKER-USER rules of step 1a (`sudo iptables -S DOCKER-USER` on the host): a restart or reboot drops them. Also run `sudo iptables -S FORWARD` and check that `-j DOCKER-USER` is listed above `-j ts-forward`: tailscaled inserts its jump at position 1, so a tailscaled that starts after dockerd puts it first and tailnet traffic is accepted before DOCKER-USER runs; if so, `sudo iptables -I FORWARD 1 -j DOCKER-USER` (or restart dockerd). The agent's containers run on Docker's default bridge network and the grading containers with `CAP_SYS_ADMIN`, so commands the model writes, or a patch under test, could read an instance profile's credentials from the metadata service and write them into a committed `preds.json`. T26 checks from a task container that no credentials come back. The same bridge also reaches whatever else the host routes to (see "Container network" below).

   **1a. Container network** (owner, host, as root; before step 7). Containers on Docker's default bridge can open connections to anything the host routes to: with Tailscale on the host, every tailnet peer the ACL allows (the owner's Mac) and the VPC. Docker's firewall page says to put your own filtering of forwarded container traffic in the `DOCKER-USER` chain, which is processed before Docker's own rules (https://docs.docker.com/engine/network/firewall-iptables/). `iptables -I <chain> <n>` inserts at position n (iptables man page), so these five go in at positions 1 to 5, in this order:
   ```sh
   VPC_CIDR=<the instance's VPC CIDR>; DNS=<the resolver containers get: /run/systemd/resolve/resolv.conf when /etc/resolv.conf names only 127.0.0.53 (systemd-resolved), else /etc/resolv.conf>   # owner: read both from the host and the AWS console
   sudo iptables -I DOCKER-USER 1 -p udp -d "$DNS" --dport 53 -j ACCEPT   # DNS keeps working: the default bridge copies the host's resolver, which sits inside the VPC
   sudo iptables -I DOCKER-USER 2 -p tcp -d "$DNS" --dport 53 -j ACCEPT
   sudo iptables -I DOCKER-USER 3 -d 100.64.0.0/10 -j DROP                # Tailscale's address range (tailscale ip -4 prints a host's address in it)
   sudo iptables -I DOCKER-USER 4 -d "$VPC_CIDR" -j DROP
   sudo iptables -I DOCKER-USER 5 -o tailscale0 -j DROP                   # whatever else the tailnet routes (subnet routes)
   sudo iptables -S DOCKER-USER                                           # lists them; the five stand above Docker's own RETURN
   ```
   Other private ranges the host routes to (RFC 1918 peers over a VPN, say) get the same `-d <CIDR> -j DROP`. The rules are not saved: iptables rules set this way do not survive a reboot, so step 1 re-runs `sudo iptables -S DOCKER-USER` at each start and the owner re-adds any that are missing before step 7 (and before step 8, 10 and PR 8's runs). A published container port would have its replies to a VPC address dropped; the runs publish none. If the host's Docker has IPv6 on (`docker network inspect bridge -f '{{.EnableIPv6}}'` prints `true`), the same drops are needed with `ip6tables` for the tailnet's and the VPC's IPv6 ranges. T26 and the check below test IPv4 only.

   Check, once step 7 has pulled the task images and before step 8 (the smoke run):
   ```sh
   IMG=$(uv run python -c 'import json; print(next(iter(json.load(open("data/images.json"))["images"].values()))["image"])')
   PEER=<a tailnet peer's address: tailscale ip -4 on that peer>; PORT=<a port it listens on, 22 for ssh>
   python3 -c 'import socket,sys; socket.create_connection((sys.argv[1], int(sys.argv[2])), 5)' "$PEER" "$PORT" && echo host-reaches-peer
   docker run --rm --pull=never "$IMG" python -c 'import socket,sys; socket.create_connection((sys.argv[1], int(sys.argv[2])), 5)' "$PEER" "$PORT"   # must fail (timeout)
   docker run --rm --pull=never "$IMG" python -m pip download --no-deps -d /tmp six                                # must work
   ```
   Go on only when the host prints `host-reaches-peer` (else the failure proves nothing), the first container command fails and the second downloads. Anything else: stop and ask the owner.

2. **Disk** (host): Docker's root on EBS with at least 120 GB free; otherwise stop and tell the owner.
   ```sh
   R=$(docker info -f '{{.DockerRootDir}}'); D=$(findmnt -no SOURCE -T "$R"); echo "$R $D"
   df -BG --output=avail "$R" | tail -1              # at least 120G
   lsblk -s -no NAME,MODEL "$D"                      # its disk: "Amazon Elastic Block Store", not "... Instance Storage"
   docker info -f '{{.Driver}} {{.DriverStatus}}'    # the storage driver, for the LOG line of step 7
   docker context show                               # default: the harness (docker-py) reads only DOCKER_HOST, the runner's docker CLI the context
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

5. **`.env`** (owner, by hand, on the host only): `(umask 077; ${EDITOR:-vi} .env)` with `ANTHROPIC_API_KEY=` and `SPEND_CAP_USD=` (Q4) and nothing else: the runner refuses a `.env` with any other key (it names the keys, never a value), and `ANTHROPIC_API_BASE` or `ANTHROPIC_BASE_URL` in the shell, which LiteLLM reads to send the calls elsewhere. `require_env` refuses a `.env` that sets `LITELLM_MODE` or `LITELLM_OFFLINE_MODE`. The runner refuses any `MSWEA_*` setting but the two it sets itself, and a set `LLM_CACHE_DIR`, from the shell (a `.env` with any key but the key and the cap is refused already). Neither the key nor the cap is exported in the host shell or a profile: the runner refuses to start when one is ("set before the repo .env was read"). The host shell exports no `HTTP_PROXY`, `HTTPS_PROXY` or `ALL_PROXY` (or their lower-case forms): LiteLLM's HTTP clients honour them, and the runner does not check them. The runner reads `.env` once, at start: an edit during a run changes nothing until the next run (the model calls read the process's environment). Check: `git check-ignore -q .env && echo ignored`.

6. **Datasets and harness rows** (host; Hugging Face):
   ```sh
   make datasets                                     # data/datasets/{baseline,tfidf,embeddings,harness}/test.parquet
   test -z "$(git status --porcelain)" && echo clean
   ```

7. **Gold check** (host; no API cost).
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
   Then run step 1a's container check: the task images are local now, and step 8 starts the first agent container.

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

   **From Gate A until PR 8's last variant is evaluated, keep the host's Python (its patch version included), `uv.lock`, `config/mini.yaml`, `data/tasks.json`, `integrations/llm.py`, `integrations/agent_model.py` and the agent limits unchanged.** `make run` refuses to start, and `make eval` to append, a variant whose settings differ from those of a run already in `results/`, read from the manifests: its config's sha256, the sha256 of `integrations/llm.py` and `integrations/agent_model.py`, its limits but the spend cap, the versions of Python, mini-swe-agent and LiteLLM and the sha256 of `uv.lock`, the workers and the model; for each task both list, its image and its `data/tasks.json` entry. For the grade, `make run` compares the one the run will get (`uv.lock`'s swebench version, the harness revision, the rows sha256 of `data/images.json`) with each listed run's, and `make eval` compares the two grade records' swebench version, harness revision and rows sha256. `make eval` also refuses a run whose `data/tasks.json` entries changed after it ran.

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
    A provider outage stops the batch: a rate limit, an overload or a server error (waits of 30 s and 90 s, or the provider's longer Retry-After), or a timeout, a dropped connection, a lost answer (the connection read or the protocol failed after the request went out; LiteLLM reports it as a server error, the adapter reads its cause) or a Cloudflare 520, 522 or 524 (`APIError`; waits of 2 s and 4 s), that outlasts the adapter's 3 attempts ends its task with that error, the queued tasks never start, and the run ends `stopped` with `stopped_reason` `provider`. A host file error (an unreadable folder under `runs/`, a failed append to `calls.jsonl`) stops the batch too, with `stopped_reason` `error`. A key, account or model the provider refuses stops the batch the same way at the first attempt, with no retry (a `PaymentRequiredError` can come mid-run): the task's exit status names the class (`AuthenticationError` or `PermissionDeniedError`: fix the key; `PaymentRequiredError`: the account's credits; `NotFoundError`: the model name). Retry waits (2 s and 4 s after a timeout, a dropped or lost connection or an `APIError`, each maybe billed and booked in `unpriced.jsonl` before the retry; 30 s and 90 s, or the provider's Retry-After up to 300 s, after a rejected request) count against the task's 1800 s wall time. They fall inside `resolve_time_s` only after the task's first answer (a `calls.jsonl` row's `started_at` is the start of the attempt that succeeded); `calls.jsonl` does not record them. A crash (SIGKILL, an OOM kill, a reboot) leaves up to 2 calls in flight (one per worker) booked nowhere, so a crash rerun's cap check misses them: compare the spend with the Console usage page first. An account out of credits answers with a 400 (`BadRequestError`, "credit balance is too low"), which stops nothing: every queued task then fails at its first call. Stop the run with `pkill -TERM -f 'integrations.runner run'`, fix the account, and ask the owner before a rerun (Q2). Commit the stopped run (see the rules); after the outage, rerun the tasks `make status` marks `rerun` under a new run id with `RERUN_OF=baseline-v1` (step 11).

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
    `room_usd` is `SPEND_CAP_USD` minus the spend of every folder under `runs/` (the smoke runs included) minus $3. A torn last line of a spend file, while the run appends, raises: run it again. When `projected_usd` is above `room_usd`: `pkill -TERM -f 'integrations.runner run'`, wait until `runs/baseline-v1/manifest.json` reads `stopped`, commit the folder (see the rules) and ask the owner. `hours_left` is for planning only: no finish time stops the experiment (Q6). A run that already ended `stopped` with `stopped_reason` `provider` is handled as above, not as a Gate B stop. A signal that comes after every task's last model call stops nothing: the run still ends `final`, with `stopped_reason` null.

11. **Grade, eval, report** (host; no API cost):
    ```sh
    uv run python -c 'import json; m = json.load(open("runs/baseline-v1/manifest.json")); print(m["status"], m["stopped_reason"])'   # final None
    uv run python -c 'import sys; from integrations import runner; print([i for i, t in runner.status(sys.argv[1])["tasks"].items() if t["rerun"]])' baseline-v1   # []
    time make grade RUN=baseline-v1 2>&1 | tee ~/grade-baseline-v1.out
    make eval RUN=baseline-v1                        # {"run_id": "baseline-v1", "rows_appended": 30, ...}; clones the 7 task repos into .cache/repos (GitHub)
    ```
    `make eval` holds a lock on `results/runs.csv` while it checks for rows already there and appends, so a second eval waits and then refuses rows already there. A manifest that ends `stopped`, or tasks marked `rerun`: stop before the grade and ask the owner (Q2, Q3). A rerun goes into a new folder, `make run VARIANT=baseline RUN=<new id> INSTANCES=<the marked ids> RERUN_OF=baseline-v1`, and the runner refuses one that names a task the old run's status does not mark, or one that another run folder already reruns from the same old run (rerun the newest folder instead); a rerun must also match the old run's model and workers. `make grade` holds the runner lock and has no time limit of its own; after its `grade start` line, which names the `grade_id`, it prints nothing while the harness runs: the harness's output goes to `runs/baseline-v1/raw/harness/<grade_id>.log`, the newest `.log` there. A grade whose log does not grow for an hour (`ls -l` shows the same size and time) is stopped with Ctrl-C, then its `sweb.eval` containers are handled as "Stopping a run" says. A grade that says `does not settle every task: ...; run it again` is run once more; one that says the same tasks came back for the same reasons is the owner's (Q8). Then the LOG line "- <date> · Add baseline run results: runs/baseline-v1 (30 tasks, final, graded with swebench 5.0.2 on the ADR 0003 rows) and its rows in results/; the numbers are in the README results table", and:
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
    # pull updates the branch $REPO has checked out, so it must be run/baseline, or the push sends the old one
    test "$(git -C "$REPO" branch --show-current)" = run/baseline && git -C "$REPO" pull --ff-only "$S/back.bundle" run/baseline
    cd "$REPO" && make lint && make test && make report && git status --porcelain -- README.md paper docs reports results   # prints nothing
    git push origin run/baseline                     # the PR branch, never main
    rsync -a "$HOST:reuse-aware-agent/runs/" "$REPO/runs/"   # optional: the trajectories and raw logs, which git ignores
    ```

13. **Stop the instance** (owner, Mac):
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

`make smoke` and `make run` check all of these before the run folder exists, the argument checks first; each refusal names its check. The last row is `make eval`'s, which refuses before it writes a row.

| The runner says | Then |
| --- | --- |
| `agent runs need the x86_64 Linux host` | Run it on the host. |
| `another runner or grader holds .../runs/runner.lock` | Wait for the other run, grade or gold check: one at a time per checkout. |
| `ANTHROPIC_API_KEY` or `SPEND_CAP_USD` `set before the repo .env was read` | Unset it in the shell and its profile: on the host both come from `.env` only. |
| `missing env: ...` | Owner: fill in `.env` (step 5). |
| `.../.env sets <keys> besides ANTHROPIC_API_KEY, SPEND_CAP_USD` | Owner: remove those keys from `.env` (step 5); the host's `.env` holds the key and the cap and nothing else. |
| `ANTHROPIC_API_BASE, ANTHROPIC_BASE_URL is set` (either one) | Unset it in the shell and its profile. |
| `mini-swe-agent settings [...] are set`, `MSWEA_GLOBAL_CONFIG_DIR is not ...`, `.../.cache/mswea/.env exists` | Unset the variables; owner: remove that `.env`. |
| `LLM_CACHE_DIR is set` | Unset it: experiment runs leave the response cache off. |
| `run id ... must match ...`, `runs/<id> exists` | Use a new run id: a run folder is written once. |
| `the checkout is not clean, commit first: [...]` | Commit first; only a finished run's untracked files under `runs/` may wait. |
| A key of `config/mini.yaml`: `config keys ... are refused`, `agent.step_limit must be ...` and the like | Put `config/mini.yaml` back to a version that T21 passes. |
| `<package> <version> is installed, uv.lock has <version>` | `uv sync --frozen --no-group embeddings --group harness`. |
| `no data/datasets/...`, `... does not hold the tasks of ... in order`, `... is not the pinned rows the gold check graded`, `... rows [...] are not the pinned rows with the blocks of ...` | `make datasets`. |
| `no .../data/images.json`, `...: run make check-images; every variant runs on the same images` | `make check-images` (step 7); a task without a resolved gold check is the owner's (Q1). |
| `--instances ...`, `--smoke runs the first task ...` | Name each task of `data/tasks.json` once, or give `--smoke` alone. |
| `--rerun-of ...` | A rerun names only tasks the old run's status marks `rerun` (a crashed run's: see the rules), with its variant, config, dataset, versions, code, workers, model, images and task entries; a task another run folder already reruns from the same old run is refused too (`run <id> already reruns ...: rerun <id> instead`). |
| `low disk: <n> GB free, below 15 GB` | Free space on Docker's root, containerd's or the disk of `runs/`, or tell the owner. |
| `.../calls.jsonl:<n>: cost_usd is not a finite non-negative number` | Stop and ask the owner; never edit or delete a spend file. |
| `no price for ...`, `SPEND_CAP_USD must be a positive number`, `spent $... + 2 first calls of $... would pass SPEND_CAP_USD $...` | Stop and ask the owner (Q4). |
| `<id> is not the experiment of <other id> (...), as they differ in ...` (also from `make eval`) | Stop and ask the owner: `results/` holds a run of other settings (step 9). Never edit a manifest. |
| `make eval`: `<id>: the entries of [...] in data/tasks.json are not the ones it ran with` | Stop and ask the owner: `data/tasks.json` changed after the run. Never edit a manifest. |

## 3. Round 2

Round 2 (docs/test-cases.md, "Round 2, pre-registered before any run") runs on the same host, with the rules above. Each paid step needs the owner's go-ahead in chat. Every host shell starts as above, and long commands run in tmux.

R1. **Code and install** (host). Bring the merged `main` as in step 3. Then sync with the `embeddings` group too: search-r2's `find_existing` encodes each query with CodeRankEmbed on the host (`integrations/find_existing.py`). It brings the CUDA build of torch, several GB that the CPU never uses; `uv.lock` does not change, so the versions stay v1's.
   ```sh
   uv sync --frozen --group embeddings --group harness
   make lint && make test && test -z "$(git status --porcelain)" && echo clean
   ```
R2. **Vectors** (Mac to host). The index of `find_existing` takes each function's vector from `.cache/emb`, where `make round2-blocks` left them; the host encodes queries only, and a missing vector stops the round (`index`). The host clones the task repos from GitHub into `.cache/repos` at the first index of each.
   ```sh
   rsync -a "$REPO/.cache/emb/" "$HOST:reuse-aware-agent/.cache/emb/"   # about 290 MB
   ```
R3. **Datasets** (host; Hugging Face): `make round2-datasets` writes `data/datasets/round2/{baseline-r2,embeddings-r2,examples-r2,search-r2,harness}/test.parquet` from the committed blocks.
R4. **Gold check** (host; no API cost): `make round2-gold` (default `BATCH=20`, the images on disk at a time). Each batch's missing images are pulled, its gold patches graded and its images removed, except the ones on the host before round 2, which the first gold check lists as `kept` (v1's, say) and round 2 never removes; `data/round2/images.json` keeps every batch's verdicts, so a failed run of the command goes on where it stopped. Docker Hub's anonymous pull limit can refuse a pull: the command waits 10 minutes and tries again, up to 6 hours per image (Q7; a Docker Hub login raises the limit, which is the owner's call). Its last line is `{"tasks": <n>}`: the candidates whose gold patch resolves, written to `data/round2/tasks.json` in candidate order. Then the LOG line "- <date> · Record round 2's gold check: <n> of 203 candidates resolve on the host (data/round2/tasks.json); T36 passes", and `git add data/round2/images.json data/round2/tasks.json runs/round2/hours results/LOG.md` with `make report`'s files.
R5. **Budget** (owner). `SPEND_CAP_USD` in `.env` is round 2's stop. Over what the other runs spent, it may leave round 2 at most 25 USD, and the runner refuses more. The highest value it takes:
   ```sh
   uv run python -c 'from integrations import llm; print(round(llm.spent_usd(llm.RUNS_ROOT) + 25, 4))'   # 25.8981 after v1
   ```
R6. **First task** (host; paid): `make round2-run MAX_TASKS=1`, then `make round2-status`. It runs the first task's 12 runs, grades them and removes the image. Read the twelve manifests (`runs/r2-001-*/manifest.json`) before the round.
R6b. **E19** (host; paid, after the owner's go-ahead; docs/test-cases.md, "E19"): `make round2-models MODEL=sonnet-5-5`, then `MODEL=opus-5-5`, before R7. Each runs round 2's first task once per variant with that model, into `runs/e19-<model>-001-*`, within E19's 4.50 USD. A refused start names the room it lacks, and nothing runs. Exit code 3 with `not_covered` means a run ended with no agent outcome; ask the owner, as in R7. Then `make round2-models-eval` (where the trajectories are) writes `results/round2/models.csv`. Commit with `git add runs/e19-* results/round2/models.csv results/LOG.md` and `make report`'s files, under one LOG line naming the runs. Last, the owner raises SPEND_CAP_USD by E19's spend, so round 2 keeps its 25 USD. This prints the highest value `make round2-run` takes:
   ```sh
   uv run python -c 'import math; from integrations import llm; r2 = sum(llm.spent_usd(p) for p in llm.RUNS_ROOT.glob("r2-*")); print(math.floor((llm.spent_usd(llm.RUNS_ROOT) - r2 + 25) * 1e4) / 1e4)'   # rounded down
   ```
R7. **The round** (host; paid): `make round2-run`, and `make round2-status` from another window at any time (read-only, no lock). The last line is the status JSON with `stopped_reason`; exit code 0 when no stop came, 3 when one did.
   - `spend_cap` or `ec2_hours`: the round is over (docs/test-cases.md, "Budget and stop"). Its results are partial, over the tasks it covered.
   - `not_covered`: a run ended with no agent outcome (a provider error such as `BadRequestError`, or Q3's `ContextWindowExceededError`). Ask the owner which it is. An infrastructure failure (an account out of credits, say): fix it, then `make round2-run` again, which reruns only such runs, as `<run id>-a2`. The agent's own failure (a history too long for the model, say), which a rerun would repeat: the owner adds the run id and why to `data/round2/outcomes.json` (`{"<run id>": "<why>"}`), commits it, and `make round2-run` grades the run as it is and goes on ("Tasks": an agent failure is an outcome).
   - `image`, `index`, `grade`, `error`, `environment`, `provider`, `low_disk` or a signal's name: fix the cause as for `make run` (the table below), then `make round2-run` again. An image the round could not remove (a container still using it after 2 minutes) stays: once `docker ps -a --filter ancestor=<image>` lists nothing, `docker rmi <image>`.
   - The task a stop interrupts is not covered: its runs with an agent outcome stay, and the next start runs the rest.
   - Stop the round with `pkill -TERM -f 'integrations.round2 run'`.
R8. **Commits** (host), after each command: `git add runs/r2-* runs/round2/hours results/LOG.md` with `make report`'s files, and one LOG line naming the tasks covered and the stop. **EC2 hours** count per boot of the host, from the boot to the last record of a round-2 command (`runs/round2/hours/`). Time after that is not counted, so the owner stops the instance whenever the round pauses.
R9. **Results** (no API cost). `make round2-eval` writes `results/round2/runs.csv`, one row per run of each covered task, and `results/round2/round.json`. It needs the trajectories (`runs/**/*.traj.json`, never committed) and the task clones. Run it on the host, or on the Mac after `rsync -a "$HOST:reuse-aware-agent/runs/" runs/` (on the Mac: `.cache/repos` holds the clones already), which spends no EC2 time. It keeps the rows it has, so it is cheap to run again mid-round. The rows go in the analysis, E15 to E18 (`make report`, docs/analysis.md), whose statuses settle once the round has ended. The round has ended when every task is covered, or when the last `make round2-run` stopped at `spend_cap` or `ec2_hours`, which its entry in `runs/round2/hours/` records (commit those files, R8). A run whose metrics fail (no trajectory or no grade report: copy it; a git error: run again) writes nothing; the error names each such run. Then the LOG line "- <date> · Evaluate round 2: <n> of <m> tasks covered (<ended or interim>); E15 to E18 <statuses>", `make report`, and `git add results/round2 results/LOG.md` with `make report`'s files.

| `make round2-run` says | Then |
| --- | --- |
| `SPEND_CAP_USD leaves round 2 more than 25 USD: ...` | Owner: set it in `.env` to at most the value it names (R5). |
| `round 2 differs from baseline-v1 in ...` | Stop and ask the owner: round 2 runs with v1's model, config, limits, versions and code. |
| `<run id> differs from this run in ...` | Stop and ask the owner: a run of the round had other settings, code, files or datasets. Never edit a manifest. |
| `no .../data/round2/tasks.json: run make round2-gold`, `... is not the candidates ... records as resolved ...` | `make round2-gold` (R4). |
| `no .../data/datasets/round2/...`, `... is not the file the gold check graded`, `the rows of [...] are not the pinned row with their block` | `make round2-datasets` (R3). |
| `.../outcomes.json rules [...]: a ruling names a final run of round 2 and says why` | Owner: fix the ruling (R7). |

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
| R4 round 2's gold check | about 4-6 h, more while Docker Hub limits anonymous pulls | 0 | 203 pulls and gold grades in batches of 20 |
| R6-R7 round 2 | about 25-35 h for 203 tasks | about $11; the round stops at 25 USD | v1's runs: 40 s and $0.0043 per run, 24 s per one-task grade; 12 runs, 12 grades and one pull per task, and the spend cap's re-read of `runs/` before every call (up to about 0.5 s by the round's end) |

EC2 cost is the instance hours times the instance type's on-demand rate in the project's selected Region, plus the EBS volume's GB-months while it exists. The project's spend is in AWS Settings > Billing, and its costs in the AWS Billing and Cost Management console.
