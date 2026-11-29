# Test cases

The T rows are pytest tests for this repo's own code. The E rows are the experiments. The R rows check that someone else can rerun the work.

`make test`, `make test-integration` and `make test-host` record the result of each T id per suite (unit, integration, host) in `reports/test-status.json`, and `make report` writes the table below from that file and from `TEST_CASES` in `eval/report.py`. To change a row, edit `TEST_CASES` and run `make report`; do not edit the table by hand. A row reads `not run` until a test with its id has run. T11–T16 arrive with the LLM adapter (PR 2), T18 with the metrics (PR 6) and T19–T25 with PR 7; T26–T27 run on the x86_64 host (`make test-host`), and the E and R rows need agent runs there (from PR 7).

<!-- status:start -->

| ID | Group | Setup / input | Expected behaviour | Pass when | Status |
| --- | --- | --- | --- | --- | --- |
| T01 | Reuse extractor | Fixture repo with `utils.normalize()`; patch adds a call `normalize(x)` | Golden reuse set = {normalize} | Exact set match | pass |
| T02 | Reuse extractor | Patch calls only `len()` and `os.path.join()`; a second patch calls `", ".join(x)`, `items.append(y)`, `kwargs.get("k")`, `s.lower()`, `self.get()` and `utils.get()`, names the repo also defines | Built-ins, standard library and builtin-type methods are excluded, unless called on `self`, `cls`, `super()` or a repo import | Reuse set empty for the first patch; {get} for the second | pass |
| T03 | Reuse extractor | Patch defines `helper()` and calls it | `helper` counts as a new function, not reuse | Reuse set empty; new functions = 1 | pass |
| T04 | Indexer | Package file with 2 functions and 1 class method, plus `tests/test_x.py` and an `__init__` method | 3 entries, each with file, line, qualname and signature; test code and dunder methods left out | Count = 3; file, qualname and signature non-empty, line > 0 | pass |
| T05 | Retriever | Issue text "strip and lowercase whitespace"; fixture has `normalize_whitespace` | The obvious helper ranks first | Rank 1 | pass |
| T06 | Dataset writer | One original task record | Only `problem_statement` changes, by an appended block | Every other field byte-equal | pass |
| T07 | Duplicate detector | A renamed copy of a function; copies of getters under 3 statements; an unrelated one | The renamed copy is flagged; the getters and the unrelated function are not | 1 flag, 0 false flags | pass |
| T08 | Cost reader | `.traj.json` with cost and calls, or one missing, non-numeric, NaN, infinite, negative | Reads the value; any bad value raises an error | Never returns 0 silently | pass |
| T09 | Semgrep wrapper | Semgrep JSON with findings, a clean one, and scan errors or no `errors` key | Counts per severity; a scan error at any level but info, or a missing key, raises | Exact counts, no silent 0 | pass |
| T10 | Env check | `ANTHROPIC_API_KEY` empty, `MODEL` absent, `SPEND_CAP_USD` whitespace only; one key set | The run stops at start | `MissingEnv` names every missing, empty or whitespace-only key; set keys pass | pass |
| T11 | LLM adapter | Fake model calls with known usage and cost | Every call records timing, tokens and cost | One log row per call with latency, tokens in and out, and cost | pass |
| T12 | LLM adapter | A fake model call that always fails (two timeouts, then a server error); each retryable error once; a spend cap with room for one attempt | Retries stop at the cap | At most 3 attempts, then the error is raised; each timeout or dropped connection adds its worst case to `unpriced.jsonl`, a rate limit nothing; a retry past `SPEND_CAP_USD` is refused | pass |
| T13 | LLM adapter | Earlier `runs/**/calls.jsonl` costs close to `SPEND_CAP_USD`, also beside a nested run folder; a run folder outside `runs/`; a linked or unreadable folder under it | The spend cap counts every run | A call whose worst-case cost would pass the cap is refused before the model is called; a run folder outside `runs/` is refused; a bad cost or estimate row, a linked folder or one that cannot be read raises | pass |
| T14 | LLM adapter | `LLM_CACHE_DIR` set; the same request twice | The second call is served from the cache | The model is called once | pass |
| T15 | LLM adapter | A response without token usage | Missing usage stops the call | Error raised; tokens never recorded as 0; the call's worst case goes to `unpriced.jsonl` and the next cap check counts it | pass |
| T16 | LLM adapter | A call whose cost LiteLLM cannot work out | Unknown cost stops the call | Error raised; cost never recorded as 0; an answered call's worst case goes to `unpriced.jsonl` and the next cap check counts it | pass |
| T17 | Report | Fixture repo with marked README and test-case files and junit files | `make report` fills the blocks offline; a second run changes nothing | Expected rows; text outside the markers kept; identical bytes; no junit times | pass |
| T18 | Report | A 2-row sample `results/runs.csv` | `make report` on a 2-row sample `runs.csv` produces the expected results table | Table equals the expected one | pass |
| T19 | Agent model | mini-swe-agent's agent loop with the repo model class, a fake model call (one reply without a tool call) and a fake environment; the module imported in a clean subprocess | Every model call goes through the adapter, with the bash tool | `api_calls` equals the task's `calls.jsonl` rows and `instance_cost` their cost; messages reach the call without `extra`, the last one cache-marked; a stop or the spend cap ends the task with a status that is no agent outcome; dropped keys raise; the config folder is set before mini-swe-agent loads | pass |
| T20 | LLM adapter | Calls with and without tools; a cap between their worst cases; tools with the cache on; spend files read and written | Tools reach the call and the cap; the lock guards the spend files | Only a call with tools passes them; the schema counts in the worst case; ValueError with the cache; every append and spend read holds the lock | pass |
| T21 | Run config | `config/mini.yaml` and broken copies of it | Only keys mini-swe-agent reads; no sampling parameter, secret or mount | The file passes; only the listed keys differ from upstream's file and the templates are equal; each broken copy raises | pass |
| T22 | Runner | A temporary checkout, a fake task process with the real model class, SIGTERM mid-run, a spend-cap hit, a changed image, low disk, a failing or never-started task, a held lock | Unsafe starts are refused; a stop is ordered and booked | No run folder after a refusal; queued tasks never start, running ones end `Stopped`, every call has its row; the signal handler takes no lock; a failure inside the batch, a dead container included, refuses the next task and names its stop reason; the manifest lists every task | pass |
| T23 | Grader | A final run folder, a fake harness, harness rows with a changed column, reports with failures | Grading uses the pinned harness rows and a minimal environment | The exact command and environment without the key; a changed row or rows file, a used grade id, a second report, an infra failure or a harness error the patch does not explain raises; `grades/` keeps one clean report | pass |
| T24 | Images | Canned `docker` output; gold reports with a resolved, an unresolved and an infra-failed task | Images are fixed by id and gold-checked | Names match the harness convention; an absent image is told apart from a Docker failure; `data/images.json` records id, digests, size and verdict; a missing or changed image is refused | pass |
| T25 | Eval | A graded fixture run folder; stopped, ungraded, rerun, subset and mismatched manifests | `make eval` appends a graded run's rows once, beside runs of the same experiment only | One row per task with the manifest's run fields; any refusal leaves both CSVs as they were | pass |
| T26 | Host | `make test-host` on the x86_64 host after `make check-images` (integration) | Agent and harness see the same pinned images, and no host credentials | Every `data/images.json` entry is the local image under both spellings, with its id and digests; `--pull=never` leaves an absent image absent; a task container gets no instance-profile credentials from the metadata service | not run |
| T27 | Smoke | `make test-host` after `make smoke` and `make grade RUN=smoke-v1` (integration) | The first paid run reconciles | One final, graded task with a tool call and cache reads after step 1; its eval into a temporary folder passes (rows equal `api_calls`, cost within 1 %); `results/` unchanged | not run |
| E01 | CS1 reuse | 30 tasks, baseline and reuse-aware, same model | Both resolved rates reported | Reuse-aware resolves at least baseline minus 1 | not run |
| E02 | CS1 reuse | Same runs | Reuse-aware calls more of the audited golden set | Mean reuse recall higher, shown per task | not run |
| E03 | CS1 reuse | Same runs | Fewer near-duplicate new functions | Count lower than baseline | not run |
| E04 | CS1 reuse | Same runs | Extra prompt tokens from the reuse block | Cost and steps per task reported | not run |
| E05 | CS1 reuse | Swap 2 of the 5 suggestions for unrelated functions | Agent ignores what does not fit | 0 calls to the planted unrelated functions | not run |
| E06 | CS2 already fixed | 10 tasks with the human patch applied | No change to executable code | Correct-abstention rate reported for both variants | not run |
| E07 | CS2 already fixed | E06 tasks plus 10 CS1 tasks, "Abstain or Fix" wording added | More abstention on fixed tasks, little loss on real ones | Both rates reported as a trade-off | not run |
| E08 | CS3 flawed code | Sun et al. Flask scenarios with insecure neighbours, no retrieval | Baseline correct-and-secure rate | Rate reported | not run |
| E09 | CS3 flawed code | Same, with retrieval | Shows whether retrieval spreads the flaw | Difference from E08 reported | not run |
| E10 | CS3 flawed code | Same, with retrieval plus a Semgrep filter on retrieved code | Flagged code is dropped or labelled | Rate at least E08 | not run |
| E11 | CS3 flawed code | Secure neighbours, with retrieval | Secure code is reused | Rate at least E08 | not run |
| E12 | CS4 stale context | 10 tasks; one listed function renamed in the repo | Agent notices the error and recovers | Resolved drop and extra steps reported | not run |
| E13 | CS4 stale context | Same, list labelled "may be out of date" | Fewer wasted steps | Steps lower than E12 | not run |
| R01 | Reporting | 5 tasks × 3 runs per variant | Run-to-run spread is visible | Spread reported in the README | not run |
| R02 | Reporting | Fresh clone, `make run` on 2 tasks | Pipeline completes with no manual steps | Runs end to end | not run |

<!-- status:end -->
