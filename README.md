# Inference optimization bench

`./bench` is a single CLI for measuring vLLM serving configurations on a
Kubernetes GPU cluster. Single runs, one-factor-at-a-time (OFAT) sweeps and
grid searches share one experiment format, one results store and one report —
they differ only in how many configs the experiment expands to.

```bash
export HF_TOKEN=hf_xxx              # first time only; creates the Secret

./bench models                      # models, workloads and experiments available
./bench run baseline --dry-run      # plan + wall-clock estimate, touches nothing
./bench run baseline                # deploy one config, benchmark it, record it
./bench report baseline             # plots for the recorded runs
```

`./bench` with no arguments lists the commands; `./bench <command> --help`
explains each one. Cluster layout, the full knob list and operational detail
live in [docs/cluster.md](docs/cluster.md); this page is the overview.

## Highlights

- **One planning path for every experiment shape.** `single`, `ofat` and
  `grid` strategies (`benchlab/spec.py`, `benchlab/plan.py`) expand to an
  ordered run list; axis values can set ConfigMap keys or append `EXTRA_ARGS`
  flags (speculative decoding, kernel/backend probes) via templates resolved
  from the model registry.
- **Config and engine facts recorded per run.** Each attempt stores the exact
  ConfigMap as applied (`runs/<tag>/config.yaml`), plus facts parsed from the
  server's own startup log — vLLM version, KV-cache size, computed max
  concurrency, graph-capture time, and the GPU/driver of the node it landed
  on (`benchlab/engine.py`, `benchlab/kube.py`). `./bench show <tag>` prints
  all of it.
- **Topology is validated before anything deploys.** The GPU request is
  derived from `TENSOR × PIPELINE × DATA` parallelism, and a config asking
  for more devices than a node has is refused at plan time instead of
  hanging as a Pending pod (`benchlab/parallelism.py`, `benchlab/plan.py`).
- **Append-only run store with resume and audit.** `runs/index.jsonl` is
  never rewritten — readers take the last entry per tag, so retries and a
  killed sweep's history stay visible. `--resume` skips recorded successes;
  `./bench doctor` flags successes whose result files are missing,
  truncated or empty. A persistent queue (`--queue`, `./bench queue`)
  serializes overlapping requests.
- **GuideLLM reporting without a composite score.** Reports draw
  overview/scaling and latency–throughput frontier plots and warn in words
  about zero-success and high-error runs; `compare` prints two-run deltas.
  There is deliberately no ranking — TTFT, tail latency and throughput are
  a tradeoff, not a single number (`benchlab/report.py`).
- **External endpoints too.** Manifests under `experiments/external/` benchmark
  an already-hosted OpenAI-compatible endpoint with the same workloads and
  store, on a separate results PVC, without deploying vLLM.

## How a run works

Per config: render and apply the `vllm-params` ConfigMap → restart the
server Deployment (strategy `Recreate`, so the old pod releases the GPU
first) and wait until Ready → smoke-test that it actually serves the model
→ run each workload as a Kubernetes Job → pull results off the PVC into
`runs/<tag>/` and append the record. `./bench render <experiment>` prints
the exact manifests a run would apply and applies nothing.

Config values resolve lowest-to-highest precedence: **model file <
experiment `params` < axis value**, with model identity
(`MODEL_NAME`/`SERVED_MODEL_NAME`) applied last so an experiment cannot
quietly serve a different checkpoint than its `model:` field names
(`benchlab/spec.py`). Reports read the run store directly (per-run
`summary.json` caches the parsed GuideLLM metrics, fingerprinted by file
size/mtime), so there is no separate aggregation step.

## Evidence in this repository

Result files are **not committed** — `runs/*` is gitignored because each
GuideLLM run produces large JSON/HTML. The one tracked exception is
`runs/index.jsonl` (8 recorded attempts). It contains configs and engine
facts, but no latency/throughput measurements, so this repo makes no
performance claims. What the index does record, for the `baseline-xs`
Laguna XS runs on 1× RTX PRO 6000 Blackwell:

| Recorded fact | Value (`runs/index.jsonl`) |
| --- | --- |
| vLLM version | 0.26.0 |
| KV cache | 3,041,757 tokens / 61.09 GiB |
| Max concurrency at 262,144-token context | 11.6× |
| CUDA graph capture | 13–14 s |
| GPU / driver | RTX PRO 6000 Blackwell Server Edition / 580.126.20 |

One recorded `baseline-h100-tp2` attempt failed at engine startup; its
record is in the index with the failure reason. Reproducing numbers
requires running the benchmarks on a cluster (below) — the workloads and
experiment configs needed to do so are in this repo.

## Repository structure

```
bench                 # entry-point shim (uv-provisioned Python 3.12)
benchlab/             # the CLI: planning, kube, runner, ingest, report
experiments/          # YAML specs: single-gpu/, multi-gpu/, external/
models/               # one YAML per model (inheritance via `extends`)
workloads/            # GuideLLM scenarios + index.yaml registry
cluster/              # cluster.yaml wiring + Deployment/Job/PVC templates
runs/index.jsonl      # append-only record of every attempt (tracked)
docs/cluster.md       # cluster ops: knobs, parallelism, workloads, setup
```

## Running the project

Prerequisites: [`uv`](https://docs.astral.sh/uv/) (the `./bench` shim
provisions Python 3.12 and pinned deps on first use; set `BENCH_PYTHON`
to bypass it) and, for anything beyond planning, a `kubectl` context
pointing at a GPU cluster matching `cluster/cluster.yaml` — namespace,
object names, `gpus_per_node: 2`, container images and PVCs are all
declared there and are site-specific. See
[docs/cluster.md](docs/cluster.md) for the full requirements list.

These commands need **no cluster access** (planning/rendering are local):

```bash
./bench models                        # list models, workloads, experiments
./bench run <experiment> --dry-run    # the plan and its wall-clock estimate
./bench render <experiment>           # the manifests a run would apply
```

On a cluster:

```bash
./bench run baseline                  # deploy + benchmark + record
./bench run ofat-scheduler --only mns # subset of a sweep (tag/axis/value)
./bench run spec-decode --resume      # continue an interrupted sweep
./bench report ofat-scheduler         # plots -> reports/<experiment>/
./bench compare <tag> <tag>           # two-run delta table
./bench show <tag>                    # one run: config, engine facts, files
./bench doctor                        # audit index vs. files on disk
```

Safe to interrupt: every attempt is recorded, so `--resume` picks up
what is left. OOM-infeasible configs are recorded as such and not retried.

## Limitations

- **Results are local by design.** Only `runs/index.jsonl` is committed;
  the GuideLLM JSON/HTML behind any report lives in the operator's
  `runs/` (gitignored) and on the results PVC. Numbers from a run cannot
  be re-derived from this repository alone.
- **`cluster/` is one site's wiring**, not a portable Helm chart: names,
  the declared 2-GPU node, rival engines and images in
  `cluster/cluster.yaml` must be adapted to your cluster. The
  `*-h100-tp2` experiments were written for a second (H100) site that
  this wiring does not describe.
- **Known issues, kept visible rather than hidden:** two experiment files
  share the `name: spec-decode` (different models/topologies — tags can
  collide) and two share `name: no-prefix-caching`; the two Laguna XS
  model files share the served name `laguna-xs-2.1` despite different
  HF repos; `workloads/coding-agent-throughput-c64.json` is unregistered
  and in a scenario format the pinned GuideLLM v0.6 loader does not
  accept; `./bench migrate` only operates on the pre-refactor layout
  (old scripts/results are not in this repo). There is no test suite;
  `--dry-run`/`render` planning checks are the available pre-flight.
- **Throughput plots use `output_tokens_per_second`**, not GuideLLM's
  `tokens_per_second`, whose mean and percentiles are not the same
  distribution (see `docs/cluster.md`).
