# Cluster operations

Operational detail for running `./bench`: the Kubernetes layout, the vLLM
knobs, parallelism, workloads and requirements. For the system overview
see the [README](../README.md).

## Layout

Everything runs in one namespace (`vllm-inf` in `cluster/cluster.yaml`).
You never talk to a machine directly; you declare objects and Kubernetes
makes reality match them.

| Object | What it is | Ours |
| --- | --- | --- |
| ConfigMap | key/value settings injected as env vars | `vllm-params` (the knobs, rendered per run), `bench-workloads` (scenarios) |
| Secret | a ConfigMap for sensitive values | `hf-token-secret` (from `$HF_TOKEN` on first run) |
| PVC | a disk that outlives pods | model-cache PVC per model (weights), `vllm-sweep-results-pvc` (results) |
| Deployment | keeps N copies of a pod running | `vllm-server` (strategy `Recreate`) |
| Service | a stable DNS name in front of pods | `vllm-svc` |
| Job | a pod that runs once to completion | each benchmark, each weight pre-seed |

`cluster/cluster.yaml` holds every Kubernetes name, image and timeout the
tool uses, in one file, so no name is buried in Python. The manifests
under `cluster/` use `__PLACEHOLDER__` fields that `benchlab/render.py`
substitutions fill in per run; `./bench render <experiment>` shows the
result without applying it.

**One engine at a time.** `Recreate` means the outgoing pod releases its
GPUs before the replacement starts — a rolling update would deadlock.
The Deployment's resource requests also constrain scheduling to a single
engine pod on the node, which is deliberate: two engines sharing PCIe,
host memory bandwidth and the weights volume would make either one's
latency numbers incomparable with the rest of the store. `bench run`
computes how many GPUs a config needs and only scales down the rival
engines named in `cluster.yaml` when it is actually short (a colleague's
single-GPU job can coexist with a single-GPU run); otherwise it waits up
to `--gpu-wait-timeout` (default 180s) for devices to free up.

**Results PVC is separate on purpose.** `vllm-sweep-results-pvc` belongs
to this repo, so it cannot fill up from — or be cleared alongside —
other benchmarking work on a shared cluster. Benchmark Jobs write there;
`bench pull` copies files off it. External-endpoint runs use a second
PVC (`external_results_pvc`) so they do not contend with in-cluster
sweeps on ReadWriteOnce storage.

## The knobs

The Deployment turns ConfigMap keys into vLLM flags
(`cluster/deployments/vllm.yaml`), so re-tuning never means editing the
Deployment:

| Key | Flag |
| --- | --- |
| `MAX_MODEL_LEN` | `--max-model-len` (context window) |
| `MAX_NUM_SEQS` | `--max-num-seqs` (max concurrent running requests) |
| `MAX_NUM_BATCHED_TOKENS` | `--max-num-batched-tokens` (prefill chunk size) |
| `KV_CACHE_DTYPE` | `--kv-cache-dtype` (`fp8` roughly halves KV-cache size) |
| `GPU_MEMORY_UTILIZATION` | `--gpu-memory-utilization` |
| `TENSOR_PARALLEL_SIZE` / `PIPELINE_PARALLEL_SIZE` / `DATA_PARALLEL_SIZE` | the corresponding `--*-parallel-size` flags |
| `EXTRA_ARGS` | appended verbatim — the escape hatch for everything else |

`EXTRA_ARGS` is composed from the model, experiment and axis
`extra_args` lists and is never set directly under `params` (enforced in
`benchlab/spec.py`). The container entrypoint splits it with
`eval set --`, so a flag whose value contains spaces or JSON (e.g.
`--speculative-config`) survives intact. Any other key in the ConfigMap
is simply present as an environment variable for vLLM/container use
(e.g. `HF_HOME`, `VLLM_ATTENTION_BACKEND`, `BLOCK_SIZE`) — setting one
never requires an entrypoint edit, but only the keys above are wired to
explicit flags.

Model files own everything model-specific — HF repo, cache PVC, image,
chat-template/parser flags, and defaults for model-dependent ceilings
(`models/*.yaml`). Switching an experiment's model is one line; if the
weights are not on the cache volume yet, `bench run` pre-seeds the
download first (a Job pinned to the GPU node, since the PVC is
ReadWriteOnce — no hostname is hardcoded), and creates the cache PVC if
missing.

### Spreading one engine over both GPUs

`TENSOR × PIPELINE × DATA` is the number of GPUs the pod requests;
`benchlab/parallelism.py` owns that arithmetic so the Deployment's GPU
request cannot disagree with the flags. Expert parallelism
(`EXPERT_PARALLEL=1`) appends `--enable-expert-parallel` and requires
more than one rank. A config asking for more devices than
`gpus_per_node` declares is refused when the plan is built, because the
alternative failure — a pod stuck Pending or an engine hanging on a rank
that cannot start, recorded as a failure of whatever knob was being
swept — is slow and misleading.

The four knobs are not interchangeable:

| Knob | What it does | Costs |
| --- | --- | --- |
| tensor | shards every layer across ranks | an all-reduce per forward pass |
| pipeline | gives each rank a slice of the layers | one handoff per stage, and bubbles |
| data | whole replicas behind one endpoint | no comms, but no extra KV per replica either |
| expert | spreads an MoE's experts across the ranks | needs more than one rank |

On the RTX node this was developed on (2× RTX PRO 6000 Blackwell, PCIe,
no NVLink), tensor-parallel all-reduce crosses PCIe Gen5, while tensor
parallelism is also what buys KV cache at large context lengths — which
side of that trade wins is what the `multi-gpu/` experiments measure.
Reports label each series with its model and GPU topology whenever more
than one is in view, and `compare` warns explicitly when two runs used
different topologies, so a topology difference never reads as a
tuning result.

## The workloads

All workloads hit `/v1/chat/completions` with synthetic coding-agent
traffic: large shared prefixes, bursty prompt/output sizes,
tool-heavy multi-turn conversations (`workloads/*.json`). They differ
in how load is applied; a workload's shape is derived from its
scenario's `profile` (`benchlab/workload_registry.py`), so adding one
is a `workloads/index.yaml` entry. Current registry:

| Name | Load profile in the scenario file |
| --- | --- |
| `rate` | constant offered rates 10/20/30 req/s, `max_concurrent 64` |
| `concurrent` | busy-user streams at 4 and 16 concurrent users |
| `decode-heavy` | short prompts, long generations (Poisson 20 req/s) — isolates decode from prefill |
| `sync` | synchronous, one request at a time — stable latency baseline |
| `sweep` | GuideLLM `sweep` profile (`sweep_size 4`) — capacity probe |

Wall-clock estimates are computed from each scenario's own constraints
and printed by `./bench models` and every `--dry-run` plan.

## External endpoints

When the model is served outside this cluster, define a manifest under
`experiments/external/` — anything there runs in external mode
automatically (no `--external` flag needed), against a dedicated Job
template (`cluster/jobs/benchmark-external.yaml`) and the external
results PVC. The manifest's endpoint and `request_model` (when the
gateway exposes a different model ID) are injected into the benchmark
at runtime:

```yaml
name: external
model: nemotron-3-super-120b
request_model: <gateway model id>
endpoint: https://host/v1/chat/completions
apikey: ""
workloads: [rate, concurrent]
runs:
  - mns-64-mnbt-1024
```

Never commit a real API key: leave `apikey` empty and pass
`--external-api-key "$OPENAI_API_KEY"` at run time. By convention,
external run names are `param-val-param-val`, and reports parse those
tags into per-axis views automatically (`./bench report external`).
Local and external runs can proceed in parallel from separate
terminals; external Jobs take model identity from the run record, not
the shared params ConfigMap. Manually reconfigure the external server
between manifests — one manifest per config.

## Reading results

```bash
./bench runs                                   # recorded runs and tags
./bench show <tag>                             # one run in full
./bench report <experiment>                    # overview/frontier/per-axis PNGs
./bench report <experiment> --param <axis>     # one axis only
./bench report --all                           # everything recorded
./bench compare <tag-a> <tag-b>                # delta table for two runs
./bench report --json <benchmarks.json>        # plot a raw GuideLLM file directly
```

Reports write PNGs to `reports/<experiment>/` (plus a sweep CSV where
applicable) and read the run store directly; parsed metrics are cached
per run, so re-reporting a finished sweep does not re-parse gigabytes
of GuideLLM JSON. Suffixed re-runs (`--suffix`) are excluded from the
default view and selected with `--suffix`/`--all-suffixes`.

### About throughput

Plots pair p50 with p99 TTFT, inter-token latency and **output**
throughput. Throughput here is GuideLLM's `output_tokens_per_second`,
not `tokens_per_second`: the latter reports a whole-run aggregate as
its mean but windowed samples as its percentiles, so its p50/p99 do not
describe one distribution. Output throughput excludes prompt tokens —
on coding-agent traffic with large shared prefixes, total token rate
is far higher than the output rate. GuideLLM's own HTML report is
pulled alongside the JSON into `runs/<tag>/` for per-request detail.

## Store hygiene

```bash
./bench doctor            # index vs. what's actually on disk
./bench doctor --fix      # mark unusable successes failed (then --resume)
./bench status            # server, GPUs, benchmark jobs, recent runs
./bench pull [tag]        # raw files off the results PVC
./bench clean jobs        # delete finished benchmark Jobs
./bench clean results     # wipe the results PVC (asks first)
```

## Requirements

Client side: `uv` (the `./bench` shim provisions Python 3.12 and the
pinned dependencies from `pyproject.toml`/`uv.lock`; `BENCH_PYTHON`
bypasses uv) and a working `kubectl` context. No virtualenv to activate.

Cluster side (declared in `cluster/cluster.yaml`, adapt as needed):
one GPU node with `gpus_per_node` GPUs (2 as shipped; declared rather
than discovered so `--dry-run`/`render` need no cluster access — update
it if the node changes), a StorageClass able to provision the model
cache and results PVCs (created automatically in preflight), and
`HF_TOKEN` in the environment on first run to create the HF Secret.
Default images are pinned in `cluster.yaml` (vLLM, GuideLLM, busybox
utility). Model weights are pulled from Hugging Face into the cache
PVC on first use (`./bench models --preseed <model>` forces it).

## Legacy layout

Before this tool, hand-edited ConfigMaps, `run.sh` and separate
sweep/grid Python drivers each kept their own plan and results format.
They were folded into `./bench` (one experiment schema, one index);
the old scripts and outputs are **not** in this repo anymore.
`./bench migrate` is the one-off importer for that old layout and only
makes sense where those files still exist. The mapping:

| Then | Now |
| --- | --- |
| edit `config/vllm-params.yaml`, `./run.sh all both` | `./bench run <experiment>` |
| sweep driver `SWEEP` list | `experiments/*.yaml` (`ofat` axes) |
| grid JSON + grid driver | `strategy.kind: grid` |
| one-off custom ConfigMaps | one `ofat` axis of presets (`feature-probes`) |
| split OFAT/grid manifests | `runs/index.jsonl` |
| plotting scripts + CSVs | `./bench report` |
| results checker `--fix` | `./bench doctor --fix` |
