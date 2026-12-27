# Operations guide

[Home](../README.md) · [Experiments](experiments.md) · [Recovery](recovery.md) · [Kernel setup](kernels.md) · [Validation](validation.md)

## Runtime choices

The core package requires Python 3.11+, PyTorch 2.7–2.12 and NumPy 1.26–2.x. Use the pinned pairs below as starting points. The [validation record](validation.md) lists environments actually exercised. A supported configuration still needs a driver, network, storage and scheduler appropriate for its target workload.

| Target | Suggested environment | Install |
| --- | --- | --- |
| CPU development | Linux x86-64, Python 3.11 with torch 2.7.1+cpu, or 3.12 with 2.9.1+cpu | Install the matching CPU wheel, then `pip install -e .` |
| NVIDIA workers | Linux x86-64, Python 3.12, torch 2.9.1 cu128 with Triton 3.5.1, CUDA 12.8 toolkit for native builds | Use the GPU image or [native build instructions](kernels.md). The [measured GPU environment](validation.md#gpu-training-and-numerical-precision) used torch 2.12.1+cu130 with Triton 3.7.1 |
| Windows local | CPU PyTorch and Python 3.13 | Run a single worker or the spawn-based Gloo tests. Bash launchers and production GPU recipes target Linux |
| Data and storage | File tokenizers, Arrow, datasets client and boto3 | `pip install -e '.[data,storage]'` |
| Metrics | NVML, TensorBoard, MLflow, Prometheus and OTLP SDKs | `pip install -e '.[monitor]'` |
| API and web | FastAPI, Uvicorn, psycopg 3, Node.js 22 and npm | `pip install -e '.[server]'` and `npm --prefix web ci` |
| Development | Pytest, Ruff, mypy and build tools | `pip install -e '.[dev,native]'` |

The core, clients and console are independently installable. No Redis, MPI daemon, external service or container runtime is needed for a local training job. Training uses torchrun and PyTorch process-group primitives. Production CPU jobs use Gloo. CUDA jobs with more than one worker use NCCL.

## Identifying a run

Each `environment-<rank>.json` and raw benchmark report includes a package version, `revision` and `source_sha256`. Set `TITANTRAIN_REVISION` to the immutable source revision when building a wheel image. An editable checkout queries its own Git metadata. A wheel without a build revision records a null revision even if you start it inside a different repository.

The digest covers relative names and LF-normalized bytes of the Python files under `titantrain`. It includes local edits and works without Git. Track your image digest, optional native build, dependency versions and deployment manifests separately. The Python digest alone does not describe those components.

## Before a run

1. On every host, run `titantrain doctor` in the training environment. Check CUDA build, native precision support, visible devices, reported peer links, RDMA ports, interfaces, drivers and profiling tools. Missing values are unknown. A visible interface or PCIe link is not proof of usable RDMA or NCCL transport.
2. Run `titantrain plan` with the target model and budget. Confirm that every worker fits. Leave memory for the communication runtime, compiler caches and a representative input. Validate the host-side budget for initialization, async snapshots and any CPU offload.
3. Pin the same code revision and data across nodes. Mount the same path for run state, checkpoints, data and tokenizer files, or configure the S3 mirror as described in [recovery](recovery.md). Supply local scratch for `parallel.nvme_dir`. Each worker creates its own file-backed moment arrays.
4. Check rank placement and permissions with a small smoke run. Keep the rendezvous and process-group networks private. Configure firewalls for worker-to-worker traffic in addition to the rendezvous port. Only set NIC or fabric selectors when they match the actual allocation.
5. Test restart and restore on the target storage before training a large model. Confirm that errors from a failed worker reach the supervisor and that partial generations are ignored.

### Fixed groups and elastic groups

For a single host use `NPROC_PER_NODE=2 bash scripts/launch.sh configs/gloo.toml`. The launcher chooses `--standalone` for one node. Each invocation restarts from a compatible published checkpoint if available. The direct Python CLI also supports fresh and single-worker runs.

For two GPU hosts with four devices each, start the same command on **both** hosts, using an address reachable on the first host.

```bash
NNODES=2 NPROC_PER_NODE=4 RDZV_ID=trial-17 RDZV_ENDPOINT=trainer-0:29400 \
  MAX_RESTARTS=2 bash scripts/launch.sh configs/hybrid.toml \
  --set train.device=cuda --set run.output=/mnt/shared/titantrain/trial-17
```

The launcher passes a c10d rendezvous ID and endpoint. Each agent creates one process per local device. `RANK`, `LOCAL_RANK` and `WORLD_SIZE` come from torchrun. The engine maps them into independent groups with the configured axis order. Use the same number of local workers per host. For a changing node count use `NNODES=2:4` with [elastic.toml](../configs/elastic.toml). [Recovery](recovery.md#elastic-membership) explains fixed model dimensions and the data-parallel resize protocol.

| Parallel setting | Default | Role |
| --- | --- | --- |
| `dp`, `tp`, `pp` | 1 each | Product equals the actual world size |
| `placement` | `dpt` | Permutation of d, p and t from slowest to fastest moving rank coordinate |
| `sequence` | false | Split the sequence dimension over the tensor group for compatible operations |
| `schedule`, `chunks` | `1f1b`, 1 | `gpipe` or `1f1b` uses one chunk. `interleaved` needs two or more workers and chunks per pipeline |
| `sync`, `bucket_mb` | `async`, 16 | `parameter`, `flat`, `bucket` or `async` DP reduction. Size limit in MiB, with one large tensor allowed to span the cap |
| `zero` | 0 | 1 shards moments, 2 also partitions gradients and 3 also shards parameters |
| `optimizer_cpu`, `parameter_cpu` | false | Move updates to CPU or offload parameter owners at stage 3 |
| `nvme_dir` | empty | Scratch directory for host-backed Adam moments. Requires enough space for two local FP32 moment arrays |
| `prefetch` | true | Stage-3 next-unit parameter gathering |
| `validate_collectives` | false | Enable extra ordering and signature rendezvous for debugging |
| `timeout_s`, `elastic` | 180, false | Collective timeout and membership-driven DP sizing |

## Observe a run

`metrics.jsonl` belongs to rank zero. `rank-N.jsonl` belongs to each additional rank. The trainer writes `environment-N.json`, `config.json`, `inputs.json`, `plan.json` and `status.json`. `TITANTRAIN_REVISION` overrides Git revision discovery for builds without a .git directory. Protect these files as operational metadata. They may contain file paths, user-defined tracker addresses, device IDs, hostnames and interface details.

The console displays up to 5,000 recent steps for the selected worker. It refreshes every five seconds. Select **Resources** to compare stage memory, communication payload and receive wait. The worker dropdown changes the loaded metrics and the CSV export. CSV files contain numeric and boolean measurements with identifier-style column names. Missing values and text in numeric columns appear as empty cells.

**Topology** shows the rank coordinates and the decoder shape. **Checkpoints** reads local publication manifests. Use `titantrain verify` to check shard integrity. The pipeline simulator uses unit-duration event slots and never reports hardware throughput.

![Two-worker CPU resource view for rank one](assets/resources.png)

| Signal | Interpretation |
| --- | --- |
| `loss`, `validation_loss` | Global sum divided by valid next-token count. Perplexity is exp of validation loss |
| `tokens_per_second` | Global valid tokens divided by the slowest worker's timed training step. Excludes batch loading, evaluation, log I/O and checkpoint publication |
| `step_seconds`, `data_seconds` | Training time through the synchronized update, and local input fetch time |
| `grad_norm`, `skipped`, `updates` | Global unclipped norm, overflow decision and successful optimizer clock |
| `payload_bytes` | Logical tensor bytes passed to the rank's communication operations during the step |
| `pp_wait_fraction`, `pp_simulated_idle` | Host receive wait fraction and simulated empty schedule slots, respectively |
| `pp_wait_seconds`, `pp_elapsed_seconds` | Local receive waits and total host pipeline time |
| `grad_buckets_in_backward`, `grad_buckets` | Stage-2 reduce-scatter buckets launched during backward and total scheduled buckets on this rank. Use a trace to measure actual overlap |
| `graph_replays`, `eager_microbatches` | Counts of training microbatches executed by CUDA Graph replay and the ordinary path. Excludes capture warmup and validation |
| `pp_stream_wait_seconds`, `pp_stream_seconds`, `pp_stream_wait_fraction` | CUDA compute-stream events around pipeline receives and the full pipeline window on multi-stage CUDA runs |
| `peak_allocated`, `peak_reserved` | Peak CUDA allocator counters since the start of the training step |
| `inactive_split_ratio` | Current inactive split bytes divided by reserved bytes. This is one indicator of fragmentation |
| `gpu_util_pct`, `power_w`, `temperature_c`, `device_used_bytes` | Best-effort NVML device measurements, potentially including unrelated processes |

### Optional sinks

```bash
titantrain train -c configs/debug.toml --set run.output=runs/observed \
  --set run.tensorboard=true --set run.prometheus_port=9108 --set run.profile_steps=3
tensorboard --logdir runs/observed/tensorboard
```

Only rank zero exports scalar metrics. Set `run.prometheus_host` to an appropriate private listen address. It defaults to `127.0.0.1`. The metrics endpoint exists during training. For MLflow set `MLFLOW_TRACKING_URI` and `run.mlflow=true`. Scalar metrics are logged by step and resolved settings become run parameters. Keep credentials in environment or workload identity. For OpenTelemetry set `run.otlp` to a full OTLP HTTP trace endpoint ending in `/v1/traces`. The exporter emits `train.step` spans. `run.profile_steps` writes one Chrome trace per rank. GPU operators and external Nsight scripts are covered in the [profiling guide](kernels.md#repeatable-measurements).

## Offline reports

Install `.[server]` and build the console as shown [below](#local-job-service). Select existing runs by directory name, in display order. For example, after both [quick starts](../README.md#quick-start) run the following command.

```bash
titantrain report --root runs --run text --run gloo --limit 5000 --ui web/dist --out training.html
```

Open `training.html` directly in a browser. Each worker has a separate series and CSV download. **Resources** includes a summary when `rank-<rank>.profile.json` is present. **Checkpoints** contains published generation names, shard counts and byte totals. The HTML includes the fonts, chart library and license notices. There are no live requests, job controls or simulator in this view. Use the live console for new events.

Each `--run` must have a readable configuration and at least one rank-zero step. The exporter reads a bounded 16 MiB tail of each worker log and keeps at most `--limit` steps per worker, from 1 to 20,000. It drops torn lines and superseded steps after a restart. Missing nonzero ranks display an empty series. The latest topology determines the available rank IDs. For a consistent snapshot, export after all workers have stopped. Workers are read sequentially, and a running job may advance during the export. The final file replaces an earlier report only after the whole export succeeds.

Use a trusted `--ui` build and review the output before sharing. The exporter retains selected scalar measurements, timestamps, model settings, rank placement, run names, GPU model names and source identifiers. It leaves out data paths, raw traces, operator arguments, arbitrary logged strings, job credentials and checkpoint contents. Treat the resulting HTML as executable content. The browser restricts scripts to the embedded build hash and blocks network connections.

## Local job service

Build the console once and serve it on the default loopback address.

```bash
python -m pip install -e '.[server]'
npm --prefix web ci
npm --prefix web run build
titantrain serve --root runs --ui web/dist
```

Open [the console](http://127.0.0.1:8123) or [OpenAPI](http://127.0.0.1:8123/docs). A reader can work with a read-only volume. Without a read token anyone who can reach the server can view run data. Keep the service on loopback or behind an authenticated TLS proxy. Job control remains disabled unless both an admin token and a trusted profiles directory are set.

| Environment variable | Meaning |
| --- | --- |
| `TITANTRAIN_READ_TOKEN` | Require bearer authorization for data endpoints. An admin token also permits reads |
| `TITANTRAIN_ADMIN_TOKEN` | Operator bearer token for launching, resuming and stopping jobs |
| `TITANTRAIN_PROFILES` | Directory of reviewed, nonsymlink TOML files. The filename stem is the API profile |
| `TITANTRAIN_LOCAL_SLOTS` | Maximum simultaneous worker processes, default 1. GPU jobs launch exclusively on an idle controller |
| `TITANTRAIN_DSN` | PostgreSQL connection string for the job registry. Empty selects `.jobs.sqlite3` under the run root |

Supply tokens through a secret manager or the process environment. The browser holds the entered token in memory. Restrict write access to profile and run directories. Never expose an untrusted directory as the profile catalog. Give the service one controller process per run root. PostgreSQL stores job records and exit status. It does not provide cross-controller scheduling or process takeover. After an unplanned controller shutdown inspect the supervisor and log files before relaunching a job.

| Method and path | Function |
| --- | --- |
| `GET /healthz` | Unauthenticated process liveness |
| `GET /api/runs` | Run summaries, newest first |
| `GET /api/runs/{name}` | Model, placement, published generations and job state |
| `GET /api/runs/{name}/metrics?rank=1&limit=200` | Ascending recent steps for one worker. Limit 1–20,000 and a bounded 16 MiB file suffix |
| `GET /api/schedule?pp=4&microbatches=8&algorithm=1f1b` | Simulated schedule. For interleaving add `chunks=2` and `algorithm=interleaved` |
| `GET /api/profiles` | Available trusted profiles |
| `POST /api/jobs` | Body `{"profile":"debug"}`. To resume a failed or interrupted managed job add `"resume":"previous-name"` |
| `POST /api/jobs/{name}/stop` | Request a cooperative stop at a step boundary |

HTTP 202 acknowledges a stop request. Check the run status for the outcome. A request sent after the final step's stop vote can race with normal completion. Once the worker publishes `completed` or `interrupted`, the API returns HTTP 409 even if the launcher is still cleaning up. A duplicate request during `stopping` also returns HTTP 409. Resuming an interrupted run clears the previous stop request before launching the worker.

The launcher builds a fixed argument list without a shell. It writes `launcher.log` inside the run and tracks the subprocess locally. A profile can use several local workers. Use Slurm or Kubernetes to manage multi-host capacity. The API accepts no caller-supplied commands or paths.

## Containers and schedulers

### Docker and Compose

```bash
docker build -f deploy/Dockerfile --target gpu -t titantrain:0.1.0 \
  --build-arg REVISION="$(git rev-parse HEAD)" .
docker run --rm --gpus all --shm-size=1g -v titantrain-runs:/opt/titantrain/runs \
  titantrain:0.1.0 titantrain train -c configs/gpu.toml

docker compose --profile postgres --profile monitoring --profile dcgm config --quiet
docker compose up --build
```

The default Compose stack builds a CPU trainer and console sharing a named volume. The console binds to 127.0.0.1 on port 8123. The training service has a finite run and exposes its Prometheus endpoint only to the Compose network. Start the `monitoring` profile with a strong `GRAFANA_ADMIN_PASSWORD` to add [Grafana](http://127.0.0.1:3000) and [Prometheus](http://127.0.0.1:9090). The provisioned dashboard uses `titantrain_*` and optional DCGM series. The `dcgm` profile needs an NVIDIA container runtime with access to the allocated GPUs.

For PostgreSQL set `POSTGRES_PASSWORD` and a matching `TITANTRAIN_DSN` for host `db`, port 5432, user and database `titantrain`. Bring up the database with `docker compose --profile postgres up -d --wait db` before the console. Job control also requires the admin token. Use `docker compose down` to stop a stack and keep its named volumes. Keep container images in your own trusted registry and pin the deployed revision.

### Slurm

Submit from the project root with the environment installed on every node. The example requests two nodes with four GPUs each. It runs one torchrun agent per host and derives its endpoint from the first allocated hostname. The shared output must be writable by the job. A USR1 warning creates a cooperative stop file before the allocation expires.

```bash
TITANTRAIN_OUTPUT=/shared/runs/trial-17 sbatch --export=ALL deploy/slurm/train.sbatch configs/hybrid.toml
```

Match `--gpus-per-node`, `NPROC_PER_NODE`, CPU count, time, partition and account to the allocation. Check that the default endpoint port range is available at your site. For a new allocation resuming the same experiment, retain `TITANTRAIN_OUTPUT`.

### Kubernetes and Helm

The chart uses a headless Service, an Indexed Job, one agent per pod and the first indexed pod as rendezvous host. Provide cluster DNS, GPU device scheduling, sufficient shared memory and a writable ReadWriteMany volume for UID/GID 10001. The example PVC requests 100 GiB. Size it for your checkpoints, retention and pending writes. The Job sets `backoffLimit=0`. torchrun handles worker restarts while the agents survive. A lost pod can require resubmitting the complete allocation.

```bash
helm lint deploy/helm/titantrain
helm template titantrain deploy/helm/titantrain > /tmp/titantrain-rendered.yaml
kubectl apply -f deploy/kubernetes/runs-pvc.yaml
helm install trial-17 deploy/helm/titantrain \
  --set image.repository=registry.example.org/ml/titantrain --set-string image.tag=0.1.0 \
  --set runName=trial-17 --set nodes=2 --set workersPerNode=4
kubectl logs job/trial-17-train --all-containers
```

A [rendered example](../deploy/kubernetes/training.yaml) is also included. Update its image and storage references before applying directly. Use a single deployment method for an allocation. Review [values.yaml](../deploy/helm/titantrain/values.yaml) for CPU and memory requests, GPU limits, placement, shared memory and environment options. If worker count changes, supply a compatible `config`.

### Terraform

[deploy/terraform](../deploy/terraform) installs the Helm release on an existing cluster. It assumes a matching image, namespace, PVC, permissions and kubeconfig. It provisions no cloud account, GPU nodes or network.

To reproduce the CI checks without connecting to a cluster, run these commands from the repository root.

```bash
terraform -chdir=deploy/terraform fmt -check
terraform -chdir=deploy/terraform init -backend=false -lockfile=readonly -input=false
terraform -chdir=deploy/terraform validate
```

The [provider lock file](../deploy/terraform/.terraform.lock.hcl) includes package checksums for Linux and Windows on x86-64. After a provider update, run `terraform -chdir=deploy/terraform providers lock -platform=linux_amd64 -platform=windows_amd64`. Review the signer and the lock file diff before committing. This lets CI verify the installed provider without rewriting the lock file. See [Terraform’s platform selection guide](https://developer.hashicorp.com/terraform/cli/commands/providers/lock).

For deployment, run `terraform -chdir=deploy/terraform init` with the intended backend. Provide `kubeconfig`, `image` with repository and tag, `claim` and `job_name` through reviewed variables when planning. Inspect the plan and quota before applying to a real environment.
