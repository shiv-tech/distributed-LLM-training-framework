# Checkpoints, failure recovery and elastic workers

[Home](../README.md) · [Architecture](architecture.md) · [Experiments](experiments.md) · [Deployment](operations.md)

## Save, inspect and resume

Give the job its own output directory and, for object storage, its own prefix. All participants in a job must use the same checkpoint policy and access the same committed generations. Keep a separate copy of your resolved configuration and tokenizer.

At launch, rank zero takes a nonblocking advisory lock on `.titantrain.lock` for the life of the training job. The file may remain after exit. Its presence alone does not indicate an active job. A fresh launch refuses existing run metadata, metrics or published generations. Use `--resume` for recovery or choose a new output directory. The lock requires filesystem support and protects jobs sharing that directory. It cannot coordinate different local directories that target one S3 prefix.

```bash
titantrain train -c configs/debug.toml --set train.device=cpu --set train.steps=4 \
  --set run.output=runs/recovery --set run.checkpoint_every=2
titantrain verify runs/recovery/checkpoints --all
titantrain train -c configs/debug.toml --set train.device=cpu --set train.steps=6 \
  --set run.output=runs/recovery --set run.checkpoint_every=2 --resume
titantrain export runs/recovery/checkpoints runs/recovery/weights.pt
```

`train.steps` is the total number of attempted training steps. Increasing it changes the remaining decay horizon. To replay the original experiment after interruption, keep the original horizon and other training settings. `--resume` or `run.resume=true` starts at the latest compatible committed generation. With no committed generations, it starts from initialization. If generations exist but none are readable and compatible on all ranks, the process raises `CheckpointError`. A data or model identity mismatch also stops the run.

`verify` checks the latest published generation by default. `--all` checks every retained manifest and reports the newest valid tag among them. An empty set or any invalid selected generation yields exit code 1. The check reads JSON and hashes the encoded shards without loading a model. It detects corrupted bytes and missing files. It cannot authenticate who created an artifact or certify the model's semantics. Only load weights and checkpoints from trusted sources.

### Compare distributed training with a reference

The [checkpoint comparison](../src/titantrain/parity.py) takes a trusted dense, single-worker, stage-0 checkpoint directory and a candidate directory. It loads the latest published generation from each and verifies each shard's checksum. An invalid newest generation fails the comparison. It never falls back to an older one. Both runs must have the same model, training inputs, effective batch, training horizon, scheduler, scaler and progress counters. The candidate can use a different device, microbatch, parallel layout and kernel backend. Use zero dropout for deterministic layout comparisons.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
titantrain train -c configs/hybrid-cpu.toml --set parallel.dp=1 --set parallel.tp=1 \
  --set parallel.pp=1 --set parallel.sequence=false --set parallel.zero=0 \
  --set run.output=runs/reference-cpu
torchrun --standalone --nproc-per-node=8 --module titantrain train -c configs/hybrid-cpu.toml
titantrain compare runs/reference-cpu/checkpoints runs/hybrid-cpu/checkpoints \
  --atol 0.00002 --rtol 0.0002 --out runs/parity.json
```

The checker builds the expected decoder layout on the meta device and slices the dense reference independently for each physical rank. It compares every saved FP32 weight and optimizer moment, including both pipeline endpoints of a tied table. Tensor and element counts include replicas and any saved padding. The report lists maximum absolute error, root mean square error, the worst tensor and the number of values outside `atol + rtol × abs(reference)`. Exit status 0 means a match, 1 means numerical differences outside tolerance and 2 means the snapshots cannot be compared. A numerical mismatch still produces a report.

This diagnostic requires CPU memory for the dense snapshot, one candidate shard and temporary slices. It supports full-model training and local or shared checkpoint directories. LoRA and QLoRA have separate adapter and merge tests. Input identity checks inherit the [dataset fingerprint policy](experiments.md). They do not establish that an unpinned external stream returned identical samples. The check covers the selected update, without testing future convergence or validating the RNG stream after a layout change.

### Settings

| Key | Default | Effect |
| --- | --- | --- |
| `run.output` | `runs/debug` | Parent for metrics, diagnostics and the `checkpoints` subtree |
| `run.checkpoint_every` | 0 | Positive interval writes periodically and on the final step or early stop. An orderly interruption requests a snapshot even at interval zero |
| `run.asynchronous` | true | Copy a stable CPU snapshot first. Serialize, flush, checksum and upload on a background thread |
| `run.keep` | 3 | Number of retained published generations. Values below one are rejected |
| `run.s3` | empty | Optional dedicated `s3://bucket/prefix`. Remote manifests become authoritative |
| `run.oom_backoff` | false | Write and consume smaller microbatch hints across torchrun attempts |
| `parallel.elastic` | false | Derive DP from the current world, subject to TP and PP divisibility |
| `parallel.timeout_s` | 180 | Process-group timeout and supervised bootstrap deadline in seconds. Set above the longest expected group construction, checkpoint or collective delay |

Under multi-process torchrun, [the bootstrap watchdog](../src/titantrain/parallel/watchdog.py) bounds TitanTrain-owned process group initialization, including subgroup creation and channel setup. If a native call stalls past the deadline, it writes a traceback to standard error and exits the worker. The supervisor can then replace the group within its restart budget. The timer is canceled when initialization returns or raises. It uses Python's process-wide traceback timer. Set `TITANTRAIN_BOOTSTRAP_WATCHDOG=0` if your host application manages that timer. It is inactive for standalone single-worker runs and externally initialized groups. Subsequent training collectives use the backend timeout.

## Publication protocol

[Checkpoints](../src/titantrain/checkpoint.py) allows one in-flight generation. Its API is collective for `save`, `finish` and `restore`. Call these methods in the same order on every worker. `verify` is an offline observer. Only the training thread calls collectives.

1. The workers finish the preceding write and agree on the step. Rank zero broadcasts a generation timestamp. The tag includes the zero-padded step and timestamp, allowing a retry of the same step.
2. Every rank copies its state to owned CPU tensors before the next update. Identical tensor views, such as tied input and output weights, share a single copy. Host RAM must accommodate this copy in addition to the loaded model, offloaded state and input pipeline.
3. Each rank serializes `rank-NNNNNN.pt` into a unique temporary file on the destination filesystem. It flushes and fsyncs, replaces the destination, syncs the containing directory on POSIX, hashes the file and optionally uploads it. Transient operations use up to three attempts with bounded backoff.
4. The trainer includes local writer readiness in the next step-boundary stop vote. When no writer is busy, or before another save or orderly exit, `finish` gathers status, length and SHA-256 from every worker. Any failed shard prevents publication.
5. Rank zero writes `manifest.json` last. With S3, the remote manifest is written before a local cache manifest. With shared storage, rank zero requires all rank files to be visible before committing. All workers agree on publication success before proceeding.
6. Retention runs after publication. Rank zero counts checksum-verified generations before removing older ones. On S3 it uses the service's full-object SHA-256 when available and streams the object otherwise. Multipart uploads and stores without full-object checksums can incur extra reads. A corrupt generation does not displace a known-good one. With asynchronous saving, cleanup runs on the writer thread ahead of the next local write. Deletion removes the old manifest first. Failed cleanup leaves the new generation committed. Remove abandoned files only after confirming no writer is using that generation.

The version-one manifest names the generation, previous parallel layout and ordered rank metadata. Snapshots preserve local state dictionaries, TP partition axes, pre-sharding shapes, optimizer slots and step clock, scheduler configuration, loss scaler, run configuration, input identity, progress, cursor and Python, NumPy, PyTorch and local CUDA random streams. The data cursor counts real global samples, excluding prefetched and padded rows. Metrics are appended independently. Replayed steps can appear twice in raw JSONL. The console displays the latest record per step.

## Storage choices

For a single node, local disk is sufficient. For shared storage, use the same mounted directory on every host and verify atomic rename, durability and read-after-write behavior with your own storage driver. Prefer a single writer group per prefix. A filesystem lock is not held across independent jobs.

For S3-compatible storage, install `pip install -e '.[storage]'`. Configure the SDK through its normal environment or workload identity. Use `AWS_ENDPOINT_URL_S3` when your SDK and object service support an alternate endpoint. Grant the job list, read, write, multipart transfer and retention permissions for its dedicated prefix. Keep credentials out of TOML files, logs and URLs.

```bash
titantrain train -c configs/debug.toml --resume --set run.output=runs/remote \
  --set run.s3=s3://my-training-bucket/experiment-42 --set run.checkpoint_every=2
titantrain verify runs/remote/checkpoints --s3 s3://my-training-bucket/experiment-42 --all
titantrain export runs/remote/checkpoints runs/remote/weights.pt --s3 s3://my-training-bucket/experiment-42
```

Remote verification streams every selected object, even when there is a warm local cache. Plan for bandwidth and request charges. During restore a cached shard is reused only after its size and digest match the remote manifest. Missing or corrupt cached files are downloaded to temporary paths and verified. S3 mirroring covers checkpoints. Mount a shared run directory to aggregate metrics, local OOM hints, diagnostics and control files across hosts.

## Elastic membership

Launch one torchrun agent per host. Use the same rendezvous endpoint and unique job ID everywhere. The [launcher](../scripts/launch.sh) sets `--resume` and defaults to two worker group restarts. For a two-to-four-host elastic job with two local devices per host, run the following on each participating host.

```bash
NNODES=2:4 NPROC_PER_NODE=2 RDZV_ENDPOINT=trainer-0:29400 RDZV_ID=trial-42 \
  MAX_RESTARTS=4 bash scripts/launch.sh configs/elastic.toml \
  --set run.output=/mnt/shared/titantrain/trial-42 --set train.device=cuda
```

The supervisor restarts the group after a membership change. New ranks derive `dp = WORLD_SIZE / (tp × pp)`. Each possible world size must be divisible by `tp × pp`. Keep `train.global_batch` positive. For example, 16 samples on four DP workers gives four rows per worker. With six DP workers, four receive three rows and two receive two, plus an ignored row to keep execution aligned.

The [agent wrapper](../scripts/torchrun.sh) and local job manager default `TORCH_DISABLE_SHARE_RDZV_TCP_STORE=1`. Set this in the parent shell when invoking torchrun directly with restarts. It requests a fresh worker bootstrap store each round. With PyTorch 2.9.1 we observed a joining agent waiting for `MASTER_ADDR` during scale-up and an intermittent stall during Gloo group recreation after a crash. The separate bootstrap exchange also requires the worker nodes to reach the elected worker master on its negotiated port. Keep the configured rendezvous endpoint reachable for the lifetime of the allocation. A lost rendezvous host can require a full job resubmission.

### Reducing the worker count

For a planned reduction, request a cooperative stop through the controller or deliver SIGTERM to a training worker. At the next step boundary, the workers vote to stop, commit the checkpoint and publish `interrupted`. Check the final status and verify the checkpoint before releasing the allocation. Relaunch with `--resume`, a fresh rendezvous ID, the smaller node count and the same output directory, global batch and model-parallel layout. The launcher uses a standalone rendezvous for one node.

The agent and the training worker handle SIGTERM differently. The [PyTorch 2.7.1 local agent](https://github.com/pytorch/pytorch/blob/v2.7.1/torch/distributed/elastic/agent/server/local_elastic_agent.py#L333-L345) closes the rendezvous on final shutdown. Signaling just the departing agent can leave survivors with `RendezvousClosedError`. The [2.9.1 shutdown path](https://github.com/pytorch/pytorch/blob/v2.9.1/torch/distributed/elastic/agent/server/local_elastic_agent.py#L332-L340) differs. If the rendezvous has closed, restart the allocation with a fresh ID.

After an abrupt node loss, the surviving agents can form another group when the rendezvous host remains available, enough nodes remain to satisfy the minimum, and the restart budget permits it. The new group restores the last committed step. Any work since that step is replayed.

The new worker maps its TP and PP coordinates to the previous mesh. With the same DP degree it restores the corresponding logical rank, even when placement changed. On resize the [repartitioner](../src/titantrain/optim/reshard.py) reads the previous owners for that TP/PP coordinate in order. It copies only the intersection of each old flat interval with the new owner's interval. Old padding is discarded and new padding starts at zero. Stage 0 retains one replica, stages 1 and 2 redistribute moments, and stage 3 redistributes both model and moments. Tied parameter views share a destination. Packed QLoRA buffers stay replicated.

Budget host tensor storage per worker for the new local state and one previous owner's checkpoint. The destination may be larger than a source shard when shrinking the group. The converter releases each source before requesting the next. Every worker still reads and checks every prior owner in its TP/PP slice so that a damaged generation fails recovery even if its missing values were replicated. Size storage bandwidth and timeouts for those reads. [Tests](../tests/test_reshard.py) exercise source lifetimes, nondivisible weights, empty intervals, aliases, missing owners and malformed shard lengths.

Keep TP, PP, virtual chunk count, sequence mode, sharding stage, optimizer kind, base model, seed, mode, precision, effective batch, data configuration and adapter shape compatible. For a different layout or objective use a portable `export` and start a new optimizer. During a resize the data cursor and optimizer clock persist. Dropout streams are deliberately reseeded by the new coordinates and step. Changed reductions and microbatch boundaries can change rounding. A resized run is not a bitwise replay.

## Failure drills

| Event | Worker behavior | Operator action |
| --- | --- | --- |
| SIGINT, SIGTERM or `.stop` | At a safe step boundary workers vote, save and exit with status `interrupted` | Allow enough grace time. For a manual restart, clear your old stop request. The managed launcher clears it on resume |
| Worker loss or collective timeout | Let the process fail. The launcher replaces the group | Inspect rank logs and restart budget. Do not reuse a failed communicator |
| Temporary write failure | Retry the shard, then fail publication if any rank cannot write | Fix storage or quota. Restart from the last complete manifest |
| Bad hash, missing shard or broken manifest | All ranks reject the candidate if any rank cannot restore it, then try an older generation | Run `verify --all`, preserve evidence and replace damaged storage |
| GPU allocation failure | Best effort memory report in `oom-<pid>.txt` and CUDA snapshot in `oom-<pid>.pickle`. Exit the damaged process | Inspect live tensors, reserved memory, other users, context length and stage estimates |
| Exhausted restart budget | torchrun returns a nonzero exit status | Resolve the failing dependency before resubmitting with the same output and `--resume` |

[OOM backoff](../src/titantrain/recovery.py) requires the torchrun run ID and a fresh process group. A worker records half its active microbatch, rounded down to at least one. On the next attempt a world minimum chooses the smallest available matching hint. Accumulation preserves the global batch. No smaller hint is possible at microbatch one. This cannot repair insufficient capacity for the persistent model, contexts, optimizer or host state.

To exercise a real allocation failure on a Linux CUDA worker, use the opt-in test below. Reserve at least 1 GiB free on the first visible device. The child sets a 256 MiB limit on its own PyTorch caching allocator. Other processes and the system memory limit are unaffected. Driver allocations and the CUDA context are outside this budget. The test launches torchrun, expects a failed allocation, and checks the restart hints, token totals and both committed generations. The [recorded run](validation.md#cuda-allocation-recovery) needed two restarts. The exact number depends on the device and allocator.

```bash
TITANTRAIN_TEST_CUDA_OOM=1 pytest -q tests/test_cuda_backoff.py
```

Run the following POSIX checks in a disposable checkout. The exit-injection fixture deliberately terminates a child worker after a durable snapshot. The two-agent test uses loopback and independent agents.

```bash
pytest -q tests/test_checkpoint.py tests/test_recovery.py tests/test_elastic.py -k 'not supervisor'
TITANTRAIN_TEST_RESTART=1 pytest -q tests/test_elastic.py -k supervisor
TITANTRAIN_TEST_AGENTS=1 pytest -q tests/test_agents.py
TITANTRAIN_TEST_RESIZE=1 pytest -q tests/test_agents.py -k join_live
```

The live scale-up starts one torchrun agent, pauses at the second update, then starts another agent with the same rendezvous ID. Both workers must resume with step three of a stage-3 run. The test checks retained manifests, cursor continuity and agreement of the final consolidated weights with an uninterrupted single-worker reference.

In the [grow-and-shrink case](results/elastic.json), the second agent departs during step four. Its peer loses the communicator, exits, rejoins as a single worker and reads the two shards committed at step three. The recovered run ends at cursor 26 after four updates. Both the final weights and the AdamW moment tensors are checked against uninterrupted training. The first agent must remain available because it hosts the rendezvous service. These are independent local processes on loopback.

The [agent tests](../tests/test_agents.py) exercise both loss and planned retirement. For fault injection the test kills only its second agent. Its [worker fixture](../tests/fixtures/resize_worker.py) detects parent loss and exits immediately without checkpointing. In the planned case one worker receives SIGTERM at step three. Both workers must report the same step and cursor before a new single-worker allocation resumes. Both paths check the sequence of shard counts `1, 1, 2, 1`.

The rank logs are append-only. Both attempts at step four appear in the raw JSONL. The console and the [measurement export](../scripts/share_measurements.py) retain the latest trajectory and ignore incomplete lines. When analyzing raw events, account for replay before summing tokens or aggregating loss.
