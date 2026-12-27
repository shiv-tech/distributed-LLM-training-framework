# Validation and measurement record

[Home](../README.md) · [Experiment guide](experiments.md) · [GPU kernels](kernels.md) · [Recovery](recovery.md)

## What has run

These checks used one physical development machine. Distributed CPU workers and independent torchrun agents shared that host. GPU measurements used its single 4 GiB NVIDIA GeForce GTX 1650 under WSL2. Separate interpreter, offline compiler and pipeline simulation checks establish no device timings.

| Area | Evidence | Limits |
| --- | --- | --- |
| Decoder and training | CPU steps on Windows with Python 3.13.4 and PyTorch 2.12.0+cpu. Linux under WSL2 with Python 3.11 and PyTorch 2.7.1+cpu, and Python 3.12 with PyTorch 2.9.1+cpu | Small-model tests. Large configurations through 7B are planning targets |
| Parallel execution | Gloo data, tensor, sequence and pipeline runs, including eight CPU processes in a 2 × 2 × 2 layout. Updates checked against single-process references | One physical host, small tensors and local transport |
| Restart and resizing | Recovery after an abrupt worker exit and a separate [live membership test](results/elastic.json) with 1 → 2 → 1 workers. Final ZeRO-3 weights and AdamW moments matched an uninterrupted reference within tolerance | Independent agents on one host. The rendezvous host stayed online. No live change to TP or PP |
| Checkpoints | Filesystem writes, corruption, interrupted publication, retention, snapshot isolation, optimizer repartitioning and S3 mirror recovery | Moto tests and HTTP requests to a loopback rclone 1.70.3 S3 server. Test the actual object store and shared filesystem before deployment |
| Numerical kernels | PyTorch reference checks, Triton 3.5.1 and 3.7.1 interpreters and NVIDIA code generation for SM75, SM80 and SM90. SM90 PTX checked for both FP8 operand combinations. FP32 and FP16 Triton forward and backward tests on SM75, including strided and grouped attention | The device skipped all 25 BF16 operator cases. Offline compilation cannot verify runtime behavior on SM80 or SM90 |
| Native library | C++20 with GCC 13, CMake and Ninja. Three GoogleTest layout checks. CUDA extension built for SM75 with CUDA 12.8, cuBLASLt and CUTLASS 3.8 headers. All seven direct CUDA device cases passed on a GeForce GTX 1650 | Single 4 GiB device. The native correctness tests do not measure speed |
| Operations | FastAPI, local process control, PostgreSQL 16.2, Prometheus scrape, TensorBoard events, local MLflow, OTLP over loopback, PyTorch CPU profiler and Chromium browser tests | Local services. No external tracking endpoint, production credentials or shared cluster |
| Deployment | Compose configuration, Helm lint and render, strict Kubernetes 1.32 schema checks for the Service, Job and PVC, Terraform formatting and validation, Bash syntax and configuration tests | No infrastructure provisioned. Check permissions, storage classes, network policy, images and GPU runtime on the target system |

The supplied GPU tests cover real CUDA execution, CUDA Graphs, native operators, Triton forward and backward comparisons, mixed precision, streams, multi-GPU NCCL and experimental FP8. Run them on appropriate hardware using the [kernel guide](kernels.md#numerical-tests). A skipped test provides no evidence for its device path. Physical multi-host transport, GPU collectives, FP8 training, production-scale convergence and scaling efficiency remain unverified here.

The [browser tests](../web/tests/console.spec.ts) use actual training logs. The standalone HTML test disables networking, loads the local file, switches between runs, checks profile data, verifies all four rows of a rank-one CSV and downloads the license notices at phone width. [Exporter tests](../tests/test_report.py) exercise publication failure, replay after a torn write, metadata filtering, HTML escaping and the embedded script digest.

## Recorded measurements

### Eight-worker checkpoint comparison

The [hybrid CPU configuration](../configs/hybrid-cpu.toml) executed on eight Gloo workers with two data replicas, two tensor partitions, two pipeline stages, sequence parallelism, replicated multi-query keys and values, and ZeRO stage 2. Each worker ran the same six updates. The dataset had 43 synthetic sequences per epoch. Each epoch produced batches of 15, 15 and 13 sequences. Each sequence contributed 32 targets, for 86 examples and **2,752 valid targets** over two epochs.

The [single-worker run](../examples/recordings/reference-cpu) used the same initialization, seed, optimizer and effective batches. Across six updates the maximum absolute difference in training loss was 4.77 × 10⁻⁷. The maximum gradient norm difference was 1.47 × 10⁻⁵. Both validation loss measurements agreed exactly. Both jobs published verified checkpoints at steps three and six. The distributed generation contained eight shards, totaling 20,498,308 bytes per generation.

| [Final checkpoint comparison](results/hybrid-parity.json) | Saved tensors | Values checked | Maximum absolute error | RMSE | Outside tolerance |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 weights | 156 | 2,527,744 | 4.058 × 10⁻⁶ | 6.262 × 10⁻⁹ | 0 |
| AdamW moments | 312 | 2,527,744 | 2.049 × 10⁻⁸ | 9.289 × 10⁻¹⁰ | 0 |

The model has 967,808 unique parameters. The table counts all stored copies, including tied pipeline endpoints and replicated tensors. The [comparison procedure](recovery.md#compare-distributed-training-with-a-reference) used `atol=2e-5` and `rtol=2e-4`. Every [recorded rank](../examples/recordings/hybrid-cpu) launched all nine gradient buckets during the final backward event of every step. This count verifies launch ordering. A device trace is required to measure time spent in concurrent compute and communication.

Both jobs used PyTorch 2.9.1+cpu under WSL2. The torchrun agent used the Linux fork start method with its run-path entry point and a preloaded CPU runtime to share library pages. Use the regular module launcher in the guide on hosts with sufficient memory. The measurements show numerical agreement on one physical machine. They provide no evidence of network or GPU scaling.

### GPU training and numerical precision

The [FP16 training run](results/gpu.json) used [gpu.toml](../configs/gpu.toml), PyTorch 2.12.1+cu130, Triton 3.7.1, two sequences per batch and a 128-token context. The 1,066,112-parameter decoder completed 20 updates on synthetic data. It consumed 5,120 valid targets and skipped no updates. Validation loss fell from 7.6439 at step 5 to 7.5832 at step 20. Both checkpoint generations passed integrity verification. The final generation was consolidated and used for generation.

A **separate** [training benchmark](results/gpu-training.json) used four warmup updates followed by ten measured updates. It processed 2,560 tokens at 1,705.3 tokens/s including input, with median step time 147.75 ms and p95 167.16 ms. The p95 here is the maximum of ten observations. Peak allocated memory was 42.83 MiB and peak reserved memory was 64 MiB. The original planning model estimated 27.58 MiB, underestimating the allocated peak by 35.6%. All timings are local to a shared desktop and include host scheduling effects. No checkpoint or evaluation time enters this benchmark.

The [precision benchmark](results/gpu-precision.json) used [debug.toml](../configs/debug.toml), standard tensor operators, two accumulated microbatches, the same initialization for both precisions and six updates each. The timing window includes startup and excludes data preparation. These short measurements answer a numerical sanity question. They cannot establish steady-state performance.

| Precision | Final loss | Overflows | Final weight RMSE vs FP32 | Valid tokens/s |
| --- | ---: | ---: | ---: | ---: |
| FP32 | 7.491327 | 0 | 0 | 1,154.8 |
| FP16 | 7.491325 | 0 | 0.00000373 | 1,286.4 |

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
titantrain train -c configs/gpu.toml
titantrain verify runs/gpu/checkpoints --all
titantrain export runs/gpu/checkpoints runs/gpu/weights.pt
titantrain generate runs/gpu/weights.pt "A" --tokens 7
titantrain bench training -c configs/gpu.toml --warmup 4 --repeats 10 --out runs/gpu-training.json
titantrain bench precision -c configs/debug.toml --set train.device=cuda --repeats 6 --out runs/gpu-precision.json
```

#### CUDA Graph training

The [paired runs and six timing windows](results/graph-training.json) used the same GTX 1650, [1M configuration](../configs/gpu.toml), synthetic inputs, FP16, seed 42 and Triton 3.7.1. Both training runs completed six updates and verified both checkpoint generations. The last pair had zero absolute difference across 39 stored weight tensors and 76 AdamW moment tensors. The stored weight count includes both names of the tied embedding. Validation loss matched at steps 3 and 6. Separate [device tests](../tests/test_training_graph.py) checked changing masks and loss scales, dropout, short microbatches, restart and overflow.

For timing, each window started from initialization with four warmup steps and ten measured updates covering 2,560 valid targets. The execution order was eager, replay, replay, eager, eager, replay in one process. Rates include data preparation and exclude warmup, evaluation and publication. All measured loss values matched and no updates were skipped.

| Execution | Minimum tokens/s | Median tokens/s | Maximum tokens/s | Peak allocated MiB | Peak reserved MiB | Estimate error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1418.1 | 1505.6 | 1984.9 | 42.83 | 64.00 | +2.3% |
| CUDA Graph | 3215.9 | 4731.9 | 4960.2 | 48.84 | 94.00 | -10.3% |

The planner estimated 43.83 MiB for both paths. The estimate does not model the graph's private allocator pool or the exact lifetime of warmup allocations. Replay keeps input, target and gradient storage live. It used 6.01 MiB more peak allocated memory in this example. Host load varied, and these windows are short. Repeat the [training benchmark](kernels.md#training-graphs) on the intended model and hardware before selecting a mode.

Reproduce the checkpoint comparison in fresh directories.

```bash
for mode in false true; do
  titantrain train -c configs/gpu.toml --set train.cuda_graph=$mode \
    --set train.steps=6 --set train.evaluate_every=3 --set run.checkpoint_every=3 \
    --set run.output=runs/replay-$mode
  titantrain verify runs/replay-$mode/checkpoints --all
done
titantrain compare runs/replay-false/checkpoints runs/replay-true/checkpoints
```

#### CUDA C++ decoder training

The [native run](results/native-training.json) used [native.toml](../configs/native.toml), a 9,988,800-parameter decoder, FP32 and 512-token sequences. Each optimizer step accumulated two single-sequence microbatches. It completed four updates with 4,096 valid targets and no skipped updates. The learning rate decayed to zero at the last step. Both generations passed integrity verification. A consolidated model loaded on CPU and produced five new token IDs. This short synthetic test checks the training and export path. It provides no evidence of natural language quality.

The plan estimated 315.229 MiB. The peak allocated memory at steps two through four was 332.644 MiB, for a signed error of −5.235% relative to the measured peak. This configuration uses a deterministic BLAS workspace allowance of 64 MiB. Operator workspaces and overlapping tensor lifetimes remain estimates. The [CUDA suite](../tests/test_gpu.py) separately checked losses, norms, weights and optimizer states against PyTorch with and without stage-3 host offload.

#### GPU memory validation

Allocator snapshots after a single matrix multiplication showed one 8,519,680-byte allocation after inputs and outputs were released. After backward there were two. Both remained after deleting the model, collecting Python garbage and emptying the inactive allocator cache. The revised [memory model](architecture.md) budgets these as 16.25 MiB of persistent BLAS workspace. This assumption describes the observed device and software. It is configurable and may differ elsewhere.

The following repeat runs grew the effective batch with the microbatch. Each ran four warmup and ten measured updates. Each rank's error is `(estimate − allocated peak) / allocated peak`. These are allocator measurements and exclude memory that the CUDA driver or other processes allocate separately.

| Sequences per microbatch | Measured peak, MiB | Estimate, MiB | Signed error |
| ---: | ---: | ---: | ---: |
| [1](results/gpu-mb-1.json) | 36.690 | 38.174 | +4.044% |
| [2](results/gpu-mb-2.json) | 42.833 | 43.830 | +2.327% |
| [4](results/gpu-mb-4.json) | 55.121 | 55.143 | +0.040% |

```bash
for mb in 1 2 4; do
  titantrain bench training -c configs/gpu.toml --set "train.micro_batch=$mb" \
    --warmup 4 --repeats 10 --out "runs/gpu-mb-$mb.json"
done
```

Larger vocabularies, different attention backends, optimizer state sharding and activation checkpointing change the live set. The percentages above only characterize the displayed workloads. Plan with headroom and verify the intended configuration.

#### CUDA allocation recovery

The [capped worker test](../tests/test_cuda_backoff.py) trained a 2,376,832-parameter FP32 decoder with the worker's caching allocator limited to 256 MiB. A request for 96 MiB failed at microbatch 16 and a request for 48 MiB failed at microbatch 8. On restart two, microbatch 4 fit. The [recorded worker data](results/gpu-oom.json) shows two successful updates of 2,048 valid targets each, an unchanged global batch of 16, and two verified checkpoint generations. The failures occurred before the first publication. The [recovery tests](../tests/test_recovery.py) separately cover failure after a durable update. See [the reproduction command](recovery.md).

#### Device trace

The [three-step profile](results/gpu-profile.json) contains counts and interval statistics derived from a real PyTorch CUDA trace. On the same GPU, the FP16 configuration emitted 2,908 non-NCCL kernels, 40 copy events and three fills. It recorded no NCCL activity. The [trace guide](kernels.md#reading-a-profile) explains how to inspect another rank or reproduce a summary. Profiling included initialization work and added overhead. The trace is separate from the throughput measurements.

The integrated GPU training tests also compared the 17-token sliding-window decoder against a dense CUDA reference. The variants used Triton, CPU-offloaded ZeRO stage 3, and both together. Three uneven, accumulated updates agreed within the tolerances in [test_gpu.py](../tests/test_gpu.py) for losses, gradient norms, FP32 weights and AdamW moments. The stage-3 case here has one owner. Multi-owner parity was tested under Gloo.

### Operator measurements on the GTX 1650

The [Triton forward](results/triton-forward.json) and [forward plus backward](results/triton-backward.json) files pair all 25 operators with their PyTorch mathematical references. The [native forward](results/native-forward.json) and [native backward](results/native-backward.json) files cover ten CUDA C++ operators. Each case uses FP32, five warmups and twenty synchronized wall-clock samples. Each row includes dimensions, maximum absolute difference, minimum, median and p95. A backward comparison calls forward and then computes all floating input gradients.

| Operator | Reference forward, ms | Triton forward, ms | Reference with backward, ms | Triton with backward, ms |
| --- | ---: | ---: | ---: | ---: |
| Matrix multiplication | 0.1100 | 0.5439 | 1.9395 | 1.8097 |
| Softmax | 0.2919 | 0.6915 | 1.6222 | 1.8433 |
| RMSNorm | 0.1654 | 0.1903 | 3.3679 | 1.8904 |
| Windowed tiled attention | 1.3981 | 0.3603 | 4.7292 | 1.6439 |

These medians include Python dispatch and device synchronization. The tiled attention case has two sequences, four query heads, one KV head, length 37, head width 58 and a window of 13. Its reference explicitly forms the score matrix and mask. A comparison against fused PyTorch SDPA would require a separate benchmark.

The following pairs come from a separate CUDA C++ run using matrices with 37 rows and 58 columns. The native RMSNorm path had a lower median in this test. PyTorch had a lower median for SwiGLU. These small shapes include substantial launch overhead.

| Operator | Reference forward, ms | CUDA C++ forward, ms | Reference with backward, ms | CUDA C++ with backward, ms |
| --- | ---: | ---: | ---: | ---: |
| RMSNorm | 0.3452 | 0.2103 | 1.7776 | 0.6038 |
| SwiGLU | 0.0677 | 0.1063 | 0.5749 | 0.6052 |

Additional runs cover [cuBLASLt](results/cublaslt-forward.json), [CUTLASS](results/cutlass-forward.json) and [CUDA Graph replay](results/gpu-graphs.json). Host load varied substantially. For example, median PyTorch matrix multiplication measured 0.5708 ms in the cuBLASLt run and 0.0770 ms in the CUTLASS run. Compare operators within each file and repeat on the target hardware. The graph timing includes input copies and owned output copies.

```bash
for backend in triton native; do
  for direction in forward backward; do
    extra=()
    if [[ "$direction" == backward ]]; then extra+=(--backward); fi
    titantrain bench kernels --backend "$backend" --set train.device=cuda --warmup 5 --repeats 20 \
      --out "runs/$backend-$direction.json" "${extra[@]}"
  done
done
for backend in cublaslt cutlass; do
  titantrain bench kernels --backend "$backend" --set train.device=cuda --warmup 5 --repeats 20 \
    --out "runs/$backend-forward.json"
done
titantrain bench kernels --backend triton --graph --ops add,rms_norm,gelu \
  --set train.device=cuda --warmup 5 --repeats 20 --out runs/gpu-graphs.json
```

#### Operator launch trace

On the same GTX 1650, Nsight Systems 2026.3.2 recorded three repetitions of 62 FP32 operator and backend combinations. The [fixture manifest](results/nsys-fixtures.json) lists the exact input shapes and software versions. The [capture script](../scripts/profile_operators.py) checked outputs and first-order gradients against PyTorch before starting collection. The two standalone library calls only exercise forward matrix multiplication.

| Backend | Operations | Recorded calls | Kernel launches | Phases with no kernel |
| --- | ---: | ---: | ---: | ---: |
| `torch` | 25 | 150 | 600 | 3 |
| `triton` | 25 | 150 | 261 | 1 |
| `native` | 10 | 60 | 81 | 2 |
| `cublaslt` | 1 | 3 | 3 | 0 |
| `cutlass` | 1 | 3 | 3 | 0 |

Each [CSV row](results/nsys-operators.csv) groups three calls to one phase of an operation. All 122 rows matched an independent query of the profiler database using the host thread, runtime call interval and CUDA correlation ID. The 366 annotated calls launched 948 kernels whose GPU durations sum to 4,409,213 ns. Six backward phases launched no kernels. A sum gradient, for example, can expand an existing tensor as a view.

These counts exclude creation of the incoming gradient, memory copies and fills by the CUDA memset API. The machine was shared, the operations were small and some GPU work ran asynchronously. Neither launch counts nor summed kernel time establish a speed ranking. Use the [reproduction instructions](kernels.md#trace-individual-operator-launches) to collect a trace or the [record checks](../tests/test_operator_profile.py) to verify coverage and totals without a GPU.

#### Native device trace

Nsight Systems 2026.3.2 captured all seven C++ CUDA tests in one process. The [kernel summary](results/nsys-kern_sum.csv) contains 37 launches across 14 symbols. Their durations sum to 106,304 ns. The [memory times](results/nsys-mem_time_sum.csv) and [sizes](results/nsys-mem_size_sum.csv) show 34 host-to-device transfers, 34 device-to-host transfers and 12 fills. These are tiny correctness tests with no warmup. Their event times are unsuitable for ranking operators or predicting training speed.

To reproduce, build `cuda_tests` with the [native build instructions](kernels.md#build-the-c20-and-cuda-extension) and run `bash scripts/profile.sh native`. The script writes the report and CSV summaries below a fresh `runs/profiles` directory. Set `CUDA_TESTS` to override the binary path. The original profiler databases stay local.

Nsight Compute 2026.3.1 connected to the RMSNorm device test, which passed. Counter collection returned `ERR_NVGPUCTRPERM` on this machine. No achieved occupancy, bandwidth or instruction-throughput measurements are available from that attempt. No host clock or access settings were changed.

### Host memory during stage-3 initialization

The [initialization record](results/initialization.json) compares two ways of constructing one CPU owner's slices of the 49,262,400-parameter preset. The local experiment selected owner 2 of a simulated four-way data partition. It allocated real tensors and used the process resident memory high-water mark reported by Linux. No process group, network traffic or training was timed. Each method ran three times in fresh Python processes, alternating the order between pairs.

| Construction method | Median process peak, MiB | Median construction time, s |
| --- | ---: | ---: |
| Build the full stage, then partition | 449.238 | 0.98 |
| Resolve one parameter at a time | 331.332 | 5.46 |

All six runs produced the same digest for 49,262,400 bytes of FP32 owner parameters. The process peaks include Python, PyTorch and temporary allocations. Deferred initialization reduced peak resident memory on this host and had a higher median construction time. Startup times varied on the shared machine. These results do not estimate GPU allocation or distributed speedup.

```bash
python scripts/profile_init.py --preset 50m --dp 4 --owner 2 --repeats 3 --out runs/init.json
```

### Small language model

On the original [training](../examples/corpus/train.txt) and [validation](../examples/corpus/valid.txt) sentences, [text.toml](../configs/text.toml) processed 97,893 valid next-token targets over 250 updates. Mean validation loss was 3.0853 at the first evaluation, step 10, and 0.1712 at step 250. The [validation records](results/text.json) include all 25 evaluations. This intentionally repetitive corpus exercises the data path, optimization and generation. It is unsuitable for judging general language quality.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
titantrain train -c configs/text.toml --set run.output=runs/validation-text
titantrain verify runs/validation-text/checkpoints --all
titantrain export runs/validation-text/checkpoints runs/validation-text/weights.pt
titantrain generate runs/validation-text/weights.pt "At dawn the blue boat" --tokens 45
python scripts/share_measurements.py runs/validation-text/metrics.jsonl runs/validation-text/report.json
```

### CPU operator and precision runs

The [forward](results/cpu-forward.json) and [forward plus backward](results/cpu-backward.json) records contain all 25 operations on the **PyTorch CPU reference** with three warmups and ten measured samples per case. A zero difference for a reference compared with itself is expected. Independent derivative checks live in the test suite.

The [six-step precision run](results/precision.json) used the 1M debug model on an Intel Core i5-12450H, PyTorch 2.9.1+cpu, one compute thread and a shared WSL2 host. FP32 recorded 824.1 valid tokens per second. BF16 recorded 487.2 with a final weight RMSE of 0.00001326 against FP32. Both paths reported zero overflows. FP16 was unavailable. Rates cover the training step, excluding input preparation and checkpoint publication. Six steps include startup effects and are too short to establish steady-state performance or convergence.

### Fixed global batch on one and two CPU workers

The [single-worker](results/dp-1.json) and [two-worker](results/dp-2.json) measurements used the same 1,066,112-parameter decoder, 32-token context, seven samples per update, three warmup updates and six measured updates. Each processed 1,344 valid targets in the measured window. Neither skipped an update. The [comparison](results/scaling.json) records a maximum absolute step-loss difference of 9.54 × 10⁻⁷.

| Gloo workers | Valid tokens/s including input | Median step, ms | p95 step, ms |
| ---: | ---: | ---: | ---: |
| 1 | 811.8 | 149.1 | 575.7 |
| 2 | 785.8 | 269.1 | 397.2 |

The two-worker rate was 0.968 times the one-worker rate. The tiny workload ran on a shared host with collective-order checks enabled. The p95 is the slowest of only six samples. Repeat the measurement with a longer window on the intended hardware before selecting a layout.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
CONFIG=configs/gloo.toml DEVICE=cpu GLOBAL_BATCH=7 WARMUP=3 REPEATS=6 \
  bash scripts/scale.sh runs/scaling 1 2
python scripts/compare_runs.py runs/scaling/dp-1.json runs/scaling/dp-2.json
```

### Local communication

The [two-process Gloo report](results/comm.json) used 262,151 FP32 elements, or 1,048,604 bytes, three warmups and six samples per rank. The table gives the larger of the two rank medians. The two processes ran on one host, so hierarchical reduction had one host group. These observations measure local overhead under shared load, with no physical network benchmark.

| Algorithm | Slowest rank median, ms | Input GB/s |
| --- | ---: | ---: |
| Gloo collective | 4.468 | 0.235 |
| Ring | 10.254 | 0.102 |
| Tree | 10.511 | 0.100 |
| Hierarchical | 7.767 | 0.135 |

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
titantrain bench kernels --set train.device=cpu --out runs/forward.json
titantrain bench kernels --set train.device=cpu --backward --out runs/backward.json
titantrain bench precision -c configs/debug.toml --set train.device=cpu --repeats 6 --out runs/precision.json
torchrun --standalone --nproc-per-node=2 --module titantrain bench comm \
  --set train.device=cpu --elements 262151 --warmup 3 --repeats 6 --out runs/comm.json
python scripts/share_measurements.py runs/comm.json runs/shareable-comm.json
```

[share_measurements.py](../scripts/share_measurements.py) projects a TitanTrain output onto a small set of published fields. It omits paths, hostnames, interface details and GPU identifiers. Inspect the resulting JSON before sharing. It never uploads a report. The raw local reports can contain infrastructure identifiers. Keep them private.

## Reproduce the tests

Use a clean environment from the [quick start](../README.md#quick-start). On machines with little memory, run the ordinary suite first, then enable larger process groups separately. Use separate shells or fresh Python processes for Triton interpreter and compiler modes.

```bash
python -m pip install -e '.[dev,server,storage]' 'moto[s3]' pyarrow tokenizers sentencepiece pyyaml kubernetes-validate==1.35.0
ruff check src tests scripts examples web/tests/server.py
ruff format --check src tests scripts examples web/tests/server.py
mypy src/titantrain
pytest -q -m 'not cuda and not codegen and not interpreter'
TITANTRAIN_TEST_8=1 pytest -q tests/test_trainer.py -k hybrid
TITANTRAIN_TEST_RESTART=1 pytest -q tests/test_elastic.py -k supervisor
TITANTRAIN_TEST_AGENTS=1 TITANTRAIN_TEST_RESIZE=1 pytest -q tests/test_agents.py
# Optional, with rclone installed
TITANTRAIN_TEST_RCLONE="$(command -v rclone)" pytest -q tests/test_storage.py
```

The [CI workflow](../.github/workflows/ci.yml) runs the restart, two-agent resize and eight-worker comparison on both supported CPU pairs. The agent tests need a POSIX system, local ports and subprocess launch. They cover growth, abrupt agent loss and a [planned reduction](recovery.md#reducing-the-worker-count) after a cooperative worker stop. To reproduce the distributed test step on Linux, run the following from the repository root.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 GLOO_SOCKET_IFNAME=lo \
  TITANTRAIN_TEST_8=1 TITANTRAIN_TEST_SPAWN=1 \
  pytest --require-all-selected -vv -o faulthandler_timeout=120 -m distributed
```

`TITANTRAIN_TEST_SPAWN=1` starts a fresh interpreter per test worker. Linux CPU tests can share imported libraries through a fork server when this flag is unset. A stalled worker prints thread stacks and exits after twice its collective timeout or 180 seconds, whichever is greater. The CI step has a separate 12-minute limit covering process startup and shutdown.

With `--require-all-selected`, a skip during collection or execution fails an otherwise successful test run. CPU jobs run the local checks, including mock storage and the read-only API. The `launcher` tests exercise real torchrun agents in dedicated steps. The `services` tests run with monitoring SDKs, a disposable PostgreSQL database and a checksum-verified rclone server on loopback. To run them locally, install `.[monitor,server,storage]` and set `TITANTRAIN_TEST_POSTGRES` and `TITANTRAIN_TEST_RCLONE`. Keep credentials outside configuration files.

The interpreter and code generation tests use separate Triton processes. For unsupported target formats, the offline suite checks that the precision policy rejects the request or selects a safe storage type. Those checks model device capabilities and provide no GPU timing or execution evidence. The [manual GPU workflow](../.github/workflows/gpu.yml) expects a provisioned runner with CUDA PyTorch, its matching Triton package, a CUDA toolkit, a supported host compiler and GoogleTest development files.

For a release, use `python -m build` from a clean Git checkout. Run `python scripts/verify_package.py` to compare source distribution paths and bytes to the checkout, inspect the command line entry point and license, check the installed Python module set and verify the checksums in the wheel's RECORD.

## Interface and test index

| Contract | Tests |
| --- | --- |
| Configuration, initialization, model layout, attention variants, generation and recomputation | [model](../tests/test_model.py), [stage construction](../tests/test_initialization.py), [runtime and planner](../tests/test_runtime.py) |
| Topology, communication and autograd-aware tensor sharding | [collectives](../tests/test_collectives.py), [trainer parity](../tests/test_trainer.py) |
| Microbatch schedules, live activations and pipeline gradients | [pipeline](../tests/test_pipeline.py) |
| CUDA Graph replay, short batches, dropout, overflow, accumulation and restart | [training graphs](../tests/test_training_graph.py) |
| Gradient reduction, state sharding, clipping, loss scaling and storage | [optimizer](../tests/test_optimizer.py), [checkpoint comparison](../tests/test_parity.py), [offload](../tests/test_offload.py) |
| Tokenization, packing, sampling, masking and restart cursor | [data](../tests/test_data.py) |
| Training, fine-tuning, adapter merging and export | [independent decoder and update](../tests/test_oracle.py), [trainer](../tests/test_trainer.py), [quantization](../tests/test_quantization.py), [CLI](../tests/test_cli.py) |
| Atomic publication, restore, elastic changes and worker failures | [checkpoint](../tests/test_checkpoint.py), [S3 protocol](../tests/test_storage.py), [recovery](../tests/test_recovery.py), [CUDA backoff](../tests/test_cuda_backoff.py), [elastic](../tests/test_elastic.py), [repartitioning](../tests/test_reshard.py), [agents](../tests/test_agents.py), [bootstrap deadline](../tests/test_watchdog.py) |
| End-to-end benchmark accounting and matched-run comparison | [training benchmarks](../tests/test_throughput.py) |
| Kernel arithmetic, lowering and real device execution | [interpreter](../tests/test_interpreter.py), [code generation](../tests/test_codegen.py), [CUDA](../tests/test_gpu.py), [FP8](../tests/test_fp8.py), [native layouts](../native/tests/layout.cpp), [device numerics](../native/tests/cuda.cpp) |
| Event sinks, local job API, deployment and web console | [monitoring](../tests/test_monitor.py), [trace analysis](../tests/test_trace.py), [service](../tests/test_server.py), [deployment](../tests/test_deploy.py), [browser](../web/tests/console.spec.ts) |
| Package identity, reports, preset counts and documentation links | [release materials](../tests/test_materials.py) |
