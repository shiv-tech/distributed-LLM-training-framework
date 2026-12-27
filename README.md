# <img src="web/public/mark.svg" alt="" width="38" /> TitanTrain

**Train a decoder on one device, then partition the same model across data, tensor and pipeline workers.**

TitanTrain is an MIT-licensed training framework for studying, testing and operating distributed Transformer training. Its Python package depends on PyTorch and NumPy. You can inspect every reduction, schedule and checkpoint decision in the source. The optional C++20, CUDA C++ and Triton modules share numerical contracts with PyTorch references.

[Quick start](#quick-start) · [Architecture](docs/architecture.md) · [Experiment guide](docs/experiments.md) · [GPU kernels](docs/kernels.md) · [Recovery](docs/recovery.md) · [Operations](docs/operations.md) · [Validation](docs/validation.md)

![TitanTrain report showing measured training loss, validation loss and throughput over 250 CPU updates](docs/assets/console.png)

*The [offline report](#open-the-local-console) shows a 250-step CPU run on a small, repetitive text corpus. The six [recordings](examples/recordings) include measurements from the same desktop. The [pipeline simulator](#inspect-a-schedule) uses unit-duration operations and labels its output as simulated.*

## What has been verified

| Check | Observed outcome |
| --- | --- |
| [Distributed updates](docs/validation.md#eight-worker-checkpoint-comparison) | An eight-worker Gloo run used DP 2 × TP 2 × PP 2 with sequence parallelism and ZeRO stage 2. All 156 stored weight tensors and 312 AdamW moment tensors matched a single-worker reference within tolerance |
| [Recovery](docs/recovery.md) | A replacement worker restored training after an abrupt exit. A separate torchrun job grew from one worker to two and returned to one with the same global batch. CUDA allocation recovery also passed |
| [CUDA training](docs/validation.md#gpu-training-and-numerical-precision) | A GTX 1650 completed 20 FP16 updates of the 1M decoder with Triton and four FP32 updates of the 10M decoder with CUDA C++ kernels. Both runs passed checkpoint verification |
| [CUDA Graph training](docs/validation.md#cuda-graph-training) | Eager and replayed runs on the 1M model produced identical weights and AdamW moments after six updates. The report compares throughput and memory across three trials per mode |
| [GPU kernels](docs/validation.md#operator-measurements-on-the-gtx-1650) | All 25 Triton operators and ten native CUDA operators have measured forward and backward comparisons. The reports include cases where PyTorch was faster |

All hardware measurements here came from one machine. Multi-GPU NCCL, physical multi-node scaling, native BF16 on GPU and FP8 execution still need validation on the intended hardware.

## Quick start

Use Python 3.11 or 3.12 from the repository root. These commands use a CPU wheel and require no service, dataset account or GPU. If you have a compatible GPU build of PyTorch, keep it and skip the CPU wheel installation.

```bash
git clone https://github.com/shiv-tech/distributed-LLM-training-framework.git
cd distributed-LLM-training-framework
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
export OMP_NUM_THREADS=1
titantrain doctor
titantrain train -c configs/text.toml
titantrain export runs/text/checkpoints runs/text/weights.pt
titantrain generate runs/text/weights.pt "At dawn the blue boat" --tokens 45
```

The text example learns a small pattern from [original sentences](examples/corpus/train.txt). It uses byte tokens, holds out a separate validation file and writes a checkpoint every 25 steps. On a [recorded CPU run](docs/results/text.json), validation loss went from 3.0853 at step 10 to 0.1712 at step 250. The corpus is deliberately repetitive. Use it to verify the training and export workflow.

For a shorter smoke test, use `titantrain train -c configs/debug.toml --set train.device=cpu`. In PowerShell activate with `.\.venv\Scripts\Activate.ps1` and set `$env:OMP_NUM_THREADS="1"`.

### Run two workers

```bash
torchrun --standalone --nproc-per-node=2 --module titantrain train -c configs/gloo.toml --resume
titantrain export runs/gloo/checkpoints runs/gloo/weights.pt
```

The Gloo example deliberately splits **seven** samples across two workers. Missing rows carry ignored targets. The engine divides the loss sum by the global number of valid next-token targets, including all microbatches. Repeating the command restores the latest complete checkpoint. Choose a fresh `run.output` for an independent experiment.

For a complete CPU test of the hybrid layout, see [the eight-worker comparison](docs/recovery.md#compare-distributed-training-with-a-reference). The `titantrain compare` command checks every physical weight and optimizer moment from the distributed job against the dense checkpoint, including replicated and tied parameters.

### Plan GPU training

```bash
titantrain presets
titantrain plan -c configs/hybrid.toml --vram-gib 24 --world 8 --local-gpus 4
titantrain plan --set model.preset=7b --set train.global_batch=64 --world 16 --local-gpus 8 --vram-gib 80
```

A plan prints the exact decoder parameter count, rank groups, estimated peak memory by component, candidate layouts and a microbatch estimate. It allocates no model weights. The model presets from 1M through 7B are configuration targets. Capacity estimates and simulated idle time do not establish hardware throughput.

With a CUDA-enabled PyTorch installation on Linux, use one of the following commands on a machine with the indicated devices. The Triton example requires the GPU dependencies in the [kernel guide](docs/kernels.md).

```bash
# One GPU, standard tensor operators
titantrain train -c configs/debug.toml --set train.device=cuda --set run.output=runs/single

# One GPU, FP16 and selected Triton kernels
titantrain train -c configs/gpu.toml

# One GPU, FP32 after building the CUDA C++ extension
titantrain train -c configs/native.toml

# Eight GPUs, DP 2 × TP 2 × PP 2, sequence sharding and ZeRO stage 2
NPROC_PER_NODE=8 bash scripts/launch.sh configs/hybrid.toml --set train.device=cuda
```

For multiple hosts, see [rendezvous, Slurm, Kubernetes and Helm](docs/operations.md). GPU workers use NCCL. CPU workers use Gloo. A torchrun restart can change the data-parallel degree when `parallel.elastic=true` and `train.global_batch` is fixed.

## What runs where

| Area | TitanTrain implementation | Entry point |
| --- | --- | --- |
| Decoder | Pre-norm blocks, grouped and multi-query attention, RoPE or learned positions, sliding windows, GELU or SwiGLU, tied embeddings | [model.py](src/titantrain/model.py) |
| Data parallelism | Parameter, flat, bucket and asynchronous reduction with accumulation and unused-parameter detection | [GradientReducer](src/titantrain/parallel/data.py) |
| Tensor and sequence parallelism | Autograd-aware collectives, partitioned linear layers, sharded vocabulary, loss and sequence activations | [tensor.py](src/titantrain/parallel/tensor.py) |
| Pipeline | GPipe, 1F1B and interleaved 1F1B with virtual chunks, P2P channels and live activation tracking | [scheduler](src/titantrain/parallel/schedule.py) · [executor](src/titantrain/parallel/pipeline.py) |
| Optimizer | SGD, Adam, AdamW, stages 1–3 of state sharding, materialization, prefetch, CPU and file-backed moments | [optim](src/titantrain/optim) |
| Precision and memory | FP32 weights, FP16 and BF16 autocast, experimental FP8 projections, global overflow decisions, clipping, recomputation, stream-safe scratch buffers | [precision](src/titantrain/optim/precision.py) · [FP8](docs/kernels.md#experimental-fp8-projections) · [runtime](src/titantrain/runtime.py) |
| Data | Byte-pair training, tokenizer adapters, document packing, response masking, streaming and indexed input, resumable sampling | [data](src/titantrain/data) |
| Training | Pretraining, continued training, full fine-tuning, SFT, LoRA, 4-bit QLoRA, evaluation, LR schedules and callbacks | [trainer.py](src/titantrain/trainer.py) · [quantization](src/titantrain/quantization.py) |
| Recovery | Per-rank snapshots, checksums, atomic manifests, retention, S3-compatible mirrors and elastic DP repartitioning | [checkpoint.py](src/titantrain/checkpoint.py) |
| Measurements | Per-rank JSONL, GPU counters, traces, comparative benchmarks, optional metrics and experiment backends | [benchmark.py](src/titantrain/benchmark.py) · [monitor](src/titantrain/monitor) |
| Operations | Run explorer, CSV export, authenticated profile launcher, deployment manifests | [web](web) · [deploy](deploy) |

PyTorch supplies tensors, autograd, operators, activation checkpointing, device integration and process-group primitives. The default attention path uses PyTorch scaled dot-product attention. Matrix operations may use vendor libraries. TitanTrain implements the distributed algorithms directly and does not wrap DDP, FSDP, DeepSpeed, Accelerate or Megatron-LM. See the [implementation boundaries and tensor shapes](docs/architecture.md).

## Inspect a schedule

```bash
titantrain simulate --pp 4 --microbatches 8 --schedule interleaved --chunks 2
```

![Simulated activity on four physical stages with two virtual chunks each](docs/assets/simulator.png)

The CLI, executor and interactive simulator use the same dependency graph. Every operation in the simulation occupies one tick. In training, each rank executes its local events as dependencies become available.

## Open the local console

Build the frontend with Node.js 22, then serve it from the optional FastAPI app.

```bash
python -m pip install -e '.[server]'
npm --prefix web ci
npm --prefix web run build
titantrain serve --root runs --ui web/dist
```

Visit [127.0.0.1:8123](http://127.0.0.1:8123). The default viewer is read-only. It can inspect mounted run directories without creating a database. [Operator setup](docs/operations.md) covers access tokens, local process limits, PostgreSQL, Prometheus, Grafana, TensorBoard, MLflow and tracing.

The Resources tab shows rank-specific memory, communication, step time and [profile summaries](docs/kernels.md#reading-a-profile). To collect a profile and make it visible in the console, run `RUN_DIR=runs/profile-demo bash scripts/profile.sh torch`.

To explore [six measured recordings](examples/recordings) before running your own jobs, use the same build and create an [offline report](docs/operations.md#offline-reports). Open the resulting HTML file directly in a browser to inspect charts, switch workers and download CSV files. The reader needs no server or network connection.

```bash
titantrain report --root examples/recordings --run text-cpu --run hybrid-cpu --run reference-cpu \
  --run gpu-profile --run native-gpu --run gloo --ui web/dist --out training.html
```

## Test and measure

```bash
python -m pip install -e '.[dev,server,storage]' 'moto[s3]' pyarrow tokenizers sentencepiece pyyaml
pytest -q -m 'not cuda'
TITANTRAIN_TEST_8=1 pytest -q tests/test_trainer.py -k hybrid
TITANTRAIN_TEST_AGENTS=1 TITANTRAIN_TEST_RESIZE=1 pytest -q tests/test_agents.py
titantrain bench kernels --ops rms_norm,gelu,gqa --backward --out runs/reference.json
CONFIG=configs/gloo.toml DEVICE=cpu GLOBAL_BATCH=7 bash scripts/scale.sh runs/scaling 1 2
torchrun --standalone --nproc-per-node=2 --module titantrain bench comm --set train.device=cpu
```

[Validation](docs/validation.md) records what was exercised, what requires additional hardware and how to reproduce the checks. [Kernel benchmarking](docs/kernels.md) distinguishes reference comparisons from measured performance. There are no assumed speedups or cluster scaling results.

## Project status

TitanTrain is an early engineering release. Before a large deployment, run the hardware-specific tests, verify checkpoint recovery on your storage, and measure a representative workload. Changing TP, PP or sharding stage on resume requires a portable weight export and a new optimizer. See the [quantized adapter guide](docs/experiments.md#quantized-adapters) for storage and export constraints.

[Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [MIT license](LICENSE)
