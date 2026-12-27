# GPU operators and measurement

[Home](../README.md) · [Model and data](experiments.md) · [Architecture](architecture.md) · [Validation](validation.md)

## Execution paths

`titantrain.kernels.api.run(name, *tensors, backend="torch", **options)` dispatches a named operation. [reference.py](../src/titantrain/kernels/reference.py) defines the reference contract. [triton_ops.py](../src/titantrain/kernels/triton_ops.py) and [tiled.py](../src/titantrain/kernels/tiled.py) implement GPU kernels and first-order autograd rules. [native.py](../src/titantrain/kernels/native.py) owns tensor allocations and the Python autograd adapter for [CUDA C++](../native/kernels.cu). An explicit GPU backend rejects unsupported inputs. No benchmark row falls back to a different backend under its original name.

```python
import torch
from titantrain.kernels.api import run

x = torch.randn(37, 58, device="cuda", requires_grad=True)
w = torch.ones(58, device=x.device, requires_grad=True)
y = run("rms_norm", x, w, eps=1e-5, backend="triton")
reference = run("rms_norm", x, w)
torch.testing.assert_close(y, reference, atol=3e-5, rtol=3e-5)
dx, dw = torch.autograd.grad(y.sum(), (x, w))
```

For training, `train.kernel=torch` uses standard operators and PyTorch SDPA. `train.kernel=triton` selects Triton normalization, rotary embeddings, tiled attention, GELU or SwiGLU and device-resident AdamW updates. `train.kernel=native` selects FP32 CUDA C++ residual addition, RMSNorm and SwiGLU. Its attention uses PyTorch SDPA, and rotary embeddings, optional LayerNorm or GELU, and optimizer updates use standard tensor arithmetic. All three modes use PyTorch linear algebra for ordinary projection GEMMs, including its vendor library dispatch. Embedding, dropout, TP loss and sharding keep their distributed model paths. None of the backends intercept PyTorch globally.

### Operator contracts

All 25 names below have reference and Triton paths. A check in the native column indicates an additional FP32 CUDA C++ implementation. Triton accepts nonempty FP32, FP16 and supported BF16 activations, subject to the listed limits. It makes contiguous copies when necessary. Use finite floating inputs, matching activation dtypes and one CUDA device. Gradients below are for floating inputs. Indices and masks are discrete. Higher-order derivatives are outside this contract.

| Operator | Native | Shape and backward | Cost considerations |
| --- | :---: | --- | --- |
| `add`, `mul` | ✓ | Equal shapes. Return incoming gradients or multiply by the opposite input | Memory traffic dominates long contiguous vectors. Aligned native paths use `float4` |
| `sum` | ✓ | All elements to one FP32 scalar. Broadcast its gradient | Multiple reduction passes use temporary partials. CUDA uses warp shuffles then block sums |
| `transpose` | ✓ | Swap the last two dimensions and transpose the gradient. Native input is 2-D | Materializes contiguous output. Native shared tile is 32 × 33 to pad the bank stride |
| `matmul`, `bmm` | ✓ | `[M,K] @ [K,N]` with optional equal batch dimension for BMM. Backward multiplies by transposes | Masked tail tiles. CUDA shares 16 × 16 tiles. Triton uses 32-wide dot tiles with FP32 accumulation |
| `relu`, `silu` | ✓ | Elementwise. Use the ReLU gate or derivative of x times sigmoid | Contiguous grid-stride or masked vector work. SiLU needs an exponential |
| `gelu` | | Exact erf GELU and its derivative | Transcendental operations can dominate small launches |
| `swiglu` | ✓ | `silu(gate) × up`. Differentiate both inputs of the gated product | The native forward kernel uses aligned vector loads when possible. Its backward writes both derivatives in one pass |
| `bias_gelu` | | Broadcast a final-axis bias, then GELU. Bias gradient sums preceding axes | Fuses the forward pass. Backward uses a tensor reduction for bias |
| `softmax`, `log_softmax` | | Last axis, subtract row maximum. Backward recomputes probabilities and reduces upstream contributions | One program per row. Very wide rows can create register pressure |
| `rms_norm` | ✓ | Last axis and scale `[D]`. Backward projects out the normalized component | Native row reductions produce the input gradient and one reciprocal per row. A second kernel reduces 32-column tiles in a fixed order for the weight gradient. Triton also splits input and weight gradients |
| `layer_norm` | | Last axis plus scale and bias `[D]`. Backward includes centering | Save FP32 means and reciprocal standard deviations for backward |
| `residual_rms` | | Equal residual/input shapes plus scale `[D]`. Both branches receive the input gradient | Read the residual in the normalization program and reuse row statistics |
| `dropout` | | Supply a matching boolean **keep** mask and probability `p` in [0,1). Replay mask and scale in backward | Separates random number generation from the timed mask operation |
| `embedding` | | Table `[V,D]` and integer IDs produce `[...,D]`. Repeated IDs accumulate into the table gradient | FP32 atomic adds can contend for frequent tokens and vary in summation order |
| `cross_entropy` | | Logits `[...,V]`, int64 labels `[...]` and optional `ignore_index=-100`. Returns per-token losses | Stable row reduction and recomputed softmax gradient. No one-hot allocation |
| `causal_mask` | | Scores `[...,Q,K]`. Fill future keys with −∞. Optional lookback `window`. Mask the same gradients | Explicitly writes the score tensor. Tiled attention applies this condition inside each tile |
| `rope` | | Adjacent pairs of `[...,S,D]`, tables `[S,D/2]`. Apply the transposed rotation in backward | Table derivatives use tensor reductions when requested |
| `attention`, `mha`, `gqa`, `tiled_attention` | | Q `[B,Hq,S,D]` and K,V `[B,Hkv,S,D]`. `Hkv` divides `Hq`. All variants share the tiled algorithm | Online softmax avoids storing an S × S score matrix. Backward recomputes tiles. Shared KV heads accumulate query-group contributions |

Row-wise Triton normalization, softmax and loss support widths up to 65,536. The tiled path supports equal query/key sequence lengths and head widths up to 128. It uses 32-row tiles at widths up to 64 and 16-row tiles above 64. The last tile is masked. A running row maximum, rescaled denominator and weighted value sum yield the output. Backward saves log-sum-exp per query, recomputes masked scores and forms separate query and KV gradients. The four benchmark names exercise noncausal single-head, causal multi-head, grouped-query and windowed multi-query cases. The sliding window limits visibility. Compute can still scale quadratically with context.

The fused AdamW kernel updates the FP32 master weight and both moments together. Its parity test compares repeated nonzero-weight-decay updates with `torch.optim.AdamW`. Triton `tl.dot` can lower suitable FP16 or BF16 multiplies to tensor core instructions. The FP32 paths request IEEE input precision. Verify actual instruction selection with the compiler output or a device profiler for your target.

## Experimental FP8 projections

`train.precision=fp8` requires a CUDA-enabled PyTorch build, NVIDIA compute capability 9.0 or newer and Triton. It works independently of `train.kernel`. Use the matching PyTorch and Triton pair for the target GPU. TitanTrain rejects unsupported devices and the combination with QLoRA. Select `bf16` or `fp32` explicitly to use a different path.

[fp8.py](../src/titantrain/kernels/fp8.py) applies current per-tensor scaling to local attention and feed-forward projections. It encodes activations and weights in E4M3 and the upstream gradient in E5M2. For each operand, the decoder scale is `max(abs(x).max() / format_max, 1e-30)`. Each microbatch and shard computes its own scales. There is no cross-rank scale history to restore. The [PyTorch discussion of FP8 scaling](https://dev-discuss.pytorch.org/t/float8-in-pytorch-1-x/1815) describes the tradeoffs of computing a maximum for each cast.

A 64 × 64 × 64 masked Triton dot tile accumulates into FP32. The output is rescaled by the product of the two operand scales. Bias is added before returning BF16. Backward uses the saved encoded operands for both input and weight derivatives. The bias gradient uses the unquantized incoming derivative. Master parameters and optimizer states stay FP32. Embeddings, normalization, replicated KV projections and the vocabulary output stay on the regular BF16 autocast path. Casting, maxima, temporary FP32 output and extra launches can dominate small matrices.

`reference_linear` rounds to the actual FP8 storage formats and multiplies decoded operands in FP32 for comparison. The offline SM90 test additionally checks the emitted PTX for E4M3 × E4M3 and E5M2 × E4M3 matrix instructions. Use these commands on a compatible device to check the real forward and backward paths, training steps and loss drift.

```bash
pytest -q tests/test_fp8.py
titantrain bench precision -c configs/debug.toml --set train.device=cuda --set train.precision=fp8 --repeats 20 --out runs/fp8.json
```

## Build the C++20 and CUDA extension

Use Linux, a CUDA-enabled PyTorch environment, Python development headers, a host compiler supported by the chosen CUDA toolkit and a compatible NVIDIA driver. Install PyTorch with its matching Triton package. Avoid replacing that compiler with a conflicting version. `pip install -e '.[dev,native]'` provides the Python build tools. The native module uses the CUDA runtime, the current PyTorch stream and pybind11. PyTorch owns the allocations. The extension does not require linking libtorch.

```bash
python -m pip install -e '.[dev,native]'
python -c 'import torch, triton; print(torch.__version__, triton.__version__, torch.cuda.is_available())'
nvcc --version
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_TESTING=OFF -DTITANTRAIN_CUDA=ON -DTITANTRAIN_CUBLASLT=ON \
  -DCMAKE_CUDA_ARCHITECTURES=native -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build build
export PYTHONPATH="$PWD/build:${PYTHONPATH:-}"
python -c 'import _titantrain_cuda as ext; print(ext.reduction_occupancy())'
pytest -q -m cuda
titantrain train -c configs/native.toml
titantrain verify runs/native/checkpoints --all
titantrain export runs/native/checkpoints runs/native/weights.pt
```

For a build host without a visible GPU, pass an explicit architecture supported by your toolkit, such as `-DCMAKE_CUDA_ARCHITECTURES=80`. Match it to your runtime device. The occupancy query returns the theoretical active block limit per SM for the 256-thread CUDA reduction. Use traces or hardware counters to measure achieved occupancy.

The optional `-DCUTLASS_ROOT=/path/to/cutlass` needs a source tree containing `include/cutlass/cutlass.h`. The example instantiates an SM75 FP32 SIMT GEMM. Its library path and the cuBLASLt row-major path are independent forward baselines. The cuBLASLt call creates its descriptors, requests a zero-workspace heuristic and runs the selected algorithm on the current stream. A missing compatible algorithm is an explicit error. The timing includes setup. PyTorch can independently dispatch its GEMMs to cuBLAS or cuBLASLt.

With GoogleTest installed, set `-DBUILD_TESTING=ON` in the CUDA configuration and run `ctest --test-dir build --output-on-failure`. The [direct runtime tests](../native/tests/cuda.cpp) link the same device code as the extension and compare against host calculations on a low-priority, nondefault stream. They exercise aligned, misaligned and tail loads, activation gradients, both reduction passes, transpose, irregular batched products, the paired SwiGLU gradients, and RMSNorm values and gradients at all three block sizes. Use `ctest --test-dir build -LE cuda` on a compile-only host.

CPU-only C++ layout tests require CMake 3.26+, Ninja, a C++20 compiler and a discoverable GoogleTest package.

```bash
cmake -S . -B build/layout -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/layout
ctest --test-dir build/layout --output-on-failure
```

## Numerical tests

The offline compiler job uses Python 3.12, PyTorch 2.9.1+cpu, NumPy 2.3.5 and separate environments for Triton 3.5.1 and 3.7.1. Each passed 75 arithmetic cases and generated code for SM75, SM80 and SM90. The 3.5.1 CPU interpreter produced a NumPy scalar-conversion deprecation warning. Runtime warnings are treated as errors by the arithmetic tests. For actual GPU runs keep the Triton version matched to the installed PyTorch wheel.

```bash
# Run in independent Python processes so Triton sees its mode at import time.
TRITON_INTERPRET=1 pytest -q tests/test_interpreter.py
TITANTRAIN_COMPILE_SM=75 pytest -q tests/test_codegen.py
TITANTRAIN_COMPILE_SM=80 pytest -q tests/test_codegen.py
TITANTRAIN_COMPILE_SM=90 pytest -q tests/test_codegen.py
pytest -q tests/test_gpu.py
pytest -q tests/test_trainer.py -k nccl_updates
```

Interpreter checks evaluate arithmetic and autograd on the host. Code-generation checks assert the presence of PTX and cubins using Triton's compiler API. These probes are version-sensitive. Real GPU tests require CUDA and compare irregular shapes, singleton dimensions, repeated embeddings, ignored labels, noncontiguous attention, fallback rejection, runtime streams, graph replay and optimizer updates. The NCCL suite runs independent two-device data, tensor plus sequence, and pipeline configurations. The full 2 × 2 × 2 case requires eight visible GPUs. Tests report explicit skips when their hardware or optional component is absent.

The [benchmark fixture](../src/titantrain/benchmark.py) uses a fixed generator seed and these absolute and relative tolerances. GPU gradient tests allow twice each bound for reverse accumulation.

| Dtype | Standard absolute / relative | Matmul, BMM and sum |
| --- | ---: | ---: |
| FP32 | 0.00003 / 0.00003 | 0.0002 / 0.0002 |
| FP16 | 0.008 / 0.008 | 0.02 / 0.02 |
| BF16 | 0.06 / 0.06 | 0.15 / 0.08 |

## Repeatable measurements

### Full training windows

[`bench training`](../src/titantrain/throughput.py) runs real gradient and optimizer steps from initialization or `train.weights`. It does not load previous run state, write checkpoints, evaluate, or launch monitoring services. Warmup steps update weights and advance the dataset. The schedule horizon is at least the combined warmup and measurement length. If a fixed batch size is important, set `train.global_batch` explicitly.

```bash
titantrain bench training -c configs/debug.toml --warmup 3 --repeats 10 --out runs/single.json
torchrun --standalone --nproc-per-node=2 --module titantrain bench training \
  -c configs/gloo.toml --warmup 3 --repeats 6 --out runs/two.json
CONFIG=configs/gloo.toml DEVICE=cpu GLOBAL_BATCH=7 WARMUP=3 REPEATS=6 \
  bash scripts/scale.sh runs/scaling 1 2
python scripts/compare_runs.py runs/scaling/dp-1.json runs/scaling/dp-2.json
```

The window starts after a barrier. `tokens_per_second` divides global valid targets by the largest worker wall time, including input and step coordination. `step_tokens_per_second` uses the sum of the slowest rank's step duration on each update. The two rates have different denominators. `ranks` contains local input time, logical payload bytes, receive waits, peak live activations, estimated device memory and CUDA peaks where available. The memory error is the estimate minus the observed allocated peak. `samples` records the actual loss, step, optimizer clock, valid tokens, step duration and skipped updates.

[scale.sh](../scripts/scale.sh) varies DP on one host. Use a configuration with TP and PP both one. [compare_runs.py](../scripts/compare_runs.py) checks the code digest, PyTorch build, workload, global batch, sample schedule, precision and device type. It rejects overflow skips and missing fingerprints. The workload hash excludes placement, data worker count, recomputation and microbatch size. It uses the input identities specified by your fingerprint policy. Pin remote revisions and compare hardware and workload conditions separately. Throughput ratio divides each measured rate by the first rate. Relative efficiency divides that ratio by the worker-count ratio. The largest absolute loss difference helps reveal numerical drift and is not a gradient parity test.

### Kernels, collectives and precision

```bash
titantrain bench kernels --backend triton --rows 257 --width 64 --warmup 10 --repeats 50 --out runs/forward.json
titantrain bench kernels --backend triton --rows 257 --width 64 --backward --out runs/backward.json
titantrain bench kernels --backend triton --ops add,rms_norm,gelu --graph --out runs/replay.json
titantrain bench kernels --backend native --ops matmul,bmm,rms_norm --out runs/native.json
titantrain bench kernels --backend cublaslt --rows 512 --width 512 --out runs/lt.json
titantrain bench kernels --backend cutlass --rows 512 --width 512 --out runs/cutlass.json
titantrain bench precision -c configs/debug.toml --repeats 10 --out runs/precision.json
torchrun --standalone --nproc-per-node=2 --module titantrain bench comm --elements 262151 --out runs/collectives.json
bash scripts/benchmark.sh runs/benchmarks
```

Select an appropriate backend and installed optional libraries. Kernel timings use a host clock and synchronize CUDA after each sample. The result covers Python dispatch, copies and device computation. `--backward` includes the forward pass and gradient evaluation. The harness checks the requested outputs or derivatives against the PyTorch reference before timing. It reports median, minimum, nearest-rank p95, shapes, maximum absolute error, device and dtype. Compare the matching reference row from the same run. Shape changes, compiler warmup, power limits, other workloads, host synchronization and clock variability affect results.

`--graph` adds separate `eager` and `cuda_graph` rows for forward operators. [CudaReplay](../src/titantrain/runtime.py) requires a pure, capture-safe callable, stable input shapes, strides, dtypes and devices, and one tensor output. It copies each input into a static buffer and returns an owned output copy. A lock and event fence order callers across streams. The timing includes these copies and omits capture. It is possible for a small graph to take longer than an eager call.

The precision suite trains from the same seed and reports loss sequences, overflows, allocated peaks, effective valid-token rate and final weight RMSE against FP32. It skips unavailable precisions. The communication suite checks the sum, times rank-local samples and uses the slowest rank's median. Algorithm bandwidth is input bytes divided by elapsed seconds. The conventional all-reduce bus normalization multiplies this by `2 × (world − 1) / world`. This normalized metric cannot establish the bandwidth of a specific physical link.

Use `bash scripts/profile.sh torch` to write Chrome traces, `bash scripts/profile.sh systems` for Nsight Systems and `bash scripts/profile.sh compute` for Nsight Compute. The NVIDIA commands require the matching tools, driver permissions and available profiling counters. PyTorch's CUDA profiling activity uses its installed tracing backend, which may require CUPTI. Keep profiling separate from ordinary speed measurements. Inspect kernel duration, launch gaps, overlapping streams and memory traffic before changing a block size or making a speed claim.

## Training graphs

Set `train.cuda_graph=true` to replay a full training microbatch on one CUDA device with ZeRO disabled. Use the default `1f1b` schedule, a fixed worker group, resident activations, FP32, FP16 or supported BF16, and a capture-safe kernel backend. Activation recomputation, FP8 projections and QLoRA are incompatible with this option.

```bash
titantrain train -c configs/gpu.toml --set train.cuda_graph=true --set run.output=runs/replay
titantrain bench training -c configs/gpu.toml --warmup 4 --repeats 10 --out runs/eager.json
titantrain bench training -c configs/gpu.toml --set train.cuda_graph=true --warmup 4 --repeats 10 --out runs/replay.json
python scripts/compare_runs.py runs/eager.json runs/replay.json
```

[TrainingGraph](../src/titantrain/cuda_graph.py) warms the decoder on a side stream and restores the random generators after capture. It records the forward pass, token loss sum and scaled backward pass. It reuses the same gradient storage across microbatches. Each update clears the buffers and copies in the new loss multiplier, including both token normalization and the current scale. The caller retains control of overflow checks, clipping, optimizer updates, validation and publication. Restoring a checkpoint builds a new graph on the first complete microbatch.

Short final microbatches run eagerly with their original masks. Inspect `graph_replays` and `eager_microbatches` in the step log. The benchmark reports `mixed` when the measurement window uses both paths. Capture costs time and its memory pool can increase peak allocation. Include warmup steps to measure steady-state throughput and inspect the reported allocation before raising batch size. Changes to parameter or buffer storage invalidate the graph. See [PyTorch CUDA Graph semantics](https://docs.pytorch.org/docs/main/notes/cuda.html#cuda-graphs) and [restart, gradient and RNG tests](../tests/test_training_graph.py).

## Trace individual operator launches

See the [GTX 1650 trace](validation.md#operator-launch-trace) for measured launch counts and durations across five backends.

To attribute launches to each forward or backward call, install Nsight Systems on the CUDA host and run these commands from the repository root. The second example requires the optional native extension built with both library backends.

```bash
RUN_DIR=runs/trace-triton bash scripts/profile.sh operators --backends torch triton
RUN_DIR=runs/trace-all bash scripts/profile.sh operators \
  --backends torch triton native cublaslt cutlass --rows 37 --width 58 --repeats 3
```

[The capture driver](../scripts/profile_operators.py) checks FP32 outputs and first-order gradients against PyTorch before enabling the profiler. The library matrix multiplications are forward only. Each call uses the same input shapes and values as `bench kernels`. An NVTX range surrounds the forward pass and another surrounds the gradient computation. The driver creates upstream gradients between the ranges and [runs backward on the calling thread](https://docs.pytorch.org/docs/2.12/generated/torch.autograd.grad_mode.set_multithreading_enabled.html) to preserve attribution.

The directory contains `fixtures.json` with the tested shapes and software versions, the `operators.nsys-rep` timeline, two Nsight CSV reports and `operator-profile.csv`. To regenerate the last file from the summaries, run `python scripts/trace_operators.py runs/trace-all`. The [reader](../scripts/trace_operators.py) checks NVTX counts before grouping kernel launches. Keep the raw trace on a trusted system. It can contain machine details and local paths.

Each CSV row sums all repetitions. `host_range_ns` measures the annotated CPU range. `kernel_sum_ns` sums the GPU durations of kernels launched in that range. These times can overlap each other or extend beyond the end of the CPU range, as described in the [Nsight Systems analysis guide](https://docs.nvidia.com/nsight-systems/AnalysisGuide/index.html). A blank kernel duration means no kernel was attributed to the range. For example, a gradient can reuse its input storage. The table excludes copy engines and memset operations. Use `bench kernels` separately for unprofiled comparisons.

## Reading a profile

For device-level profiling, see the [Nsight Systems CLI guide](https://docs.nvidia.com/nsight-systems/UserGuide/) and [Nsight Compute platform notes](https://docs.nvidia.com/nsight-compute/ReleaseNotes/index.html). Nsight Compute access to GPU counters depends on host permissions. The `native` script mode traces the C++ CUDA tests and uses Nsight Systems to produce three CSV summaries without CPU sampling or context-switch collection. See the [captured native trace](validation.md#native-device-trace).

```bash
# Choose a fresh output directory in the console's run root
CONFIG=configs/gpu.toml RUN_DIR=runs/profile-demo bash scripts/profile.sh torch
# For a trace from a separate run, write the numeric summary beside it
titantrain trace runs/profile-demo/rank-0.trace.json --out runs/profile-demo/rank-0.profile.json
# Display the ten highest summed durations by name locally
titantrain trace runs/profile-demo/rank-0.trace.json --top 10
```

Set `run.profile_steps` to capture the first few steps of a worker invocation. TitanTrain annotates input, forward, backward, synchronization, optimizer and validation regions when they execute. `titantrain trace` reads a single rank's PyTorch Chrome trace in JSON or gzip-compressed JSON. It processes complete duration events. Run the summarizer after training to keep parsing memory and time out of the worker. The command loads the trace into host memory. Keep capture windows short.

The default report includes counts and microseconds. `sum_us` adds individual durations, `active_us` measures the union of intervals, and `span_us` measures elapsed time from the first start to the last end. CPU regions may nest and include enqueue time. A device track separates copies, fills, kernels containing `nccl` in their symbol, and other kernels. The NCCL overlap numerator is the intersection of the NCCL and other-kernel interval unions on that device. Its denominator is the NCCL active time. The fraction is null when no NCCL time is recorded. Classification by kernel name can miss renamed implementations, and time overlap cannot establish a speedup or measure link utilization.

Save the report as `rank-N.profile.json` beside the run's metadata to display it on the console's Resources tab. The server reads bounded numeric summaries and ignores symbol lists. Keep the original trace and any `--top` output private. They can contain paths, operator names or host data.

![GPU step timing, planned and measured memory and the three-step profile captured on the GTX 1650](assets/profile.png)

This [measured profile](results/gpu-profile.json) includes startup in the first step. The memory chart tracks each training step separately from the three-step profiler window. Use the training benchmark with warmup for a throughput comparison.
