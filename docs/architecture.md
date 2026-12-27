# Execution architecture

[Home](../README.md) · [Experiments](experiments.md) · [Kernel contracts](kernels.md) · [Recovery](recovery.md) · [Tests](validation.md)

## One worker per device

The `titantrain train` process owns one physical pipeline stage and one tensor partition of that stage. A data-parallel replica consists of a complete grid of those workers. A single-device run uses the same code with all three degrees set to one. The minimum public training interface is `train(config, callbacks=()) -> Progress`. To manage the group yourself, use `Mesh.start` as a context manager and close the `Trainer` in a `finally` block.

```mermaid
flowchart LR
  C["Config and torchrun environment"] --> M["Mesh and process groups"]
  M --> S["BatchSource and committed cursor"]
  M --> D["DecoderStage partitions"]
  S --> P["Pipeline schedule"]
  D --> P
  P --> R["Gradient synchronization"]
  R --> O["Overflow vote and clipping"]
  O --> A["Optimizer update or skip"]
  A --> E["Metrics and callbacks"]
  A --> K["Checkpoint snapshot"]
  K --> S
```

The implementation uses `torch.distributed` for process groups, point-to-point transfers and collectives. It implements the mesh, autograd rules, work queues, optimizer arithmetic, sharding, checkpoint coordination and state transitions in this repository. PyTorch owns device allocations, tensor operators, differentiation, autocast, saved-tensor hooks, non-reentrant activation checkpointing and stateless module substitution. `torchrun` supervises the worker group. No external distributed training wrapper is instantiated.

## Placement and groups

`ParallelConfig.world_size = dp × tp × pp`. The placement string names axes from slowest to fastest. For `placement="dpt"`, rank `r = (d × pp + p) × tp + t`. A group fixes two coordinates and varies the remaining one. `coordinates` and `lines` in [placement.py](../src/titantrain/parallel/placement.py) are pure functions shared by the server and execution planner.

For `dp=2, tp=2, pp=2` the groups are as follows.

| Axis | Rank lists | Purpose |
| --- | --- | --- |
| Data | (0,4), (1,5), (2,6), (3,7) | Replicate a model slice or own parts of it |
| Tensor | (0,1), (2,3), (4,5), (6,7) | Partition projections, logits and optional sequence activations |
| Pipeline | (0,2), (1,3), (4,6), (5,7) | Exchange activations, gradients and the local loss |
| World | (0,1,2,3,4,5,6,7) | Coordinate clipping, overflow, stop and checkpoint decisions |

[Mesh.start](../src/titantrain/parallel/topology.py) reads `RANK`, `LOCAL_RANK` and `WORLD_SIZE`. It assigns CUDA device `LOCAL_RANK` before creating NCCL groups. CPU workers use Gloo. Every process constructs subgroups in the same order. Each pipeline edge has separate forward and backward connections, plus a group connecting the two tied endpoints. NCCL peers prime lazy P2P connections in construction order. A singleton group short-circuits communication.

[Group](../src/titantrain/parallel/comm.py) accepts group-relative source and destination indices. Collective inputs must have the same shape, dtype and order on all participating ranks. `Pending.wait()` fences consumption and holds input storage until the transfer is safe. CUDA collective work has a dedicated stream, ordered after the producer. `validate_collectives=true` adds a fixed-size rendezvous containing a sequence number and a checksum of the operation, shape and dtype. It diagnoses mismatched collectives between present peers. Process-group timeouts cover missing peers. Each worker records logical bytes submitted to communication calls. These counters exclude protocol overhead and do not measure traffic on a physical link.

## Decoder and parameter ownership

[Transformer](../src/titantrain/model.py) is a one-stage `DecoderStage`. For input `[B,S]`, the token table produces `[B,S,D]`. Learned absolute positions add to the embeddings. With rotary positions, adjacent pairs in Q and K rotate using a non-persistent sine/cosine table. Each block applies pre-normalization, causal self-attention, dropout and residual addition, followed by the same residual pattern around a feed-forward layer. The final normalization and vocabulary projection emit local logits.

A zero attention window allows the whole causal prefix. A positive window `W` admits keys `j` with `0 ≤ i − j < W`. Equal query and key/value head counts give multi-head attention. One KV head gives multi-query attention. Intermediate divisors give grouped-query attention. The standard backend uses PyTorch SDPA and explicitly expands shared KV heads. The tiled Triton implementation indexes shared heads in the kernel.

Initialization uses a stable seed derived from the training seed and the logical parameter name. Matrix weights have normal standard deviation 0.02. Residual output projections use `0.02 / sqrt(2 × layers)`. Norm scales start at one and biases at zero. A partition is cut from the same logical matrix as the single-device reference.

For ZeRO stage 3, [initialize_stages](../src/titantrain/initialization.py) first builds the module tree on the PyTorch meta device. A callback resolves each unique local parameter to a flat, padded owner slice. A fresh run generates one logical matrix on the host at a time, applies tensor parallel partitioning, then copies the data parallel slice to its final device. Size the host for the largest logical matrix, any contiguous TP copy, the retained host shards and framework overhead. RoPE tables are shared across blocks on a stage. A resume loads owned tensors and packed QLoRA buffers directly from the checkpoint.

Portable PyTorch ZIP weights are memory mapped on the CPU. The operating system controls page residency. A distributed import compares the file's SHA-256 on all workers before loading. This adds one full sequential read per worker. Standard tensor and vocabulary layouts still apply. LoRA parameters are initialized locally, and stage-3 QLoRA packs frozen projections individually. The [initialization tests](../tests/test_initialization.py) check bitwise equality, alias preservation and release of source tensors.

### Tensor and sequence layouts

Use `B` for microbatch size, `S` for sequence length, `D` for model width, `F` for MLP width, `V` for vocabulary and `T` for tensor degree. PyTorch linear weights are stored as `[out, in]`.

| Interface | Local tensors | Forward communication | Reverse communication |
| --- | --- | --- | --- |
| `VocabParallelEmbedding` | Weight `[V/T,D]`, tokens `[B,S]` | Zero non-owned lookups and sum outputs | Local table rows receive gradients |
| `ColumnParallelLinear` | Weight `[O/T,I]`, output `[B,S,O/T]` | Replicated input or gather SP input. Optional output gather | Sum input gradients or reduce-scatter them over S. Split any gathered output gradient |
| `RowParallelLinear` | Weight `[O,I/T]`, input `[B,S,I/T]` | Sum partial outputs, or reduce-scatter over S, then add bias | Replicated gradient or all-gather from S shards |
| `ParallelSelfAttention` | Q `[B,H/T,S,D/H]`, local K,V | Expand input once for Q,K,V. Row-reduce projected heads | Sum partial input and replicated KV gradients |
| `ParallelMLP` | Up and optional gate `[B,S,F/T]` | Expand once and row-reduce down projection | Local branch gradients share the input reduction |
| `ParallelCrossEntropy` | Logits `[B,S,V/T]`, labels `[B,S]` | MAX for stability, packed SUM of denominator and target logit | Local probability minus owned one-hot target, zero ignored entries |

When `kv_heads < T`, the KV projections are replicated. Each rank selects its corresponding KV head and contributes only the gradient for that selection. The KV count must divide T or be divisible by T. Query heads, MLP width and vocabulary must divide evenly across the tensor group.

[Autograd mappings](../src/titantrain/parallel/tensor.py) distinguish gathering disjoint values from gathering values that will receive contributions from several ranks. In sequence mode, residuals, normalization and dropout store `[B,S/T,D]`. The next projection gathers along S. Its adjoint is reduce-scatter. The row projection reduces and scatters over S, whose adjoint is all-gather. Full-context attention still sees the sequence. Scale, bias and LoRA A tensors marked as partial get an explicit tensor-group gradient sum. Sequence mode reuses the TP group and requires `S % T == 0`.

## An update, in order

1. `BatchSource.next()` selects a deterministic global prefix of sample IDs. DP ranks take disjoint strides. TP and PP peers use the same list for a given DP coordinate. A short last batch pads missing rows with ignored labels, including ranks with no real rows.
2. Every DP group sums the number `N` of valid labels across all microbatches. Empty effective batches are rejected. Each final stage backpropagates `loss_sum × scale / N`. Gradients are summed across DP. There is no second division by the data degree or accumulation count.
3. [GradientReducer](../src/titantrain/parallel/data.py) groups trainable parameters in reverse registration order. `parameter`, `flat`, `bucket` and `async` choose reduction granularity and launch policy. In asynchronous mode post-accumulation hooks mark readiness on the last backward. A ready suffix cannot pass an earlier bucket. `finish()` drains outstanding work and votes on missing gradients. Its standalone `average=True` mode is for equal-weight local means.
4. The optimizer drains any pending reduce-scatter operations and prepares local gradient slices. Replicated partial TP gradients and tied PP endpoint gradients are summed. The two copies of a tied table take identical updates. One copy counts toward the global norm.
5. Every process unscales its gradients. It checks **all** replicas for nonfinite values and accumulates squared norms of **unique** slices in FP64. A world sum makes every rank agree on the clip factor and step decision.
6. A successful update advances the optimizer's step clock. An overflow advances the consumed sample cursor and attempted step count while preserving weights, moments and the LR clock. Dynamic FP16 scaling halves on overflow and doubles after its configured streak of finite steps. FP32 parameters serve as the master copy under autocast.

## Pipeline scheduling

[plan](../src/titantrain/parallel/schedule.py) produces immutable events `(logical stage, microbatch, backward)`. Contiguous blocks are assigned by quotient and remainder. Stage sizes differ by at most one block. Embeddings belong to the first logical stage and the head to the last. This balances layer counts, without assuming uniform measured runtimes.

* GPipe runs forwards then backwards in reverse microbatch order.
* 1F1B warms stage `i` with `min(M,L−i−1)` forwards for `M` microbatches and `L` logical stages. It alternates the next forward with the oldest pending backward and drains outstanding backwards.
* Interleaved 1F1B assigns logical stage `i` to device `i % pp`. A readiness test enforces neighbor dependencies. A physical worker alternates directions when both are ready and prefers older microbatches.

The [executor](../src/titantrain/parallel/pipeline.py) sends detached FP32 boundary tensors. A receiver creates an autograd leaf for its local stage. The reverse transfer supplies the upstream gradient. Send buffers stay alive until the matching receive belongs to an earlier tick or the schedule drains. Only live forward pairs are retained. A cycle with no ready event is rejected at planning time.

`pp_simulated_idle` counts empty slots in the unit-time plan. `pp_wait_fraction` measures host time around blocking receive waits divided by elapsed pipeline time. On CUDA with multiple stages, `pp_stream_wait_fraction` uses CUDA events on the compute stream bracketing each receive and its dependency on NCCL. The timer resolves after the existing end-of-step synchronization. It includes any launch gap in that interval and excludes pending sends. Neither fraction measures SM utilization. Use a device trace to examine overlap.

## Optimizer layouts

| Stage | Persistent state per data worker | Communication and memory behavior |
| --- | --- | --- |
| 0 | Full local TP/PP weight, gradient and optimizer slots | DP gradient all-reduce |
| 1 | Full weights and gradients, owned AdamW moments | DP all-reduce then all-gather updated weight slices |
| 2 | Full weights, owned gradients after reduction and owned moments | Pack by owner, reduce-scatter, drop full gradients, all-gather weights. Async mode starts ready buckets during the final backward |
| 3 | Owned weight, gradient and moment slices | Per-unit weight all-gather, optional next-unit prefetch, rematerialization during backward and gradient reduce-scatter |

[Layout](../src/titantrain/optim/shard.py) uses `ceil(numel / dp)` elements per owner per parameter. Padding is removed on reconstruction. A stage-3 execution unit is the input embedding, a decoder block or the output projection. `ParameterShards` retains a single owner for aliased parameters, substitutes temporary gathered tensors using `torch.func.functional_call` and relies on non-reentrant checkpointing to evict saved intermediates. Its custom autograd function reduce-scatters contributions to the owners. Recompute and prefetch trade arithmetic and live workspace for smaller persistent allocations.

[Optimizer](../src/titantrain/optim/engine.py) implements SGD, Adam and AdamW arithmetic. Stages 1–3 use AdamW. CPU optimizer mode transfers each local update to the host. Parameter offload requires stage 3. `nvme_dir` puts the two FP32 moment arrays in a private file-backed mapping. The OS controls paging and writeback. There is no direct-storage or guaranteed resident-memory reduction claim. Keep checkpoints on durable storage and reserve scratch space separately.

### Stage 2 overlap

With `parallel.sync="async"` and multiple DP workers, [GradientShards](../src/titantrain/optim/gradients.py) arms hooks immediately before the last local backward event. The first microbatches accumulate locally. Hooks then mark each gradient ready. A worker packs consecutive ready buckets in the same fixed order as its peers. It releases the full gradients upon packing and keeps one packed reduction in flight. Each received flat buffer backs the optimizer's local gradient views. Padding, including an owner's entire slice for tiny tensors, is excluded from the update.

`Optimizer.prepare()` issues any remaining reductions, then checks for missing gradients across the world. A missing parameter contributes zeros to the reduction before all workers reject the update. Every member of a TP line or tied endpoint pair has the same DP coordinate, so those later sums operate on matching owner slices. `parallel.sync="bucket"` defers all stage-2 reductions to `prepare()`. The other non-async settings use this same fallback for stage 2.

During accumulation, full gradient storage can still be live. Earlier virtual chunks in an interleaved schedule may also have to wait for `prepare()`. Planning retains a full-gradient allowance for both cases. The [optimizer tests](../tests/test_optimizer.py) check release before input gradients, startup order, empty owners, missing parameters and numerical agreement with AdamW.

## Runtime utilities

[TensorSpec](../src/titantrain/runtime.py) checks shape, dtype, device and optional stride. `Workspace.lease` pools contiguous buffers by spec and records CUDA events before reuse. Its capacity limits cached bytes. A borrower must finish using the tensor before leaving the context. `LifetimeTracker` counts explicitly registered live tensor bytes via finalizers. `CopyEngine.submit(x, target).wait()` stages pageable inputs in pinned memory, orders GPU work with streams and fences CPU reads. `CudaReplay` captures a pure, fixed-shape inference callable after warmup, then copies inputs into stable buffers and returns owned output copies. [TrainingGraph](kernels.md#training-graphs) optionally captures one full forward and backward microbatch on a single CUDA worker. The outer optimizer loop, validation, short batches and checkpoint I/O stay dynamic.

[estimate](../src/titantrain/planning.py) evaluates each physical stage and returns the busiest estimated memory footprint. The report separates FP32 parameters, gradients, optimizer state, live activation buffers, communication scratch, temporary workspace and host storage. It uses a conservative approximation for projection and logit buffers. The estimate omits allocator history, compiler caches, external library contexts and host initialization peaks. The recommender enumerates valid factorizations under 80% of the supplied per-device budget and ranks them using logical communication volume, simulated idle slots and cross-host TP penalties. It assumes equal local GPU counts. Verify rank placement with `doctor` and the actual scheduler binding.

The `blas_workspace` field budgets persistent matrix multiplication buffers separately. CUDA and `auto` plans assume two handle and stream pairs for the training process. This matches the two retained buffers observed in the [single-GPU validation](validation.md#gpu-training-and-numerical-precision). Explicit CPU plans use zero. The planner reads the size and count pairs from `CUBLAS_WORKSPACE_CONFIG`. It models the [PyTorch cuBLAS workspace example](https://docs.pytorch.org/docs/stable/notes/cuda.html#cublas-workspaces) of `:4096:2:16:8` by default, or TitanTrain's `:4096:8` deterministic setting. A valid environment value takes precedence. Other GPUs, stream layouts, library versions and allocator policies can differ.

Override the **total per-process estimate** in KiB with `--set run.blas_workspace_kib=16640` for 16.25 MiB, `0` to exclude it or `-1` to select automatic estimation. This option only changes planning. Profile representative runs in fresh processes, especially when changing deterministic mode or workspace environment settings. A long-lived process can retain previously allocated library buffers.
